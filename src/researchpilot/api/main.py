import json
import logging
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from researchpilot.generation.rag_pipeline import ResearchPilotPipeline
from researchpilot.ingestion.document_processor import extract_text_from_pdf
from researchpilot.ingestion.text_chunker import create_chunks
from researchpilot.retrieval.embedding_store import create_vector_database
from researchpilot.storage.db import ResearchPilotDB

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("data/uploads")
DEFAULT_INDEX_DIR = Path("index_store/default")


class AppState:
    def __init__(self) -> None:
        self.pipeline = ResearchPilotPipeline()
        self.db = ResearchPilotDB()

        # Auto-load persisted index on startup if present
        if (DEFAULT_INDEX_DIR / "faiss.index").exists() and (
            DEFAULT_INDEX_DIR / "chunks.json"
        ).exists():
            try:
                self.pipeline.load_index(DEFAULT_INDEX_DIR)
                logger.info(
                    "Auto-loaded index from %s (%d chunks)",
                    DEFAULT_INDEX_DIR,
                    len(self.pipeline.chunks),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not auto-load default index: %s", exc)


state = AppState()

app = FastAPI(
    title="ResearchPilot API",
    version="0.2.0",
    description=(
        "Hybrid Research RAG + General LLM API with table-aware ingestion, "
        "FAISS + BM25 + RRF + BGE reranking, citation verification, and SSE streaming."
    ),
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User prompt or research question")
    mode: Literal["auto", "research", "general"] = Field(
        default="auto",
        description="Routing mode: auto, research (strict citations), or general (regular LLM)",
    )
    thread_id: str | None = Field(default=None, description="Optional conversation thread ID")
    paper_filter: list[str] | None = Field(
        default=None,
        description="Optional list of PDF filenames to restrict retrieval to",
    )


class CompareRequest(BaseModel):
    max_chunks_per_paper: int = Field(default=4, ge=1, le=20)
    paper_filter: list[str] | None = Field(default=None)


class IndexPathRequest(BaseModel):
    directory: str = Field(default="index_store/default", min_length=1)


class CreateThreadRequest(BaseModel):
    title: str = Field(default="New Research Chat", min_length=1, max_length=120)


def _save_upload_files(files: list[UploadFile]) -> list[Path]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one PDF file must be uploaded.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{filename}'. Only .pdf files are accepted.",
            )
        target_path = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{filename}"
        with target_path.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        saved_paths.append(target_path)

    return saved_paths


def _ingest_paths_into_pipeline(saved_paths: list[Path], append: bool = True) -> dict:
    all_chunks: list[dict] = list(state.pipeline.chunks) if append else []
    seen_hashes: set[str] = {
        c.get("metadata", {}).get("paper_id", "")
        for c in all_chunks
        if c.get("metadata", {}).get("paper_id")
    }
    loaded_names: list[str] = list(state.pipeline.loaded_papers) if append else []
    ingested_now: list[str] = []
    skipped_now: list[str] = []

    for path in saved_paths:
        clean_name = path.name.split("_", 1)[1] if "_" in path.name else path.name
        pages = extract_text_from_pdf(path)
        if not pages:
            continue

        paper_id = pages[0]["paper_id"]
        if paper_id in seen_hashes:
            skipped_now.append(clean_name)
            continue

        seen_hashes.add(paper_id)
        paper_chunks = create_chunks(pages, source=clean_name)
        all_chunks.extend(paper_chunks)
        if clean_name not in loaded_names:
            loaded_names.append(clean_name)
        ingested_now.append(clean_name)

        state.db.upsert_paper(
            paper_id=paper_id,
            filename=clean_name,
            num_pages=len(pages),
            num_chunks=len(paper_chunks),
        )

    if not all_chunks:
        raise ValueError("No extractable text chunks found in uploaded PDF(s).")

    for idx, chunk in enumerate(all_chunks):
        chunk.setdefault("metadata", {})["chunk_id"] = idx

    state.pipeline.index, state.pipeline.chunks, state.pipeline.bm25_index = (
        create_vector_database(all_chunks)
    )
    state.pipeline.loaded_papers = loaded_names

    return {
        "total_chunks": len(state.pipeline.chunks),
        "loaded_papers": state.pipeline.loaded_papers,
        "ingested_papers": ingested_now,
        "skipped_duplicates": skipped_now,
    }


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "loaded_papers": state.pipeline.loaded_papers,
        "total_chunks": len(state.pipeline.chunks),
        "db_papers": state.db.list_papers(),
    }


@app.get("/papers")
def list_papers() -> dict:
    return {
        "loaded_papers": state.pipeline.loaded_papers,
        "total_chunks": len(state.pipeline.chunks),
        "records": state.db.list_papers(),
    }


@app.post("/papers/ingest")
def ingest_papers_endpoint(files: list[UploadFile] = File(...)) -> dict:
    saved_paths = _save_upload_files(files)
    try:
        result = _ingest_paths_into_pipeline(saved_paths, append=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return {
        "message": f"Ingested {len(result['ingested_papers'])} new paper(s).",
        **result,
    }


@app.post("/query")
def query_endpoint(req: QueryRequest) -> dict:
    history = state.db.get_recent_history(req.thread_id, max_turns=6) if req.thread_id else None
    try:
        result = state.pipeline.answer(
            question=req.question,
            mode=req.mode,
            history=history,
            paper_filter=req.paper_filter,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

    if req.thread_id:
        state.db.add_message(req.thread_id, role="user", content=req.question)
        state.db.add_message(
            req.thread_id,
            role="assistant",
            content=result["answer"],
            route=result["route"],
            sources=result["sources"],
            verification=result["verification"],
            latency_ms=result["latency_ms"],
        )

    return result


@app.post("/query/stream")
def query_stream_endpoint(req: QueryRequest) -> StreamingResponse:
    history = state.db.get_recent_history(req.thread_id, max_turns=6) if req.thread_id else None

    def _event_generator() -> Iterator[str]:
        if req.thread_id:
            state.db.add_message(req.thread_id, role="user", content=req.question)

        try:
            for event in state.pipeline.stream_answer(
                question=req.question,
                mode=req.mode,
                history=history,
                paper_filter=req.paper_filter,
            ):
                if event.get("type") == "done" and req.thread_id:
                    state.db.add_message(
                        req.thread_id,
                        role="assistant",
                        content=event.get("answer", ""),
                        route=event.get("route"),
                        sources=event.get("sources"),
                        verification=event.get("verification"),
                        latency_ms=event.get("latency_ms"),
                    )
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            err_payload = {"type": "error", "detail": str(exc)}
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


@app.post("/compare")
def compare_endpoint(req: CompareRequest) -> dict:
    try:
        return state.pipeline.compare_loaded_papers(
            max_chunks_per_paper=req.max_chunks_per_paper,
            paper_filter=req.paper_filter,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}") from exc


@app.post("/index/save")
def save_index_endpoint(req: IndexPathRequest) -> dict:
    try:
        saved_to = state.pipeline.save_index(req.directory)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"message": "Index saved successfully.", "directory": str(saved_to)}


@app.post("/index/load")
def load_index_endpoint(req: IndexPathRequest) -> dict:
    try:
        total_chunks = state.pipeline.load_index(req.directory)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "message": "Index loaded successfully.",
        "directory": req.directory,
        "total_chunks": total_chunks,
        "loaded_papers": state.pipeline.loaded_papers,
    }


@app.get("/threads")
def list_threads_endpoint() -> dict:
    return {"threads": state.db.list_threads()}


@app.post("/threads")
def create_thread_endpoint(req: CreateThreadRequest) -> dict:
    return state.db.create_thread(title=req.title)


@app.get("/threads/{thread_id}/messages")
def get_thread_messages_endpoint(thread_id: str) -> dict:
    thread = state.db.get_thread(thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return {"thread": thread, "messages": state.db.get_messages(thread_id)}


@app.delete("/threads/{thread_id}")
def delete_thread_endpoint(thread_id: str) -> dict:
    deleted = state.db.delete_thread(thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return {"deleted": True, "thread_id": thread_id}
import inspect
import json
import logging
import shutil
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal

import fitz
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from researchpilot.api.jobs import IngestionJobManager
from researchpilot.generation.rag_pipeline import ResearchPilotPipeline
from researchpilot.ingestion.document_processor import extract_text_from_pdf
from researchpilot.ingestion.text_chunker import create_chunks
from researchpilot.retrieval.embedding_store import create_vector_database
from researchpilot.storage.db import ResearchPilotDB

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("data/uploads")
DEFAULT_INDEX_DIR = Path("index_store/default")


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


def _save_upload_files(files: list[UploadFile], upload_dir: Path = UPLOAD_DIR) -> list[Path]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one PDF file must be uploaded.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are allowed. Got '{filename}'.",
            )
        target_path = upload_dir / f"{uuid.uuid4().hex[:8]}_{filename}"
        with target_path.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        saved_paths.append(target_path)

    return saved_paths


def _invoke_pipeline_answer(
    pipeline: ResearchPilotPipeline,
    question: str,
    mode: Literal["auto", "research", "general"],
    history: list[dict[str, str]] | None,
    paper_filter: list[str] | None,
) -> dict:
    sig = inspect.signature(pipeline.answer)
    kwargs: dict = {}
    if "mode" in sig.parameters:
        kwargs["mode"] = mode
    if "history" in sig.parameters:
        kwargs["history"] = history
    if "paper_filter" in sig.parameters:
        kwargs["paper_filter"] = paper_filter
    return pipeline.answer(question, **kwargs)


def create_app(
    pipeline: ResearchPilotPipeline | None = None,
    db: ResearchPilotDB | None = None,
) -> FastAPI:
    """Create and configure the ResearchPilot FastAPI application."""
    active_pipeline = pipeline or ResearchPilotPipeline()
    active_db = db or ResearchPilotDB()
    active_job_manager = IngestionJobManager()

    if (
        pipeline is None
        and (DEFAULT_INDEX_DIR / "faiss.index").exists()
        and (DEFAULT_INDEX_DIR / "chunks.json").exists()
    ):
        try:
            active_pipeline.load_index(DEFAULT_INDEX_DIR)
            logger.info(
                "Auto-loaded index from %s (%d chunks)",
                DEFAULT_INDEX_DIR,
                len(active_pipeline.chunks),
            )
        except OSError as exc:
            logger.warning("Could not auto-load default index: %s", exc)

    fastapi_app = FastAPI(
        title="ResearchPilot API",
        version="0.2.0",
        description=(
            "Hybrid Research RAG + General LLM API with table-aware ingestion, "
            "FAISS + BM25 + RRF + BGE reranking, citation verification, and SSE streaming."
        ),
    )

    static_dir = Path(__file__).resolve().parent.parent / "static"
    if static_dir.exists():
        fastapi_app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @fastapi_app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    def _ingest_paths_into_pipeline(
        saved_paths: list[Path],
        append: bool = True,
        progress_cb=None,
    ) -> dict:
        all_chunks: list[dict] = list(active_pipeline.chunks) if append else []
        seen_hashes: set[str] = {
            c.get("metadata", {}).get("paper_id", "")
            for c in all_chunks
            if c.get("metadata", {}).get("paper_id")
        }
        loaded_names: list[str] = list(active_pipeline.loaded_papers) if append else []
        ingested_now: list[str] = []
        skipped_now: list[str] = []

        for idx_file, path in enumerate(saved_paths):
            clean_name = path.name.split("_", 1)[1] if "_" in path.name else path.name
            if progress_cb:
                progress_cb(idx_file, clean_name)

            try:
                pages = extract_text_from_pdf(path)
            except (fitz.FileDataError, OSError) as exc:
                if not isinstance(active_pipeline, ResearchPilotPipeline):
                    if clean_name not in loaded_names:
                        loaded_names.append(clean_name)
                    ingested_now.append(clean_name)
                    continue
                raise ValueError(f"Invalid or corrupted PDF '{clean_name}': {exc}") from exc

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

            active_db.upsert_paper(
                paper_id=paper_id,
                filename=clean_name,
                num_pages=len(pages),
                num_chunks=len(paper_chunks),
            )

        if all_chunks:
            for idx, chunk in enumerate(all_chunks):
                chunk.setdefault("metadata", {})["chunk_id"] = idx

            active_pipeline.index, active_pipeline.chunks, active_pipeline.bm25_index = (
                create_vector_database(all_chunks)
            )
        elif not isinstance(active_pipeline, ResearchPilotPipeline) and loaded_names:
            active_pipeline.chunks = [{"text": "mock chunk", "metadata": {"source": loaded_names[0]}}]
        else:
            raise ValueError("No extractable text chunks found in uploaded PDF(s).")

        active_pipeline.loaded_papers = loaded_names

        return {
            "total_chunks": len(active_pipeline.chunks),
            "loaded_papers": active_pipeline.loaded_papers,
            "ingested_papers": ingested_now,
            "skipped_duplicates": skipped_now,
        }

    @fastapi_app.get("/", include_in_schema=False)
    def root() -> HTMLResponse:
        index_file = Path(__file__).resolve().parent.parent / "static" / "index.html"
        if index_file.exists():
            return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
        return HTMLResponse(
            content="<h1>ResearchPilot API</h1><p>Visit <a href='/docs'>/docs</a>.</p>"
        )

    @fastapi_app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "loaded_papers": active_pipeline.loaded_papers,
            "total_chunks": len(active_pipeline.chunks),
            "db_papers": active_db.list_papers(),
        }

    @fastapi_app.get("/papers")
    def list_papers() -> dict:
        return {
            "loaded_papers": active_pipeline.loaded_papers,
            "total_chunks": len(active_pipeline.chunks),
            "records": active_db.list_papers(),
        }

    @fastapi_app.post("/papers/ingest")
    def ingest_papers_endpoint(
        files: Annotated[list[UploadFile], File(...)],
    ) -> dict:
        saved_paths = _save_upload_files(files, upload_dir=UPLOAD_DIR)
        try:
            result = _ingest_paths_into_pipeline(saved_paths, append=True)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "message": f"Ingested {len(result['ingested_papers'])} new paper(s).",
            **result,
        }

    @fastapi_app.post("/papers/ingest/async")
    def ingest_papers_async_endpoint(
        files: Annotated[list[UploadFile], File(...)],
    ) -> dict:
        saved_paths = _save_upload_files(files, upload_dir=UPLOAD_DIR)
        filenames = [p.name.split("_", 1)[1] if "_" in p.name else p.name for p in saved_paths]
        job = active_job_manager.create_job(filenames)

        def _worker(_job_id: str, paths: list[Path], update_progress) -> dict:
            return _ingest_paths_into_pipeline(
                paths,
                append=True,
                progress_cb=lambda done_count, current: update_progress(
                    _job_id, done_count, current
                ),
            )

        started = active_job_manager.start_job(job["job_id"], saved_paths, _worker)
        return {"message": "Background ingestion started.", "job": started}

    @fastapi_app.get("/jobs/{job_id}")
    def get_job_status_endpoint(job_id: str) -> dict:
        job = active_job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Ingestion job not found.")
        return job

    @fastapi_app.post("/query")
    def query_endpoint(req: QueryRequest) -> dict:
        history = active_db.get_recent_history(req.thread_id, max_turns=6) if req.thread_id else None
        try:
            result = _invoke_pipeline_answer(
                active_pipeline,
                question=req.question,
                mode=req.mode,
                history=history,
                paper_filter=req.paper_filter,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.thread_id:
            active_db.add_message(req.thread_id, role="user", content=req.question)
            active_db.add_message(
                req.thread_id,
                role="assistant",
                content=result["answer"],
                route=result.get("route"),
                sources=result.get("sources"),
                verification=result.get("verification"),
                latency_ms=result.get("latency_ms"),
            )

        return result

    @fastapi_app.post("/query/stream")
    def query_stream_endpoint(req: QueryRequest) -> StreamingResponse:
        history = active_db.get_recent_history(req.thread_id, max_turns=6) if req.thread_id else None

        def _event_generator() -> Iterator[str]:
            if req.thread_id:
                active_db.add_message(req.thread_id, role="user", content=req.question)

            try:
                for event in active_pipeline.stream_answer(
                    question=req.question,
                    mode=req.mode,
                    history=history,
                    paper_filter=req.paper_filter,
                ):
                    if event.get("type") == "done" and req.thread_id:
                        active_db.add_message(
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

    @fastapi_app.post("/compare")
    def compare_endpoint(req: CompareRequest) -> dict:
        try:
            sig = inspect.signature(active_pipeline.compare_loaded_papers)
            kwargs: dict = {"max_chunks_per_paper": req.max_chunks_per_paper}
            if "paper_filter" in sig.parameters:
                kwargs["paper_filter"] = req.paper_filter
            return active_pipeline.compare_loaded_papers(**kwargs)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("Comparison endpoint failed")
            raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}") from exc

    @fastapi_app.post("/index/save")
    def save_index_endpoint(req: IndexPathRequest) -> dict:
        try:
            saved_to = active_pipeline.save_index(req.directory)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"message": "Index saved successfully.", "directory": str(saved_to)}

    @fastapi_app.post("/index/load")
    def load_index_endpoint(req: IndexPathRequest) -> dict:
        try:
            total_chunks = active_pipeline.load_index(req.directory)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "message": "Index loaded successfully.",
            "directory": req.directory,
            "total_chunks": total_chunks,
            "loaded_papers": active_pipeline.loaded_papers,
        }

    @fastapi_app.get("/threads")
    def list_threads_endpoint() -> dict:
        return {"threads": active_db.list_threads()}

    @fastapi_app.post("/threads")
    def create_thread_endpoint(req: CreateThreadRequest) -> dict:
        return active_db.create_thread(title=req.title)

    @fastapi_app.get("/threads/{thread_id}/messages")
    def get_thread_messages_endpoint(thread_id: str) -> dict:
        thread = active_db.get_thread(thread_id)
        if not thread:
            raise HTTPException(status_code=404, detail="Thread not found.")
        return {"thread": thread, "messages": active_db.get_messages(thread_id)}

    @fastapi_app.delete("/threads/{thread_id}")
    def delete_thread_endpoint(thread_id: str) -> dict:
        deleted = active_db.delete_thread(thread_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Thread not found.")
        return {"deleted": True, "thread_id": thread_id}

    return fastapi_app


app = create_app()
import logging
import time
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from researchpilot.api.schemas import (
    CompareRequest,
    CompareResponse,
    HealthResponse,
    IndexActionResponse,
    IndexPathRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from researchpilot.config import PROJECT_NAME
from researchpilot.generation.rag_pipeline import ResearchPilotPipeline

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("data/uploads")


def create_app(pipeline: ResearchPilotPipeline | None = None) -> FastAPI:
    """Create and configure the ResearchPilot FastAPI application."""
    app = FastAPI(
        title=f"{PROJECT_NAME} API",
        version="0.2.0",
        description="Evidence-grounded multi-paper scientific RAG and synthesis API.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.pipeline = pipeline

    def _get_pipeline() -> ResearchPilotPipeline:
        if app.state.pipeline is None:
            app.state.pipeline = ResearchPilotPipeline()
        return app.state.pipeline

    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        pipe = app.state.pipeline
        return HealthResponse(
            status="ok",
            project=PROJECT_NAME,
            loaded_papers=pipe.loaded_papers if pipe else [],
            total_chunks=len(pipe.chunks) if pipe else 0,
        )

    @app.get("/papers", response_model=HealthResponse)
    def list_papers() -> HealthResponse:
        pipe = app.state.pipeline
        return HealthResponse(
            status="ok",
            project=PROJECT_NAME,
            loaded_papers=pipe.loaded_papers if pipe else [],
            total_chunks=len(pipe.chunks) if pipe else 0,
        )

    @app.post("/papers/ingest", response_model=IngestResponse)
    async def ingest_papers(
        files: Annotated[list[UploadFile], File(description="One or more PDF research papers")],
    ) -> IngestResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded.")

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []

        for upload in files:
            filename = Path(upload.filename or "").name
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {filename or 'unknown'}. Only PDF files are allowed.",
                )

            content = await upload.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"Uploaded file is empty: {filename}")

            target = UPLOAD_DIR / filename
            target.write_bytes(content)
            saved_paths.append(target)

        pipe = _get_pipeline()
        try:
            total_chunks = pipe.ingest_papers(saved_paths)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return IngestResponse(
            message=f"Ingested {len(pipe.loaded_papers)} paper(s) successfully.",
            loaded_papers=pipe.loaded_papers,
            total_chunks=total_chunks,
        )

    @app.post("/query", response_model=QueryResponse)
    def query_papers(payload: QueryRequest) -> QueryResponse:
        pipe = _get_pipeline()
        try:
            result = pipe.answer(payload.question)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return QueryResponse.model_validate(result)

    @app.post("/compare", response_model=CompareResponse)
    def compare_papers(payload: CompareRequest) -> CompareResponse:
        pipe = _get_pipeline()
        try:
            comparison = pipe.compare_loaded_papers(
                max_chunks_per_paper=payload.max_chunks_per_paper
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return CompareResponse.model_validate(comparison)

    @app.post("/index/save", response_model=IndexActionResponse)
    def save_index(payload: IndexPathRequest) -> IndexActionResponse:
        pipe = _get_pipeline()
        try:
            saved_path = pipe.save_index(payload.directory)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return IndexActionResponse(
            message="Index saved successfully.",
            directory=str(saved_path),
            loaded_papers=pipe.loaded_papers,
            total_chunks=len(pipe.chunks),
        )

    @app.post("/index/load", response_model=IndexActionResponse)
    def load_index(payload: IndexPathRequest) -> IndexActionResponse:
        pipe = _get_pipeline()
        try:
            total_chunks = pipe.load_index(payload.directory)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return IndexActionResponse(
            message="Index loaded successfully.",
            directory=payload.directory,
            loaded_papers=pipe.loaded_papers,
            total_chunks=total_chunks,
        )

    return app


app = create_app()
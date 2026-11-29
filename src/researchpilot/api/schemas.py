from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    project: str
    loaded_papers: list[str]
    total_chunks: int


class IngestResponse(BaseModel):
    message: str
    loaded_papers: list[str]
    total_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


class SourceChunk(BaseModel):
    source: str
    page: int | None = None
    chunk_id: int
    text: str
    similarity: float | None = None
    bm25_score: float
    hybrid_score: float
    reranker_score: float


class LatencyBreakdown(BaseModel):
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    verification_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunk]
    verification: dict
    latency_ms: LatencyBreakdown


class CompareRequest(BaseModel):
    max_chunks_per_paper: int = Field(default=8, ge=1, le=20)


class CompareResponse(BaseModel):
    papers_compared: list[str]
    total_papers: int
    total_experiments: int
    columns: list[str]
    rows: list[dict[str, str]]
    markdown_table: str
    extractions: list[dict]


class IndexPathRequest(BaseModel):
    directory: str = Field(default="index_store/default", min_length=1)


class IndexActionResponse(BaseModel):
    message: str
    directory: str
    loaded_papers: list[str]
    total_chunks: int
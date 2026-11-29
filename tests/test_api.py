from pathlib import Path

from fastapi.testclient import TestClient

from researchpilot.api.main import create_app


class FakePipeline:
    """Lightweight offline pipeline stub for fast FastAPI endpoint tests."""

    def __init__(self):
        self.loaded_papers: list[str] = []
        self.chunks: list[dict] = []

    def ingest_papers(self, pdf_paths: list[str | Path]) -> int:
        self.loaded_papers = [Path(p).name for p in pdf_paths]
        self.chunks = [
            {
                "text": "Ni/Al2O3 achieved 88% CH4 conversion at 800 C.",
                "metadata": {"source": self.loaded_papers[0], "page": 2, "chunk_id": 0},
            }
        ]
        return len(self.chunks)

    def answer(self, question: str) -> dict:
        if not self.chunks:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")
        return {
            "question": question,
            "answer": "Ni/Al2O3 achieved 88% CH4 conversion at 800 C.",
            "sources": [
                {
                    "source": self.loaded_papers[0],
                    "page": 2,
                    "chunk_id": 0,
                    "text": "Ni/Al2O3 achieved 88% CH4 conversion at 800 C.",
                    "similarity": 0.91,
                    "bm25_score": 5.2,
                    "hybrid_score": 0.032,
                    "reranker_score": 0.96,
                }
            ],
            "verification": {
                "is_grounded": True,
                "grounding_score": 0.92,
                "citation_precision": 1.0,
                "valid_citations": [],
                "invalid_citations": [],
                "unverified_numbers": [],
                "warnings": [],
            },
            "latency_ms": {
                "retrieval_ms": 12.1,
                "rerank_ms": 34.5,
                "generation_ms": 210.0,
                "verification_ms": 1.4,
                "total_ms": 258.0,
            },
        }

    def compare_loaded_papers(self, max_chunks_per_paper: int = 8) -> dict:
        if not self.chunks:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")
        return {
            "papers_compared": self.loaded_papers,
            "total_papers": len(self.loaded_papers),
            "total_experiments": 1,
            "columns": ["Paper", "Catalyst"],
            "rows": [{"Paper": self.loaded_papers[0], "Catalyst": "Ni/Al2O3"}],
            "markdown_table": "| Paper | Catalyst |\n| --- | --- |\n| DRM.pdf | Ni/Al2O3 |",
            "extractions": [],
        }

    def save_index(self, save_dir: str | Path) -> Path:
        if not self.chunks:
            raise RuntimeError("No index to save.")
        return Path(save_dir)

    def load_index(self, save_dir: str | Path) -> int:
        if "missing" in str(save_dir):
            raise FileNotFoundError(f"Not found: {save_dir}")
        self.loaded_papers = ["DRM.pdf"]
        self.chunks = [{"text": "stub"}]
        return 1


def test_health_and_query_before_ingestion():
    client = TestClient(create_app(pipeline=FakePipeline()))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "X-Process-Time-Ms" in health.headers

    early_query = client.post("/query", json={"question": "What catalyst was used?"})
    assert early_query.status_code == 400


def test_rejects_non_pdf_upload():
    client = TestClient(create_app(pipeline=FakePipeline()))
    resp = client.post(
        "/papers/ingest",
        files=[("files", ("notes.txt", b"hello world", "text/plain"))],
    )
    assert resp.status_code == 400
    assert "Only PDF files are allowed" in resp.json()["detail"]


def test_ingest_query_and_compare_flow(tmp_path, monkeypatch):
    from researchpilot.api import main as api_main

    monkeypatch.setattr(api_main, "UPLOAD_DIR", tmp_path / "uploads")
    client = TestClient(create_app(pipeline=FakePipeline()))

    ingest = client.post(
        "/papers/ingest",
        files=[("files", ("DRM.pdf", b"%PDF-1.4 dummy bytes", "application/pdf"))],
    )
    assert ingest.status_code == 200
    assert ingest.json()["loaded_papers"] == ["DRM.pdf"]
    assert ingest.json()["total_chunks"] == 1

    query = client.post("/query", json={"question": "What conversion was achieved?"})
    assert query.status_code == 200
    data = query.json()
    assert data["verification"]["is_grounded"] is True
    assert data["latency_ms"]["total_ms"] == 258.0

    compare = client.post("/compare", json={"max_chunks_per_paper": 6})
    assert compare.status_code == 200
    assert compare.json()["total_experiments"] == 1
    assert "Ni/Al2O3" in compare.json()["markdown_table"]


def test_index_load_not_found_returns_404():
    client = TestClient(create_app(pipeline=FakePipeline()))
    resp = client.post("/index/load", json={"directory": "index_store/missing"})
    assert resp.status_code == 404
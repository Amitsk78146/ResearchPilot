from researchpilot.generation import rag_pipeline
from researchpilot.generation.verifier import extract_citations, verify_answer


def _cite(filename: str, page: int, label: str = "Page", chunk: int | None = None) -> str:
    chunk_part = f", Chunk: {chunk}" if chunk is not None else ""
    return "[" + f"Source: {filename}, {label} {page}{chunk_part}" + "]"


def test_extract_citations_parses_unique_refs():
    c1 = _cite("DRM.pdf", 4)
    c2 = _cite("DRM2.pdf", 7, label="p.")
    c3 = _cite("DRM.pdf", 11, label="Page:", chunk=48)
    c4 = "[" + "s41598-025-23238-x.pdf, p.1" + "]"
    text = (
        f"The Ni/Al2O3 catalyst achieved 88% conversion {c1}. "
        f"Stability was maintained for 50 h {c1}, confirmed in {c2}, "
        f"detailed in {c3}, and echoed in {c4}."
    )
    refs = extract_citations(text)
    assert len(refs) == 4
    assert refs[0].source == "DRM.pdf"
    assert refs[0].page == 4
    assert refs[1].source == "DRM2.pdf"
    assert refs[1].page == 7
    assert refs[2].source == "DRM.pdf"
    assert refs[2].page == 11
    assert refs[3].source == "s41598-025-23238-x.pdf"
    assert refs[3].page == 1


def test_verify_answer_passes_grounded_response():
    sources = [
        {
            "source": "DRM.pdf",
            "page": 4,
            "text": "The Ni/Al2O3 catalyst achieved 88% CH4 conversion at 800 C for 50 h.",
        }
    ]
    c1 = "[" + "DRM.pdf, p.4" + "]"
    answer = f"The Ni/Al2O3 catalyst achieved 88% CH4 conversion at 800 C {c1}."
    report = verify_answer(answer, sources)
    assert report.is_grounded is True
    assert report.citation_precision == 1.0
    assert report.unverified_numbers == []
    assert report.invalid_citations == []
    assert report.grounding_score >= 0.7


def test_verify_answer_flags_fabricated_citation_and_numbers():
    sources = [
        {
            "source": "DRM.pdf",
            "page": 2,
            "text": "Ni/Al2O3 achieved 75% CH4 conversion at 700 C.",
        }
    ]
    fake_cite = _cite("FakePaper.pdf", 12)
    answer = f"The catalyst achieved 99.5% CH4 conversion at 950 C {fake_cite}."
    report = verify_answer(answer, sources)
    assert report.is_grounded is False
    assert report.citation_precision == 0.0
    assert len(report.invalid_citations) == 1
    assert "99.5%" in report.unverified_numbers
    assert "950" in report.unverified_numbers
    assert len(report.warnings) >= 2


def test_pipeline_answer_returns_verification_and_latency(monkeypatch):
    class DummyReranker:
        def rerank(self, query, docs, top_k=5):
            return [{"document": docs[0], "score": 0.95}]

    pipeline = rag_pipeline.ResearchPilotPipeline(reranker=DummyReranker())
    pipeline.index = object()
    pipeline.bm25_index = object()
    pipeline.chunks = [
        {
            "text": "Ni-Co/CeO2 achieved 91% CH4 conversion at 750 C.",
            "metadata": {"source": "DRM.pdf", "page": 3, "chunk_id": 0},
        }
    ]

    monkeypatch.setattr(
        rag_pipeline,
        "search_database",
        lambda *args, **kwargs: [
            {
                "text": "Ni-Co/CeO2 achieved 91% CH4 conversion at 750 C.",
                "source": "DRM.pdf",
                "page": 3,
                "chunk_id": 0,
                "similarity": 0.92,
                "bm25_score": 4.5,
                "hybrid_score": 0.03,
            }
        ],
    )
    c1 = _cite("DRM.pdf", 3)
    monkeypatch.setattr(
        rag_pipeline,
        "generate_text",
        lambda **kwargs: f"Ni-Co/CeO2 achieved 91% CH4 conversion at 750 C {c1}.",
    )

    result = pipeline.answer("What conversion did Ni-Co/CeO2 achieve?")
    assert result["verification"]["is_grounded"] is True
    assert result["verification"]["citation_precision"] == 1.0
    assert result["latency_ms"]["total_ms"] >= 0.0
    assert "generation_ms" in result["latency_ms"]
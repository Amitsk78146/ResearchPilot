import numpy as np

from researchpilot.evaluation.metrics import (
    EvalQuestion,
    evaluate_single_query,
    format_ablation_markdown,
)
from researchpilot.evaluation.runner import run_retrieval_ablation, save_ablation_report
from researchpilot.generation.rag_pipeline import ResearchPilotPipeline
from researchpilot.retrieval import embedding_store


def _fake_embeddings(texts: list[str]) -> np.ndarray:
    vectors = []
    for text in texts:
        low = text.lower()
        vectors.append(
            [
                float("methane" in low or "ch4" in low),
                float("coke" in low or "carbon" in low),
                float("ni/al2o3" in low or "catalyst" in low),
                1.0,
            ]
        )
    return np.array(vectors, dtype="float32")


def test_evaluate_single_query_computes_hit_recall_mrr():
    item = EvalQuestion(
        id="q1",
        question="What caused deactivation?",
        expected_source="DRM.pdf",
        expected_pages=[2, 4],
        expected_keywords=["coke", "sintering"],
    )
    retrieved = [
        {"source": "DRM.pdf", "page": 1, "text": "Introduction to reforming."},
        {"source": "DRM.pdf", "page": 2, "text": "Deactivation occurs via coke formation."},
        {"source": "DRM.pdf", "page": 4, "text": "Thermal sintering reduces active sites."},
    ]
    scores = evaluate_single_query(retrieved, item, top_k=3)
    assert scores["hit"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["rr"] == 0.5
    assert scores["keyword_coverage"] == 1.0


def test_ablation_runner_and_report_export(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding_store, "generate_embeddings", _fake_embeddings)

    class DummyReranker:
        def rerank(self, query, docs, top_k=5):
            # Rank chunk mentioning "coke" first
            ordered = sorted(docs, key=lambda d: "coke" in d["text"].lower(), reverse=True)
            return [{"document": d, "score": 0.9} for d in ordered[:top_k]]

    chunks = [
        {
            "text": "General background on industrial processes.",
            "metadata": {"source": "DRM.pdf", "page": 1, "chunk_id": 0},
        },
        {
            "text": "Ni/Al2O3 deactivation is primarily driven by coke deposition.",
            "metadata": {"source": "DRM.pdf", "page": 3, "chunk_id": 1},
        },
    ]

    pipeline = ResearchPilotPipeline(reranker=DummyReranker())
    pipeline.index, pipeline.chunks, pipeline.bm25_index = (
        embedding_store.create_vector_database(chunks)
    )

    dataset = [
        EvalQuestion(
            id="q1",
            question="What drives Ni/Al2O3 deactivation?",
            expected_source="DRM.pdf",
            expected_pages=[3],
            expected_keywords=["coke"],
        )
    ]

    results = run_retrieval_ablation(pipeline, dataset, top_k=2, candidate_k=2)
    assert len(results) == 4
    assert results[-1].strategy == "Hybrid + BGE Cross-Encoder"
    assert results[-1].hit_rate_at_k == 1.0

    md = format_ablation_markdown(results)
    assert "| Retrieval Strategy | Hit@2 | Recall@2 | MRR |" in md

    json_path, md_path = save_ablation_report(results, output_dir=tmp_path / "out")
    assert json_path.exists()
    assert md_path.exists()
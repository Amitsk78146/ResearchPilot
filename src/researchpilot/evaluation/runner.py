import argparse
import json
import logging
import time
from pathlib import Path

from researchpilot.evaluation.metrics import (
    EvalQuestion,
    RetrievalMetrics,
    aggregate_metrics,
    evaluate_single_query,
    format_ablation_markdown,
)
from researchpilot.generation.rag_pipeline import ResearchPilotPipeline
from researchpilot.retrieval.embedding_store import search_database

logger = logging.getLogger(__name__)


def load_eval_dataset(dataset_path: str | Path) -> list[EvalQuestion]:
    """Load and validate a golden evaluation dataset from JSON."""
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw]


def run_retrieval_ablation(
    pipeline: ResearchPilotPipeline,
    dataset: list[EvalQuestion],
    top_k: int = 5,
    candidate_k: int = 20,
    include_reranker: bool = True,
) -> list[RetrievalMetrics]:
    """Benchmark Dense, BM25, Hybrid (RRF), and Hybrid + BGE Reranker on the same dataset."""
    if pipeline.index is None or pipeline.bm25_index is None:
        raise RuntimeError("Pipeline has no loaded index. Ingest or load an index first.")

    strategies: list[tuple[str, str, bool]] = [
        ("Dense Only (FAISS)", "dense", False),
        ("Sparse Only (BM25 + SciTerms)", "bm25", False),
        ("Hybrid (FAISS + BM25 + RRF)", "hybrid", False),
    ]
    if include_reranker:
        strategies.append(("Hybrid + BGE Cross-Encoder", "hybrid", True))

    summary: list[RetrievalMetrics] = []

    for label, mode, use_reranker in strategies:
        per_query_scores: list[dict[str, float]] = []
        latencies_ms: list[float] = []

        for item in dataset:
            t0 = time.perf_counter()
            if use_reranker:
                candidates = search_database(
                    item.question,
                    pipeline.index,
                    pipeline.chunks,
                    pipeline.bm25_index,
                    top_k=candidate_k,
                    mode="hybrid",
                )
                reranked = pipeline.reranker.rerank(item.question, candidates, top_k=top_k)
                retrieved = [entry["document"] for entry in reranked]
            else:
                retrieved = search_database(
                    item.question,
                    pipeline.index,
                    pipeline.chunks,
                    pipeline.bm25_index,
                    top_k=top_k,
                    mode=mode,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            per_query_scores.append(evaluate_single_query(retrieved, item, top_k=top_k))

        metrics = aggregate_metrics(
            strategy=label,
            top_k=top_k,
            per_query_scores=per_query_scores,
            latencies_ms=latencies_ms,
        )
        summary.append(metrics)
        logger.info(
            "%s | Hit@%d=%.2f%% | Recall@%d=%.2f%% | MRR=%.4f | Avg=%.1fms",
            label,
            top_k,
            metrics.hit_rate_at_k * 100,
            top_k,
            metrics.recall_at_k * 100,
            metrics.mrr,
            metrics.avg_latency_ms,
        )

    return summary


def save_ablation_report(
    results: list[RetrievalMetrics],
    output_dir: str | Path = "eval/results",
) -> tuple[Path, Path]:
    """Save JSON metrics and README-ready Markdown table."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "ablation_results.json"
    md_path = target / "ablation_table.md"

    json_path.write_text(
        json.dumps([r.model_dump() for r in results], indent=2),
        encoding="utf-8",
    )
    md_path.write_text(format_ablation_markdown(results), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ResearchPilot retrieval ablation study.")
    parser.add_argument("--dataset", required=True, help="Path to golden evaluation JSON file.")
    parser.add_argument("--pdfs", nargs="+", help="One or more PDF paths to ingest.")
    parser.add_argument("--index-dir", help="Optional saved index directory to load instead of PDFs.")
    parser.add_argument("--top-k", type=int, default=5, help="Evaluation cutoff K (default: 5).")
    parser.add_argument("--out-dir", default="eval/results", help="Output directory for reports.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    dataset = load_eval_dataset(args.dataset)
    pipeline = ResearchPilotPipeline()

    if args.index_dir:
        pipeline.load_index(args.index_dir)
    elif args.pdfs:
        pipeline.ingest_papers(args.pdfs)
    else:
        raise ValueError("Provide either --pdfs or --index-dir.")

    results = run_retrieval_ablation(pipeline, dataset, top_k=args.top_k)
    json_path, md_path = save_ablation_report(results, output_dir=args.out_dir)

    print("\n" + format_ablation_markdown(results))
    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved Markdown table: {md_path}")


if __name__ == "__main__":
    main()
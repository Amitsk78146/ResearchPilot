from pydantic import BaseModel, Field


class EvalQuestion(BaseModel):
    id: str
    question: str
    expected_source: str
    expected_pages: list[int] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)


class RetrievalMetrics(BaseModel):
    strategy: str
    top_k: int
    total_queries: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    keyword_coverage: float
    avg_latency_ms: float


def _is_relevant(result: dict, item: EvalQuestion) -> bool:
    """A retrieved chunk is relevant if it matches the expected source and page."""
    source_match = str(result.get("source", "")).strip().lower() == item.expected_source.lower()
    if not source_match:
        return False
    if not item.expected_pages:
        return True
    page = result.get("page")
    return page is not None and int(page) in item.expected_pages


def evaluate_single_query(results: list[dict], item: EvalQuestion, top_k: int) -> dict[str, float]:
    """Compute Hit@K, Recall@K, Reciprocal Rank, and expected keyword coverage for one query."""
    sliced = results[:top_k]

    first_relevant_rank: int | None = None
    matched_pages: set[int] = set()

    for rank, res in enumerate(sliced, start=1):
        if _is_relevant(res, item):
            if first_relevant_rank is None:
                first_relevant_rank = rank
            if res.get("page") is not None:
                matched_pages.add(int(res["page"]))

    hit = 1.0 if first_relevant_rank is not None else 0.0
    rr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0

    if item.expected_pages:
        expected_set = set(item.expected_pages)
        recall = len(matched_pages & expected_set) / len(expected_set)
    else:
        recall = hit

    if item.expected_keywords:
        combined_text = " ".join(str(r.get("text", "")).lower() for r in sliced)
        kw_hits = sum(1 for kw in item.expected_keywords if kw.lower() in combined_text)
        keyword_cov = kw_hits / len(item.expected_keywords)
    else:
        keyword_cov = 1.0

    return {
        "hit": hit,
        "recall": recall,
        "rr": rr,
        "keyword_coverage": keyword_cov,
    }


def aggregate_metrics(
    strategy: str,
    top_k: int,
    per_query_scores: list[dict[str, float]],
    latencies_ms: list[float],
) -> RetrievalMetrics:
    """Aggregate per-query retrieval metrics into a summary object."""
    n = len(per_query_scores)
    if n == 0:
        return RetrievalMetrics(
            strategy=strategy,
            top_k=top_k,
            total_queries=0,
            hit_rate_at_k=0.0,
            recall_at_k=0.0,
            mrr=0.0,
            keyword_coverage=0.0,
            avg_latency_ms=0.0,
        )

    return RetrievalMetrics(
        strategy=strategy,
        top_k=top_k,
        total_queries=n,
        hit_rate_at_k=round(sum(q["hit"] for q in per_query_scores) / n, 4),
        recall_at_k=round(sum(q["recall"] for q in per_query_scores) / n, 4),
        mrr=round(sum(q["rr"] for q in per_query_scores) / n, 4),
        keyword_coverage=round(sum(q["keyword_coverage"] for q in per_query_scores) / n, 4),
        avg_latency_ms=round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
    )


def format_ablation_markdown(results: list[RetrievalMetrics]) -> str:
    """Render a portfolio-ready Markdown benchmark table for README.md."""
    if not results:
        return "No evaluation results available."

    k = results[0].top_k
    lines = [
        f"| Retrieval Strategy | Hit@{k} | Recall@{k} | MRR | Keyword Coverage | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in results:
        lines.append(
            f"| {row.strategy} | {row.hit_rate_at_k:.2%} | {row.recall_at_k:.2%} | "
            f"{row.mrr:.4f} | {row.keyword_coverage:.2%} | {row.avg_latency_ms:.1f} |"
        )
    return "\n".join(lines)
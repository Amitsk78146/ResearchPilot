import argparse
import inspect
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from researchpilot.evaluation.metrics import EvalQuestion
from researchpilot.generation.llm_backend import generate_text

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a scientific benchmark creator for a RAG evaluation suite.
Given an excerpt from a chemical engineering research paper, write ONE specific,
self-contained technical question that can be answered directly from the excerpt.

Rules:
1. Return ONLY a valid JSON object with keys: "question" (string) and "expected_keywords" (list of 2-4 exact technical terms or numbers that appear in the excerpt).
2. Do NOT mention "the excerpt", "the text", or "this passage" in the question.
3. Prefer questions about catalysts, reaction conditions, temperatures, mechanisms, stability, or conversion metrics."""


def _score_chunk(chunk: dict) -> float:
    """Rank chunks by scientific signal while excluding References."""
    meta = chunk.get("metadata", {})
    text = chunk.get("text", "")
    section = str(meta.get("section", "")).lower()

    if len(text) < 200 or "reference" in section:
        return -10.0

    score = 0.0
    if meta.get("is_table"):
        score += 4.0
    if any(k in section for k in ("result", "discussion", "experimental", "method", "abstract")):
        score += 2.5

    num_hits = len(re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|°c|c|k|h|hr|atm|bar|ml)\b", text.lower()))
    score += min(num_hits, 6) * 0.6
    return score


def _select_diverse_chunks(chunks: list[dict], per_paper: int) -> list[dict]:
    """Pick up to `per_paper` high-signal chunks per paper from distinct pages."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for chunk in chunks:
        source = str(chunk.get("metadata", {}).get("source", "unknown"))
        grouped[source].append(chunk)

    selected: list[dict] = []
    for source, paper_chunks in sorted(grouped.items()):
        ranked = sorted(paper_chunks, key=_score_chunk, reverse=True)
        seen_pages: set[int] = set()
        picked = 0

        for chunk in ranked:
            if _score_chunk(chunk) < 0:
                continue
            page = chunk.get("metadata", {}).get("page")
            if page is None or int(page) in seen_pages:
                continue
            seen_pages.add(int(page))
            selected.append(chunk)
            picked += 1
            if picked >= per_paper:
                break

        logger.info("Selected %d distinct-page chunks from %s", picked, source)

    return selected


def _parse_json(raw: str) -> dict:
    cleaned = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _call_llm(prompt: str) -> str:
    """Call generate_text with json_mode if supported by the current llm_backend."""
    kwargs: dict = {
        "prompt": prompt,
        "system_prompt": _SYSTEM_PROMPT,
        "max_tokens": 220,
        "num_ctx": 2048,
        "temperature": 0.2,
    }
    if "json_mode" in inspect.signature(generate_text).parameters:
        kwargs["json_mode"] = True
    return generate_text(**kwargs)


def build_dataset(index_dir: str | Path, output_path: str | Path, per_paper: int = 6) -> Path:
    """Generate a grounded EvalQuestion dataset from a persisted index."""
    chunks_path = Path(index_dir) / "chunks.json"
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"chunks.json not found in {index_dir}. Click 'Save Index' in the Streamlit sidebar first."
        )

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    sampled = _select_diverse_chunks(chunks, per_paper=per_paper)
    if not sampled:
        raise RuntimeError(
            f"No eligible chunks found in {chunks_path} (loaded {len(chunks)} total chunks)."
        )

    dataset: list[dict] = []
    last_error: str | None = None

    for idx, chunk in enumerate(sampled, start=1):
        meta = chunk.get("metadata", {})
        source = str(meta.get("source", "unknown"))
        page = int(meta.get("page", 1))
        text = chunk["text"]

        prompt = (
            f"PAPER: {source} (Page {page})\n\n"
            f"EXCERPT:\n{text[:1400]}\n\n"
            'Return JSON: {"question": "...", "expected_keywords": ["term1", "term2", "term3"]}'
        )

        try:
            raw = _call_llm(prompt)
            parsed = _parse_json(raw)
            question = str(parsed.get("question") or parsed.get("Question") or "").strip()
            raw_keywords = parsed.get("expected_keywords") or parsed.get("keywords") or []
            if not question:
                last_error = f"Empty question in LLM response: {raw[:120]}"
                continue

            text_lower = text.lower()
            verified_keywords = [
                str(kw).strip()
                for kw in raw_keywords
                if str(kw).strip() and str(kw).strip().lower() in text_lower
            ][:4]

            item = EvalQuestion(
                id=f"q{len(dataset) + 1}",
                question=question,
                expected_source=source,
                expected_pages=[page],
                expected_keywords=verified_keywords,
            )
            dataset.append(item.model_dump())
            logger.info("[%d/%d] %s p.%d -> %s", idx, len(sampled), source, page, question)
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Skipped chunk %d (%s p.%d): %s", idx, source, page, last_error)

    if not dataset:
        raise RuntimeError(
            f"Generated 0 questions out of {len(sampled)} chunks. "
            f"Make sure Ollama is running. Last error: {last_error}"
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d benchmark questions to %s", len(dataset), out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a golden RAG evaluation dataset from saved chunks."
    )
    parser.add_argument(
        "--index-dir", default="index_store/default", help="Directory containing chunks.json."
    )
    parser.add_argument("--output", default="eval/golden_dataset.json", help="Output JSON path.")
    parser.add_argument(
        "--per-paper", type=int, default=6, help="Questions to generate per paper (default: 6)."
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_dataset(args.index_dir, args.output, per_paper=args.per_paper)


if __name__ == "__main__":
    main()
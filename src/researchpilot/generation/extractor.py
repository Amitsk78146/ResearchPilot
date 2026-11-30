import json
import logging
import re

from pydantic import BaseModel, Field, ValidationError

from researchpilot.generation.llm_backend import generate_text

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM_PROMPT = """You are a scientific data extraction engine.
Extract experimental parameters ONLY from the provided research paper excerpts.

Rules:
1. Return ONLY a valid JSON object matching the exact schema requested.
2. If a field is not explicitly reported in the excerpts, set it to null.
3. Never fabricate experimental values or page numbers.
4. Keep strings concise (under 15 words)."""

_SCHEMA_GUIDE = """{
  "title": "string or null",
  "objective": "1 sentence objective or null",
  "methodology": "short method summary or null",
  "experiments": [
    {
      "catalyst": "catalyst formula (e.g. Ni/Al2O3)",
      "reaction_system": "e.g. Dry Reforming of Methane or null",
      "temperature": "e.g. 750 C or null",
      "pressure": "e.g. 1 atm or null",
      "ghsv": "e.g. 30,000 mL/(g*h) or null",
      "feed_ratio": "e.g. CH4:CO2 = 1:1 or null",
      "ch4_conversion": "e.g. 85.2% or null",
      "co2_conversion": "e.g. 89.0% or null",
      "h2_co_ratio": "e.g. 0.92 or null",
      "stability": "e.g. 50 h or null",
      "key_finding": "short quantitative takeaway or null",
      "evidence_pages": [1, 2]
    }
  ],
  "limitations": ["short limitation"]
}"""


class ExperimentRecord(BaseModel):
    catalyst: str = "Not specified"
    reaction_system: str | None = None
    temperature: str | None = None
    pressure: str | None = None
    ghsv: str | None = None
    feed_ratio: str | None = None
    ch4_conversion: str | None = None
    co2_conversion: str | None = None
    h2_co_ratio: str | None = None
    stability: str | None = None
    key_finding: str | None = None
    evidence_pages: list[int] = Field(default_factory=list)


class PaperExtraction(BaseModel):
    paper_id: str
    source: str
    title: str | None = None
    objective: str | None = None
    methodology: str | None = None
    experiments: list[ExperimentRecord] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _parse_json_payload(raw_text: str) -> dict:
    """Extract and parse the first JSON object from an LLM response."""
    cleaned = raw_text.strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    return json.loads(cleaned)


def _score_chunk_for_extraction(chunk: dict) -> float:
    """Prioritize tables, results/experimental sections, and quantitative chunks."""
    meta = chunk.get("metadata", {})
    text = chunk.get("text", "")
    section = str(meta.get("section", "")).lower()

    score = 0.0
    if meta.get("is_table"):
        score += 5.0
    if any(k in section for k in ("result", "discussion", "experimental", "method", "abstract")):
        score += 3.0
    if "reference" in section:
        score -= 5.0

    num_hits = len(re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|°c|c|k|h|hr|atm|bar|ml)\b", text.lower()))
    score += min(num_hits, 8) * 0.5
    return score


def select_extraction_chunks(chunks: list[dict], max_chunks: int = 4) -> list[dict]:
    """Select the highest-signal chunks for structured scientific extraction."""
    ranked = sorted(chunks, key=_score_chunk_for_extraction, reverse=True)
    selected = ranked[:max_chunks]
    return sorted(
        selected,
        key=lambda c: (
            int(c.get("metadata", {}).get("page", 0)),
            int(c.get("metadata", {}).get("chunk_id", 0)),
        ),
    )


def extract_paper_record(
    source: str,
    chunks: list[dict],
    max_chunks: int = 4,
) -> PaperExtraction:
    """Extract a validated PaperExtraction schema from a single paper's chunks."""
    if not chunks:
        return PaperExtraction(paper_id="unknown", source=source)

    paper_id = str(chunks[0].get("metadata", {}).get("paper_id", "unknown"))
    selected = select_extraction_chunks(chunks, max_chunks=max_chunks)

    excerpt_blocks = []
    for chunk in selected:
        meta = chunk.get("metadata", {})
        page = meta.get("page", "?")
        section = meta.get("section", "General")
        snippet = chunk["text"][:900]
        excerpt_blocks.append(f"[Page {page} | Section: {section}]\n{snippet}")

    prompt = (
        f"PAPER FILENAME: {source}\n\n"
        f"TARGET JSON SCHEMA:\n{_SCHEMA_GUIDE}\n\n"
        f"PAPER EXCERPTS:\n" + "\n\n".join(excerpt_blocks) + "\n\n"
        "Return ONLY the JSON object."
    )

    raw_response = generate_text(
        prompt=prompt,
        system_prompt=_EXTRACTION_SYSTEM_PROMPT,
        max_tokens=600,
        num_ctx=4096,
        temperature=0.1,
        response_format="json",
    )

    try:
        payload = _parse_json_payload(raw_response)
        payload["paper_id"] = paper_id
        payload["source"] = source
        return PaperExtraction.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        logger.warning("Structured extraction fallback for %s: %s", source, exc)
        return PaperExtraction(
            paper_id=paper_id,
            source=source,
            limitations=[f"Automatic JSON extraction failed: {exc}"],
        )
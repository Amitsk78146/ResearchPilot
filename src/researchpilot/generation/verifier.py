import re

from pydantic import BaseModel, Field

_CITATION_PATTERN = re.compile(
    r"\[\s*Source\s*:\s*([^,\]]+?)\s*,\s*(?:Page|p\.?)\s*:?\s*(\d+)[^\]]*\]",
    re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?(?!\w)")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "from",
    "this",
    "were",
    "was",
    "are",
    "have",
    "has",
    "had",
    "not",
    "but",
    "can",
    "may",
    "also",
    "into",
    "than",
    "then",
    "they",
    "their",
    "there",
    "which",
    "using",
    "used",
    "based",
    "paper",
    "source",
    "page",
    "chunk",
    "evidence",
    "reported",
    "findings",
}


class CitationRef(BaseModel):
    source: str
    page: int


class VerificationReport(BaseModel):
    is_grounded: bool
    grounding_score: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    valid_citations: list[CitationRef] = Field(default_factory=list)
    invalid_citations: list[CitationRef] = Field(default_factory=list)
    unverified_numbers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def extract_citations(text: str) -> list[CitationRef]:
    """Extract unique inline source/page citations from generated text."""
    citations: list[CitationRef] = []
    seen: set[tuple[str, int]] = set()

    for match in _CITATION_PATTERN.finditer(text):
        source = match.group(1).strip()
        page = int(match.group(2))
        key = (source.lower(), page)
        if key not in seen:
            seen.add(key)
            citations.append(CitationRef(source=source, page=page))

    return citations


def _content_tokens(text: str) -> set[str]:
    """Extract meaningful lowercase tokens for lexical overlap checking."""
    words = re.findall(r"[a-z0-9]+(?:[./+-][a-z0-9]+)*", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _extract_numbers(text: str) -> set[str]:
    """Extract numeric values while ignoring page and chunk numbers inside citation tags."""
    cleaned = _CITATION_PATTERN.sub("", text)
    return set(_NUMBER_PATTERN.findall(cleaned))


def verify_answer(answer_text: str, retrieved_sources: list[dict]) -> VerificationReport:
    """Verify citations, numerical claims, and lexical grounding against retrieved chunks."""
    if not answer_text.strip() or not retrieved_sources:
        return VerificationReport(
            is_grounded=False,
            grounding_score=0.0,
            citation_precision=0.0,
            warnings=["No answer text or retrieved sources available for verification."],
        )

    warnings: list[str] = []

    # 1. Build lookup of valid (source, page) pairs from retrieved chunks
    valid_pairs: set[tuple[str, int]] = set()
    for src in retrieved_sources:
        name = str(src.get("source", "")).strip().lower()
        page = src.get("page")
        if name and page is not None:
            valid_pairs.add((name, int(page)))

    # 2. Validate extracted citations
    extracted = extract_citations(answer_text)
    valid_citations: list[CitationRef] = []
    invalid_citations: list[CitationRef] = []

    for ref in extracted:
        if (ref.source.lower(), ref.page) in valid_pairs:
            valid_citations.append(ref)
        else:
            invalid_citations.append(ref)

    if not extracted:
        citation_precision = 0.0
        warnings.append("No inline citations found in the generated answer.")
    else:
        citation_precision = len(valid_citations) / len(extracted)
        if invalid_citations:
            bad = ", ".join(f"{c.source} p.{c.page}" for c in invalid_citations)
            warnings.append(f"Fabricated or unretrieved citations detected: {bad}")

    # 3. Check quantitative/numerical grounding
    context_text = "\n".join(str(src.get("text", "")) for src in retrieved_sources)
    context_numbers = set(_NUMBER_PATTERN.findall(context_text))
    answer_numbers = _extract_numbers(answer_text)

    # Normalize trailing '%' so "85%" matches "85" in tables
    normalized_context_nums = {n.rstrip("%") for n in context_numbers}
    unverified_numbers = sorted(
        num for num in answer_numbers if num.rstrip("%") not in normalized_context_nums
    )
    if unverified_numbers:
        warnings.append(
            f"Numbers not found in retrieved excerpts: {', '.join(unverified_numbers)}"
        )

    # 4. Lexical overlap between answer content and retrieved excerpts
    answer_without_citations = _CITATION_PATTERN.sub("", answer_text)
    answer_tokens = _content_tokens(answer_without_citations)
    context_tokens = _content_tokens(context_text)

    lexical_overlap = (
        len(answer_tokens & context_tokens) / len(answer_tokens) if answer_tokens else 0.0
    )

    # 5. Numeric consistency ratio
    numeric_score = (
        1.0 - (len(unverified_numbers) / len(answer_numbers)) if answer_numbers else 1.0
    )

    # Weighted grounding score (citations 40%, lexical support 35%, numbers 25%)
    grounding_score = round(
        (0.40 * citation_precision) + (0.35 * lexical_overlap) + (0.25 * numeric_score),
        4,
    )
    is_grounded = (
        len(invalid_citations) == 0
        and len(unverified_numbers) == 0
        and grounding_score >= 0.5
    )

    return VerificationReport(
        is_grounded=is_grounded,
        grounding_score=grounding_score,
        citation_precision=round(citation_precision, 4),
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        unverified_numbers=unverified_numbers,
        warnings=warnings,
    )
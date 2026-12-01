import re
from dataclasses import dataclass, field


@dataclass
class CitationRef:
    source: str
    page: int


@dataclass
class VerificationReport:
    is_grounded: bool
    grounding_score: float
    citation_precision: float
    valid_citations: list[CitationRef] = field(default_factory=list)
    invalid_citations: list[CitationRef] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


_FULL_CITE_RE = re.compile(
    r"\]+?),\s*(?:Page|p\.?)\s*:?\s*(\d+)(?:\s*,\s*Chunk\s*:?\s*\d+)?\]",
    re.IGNORECASE,
)
_SHORT_CITE_RE = re.compile(
    r"\[([^\[\]]+?\.pdf),\s*(?:Page|p\.?)\s*:?\s*(\d+)(?:\s*,\s*Chunk\s*:?\s*\d+)?\]",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?(?![\w%])")


def extract_citations(answer: str) -> list[CitationRef]:
    """Extract unique (source, page) citations from an answer in order of appearance."""
    seen: set[tuple[str, int]] = set()
    refs: list[CitationRef] = []

    matches: list[tuple[int, str, int]] = []
    for m in _FULL_CITE_RE.finditer(answer):
        matches.append((m.start(), m.group(1).strip(), int(m.group(2))))
    for m in _SHORT_CITE_RE.finditer(answer):
        src = m.group(1).strip()
        if src.lower().startswith("source:"):
            continue
        matches.append((m.start(), src, int(m.group(2))))

    matches.sort(key=lambda item: item[0])
    for _, src, page in matches:
        key = (src.lower(), page)
        if key not in seen:
            seen.add(key)
            refs.append(CitationRef(source=src, page=page))

    return refs


def _strip_citations_and_formulas(text: str) -> str:
    """Remove citation brackets and chemical formula subscripts before numeric auditing."""
    cleaned = _FULL_CITE_RE.sub(" ", text)
    cleaned = _SHORT_CITE_RE.sub(" ", cleaned)
    # Remove alphanumeric/chemical tokens containing digits (e.g., CH4, Al2O3, CO2, NiO, s41598)
    cleaned = re.sub(r"\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]+\b", " ", cleaned)
    return cleaned


def verify_answer(answer: str, sources: list[dict]) -> VerificationReport:
    """Verify inline citations and numeric claims against retrieved source chunks."""
    if not answer.strip():
        return VerificationReport(
            is_grounded=False,
            grounding_score=0.0,
            citation_precision=0.0,
            warnings=["Empty answer generated."],
        )

    valid_pairs: set[tuple[str, int]] = set()
    evidence_texts: list[str] = []
    for src in sources:
        s_name = str(src.get("source", "")).strip().lower()
        page_val = src.get("page")
        if s_name and page_val is not None:
            try:
                valid_pairs.add((s_name, int(page_val)))
            except (TypeError, ValueError):
                pass
        if src.get("text"):
            evidence_texts.append(str(src["text"]))

    combined_evidence = _strip_citations_and_formulas(" ".join(evidence_texts)).lower()

    refs = extract_citations(answer)
    valid_citations: list[CitationRef] = []
    invalid_citations: list[CitationRef] = []
    warnings: list[str] = []

    for ref in refs:
        if (ref.source.lower(), ref.page) in valid_pairs:
            valid_citations.append(ref)
        else:
            invalid_citations.append(ref)

    if not refs:
        citation_precision = 0.0
        warnings.append("No inline citations found in the generated answer.")
    else:
        citation_precision = len(valid_citations) / len(refs)
        if invalid_citations:
            bad_str = ", ".join(f"{c.source} p.{c.page}" for c in invalid_citations)
            warnings.append(f"Unverified or fabricated citations detected: {bad_str}")

    cleaned_answer = _strip_citations_and_formulas(answer).lower()
    answer_numbers = sorted(set(_NUMBER_RE.findall(cleaned_answer)))
    unverified_numbers = [
        num for num in answer_numbers if num.lower() not in combined_evidence
    ]
    if unverified_numbers:
        warnings.append(f"Numbers not found in retrieved excerpts: {', '.join(unverified_numbers)}")

    cite_component = citation_precision * 0.5
    num_component = (
        0.5 if not answer_numbers else max(0.0, (len(answer_numbers) - len(unverified_numbers)) / len(answer_numbers)) * 0.5
    )
    grounding_score = round(cite_component + num_component, 3)
    is_grounded = (
        len(refs) > 0
        and len(invalid_citations) == 0
        and len(unverified_numbers) == 0
        and grounding_score >= 0.7
    )

    return VerificationReport(
        is_grounded=is_grounded,
        grounding_score=grounding_score,
        citation_precision=round(citation_precision, 3),
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        unverified_numbers=unverified_numbers,
        warnings=warnings,
    )
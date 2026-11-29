import re

_SECTION_PATTERN = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)?"
    r"(abstract|introduction|background|related work|literature review|"
    r"materials and methods|experimental(?:\s+section)?|methodology|methods|"
    r"results(?:\s+and\s+discussion)?|discussion|conclusions?|summary|"
    r"acknowledgements?|references)\s*$",
    re.IGNORECASE,
)


def _detect_section_heading(line: str) -> str | None:
    """Detect common scientific paper section headings."""
    stripped = re.sub(r"\s+", " ", line).strip()
    if not stripped or len(stripped) > 65:
        return None
    # Headings should start with a number or uppercase letter
    if not (stripped[0].isdigit() or stripped[0].isupper()):
        return None
    if _SECTION_PATTERN.match(stripped):
        return stripped
    return None


def _split_oversized_unit(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a long block by sentence boundaries, falling back to character windows."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            step = max(1, chunk_size - overlap)
            for start in range(0, len(sentence), step):
                piece = sentence[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap > 0 and current else ""
            current = f"{tail} {sentence}".strip() if tail else sentence

    if current.strip():
        chunks.append(current.strip())

    return chunks


def _chunk_prose(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Pack paragraphs into chunks up to chunk_size with overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_oversized_unit(para, chunk_size, overlap))
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap > 0 and current else ""
            current = f"{tail}\n\n{para}".strip() if tail else para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def create_chunks(
    extracted_pages: list[dict],
    source: str = "unknown",
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict]:
    """Create metadata-rich prose chunks and intact Markdown table chunks."""
    chunks: list[dict] = []
    chunk_id = 0
    current_section = "General"

    for page in extracted_pages:
        page_number = page["page"]
        paper_id = page.get("paper_id", "unknown")
        text = page.get("text", "")
        tables = page.get("tables", [])

        # Update active section heading if one appears on this page
        for line in text.splitlines():
            heading = _detect_section_heading(line)
            if heading:
                current_section = heading

        # 1. Chunk prose cleanly
        if text.strip():
            for chunk_text in _chunk_prose(text, chunk_size=chunk_size, overlap=overlap):
                chunks.append(
                    {
                        "text": chunk_text,
                        "metadata": {
                            "paper_id": paper_id,
                            "source": source,
                            "page": page_number,
                            "chunk_id": chunk_id,
                            "section": current_section,
                            "is_table": False,
                        },
                    }
                )
                chunk_id += 1

        # 2. Keep each extracted table intact as its own chunk
        for table_idx, table_md in enumerate(tables, start=1):
            if table_md.strip():
                table_text = f"[Table {table_idx} | Section: {current_section}]\n{table_md}"
                chunks.append(
                    {
                        "text": table_text,
                        "metadata": {
                            "paper_id": paper_id,
                            "source": source,
                            "page": page_number,
                            "chunk_id": chunk_id,
                            "section": current_section,
                            "is_table": True,
                        },
                    }
                )
                chunk_id += 1

    return chunks
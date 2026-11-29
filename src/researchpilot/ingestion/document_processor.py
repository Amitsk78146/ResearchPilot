import hashlib
import logging
import re
from pathlib import Path

import pymupdf as fitz

logger = logging.getLogger(__name__)


def compute_file_hash(pdf_path: str | Path) -> str:
    """Return a short 12-character SHA-256 hash to uniquely identify a PDF."""
    hasher = hashlib.sha256()
    with Path(pdf_path).open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()[:12]


def _clean_text(text: str) -> str:
    """Fix PDF hyphenation artifacts and normalize excessive whitespace."""
    # Rejoin words split across line breaks (e.g., "cata-\nlyst" -> "catalyst")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Collapse 3+ newlines into paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_valid_table(rows: list[list[str]]) -> bool:
    """Reject false-positive tables from watermarks, headers, or figure labels."""
    if len(rows) < 2:
        return False

    non_empty = [cell for row in rows for cell in row if cell]
    if len(non_empty) < 4:
        return False

    # Reject spaced-out vertical/watermark text (e.g. "P R O", "d D E T C")
    tokens = [tok for cell in non_empty for tok in cell.split()]
    if not tokens:
        return False

    single_char_ratio = sum(1 for tok in tokens if len(tok) == 1) / len(tokens)
    return single_char_ratio <= 0.5


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted table cells into a clean Markdown table."""
    cleaned_rows = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if not _is_valid_table(cleaned_rows):
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]

    return "\n".join([header, separator, *body])


def _extract_page_prose_excluding_tables(page: fitz.Page, table_rects: list[fitz.Rect]) -> str:
    """Extract text blocks while skipping blocks that fall inside detected tables."""
    if not table_rects:
        return _clean_text(page.get_text("text"))

    blocks = page.get_text("blocks")
    prose_parts: list[str] = []

    for block in blocks:
        # block format: (x0, y0, x1, y1, text, block_no, block_type)
        if block[6] != 0:  # skip non-text blocks (images)
            continue
        block_rect = fitz.Rect(block[:4])
        if any(block_rect.intersects(t_rect) for t_rect in table_rects):
            continue
        prose_parts.append(block[4])

    return _clean_text("\n".join(prose_parts))


def extract_text_from_pdf(pdf_path: str | Path) -> list[dict]:
    """Extract cleaned prose and Markdown tables page-by-page from a PDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    paper_id = compute_file_hash(path)
    extracted_pages: list[dict] = []

    with fitz.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            markdown_tables: list[str] = []
            table_rects: list[fitz.Rect] = []

            try:
                detected = page.find_tables()
                for table in detected.tables:
                    md = _table_to_markdown(table.extract())
                    if md:
                        markdown_tables.append(md)
                        table_rects.append(fitz.Rect(table.bbox))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Table extraction skipped on page %d of %s: %s",
                    page_number,
                    path.name,
                    exc,
                )

            prose_text = _extract_page_prose_excluding_tables(page, table_rects)

            extracted_pages.append(
                {
                    "paper_id": paper_id,
                    "page": page_number,
                    "text": prose_text,
                    "tables": markdown_tables,
                }
            )

    logger.info("Extracted %d pages from %s (paper_id=%s)", len(extracted_pages), path.name, paper_id)
    return extracted_pages
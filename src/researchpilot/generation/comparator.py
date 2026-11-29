import csv
from pathlib import Path

from researchpilot.generation.extractor import PaperExtraction

COMPARISON_COLUMNS = [
    "Paper",
    "Catalyst",
    "Temperature",
    "GHSV",
    "CH4 Conversion",
    "CO2 Conversion",
    "H2/CO Ratio",
    "Stability",
    "Key Finding",
    "Pages",
]


def _fmt(value: str | None) -> str:
    """Format optional fields cleanly for table display."""
    if value is None or not str(value).strip():
        return "—"
    return str(value).replace("|", "/").replace("\n", " ").strip()


def build_comparison_rows(extractions: list[PaperExtraction]) -> list[dict[str, str]]:
    """Flatten multiple PaperExtraction objects into uniform comparison rows."""
    rows: list[dict[str, str]] = []

    for paper in extractions:
        if not paper.experiments:
            rows.append(
                {
                    "Paper": paper.source,
                    "Catalyst": "Not reported",
                    "Temperature": "—",
                    "GHSV": "—",
                    "CH4 Conversion": "—",
                    "CO2 Conversion": "—",
                    "H2/CO Ratio": "—",
                    "Stability": "—",
                    "Key Finding": _fmt(paper.objective),
                    "Pages": "—",
                }
            )
            continue

        for exp in paper.experiments:
            pages_str = (
                ", ".join(f"p.{p}" for p in sorted(set(exp.evidence_pages)))
                if exp.evidence_pages
                else "—"
            )
            rows.append(
                {
                    "Paper": paper.source,
                    "Catalyst": _fmt(exp.catalyst),
                    "Temperature": _fmt(exp.temperature),
                    "GHSV": _fmt(exp.ghsv),
                    "CH4 Conversion": _fmt(exp.ch4_conversion),
                    "CO2 Conversion": _fmt(exp.co2_conversion),
                    "H2/CO Ratio": _fmt(exp.h2_co_ratio),
                    "Stability": _fmt(exp.stability),
                    "Key Finding": _fmt(exp.key_finding),
                    "Pages": pages_str,
                }
            )

    return rows


def to_markdown_table(extractions: list[PaperExtraction]) -> str:
    """Render a side-by-side Markdown comparison table across papers."""
    rows = build_comparison_rows(extractions)
    if not rows:
        return "No papers available for comparison."

    header = "| " + " | ".join(COMPARISON_COLUMNS) + " |"
    separator = "| " + " | ".join(["---"] * len(COMPARISON_COLUMNS)) + " |"
    body = [
        "| " + " | ".join(row[col] for col in COMPARISON_COLUMNS) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def export_comparison_csv(
    extractions: list[PaperExtraction],
    output_path: str | Path,
) -> Path:
    """Export the multi-paper comparison matrix to a UTF-8 CSV file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = build_comparison_rows(extractions)

    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return target


def compare_papers(extractions: list[PaperExtraction]) -> dict:
    """Build a complete structured comparison payload for API/UI consumption."""
    rows = build_comparison_rows(extractions)
    markdown_table = to_markdown_table(extractions)
    total_experiments = sum(len(p.experiments) for p in extractions)

    return {
        "papers_compared": [p.source for p in extractions],
        "total_papers": len(extractions),
        "total_experiments": total_experiments,
        "columns": COMPARISON_COLUMNS,
        "rows": rows,
        "markdown_table": markdown_table,
        "extractions": [p.model_dump() for p in extractions],
    }
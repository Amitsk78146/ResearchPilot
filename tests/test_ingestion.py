from researchpilot.ingestion.document_processor import (
    _clean_text,
    _is_valid_table,
    _table_to_markdown,
)
from researchpilot.ingestion.text_chunker import _detect_section_heading, create_chunks


def test_clean_text_repairs_hyphenation():
    raw = "The cata-\nlyst achieved 85% con-\nversion.\n\n\n\nNext paragraph."
    cleaned = _clean_text(raw)
    assert "catalyst" in cleaned
    assert "conversion" in cleaned
    assert "\n\n\n" not in cleaned


def test_rejects_watermark_table_and_accepts_real_table():
    watermark = [["b", "O F"], ["d D E T C", "P R O"]]
    assert not _is_valid_table(watermark)
    assert _table_to_markdown(watermark) == ""

    real_table = [
        ["Catalyst", "Temp (C)", "CH4 Conversion (%)"],
        ["Ni/Al2O3", "750", "82.4"],
        ["Ni-Co/CeO2", "750", "91.2"],
    ]
    md = _table_to_markdown(real_table)
    assert "| Catalyst | Temp (C) | CH4 Conversion (%) |" in md
    assert "| Ni-Co/CeO2 | 750 | 91.2 |" in md


def test_section_heading_detection():
    assert _detect_section_heading("1\u2002 Introduction") == "1 Introduction"
    assert _detect_section_heading("3.2 Results and Discussion") == "3.2 Results and Discussion"
    assert _detect_section_heading("results") is None


def test_create_chunks_keeps_tables_intact_and_tracks_sections():
    pages = [
        {
            "paper_id": "abc123def456",
            "page": 1,
            "text": "1 Introduction\n\nDry reforming of methane converts CH4 and CO2 into syngas.",
            "tables": ["| Catalyst | Temp |\n| --- | --- |\n| Ni/Al2O3 | 800 C |"],
        }
    ]
    chunks = create_chunks(pages, source="DRM.pdf", chunk_size=500, overlap=50)
    assert len(chunks) == 2

    prose, table = chunks[0], chunks[1]
    assert prose["metadata"]["is_table"] is False
    assert prose["metadata"]["section"] == "1 Introduction"
    assert prose["metadata"]["paper_id"] == "abc123def456"

    assert table["metadata"]["is_table"] is True
    assert "| Ni/Al2O3 | 800 C |" in table["text"]
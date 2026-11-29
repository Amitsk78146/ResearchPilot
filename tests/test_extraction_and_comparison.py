import json

from researchpilot.generation import extractor, rag_pipeline
from researchpilot.generation.comparator import (
    compare_papers,
    export_comparison_csv,
    to_markdown_table,
)
from researchpilot.generation.extractor import (
    ExperimentRecord,
    PaperExtraction,
    _parse_json_payload,
    extract_paper_record,
)


def test_parse_json_payload_handles_fenced_and_noisy_output():
    raw = 'Here is the JSON:\n```json\n{"title": "DRM Study", "experiments": []}\n```'
    parsed = _parse_json_payload(raw)
    assert parsed["title"] == "DRM Study"
    assert parsed["experiments"] == []


def test_extract_paper_record_validates_schema(monkeypatch):
    fake_json = json.dumps(
        {
            "title": "Ni-Co Catalysts for DRM",
            "objective": "Improve coke resistance in dry reforming of methane.",
            "methodology": "Wetness impregnation followed by fixed-bed testing.",
            "experiments": [
                {
                    "catalyst": "Ni-Co/CeO2",
                    "reaction_system": "Dry Reforming of Methane",
                    "temperature": "750 C",
                    "ghsv": "30,000 mL/(g*h)",
                    "ch4_conversion": "91.2%",
                    "co2_conversion": "94.0%",
                    "h2_co_ratio": "0.95",
                    "stability": "100 h",
                    "key_finding": "Minimal carbon deposition over 100 h.",
                    "evidence_pages": [4, 5],
                }
            ],
            "limitations": ["Tested only at atmospheric pressure."],
        }
    )

    monkeypatch.setattr(extractor, "generate_text", lambda **kwargs: fake_json)

    chunks = [
        {
            "text": "Ni-Co/CeO2 achieved 91.2% CH4 conversion at 750 C for 100 h.",
            "metadata": {
                "paper_id": "abc123",
                "source": "DRM_2025.pdf",
                "page": 4,
                "chunk_id": 0,
                "section": "3 Results and Discussion",
                "is_table": True,
            },
        }
    ]

    record = extract_paper_record("DRM_2025.pdf", chunks)
    assert record.paper_id == "abc123"
    assert record.source == "DRM_2025.pdf"
    assert len(record.experiments) == 1
    assert record.experiments[0].catalyst == "Ni-Co/CeO2"
    assert record.experiments[0].ch4_conversion == "91.2%"


def test_compare_papers_markdown_and_csv_export(tmp_path):
    p1 = PaperExtraction(
        paper_id="p1",
        source="PaperA.pdf",
        experiments=[
            ExperimentRecord(
                catalyst="Ni/Al2O3",
                temperature="800 C",
                ch4_conversion="82%",
                stability="50 h",
                evidence_pages=[3],
            )
        ],
    )
    p2 = PaperExtraction(
        paper_id="p2",
        source="PaperB.pdf",
        objective="Review of methane reforming mechanisms.",
        experiments=[],
    )

    result = compare_papers([p1, p2])
    assert result["total_papers"] == 2
    assert result["total_experiments"] == 1
    assert len(result["rows"]) == 2

    md = to_markdown_table([p1, p2])
    assert "| PaperA.pdf | Ni/Al2O3 | 800 C |" in md
    assert "| PaperB.pdf | Not reported |" in md

    csv_path = export_comparison_csv([p1, p2], tmp_path / "matrix.csv")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "PaperA.pdf,Ni/Al2O3,800 C" in csv_text


def test_pipeline_compare_loaded_papers(monkeypatch):
    class DummyReranker:
        def rerank(self, query, docs, top_k=5):
            return []

    pipeline = rag_pipeline.ResearchPilotPipeline(reranker=DummyReranker())
    pipeline.chunks = [
        {
            "text": "Ni/Al2O3 achieved 85% CH4 conversion at 750 C.",
            "metadata": {
                "paper_id": "id1",
                "source": "DRM.pdf",
                "page": 2,
                "chunk_id": 0,
                "section": "Results",
                "is_table": False,
            },
        }
    ]

    monkeypatch.setattr(
        extractor,
        "generate_text",
        lambda **kwargs: json.dumps(
            {
                "experiments": [
                    {
                        "catalyst": "Ni/Al2O3",
                        "temperature": "750 C",
                        "ch4_conversion": "85%",
                        "evidence_pages": [2],
                    }
                ]
            }
        ),
    )

    comparison = pipeline.compare_loaded_papers()
    assert comparison["total_papers"] == 1
    assert comparison["total_experiments"] == 1
    assert "Ni/Al2O3" in comparison["markdown_table"]
from researchpilot.generation.rag_pipeline import rewrite_followup_query
from researchpilot.generation.router import route_query
from researchpilot.storage.db import ResearchPilotDB


def test_route_query_modes_and_auto():
    assert route_query("Write a Python sort function", mode="auto", loaded_papers=[]).route == "general"
    assert route_query("Hello!", mode="auto", loaded_papers=["DRM.pdf"]).route == "general"
    assert (
        route_query("What catalyst conversion was reported?", mode="auto", loaded_papers=["DRM.pdf"]).route
        == "research"
    )
    assert route_query("Explain recursion", mode="research", loaded_papers=[]).route == "research"
    assert (
        route_query("What is in DRM.pdf?", mode="general", loaded_papers=["DRM.pdf"]).route
        == "general"
    )


def test_rewrite_followup_query_without_llm_or_with_mock(monkeypatch):
    assert rewrite_followup_query("What is GHSV?", history=None) == "What is GHSV?"

    history = [
        {"role": "user", "content": "What catalyst was used in DRM.pdf?"},
        {"role": "assistant", "content": "Ni/Al2O3 was evaluated at 750 C."},
    ]
    monkeypatch.setattr(
        "researchpilot.generation.rag_pipeline.generate_text",
        lambda **kwargs: "Compare Ni/Al2O3 stability and conversion in DRM.pdf",
    )
    rewritten = rewrite_followup_query("Compare its stability", history=history)
    assert "Ni/Al2O3" in rewritten


def test_sqlite_db_threads_messages_and_papers(tmp_path):
    db = ResearchPilotDB(db_path=tmp_path / "test.db")
    thread = db.create_thread(title="DRM Study")
    assert thread["title"] == "DRM Study"

    db.add_message(thread["id"], role="user", content="What is the CH4 conversion?")
    db.add_message(
        thread["id"],
        role="assistant",
        content="85% conversion.",
        route="research",
        sources=[{"source": "DRM.pdf", "page": 4, "text": "85% conversion"}],
        verification={"is_grounded": True, "grounding_score": 1.0},
    )

    msgs = db.get_messages(thread["id"])
    assert len(msgs) == 2
    assert msgs[1]["route"] == "research"
    assert msgs[1]["sources"][0]["page"] == 4

    db.upsert_paper("hash123", "DRM.pdf", num_pages=10, num_chunks=56)
    papers = db.list_papers()
    assert len(papers) == 1
    assert papers[0]["filename"] == "DRM.pdf"

    assert db.delete_thread(thread["id"]) is True
    assert db.get_thread(thread["id"]) is None
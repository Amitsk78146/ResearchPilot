import numpy as np

from researchpilot.retrieval import embedding_store


def _fake_embeddings(texts: list[str]) -> np.ndarray:
    """Deterministic lightweight embeddings for offline unit tests."""
    vectors = []
    for text in texts:
        low = text.lower()
        vectors.append(
            [
                float("methane" in low or "ch4" in low),
                float("catalyst" in low or "ni/al2o3" in low),
                float("temperature" in low or "800" in low),
                1.0,
            ]
        )
    return np.array(vectors, dtype="float32")


def test_tokenize_normalizes_chemical_subscripts():
    tokens = embedding_store.tokenize("CH₄ + CO₂ over Ni/Al₂O₃ at 800°C")
    assert "ch4" in tokens
    assert "co2" in tokens
    assert "ni/al2o3" in tokens


def test_hybrid_search_and_disk_persistence(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding_store, "generate_embeddings", _fake_embeddings)

    chunks = [
        {
            "text": "Ni/Al2O3 catalyst achieved 88% CH4 conversion at 800 C.",
            "metadata": {"source": "DRM.pdf", "page": 2, "chunk_id": 0},
        },
        {
            "text": "This section discusses unrelated background literature.",
            "metadata": {"source": "DRM.pdf", "page": 1, "chunk_id": 1},
        },
    ]

    index, stored_chunks, _ = embedding_store.create_vector_database(chunks)
    save_dir = embedding_store.save_database(
        index,
        stored_chunks,
        save_dir=tmp_path / "idx",
        loaded_papers=["DRM.pdf"],
    )

    loaded_index, loaded_chunks, loaded_bm25, manifest = embedding_store.load_database(save_dir)
    assert manifest["loaded_papers"] == ["DRM.pdf"]
    assert loaded_index.ntotal == 2

    results = embedding_store.search_database(
        "Ni/Al2O3 CH4 conversion temperature",
        loaded_index,
        loaded_chunks,
        loaded_bm25,
        top_k=2,
    )
    assert len(results) == 2
    assert results[0]["chunk_id"] == 0
    assert results[0]["source"] == "DRM.pdf"
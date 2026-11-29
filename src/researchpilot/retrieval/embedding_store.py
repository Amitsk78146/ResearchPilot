import json
import logging
import re
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from researchpilot.config import EMBEDDING_MODEL, RRF_K
from researchpilot.generation.llm_backend import get_ollama_client
from researchpilot.retrieval.scientific_terms import expand_scientific_terms

logger = logging.getLogger(__name__)

_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SearchMode = Literal["hybrid", "dense", "bm25"]


def tokenize(text: str) -> list[str]:
    """Tokenize text while normalizing Unicode chemical subscripts and preserving formulas."""
    text = text.translate(_SUBSCRIPT_MAP)
    return re.findall(r"[a-z0-9]+(?:[./+-][a-z0-9]+)*", text.lower())


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """Generate float32 embeddings via Ollama."""
    client = get_ollama_client()
    response = client.embed(model=EMBEDDING_MODEL, input=texts)
    return np.array(response["embeddings"], dtype="float32")


def _build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """Build a terminology-expanded BM25 index from chunk texts."""
    expanded_documents = [expand_scientific_terms(chunk["text"]) for chunk in chunks]
    tokenized_corpus = [tokenize(text) for text in expanded_documents]
    return BM25Okapi(tokenized_corpus)


def create_vector_database(chunks: list[dict]):
    """Build FAISS inner-product index and terminology-expanded BM25 index."""
    if not chunks:
        raise ValueError("No chunks provided.")

    texts = [chunk["text"] for chunk in chunks]

    # A. Semantic embeddings (FAISS)
    embeddings = generate_embeddings(texts)
    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]

    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)

    # B. Scientific terminology expansion + BM25
    bm25_index = _build_bm25_index(chunks)

    logger.info(
        "Hybrid database ready | FAISS vectors=%d | BM25 docs=%d | dim=%d",
        faiss_index.ntotal,
        len(chunks),
        dimension,
    )

    return faiss_index, chunks, bm25_index


def save_database(
    index,
    chunks: list[dict],
    save_dir: str | Path,
    loaded_papers: list[str] | None = None,
) -> Path:
    """Persist FAISS index, chunks, and manifest to disk (no pickle)."""
    target_dir = Path(save_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(target_dir / "faiss.index"))

    (target_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "embedding_model": EMBEDDING_MODEL,
        "num_chunks": len(chunks),
        "loaded_papers": loaded_papers or [],
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    logger.info("Saved hybrid index to %s (%d chunks)", target_dir, len(chunks))
    return target_dir


def load_database(save_dir: str | Path):
    """Load FAISS index and chunks from disk and rebuild BM25 deterministically."""
    target_dir = Path(save_dir)
    faiss_path = target_dir / "faiss.index"
    chunks_path = target_dir / "chunks.json"
    manifest_path = target_dir / "manifest.json"

    if not faiss_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(f"Saved index not found in: {target_dir}")

    faiss_index = faiss.read_index(str(faiss_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )

    bm25_index = _build_bm25_index(chunks)
    logger.info("Loaded hybrid index from %s (%d chunks)", target_dir, len(chunks))
    return faiss_index, chunks, bm25_index, manifest


def search_database(
    question: str,
    index,
    chunks: list[dict],
    bm25_index,
    top_k: int = 20,
    mode: SearchMode = "hybrid",
) -> list[dict]:
    """Run dense (FAISS), sparse (BM25), or hybrid (RRF) retrieval."""
    if index.ntotal == 0 or not chunks:
        return []
    if mode not in ("hybrid", "dense", "bm25"):
        raise ValueError(f"Unsupported search mode: {mode}")

    candidate_k = min(top_k, len(chunks))

    faiss_score_map: dict[int, float] = {}
    faiss_ranked: list[int] = []
    if mode in ("hybrid", "dense"):
        query_embedding = generate_embeddings([question])
        faiss.normalize_L2(query_embedding)
        faiss_scores, faiss_indices = index.search(query_embedding, candidate_k)
        for idx, score in zip(faiss_indices[0], faiss_scores[0], strict=True):
            if idx != -1:
                idx_int = int(idx)
                faiss_score_map[idx_int] = float(score)
                faiss_ranked.append(idx_int)

    bm25_scores = np.zeros(len(chunks), dtype="float64")
    bm25_ranked: list[int] = []
    if mode in ("hybrid", "bm25"):
        expanded_question = expand_scientific_terms(question)
        query_tokens = tokenize(expanded_question)
        bm25_scores = bm25_index.get_scores(query_tokens)
        bm25_ranked = [int(i) for i in np.argsort(bm25_scores)[::-1][:candidate_k]]

    rrf_scores: dict[int, float] = {}
    if mode == "dense":
        ranked_indices = faiss_ranked[:top_k]
        for rank, idx in enumerate(ranked_indices, start=1):
            rrf_scores[idx] = 1.0 / (RRF_K + rank)
    elif mode == "bm25":
        ranked_indices = bm25_ranked[:top_k]
        for rank, idx in enumerate(ranked_indices, start=1):
            rrf_scores[idx] = 1.0 / (RRF_K + rank)
    else:
        for rank, idx in enumerate(faiss_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        ranked_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    results = []
    for idx in ranked_indices:
        chunk = chunks[idx]
        metadata = chunk.get("metadata", {})
        results.append(
            {
                "text": chunk["text"],
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page", chunk.get("page")),
                "chunk_id": metadata.get("chunk_id", idx),
                "similarity": faiss_score_map.get(idx),
                "bm25_score": float(bm25_scores[idx]),
                "hybrid_score": float(rrf_scores.get(idx, 0.0)),
            }
        )

    return results
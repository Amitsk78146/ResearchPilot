import logging
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from researchpilot.config import EMBEDDING_MODEL, RRF_K
from researchpilot.generation.llm_backend import get_ollama_client
from researchpilot.retrieval.scientific_terms import expand_scientific_terms

logger = logging.getLogger(__name__)

_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def tokenize(text: str) -> list[str]:
    """Tokenize text while normalizing Unicode chemical subscripts and preserving formulas."""
    text = text.translate(_SUBSCRIPT_MAP)
    return re.findall(r"[a-z0-9]+(?:[./+-][a-z0-9]+)*", text.lower())


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """Generate float32 embeddings via Ollama."""
    client = get_ollama_client()
    response = client.embed(model=EMBEDDING_MODEL, input=texts)
    return np.array(response["embeddings"], dtype="float32")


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
    expanded_documents = [expand_scientific_terms(text) for text in texts]
    tokenized_corpus = [tokenize(text) for text in expanded_documents]
    bm25_index = BM25Okapi(tokenized_corpus)

    logger.info(
        "Hybrid database ready | FAISS vectors=%d | BM25 docs=%d | dim=%d",
        faiss_index.ntotal,
        len(tokenized_corpus),
        dimension,
    )

    return faiss_index, chunks, bm25_index


def search_database(
    question: str,
    index,
    chunks: list[dict],
    bm25_index,
    top_k: int = 20,
) -> list[dict]:
    """Run hybrid FAISS + BM25 search fused with Reciprocal Rank Fusion (RRF)."""
    if index.ntotal == 0 or not chunks:
        return []

    candidate_k = min(top_k, len(chunks))

    # A. FAISS semantic retrieval
    query_embedding = generate_embeddings([question])
    faiss.normalize_L2(query_embedding)
    faiss_scores, faiss_indices = index.search(query_embedding, candidate_k)

    # B. BM25 keyword retrieval with scientific term expansion
    expanded_question = expand_scientific_terms(question)
    query_tokens = tokenize(expanded_question)
    bm25_scores = bm25_index.get_scores(query_tokens)
    bm25_indices = np.argsort(bm25_scores)[::-1][:candidate_k]

    # C. Reciprocal Rank Fusion
    rrf_scores: dict[int, float] = {}

    for rank, idx in enumerate(faiss_indices[0], start=1):
        if idx == -1:
            continue
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (RRF_K + rank)

    for rank, idx in enumerate(bm25_indices, start=1):
        idx_int = int(idx)
        rrf_scores[idx_int] = rrf_scores.get(idx_int, 0.0) + 1.0 / (RRF_K + rank)

    ranked_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    faiss_score_map = {
        int(idx): float(score)
        for idx, score in zip(faiss_indices[0], faiss_scores[0], strict=True)
        if idx != -1
    }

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
                "hybrid_score": float(rrf_scores[idx]),
            }
        )

    return results
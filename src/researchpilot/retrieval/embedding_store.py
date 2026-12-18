import json
import logging
import re
import time
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from researchpilot import config
from researchpilot.generation.llm_backend import get_ollama_client
from researchpilot.retrieval.scientific_terms import expand_scientific_terms

logger = logging.getLogger(__name__)

_SUBSCRIPT_MAP = str.maketrans(
    "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089",
    "0123456789",
)
_GEMINI_EMBED_BATCH_SIZE = 64
_EMBED_TASK_TYPE: ContextVar[str] = ContextVar(
    "_EMBED_TASK_TYPE",
    default="RETRIEVAL_DOCUMENT",
)
SearchMode = Literal["hybrid", "dense", "bm25"]


def tokenize(text: str) -> list[str]:
    """Tokenize text while normalizing Unicode chemical subscripts and preserving formulas."""
    text = text.translate(_SUBSCRIPT_MAP)
    return re.findall(r"[a-z0-9]+(?:[./+-][a-z0-9]+)*", text.lower())


@lru_cache(maxsize=2)
def _get_gemini_client(api_key: str):
    """Lazily initialize and cache the Gemini client."""
    from google import genai

    return genai.Client(api_key=api_key)


def _embed_with_gemini(texts: list[str], task_type: str, max_retries: int = 2) -> np.ndarray:
    from google.genai import types

    api_key = config.GEMINI_API_KEY.strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")

    client = _get_gemini_client(api_key)
    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), _GEMINI_EMBED_BATCH_SIZE):
        batch = texts[start : start + _GEMINI_EMBED_BATCH_SIZE]
        for attempt in range(max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=config.EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=config.EMBEDDING_DIM,
                    ),
                )
                all_vectors.extend(emb.values for emb in response.embeddings)
                break
            except Exception as exc:
                err = str(exc).upper()
                retryable = "429" in err or "RESOURCE_EXHAUSTED" in err or "503" in err
                if retryable and attempt < max_retries:
                    delay = 2 ** (attempt + 1)
                    logger.warning(
                        "Gemini embedding rate-limited/unavailable; retrying in %ds...",
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise

    vectors = np.array(all_vectors, dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


def generate_embeddings(
    texts: list[str],
    task_type: str | None = None,
) -> np.ndarray:
    """Generate float32 embeddings via Ollama (local) or Gemini API (cloud)."""
    if not texts:
        return np.empty((0, 0), dtype="float32")

    provider = config.EMBEDDING_PROVIDER
    if provider == "ollama":
        client = get_ollama_client()
        response = client.embed(model=config.EMBEDDING_MODEL, input=texts)
        return np.array(response["embeddings"], dtype="float32")

    if provider == "gemini":
        effective_task = task_type or _EMBED_TASK_TYPE.get()
        return _embed_with_gemini(texts, task_type=effective_task)

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER: '{provider}'. Use 'ollama' or 'gemini'."
    )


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
    token = _EMBED_TASK_TYPE.set("RETRIEVAL_DOCUMENT")
    try:
        embeddings = generate_embeddings(texts)
    finally:
        _EMBED_TASK_TYPE.reset(token)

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
        "embedding_provider": config.EMBEDDING_PROVIDER,
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_dim": int(index.d),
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

    saved_model = manifest.get("embedding_model")
    if saved_model and saved_model != config.EMBEDDING_MODEL:
        logger.warning(
            "Loaded index was built with embedding_model='%s', "
            "but current EMBEDDING_MODEL='%s'. Rebuild the index before searching.",
            saved_model,
            config.EMBEDDING_MODEL,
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
        token = _EMBED_TASK_TYPE.set("RETRIEVAL_QUERY")
        try:
            query_embedding = generate_embeddings([question])
        finally:
            _EMBED_TASK_TYPE.reset(token)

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
            rrf_scores[idx] = 1.0 / (config.RRF_K + rank)
    elif mode == "bm25":
        ranked_indices = bm25_ranked[:top_k]
        for rank, idx in enumerate(ranked_indices, start=1):
            rrf_scores[idx] = 1.0 / (config.RRF_K + rank)
    else:
        for rank, idx in enumerate(faiss_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (config.RRF_K + rank)
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (config.RRF_K + rank)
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
from researchpilot import config


class BGEreranker:
    """Rerank retrieved documents via local BGE Cross-Encoder or RRF pass-through."""

    def __init__(self, provider: str | None = None, model_name: str | None = None):
        self.provider = (provider or config.RERANKER_PROVIDER).strip().lower()
        self.model_name = (model_name or config.RERANKER_MODEL).strip()
        self.model = None

        if self.provider in {"none", "off", "disabled", "passthrough"}:
            print("Reranker disabled (using hybrid RRF ranking).")
            return

        if self.provider != "bge":
            raise ValueError(
                f"Unsupported RERANKER_PROVIDER: '{self.provider}'. Use 'bge' or 'none'."
            )

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Set RERANKER_PROVIDER=none for cloud mode."
            ) from exc

        print(f"Loading BGE Cross-Encoder ({self.model_name})...")
        self.model = CrossEncoder(self.model_name)
        print("BGE Reranker loaded successfully!")

    def rerank(self, query, documents, top_k=5):
        if not documents:
            return []

        if self.model is None:
            results = []
            for doc in documents[:top_k]:
                raw_score = doc.get("hybrid_score") if isinstance(doc, dict) else 0.0
                score = float(raw_score) if raw_score is not None else 0.0
                results.append({"document": doc, "score": score})
            return results

        texts = [doc["text"] if isinstance(doc, dict) else doc for doc in documents]
        pairs = [[query, text] for text in texts]
        scores = self.model.predict(pairs)

        ranked_results = sorted(
            zip(documents, scores, strict=True),
            key=lambda x: float(x[1]),
            reverse=True,
        )

        return [{"document": doc, "score": float(score)} for doc, score in ranked_results[:top_k]]
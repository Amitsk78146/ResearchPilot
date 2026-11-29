# 🔬 ResearchPilot

**Evidence-grounded multi-paper scientific RAG, structured extraction, and synthesis engine.**

ResearchPilot goes beyond basic "chat with PDF" demos by combining **structure-aware PDF/table parsing**, **scientific hybrid retrieval (FAISS + terminology-expanded BM25 + RRF)**, **BGE cross-encoder reranking**, **deterministic citation & numerical grounding verification**, and **Pydantic-validated multi-paper comparison matrices**.

---

## Architecture

```text
PDF Papers
   │
   ▼
[Ingestion] PyMuPDF table extraction + watermark filter + SHA-256 deduplication + section-aware chunking
   │
   ├──► [Dense Index]  FAISS IndexFlatIP (nomic-embed-text)
   └──► [Sparse Index] BM25Okapi (Unicode subscript normalization + scientific term expansion)
          │
          ▼
[Hybrid Fusion] Reciprocal Rank Fusion (RRF, k=60) ──► Top-20 Candidates
          │
          ▼
[Reranker] BAAI/bge-reranker-base Cross-Encoder ──► Top-5 Evidence Chunks
          │
          ├──► [Grounded Q&A] LLM Generation + Citation/Numeric Grounding Verifier + Latency Telemetry
          └──► [Synthesis]    Pydantic Schema Extraction ──► Multi-Paper Comparison Matrix (Markdown/CSV)
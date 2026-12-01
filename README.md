# 🔬 ResearchPilot

**Evidence-grounded multi-paper scientific RAG, hybrid LLM chat, structured extraction, and synthesis engine.**

ResearchPilot combines **structure-aware PDF/table parsing**, **scientific hybrid retrieval (FAISS + terminology-expanded BM25 + RRF)**, **BGE cross-encoder reranking**, **deterministic citation & numerical grounding verification**, **SQLite conversation memory**, **SSE token streaming**, and **Pydantic-validated multi-paper comparison matrices**—served with a zero-Node.js **FastAPI + Tailwind CSS + Vanilla JS** interface.

---

## Architecture

```text
PDF Papers (1–15+ files, async background ingestion + SHA-256 deduplication)
   │
   ▼
[Ingestion] PyMuPDF table extraction + watermark filter + section-aware chunking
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
          ├──► [Research RAG]  Grounded Answer + Citation/Numeric Verifier + Latency Telemetry
          ├──► [General Chat]  Direct LLM Responses + Multi-Turn SQLite Thread Memory
          └──► [Synthesis]     Pydantic Schema Extraction ──► Comparison Matrix (Markdown/CSV)
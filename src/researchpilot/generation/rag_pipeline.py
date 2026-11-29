import logging
from pathlib import Path

from researchpilot.config import RERANK_TOP_K, RETRIEVAL_TOP_K
from researchpilot.generation.llm_backend import generate_text
from researchpilot.ingestion.document_processor import extract_text_from_pdf
from researchpilot.ingestion.text_chunker import create_chunks
from researchpilot.retrieval.embedding_store import (
    create_vector_database,
    load_database,
    save_database,
    search_database,
)
from researchpilot.retrieval.reranker import BGEreranker

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are ResearchPilot, a scientific research assistant.
Answer using ONLY the supplied research excerpts.

Instructions:
1. Do not invent experimental results.
2. Do not introduce unsupported facts.
3. Cite sources using their PDF filename and page number in this exact format:.
4. If evidence is insufficient, explicitly say so.
5. Distinguish reported findings from your interpretation.
6. Never fabricate a citation."""


class ResearchPilotPipeline:
    """End-to-end multi-paper ingestion, hybrid retrieval, reranking, and grounded QA."""

    def __init__(self, reranker: BGEreranker | None = None):
        self.reranker = reranker or BGEreranker()
        self.index = None
        self.chunks: list[dict] = []
        self.bm25_index = None
        self.loaded_papers: list[str] = []

    def ingest_papers(self, pdf_paths: list[str | Path]) -> int:
        all_chunks: list[dict] = []
        self.loaded_papers = []
        seen_paper_ids: set[str] = set()

        for pdf_path in pdf_paths:
            path = Path(pdf_path)
            logger.info("Processing PDF: %s", path.name)
            pages = extract_text_from_pdf(path)
            if not pages:
                continue

            paper_id = pages[0]["paper_id"]
            if paper_id in seen_paper_ids:
                logger.info("Skipping duplicate PDF: %s (paper_id=%s)", path.name, paper_id)
                continue

            seen_paper_ids.add(paper_id)
            chunks = create_chunks(pages, source=path.name)
            all_chunks.extend(chunks)
            self.loaded_papers.append(path.name)

        if not all_chunks:
            raise ValueError("No research paper chunks were created.")

        self.index, self.chunks, self.bm25_index = create_vector_database(all_chunks)
        return len(self.chunks)

    def save_index(self, save_dir: str | Path) -> Path:
        if self.index is None or not self.chunks:
            raise RuntimeError("No index to save. Call ingest_papers() first.")
        return save_database(
            self.index,
            self.chunks,
            save_dir=save_dir,
            loaded_papers=self.loaded_papers,
        )

    def load_index(self, save_dir: str | Path) -> int:
        self.index, self.chunks, self.bm25_index, manifest = load_database(save_dir)
        self.loaded_papers = manifest.get("loaded_papers", [])
        return len(self.chunks)

    def retrieve(
        self,
        question: str,
        retrieval_top_k: int = RETRIEVAL_TOP_K,
        rerank_top_k: int = RERANK_TOP_K,
    ) -> list[dict]:
        if self.index is None or self.bm25_index is None:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")

        candidates = search_database(
            question,
            self.index,
            self.chunks,
            self.bm25_index,
            top_k=retrieval_top_k,
        )
        if not candidates:
            return []

        reranked = self.reranker.rerank(question, candidates, top_k=rerank_top_k)

        final_results = []
        for item in reranked:
            doc = item["document"].copy()
            doc["reranker_score"] = item["score"]
            final_results.append(doc)

        return final_results

    def answer(self, question: str) -> dict:
        results = self.retrieve(question)
        if not results:
            return {
                "question": question,
                "answer": "No relevant information was retrieved.",
                "sources": [],
            }

        context_blocks = []
        for r in results:
            src = r["source"]
            page = r["page"]
            chunk_id = r["chunk_id"]
            text = r["text"]
            header = f"Source: {src}, Page: {page}, Chunk: {chunk_id}"
            context_blocks.append(f"[{header}]\n{text}")

        user_prompt = (
            f"RESEARCH QUESTION:\n{question}\n\n"
            f"RETRIEVED RESEARCH EXCERPTS:\n" + "\n\n".join(context_blocks) + "\n\n"
            "Answer the question using these excerpts."
        )

        response_text = generate_text(
            prompt=user_prompt,
            system_prompt=SYSTEM_PROMPT,
        )

        return {
            "question": question,
            "answer": response_text,
            "sources": results,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pdf_input = input("PDF paths (separated by ';'): ").strip()
    pdf_paths = [p.strip().strip('"') for p in pdf_input.split(";") if p.strip()]
    if not pdf_paths:
        raise ValueError("No PDF paths provided.")

    pipeline = ResearchPilotPipeline()
    total_chunks = pipeline.ingest_papers(pdf_paths)
    print(f"\nResearchPilot ready! Papers: {len(pdf_paths)} | Chunks: {total_chunks}")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        output = pipeline.answer(question)
        print("\n" + "=" * 60)
        print(output["answer"])
        print("=" * 60)
        for i, src in enumerate(output["sources"], start=1):
            sim = f"{src['similarity']:.4f}" if src["similarity"] is not None else "N/A"
            print(
                f"[{i}] {src['source']} (p.{src['page']}) | "
                f"FAISS={sim} | BM25={src['bm25_score']:.4f} | BGE={src['reranker_score']:.4f}"
            )
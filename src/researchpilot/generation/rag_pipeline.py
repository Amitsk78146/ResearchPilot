import logging
import time
from collections import defaultdict
from pathlib import Path

from researchpilot.config import RERANK_TOP_K, RETRIEVAL_TOP_K
from researchpilot.generation.comparator import compare_papers
from researchpilot.generation.extractor import PaperExtraction, extract_paper_record
from researchpilot.generation.llm_backend import generate_text
from researchpilot.generation.verifier import verify_answer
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

_CITATION_EXAMPLE = "[" + "Source: filename, Page N" + "]"

SYSTEM_PROMPT = (
    "You are ResearchPilot, a scientific research assistant.\n"
    "Answer using ONLY the supplied research excerpts.\n\n"
    "Instructions:\n"
    "1. Do not invent experimental results.\n"
    "2. Do not introduce unsupported facts.\n"
    f"3. Cite sources using their PDF filename and page number in this exact format: "
    f"{_CITATION_EXAMPLE}.\n"
    "4. If evidence is insufficient, explicitly say so.\n"
    "5. Distinguish reported findings from your interpretation.\n"
    "6. Never fabricate a citation."
)


class ResearchPilotPipeline:
    """End-to-end multi-paper ingestion, hybrid retrieval, reranking, grounded QA, and synthesis."""

    def __init__(self, reranker: BGEreranker | None = None):
        self.reranker = reranker or BGEreranker()
        self.index = None
        self.chunks: list[dict] = []
        self.bm25_index = None
        self.loaded_papers: list[str] = []
        self._extraction_cache: dict[tuple[str, int], PaperExtraction] = {}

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
    ) -> tuple[list[dict], dict[str, float]]:
        if self.index is None or self.bm25_index is None:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")

        t0 = time.perf_counter()
        candidates = search_database(
            question,
            self.index,
            self.chunks,
            self.bm25_index,
            top_k=retrieval_top_k,
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        if not candidates:
            return [], {"retrieval_ms": round(retrieval_ms, 2), "rerank_ms": 0.0}

        t1 = time.perf_counter()
        reranked = self.reranker.rerank(question, candidates, top_k=rerank_top_k)
        rerank_ms = (time.perf_counter() - t1) * 1000.0

        final_results = []
        for item in reranked:
            doc = item["document"].copy()
            doc["reranker_score"] = item["score"]
            final_results.append(doc)

        timings = {
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
        }
        return final_results, timings

    def answer(self, question: str) -> dict:
        total_start = time.perf_counter()
        results, stage_timings = self.retrieve(question)

        if not results:
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            return {
                "question": question,
                "answer": "No relevant information was retrieved.",
                "sources": [],
                "verification": verify_answer("", []).model_dump(),
                "latency_ms": {
                    **stage_timings,
                    "generation_ms": 0.0,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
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

        t_gen = time.perf_counter()
        response_text = generate_text(
            prompt=user_prompt,
            system_prompt=SYSTEM_PROMPT,
        )
        generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        t_ver = time.perf_counter()
        verification = verify_answer(response_text, results)
        verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)

        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        return {
            "question": question,
            "answer": response_text,
            "sources": results,
            "verification": verification.model_dump(),
            "latency_ms": {
                **stage_timings,
                "generation_ms": generation_ms,
                "verification_ms": verification_ms,
                "total_ms": total_ms,
            },
        }

    def compare_loaded_papers(self, max_chunks_per_paper: int = 4) -> dict:
        """Extract structured experimental schemas from all ingested papers and compare them."""
        if not self.chunks:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")

        grouped: dict[str, list[dict]] = defaultdict(list)
        for chunk in self.chunks:
            source = str(chunk.get("metadata", {}).get("source", "unknown"))
            grouped[source].append(chunk)

        extractions: list[PaperExtraction] = []
        for source, paper_chunks in grouped.items():
            paper_id = str(paper_chunks[0].get("metadata", {}).get("paper_id", source))
            cache_key = (paper_id, max_chunks_per_paper)

            if cache_key in self._extraction_cache:
                logger.info("Using cached extraction for %s", source)
                extractions.append(self._extraction_cache[cache_key])
                continue

            logger.info(
                "Extracting structured schema for %s (%d chunks)...",
                source,
                max_chunks_per_paper,
            )
            record = extract_paper_record(
                source=source,
                chunks=paper_chunks,
                max_chunks=max_chunks_per_paper,
            )
            self._extraction_cache[cache_key] = record
            extractions.append(record)

        return compare_papers(extractions)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pdf_input = input("PDF paths (separated by ';'): ").strip()
    pdf_paths = [p.strip().strip('"') for p in pdf_input.split(";") if p.strip()]
    if not pdf_paths:
        raise ValueError("No PDF paths provided.")

    pipeline = ResearchPilotPipeline()
    total_chunks = pipeline.ingest_papers(pdf_paths)
    print(f"\nResearchPilot ready! Papers: {len(pdf_paths)} | Chunks: {total_chunks}")
    print("Type 'compare' for a multi-paper matrix or 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        if question.lower() == "compare":
            comparison = pipeline.compare_loaded_papers()
            print("\n" + comparison["markdown_table"])
            continue

        output = pipeline.answer(question)
        ver = output["verification"]
        lat = output["latency_ms"]

        print("\n" + "=" * 60)
        print(output["answer"])
        print("=" * 60)
        print(
            f"Grounded: {ver['is_grounded']} | Score: {ver['grounding_score']:.2f} | "
            f"Citation Precision: {ver['citation_precision']:.2f}"
        )
        if ver["warnings"]:
            print("Warnings:", " | ".join(ver["warnings"]))
        print(
            f"Latency (ms): retrieval={lat['retrieval_ms']} | rerank={lat['rerank_ms']} | "
            f"gen={lat['generation_ms']} | total={lat['total_ms']}"
        )
        for i, src in enumerate(output["sources"], start=1):
            sim = f"{src['similarity']:.4f}" if src["similarity"] is not None else "N/A"
            print(
                f"[{i}] {src['source']} (p.{src['page']}) | "
                f"FAISS={sim} | BM25={src['bm25_score']:.4f} | BGE={src['reranker_score']:.4f}"
            )
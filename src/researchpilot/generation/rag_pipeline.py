import logging
import re
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from dataclasses import asdict

import httpx
import ollama

from researchpilot.config import RERANK_TOP_K, RETRIEVAL_TOP_K
from researchpilot.generation.comparator import compare_papers
from researchpilot.generation.extractor import PaperExtraction, extract_paper_record
from researchpilot.generation.llm_backend import generate_text, stream_text
from researchpilot.generation.router import RouteMode, route_query
from researchpilot.generation.verifier import VerificationReport, verify_answer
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

_STRICT_RESEARCH_PROMPT = (
    "You are ResearchPilot, a rigorous scientific research assistant.\n"
    "Answer ONLY using the provided research paper excerpts.\n"
    "Rules:\n"
    "1. Every factual or quantitative claim MUST include an inline citation formatted as "
    ".\n"
    "2. Never fabricate citations, numbers, catalysts, or experimental conditions.\n"
    "3. If the excerpts do not contain enough evidence to answer, explicitly say: "
    "'The provided papers do not contain sufficient evidence to answer this.'\n"
    "4. Be concise, technical, and structured."
)

_GENERAL_CHAT_PROMPT = (
    "You are ResearchPilot, a helpful, clear, and accurate AI assistant.\n"
    "Answer the user's question directly and concisely using well-structured Markdown."
)

_REWRITE_PROMPT = (
    "Rewrite the user's follow-up question into a standalone, specific search query "
    "using the recent conversation context. Preserve all chemical formulas, catalyst names, "
    "metrics, and paper filenames. Output ONLY the rewritten query with no quotes or preamble."
)

_FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|former|latter|second|third|"
    r"previous|above|earlier|same|compare\s+them|more\s+detail|elaborate|why\s+did)\b",
    re.IGNORECASE,
)


def rewrite_followup_query(
    question: str,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Resolve pronouns/references in multi-turn follow-ups into a standalone retrieval query."""
    if not history:
        return question

    words = question.strip().split()
    needs_rewrite = len(words) <= 6 or bool(_FOLLOWUP_PATTERN.search(question))
    if not needs_rewrite:
        return question

    recent = history[-4:]
    transcript = "\n".join(f"{t['role'].upper()}: {t['content'][:400]}" for t in recent)
    prompt = f"Conversation:\n{transcript}\n\nFollow-up question: {question}\nStandalone query:"

    try:
        rewritten = generate_text(
            prompt=prompt,
            system_prompt=_REWRITE_PROMPT,
            max_tokens=96,
            temperature=0.0,
        ).strip()
        if rewritten and len(rewritten) <= 400:
            return rewritten.strip("\"'")
    except (RuntimeError, ValueError, httpx.HTTPError, ollama.ResponseError) as exc:
        logger.warning("Query rewrite skipped (%s); using original query.", exc)

    return question


class ResearchPilotPipeline:
    """End-to-end hybrid RAG & synthesis pipeline for multi-paper scientific research."""

    def __init__(self, reranker: BGEreranker | None = None) -> None:
        self.reranker = reranker
        self.index = None
        self.chunks: list[dict] = []
        self.bm25_index = None
        self.loaded_papers: list[str] = []

    def _get_reranker(self) -> BGEreranker:
        if self.reranker is None:
            self.reranker = BGEreranker()
        return self.reranker

    def ingest_papers(
        self,
        pdf_paths: list[str | Path],
        append: bool = False,
    ) -> int:
        """Parse, deduplicate, chunk, embed, and index one or more PDF papers."""
        all_chunks: list[dict] = list(self.chunks) if append else []
        seen_hashes: set[str] = {
            c.get("metadata", {}).get("paper_id", "")
            for c in all_chunks
            if c.get("metadata", {}).get("paper_id")
        }
        ingested_names: list[str] = list(self.loaded_papers) if append else []

        for raw_path in pdf_paths:
            path = Path(raw_path)
            pages = extract_text_from_pdf(path)
            if not pages:
                continue

            paper_id = pages[0]["paper_id"]
            if paper_id in seen_hashes:
                logger.info("Skipping duplicate paper %s (paper_id=%s)", path.name, paper_id)
                continue
            seen_hashes.add(paper_id)

            paper_chunks = create_chunks(pages, source=path.name)
            all_chunks.extend(paper_chunks)
            if path.name not in ingested_names:
                ingested_names.append(path.name)

        if not all_chunks:
            raise ValueError("No valid text chunks could be extracted from the supplied PDFs.")

        # Re-number sequential chunk_ids cleanly across the combined corpus
        for idx, chunk in enumerate(all_chunks):
            chunk.setdefault("metadata", {})["chunk_id"] = idx

        self.index, self.chunks, self.bm25_index = create_vector_database(all_chunks)
        self.loaded_papers = ingested_names
        logger.info(
            "Indexed %d total chunks across %d paper(s).",
            len(self.chunks),
            len(self.loaded_papers),
        )
        return len(self.chunks)

    def retrieve(
        self,
        question: str,
        candidate_k: int = RETRIEVAL_TOP_K,
        top_k: int = RERANK_TOP_K,
        paper_filter: list[str] | None = None,
    ) -> list[dict]:
        """Run hybrid retrieval (FAISS + BM25 + RRF) followed by BGE cross-encoder reranking."""
        if self.index is None or not self.chunks:
            raise RuntimeError("Knowledge base is empty. Ingest or load papers first.")

        allowed = {p.strip().lower() for p in paper_filter if p.strip()} if paper_filter else None
        fetch_k = candidate_k * 3 if allowed else candidate_k

        candidates = search_database(
            question,
            self.index,
            self.chunks,
            self.bm25_index,
            top_k=fetch_k,
        )
        if allowed:
            candidates = [
                c for c in candidates if str(c.get("source", "")).strip().lower() in allowed
            ][:candidate_k]

        if not candidates:
            return []

        reranked = self._get_reranker().rerank(question, candidates, top_k=top_k)
        final_results: list[dict] = []
        for item in reranked:
            doc = dict(item["document"])
            doc["reranker_score"] = round(float(item["score"]), 4)
            final_results.append(doc)
        return final_results

    def _format_context(self, results: list[dict]) -> str:
        blocks: list[str] = []
        for r in results:
            src = r["source"]
            page = r["page"]
            chunk_id = r["chunk_id"]
            text = r["text"]
            header = f"Source: {src}, Page: {page}, Chunk: {chunk_id}"
            blocks.append(f"[{header}]\n{text}")
        return "\n\n---\n\n".join(blocks)

    def answer(
        self,
        question: str,
        mode: RouteMode = "auto",
        history: list[dict[str, str]] | None = None,
        paper_filter: list[str] | None = None,
    ) -> dict:
        """Answer a user query via either strict Research RAG or General LLM chat."""
        t_start = time.perf_counter()
        active_papers = paper_filter if paper_filter else self.loaded_papers
        decision = route_query(question, mode=mode, loaded_papers=active_papers)

        if decision.route == "general":
            t_gen = time.perf_counter()
            answer_text = generate_text(
                prompt=question,
                system_prompt=_GENERAL_CHAT_PROMPT,
                history=history,
            )
            gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            empty_report = asdict(
            VerificationReport(
            is_grounded=True,
            grounding_score=1.0,
            citation_precision=1.0,
            warnings=[],
            )
            )
            return {
                "question": question,
                "rewritten_query": question,
                "route": "general",
                "answer": answer_text,
                "sources": [],
                "verification": empty_report,
                "latency_ms": {
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "generation_ms": gen_ms,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        # Strict Research RAG route
        search_query = rewrite_followup_query(question, history=history)

        t_ret = time.perf_counter()
        results = self.retrieve(search_query, paper_filter=paper_filter)
        ret_and_rerank_ms = round((time.perf_counter() - t_ret) * 1000, 2)

        if not results:
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            report = verify_answer("", []).model_dump()
            return {
                "question": question,
                "rewritten_query": search_query,
                "route": "research",
                "answer": "The provided papers do not contain sufficient evidence to answer this.",
                "sources": [],
                "verification": report,
                "latency_ms": {
                    "retrieval_ms": ret_and_rerank_ms,
                    "rerank_ms": 0.0,
                    "generation_ms": 0.0,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        context_str = self._format_context(results)
        user_prompt = (
            f"Research Paper Excerpts:\n{context_str}\n\n"
            f"Question: {question}\n\n"
            "Provide a grounded answer with inline citations:"
        )

        t_gen = time.perf_counter()
        answer_text = generate_text(
            prompt=user_prompt,
            system_prompt=_STRICT_RESEARCH_PROMPT,
            history=history,
        )
        gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        t_ver = time.perf_counter()
        verification = verify_answer(answer_text, results).model_dump()
        ver_ms = round((time.perf_counter() - t_ver) * 1000, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        return {
            "question": question,
            "rewritten_query": search_query,
            "route": "research",
            "answer": answer_text,
            "sources": results,
            "verification": verification,
            "latency_ms": {
                "retrieval_ms": ret_and_rerank_ms,
                "rerank_ms": 0.0,
                "generation_ms": gen_ms,
                "verification_ms": ver_ms,
                "total_ms": total_ms,
            },
        }

    def stream_answer(
        self,
        question: str,
        mode: RouteMode = "auto",
        history: list[dict[str, str]] | None = None,
        paper_filter: list[str] | None = None,
    ) -> Iterator[dict]:
        """Yield metadata, streamed answer tokens, and final verification payload for SSE."""
        t_start = time.perf_counter()
        active_papers = paper_filter if paper_filter else self.loaded_papers
        decision = route_query(question, mode=mode, loaded_papers=active_papers)

        if decision.route == "general":
            yield {
                "type": "meta",
                "route": "general",
                "rewritten_query": question,
                "sources": [],
            }
            t_gen = time.perf_counter()
            tokens: list[str] = []
            for tok in stream_text(
                prompt=question,
                system_prompt=_GENERAL_CHAT_PROMPT,
                history=history,
            ):
                tokens.append(tok)
                yield {"type": "token", "content": tok}

            full_answer = "".join(tokens).strip()
            gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            verification = VerificationReport(
                is_grounded=True,
                grounding_score=1.0,
                citation_precision=1.0,
                warnings=[],
            ).model_dump()
            yield {
                "type": "done",
                "question": question,
                "rewritten_query": question,
                "route": "general",
                "answer": full_answer,
                "sources": [],
                "verification": verification,
                "latency_ms": {
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "generation_ms": gen_ms,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }
            return

        search_query = rewrite_followup_query(question, history=history)
        t_ret = time.perf_counter()
        results = self.retrieve(search_query, paper_filter=paper_filter)
        ret_ms = round((time.perf_counter() - t_ret) * 1000, 2)

        yield {
            "type": "meta",
            "route": "research",
            "rewritten_query": search_query,
            "sources": results,
        }

        if not results:
            fallback = "The provided papers do not contain sufficient evidence to answer this."
            yield {"type": "token", "content": fallback}
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            yield {
                "type": "done",
                "question": question,
                "rewritten_query": search_query,
                "route": "research",
                "answer": fallback,
                "sources": [],
                "verification": verify_answer("", []).model_dump(),
                "latency_ms": {
                    "retrieval_ms": ret_ms,
                    "rerank_ms": 0.0,
                    "generation_ms": 0.0,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }
            return

        context_str = self._format_context(results)
        user_prompt = (
            f"Research Paper Excerpts:\n{context_str}\n\n"
            f"Question: {question}\n\n"
            "Provide a grounded answer with inline citations:"
        )

        t_gen = time.perf_counter()
        tokens = []
        for tok in stream_text(
            prompt=user_prompt,
            system_prompt=_STRICT_RESEARCH_PROMPT,
            history=history,
        ):
            tokens.append(tok)
            yield {"type": "token", "content": tok}

        full_answer = "".join(tokens).strip()
        gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        t_ver = time.perf_counter()
        verification = verify_answer(full_answer, results).model_dump()
        ver_ms = round((time.perf_counter() - t_ver) * 1000, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        yield {
            "type": "done",
            "question": question,
            "rewritten_query": search_query,
            "route": "research",
            "answer": full_answer,
            "sources": results,
            "verification": verification,
            "latency_ms": {
                "retrieval_ms": ret_ms,
                "rerank_ms": 0.0,
                "generation_ms": gen_ms,
                "verification_ms": ver_ms,
                "total_ms": total_ms,
            },
        }

    def compare_loaded_papers(
        self,
        max_chunks_per_paper: int = 8,
        paper_filter: list[str] | None = None,
    ) -> dict:
        """Extract structured experimental parameters across indexed papers and build a matrix."""
        if not self.chunks:
            raise RuntimeError("No papers loaded to compare. Ingest or load papers first.")

        allowed = {p.strip().lower() for p in paper_filter if p.strip()} if paper_filter else None
        grouped: dict[str, list[dict]] = defaultdict(list)
        for chunk in self.chunks:
            source = chunk.get("metadata", {}).get("source", "unknown.pdf")
            if allowed and source.strip().lower() not in allowed:
                continue
            grouped[source].append(chunk)

        extractions: list[PaperExtraction] = []
        for source, paper_chunks in grouped.items():
            record = extract_paper_record(
                source,
                paper_chunks,
                max_chunks=max_chunks_per_paper,
            )
            extractions.append(record)

        return compare_papers(extractions)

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
import json
import logging
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from researchpilot import config
from researchpilot.generation.comparator import compare_papers
from researchpilot.generation.extractor import PaperExtraction, extract_paper_record
from researchpilot.generation.llm_backend import generate_text, stream_text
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

RouteMode = Literal["auto", "research", "general"]

_CITATION_EXAMPLE = "[" + "Source: filename, Page N" + "]"

_RESEARCH_SYSTEM_PROMPT = (
    "You are ResearchPilot, a scientific research assistant.\n"
    "Answer using ONLY the supplied research excerpts.\n\n"
    "Instructions:\n"
    "1. Do not invent experimental results or metrics.\n"
    "2. Do not introduce unsupported facts.\n"
    f"3. Cite sources using their PDF filename and page number in this exact format: "
    f"{_CITATION_EXAMPLE}.\n"
    "4. If evidence is insufficient, explicitly say so.\n"
    "5. Distinguish reported findings from interpretation.\n"
    "6. Never fabricate a citation."
)

_GENERAL_CHAT_PROMPT = (
    "You are ResearchPilot in General Assistant mode. Answer the user's question clearly, "
    "accurately, and concisely using your general knowledge and conversation context. "
    "If the user is asking about their uploaded PDFs and none are relevant, mention that clearly."
)

_ROUTER_SYSTEM_PROMPT = (
    "You are a query router for a scientific research workspace. "
    "Classify the user's latest message into one of two routes:\n"
    "- 'research': questions asking about uploaded papers, studies, experiments, methods, "
    "datasets, metrics, tables, comparisons, or follow-ups referring to prior research/papers.\n"
    "- 'general': general knowledge, coding, math, definitions, career/interview prep, "
    "or casual chat unrelated to the uploaded documents.\n"
    'Respond ONLY with valid JSON: {"route": "research" | "general"}'
)

_REWRITE_SYSTEM_PROMPT = (
    "Rewrite the user's follow-up query into a clear, standalone search query using the recent "
    "conversation context so hybrid keyword + semantic search can retrieve the right passages. "
    "Output ONLY the rewritten standalone query without quotes or explanation."
)


def rewrite_followup_query(question: str, history: list[dict[str, str]] | None) -> str:
    """Turn pronouns/follow-ups into a standalone query when conversation history exists."""
    cleaned = question.strip()
    if not history or len(cleaned.split()) > 14:
        return cleaned

    recent_turns = history[-4:]
    transcript = "\n".join(
        f"{t.get('role', 'user').upper()}: {t.get('content', '')[:300]}" for t in recent_turns
    )
    prompt = f"CONVERSATION HISTORY:\n{transcript}\n\nFOLLOW-UP QUESTION:\n{cleaned}"
    try:
        rewritten = generate_text(
            prompt=prompt,
            system_prompt=_REWRITE_SYSTEM_PROMPT,
            max_tokens=120,
            temperature=0.1,
        ).strip()
        return rewritten or cleaned
    except Exception:  # noqa: BLE001
        return cleaned


def route_query(
    question: str,
    mode: RouteMode = "auto",
    loaded_papers: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> tuple[Literal["research", "general"], str]:
    """Decide whether a query should run Research RAG or General LLM chat."""
    if mode == "research":
        return "research", "Explicit Research mode selected"
    if mode == "general":
        return "general", "Explicit General mode selected"

    if not loaded_papers:
        return "general", "No papers loaded in workspace"

    q_lower = question.lower().strip()
    general_prefixes = (
        "hi",
        "hello",
        "hey",
        "how are you",
        "what is your name",
        "who are you",
        "write a python",
        "write code",
        "explain recursion",
        "difference between",
    )
    if any(q_lower == p or q_lower.startswith(p + " ") for p in general_prefixes):
        return "general", "Matched general conversational/coding pattern"

    research_cues = (
        "paper",
        "papers",
        "pdf",
        "study",
        "author",
        "authors",
        "experiment",
        "catalyst",
        "temperature",
        "conversion",
        "yield",
        "selectivity",
        "table",
        "figure",
        "method",
        "methodology",
        "dataset",
        "result",
        "results",
        "compare",
        "synthesis",
        "excerpt",
        "citation",
        "section",
        "page",
    )
    if any(word in q_lower for word in research_cues):
        return "research", "Matched scientific/document cues"

    recent_context = ""
    if history:
        recent_context = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')[:160]}" for m in history[-2:]
        )

    router_prompt = (
        f"Loaded papers: {', '.join(loaded_papers[:8])}\n"
        f"Recent context:\n{recent_context or 'None'}\n"
        f"Question: {question}"
    )
    try:
        raw = generate_text(
            prompt=router_prompt,
            system_prompt=_ROUTER_SYSTEM_PROMPT,
            max_tokens=40,
            temperature=0.0,
            json_mode=True,
        )
        parsed = json.loads(raw)
        route_val = str(parsed.get("route", "")).strip().lower()
        if route_val in {"research", "general"}:
            return route_val, "LLM router classification"  # type: ignore[return-value]
    except Exception:
        logger.debug("LLM router classification failed; defaulting to research.", exc_info=True)

    return "research", "Defaulted to research with loaded papers"


class ResearchPilotPipeline:
    """End-to-end ingestion, hybrid retrieval, reranking, grounded QA, and synthesis."""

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

    def _filter_candidates_by_paper(
        self,
        candidates: list[dict],
        paper_filter: list[str] | None,
    ) -> list[dict]:
        if not paper_filter:
            return candidates
        allowed = {name.strip().lower() for name in paper_filter if name.strip()}
        if not allowed:
            return candidates
        return [
            c for c in candidates if str(c.get("source", "")).strip().lower() in allowed
        ]

    def retrieve(
        self,
        question: str,
        retrieval_top_k: int = config.RETRIEVAL_TOP_K,
        rerank_top_k: int = config.RERANK_TOP_K,
        paper_filter: list[str] | None = None,
    ) -> tuple[list[dict], dict[str, float]]:
        if self.index is None or self.bm25_index is None:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")

        t0 = time.perf_counter()
        search_k = retrieval_top_k * 2 if paper_filter else retrieval_top_k
        candidates = search_database(
            question,
            self.index,
            self.chunks,
            self.bm25_index,
            top_k=search_k,
        )
        candidates = self._filter_candidates_by_paper(candidates, paper_filter)[:retrieval_top_k]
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

    def _build_research_prompt(self, question: str, results: list[dict]) -> str:
        context_blocks = []
        for r in results:
            src = r.get("source", "unknown.pdf")
            page = r.get("page", "?")
            chunk_id = r.get("chunk_id", "?")
            text = r.get("text", "")
            header = f"Source: {src}, Page: {page}, Chunk: {chunk_id}"
            context_blocks.append(f"[{header}]\n{text}")

        return (
            f"RESEARCH QUESTION:\n{question}\n\n"
            f"RETRIEVED RESEARCH EXCERPTS:\n" + "\n\n".join(context_blocks) + "\n\n"
            "Answer the question using only these excerpts and include inline citations."
        )

    def answer(
        self,
        question: str,
        mode: RouteMode = "auto",
        history: list[dict[str, str]] | None = None,
        paper_filter: list[str] | None = None,
    ) -> dict:
        total_start = time.perf_counter()
        active_papers = paper_filter if paper_filter else self.loaded_papers
        chosen_route, route_reason = route_query(
            question,
            mode=mode,
            loaded_papers=active_papers,
            history=history,
        )

        if chosen_route == "general" and (mode == "general" or self.index is None):
            t_gen = time.perf_counter()
            response_text = generate_text(
                prompt=question,
                system_prompt=_GENERAL_CHAT_PROMPT,
                history=history,
            )
            generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            report_dict = asdict(
                VerificationReport(
                    is_grounded=True,
                    grounding_score=1.0,
                    citation_precision=1.0,
                    warnings=[],
                )
            )
            return {
                "question": question,
                "route": "general",
                "route_reason": route_reason,
                "answer": response_text,
                "sources": [],
                "verification": report_dict,
                "latency_ms": {
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "generation_ms": generation_ms,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        if self.index is None or self.bm25_index is None:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")

        standalone_query = rewrite_followup_query(question, history)
        results, stage_timings = self.retrieve(standalone_query, paper_filter=paper_filter)

        if not results:
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            empty_dict = asdict(verify_answer("", []))
            return {
                "question": question,
                "rewritten_query": standalone_query,
                "route": "research",
                "route_reason": route_reason,
                "answer": "No relevant information was retrieved from the selected papers.",
                "sources": [],
                "verification": empty_dict,
                "latency_ms": {
                    **stage_timings,
                    "generation_ms": 0.0,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        user_prompt = self._build_research_prompt(question, results)
        t_gen = time.perf_counter()
        response_text = generate_text(
            prompt=user_prompt,
            system_prompt=_RESEARCH_SYSTEM_PROMPT,
            history=history,
        )
        generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        t_ver = time.perf_counter()
        verification = verify_answer(response_text, results)
        verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        return {
            "question": question,
            "rewritten_query": standalone_query,
            "route": "research",
            "route_reason": route_reason,
            "answer": response_text,
            "sources": results,
            "verification": asdict(verification),
            "latency_ms": {
                **stage_timings,
                "generation_ms": generation_ms,
                "verification_ms": verification_ms,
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
        """Stream tokens incrementally as SSE-ready event dicts."""
        total_start = time.perf_counter()
        active_papers = paper_filter if paper_filter else self.loaded_papers
        chosen_route, route_reason = route_query(
            question,
            mode=mode,
            loaded_papers=active_papers,
            history=history,
        )

        if chosen_route == "general" and (mode == "general" or self.index is None):
            yield {
                "type": "meta",
                "route": "general",
                "route_reason": route_reason,
                "sources": [],
                "retrieval_ms": 0.0,
                "rerank_ms": 0.0,
            }
            t_gen = time.perf_counter()
            chunks_out: list[str] = []
            for tok in stream_text(
                prompt=question,
                system_prompt=_GENERAL_CHAT_PROMPT,
                history=history,
            ):
                chunks_out.append(tok)
                yield {"type": "token", "content": tok}

            full_answer = "".join(chunks_out).strip()
            gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            report_dict = asdict(
                VerificationReport(
                    is_grounded=True,
                    grounding_score=1.0,
                    citation_precision=1.0,
                    warnings=[],
                )
            )
            yield {
                "type": "done",
                "route": "general",
                "answer": full_answer,
                "sources": [],
                "verification": report_dict,
                "latency_ms": {
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "generation_ms": gen_ms,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }
            return

        if self.index is None or self.bm25_index is None:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")

        standalone_query = rewrite_followup_query(question, history)
        results, stage_timings = self.retrieve(standalone_query, paper_filter=paper_filter)

        yield {
            "type": "meta",
            "route": "research",
            "route_reason": route_reason,
            "rewritten_query": standalone_query,
            "sources": results,
            **stage_timings,
        }

        if not results:
            fallback = "No relevant information was retrieved from the selected papers."
            yield {"type": "token", "content": fallback}
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            yield {
                "type": "done",
                "route": "research",
                "answer": fallback,
                "sources": [],
                "verification": asdict(verify_answer("", [])),
                "latency_ms": {
                    **stage_timings,
                    "generation_ms": 0.0,
                    "verification_ms": 0.0,
                    "total_ms": total_ms,
                },
            }
            return

        user_prompt = self._build_research_prompt(question, results)
        t_gen = time.perf_counter()
        chunks_out = []
        for tok in stream_text(
            prompt=user_prompt,
            system_prompt=_RESEARCH_SYSTEM_PROMPT,
            history=history,
        ):
            chunks_out.append(tok)
            yield {"type": "token", "content": tok}

        full_answer = "".join(chunks_out).strip()
        generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        t_ver = time.perf_counter()
        verification = verify_answer(full_answer, results)
        verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        yield {
            "type": "done",
            "route": "research",
            "answer": full_answer,
            "sources": results,
            "verification": asdict(verification),
            "latency_ms": {
                **stage_timings,
                "generation_ms": generation_ms,
                "verification_ms": verification_ms,
                "total_ms": total_ms,
            },
        }

    def compare_loaded_papers(
        self,
        max_chunks_per_paper: int = 3,
        paper_filter: list[str] | None = None,
    ) -> dict:
        """Extract structured experimental schemas from ingested papers and compare them."""
        if not self.chunks:
            raise RuntimeError("No papers ingested. Call ingest_papers() first.")

        allowed = (
            {name.strip().lower() for name in paper_filter if name.strip()}
            if paper_filter
            else None
        )

        grouped: dict[str, list[dict]] = defaultdict(list)
        for chunk in self.chunks:
            source = str(chunk.get("metadata", {}).get("source", "unknown"))
            if allowed is not None and source.strip().lower() not in allowed:
                continue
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
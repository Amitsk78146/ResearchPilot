import re
from dataclasses import dataclass
from typing import Literal

RouteMode = Literal["auto", "research", "general"]
ResolvedRoute = Literal["research", "general"]

_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank you|ok|okay|bye)\b[!.?\s]*$",
    re.IGNORECASE,
)

_RESEARCH_SIGNALS = (
    "paper",
    "papers",
    "pdf",
    "document",
    "uploaded",
    "study",
    "studies",
    "author",
    "authors",
    "table",
    "figure",
    "page",
    "section",
    "citation",
    "cite",
    "compare",
    "comparison",
    "catalyst",
    "conversion",
    "ghsv",
    "syngas",
    "methane",
    "reforming",
    "experiment",
    "experimental",
    "results",
    "findings",
    "methodology",
    "stability",
    "selectivity",
    "temperature",
    "according to",
    "in the text",
)

_GENERAL_SIGNALS = (
    "write a python",
    "write code",
    "debug this",
    "email",
    "cover letter",
    "resume",
    "joke",
    "poem",
    "translate",
    "explain like i'm",
    "how do i install",
    "sql query",
    "regex for",
)


@dataclass(frozen=True)
class RouteDecision:
    route: ResolvedRoute
    requested_mode: RouteMode
    reason: str


def route_query(
    question: str,
    mode: RouteMode = "auto",
    loaded_papers: list[str] | None = None,
) -> RouteDecision:
    """Decide whether a prompt should use strict Research RAG or General LLM chat."""
    has_papers = bool(loaded_papers)

    if mode == "general":
        return RouteDecision(
            route="general",
            requested_mode="general",
            reason="User explicitly selected General Chat mode.",
        )

    if mode == "research":
        return RouteDecision(
            route="research",
            requested_mode="research",
            reason="User explicitly selected Research RAG mode.",
        )

    if not has_papers:
        return RouteDecision(
            route="general",
            requested_mode="auto",
            reason="No papers are currently loaded; routing to General Chat.",
        )

    normalized = question.strip().lower()
    if _GREETING_PATTERN.match(normalized):
        return RouteDecision(
            route="general",
            requested_mode="auto",
            reason="Detected conversational greeting.",
        )

    for paper in loaded_papers or []:
        stem = paper.lower().removesuffix(".pdf")
        if paper.lower() in normalized or (len(stem) >= 3 and stem in normalized):
            return RouteDecision(
                route="research",
                requested_mode="auto",
                reason=f"Query references loaded paper '{paper}'.",
            )

    if any(signal in normalized for signal in _RESEARCH_SIGNALS):
        return RouteDecision(
            route="research",
            requested_mode="auto",
            reason="Query contains research/document signals with papers loaded.",
        )

    if any(signal in normalized for signal in _GENERAL_SIGNALS):
        return RouteDecision(
            route="general",
            requested_mode="auto",
            reason="Query matches general-purpose task signals.",
        )

    return RouteDecision(
        route="research",
        requested_mode="auto",
        reason="Defaulting to grounded Research RAG while papers are active.",
    )
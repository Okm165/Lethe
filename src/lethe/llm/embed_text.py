"""Embedding Projection: LLM-generated semantic text for embedding vectors.

Generates concise embedding-optimized text that captures the core fact
from longer content. The embedding model encodes this projection rather
than raw content, improving vector retrieval quality.

Falls back to raw text when LLM is unavailable.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Final

import httpx

if TYPE_CHECKING:
    from lethe.llm.client import LLMClient

from lethe.llm.client import LLMResponseError

log = logging.getLogger(__name__)

_EMBED_TEXT_SYSTEM: Final = (
    "ONE sentence: the specific claim or fact. "
    "Include names, numbers, dates — the details that distinguish this from related content. "
    "No meta-language ('this article', 'the author'). "
    "Good: 'TCP Reno uses AIMD to converge on fair bandwidth allocation' "
    "Bad: 'This discusses network congestion control algorithms'"
)

_EMBED_INPUT_CHAR_LIMIT: Final[int] = 24_000


async def generate_embed_text(llm: LLMClient, raw_text: str) -> str:
    """Generate embedding-optimized text via LLM reasoning.

    Sends up to 24K chars (~6–8K tokens) for claim identification. Full
    content lives in the node; embed_text drives vector retrieval only.
    """
    bounded = raw_text[:_EMBED_INPUT_CHAR_LIMIT]
    try:
        response = await llm.complete_no_think(
            system=_EMBED_TEXT_SYSTEM,
            user=bounded,
        )
        result = response.response_text.strip()
        return result if result else bounded
    except (LLMResponseError, httpx.HTTPError) as exc:
        log.warning(
            "EMBED_TEXT_GEN_FAIL: %s — falling back to bounded text (%d chars)",
            exc,
            len(bounded),
        )
        return bounded


_GOAL_REFORMULATION_SYSTEM: Final = (
    "Restate the request as a research brief: what knowledge domains are involved, "
    "what a thorough answer must cover, and what primary sources would confirm it. "
    "Name entities, technical terms, and verifiable facts. "
    "One dense paragraph — breadth over depth."
)


async def reformulate_goal(goal: str, llm: LLMClient) -> str:
    """Expand a terse user goal into a detailed research objective for embedding."""
    bounded = goal[:_EMBED_INPUT_CHAR_LIMIT]
    try:
        response = await llm.complete_no_think(
            system=_GOAL_REFORMULATION_SYSTEM,
            user=bounded,
        )
        result = response.response_text.strip()
        return result if result else bounded
    except (LLMResponseError, httpx.HTTPError) as exc:
        log.warning("GOAL_REFORMULATE_FAIL: %s — using raw goal", exc)
        return bounded


async def resolve_embed_text(
    raw_text: str,
    llm: LLMClient,
    *,
    stored: str = "",
) -> str:
    """Resolve embed_text: stored value or LLM generation.

    Always returns non-empty string. Callers pass the result to
    embed_doc and the node constructor.
    """
    if stored:
        return stored
    return await generate_embed_text(llm, raw_text)

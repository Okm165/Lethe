"""Tool dispatch, idempotency, and registry.

Definitions and execution colocated — single module for tool operations.
Only web_search currently supported via ResearchEngine.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

if TYPE_CHECKING:
    from lethe.graph.schema import NodeId
    from lethe.search import ResearchEngine

from lethe.embed.static_ops import cosine_similarity as _cos_sim

_WEB_SEARCH: Final = "web_search"

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Result of a tool execution.

    ``query_emb``: blended query embedding for GA scoring at ingest.
    When set, evidence is scored against this rather than the session goal,
    preserving query-local relevance for sub-question research.
    """

    success: bool
    content: str
    evidence_items: tuple[str, ...] = ()
    query_emb: np.ndarray | None = field(default=None)


class IdempotencyStore:
    """In-memory idempotency key → result store with semantic query dedup.

    All mutating operations are serialized by ``_lock`` to prevent races
    when multiple ``execute_tool`` coroutines run in parallel via gather.
    """

    def __init__(self, query_dedup_threshold: float = 0.92) -> None:
        self._store: dict[str, ToolResult] = {}
        self._query_embs: dict[str, list[tuple[np.ndarray, str]]] = {}
        self._query_dedup_threshold = query_dedup_threshold
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> ToolResult | None:
        """Return cached result for key, or None."""
        async with self._lock:
            return self._store.get(key)

    async def put(self, key: str, result: ToolResult) -> None:
        """Store a result under the given idempotency key."""
        async with self._lock:
            self._store[key] = result

    async def find_similar_query(
        self, task_id: NodeId, query_emb: np.ndarray
    ) -> ToolResult | None:
        """Find a semantically similar prior query result for this task."""
        task_key = str(task_id)
        async with self._lock:
            prior = self._query_embs.get(task_key)
            if not prior:
                return None
            for emb, result_key in prior:
                if _cos_sim(query_emb, emb) >= self._query_dedup_threshold:
                    log.debug("QUERY_DEDUP: reusing prior result for task=%s", task_key[:8])
                    return self._store.get(result_key)
        return None

    async def record_query_emb(self, task_id: NodeId, query_emb: np.ndarray, key: str) -> None:
        """Record query embedding for semantic dedup on future calls."""
        async with self._lock:
            task_key = str(task_id)
            if task_key not in self._query_embs:
                self._query_embs[task_key] = []
            self._query_embs[task_key].append((query_emb, key))

    @staticmethod
    def make_key(task_id: NodeId, tool_name: str, params: str) -> str:
        """Build composite idempotency key from task, tool, and params."""
        return f"{task_id}:{tool_name}:{params}"


async def execute_tool(
    tool_name: str,
    task_id: NodeId,
    params_json: str,
    idempotency: IdempotencyStore,
    research_engine: ResearchEngine,
    session_pressure: float,
    time_budget_s: float,
) -> ToolResult:
    """Execute a tool with idempotency check.

    Returns cached result for repeat (task_id, tool_name, params) calls.
    Only web_search is currently supported; unknown tools return failure.
    """
    key = IdempotencyStore.make_key(task_id, tool_name, params_json)
    cached = await idempotency.get(key)
    if cached is not None:
        log.debug("TOOL_CACHED: tool=%s task=%s", tool_name, str(task_id)[:8])
        return cached
    log.debug(
        "TOOL_EXEC: tool=%s task=%s params=%s", tool_name, str(task_id)[:8], params_json[:200]
    )

    if tool_name != _WEB_SEARCH:
        valid = ", ".join(t.name for t in TOOL_DEFS)
        return ToolResult(
            success=False,
            content=f"Unknown tool '{tool_name}' — available: [{valid}]",
        )

    try:
        params_dict: dict[str, str | int | float | bool | list[str] | None] = (
            json.loads(params_json) if params_json else {}
        )
    except json.JSONDecodeError:
        return ToolResult(
            success=False,
            content=f"Invalid JSON in params: {params_json[:80]}",
        )
    raw_queries = params_dict.get("queries") or params_dict.get("query")
    if isinstance(raw_queries, list) and raw_queries:
        queries: list[str] = [str(q) for q in raw_queries if q]
    elif isinstance(raw_queries, str) and raw_queries:
        queries = [raw_queries]
    else:
        return ToolResult(
            success=False,
            content="Missing 'query' or 'queries' parameter",
        )

    query_embs = await asyncio.gather(*(research_engine.embed_query(q) for q in queries))

    non_cached: list[tuple[str, np.ndarray]] = []
    cached_results: list[ToolResult] = []
    for q, q_emb in zip(queries, query_embs, strict=True):
        sem_cached = await idempotency.find_similar_query(task_id, q_emb)
        if sem_cached is not None:
            cached_results.append(sem_cached)
        else:
            non_cached.append((q, q_emb))

    fresh_results = await asyncio.gather(
        *(
            _run_web_research(
                research_engine,
                q,
                q_emb,
                session_pressure=session_pressure,
                time_budget_s=time_budget_s,
            )
            for q, q_emb in non_cached
        ),
        return_exceptions=True,
    )

    all_evidence: list[str] = []
    all_summaries: list[str] = []
    any_success = False
    for cr in cached_results:
        if cr.success:
            any_success = True
            all_evidence.extend(cr.evidence_items)
            if cr.content:
                all_summaries.append(cr.content)

    for i, (q, q_emb) in enumerate(non_cached):
        raw = fresh_results[i]
        if isinstance(raw, BaseException):
            log.warning("MULTI_QUERY_FAIL: query='%s' err=%s", q[:60], raw)
            continue
        q_key = IdempotencyStore.make_key(task_id, tool_name, json.dumps({"query": q}))
        await idempotency.put(q_key, raw)
        await idempotency.record_query_emb(task_id, q_emb, q_key)
        if raw.success:
            any_success = True
            all_evidence.extend(raw.evidence_items)
            all_summaries.append(raw.content)

    if not any_success:
        return ToolResult(
            success=False,
            content="All queries returned no results",
        )

    all_q_embs = [q_emb for _, q_emb in non_cached]
    blended_emb: np.ndarray | None = None
    if all_q_embs:
        stacked = np.stack(all_q_embs)
        mean = stacked.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        blended_emb = mean / norm if norm > 1e-8 else mean

    result = ToolResult(
        success=True,
        content="\n".join(all_summaries),
        evidence_items=tuple(all_evidence),
        query_emb=blended_emb,
    )
    await idempotency.put(key, result)
    log.info(
        "TOOL_RESULT: tool=%s queries=%d fresh=%d cached=%d evidence=%d",
        tool_name,
        len(queries),
        len(non_cached),
        len(cached_results),
        len(all_evidence),
    )
    return result


async def _run_web_research(
    engine: ResearchEngine,
    query: str,
    query_emb: np.ndarray,
    session_pressure: float,
    time_budget_s: float,
) -> ToolResult:
    """Execute a full web research session and return multi-evidence result."""
    hard_deadline = time_budget_s * 1.15 + 30.0
    try:
        research_result = await asyncio.wait_for(
            engine.research(
                query,
                query_emb,
                session_pressure=session_pressure,
                time_budget_s=time_budget_s,
            ),
            timeout=hard_deadline,
        )
    except TimeoutError:
        log.warning(
            "RESEARCH_TIMEOUT: query='%s' hard_deadline=%.0fs",
            query[:60],
            hard_deadline,
        )
        return ToolResult(
            success=False,
            content=f"Research timed out after {hard_deadline:.0f}s for '{query}'",
        )
    except (OSError, httpx.HTTPError, ValueError) as exc:
        log.warning(
            "RESEARCH_FAIL: query='%s' err=%s(%s)",
            query[:60],
            type(exc).__name__,
            str(exc)[:200],
        )
        return ToolResult(
            success=False,
            content=(f"Web search failed for '{query}': {type(exc).__name__}: {str(exc)[:120]}"),
        )

    if not research_result.pages:
        log.info(
            "RESEARCH_EMPTY: query='%s' returned 0 pages",
            query[:80],
        )
        return ToolResult(
            success=False,
            content=f"Search for '{query}' found no relevant pages.",
        )

    log.info(
        "RESEARCH_YIELD: query='%s' -> %d pages, top_ga=%.2f (new evidence gathered)",
        query[:80],
        len(research_result.pages),
        max((p.goal_alignment for p in research_result.pages), default=0.0),
    )

    evidence: list[str] = []
    summaries: list[str] = []
    for page in research_result.pages:
        for chunk in page.chunks:
            evidence.append(f"[{page.title}]({page.url}): {chunk}")
        if page.chunks:
            summaries.append(f"- {page.title}")

    if not evidence:
        return ToolResult(
            success=False,
            content="Pages were fetched but no extractable content was found",
        )

    return ToolResult(
        success=True,
        content="\n".join(summaries),
        evidence_items=tuple(evidence),
        query_emb=query_emb,
    )


# --- Tool Registry ---


@dataclass(frozen=True, slots=True)
class ToolDef:
    """A tool available to the agent."""

    name: str
    description: str
    params_schema: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ToolDef.name must not be empty")
        if not self.description:
            raise ValueError("ToolDef.description must not be empty")


TOOL_DEFS: Final[tuple[ToolDef, ...]] = (
    ToolDef(
        name=_WEB_SEARCH,
        description=(
            "Live web search. Each string in queries launches an independent "
            "concurrent research session — metasearch discovery, page fetch, "
            "and embedding into the knowledge graph. No practical limit on "
            "query count. Standard search operators work: site:domain.com, "
            'filetype:pdf, intitle:phrase, "exact match", -exclusion. '
            "Results appear as evidence on your next turn."
        ),
        params_schema='{"queries": ["string", ...]}',
    ),
)

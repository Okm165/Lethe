"""Tool dispatch, idempotency, and registry.

Definitions and execution colocated — single module for tool operations.
Tools: web_search (SearXNG metasearch), fetch_url (direct URL access).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

if TYPE_CHECKING:
    from lethe.graph.schema import NodeId
    from lethe.search import ResearchEngine

from lethe.embed.static_ops import cosine_similarity as _cos_sim
from lethe.embed.static_ops import unit_vector
from lethe.graph.schema import EMPTY_EMBEDDING

_WEB_SEARCH: Final = "web_search"
_FETCH_URL: Final = "fetch_url"
_FETCH_URL_CONCURRENCY: Final[int] = 8
"""Max parallel URL fetches per fetch_url invocation."""

_MAX_QUERIES: Final[int] = 20
"""Max queries per web_search call — prevents LLM from flooding research."""

_WEB_SEARCH_CONCURRENCY: Final[int] = 4
"""Max concurrent research sessions across all web_search calls.

Without this cap, N queries from asyncio.gather all enter
ResearchEngine._session_sem (default 8) simultaneously, and each session
can spawn up to max_inflight fetch tasks — creating up to 64 concurrent
browser tab requests against 24 total tab slots. Capping at 4 ensures
the browser pool stays ~50-67% utilized without queueing storms."""
_web_search_sem = asyncio.Semaphore(_WEB_SEARCH_CONCURRENCY)

_MAX_URLS: Final[int] = 20
"""Max URLs per fetch_url call — prevents unbounded browser spawns."""

log = logging.getLogger(__name__)


class ToolOutcome(Enum):
    """Discriminated result status for tool executions."""

    SUCCESS = "success"
    FAILURE = "failure"


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Result of a tool execution.

    ``query_emb``: blended query embedding for GA scoring at ingest.
    When non-empty, evidence is scored against this rather than the
    session goal, preserving query-local relevance for sub-question research.

    ``evidence_embeddings``: pre-computed embeddings for evidence_items.
    When provided (shape matches evidence_items count), skips re-embedding
    at ingest time — eliminates redundant GPU work for research results.
    """

    outcome: ToolOutcome
    content: str
    evidence_items: tuple[str, ...] = ()
    query_emb: np.ndarray = field(default_factory=lambda: EMPTY_EMBEDDING)
    evidence_embeddings: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))


class IdempotencyStore:
    """In-memory idempotency key → result store with semantic query dedup.

    All mutating operations are serialized by ``_lock`` to prevent races
    when multiple ``execute_tool`` coroutines run in parallel via gather.
    """

    _MAX_ENTRIES: int = 2000
    _EVICT_BATCH: int = 200

    def __init__(self, query_dedup_threshold: float = 0.92) -> None:
        self._store: dict[str, ToolResult] = {}
        self._query_embs: dict[str, list[tuple[np.ndarray, str]]] = {}
        self._query_dedup_threshold = query_dedup_threshold
        self._lock = asyncio.Lock()
        self._insertion_order: list[str] = []
        self._failed_urls: set[str] = set()

    async def get(self, key: str) -> ToolResult | None:
        """Return cached result for key, or None."""
        async with self._lock:
            return self._store.get(key)

    async def put(self, key: str, result: ToolResult) -> None:
        """Store a result under the given idempotency key."""
        async with self._lock:
            if key not in self._store:
                self._insertion_order.append(key)
            self._store[key] = result
            if len(self._store) > self._MAX_ENTRIES:
                self._evict_oldest()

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
                    cached = self._store.get(result_key)
                    if cached is not None and cached.outcome is ToolOutcome.SUCCESS:
                        log.debug("QUERY_DEDUP: reusing prior result for task=%s", task_key[:8])
                        return cached
        return None

    async def record_query_emb(self, task_id: NodeId, query_emb: np.ndarray, key: str) -> None:
        """Record query embedding for semantic dedup on future calls."""
        async with self._lock:
            task_key = str(task_id)
            if task_key not in self._query_embs:
                self._query_embs[task_key] = []
            self._query_embs[task_key].append((query_emb, key))

    def has_failed_url(self, url: str) -> bool:
        """Check whether a URL was previously recorded as failed."""
        return url in self._failed_urls

    def record_failed_url(self, url: str) -> None:
        """Mark a URL as failed so future retries are blocked."""
        self._failed_urls.add(url)

    def _evict_oldest(self) -> None:
        """Remove oldest entries to bound memory growth."""
        to_evict = self._insertion_order[: self._EVICT_BATCH]
        self._insertion_order = self._insertion_order[self._EVICT_BATCH :]
        evicted_keys = set(to_evict)
        for old_key in to_evict:
            self._store.pop(old_key, None)
        for task_key in list(self._query_embs):
            self._query_embs[task_key] = [
                (emb, rk) for emb, rk in self._query_embs[task_key] if rk not in evicted_keys
            ]
            if not self._query_embs[task_key]:
                del self._query_embs[task_key]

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
    Supported: web_search (metasearch), fetch_url (direct URL access).
    Unknown tools return failure.
    """
    key = IdempotencyStore.make_key(task_id, tool_name, params_json)
    cached = await idempotency.get(key)
    if cached is not None:
        log.debug("TOOL_CACHED: tool=%s task=%s", tool_name, str(task_id)[:8])
        return cached
    log.debug(
        "TOOL_EXEC: tool=%s task=%s params=%s", tool_name, str(task_id)[:8], params_json[:200]
    )

    try:
        params_dict: dict[str, str | int | float | bool | list[str] | None] = (
            json.loads(params_json) if params_json else {}
        )
    except json.JSONDecodeError:
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content=f"Invalid JSON in params: {params_json[:80]}",
        )

    if tool_name == _FETCH_URL:
        raw_urls = params_dict.get("urls") or params_dict.get("url")
        if isinstance(raw_urls, str):
            url_list = [raw_urls]
        elif isinstance(raw_urls, list):
            url_list = [str(u) for u in raw_urls if u]
        else:
            url_list = []
        previously_failed = [u for u in url_list if idempotency.has_failed_url(u)]
        if previously_failed:
            log.info(
                "FETCH_URL_RETRY_BLOCKED: %d URLs already failed: %s",
                len(previously_failed),
                [u[:60] for u in previously_failed[:3]],
            )
        novel_urls = [u for u in url_list if not idempotency.has_failed_url(u)]
        if not novel_urls:
            return ToolResult(
                outcome=ToolOutcome.FAILURE,
                content=(
                    f"All {len(url_list)} URLs have already failed in this session. "
                    "Do NOT retry — use web_search to find alternative sources."
                ),
            )
        if novel_urls != url_list:
            params_dict["urls"] = novel_urls
        result = await _run_url_fetch(research_engine, params_dict)
        if result.outcome is ToolOutcome.SUCCESS:
            await idempotency.put(key, result)
        else:
            for u in novel_urls:
                idempotency.record_failed_url(u)
        return result

    if tool_name != _WEB_SEARCH:
        valid = ", ".join(name for name, _, _ in TOOL_HINTS)
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content=f"Unknown tool '{tool_name}' — available: [{valid}]",
        )

    raw_queries = params_dict.get("queries") or params_dict.get("query")
    if isinstance(raw_queries, list) and raw_queries:
        queries: list[str] = [str(q) for q in raw_queries if q]
    elif isinstance(raw_queries, str) and raw_queries:
        queries = [raw_queries]
    else:
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content="Missing 'query' or 'queries' parameter",
        )
    if len(queries) > _MAX_QUERIES:
        log.warning("QUERY_CAP: %d queries truncated to %d", len(queries), _MAX_QUERIES)
        queries = queries[:_MAX_QUERIES]
    query_embs = await asyncio.gather(*(research_engine.embed_query(q) for q in queries))

    from lethe.progress import emit as _emit

    non_cached: list[tuple[str, np.ndarray]] = []
    cached_results: list[ToolResult] = []
    for q, q_emb in zip(queries, query_embs, strict=True):
        sem_cached = await idempotency.find_similar_query(task_id, q_emb)
        if sem_cached is not None:
            cached_results.append(sem_cached)
        else:
            non_cached.append((q, q_emb))

    if non_cached:
        topics = [q[:60] for q, _ in non_cached[:3]]
        _emit(f"Searching: {'; '.join(topics)}")

    async def _gated_research(q: str, q_emb: np.ndarray) -> ToolResult:
        """Cap concurrent research entries before ResearchEngine._session_sem."""
        async with _web_search_sem:
            return await _run_web_research(
                research_engine,
                q,
                q_emb,
                session_pressure=session_pressure,
                time_budget_s=time_budget_s,
            )

    fresh_results = await asyncio.gather(
        *(_gated_research(q, q_emb) for q, q_emb in non_cached),
        return_exceptions=True,
    )

    all_evidence: list[str] = []
    all_summaries: list[str] = []
    all_emb_parts: list[np.ndarray] = []
    any_success = False
    for cr in cached_results:
        if cr.outcome is ToolOutcome.SUCCESS:
            any_success = True
            all_evidence.extend(cr.evidence_items)
            embs = cr.evidence_embeddings
            if embs.ndim == 2 and embs.shape[0] == len(cr.evidence_items):
                all_emb_parts.append(embs)
            if cr.content:
                all_summaries.append(cr.content)

    failed_queries: list[str] = []
    for i, (q, q_emb) in enumerate(non_cached):
        raw = fresh_results[i]
        if isinstance(raw, BaseException):
            log.warning("MULTI_QUERY_FAIL: query='%s' err=%s", q[:60], raw)
            failed_queries.append(q)
            continue
        if raw.outcome is ToolOutcome.SUCCESS:
            q_key = IdempotencyStore.make_key(task_id, tool_name, json.dumps({"query": q}))
            await idempotency.put(q_key, raw)
            await idempotency.record_query_emb(task_id, q_emb, q_key)
            any_success = True
            all_evidence.extend(raw.evidence_items)
            embs = raw.evidence_embeddings
            if embs.ndim == 2 and embs.shape[0] == len(raw.evidence_items):
                all_emb_parts.append(embs)
            if raw.content:
                all_summaries.append(raw.content)

    if not any_success:
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content="All queries returned no results",
        )

    success_embs: list[np.ndarray] = []
    for cr in cached_results:
        if cr.outcome is ToolOutcome.SUCCESS and cr.query_emb.shape[0] > 0:
            success_embs.append(cr.query_emb)
    for i, (_q, q_emb) in enumerate(non_cached):
        raw = fresh_results[i]
        if not isinstance(raw, BaseException) and raw.outcome is ToolOutcome.SUCCESS:
            success_embs.append(q_emb)
    blended_emb = EMPTY_EMBEDDING
    if success_embs:
        blended_emb = unit_vector(np.stack(success_embs).mean(axis=0))

    content_parts = all_summaries
    if failed_queries:
        content_parts.append(f"({len(failed_queries)} queries failed and returned no results)")

    n_total_emb = sum(e.shape[0] for e in all_emb_parts)
    if all_emb_parts and n_total_emb == len(all_evidence):
        combined_embs = np.vstack(all_emb_parts)
    else:
        combined_embs = np.empty((0, 0))

    result = ToolResult(
        outcome=ToolOutcome.SUCCESS,
        content="\n".join(content_parts),
        evidence_items=tuple(all_evidence),
        query_emb=blended_emb,
        evidence_embeddings=combined_embs,
    )
    await idempotency.put(key, result)
    n_sources = len(all_evidence)
    n_queries = len(non_cached) + len(cached_results)
    _emit(f"Gathered {n_sources} sources from {n_queries} queries")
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
    hard_deadline = time_budget_s * 1.15 + 30.0  # 15% margin + 30s convergence grace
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
            outcome=ToolOutcome.FAILURE,
            content=f"Research timed out for '{query}'",
        )
    except (OSError, httpx.HTTPError, ValueError) as exc:
        log.warning(
            "RESEARCH_FAIL: query='%s' err=%s(%s)",
            query[:60],
            type(exc).__name__,
            str(exc)[:200],
        )
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content=(f"Web search failed for '{query}': {type(exc).__name__}: {str(exc)[:120]}"),
        )

    if not research_result.pages:
        search_degraded = engine.is_search_degraded
        log.info(
            "RESEARCH_EMPTY: query='%s' returned 0 pages search_degraded=%s",
            query[:80],
            search_degraded,
        )
        if search_degraded:
            return ToolResult(
                outcome=ToolOutcome.FAILURE,
                content=(
                    f"Search for '{query}' returned no results — search engines are "
                    "temporarily rate-limited. Avoid further web_search calls for now; "
                    "work with existing evidence or create tasks for later research."
                ),
            )
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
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
    emb_parts: list[np.ndarray] = []
    sorted_pages = sorted(research_result.pages, key=lambda p: p.goal_alignment, reverse=True)
    for page in sorted_pages:
        has_embs = page.chunk_embeddings.ndim == 2 and page.chunk_embeddings.shape[0] == len(
            page.chunks
        )
        for i, chunk in enumerate(page.chunks):
            evidence.append(f"[{page.title}]({page.url}): {chunk}")
            if has_embs:
                emb_parts.append(page.chunk_embeddings[i])
        if page.chunks:
            summaries.append(f"- {page.title}")

    if not evidence:
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content="Pages were fetched but no extractable content was found",
        )

    if len(emb_parts) == len(evidence):
        evidence_embeddings = np.stack(emb_parts)
    else:
        evidence_embeddings = np.empty((0, 0))

    return ToolResult(
        outcome=ToolOutcome.SUCCESS,
        content="\n".join(summaries),
        evidence_items=tuple(evidence),
        query_emb=query_emb,
        evidence_embeddings=evidence_embeddings,
    )


async def _run_url_fetch(
    engine: ResearchEngine,
    params: dict[str, str | int | float | bool | list[str] | None],
) -> ToolResult:
    """Fetch specific URLs directly via the existing crawl pipeline.

    Bypasses SearXNG — the agent supplies URLs it already knows about
    (from search results, training data, or discovered citations).
    Each URL is fetched through the same CloakBrowser/Tor pipeline
    as web_search results. Chunks flow into the standard evidence
    ingest pipeline downstream.
    """
    from lethe.search.adapters import is_fetchable_url

    raw_urls = params.get("urls") or params.get("url")
    if isinstance(raw_urls, str) and raw_urls:
        urls: list[str] = [raw_urls]
    elif isinstance(raw_urls, list) and raw_urls:
        urls = [str(u) for u in raw_urls if u]
    else:
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content="Missing 'url' or 'urls' parameter",
        )

    if len(urls) > _MAX_URLS:
        log.warning("URL_CAP: %d URLs truncated to %d", len(urls), _MAX_URLS)
        urls = urls[:_MAX_URLS]
    fetchable = [u for u in urls if is_fetchable_url(u)]
    n_blocked = len(urls) - len(fetchable)

    from lethe.progress import emit as _emit_fetch

    _emit_fetch(f"Reading {len(fetchable)} source{'s' if len(fetchable) != 1 else ''}")

    if not fetchable:
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content=f"All {len(urls)} URLs are blocked or unfetchable",
        )

    sem = asyncio.Semaphore(_FETCH_URL_CONCURRENCY)

    async def _fetch_single(url: str) -> tuple[str, tuple[str, ...], str]:
        async with sem:
            try:
                result = await engine.crawler.fetch_one(url)
                return (url, result.chunks, result.title)
            except (OSError, httpx.HTTPError, TimeoutError, ValueError) as exc:
                log.warning(
                    "FETCH_URL_FAIL: url=%s %s(%s)",
                    url[:80],
                    type(exc).__name__,
                    str(exc)[:120],
                )
                return (url, (), "")

    results = await asyncio.gather(*(_fetch_single(u) for u in fetchable))

    all_evidence: list[str] = []
    summaries: list[str] = []
    embed_texts: list[str] = []
    for url, chunks, title in results:
        display = title or url
        for chunk in chunks:
            all_evidence.append(f"[{display}]({url}): {chunk}")
        if chunks:
            summaries.append(f"- {display} ({len(chunks)} sections)")
            embed_texts.append(title if title else url)

    if not all_evidence:
        parts = [f"Fetched {len(fetchable)} URLs but no extractable content was found"]
        if n_blocked:
            parts.append(f"({n_blocked} URLs were blocked)")
        return ToolResult(
            outcome=ToolOutcome.FAILURE,
            content=". ".join(parts),
        )

    embs = await asyncio.gather(*(engine.embed_query(t) for t in embed_texts))
    blended_emb = unit_vector(np.stack(embs).mean(axis=0))

    chunk_embs = await engine.embed_batch(all_evidence)
    evidence_embeddings = chunk_embs if chunk_embs.shape[0] > 0 else np.empty((0, 0))

    content_parts = list(summaries)
    if n_blocked:
        content_parts.append(f"({n_blocked} URLs were blocked by host filter)")

    log.info(
        "FETCH_URL_RESULT: requested=%d fetchable=%d blocked=%d evidence=%d",
        len(urls),
        len(fetchable),
        n_blocked,
        len(all_evidence),
    )
    return ToolResult(
        outcome=ToolOutcome.SUCCESS,
        content="\n".join(content_parts),
        evidence_items=tuple(all_evidence),
        query_emb=blended_emb,
        evidence_embeddings=evidence_embeddings,
    )


# --- Tool Registry ---

TOOL_HINTS: Final[tuple[tuple[str, str, str], ...]] = (
    (
        _WEB_SEARCH,
        "Live web search. Each string in queries launches an independent "
        "concurrent research session — metasearch discovery, page fetch, "
        "and embedding into the knowledge graph. Up to 20 queries per call. "
        "Standard search operators work: site:domain.com, "
        'filetype:pdf, intitle:phrase, "exact match", -exclusion. '
        "Results appear as evidence on your next turn.",
        '{"queries": ["string", ...]}',
    ),
    (
        _FETCH_URL,
        "Fetch specific URLs directly and embed their content into the "
        "knowledge graph. Use when you know the exact URL — documentation "
        "pages, API endpoints, audit reports, governance proposals, GitHub "
        "files, or any source you discovered during research. Each URL is "
        "rendered and extracted through the same pipeline as search results. "
        "Results appear as evidence on your next turn.",
        '{"urls": ["string", ...]}',
    ),
)

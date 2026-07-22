"""Agent core: bootstrap, iterate, finalize.

:func:`run` is the single entry point — takes a goal string, returns a final
answer. The HTTP server in :mod:`lethe.server` is the adapter that exposes
this over the Open Responses API wire format with resumable streaming.

Bootstrap: connect Neo4j, create root task, load tools.
Assembly delegated to :mod:`lethe.compose.assembly`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import httpx
import neo4j
import numpy as np

from lethe.compose.assembly import assemble_answer
from lethe.din.schema import SCHEMA_JSON
from lethe.drivers import CoalescingEmbedClient
from lethe.drivers.browser import BrowserPool
from lethe.drivers.stt import STTClient
from lethe.embed.client import HttpEmbedClient
from lethe.embed.signals import INITIAL_SIGNALS, IterationSignals
from lethe.embed.static_ops import cosine_similarity
from lethe.graph.evidence_ingest import NORM_LOWER_BOUND, NORM_UPPER_BOUND
from lethe.graph.queries import get_all_edges, get_all_nodes_map
from lethe.graph.schema import (
    NLI_CONFIDENCE_FLOOR,
    TERMINAL_STATUSES,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeLabel,
    ShortIdPrefix,
    TaskNode,
    TaskPatch,
    TaskStatus,
    new_node_id,
)
from lethe.graph.store import GraphStore, ImmutableNodeError, NodeNotFoundError
from lethe.llm.client import HttpLLMClient
from lethe.llm.embed_text import reformulate_goal
from lethe.loop.budget_mgr import BudgetManager, SignalFreshness, TerminationReason
from lethe.loop.iterate import NliCache, SessionDeps, iterate
from lethe.search import BoundedCrawlProvider, ResearchEngine, SearXNGProvider
from lethe.tools.executor import IdempotencyStore

if TYPE_CHECKING:
    from lethe.config.config import Config, Neo4jConfig
    from lethe.embed.client import EmbedClient
    from lethe.llm.client import LLMClient

log = logging.getLogger(__name__)

_HEALTH_PROBE_TIMEOUT: Final = 5.0

_DEAD_TASK_WARN_THRESHOLD: Final[int] = 4
"""Log a warning after this many unproductive selections (before circuit break)."""

_BOOTSTRAP_CROSS_SIM_FLOOR: Final[float] = 0.3
"""Minimum doc/query embedding cross-similarity for a valid bootstrap."""

_EVIDENCE_STALL_MIN_ITERS: Final[int] = 3
"""Minimum completed iterations before logging evidence stall warning."""

_NLI_ZERO_CONF_WARN_RATIO: Final[float] = 0.8
"""Warn when this fraction of SIMILAR_TO edges have zero NLI confidence."""

_NLI_CACHE_CAP: Final[int] = 200_000
"""Maximum NLI cache entries between iterations. FIFO eviction of oldest
entries when exceeded. Prevents unbounded memory growth in long sessions
while preserving recent classifications for cache deduplication."""

_DEAD_TASK_THRESHOLD: Final[int] = 8
"""Auto-fail a task after this many unproductive selections.

Safety valve preventing infinite stall on ill-defined or dependency-blocked
tasks. The task's effective selection weight already decays via 1/sqrt(1+n)
in _rank_tasks; this is the hard floor for cases where decay alone
isn't sufficient (e.g. the task is the only candidate left)."""

_PHASE_WINDDOWN_PRESSURE: Final[float] = 0.6
"""Budget pressure above which the session is labeled "winding-down"."""

_PHASE_CONVERGING_LEVEL: Final[float] = 0.45
"""Convergence level above which the session is labeled "converging"."""


class _Neo4jFactory(Protocol):
    """Typed subset of neo4j AsyncGraphDatabase.driver.

    Upstream stub declares ``**config: Unknown`` — this Protocol
    narrows the kwargs we actually use to known types.
    """

    def __call__(self, uri: str, *, auth: tuple[str, str], database: str) -> neo4j.AsyncDriver: ...


_NEO4J_DRIVER: Final = "driver"
"""Attribute name on AsyncGraphDatabase — indirected to avoid pyright
evaluating the method's ``**config: Unknown`` kwargs signature."""


def connect_neo4j(cfg: Neo4jConfig) -> neo4j.AsyncDriver:
    """Connect to Neo4j with config credentials."""
    raw = getattr(neo4j.AsyncGraphDatabase, _NEO4J_DRIVER)
    factory: _Neo4jFactory = cast("_Neo4jFactory", raw)
    return factory(
        cfg.uri,
        auth=(cfg.user, cfg.password.get_secret_value()),
        database=cfg.database,
    )


async def _probe_health(base_url: str) -> bool:
    """Try /health then /healthz on each URL — handles comma-separated backends."""
    urls = [u.strip() for u in base_url.split(",") if u.strip()]
    if not urls:
        urls = [base_url]
    for url in urls:
        try:
            async with httpx.AsyncClient(timeout=_HEALTH_PROBE_TIMEOUT) as client:
                for path in ("/health", "/healthz"):
                    resp = await client.get(f"{url}{path}")
                    if resp.is_success:
                        return True
        except (OSError, httpx.HTTPError) as exc:
            log.debug(
                "HEALTH_PROBE_FAIL: url=%s err=%s(%s)",
                url,
                type(exc).__name__,
                exc,
            )
    return False


async def _finalize_tasks_only(
    store: GraphStore,
    embedder: EmbedClient,
    session_id: str = "",
) -> None:
    """Mark non-terminal tasks DONE and fill missing embeddings.

    Lightweight finalization that runs in the session's finally block.
    Skips similarity sync because that is O(n²) for similarity +
    O(50K) for NLI enrichment — 600s+ at scale. The next session's
    ``prepare_similar_sync`` handles edge sync incrementally.
    """
    async with store.transaction() as tx:
        all_nodes = await get_all_nodes_map(tx, session_id=session_id)

    pending = [
        t
        for t in all_nodes.values()
        if isinstance(t, TaskNode) and t.status not in TERMINAL_STATUSES
    ]
    if not pending:
        return

    async def _embed_result(task: TaskNode) -> np.ndarray | None:
        if task.has_result_embedding:
            return None
        summary = task.result_summary or task.description
        try:
            return await embedder.embed_doc(summary)
        except (OSError, httpx.HTTPError, ValueError) as exc:
            log.warning(
                "FINALIZE_EMBED_FAIL: task=%s err=%s(%s)",
                task.short_id,
                type(exc).__name__,
                str(exc)[:150],
            )
            return None

    embs = await asyncio.gather(*[_embed_result(t) for t in pending])

    finalized = 0
    async with store.transaction() as tx:
        for task, result_emb in zip(pending, embs, strict=True):
            patch = TaskPatch(
                status=TaskStatus.DONE,
                result_embedding=result_emb,
            )
            try:
                await store.update_node(tx, task.id, patch)
                finalized += 1
            except (ImmutableNodeError, NodeNotFoundError) as exc:
                log.warning(
                    "FINALIZE_SKIP: task=%s(%s) err=%s(%s)",
                    task.short_id,
                    task.status.value,
                    type(exc).__name__,
                    str(exc)[:150],
                )
    log.info("FINALIZE_TASKS: %d/%d tasks marked DONE", finalized, len(pending))


async def run(
    goal: str,
    config: Config,
    *,
    system_instructions: str = "",
    session_id: str = "",
    progress_queue: asyncio.Queue[str] | None = None,
) -> str:
    """Run a complete Lethe session from goal to final answer.

    The algebra world (embeddings, SVD, convergence) operates on `goal` only —
    the substantive user intent. `system_instructions` (format/schema directives)
    are stored separately and injected at the final LLM composition stage where
    format compliance matters. No serializing/deserializing.

    If ``progress_queue`` is provided, genuine atomic status updates are pushed
    during research. Consumers drain the queue to get real-time visibility.
    """
    from lethe.progress import emit as _emit
    from lethe.progress import set_queue as _set_queue

    _set_queue(progress_queue)

    config.validate()
    session_t0 = time.perf_counter()
    log.info(
        "SESSION_START: goal='%s' (len=%d) budget=[iters=%d wall=%.0fs] n_ctx=%d",
        goal[:140].replace("\n", " "),
        len(goal),
        config.termination.budget_iterations,
        config.termination.wall_clock_timeout_s,
        config.llm_server.n_ctx,
    )

    _emit("Initializing research session")

    driver = connect_neo4j(config.neo4j)
    store = GraphStore(driver, session_id=session_id)
    llm: LLMClient | None = None
    browser: BrowserPool | None = None
    stt: STTClient | None = None
    crawler: BoundedCrawlProvider | None = None
    research_engine: ResearchEngine | None = None
    embedder: EmbedClient | None = None

    try:
        await store.initialize()
        _emit("Connected to knowledge graph")

        inner_embed = HttpEmbedClient(config.embed_server)
        if not await _probe_health(config.embed_server.base_url):
            raise RuntimeError(f"Embed server unreachable at {config.embed_server.base_url}")
        embedder = CoalescingEmbedClient(inner_embed, config.embed_server)

        if not await _probe_health(config.llm_server.base_url):
            raise RuntimeError(f"LLM server unreachable at {config.llm_server.base_url}")
        llm = HttpLLMClient(config.llm_server)

        if not await _probe_health(config.nli.base_url):
            raise RuntimeError(f"NLI server unreachable at {config.nli.base_url}")

        stt_healthy = await _probe_health(config.media.stt_url)
        if not stt_healthy:
            log.warning(
                "HEALTH_STT_UNAVAIL: STT at %s unreachable — "
                "video transcription will fail silently",
                config.media.stt_url,
            )
        searxng_ok = await _probe_health(config.searxng.base_url)
        if not searxng_ok:
            log.warning(
                "HEALTH_SEARXNG_UNAVAIL: SearXNG at %s unreachable — web research will fail",
                config.searxng.base_url,
            )

        _emit("Models ready, preparing research")

        n_deleted = await store.reset_tasks()
        if n_deleted:
            log.info("SESSION_RESET: %d prior tasks cleared, evidence preserved", n_deleted)

        root_task_id = new_node_id()
        root_sid = store.next_short_id(ShortIdPrefix.TASK)
        goal_text = await reformulate_goal(goal, llm)
        goal_doc_emb = await embedder.embed_doc(goal_text)
        goal_query_emb = await embedder.embed_query(
            goal_text,
            instruction="Given a reasoning objective, retrieve tasks and evidence"
            " that advance this goal",
        )
        doc_norm = float(np.linalg.norm(goal_doc_emb))
        query_norm = float(np.linalg.norm(goal_query_emb))
        cross_sim = cosine_similarity(goal_doc_emb, goal_query_emb)
        log.debug(
            "BOOTSTRAP: doc_emb_norm=%.4f query_emb_norm=%.4f cos(doc,query)=%.4f "
            "goal_len=%d reformulated_len=%d dim=%d",
            doc_norm,
            query_norm,
            cross_sim,
            len(goal),
            len(goal_text),
            goal_doc_emb.shape[0],
        )
        if doc_norm < NORM_LOWER_BOUND or doc_norm > NORM_UPPER_BOUND:
            log.warning(
                "BOOTSTRAP_ANOMALY: doc_emb_norm=%.4f (expected ~1.0) — "
                "embedding model may be misconfigured",
                doc_norm,
            )
        if cross_sim < _BOOTSTRAP_CROSS_SIM_FLOOR:
            log.warning(
                "BOOTSTRAP_ANOMALY: doc/query cross-prefix sim=%.4f (very low) — "
                "goal reformulation may have diverged from original intent",
                cross_sim,
            )

        root = TaskNode(
            id=root_task_id,
            short_id=root_sid,
            description=goal,
            embed_text=goal_text,
            created_at=time.time(),
            embedding=goal_doc_emb,
        )
        async with store.transaction() as tx:
            await store.create_node(tx, root)
        budget = BudgetManager.from_config(config.termination)
        log.info("Created root task %s: %s", root_sid, goal)

        _prompt_path = Path(__file__).parent / "config" / "system_prompt.din"
        system_prefix = _prompt_path.read_text()
        from datetime import date as _date

        system_prefix += f"\n\nToday's date: {_date.today().isoformat()}\n"
        system_prefix += (
            f"\nJSON Schema (your output must validate against this):\n{SCHEMA_JSON}\n"
        )
        start_time = time.time()

        raw_provider = SearXNGProvider(config.searxng)
        await raw_provider.wait_ready()
        proxy_urls = config.media.proxy_urls
        browser = BrowserPool(
            config.media.cdp_endpoints,
            max_pages_per_instance=config.media.max_concurrent,
            proxy_urls=proxy_urls or None,
        )
        stt = STTClient(
            config.media.stt_url,
            timeout_s=config.media.stt_timeout_s,
            language=config.media.stt_language,
        )
        crawler = BoundedCrawlProvider(
            browser,
            stt,
            page_timeout_ms=config.media.page_timeout_ms,
            stt_max_duration_s=config.media.stt_max_duration_s,
            fallback_concurrency=config.media.fallback_concurrency,
            proxy_urls=proxy_urls or None,
        )
        research_engine = ResearchEngine(
            provider=raw_provider,
            embedder=embedder,
            config=config.search,
            crawler=crawler,
            ga_floor=config.embed.evidence_ga_floor,
        )

        session_deps = SessionDeps(
            store=store,
            llm=llm,
            embedder=embedder,
            config=config,
            system_prefix=system_prefix,
            root_task_id=root_task_id,
            goal_query_emb=goal_query_emb,
            idempotency=IdempotencyStore(
                query_dedup_threshold=config.embed.query_dedup_threshold,
            ),
            research_engine=research_engine,
            session_id=session_id,
        )

        prev_signals: IterationSignals = INITIAL_SIGNALS
        prev_continuation_note = ""
        prev_zero_yield = 0
        consecutive_stall = 0
        freshness = SignalFreshness.FRESH
        selection_counts: dict[NodeId, int] = {}
        total_selections: dict[NodeId, int] = {}
        total_ops = 0
        total_errors = 0
        term_reason = "unknown"
        root_status = TaskStatus.PENDING

        prev_evidence_ids: frozenset[str] | None = None
        async with store.transaction() as tx:
            if session_id:
                result = await tx.run(
                    "MATCH (e:Evidence {session_id: $sid}) RETURN e.id AS id",
                    sid=session_id,
                )
            else:
                result = await tx.run("MATCH (e:Evidence) RETURN e.id AS id")
            _preserved: set[str] = set()
            async for record in result:
                _preserved.add(record["id"])
            if _preserved:
                prev_evidence_ids = frozenset(_preserved)
                log.info(
                    "SESSION_EVIDENCE_CARRY: %d evidence nodes from prior session "
                    "→ incremental similarity on first iteration",
                    len(_preserved),
                )

        prev_nli_cache: NliCache = {}
        pending_nli: asyncio.Task[NliCache] | None = None

        while True:
            elapsed = time.time() - start_time
            term = budget.should_terminate(
                elapsed,
                root_status,
                prev_signals,
                freshness=freshness,
            )
            if term:
                if pending_nli is not None and not pending_nli.done():
                    pending_nli.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await pending_nli
                log.info(
                    "SESSION_TERMINATE: reason=%s after iter=%d elapsed=%.0fs — %s",
                    term.reason.value,
                    budget.iterations_completed,
                    elapsed,
                    term.details,
                )
                term_reason = term.reason.value
                _emit(f"Research complete — {term.details}")
                break

            if pending_nli is not None:
                try:
                    nli_result = await pending_nli
                    if nli_result:
                        prev_nli_cache.update(nli_result)
                        if len(prev_nli_cache) > _NLI_CACHE_CAP:
                            excess = len(prev_nli_cache) - _NLI_CACHE_CAP
                            for k in list(prev_nli_cache)[:excess]:
                                del prev_nli_cache[k]
                        log.debug(
                            "NLI_DRAIN: merged %d pairs from previous iteration background task",
                            len(nli_result),
                        )
                except asyncio.CancelledError:
                    pass
                except Exception:
                    log.warning("NLI_DRAIN_FAIL: background NLI task failed", exc_info=True)
                pending_nli = None

            remaining_s = max(0.0, config.termination.wall_clock_timeout_s - elapsed)
            _emit(f"[{budget.iterations_completed + 1}/{budget.budget_iterations}] Researching...")
            result = await iterate(
                ctx=session_deps,
                budget=budget,
                prev_signals=prev_signals,
                selection_counts=total_selections,
                prev_continuation_note=prev_continuation_note,
                prev_zero_yield=prev_zero_yield,
                session_pressure=budget.pressure,
                time_budget_s=remaining_s,
                prev_evidence_ids=prev_evidence_ids,
                prev_nli_cache=prev_nli_cache,
            )
            if result is None:
                log.info(
                    "SESSION_TERMINATE: reason=no_ready_tasks after iter=%d — "
                    "all tasks resolved, nothing left to explore",
                    budget.iterations_completed,
                )
                term_reason = TerminationReason.NO_READY_TASKS.value
                _emit("All questions answered")
                break

            if result.ops_applied > 0:
                selection_counts[result.task_id] = selection_counts.get(result.task_id, 0) + 1
            total_selections[result.task_id] = total_selections.get(result.task_id, 0) + 1
            n_sel = total_selections[result.task_id]
            n_productive = selection_counts.get(result.task_id, 0)
            if n_sel >= _DEAD_TASK_WARN_THRESHOLD and n_productive == 0:
                log.warning(
                    "DEAD_TASK: task=%s selected %d times, %d productive — "
                    "task may be ill-defined or dependencies unsatisfied",
                    result.task_id,
                    n_sel,
                    n_productive,
                )
                if n_sel >= _DEAD_TASK_THRESHOLD:
                    log.warning(
                        "CIRCUIT_BREAKER: auto-failing task=%s after %d "
                        "unproductive selections — prevents infinite stall",
                        result.task_id,
                        n_sel,
                    )
                    async with store.transaction() as tx_cb:
                        await store.update_node(
                            tx_cb,
                            result.task_id,
                            TaskPatch(
                                status=TaskStatus.FAILED,
                                result_summary=(
                                    f"Auto-failed: selected {n_sel} times with no progress"
                                ),
                            ),
                        )
            total_ops += result.ops_applied
            total_errors += result.errors

            phase = (
                "winding-down"
                if budget.pressure > _PHASE_WINDDOWN_PRESSURE
                else "converging"
                if budget.convergence > _PHASE_CONVERGING_LEVEL
                else "exploring"
            )

            if result.ops_applied == 0 and result.errors > 0:
                log.warning(
                    "DATA_FLOW_ISSUE: iter=%d zero ops with %d errors — "
                    "check LLM output parsing and graph write integrity",
                    budget.iterations_completed,
                    result.errors,
                )
            if (
                result.evidence_delta == 0
                and result.ops_applied > 0
                and budget.iterations_completed >= _EVIDENCE_STALL_MIN_ITERS
            ):
                log.warning(
                    "EVIDENCE_STALL: iter=%d applied %d ops but Δevidence=0 — "
                    "operations may be pure task management without new research",
                    budget.iterations_completed,
                    result.ops_applied,
                )

            async with store.transaction() as tx:
                root_node = await store.get_node(tx, root_task_id, NodeLabel.TASK)
                assert isinstance(root_node, TaskNode)
                root_status = root_node.status

            if root_status is TaskStatus.DONE:
                log.info(
                    "ROOT_DONE: iter=%d — root task finalized by agent, skipping to assembly",
                    budget.iterations_completed,
                )
                term_reason = TerminationReason.ROOT_COMPLETE.value
                _emit("All research objectives satisfied")
                break

            if (
                result.evidence_delta < max(5, result.n_evidence // 50)
                and budget.convergence >= 0.85
                and budget.iterations_completed >= 4
            ):
                consecutive_stall += 1
                if consecutive_stall >= 2:
                    if pending_nli is not None and not pending_nli.done():
                        pending_nli.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await pending_nli
                    log.info(
                        "FORCED_TERMINATE: convergence=%.3f stall=%d iters=%d — "
                        "agent stuck without producing new evidence, forcing assembly",
                        budget.convergence,
                        consecutive_stall,
                        budget.iterations_completed,
                    )
                    term_reason = TerminationReason.CONVERGENCE.value
                    _emit(f"Evidence saturated at {budget.convergence * 100:.0f}% confidence")
                    break
            elif result.signals.stability_ema >= 0.99 and budget.iterations_completed >= 5:
                consecutive_stall += 1
                if consecutive_stall >= 2:
                    if pending_nli is not None and not pending_nli.done():
                        pending_nli.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await pending_nli
                    log.info(
                        "FORCED_TERMINATE_SATURATED: stab_ema=%.3f convergence=%.3f "
                        "iters=%d — embedding space frozen, no new information",
                        result.signals.stability_ema,
                        budget.convergence,
                        budget.iterations_completed,
                    )
                    term_reason = TerminationReason.CONVERGENCE.value
                    _emit("Knowledge space fully explored")
                    break
            else:
                consecutive_stall = 0

            freshness = (
                SignalFreshness.FRESH
                if result.evidence_delta > 0 or result.ops_applied > 0
                else SignalFreshness.STALE
            )
            if freshness is SignalFreshness.STALE:
                log.debug(
                    "SIGNALS_STALE: iter=%d evidence_delta=%d ops=%d errors=%d — "
                    "plateau recording deferred",
                    budget.iterations_completed,
                    result.evidence_delta,
                    result.ops_applied,
                    result.errors,
                )
            prev_signals = result.signals
            prev_evidence_ids = result.evidence_ids
            pending_nli = result.pending_nli_task

            _emit(
                f"[{budget.iterations_completed}/{budget.budget_iterations}] "
                f"{phase} · {result.n_evidence} sources · "
                f"{budget.convergence * 100:.0f}% confidence"
            )

            log.info(
                "PROGRESS: iter=%d/%d [%s] | convergence=%.0f%% pressure=%.0f%% "
                "budget=%.0f%% spent | ga=%.3f nov=%.3f stab=%.3f | "
                "graph=[tasks=%d(done=%d) evidence=%d] | "
                "ops=%d errors=%d tokens=%d",
                budget.iterations_completed,
                budget.budget_iterations,
                phase,
                budget.convergence * 100.0,
                budget.pressure * 100.0,
                budget.progress * 100.0,
                prev_signals.goal_alignment,
                prev_signals.novelty,
                prev_signals.stability_ema,
                result.n_tasks,
                result.n_tasks_done,
                result.n_evidence,
                result.ops_applied,
                result.errors,
                budget.tokens_spent,
            )
            prev_continuation_note = result.continuation_note
            prev_zero_yield = result.zero_yield_calls
            budget.record_zero_yield(
                result.zero_yield_calls,
                evidence_delta=result.evidence_delta,
            )

        async with store.transaction() as tx_stats:
            pre_assembly_nodes = await get_all_nodes_map(tx_stats, session_id=session_id)
            pre_assembly_edges = await get_all_edges(tx_stats, session_id=session_id)

        edge_type_counts: dict[str, int] = {}
        for e in pre_assembly_edges:
            edge_type_counts[e.etype.value] = edge_type_counts.get(e.etype.value, 0) + 1
        n_ev_final = sum(
            1 for n in pre_assembly_nodes.values() if isinstance(n, EvidenceNode) and n.is_active
        )
        n_tasks_final = sum(1 for n in pre_assembly_nodes.values() if isinstance(n, TaskNode))
        n_done_final = sum(
            1 for n in pre_assembly_nodes.values() if isinstance(n, TaskNode) and n.is_done
        )
        n_similar = edge_type_counts.get("SIMILAR_TO", 0)
        n_produced = edge_type_counts.get("PRODUCED", 0)
        n_nli_enriched = sum(
            1
            for e in pre_assembly_edges
            if e.etype == EdgeType.SIMILAR_TO and e.props.confidence > NLI_CONFIDENCE_FLOOR
        )
        n_nli_zero = n_similar - n_nli_enriched
        log.info(
            "PRE_ASSEMBLY_GRAPH: tasks=%d(done=%d) evidence=%d "
            "edges=[produced=%d similar=%d(nli_enriched=%d nli_zero=%d) "
            "total=%d] reason=%s",
            n_tasks_final,
            n_done_final,
            n_ev_final,
            n_produced,
            n_similar,
            n_nli_enriched,
            n_nli_zero,
            len(pre_assembly_edges),
            term_reason,
        )
        if n_similar > 0 and n_nli_zero > n_similar * _NLI_ZERO_CONF_WARN_RATIO:
            log.warning(
                "NLI_HEALTH_FINAL: %d/%d SIMILAR_TO edges have zero NLI confidence — "
                "NLI server may have been unreachable or circuit-broken during session",
                n_nli_zero,
                n_similar,
            )

        _emit(f"Assembling final answer from {n_ev_final} findings")

        try:
            final = await assemble_answer(
                store,
                llm,
                config,
                root_task_id,
                goal_doc_emb,
                system_instructions=system_instructions,
                session_id=session_id,
            )
        except Exception as exc:
            log.warning(
                "ASSEMBLE_FAIL: falling back to root result err=%s(%s)",
                type(exc).__name__,
                str(exc)[:200],
            )
            try:
                async with store.transaction() as tx:
                    root_node = await store.get_node(tx, root_task_id, NodeLabel.TASK)
                    assert isinstance(root_node, TaskNode)
                final = root_node.display_result
            except Exception:
                log.warning("FALLBACK_FAIL: returning goal as answer")
                final = goal
        session_dt = time.perf_counter() - session_t0
        log.info(
            "SESSION_DONE: %.1fs iters=%d ops=%d errors=%d tokens=%d answer_len=%d reason=%s",
            session_dt,
            budget.iterations_completed,
            total_ops,
            total_errors,
            budget.tokens_spent,
            len(final),
            term_reason,
        )
        return final

    finally:
        if embedder is not None:
            try:
                await _finalize_tasks_only(store, embedder, session_id=session_id)
            except (Exception, asyncio.CancelledError):
                log.warning("FINALIZE_TASKS_FAIL: raised on session exit", exc_info=True)
        for name, resource in [
            ("research_engine", research_engine),
            ("stt", stt),
            ("browser", browser),
            ("llm", llm),
            ("embedder", embedder),
            ("driver", driver),
        ]:
            if resource is None:
                continue
            try:
                await resource.close()
            except (Exception, asyncio.CancelledError):
                log.warning("CLEANUP_FAIL: %s.close() raised", name, exc_info=True)

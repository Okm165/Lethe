"""Agent core: bootstrap, iterate, finalize.

:func:`run` is the single entry point — takes a goal string, returns a final
answer. The HTTP server in :mod:`lethe.server` is the adapter that exposes
this over the OpenAI chat completions wire format.

Bootstrap: connect Neo4j, create root task, load tools.
Assembly delegated to :mod:`lethe.compose.assembly`.
"""

from __future__ import annotations

import asyncio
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
from lethe.drivers.browser import BrowserClient
from lethe.drivers.stt import STTClient
from lethe.embed.client import HttpEmbedClient
from lethe.embed.signals import INITIAL_SIGNALS, IterationSignals
from lethe.embed.static_ops import cosine_similarity
from lethe.graph.indexes import sync_similar_edges
from lethe.graph.queries import get_all_edges, get_all_nodes_map
from lethe.graph.schema import (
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
from lethe.llm.client import HttpLLMClient, LLMResponseError
from lethe.llm.embed_text import reformulate_goal
from lethe.loop.budget_mgr import BudgetManager, SignalFreshness, TerminationReason
from lethe.loop.iterate import SessionDeps, iterate
from lethe.search import BoundedCrawlProvider, ResearchEngine, SearXNGProvider
from lethe.tools.executor import IdempotencyStore

if TYPE_CHECKING:
    from lethe.config.config import Config, Neo4jConfig, NliConfig
    from lethe.embed.client import EmbedClient
    from lethe.llm.client import LLMClient

log = logging.getLogger(__name__)

_HEALTH_PROBE_TIMEOUT: Final = 5.0


class _Neo4jFactory(Protocol):
    """Typed subset of neo4j AsyncGraphDatabase.driver.

    Upstream stub declares ``**config: Unknown`` — this Protocol
    narrows the kwargs we actually use to known types.
    """

    def __call__(self, uri: str, *, auth: tuple[str, str], database: str) -> neo4j.AsyncDriver: ...


_NEO4J_DRIVER: Final = "driver"
"""Attribute name on AsyncGraphDatabase — indirected to avoid pyright
evaluating the method's ``**config: Unknown`` kwargs signature."""


def _connect_neo4j(cfg: Neo4jConfig) -> neo4j.AsyncDriver:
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
            log.warning(
                "HEALTH_PROBE_FAIL: url=%s err=%s(%s)",
                url,
                type(exc).__name__,
                exc,
            )
    return False


async def _finalize_graph(
    store: GraphStore,
    embedder: EmbedClient,
    *,
    similar_threshold: float,
    nli_config: NliConfig,
) -> None:
    """Mark non-terminal tasks DONE, fill missing embeddings, sync SIMILAR_TO.

    No mechanical composition — ``assemble_answer`` handles user-facing
    output via DFS peaks + MMR ordering. This only cleans up graph state.
    """
    async with store.transaction() as tx:
        all_nodes = await get_all_nodes_map(tx)

    pending = [
        t
        for t in all_nodes.values()
        if isinstance(t, TaskNode) and t.status not in TERMINAL_STATUSES
    ]
    if pending:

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
                return task.embedding if task.has_embedding else None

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
        log.info("FINALIZE_GRAPH: %d/%d tasks marked DONE", finalized, len(pending))

    async with store.transaction() as tx:
        final_nodes = await get_all_nodes_map(tx)
        final_edges = await get_all_edges(tx)
    await sync_similar_edges(store, final_nodes, similar_threshold, nli_config, final_edges)


async def run(goal: str, config: Config, *, system_instructions: str = "") -> str:
    """Run a complete Lethe session from goal to final answer.

    The algebra world (embeddings, SVD, convergence) operates on `goal` only —
    the substantive user intent. `system_instructions` (format/schema directives)
    are stored separately and injected at the final LLM composition stage where
    format compliance matters. No serializing/deserializing.
    """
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

    driver = _connect_neo4j(config.neo4j)
    store = GraphStore(driver)
    llm: LLMClient | None = None
    browser: BrowserClient | None = None
    stt: STTClient | None = None
    crawler: BoundedCrawlProvider | None = None
    research_engine: ResearchEngine | None = None
    embedder: EmbedClient | None = None

    try:
        await store.initialize()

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

        await store.clear_session()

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
        if doc_norm < 0.9 or doc_norm > 1.1:
            log.warning(
                "BOOTSTRAP_ANOMALY: doc_emb_norm=%.4f (expected ~1.0) — "
                "embedding model may be misconfigured",
                doc_norm,
            )
        if cross_sim < 0.3:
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
        system_prefix += (
            f"\n\nJSON Schema (your output must validate against this):\n{SCHEMA_JSON}\n"
        )
        start_time = time.time()

        raw_provider = SearXNGProvider(config.searxng)
        await raw_provider.wait_ready()
        browser = BrowserClient(
            config.media.cdp_endpoint,
            max_pages=config.media.max_concurrent,
            proxy_url=config.media.proxy_url,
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
            proxy_url=config.media.proxy_url,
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
        )

        prev_signals: IterationSignals = INITIAL_SIGNALS
        prev_continuation_note = ""
        prev_zero_yield = 0
        freshness = SignalFreshness.FRESH
        selection_counts: dict[NodeId, int] = {}
        total_selections: dict[NodeId, int] = {}
        total_ops = 0
        total_errors = 0
        term_reason = "unknown"
        root_status = TaskStatus.PENDING

        while True:
            elapsed = time.time() - start_time
            term = budget.should_terminate(
                elapsed,
                root_status,
                prev_signals,
                freshness=freshness,
            )
            if term:
                log.info(
                    "SESSION_TERMINATE: reason=%s after iter=%d elapsed=%.0fs — %s",
                    term.reason.value,
                    budget.iterations_completed,
                    elapsed,
                    term.details,
                )
                term_reason = term.reason.value
                break

            remaining_s = max(0.0, config.termination.wall_clock_timeout_s - elapsed)
            result = await iterate(
                ctx=session_deps,
                budget=budget,
                prev_signals=prev_signals,
                selection_counts=total_selections,
                prev_continuation_note=prev_continuation_note,
                prev_zero_yield=prev_zero_yield,
                session_pressure=budget.pressure,
                time_budget_s=remaining_s,
            )
            if result is None:
                log.info(
                    "SESSION_TERMINATE: reason=no_ready_tasks after iter=%d — "
                    "all tasks resolved, nothing left to explore",
                    budget.iterations_completed,
                )
                term_reason = TerminationReason.NO_READY_TASKS.value
                break

            if result.ops_applied > 0:
                selection_counts[result.task_id] = selection_counts.get(result.task_id, 0) + 1
            total_selections[result.task_id] = total_selections.get(result.task_id, 0) + 1
            n_sel = total_selections[result.task_id]
            n_productive = selection_counts.get(result.task_id, 0)
            _DEAD_TASK_THRESHOLD = 8
            if n_sel >= 4 and n_productive == 0:
                log.warning(
                    "DEAD_TASK: task=%s selected %d/%d times but 0 productive — "
                    "task may be ill-defined or dependencies unsatisfied",
                    result.task_id,
                    n_sel,
                    _DEAD_TASK_THRESHOLD,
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
                if budget.pressure > 0.6
                else "converging"
                if budget.convergence > 0.45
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
                and budget.iterations_completed >= 3
            ):
                log.warning(
                    "EVIDENCE_STALL: iter=%d applied %d ops but Δevidence=0 — "
                    "operations may be pure task management without new research",
                    budget.iterations_completed,
                    result.ops_applied,
                )

            substantive = result.evidence_delta > 0 or result.ops_applied > 0
            freshness = (
                SignalFreshness.FRESH
                if substantive and result.errors == 0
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

            async with store.transaction() as tx:
                root_node = await store.get_node(tx, root_task_id, NodeLabel.TASK)
                assert isinstance(root_node, TaskNode)
                root_status = root_node.status

        async with store.transaction() as tx_stats:
            pre_assembly_nodes = await get_all_nodes_map(tx_stats)
            pre_assembly_edges = await get_all_edges(tx_stats)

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
            if e.etype == EdgeType.SIMILAR_TO and e.props.confidence > 0.01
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
        if n_similar > 0 and n_nli_zero > n_similar * 0.8:
            log.warning(
                "NLI_HEALTH_FINAL: %d/%d SIMILAR_TO edges have zero NLI confidence — "
                "NLI server may have been unreachable or circuit-broken during session",
                n_nli_zero,
                n_similar,
            )

        try:
            final = await assemble_answer(
                store,
                llm,
                config,
                root_task_id,
                goal_doc_emb,
                system_instructions=system_instructions,
            )
        except (OSError, httpx.HTTPError, ValueError, LLMResponseError) as exc:
            log.warning(
                "ASSEMBLE_FAIL: falling back to root result err=%s(%s)",
                type(exc).__name__,
                str(exc)[:200],
            )
            async with store.transaction() as tx:
                root_node = await store.get_node(tx, root_task_id, NodeLabel.TASK)
                assert isinstance(root_node, TaskNode)
            final = root_node.display_result

        await _finalize_graph(
            store,
            embedder,
            similar_threshold=config.embed.similar_to_creation_threshold,
            nli_config=config.nli,
        )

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
        if research_engine is not None:
            await research_engine.close()
        if stt is not None:
            await stt.close()
        if browser is not None:
            await browser.close()
        if llm is not None:
            await llm.close()
        if embedder is not None:
            await embedder.close()
        await driver.close()

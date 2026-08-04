"""Iteration coordinator (composition root).

Wires: select task → compose context → call LLM → parse DIN →
apply operations → post-update signals.

Delegates domain logic to focused modules: apply_ops handles DIN
execution, evidence_ingest handles chunk/embed/persist, embed_text
handles LLM projection.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np
from neo4j.exceptions import TransientError

from lethe.context import compose_context
from lethe.context.expand import expand
from lethe.din.operations import ContinueOp, DINOperation, ParseResult
from lethe.din.parse_json import parse
from lethe.din.read import build_nli_landscape, serialize
from lethe.din.schema import GUIDED_SCHEMA
from lethe.embed.batch_ops import goal_projected_gap
from lethe.embed.signals import (
    IterationSignals,
    SignalInputs,
    compute_iteration_signals,
)
from lethe.embed.spectral import SharedSVD, warp_toward_goal
from lethe.embed.static_ops import cosine_similarity, normalize_cosine
from lethe.graph.indexes import (
    NliScores,
    commit_similar_sync,
    enrich_plan_with_nli,
    incremental_nli_enrich,
    prepare_similar_sync,
    refine_strengths_nli,
)
from lethe.graph.queries import (
    detect_cycles,
    extract_evidence_data,
    get_all_edges,
    get_all_nodes_map,
    get_snapshot,
    iter_tasks,
    ready_set,
    task_depth_weights,
)
from lethe.graph.schema import (
    NLI_SCORING_THRESHOLD,
    Edge,
    EdgeType,
    EvidenceNode,
    GraphSnapshot,
    NodeId,
    NodeType,
    ShortId,
    TaskNode,
    TaskPatch,
    TaskStatus,
    din_escape,
    estimate_tokens,
)
from lethe.llm.client import LLMResponse, LLMResponseError, compute_thinking_budget
from lethe.loop.apply_ops import (
    ApplyResult,
    PrecomputedEmb,
    apply_graph_ops,
    execute_calls_and_ingest,
    precompute_embeddings,
)
from lethe.loop.budget_mgr import BudgetManager  # noqa: TCH001
from lethe.tools.executor import TOOL_HINTS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from lethe.config.config import Config, NliConfig
    from lethe.embed.client import EmbedClient
    from lethe.graph.store import GraphStore, Tx
    from lethe.llm.client import LLMClient
    from lethe.search import ResearchEngine
    from lethe.tools.executor import IdempotencyStore

log = logging.getLogger(__name__)

_ORPHAN_DEPTH_WEIGHT: Final = 1e-4
"""Near-zero depth weight for tasks absent from the depth map (deprioritize)."""

_TASK_GA_FLOOR: Final[float] = 0.01
"""Additive GA floor for task ranking.
Ensures diminishing returns applies even when all GAs are zero,
preventing the first-created task from dominating indefinitely."""

_DEFICIT_FLOOR: Final[float] = 0.05
"""Minimum effective deficit for task scoring.
Prevents zero-deficit degeneracy when all tasks are well-covered."""

_DEFICIT_SCALE: Final[float] = 0.95
"""Complement of _DEFICIT_FLOOR: ``effective = floor + scale × deficit``."""

_HEALTH_NORM_LOWER: Final[float] = 0.8
"""Loose lower bound for embedding norm health warning (wider than ingest band)."""

_HEALTH_NORM_UPPER: Final[float] = 1.2
"""Loose upper bound for embedding norm health warning (wider than ingest band)."""

_GA_REGRESSION_RATIO: Final[float] = 0.8
"""Flag GA regression when new GA < prev_GA × this ratio."""

_GA_REGRESSION_MIN: Final[float] = 0.3
"""Only flag GA regression when prev_GA exceeds this floor."""

_TX_RETRIES: Final[int] = 3
"""Neo4j transaction retry count for transient errors."""

_TX_RETRY_BASE_SLEEP_S: Final[float] = 0.5
"""Base sleep between transaction retries (multiplied by attempt number)."""


def _build_adjacency_from_edges(
    edges: tuple[Edge, ...],
) -> dict[NodeId, tuple[NodeId, ...]]:
    """Build PPR adjacency map from an edge list in Python.

    Mirrors ``get_adjacency_map()`` logic but avoids a separate Neo4j
    round-trip. Bidirectional for PRODUCED/SUBTASK_OF, forward-only for
    others, excludes SIMILAR_TO and self-loops.
    """
    adj: dict[NodeId, list[NodeId]] = {}
    for e in edges:
        if e.etype == EdgeType.SIMILAR_TO or e.src == e.tgt:
            continue
        adj.setdefault(e.src, []).append(e.tgt)
        if e.etype in (EdgeType.SUBTASK_OF, EdgeType.PRODUCED):
            adj.setdefault(e.tgt, []).append(e.src)
    return {k: tuple(v) for k, v in adj.items()}


@dataclass(frozen=True, slots=True)
class SessionDeps:
    """Session-scoped dependencies wired once at bootstrap.

    Immutable infrastructure + config needed by ``iterate()``.
    Per-iteration mutable state (pressure, remaining time) is
    passed as explicit parameters — not stored here.
    """

    store: GraphStore
    llm: LLMClient
    embedder: EmbedClient
    config: Config
    system_prefix: str
    root_task_id: NodeId
    goal_query_emb: np.ndarray
    idempotency: IdempotencyStore
    research_engine: ResearchEngine
    session_id: str = ""


_DEFICIT_TOP_K: int = 64
"""Reduced-rank coverage for task deficit computation.

Full-rank SVD coverage → 1.0 when rank ≈ n_evidence, killing task
differentiation. Using only top-k directions captures the DOMINANT
evidence patterns while leaving unexplored niches visible.
"""


def _batch_task_deficits(
    tasks: tuple[TaskNode, ...],
    svd: SharedSVD,
) -> np.ndarray:
    """Vectorized evidence deficit for all tasks via reduced-rank coverage.

    Uses top-k SVD directions (dominant evidence patterns) instead of
    full-rank to prevent deficit saturation at high evidence counts.
    deficit_i = 1 - coverage_topk_i. Degenerate SVD → all deficits=1.
    """
    n = len(tasks)
    if n == 0:
        return np.ones(n, dtype=np.float32)

    valid_indices = [i for i, t in enumerate(tasks) if t.has_embedding]
    if not valid_indices:
        return np.ones(n, dtype=np.float32)

    task_matrix = np.stack([tasks[i].embedding for i in valid_indices])

    rank = svd.s.shape[0]
    if rank <= _DEFICIT_TOP_K:
        coverage = svd.coverage(task_matrix)
    else:
        truncated = SharedSVD(
            s=svd.s[:_DEFICIT_TOP_K],
            vt=svd.vt[:_DEFICIT_TOP_K],
        )
        coverage = truncated.coverage(task_matrix)

    deficits = np.ones(n, dtype=np.float32)
    deficits[valid_indices] = 1.0 - coverage
    return deficits


def _rank_tasks(
    ready_tasks: tuple[TaskNode, ...],
    goal_alignment_map: Mapping[NodeId, float],
    depth_weights: Mapping[NodeId, float],
    selection_counts: Mapping[NodeId, int],
) -> tuple[TaskNode, ...]:
    """Rank ready tasks by (GA + floor) × depth_weight × 1/√(1+n) diminishing.

    A small floor ensures diminishing returns applies even when all GAs are 0,
    preventing the first-created task from being selected indefinitely.
    """
    if not ready_tasks:
        return ()
    scored: list[tuple[float, TaskNode]] = []
    for task in ready_tasks:
        ga = goal_alignment_map.get(task.id, 0.0)
        dw = depth_weights.get(task.id, _ORPHAN_DEPTH_WEIGHT)
        diminishing = 1.0 / math.sqrt(1.0 + selection_counts.get(task.id, 0))
        score = (ga + _TASK_GA_FLOOR) * dw * diminishing
        scored.append((score, task))
    scored.sort(key=lambda x: -x[0])
    log.debug(
        "RANK_RESULT: winner=%s(%.4f) runner_up=%s(%.4f) n=%d",
        scored[0][1].short_id,
        scored[0][0],
        scored[1][1].short_id if len(scored) > 1 else "none",
        scored[1][0] if len(scored) > 1 else 0.0,
        len(scored),
    )
    return tuple(task for _, task in scored)


NliCache = dict[tuple[str, str], NliScores]
"""Pre-classified NLI scores keyed by (src_id, tgt_id).
Populated by incremental_nli_enrich during apply phase and merged
into the next iteration's enrich_plan_with_nli to avoid redundant
GPU classification calls."""


@dataclass(frozen=True, slots=True)
class IterationResult:
    """Outcome of a single iteration."""

    task_id: NodeId
    ops_applied: int
    errors: int
    continuation_note: str = ""
    zero_yield_calls: int = 0
    signals: IterationSignals = field(default_factory=IterationSignals)
    n_tasks: int = 0
    n_tasks_done: int = 0
    n_evidence: int = 0
    evidence_delta: int = 0
    evidence_ids: frozenset[str] = field(default_factory=frozenset)
    pending_nli_task: asyncio.Task[NliCache] | None = field(
        default=None,
        compare=False,
        hash=False,
    )
    """Background NLI pre-enrichment task carried across iteration boundaries.
    The caller (main.py) should drain this before the next iterate() call
    and merge results into prev_nli_cache. This lets NLI GPU work overlap
    with PROGRESS logging, PSI computation, and next iteration's graph load."""

    def __post_init__(self) -> None:
        if self.ops_applied < 0:
            raise ValueError("ops_applied must be >= 0")
        if self.errors < 0:
            raise ValueError("errors must be >= 0")


async def iterate(
    ctx: SessionDeps,
    budget: BudgetManager,
    prev_signals: IterationSignals,
    selection_counts: Mapping[NodeId, int],
    prev_continuation_note: str = "",
    prev_zero_yield: int = 0,
    *,
    session_pressure: float = 0.0,
    time_budget_s: float = 0.0,
    prev_evidence_ids: frozenset[str] | None = None,
    prev_nli_cache: NliCache | None = None,
) -> IterationResult | None:
    """Execute one iteration of the reasoning loop. Returns None when no tasks are ready.

    Pipeline phases:
      1. **TX1 — select + context**: read graph, run PPR expansion, score
         candidates, pack into token budget, build DIN-Read prompt.
      2. **LLM call**: send system + DIN-Read + WARN block, receive
         DIN operations. Parse and validate against graph snapshot.
      3. **Pre-embed**: generate embed_text projections for new operations
         and embed them before the write transaction.
      4. **TX2 — apply graph ops**: write non-CallOp operations to the
         graph (create tasks, ingest evidence, update statuses). CallOps
         are collected for parallel execution after commit.
      5. **Parallel tool calls**: execute CallOps via ``asyncio.gather``
         outside the write lock, batch-embed results, then ingest evidence
         in a separate transaction.
      6. **TX_sig — signals**: compute iteration signals (GA, novelty,
         stability, convergence) from the post-write graph state.

    Returns ``IterationResult`` with updated signals, continuation note,
    and budget consumption for the outer loop in ``main.run()``.
    """
    store = ctx.store
    llm = ctx.llm
    config = ctx.config
    embedder = ctx.embedder
    system_prefix = ctx.system_prefix
    root_task_id = ctx.root_task_id
    goal_query_emb = ctx.goal_query_emb

    iteration_num = budget.iterations_completed + 1
    iter_t0 = time.perf_counter()

    # === TX1a: Read graph + select task. TX1b: Write NLI edges + snapshot ===
    # NLI enrichment runs BETWEEN the two transactions to avoid holding
    # Neo4j locks during DeBERTa HTTP calls (can block 30s+).
    cached_desired_edges: tuple[Edge, ...] | None = None
    _nli_bg_task: asyncio.Task[tuple[Edge, ...]] | None = None
    for _tx_attempt in range(_TX_RETRIES):
        try:
            async with store.transaction() as tx:
                ready_tasks = await ready_set(tx, session_id=ctx.session_id)
                raw_nodes = await get_all_nodes_map(tx, session_id=ctx.session_id)
                all_nodes: dict[NodeId, NodeType] = {
                    nid: n
                    for nid, n in raw_nodes.items()
                    if not (isinstance(n, EvidenceNode) and n.superseded)
                }
                raw_edges = await get_all_edges(tx, session_id=ctx.session_id)
                all_edges = tuple(
                    e for e in raw_edges if e.src in all_nodes and e.tgt in all_nodes
                )

                n_evidence_pre = sum(1 for n in all_nodes.values() if isinstance(n, EvidenceNode))
                pre_apply_evidence_ids = frozenset(
                    str(nid) for nid, n in all_nodes.items() if isinstance(n, EvidenceNode)
                )
                pre_ev_embs, _ = extract_evidence_data(all_nodes)
                n_superseded = sum(
                    1 for n in raw_nodes.values() if isinstance(n, EvidenceNode) and n.superseded
                )
                if n_superseded > 0:
                    log.info(
                        "GRAPH_SUPERSEDED: %d evidence nodes superseded (excluded from PPR)",
                        n_superseded,
                    )
                step1_dt = time.perf_counter() - iter_t0

                _n_tasks = sum(1 for n in all_nodes.values() if isinstance(n, TaskNode))
                _edge_counts = Counter(e.etype.value for e in all_edges)
                log.info(
                    "ITER_GRAPH: iter=%d tasks=%d evidence=%d(sup=%d) edges=%d(%s) "
                    "ready=%d load_ms=%d",
                    iteration_num,
                    _n_tasks,
                    n_evidence_pre,
                    n_superseded,
                    len(all_edges),
                    dict(_edge_counts),
                    len(ready_tasks),
                    int(step1_dt * 1000),
                )

                if not ready_tasks:
                    pending = [
                        n
                        for n in all_nodes.values()
                        if isinstance(n, TaskNode) and not n.is_terminal
                    ]
                    if not pending:
                        log.info("No ready tasks — session should terminate")
                        return None
                    # Deadlock: tasks exist but none are ready. Fail the oldest
                    # blocked task to break the cycle, then retry.
                    deadlock = min(pending, key=lambda t: t.created_at)
                    log.warning(
                        "DEADLOCK: %d non-terminal tasks but ready_set empty — "
                        "failing oldest blocked task %s.",
                        len(pending),
                        deadlock.short_id,
                    )
                    await store.update_node(
                        tx,
                        deadlock.id,
                        TaskPatch(
                            status=TaskStatus.FAILED,
                            result_summary="Blocked by unresolvable dependency cycle",
                        ),
                    )
                    continue  # TX commits via __aexit__; retry with unblocked graph

                if root_task_id not in all_nodes:
                    log.error(
                        "ROOT_MISSING: %s not in graph — session corrupted",
                        root_task_id,
                    )
                    return None
                root_node = all_nodes[root_task_id]
                assert isinstance(root_node, TaskNode)

                ga_map: dict[NodeId, float] = {}

                pressure = budget.pressure
                # Use goal_query_emb for both warp direction AND GA measurement.
                # Previously warped toward goal_doc_emb but measured GA against
                # goal_query_emb — asymmetric embedding prefixes meant warp could
                # ANTI-ALIGN tasks (moving in doc-space doesn't help query-space GA).
                # Unifying to query-space ensures warp and scoring share geometry.
                gap_unit, unexplored = goal_projected_gap(goal_query_emb, prev_signals.shared_svd)
                gap_dir = gap_unit * unexplored

                svd = prev_signals.shared_svd
                task_deficits = _batch_task_deficits(ready_tasks, svd)

                _n_warped = 0
                _n_warp_hurt = 0
                for i, rt in enumerate(ready_tasks):
                    if rt.has_embedding:
                        warped = warp_toward_goal(rt.embedding, goal_query_emb, pressure, gap_dir)
                        raw_ga = cosine_similarity(warped, goal_query_emb)
                        pre_warp_ga = normalize_cosine(
                            cosine_similarity(rt.embedding, goal_query_emb)
                        )
                        post_warp_ga = normalize_cosine(raw_ga)
                        deficit = float(task_deficits[i])
                        effective_deficit = _DEFICIT_FLOOR + _DEFICIT_SCALE * deficit
                        ga_map[rt.id] = post_warp_ga * effective_deficit
                        delta = post_warp_ga - pre_warp_ga
                        if abs(delta) > 0.01:
                            _n_warped += 1
                        if delta < -0.02:
                            _n_warp_hurt += 1
                if _n_warped > 0:
                    log.debug(
                        "WARP_EFFECT: %d/%d tasks GA shifted (hurt=%d pressure=%.3f gap=%.4f)",
                        _n_warped,
                        len(ready_tasks),
                        _n_warp_hurt,
                        pressure,
                        float(np.linalg.norm(gap_dir)),
                    )
                if _n_warp_hurt > len(ready_tasks) * 0.5:
                    log.warning(
                        "WARP_DIVERGENCE: %d/%d tasks lost GA from warp "
                        "— gap direction may be anti-aligned with "
                        "current task embeddings (pressure=%.3f)",
                        _n_warp_hurt,
                        len(ready_tasks),
                        pressure,
                    )

                dw_map = task_depth_weights(all_nodes, root_task_id, edges=all_edges)

                ga_vals = list(ga_map.values())
                if ga_vals:
                    log.debug(
                        "ALGEBRA_HEALTH: iter=%d ready=%d ga=[min=%.4f max=%.4f mean=%.4f] "
                        "pressure=%.4f gap_norm=%.4f deficit=[min=%.4f max=%.4f mean=%.4f]",
                        iteration_num,
                        len(ready_tasks),
                        min(ga_vals),
                        max(ga_vals),
                        sum(ga_vals) / len(ga_vals),
                        pressure,
                        float(np.linalg.norm(gap_dir)),
                        float(task_deficits.min()),
                        float(task_deficits.max()),
                        float(task_deficits.mean()),
                    )

                ranked = _rank_tasks(
                    ready_tasks,
                    goal_alignment_map=ga_map,
                    depth_weights=dw_map,
                    selection_counts=selection_counts,
                )
                task = ranked[0]
                runner_up = ranked[1].short_id if len(ranked) > 1 else "-"
                task_ga = ga_map.get(task.id, 0.0)
                task_sel = selection_counts.get(task.id, 0)
                from lethe.progress import emit as _emit

                _emit(f"Focusing: {task.description[:80]}")

                log.info(
                    "TASK_SELECT: task=%s ga=%.3f depth_w=%.2f sel=%d ready=%d runner_up=%s",
                    task.short_id,
                    task_ga,
                    dw_map.get(task.id, _ORPHAN_DEPTH_WEIGHT),
                    task_sel,
                    len(ready_tasks),
                    runner_up,
                )
                await store.update_node(tx, task.id, TaskPatch(status=TaskStatus.ACTIVE))

                _sim_t0 = time.perf_counter()
                sim_plan = await prepare_similar_sync(
                    tx,
                    all_nodes,
                    threshold=config.embed.similar_to_creation_threshold,
                    typed_edges=tuple(all_edges),
                    prev_evidence_ids=prev_evidence_ids,
                    session_id=ctx.session_id,
                )
            _sim_dt = time.perf_counter() - _sim_t0

            has_nli_work = bool(sim_plan.new_edges or sim_plan.stale_edges)
            _nli_t0 = time.perf_counter()
            if cached_desired_edges is not None:
                desired_edges = cached_desired_edges
            elif has_nli_work:
                desired_edges = sim_plan.desired
                _nli_bg_task = asyncio.create_task(
                    enrich_plan_with_nli(
                        sim_plan,
                        all_nodes,
                        config.nli,
                        nli_cache=prev_nli_cache,
                    )
                )
            else:
                desired_edges = sim_plan.desired
            _nli_dt = time.perf_counter() - _nli_t0

            _commit_t0 = time.perf_counter()
            async with store.transaction() as tx:
                await commit_similar_sync(tx, sim_plan, desired_edges)
                if desired_edges:
                    non_similar = tuple(e for e in all_edges if e.etype != EdgeType.SIMILAR_TO)
                    all_edges = non_similar + tuple(desired_edges)
                adjacency = _build_adjacency_from_edges(all_edges)
                snapshot = await get_snapshot(tx, session_id=ctx.session_id)
            _commit_dt = time.perf_counter() - _commit_t0

            if desired_edges:
                n_enriched = sum(
                    1 for e in desired_edges if e.props.confidence >= NLI_SCORING_THRESHOLD
                )
                budget.nli_coverage = n_enriched / max(len(desired_edges), 1)
            elif n_evidence_pre >= 2:
                # Edges expected but none produced — keep previous coverage
                pass
            else:
                # Cold start (< 2 evidence nodes) — NLI not applicable yet.
                # Previously set to 1.0 which inflated the ψ NLI gate,
                # allowing premature convergence before any NLI ran.
                budget.nli_coverage = 0.0

            if has_nli_work:
                _nli_await_t0 = time.perf_counter()
                if _nli_bg_task is not None:
                    try:
                        enriched = await _nli_bg_task
                        desired_edges = enriched
                        cached_desired_edges = enriched
                        async with store.transaction() as tx_nli:
                            await commit_similar_sync(tx_nli, sim_plan, enriched)
                        non_similar = tuple(e for e in all_edges if e.etype != EdgeType.SIMILAR_TO)
                        all_edges = non_similar + tuple(enriched)
                    except Exception as exc:
                        log.warning(
                            "NLI_BG_FAIL: %s(%s) — using unenriched edges",
                            type(exc).__name__,
                            str(exc)[:80],
                        )
                    _nli_bg_task = None
                await refine_strengths_nli(store, all_nodes, desired_edges)
                _nli_await_dt = time.perf_counter() - _nli_await_t0
                if desired_edges:
                    n_enriched = sum(
                        1 for e in desired_edges if e.props.confidence >= NLI_SCORING_THRESHOLD
                    )
                    budget.nli_coverage = n_enriched / max(len(desired_edges), 1)
                _emit(f"Analyzing {len(desired_edges)} connections")
            else:
                _nli_await_dt = 0.0

            _ppr_t0 = time.perf_counter()
            candidates = expand(
                task,
                all_nodes,
                adjacency,
                goal_query_emb,
                config.context,
                edges=all_edges,
                budget_pressure=pressure,
            )
            _ppr_dt = time.perf_counter() - _ppr_t0
            dep_ids = frozenset(
                e.tgt for e in all_edges if e.src == task.id and e.etype == EdgeType.DEPENDS_ON
            )
            parent_id = next(
                (e.tgt for e in all_edges if e.etype == EdgeType.SUBTASK_OF and e.src == task.id),
                None,
            )
            warn_lines = _build_warn_lines(
                task,
                all_nodes,
                all_edges,
                svd,
                prev_zero_yield,
                parent_id,
                selection_counts,
                session_pressure=session_pressure,
                convergence=budget.convergence,
            )
            warn_tokens = (
                sum(estimate_tokens(f"=WARN {din_escape(w)}") for w in warn_lines)
                if warn_lines
                else 0
            )
            goal_desc = (
                f"{task.description}\nRoot goal: {root_node.primary_text}"
                if parent_id is not None
                else root_node.primary_text
            )
            tools_text = "=TOOLS\n" + "\n".join(
                f"  {name} — {desc}\n    params: {schema}" for name, desc, schema in TOOL_HINTS
            )
            dynamic_framing = (
                warn_tokens
                + estimate_tokens(goal_desc)
                + estimate_tokens(prev_continuation_note)
                + estimate_tokens(tools_text)
                + estimate_tokens(system_prefix)
            )
            positioned = compose_context(
                candidates,
                goal_query_emb,
                n_ctx=config.llm_server.n_ctx,
                ctx_cfg=config.context,
                budget_pressure=pressure,
                current_task_id=task.id,
                goal_task_id=root_task_id,
                dependency_ids=dep_ids,
                framing_tokens=config.context.din_framing_tokens + dynamic_framing,
                svd=svd,
                edges=all_edges,
            )

            n_packed = len(positioned)
            n_ev_candidates = sum(1 for c in candidates if isinstance(c.node, EvidenceNode))
            n_ev_packed = sum(
                1
                for zone in (positioned.head, positioned.bulk, positioned.tail)
                for cn, _ in zone
                if isinstance(cn.node, EvidenceNode)
            )
            log.info(
                "CONTEXT_PACK: iter=%d candidates=%d packed=%d evidence=[%d/%d] pressure=%.3f",
                iteration_num,
                len(candidates),
                n_packed,
                n_ev_packed,
                n_ev_candidates,
                pressure,
            )
            if (
                n_ev_candidates >= _EV_BACKLOG_MIN_CANDIDATES
                and n_ev_packed / n_ev_candidates < _EV_BACKLOG_PACK_RATIO
            ):
                warn_lines = (*warn_lines, "[evidence backlog]")

            packed_nids: frozenset[NodeId] = frozenset(
                c.node.id
                for zone in (positioned.head, positioned.bulk, positioned.tail)
                for c, _ in zone
            )
            landscape = build_nli_landscape(all_edges, packed_nids)
            if landscape:
                warn_lines = (*warn_lines, landscape)
                log.debug("NLI_LANDSCAPE: %s", landscape)

            id_to_short: dict[NodeId, ShortId] = {t.id: t.short_id for t in iter_tasks(all_nodes)}
            for n in all_nodes.values():
                if isinstance(n, EvidenceNode) and n.short_id:
                    id_to_short[n.id] = n.short_id
            _ser_t0 = time.perf_counter()
            din_read = serialize(
                positioned,
                warnings=warn_lines,
                goal_description=goal_desc,
                edges=all_edges,
                id_to_short=id_to_short,
                tool_hints=TOOL_HINTS,
                continuation_note=prev_continuation_note,
            )
            _ser_dt = time.perf_counter() - _ser_t0
            log.info(
                "CTX_TIMING: sim=%.1fs nli_sched=%.1fs commit=%.1fs "
                "nli_await=%.1fs ppr=%.1fs compose=%.1fs serialize=%.1fs "
                "total=%.1fs",
                _sim_dt,
                _nli_dt,
                _commit_dt,
                _nli_await_dt,
                _ppr_dt,
                time.perf_counter()
                - iter_t0
                - step1_dt
                - _sim_dt
                - _nli_dt
                - _commit_dt
                - _nli_await_dt
                - _ppr_dt
                - _ser_dt,
                _ser_dt,
                time.perf_counter() - iter_t0 - step1_dt,
            )
            break
        except TransientError:
            cached_desired_edges = None
            if _nli_bg_task is not None:
                _nli_bg_task.cancel()
                _nli_bg_task = None
            if _tx_attempt == _TX_RETRIES - 1:
                raise
            log.warning("NEO4J_TRANSIENT: retry %d/%d", _tx_attempt + 1, _TX_RETRIES)
            await asyncio.sleep(_TX_RETRY_BASE_SLEEP_S * (_tx_attempt + 1))
    else:
        raise AssertionError("unreachable")
    step2_dt = time.perf_counter() - iter_t0 - step1_dt

    # === LLM call — no transaction held ===
    complexity = max(prev_signals.novelty, 1.0 - prev_signals.stability_ema)
    thinking_budget = compute_thinking_budget(
        complexity,
        config.thinking_budget.min_tokens,
        config.thinking_budget.max_tokens,
    )
    thinking_budget = budget.adjust_thinking_budget(thinking_budget, config.thinking_budget)

    actual_prompt_tokens = estimate_tokens(system_prefix) + estimate_tokens(din_read)
    n_ctx = config.llm_server.n_ctx
    prompt_ceiling = n_ctx - thinking_budget
    if actual_prompt_tokens > prompt_ceiling:
        min_think = config.thinking_budget.min_tokens
        available = n_ctx - actual_prompt_tokens
        if available >= min_think:
            log.warning(
                "PREFLIGHT_OVERSIZE: prompt=%d > ceiling=%d — reducing thinking %d→%d to fit",
                actual_prompt_tokens,
                prompt_ceiling,
                thinking_budget,
                available,
            )
            thinking_budget = available
        else:
            overflow = actual_prompt_tokens - n_ctx
            chars_per_token = max(len(din_read) / max(estimate_tokens(din_read), 1), 2.5)
            trim_chars = int(overflow * chars_per_token * 1.15)
            if trim_chars > 0 and trim_chars < len(din_read):
                din_read = din_read[: len(din_read) - trim_chars]
                actual_prompt_tokens = estimate_tokens(system_prefix) + estimate_tokens(din_read)
                log.warning(
                    "PREFLIGHT_TRUNCATE: overflow=%d tokens — trimmed %d chars "
                    "from DIN tail, prompt now %d tokens (n_ctx=%d)",
                    overflow,
                    trim_chars,
                    actual_prompt_tokens,
                    n_ctx,
                )
            available = n_ctx - actual_prompt_tokens
            clamped = max(0, available)
            if actual_prompt_tokens > n_ctx:
                log.warning(
                    "PREFLIGHT_CRITICAL: prompt=%d tokens > n_ctx=%d even after "
                    "truncation — thinking=%d→%d, output quality will degrade",
                    actual_prompt_tokens,
                    n_ctx,
                    thinking_budget,
                    clamped,
                )
            thinking_budget = clamped
    from lethe.progress import emit as _emit_llm

    _emit_llm("Planning next steps")

    try:
        structured = await llm.complete_structured(
            system_prefix,
            din_read,
            thinking_budget,
            partial(parse, snapshot=snapshot),
            guided_json_schema=GUIDED_SCHEMA,
            max_repair_attempts=config.termination.max_repair_attempts,
        )
    except (LLMResponseError, httpx.HTTPError) as exc:
        log.error(
            "LLM_FAIL: iter=%d task=%s desc='%s' err=%s(%s)",
            iteration_num,
            task.short_id,
            task.description[:80],
            type(exc).__name__,
            str(exc)[:200],
        )
        async with store.transaction() as tx_err:
            await store.update_node(tx_err, task.id, TaskPatch(status=TaskStatus.PENDING))
        budget.complete_iteration()
        log.warning(
            "STALE_SIGNALS: returning previous iteration's signals after LLM failure — "
            "convergence calculation uses stale data (may drift)",
        )
        _fail_n_tasks = sum(1 for n in all_nodes.values() if isinstance(n, TaskNode))
        _fail_n_done = sum(1 for n in all_nodes.values() if isinstance(n, TaskNode) and n.is_done)
        return IterationResult(
            task_id=task.id,
            ops_applied=0,
            errors=1,
            signals=prev_signals,
            n_tasks=_fail_n_tasks,
            n_tasks_done=_fail_n_done,
            n_evidence=n_evidence_pre,
            evidence_ids=pre_apply_evidence_ids,
        )
    llm_response = structured.llm_response
    parse_result = structured.parse_result
    budget.record_tokens(structured.total_prompt_tokens, structured.total_completion_tokens)
    n_ops = len(parse_result.operations) if parse_result.operations else 0
    _emit_llm(f"Decided on {n_ops} next steps")
    if structured.attempts > 1:
        log.info("STEP4_REPAIRED: recovered after %d attempts", structured.attempts)
    if not parse_result.operations or parse_result.diagnostics:
        level = log.debug if parse_result.operations else log.warning
        for diag in parse_result.diagnostics:
            level(
                "STEP4_PARSE_DIAG: [%s] %s",
                diag.error_type.value,
                diag.suggestion[:200],
            )

    step3_dt = time.perf_counter() - iter_t0 - step1_dt - step2_dt

    ops_to_apply = parse_result.operations
    if n_ops > 0:
        _emit_llm(f"Working on {n_ops} tasks")
    try:
        pre_embs = await precompute_embeddings(ops_to_apply, llm, embedder)
    except Exception as exc:
        log.error(
            "PREEMBED_CRASH: iter=%d task=%s err=%s — reverting to PENDING",
            iteration_num,
            task.short_id,
            exc,
        )
        async with store.transaction() as tx_safe:
            await store.update_node(tx_safe, task.id, TaskPatch(status=TaskStatus.PENDING))
        budget.complete_iteration()
        return IterationResult(
            task_id=task.id,
            ops_applied=0,
            errors=1,
            signals=prev_signals,
            evidence_ids=pre_apply_evidence_ids,
        )

    return await _apply_and_finalize(
        store=store,
        ctx=ctx,
        task=task,
        ops_to_apply=ops_to_apply,
        pre_embs=pre_embs,
        snapshot=snapshot,
        all_nodes=all_nodes,
        budget=budget,
        prev_signals=prev_signals,
        pre_ev_embs=pre_ev_embs,
        goal_query_emb=goal_query_emb,
        session_pressure=session_pressure,
        time_budget_s=time_budget_s,
        llm_response=llm_response,
        parse_result=parse_result,
        iter_t0=iter_t0,
        step1_dt=step1_dt,
        step2_dt=step2_dt,
        step3_dt=step3_dt,
        iteration_num=iteration_num,
        n_evidence_pre=n_evidence_pre,
        pre_apply_evidence_ids=pre_apply_evidence_ids,
        prev_nli_cache=prev_nli_cache,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _apply_and_finalize(
    *,
    store: GraphStore,
    ctx: SessionDeps,
    task: TaskNode,
    ops_to_apply: tuple[DINOperation, ...],
    pre_embs: dict[int, PrecomputedEmb],
    snapshot: GraphSnapshot,
    all_nodes: dict[NodeId, NodeType],
    budget: BudgetManager,
    prev_signals: IterationSignals,
    pre_ev_embs: np.ndarray,
    goal_query_emb: np.ndarray,
    session_pressure: float,
    time_budget_s: float,
    llm_response: LLMResponse,
    parse_result: ParseResult,
    iter_t0: float,
    step1_dt: float,
    step2_dt: float,
    step3_dt: float,
    iteration_num: int,
    n_evidence_pre: int,
    pre_apply_evidence_ids: frozenset[str],
    prev_nli_cache: NliCache | None = None,
) -> IterationResult:
    """TX2 → tool-calls → ingest → signals → accounting.

    Wrapped so that ANY unhandled exception still reverts the task to PENDING
    and advances the iteration budget, preventing zombie ACTIVE tasks.
    """
    iters_before = budget.iterations_completed
    try:
        return await _apply_and_finalize_inner(
            store=store,
            ctx=ctx,
            task=task,
            ops_to_apply=ops_to_apply,
            pre_embs=pre_embs,
            snapshot=snapshot,
            all_nodes=all_nodes,
            budget=budget,
            prev_signals=prev_signals,
            pre_ev_embs=pre_ev_embs,
            goal_query_emb=goal_query_emb,
            session_pressure=session_pressure,
            time_budget_s=time_budget_s,
            llm_response=llm_response,
            parse_result=parse_result,
            iter_t0=iter_t0,
            step1_dt=step1_dt,
            step2_dt=step2_dt,
            step3_dt=step3_dt,
            iteration_num=iteration_num,
            n_evidence_pre=n_evidence_pre,
            pre_apply_evidence_ids=pre_apply_evidence_ids,
            prev_nli_cache=prev_nli_cache,
        )
    except Exception as exc:
        log.error(
            "ITER_CRASH: iter=%d task=%s err=%s(%s) — reverting ACTIVE→PENDING",
            iteration_num,
            task.short_id,
            type(exc).__name__,
            str(exc)[:200],
        )
        try:
            async with store.transaction() as tx_safe:
                await store.update_node(
                    tx_safe,
                    task.id,
                    TaskPatch(status=TaskStatus.PENDING),
                )
        except Exception:
            log.warning("REVERT_FAIL: could not revert task=%s", task.short_id, exc_info=True)
        if budget.iterations_completed == iters_before:
            budget.complete_iteration()
        return IterationResult(
            task_id=task.id,
            ops_applied=0,
            errors=1,
            signals=prev_signals,
            evidence_ids=pre_apply_evidence_ids,
        )


async def _apply_and_finalize_inner(
    *,
    store: GraphStore,
    ctx: SessionDeps,
    task: TaskNode,
    ops_to_apply: tuple[DINOperation, ...],
    pre_embs: dict[int, PrecomputedEmb],
    snapshot: GraphSnapshot,
    all_nodes: dict[NodeId, NodeType],
    budget: BudgetManager,
    prev_signals: IterationSignals,
    pre_ev_embs: np.ndarray,
    goal_query_emb: np.ndarray,
    session_pressure: float,
    time_budget_s: float,
    llm_response: LLMResponse,
    parse_result: ParseResult,
    iter_t0: float,
    step1_dt: float,
    step2_dt: float,
    step3_dt: float,
    iteration_num: int,
    n_evidence_pre: int,
    pre_apply_evidence_ids: frozenset[str],
    prev_nli_cache: NliCache | None = None,
) -> IterationResult:
    """Inner implementation — may raise; caller handles revert."""

    # === Transaction 2: Graph ops + cycle detection ===
    post_edges: tuple[Edge, ...] | None = None
    async with store.transaction() as tx2:
        if not ops_to_apply:
            log.warning(
                "STEP5_NO_OPS: iter=%d task=%s diagnostics=%d — reverting to PENDING",
                iteration_num,
                task.short_id,
                len(parse_result.diagnostics),
            )
            await store.update_node(tx2, task.id, TaskPatch(status=TaskStatus.PENDING))
        continuation_note = next(
            (op.note for op in ops_to_apply if isinstance(op, ContinueOp) and op.note), ""
        )

        graph_result, pending_calls = await apply_graph_ops(
            ops_to_apply,
            ctx,
            tx2,
            task,
            snapshot,
            all_nodes=all_nodes,
            pre_embs=pre_embs,
        )
        ops_applied = graph_result.ops_applied

        if ops_applied > 0:
            post_edges = await get_all_edges(tx2, session_id=ctx.session_id)
            cycle = detect_cycles(post_edges)
            if cycle:
                log.error("CYCLE_DETECTED: %s — rolling back transaction", cycle)
                await tx2.rollback()
                async with store.transaction() as tx_revert:
                    await store.update_node(
                        tx_revert, task.id, TaskPatch(status=TaskStatus.PENDING)
                    )
                budget.complete_iteration()
                return IterationResult(
                    task_id=task.id,
                    ops_applied=0,
                    errors=1,
                    signals=prev_signals,
                    evidence_ids=pre_apply_evidence_ids,
                )

    # Phase 2+3: parallel tool calls + evidence ingest (no write lock held)
    call_result = ApplyResult(0, 0, 0)
    nli_bg_task: asyncio.Task[NliCache] | None = None
    pre_ingest_ev = {
        str(nid) for nid, n in graph_result.all_nodes.items() if isinstance(n, EvidenceNode)
    }
    if pending_calls:
        call_result = await execute_calls_and_ingest(
            pending_calls,
            ctx,
            graph_result,
            session_pressure=session_pressure,
            time_budget_s=time_budget_s,
        )
        ops_applied += call_result.ops_applied

    # Background NLI for ALL new evidence — covers both EvidenceOp (TX2)
    # and CallOp ingest paths. Previously only triggered for CallOp,
    # leaving direct EvidenceOps unenriched until next ctx-phase sync.
    new_ev_nodes = tuple(
        n
        for nid, n in graph_result.all_nodes.items()
        if isinstance(n, EvidenceNode) and str(nid) not in pre_ingest_ev
    )
    if new_ev_nodes and ctx.config.nli.base_url:
        parents_of: dict[str, set[str]] = {}
        _parent_edges = post_edges
        if _parent_edges is None:
            async with store.transaction() as _tx_edges:
                _parent_edges = await get_all_edges(_tx_edges, session_id=ctx.session_id)
        for e in _parent_edges:
            if e.etype == EdgeType.PRODUCED:
                parents_of.setdefault(str(e.tgt), set()).add(str(e.src))

        async def _bg_nli(
            nodes: tuple[EvidenceNode, ...],
            all_n: dict[NodeId, NodeType],
            nli_cfg: NliConfig,
            thresh: float,
            cache_in: NliCache | None,
            parent_map: dict[str, set[str]] | None = None,
        ) -> NliCache:
            try:
                cache = await incremental_nli_enrich(
                    nodes,
                    all_n,
                    nli_cfg,
                    thresh,
                    nli_cache=cache_in,
                    parents_of=parent_map,
                )
                if cache:
                    log.info(
                        "INCREMENTAL_NLI: pre-enriched %d pairs for %d new evidence nodes",
                        len(cache),
                        len(nodes),
                    )
                return cache or {}
            except Exception:
                log.warning(
                    "INCREMENTAL_NLI_FAIL: background NLI enrichment failed", exc_info=True
                )
                return {}

        nli_bg_task = asyncio.create_task(
            _bg_nli(
                new_ev_nodes,
                graph_result.all_nodes,
                ctx.config.nli,
                ctx.config.embed.similar_to_creation_threshold,
                prev_nli_cache,
                parents_of,
            )
        )

    apply_op_failures = graph_result.op_failures + call_result.op_failures
    apply_zero_yield = call_result.zero_yield_calls

    if ops_applied == 0 and apply_op_failures > 0:
        async with store.transaction() as tx_revert:
            await store.update_node(tx_revert, task.id, TaskPatch(status=TaskStatus.PENDING))
        log.warning(
            "TASK_REVERT: task=%s — all %d ops failed, reverting ACTIVE→PENDING",
            task.short_id,
            apply_op_failures,
        )

    async with store.transaction() as tx_sig:
        signals, all_nodes_post = await _compute_signals(
            tx_sig,
            task.id,
            goal_query_emb,
            budget,
            prev_signals,
            pre_ev_embs,
            session_id=ctx.session_id,
        )

    budget.complete_iteration()
    iter_dt = time.perf_counter() - iter_t0
    step5_dt = iter_dt - step1_dt - step2_dt - step3_dt
    n_tasks_post = sum(1 for n in all_nodes_post.values() if isinstance(n, TaskNode))
    n_ev_post = sum(1 for n in all_nodes_post.values() if isinstance(n, EvidenceNode))
    n_done = sum(1 for n in all_nodes_post.values() if isinstance(n, TaskNode) and n.is_done)

    n_parse_err = len(parse_result.diagnostics)
    if n_parse_err > 0 or apply_op_failures > 0:
        log.warning(
            "ITER_ANOMALY: iter=%d task=%s '%s' — parse_errors=%d op_failures=%d "
            "zero_yield=%d ops_applied=%d (output may be degraded or stalled)",
            iteration_num,
            task.short_id,
            task.description[:50],
            n_parse_err,
            apply_op_failures,
            apply_zero_yield,
            ops_applied,
        )
    elif ops_applied == 0 and not any(isinstance(op, ContinueOp) for op in ops_to_apply):
        log.warning(
            "ITER_NO_PROGRESS: iter=%d task=%s '%s' produced zero graph operations — "
            "agent may be stuck or task under-specified",
            iteration_num,
            task.short_id,
            task.description[:50],
        )
    log.info(
        "ITER_DONE: iter=%d task=%s desc='%s' duration=%.1fs "
        "[select=%.1fs ctx=%.1fs llm=%.1fs apply=%.1fs] "
        "ops=%d parse_err=%d op_fail=%d tok=%d ga=%.3f nov=%.3f "
        "stab_ema=%s pressure=%.3f "
        "graph=[tasks=%d(done=%d) evidence=%d]",
        iteration_num,
        task.short_id,
        task.description[:60],
        iter_dt,
        step1_dt,
        step2_dt,
        step3_dt,
        step5_dt,
        ops_applied,
        len(parse_result.diagnostics),
        apply_op_failures,
        llm_response.prompt_tokens + llm_response.completion_tokens,
        signals.goal_alignment,
        signals.novelty,
        f"{signals.stability_ema:.3f}",
        budget.pressure,
        n_tasks_post,
        n_done,
        n_ev_post,
    )

    # Use POST-iteration evidence IDs so incremental similarity sync
    # in the next iteration correctly identifies delta (new_node_ids).
    # Previously returned pre_apply_evidence_ids, causing iter N+1 to
    # treat all evidence as "new" → full O(n²) similarity instead of O(Δ×n).
    post_apply_evidence_ids = frozenset(
        str(nid) for nid, n in all_nodes_post.items() if isinstance(n, EvidenceNode)
    )

    return IterationResult(
        task_id=task.id,
        ops_applied=ops_applied,
        errors=len(parse_result.diagnostics) + apply_op_failures,
        continuation_note=continuation_note,
        zero_yield_calls=apply_zero_yield,
        signals=signals,
        n_tasks=n_tasks_post,
        n_tasks_done=n_done,
        n_evidence=n_ev_post,
        evidence_delta=n_ev_post - n_evidence_pre,
        evidence_ids=post_apply_evidence_ids,
        pending_nli_task=nli_bg_task,
    )


async def _compute_signals(
    tx: Tx,
    task_id: NodeId,
    goal_query_emb: np.ndarray,
    budget: BudgetManager,
    prev_signals: IterationSignals,
    pre_iter_ev_embs: np.ndarray,
    session_id: str = "",
) -> tuple[IterationSignals, dict[NodeId, NodeType]]:
    """Compute post-iteration signals from current graph state.

    pre_iter_ev_embs: evidence embedding matrix from *before* this iteration,
    used as the novelty baseline. Comparing against post-iteration evidence
    would suppress novelty (result_emb ≈ centroid of corpus it just expanded).

    Returns (signals, all_nodes_post) to avoid a redundant graph read.
    """
    raw_post = await get_all_nodes_map(tx, session_id=session_id)
    all_nodes_post: dict[NodeId, NodeType] = {
        nid: n for nid, n in raw_post.items() if not (isinstance(n, EvidenceNode) and n.superseded)
    }
    ev_embs, ev_strengths = extract_evidence_data(all_nodes_post)

    fresh_task = all_nodes_post[task_id]
    assert isinstance(fresh_task, TaskNode)
    task_emb = fresh_task.embedding
    if fresh_task.has_result_embedding:
        result_emb = fresh_task.result_embedding
        _emb_source = "result_embedding"
    elif ev_embs.shape[0] >= 1:
        state_emb_prev = prev_signals.state_emb
        has_prior = float(np.linalg.norm(state_emb_prev)) > 1e-8
        if has_prior:
            result_emb = state_emb_prev
            _emb_source = "state_emb_prev"
        else:
            result_emb = task_emb
            _emb_source = "task_embedding_cold_start"
    else:
        result_emb = task_emb
        _emb_source = "task_embedding_fallback"
    log.debug("SIGNAL_EMB_SOURCE: result_emb from %s (n_ev=%d)", _emb_source, ev_embs.shape[0])

    signal_inputs = SignalInputs(
        task_emb=task_emb,
        goal_emb=goal_query_emb,
        result_emb=result_emb,
        evidence_embs=ev_embs,
        evidence_strengths=ev_strengths,
        existing_embs=pre_iter_ev_embs,
        iterations_completed=budget.iterations_completed + 1,
    )
    signals = compute_iteration_signals(signal_inputs, prev_signals)
    state_norm = float(np.linalg.norm(signals.state_emb))
    n_tasks_post = sum(1 for n in all_nodes_post.values() if isinstance(n, TaskNode))
    n_ev_post = signal_inputs.evidence_embs.shape[0]
    svd_rank = signals.shared_svd.s.shape[0]

    log.info(
        "SIGNALS_POST: ga=%.4f nov=%.4f stab=%.3f svd_rank=%d tasks=%d ev=%d state_norm=%.4f",
        signals.goal_alignment,
        signals.novelty,
        signals.stability_ema,
        svd_rank,
        n_tasks_post,
        n_ev_post,
        state_norm,
    )

    if n_ev_post > 0:
        ev_norms = np.linalg.norm(signal_inputs.evidence_embs, axis=1)
        n_bad = int(((ev_norms < _HEALTH_NORM_LOWER) | (ev_norms > _HEALTH_NORM_UPPER)).sum())
        if n_bad > 0:
            log.warning(
                "GRAPH_HEALTH: %d/%d evidence embeddings have abnormal norms",
                n_bad,
                n_ev_post,
            )

    prev_ga = prev_signals.goal_alignment
    if (
        signals.goal_alignment < prev_ga * _GA_REGRESSION_RATIO
        and prev_ga > _GA_REGRESSION_MIN
        and budget.iterations_completed >= 2
    ):
        log.warning(
            "SIGNAL_REGRESSION: ga %.3f → %.3f (%.0f%% decline)",
            prev_ga,
            signals.goal_alignment,
            (1 - signals.goal_alignment / prev_ga) * 100,
        )
    return signals, all_nodes_post


_EMPTY_SELECTION_COUNTS: Final[Mapping[NodeId, int]] = MappingProxyType({})
"""Immutable empty default for task selection counts (avoids mutable default)."""

_COV_WELL: Final = 0.75
"""SVD coverage above which the evidence is 'well-covered' — no gap warning."""

_COV_PARTIAL: Final = 0.4
"""SVD coverage below which the evidence has 'partial gaps' — warn LLM."""

_COV_SPARSE: Final = 0.15
"""SVD coverage below which the evidence is 'sparsely covered' — urgent gap."""

_SVD_ENERGY_FLOOR: Final = 1e-16
"""Minimum SVD energy to consider coverage meaningful (prevents div-by-zero)."""

_RESULT_TRUNCATE: Final = 500
"""Max characters of result_summary shown in WARN tags for done/failed tasks."""


_EV_BACKLOG_PACK_RATIO: Final[float] = 0.2
"""Pack ratio below which evidence backlog tag fires.
Indicates more evidence is available than fits in context."""

_EV_BACKLOG_MIN_CANDIDATES: Final[int] = 10
"""Minimum evidence candidates before backlog tag applies.
Small evidence pools shouldn't trigger the tag."""

_REVISIT_WARN_THRESHOLD: Final[int] = 3
"""Selection count triggering revisit-without-resolution tag."""


def _build_warn_lines(
    task: TaskNode,
    all_nodes: dict[NodeId, NodeType],
    all_edges: tuple[Edge, ...],
    svd: SharedSVD,
    prev_zero_yield: int,
    parent_id: NodeId | None,
    selection_counts: Mapping[NodeId, int] = _EMPTY_SELECTION_COUNTS,
    *,
    session_pressure: float = 0.0,
    convergence: float = 0.0,
) -> tuple[str, ...]:
    """Assemble WARN block lines for the LLM prompt.

    Provides factual labels about subtask status, coverage, parent
    goal, sibling state, and graph topology. Labels are terse
    observations (e.g. ``[evidence backlog]``, ``[sparse]``) — no
    tactical advice or numeric signals. Two-world separation.

    Evidence backlog (``[evidence backlog]``) is appended in the
    caller after context packing, since it depends on pack results.
    """
    lines: list[str] = []

    child_tasks = [
        t
        for t in iter_tasks(all_nodes)
        if t.id != task.id
        and any(
            e.etype == EdgeType.SUBTASK_OF and e.src == t.id and e.tgt == task.id
            for e in all_edges
        )
    ]
    if child_tasks:
        svd_has_energy = float((svd.s**2).sum()) > _SVD_ENERGY_FLOOR
        status: list[str] = []
        for t in child_tasks:
            coverage_tag = ""
            if t.has_embedding and svd_has_energy:
                cov = float(svd.coverage(t.embedding)[0])
                if cov >= _COV_WELL:
                    coverage_tag = " [well-covered]"
                elif cov >= _COV_PARTIAL:
                    coverage_tag = " [partially covered]"
                elif cov > _COV_SPARSE:
                    coverage_tag = " [sparse]"
            desc = din_escape(t.description)
            entry = f"  {t.short_id} [{t.status.value}]{coverage_tag} {desc}"
            if t.is_terminal and t.result_summary:
                entry += f"\n    result: {din_escape(t.result_summary[:_RESULT_TRUNCATE])}"
            status.append(entry)
        lines.append("Subtasks:\n" + "\n".join(status))

    if parent_id is not None:
        parent_node = all_nodes.get(parent_id)
        if isinstance(parent_node, TaskNode):
            lines.append(f"Parent goal: {din_escape(parent_node.description)}")
        sibling_tasks = [
            t
            for t in iter_tasks(all_nodes)
            if t.id != task.id
            and any(
                e.etype == EdgeType.SUBTASK_OF and e.src == t.id and e.tgt == parent_id
                for e in all_edges
            )
        ]
        failed = [t for t in sibling_tasks if t.is_failed]
        active = [t for t in sibling_tasks if not t.is_failed]
        if failed:
            dead_lines = [
                f"  {t.short_id} [{t.status.value}] {din_escape(t.description)}" for t in failed
            ]
            lines.append("Failed:\n" + "\n".join(dead_lines))
        if active:
            sib_lines = [
                f"  {t.short_id} [{t.status.value}] {din_escape(t.description)}" for t in active
            ]
            lines.append("Siblings:\n" + "\n".join(sib_lines))

    if prev_zero_yield > 0:
        lines.append("[prior searches unproductive — change strategy completely or finalize NOW]")

    n_sel = selection_counts.get(task.id, 0)
    if n_sel >= 6:
        lines.append(
            f"[CRITICAL — this task has been revisited {n_sel} times without producing a result. "
            "You MUST issue update+result NOW. Use available evidence to write the best "
            "answer possible. State what you found and what remains unknown.]"
        )
    elif n_sel >= _REVISIT_WARN_THRESHOLD:
        lines.append("[revisited without resolution]")

    n_total_tasks = sum(1 for n in all_nodes.values() if isinstance(n, TaskNode))
    n_done_tasks = sum(1 for n in all_nodes.values() if isinstance(n, TaskNode) and n.is_done)
    if n_done_tasks == n_total_tasks:
        progress_tag = "all tasks done"
    elif n_done_tasks > n_total_tasks // 2:
        progress_tag = "most tasks done"
    elif n_done_tasks > 0:
        progress_tag = "some tasks done"
    else:
        progress_tag = "no tasks done yet"
    lines.append(f"Graph state: {progress_tag}.")

    if session_pressure >= 0.8 or convergence >= 0.85:
        lines.append(
            "[budget critical — finalize tasks NOW with update+result. "
            "Compose subtask results into parent. No new research.]"
        )
    elif session_pressure >= 0.5 or convergence >= 0.7:
        lines.append(
            "[budget pressure rising — start finalizing well-covered tasks "
            "with update+result. Compose partial results to free context.]"
        )

    return tuple(lines)

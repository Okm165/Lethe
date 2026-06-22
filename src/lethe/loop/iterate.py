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
import time
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np
from neo4j.exceptions import TransientError

from lethe.context import compose_context
from lethe.context.expand import expand
from lethe.din.operations import ContinueOp
from lethe.din.parse_json import parse
from lethe.din.read import serialize
from lethe.embed.signals import (
    IterationSignals,
    SignalInputs,
    compute_iteration_signals,
)
from lethe.embed.smooth import clamp01, soft_gate
from lethe.embed.spectral import SharedSVD, warp_toward_goal
from lethe.embed.static_ops import cosine_similarity, unit_vector
from lethe.graph.indexes import sync_similar_edges
from lethe.graph.queries import (
    detect_cycles,
    extract_all_embeddings,
    extract_evidence_data,
    get_adjacency_map,
    get_all_edges,
    get_all_nodes_map,
    get_snapshot,
    iter_tasks,
    ready_set,
    task_depth_weights,
)
from lethe.graph.schema import (
    Edge,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
    ShortId,
    TaskNode,
    TaskPatch,
    TaskStatus,
)
from lethe.llm.client import LLMResponseError, compute_thinking_budget
from lethe.loop.apply_ops import (
    ApplyResult,
    apply_graph_ops,
    execute_calls_and_ingest,
    precompute_embeddings,
)
from lethe.loop.budget_mgr import BudgetManager  # noqa: TCH001
from lethe.tools.executor import TOOL_DEFS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from lethe.config.config import Config
    from lethe.embed.client import EmbedClient
    from lethe.graph.store import GraphStore, Tx
    from lethe.llm.client import LLMClient
    from lethe.search import ResearchEngine
    from lethe.tools.executor import IdempotencyStore

log = logging.getLogger(__name__)

_ORPHAN_DEPTH_WEIGHT: Final = 1e-4
"""Near-zero depth weight for tasks absent from the depth map (deprioritize)."""


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Session-scoped dependencies wired once at bootstrap.

    Groups infrastructure and config needed by ``iterate()``.
    ``session_pressure`` and ``time_budget_s`` are updated each
    iteration via ``dataclasses.replace()``.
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
    session_pressure: float
    time_budget_s: float


def _batch_task_deficits(
    tasks: tuple[TaskNode, ...],
    svd: SharedSVD,
) -> np.ndarray:
    """Vectorized evidence deficit for all tasks via SharedSVD.coverage().

    deficit_i = 1 - coverage_i. Coverage is already a normalized fraction
    in [0,1] (SharedSVD.coverage divides by ‖x‖² internally).
    Degenerate SVD → all deficits=1.
    """
    n = len(tasks)
    if n == 0:
        return np.ones(n, dtype=np.float32)

    valid_indices = [i for i, t in enumerate(tasks) if t.has_embedding]
    if not valid_indices:
        return np.ones(n, dtype=np.float32)

    task_matrix = np.stack([tasks[i].embedding for i in valid_indices])
    coverage = svd.coverage(task_matrix)

    deficits = np.ones(n, dtype=np.float32)
    deficits[valid_indices] = 1.0 - coverage
    return deficits


def _rank_tasks(
    ready_tasks: tuple[TaskNode, ...],
    goal_alignment_map: Mapping[NodeId, float],
    depth_weights: Mapping[NodeId, float],
    selection_counts: Mapping[NodeId, int],
) -> tuple[TaskNode, ...]:
    """Rank ready tasks by GA × depth_weight × 1/√(1+n) diminishing."""
    scored: list[tuple[float, TaskNode]] = []
    for task in ready_tasks:
        ga = goal_alignment_map.get(task.id, 0.0)
        dw = depth_weights.get(task.id, _ORPHAN_DEPTH_WEIGHT)
        times = selection_counts.get(task.id, 0)
        score = task.selection_score(ga, depth_weight=dw, times_selected=times)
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


def _prev_gap_direction(
    prev_signals: IterationSignals,
    goal_emb: np.ndarray,
) -> np.ndarray:
    """Extract gap direction from previous iteration's SharedSVD.

    Returns the gap vector scaled by the unexplored fraction so that
    warp_toward_goal sees the correct magnitude: when 95% of the goal
    is reconstructed, ||gap|| ≈ 0.22 (= sqrt(0.05)), barely influencing
    the warp. When the gap is large, ||gap|| ≈ 1.0 and the warp is strong.
    Degenerate SVD → total_energy=0 → gap_unit=zeros naturally.
    """
    from lethe.embed.batch_ops import goal_projected_gap

    gap_unit, unexplored = goal_projected_gap(goal_emb, prev_signals.shared_svd)
    return gap_unit * unexplored


@dataclass(frozen=True, slots=True)
class IterationResult:
    """Outcome of a single iteration."""

    task_id: NodeId
    ops_applied: int
    errors: int
    continuation_note: str = ""
    zero_yield_calls: int = 0
    signals: IterationSignals = field(default_factory=IterationSignals)
    no_ready_tasks: bool = False
    n_tasks: int = 0
    n_tasks_done: int = 0
    n_evidence: int = 0

    def __post_init__(self) -> None:
        if self.ops_applied < 0:
            raise ValueError("ops_applied must be >= 0")
        if self.errors < 0:
            raise ValueError("errors must be >= 0")


async def iterate(
    ctx: SessionContext,
    budget: BudgetManager,
    prev_signals: IterationSignals,
    selection_counts: Mapping[NodeId, int],
    prev_continuation_note: str = "",
    prev_zero_yield: int = 0,
) -> IterationResult:
    """Execute one iteration of the reasoning loop.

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

    # === Transaction 1: Read graph, select task, compose context ===
    # Retry wraps the entire transaction — Neo4j invalidates the tx object
    # on TransientError, so each attempt must create a fresh transaction.
    _TX_RETRIES: Final[int] = 3
    for _tx_attempt in range(_TX_RETRIES):
        try:
            async with store.transaction() as tx:
                ready_tasks = await ready_set(tx)
                raw_nodes = await get_all_nodes_map(tx)
                all_nodes: dict[NodeId, NodeType] = {
                    nid: n
                    for nid, n in raw_nodes.items()
                    if not (isinstance(n, EvidenceNode) and n.superseded)
                }
                all_edges = await get_all_edges(tx)

                step1_dt = time.perf_counter() - iter_t0
                if not ready_tasks:
                    log.info("No ready tasks — session should terminate")
                    return _empty_result(root_task_id)

                if root_task_id not in all_nodes:
                    log.error(
                        "ROOT_MISSING: %s not in graph — session corrupted",
                        root_task_id,
                    )
                    return _empty_result(root_task_id)
                root_node = all_nodes[root_task_id]
                assert isinstance(root_node, TaskNode)
                goal_doc_emb = root_node.embedding

                ga_map: dict[NodeId, float] = {}
                pressure = budget.pressure
                gap_dir = _prev_gap_direction(prev_signals, goal_doc_emb)

                svd = prev_signals.shared_svd
                task_deficits = _batch_task_deficits(ready_tasks, svd)

                for i, rt in enumerate(ready_tasks):
                    if rt.has_embedding:
                        warped = warp_toward_goal(rt.embedding, goal_doc_emb, pressure, gap_dir)
                        raw_ga = cosine_similarity(warped, goal_query_emb)
                        effective_deficit = max(task_deficits[i], 0.01)
                        ga_map[rt.id] = clamp01(raw_ga) * effective_deficit

                dw_map = task_depth_weights(all_nodes, root_task_id, edges=all_edges)
                ranked = _rank_tasks(
                    ready_tasks,
                    goal_alignment_map=ga_map,
                    depth_weights=dw_map,
                    selection_counts=selection_counts,
                )
                task = ranked[0]
                await store.update_node(tx, task.id, TaskPatch(status=TaskStatus.ACTIVE))

                n_sim_delta = await sync_similar_edges(
                    tx,
                    all_nodes,
                    threshold=config.embed.similar_to_creation_threshold,
                    typed_edges=tuple(all_edges),
                )
                if n_sim_delta:
                    all_edges = await get_all_edges(tx)

                adjacency = await get_adjacency_map(tx)

                candidates = expand(
                    task,
                    all_nodes,
                    adjacency,
                    goal_query_emb,
                    config.context,
                    edges=all_edges,
                )
                dep_ids = frozenset(
                    e.tgt for e in all_edges if e.src == task.id and e.etype == EdgeType.DEPENDS_ON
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
                )

                tool_hints = tuple((t.name, t.description) for t in TOOL_DEFS)
                parent_id = next(
                    (
                        e.tgt
                        for e in all_edges
                        if e.etype == EdgeType.SUBTASK_OF and e.src == task.id
                    ),
                    None,
                )
                warn_lines = _build_warn_lines(
                    task,
                    all_nodes,
                    all_edges,
                    svd,
                    prev_zero_yield,
                    parent_id,
                    convergence=budget.convergence,
                )
                is_subtask = parent_id is not None
                if is_subtask:
                    goal_desc = f"{task.description}\nRoot goal: {root_node.primary_text}"
                else:
                    goal_desc = root_node.primary_text
                id_to_short: dict[NodeId, ShortId] = {
                    t.id: t.short_id for t in iter_tasks(all_nodes)
                }
                din_read = serialize(
                    positioned,
                    warnings=warn_lines,
                    goal_description=goal_desc,
                    edges=all_edges,
                    id_to_short=id_to_short,
                    tool_hints=tool_hints,
                    continuation_note=prev_continuation_note,
                )
                snapshot = await get_snapshot(tx)
            # tx1 committed — Neo4j lock released before LLM call
            break
        except TransientError:
            if _tx_attempt == _TX_RETRIES - 1:
                raise
            log.warning("NEO4J_TRANSIENT: retry %d/%d", _tx_attempt + 1, _TX_RETRIES)
            await asyncio.sleep(0.5 * (_tx_attempt + 1))
    else:
        raise AssertionError("unreachable: last TransientError is always re-raised")
    step2_dt = time.perf_counter() - iter_t0 - step1_dt

    # === LLM call — no transaction held ===
    thinking_budget = compute_thinking_budget(
        prev_signals.novelty,
        config.thinking_budget.min_tokens,
        config.thinking_budget.max_tokens,
    )
    thinking_budget = budget.adjust_thinking_budget(thinking_budget, config.thinking_budget)
    system, user = system_prefix, din_read
    try:
        structured = await llm.complete_structured(
            system,
            user,
            thinking_budget,
            partial(parse, snapshot=snapshot),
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
        return IterationResult(
            task_id=task.id,
            ops_applied=0,
            errors=1,
            signals=prev_signals,
        )
    llm_response = structured.llm_response
    parse_result = structured.parse_result
    budget.record_tokens(structured.total_prompt_tokens, structured.total_completion_tokens)
    if structured.repaired:
        log.info("STEP4_REPAIRED: recovered after %d attempts", structured.attempts)
    if not parse_result.is_clean:
        level = log.debug if parse_result.operations else log.warning
        for diag in parse_result.diagnostics:
            level(
                "STEP4_PARSE_DIAG: [%s] %s",
                diag.error_type.value,
                diag.suggestion[:200],
            )

    step3_dt = time.perf_counter() - iter_t0 - step1_dt - step2_dt

    # Pre-compute embeddings outside tx2 to avoid holding Neo4j lock
    # during embedding I/O (resolve_embed_text + embed_batch).
    ops_to_apply = parse_result.operations
    pre_embs = await precompute_embeddings(ops_to_apply, llm, embedder)

    # === Transaction 2: Graph ops + cycle detection ===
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
            post_edges = await get_all_edges(tx2)
            cycle = detect_cycles(post_edges)
            if cycle is not None:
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
                )

    # Phase 2+3: parallel tool calls + evidence ingest (no write lock held)
    call_result = ApplyResult(0, 0, 0)
    if pending_calls:
        call_result = await execute_calls_and_ingest(pending_calls, ctx, graph_result)
        ops_applied += call_result.ops_applied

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
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _compute_signals(
    tx: Tx,
    task_id: NodeId,
    goal_query_emb: np.ndarray,
    budget: BudgetManager,
    prev_signals: IterationSignals,
) -> tuple[IterationSignals, dict[NodeId, NodeType]]:
    """Compute post-iteration signals from current graph state.

    Returns (signals, all_nodes_post) to avoid a redundant graph read.
    """
    raw_post = await get_all_nodes_map(tx)
    all_nodes_post: dict[NodeId, NodeType] = {
        nid: n for nid, n in raw_post.items() if not (isinstance(n, EvidenceNode) and n.superseded)
    }
    ev_embs, ev_strengths = extract_evidence_data(all_nodes_post)
    existing_embs = extract_all_embeddings(all_nodes_post)

    fresh_task = all_nodes_post[task_id]
    assert isinstance(fresh_task, TaskNode)
    task_emb = fresh_task.embedding
    if fresh_task.has_result_embedding:
        result_emb = fresh_task.result_embedding
    elif ev_embs.shape[0] >= 1:
        result_emb = unit_vector(np.mean(ev_embs, axis=0).astype(np.float32))
    else:
        result_emb = task_emb

    signal_inputs = SignalInputs(
        task_emb=task_emb,
        goal_emb=goal_query_emb,
        result_emb=result_emb,
        evidence_embs=ev_embs,
        evidence_strengths=ev_strengths,
        existing_embs=existing_embs,
        iterations_completed=budget.iterations_completed,
    )
    return compute_iteration_signals(signal_inputs, prev_signals), all_nodes_post


def _empty_result(root_task_id: NodeId) -> IterationResult:
    """Terminal result when no ready tasks remain or graph is corrupted."""
    return IterationResult(
        task_id=root_task_id,
        ops_applied=0,
        errors=0,
        no_ready_tasks=True,
    )


# -- Coverage thresholds for qualitative WARN tags (two-world separation) --
_COV_WELL: Final = 0.75
_COV_PARTIAL: Final = 0.4
_COV_SPARSE: Final = 0.15
_SVD_ENERGY_FLOOR: Final = 1e-16
_RESULT_TRUNCATE: Final = 500
_SYNTHESIS_HINT_THRESHOLD: Final = 15
"""Emit WARN hint to synthesize when a task has this many evidence nodes."""


def _build_warn_lines(
    task: TaskNode,
    all_nodes: dict[NodeId, NodeType],
    all_edges: tuple[Edge, ...],
    svd: SharedSVD,
    prev_zero_yield: int,
    parent_id: NodeId | None,
    *,
    convergence: float = 0.0,
) -> tuple[str, ...]:
    """Assemble WARN block lines for the LLM prompt.

    Provides the LLM with structured context about its subtasks (status,
    qualitative coverage tags), parent goal, dead-end siblings,
    zero-yield hints, and convergence phase cues. All numeric signals
    are converted to textual tags (two-world separation).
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
                w_well = soft_gate(cov, _COV_WELL, temperature=15.0)
                w_partial = soft_gate(cov, _COV_PARTIAL, temperature=15.0)
                if w_well > 0.5:
                    coverage_tag = " [well-covered]"
                elif w_partial > 0.5:
                    coverage_tag = " [partially covered]"
                elif cov > _COV_SPARSE:
                    coverage_tag = " [sparse]"
            entry = f"  {t.short_id} [{t.status.value}]{coverage_tag} {t.description}"
            if t.is_terminal and t.result_summary:
                entry += f'\n    result: "{t.result_summary[:_RESULT_TRUNCATE]}"'
            status.append(entry)
        lines.append('"Subtasks:\n' + "\n".join(status) + '"')

    if parent_id is not None:
        parent_node = all_nodes.get(parent_id)
        if isinstance(parent_node, TaskNode):
            lines.append(f'"Parent goal: {parent_node.description}"')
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
            dead_lines = [f"  {t.short_id} [{t.status.value}] {t.description}" for t in failed]
            lines.append('"Failed:\n' + "\n".join(dead_lines) + '"')
        if active:
            sib_lines = [f"  {t.short_id} [{t.status.value}] {t.description}" for t in active]
            lines.append('"Siblings:\n' + "\n".join(sib_lines) + '"')

    if prev_zero_yield > 0:
        lines.append('"Previous searches yielded no new evidence."')

    n_task_evidence = sum(
        1
        for n in all_nodes.values()
        if isinstance(n, EvidenceNode)
        and not n.superseded
        and any(
            e.etype == EdgeType.PRODUCED and e.src == task.id and e.tgt == n.id for e in all_edges
        )
    )
    if n_task_evidence >= _SYNTHESIS_HINT_THRESHOLD:
        lines.append(f'"This task has {n_task_evidence} evidence nodes."')

    n_total_tasks = sum(1 for n in all_nodes.values() if isinstance(n, TaskNode))
    n_done_tasks = sum(
        1 for n in all_nodes.values() if isinstance(n, TaskNode) and n.is_done
    )
    n_total_ev = sum(
        1
        for n in all_nodes.values()
        if isinstance(n, EvidenceNode) and not n.superseded
    )
    lines.append(
        f'"Graph state: {n_done_tasks}/{n_total_tasks} tasks done, '
        f'{n_total_ev} evidence nodes."'
    )

    return tuple(lines)

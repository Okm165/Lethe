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
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np
from neo4j.exceptions import TransientError

from lethe.context import compose_context
from lethe.context.expand import expand
from lethe.din.operations import ContinueOp
from lethe.din.parse_json import parse
from lethe.din.read import serialize
from lethe.din.schema import GUIDED_SCHEMA
from lethe.embed.batch_ops import goal_projected_gap
from lethe.embed.signals import (
    IterationSignals,
    SignalInputs,
    compute_iteration_signals,
)
from lethe.embed.spectral import SharedSVD, warp_toward_goal
from lethe.embed.static_ops import cosine_similarity, normalize_cosine, unit_vector
from lethe.graph.indexes import (
    commit_similar_sync,
    enrich_plan_with_nli,
    prepare_similar_sync,
)
from lethe.graph.queries import (
    detect_cycles,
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
    din_escape,
    estimate_tokens,
)
from lethe.llm.client import LLMResponseError, compute_thinking_budget
from lethe.loop.apply_ops import (
    ApplyResult,
    apply_graph_ops,
    execute_calls_and_ingest,
    precompute_embeddings,
)
from lethe.loop.budget_mgr import BudgetManager  # noqa: TCH001
from lethe.tools.executor import TOOL_HINTS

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
    _GA_FLOOR = 0.01
    for task in ready_tasks:
        ga = goal_alignment_map.get(task.id, 0.0)
        dw = depth_weights.get(task.id, _ORPHAN_DEPTH_WEIGHT)
        diminishing = 1.0 / math.sqrt(1.0 + selection_counts.get(task.id, 0))
        score = (ga + _GA_FLOOR) * dw * diminishing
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
                raw_edges = await get_all_edges(tx)
                all_edges = tuple(
                    e for e in raw_edges if e.src in all_nodes and e.tgt in all_nodes
                )

                n_evidence_pre = sum(1 for n in all_nodes.values() if isinstance(n, EvidenceNode))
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
                    if pending:
                        log.warning(
                            "DEADLOCK: %d non-terminal tasks but ready_set empty — "
                            "likely dependency cycle. Failing oldest blocked task.",
                            len(pending),
                        )
                        oldest = min(pending, key=lambda t: t.id)
                        await store.update_node(
                            tx,
                            oldest.id,
                            TaskPatch(
                                status=TaskStatus.FAILED,
                                result_summary="Blocked by unresolvable dependency cycle",
                            ),
                        )
                        continue
                    else:
                        log.info("No ready tasks — session should terminate")
                        return None

                if root_task_id not in all_nodes:
                    log.error(
                        "ROOT_MISSING: %s not in graph — session corrupted",
                        root_task_id,
                    )
                    return None
                root_node = all_nodes[root_task_id]
                assert isinstance(root_node, TaskNode)
                goal_doc_emb = root_node.embedding

                ga_map: dict[NodeId, float] = {}

                pressure = budget.pressure
                gap_unit, unexplored = goal_projected_gap(goal_doc_emb, prev_signals.shared_svd)
                gap_dir = gap_unit * unexplored

                svd = prev_signals.shared_svd
                task_deficits = _batch_task_deficits(ready_tasks, svd)

                _n_warped = 0
                _n_warp_hurt = 0
                for i, rt in enumerate(ready_tasks):
                    if rt.has_embedding:
                        warped = warp_toward_goal(rt.embedding, goal_doc_emb, pressure, gap_dir)
                        raw_ga = cosine_similarity(warped, goal_query_emb)
                        pre_warp_ga = normalize_cosine(
                            cosine_similarity(rt.embedding, goal_query_emb)
                        )
                        post_warp_ga = normalize_cosine(raw_ga)
                        effective_deficit = 0.05 + 0.95 * float(task_deficits[i])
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
                        "— goal_doc_emb and goal_query_emb may diverge "
                        "(cross-prefix asymmetry)",
                        _n_warp_hurt,
                        len(ready_tasks),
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
                log.info(
                    "TASK_SELECT: task=%s ga=%.3f depth_w=%.2f sel=%d ready=%d runner_up=%s",
                    task.short_id,
                    task_ga,
                    dw_map.get(task.id, 1.0),
                    task_sel,
                    len(ready_tasks),
                    runner_up,
                )
                await store.update_node(tx, task.id, TaskPatch(status=TaskStatus.ACTIVE))

                sim_plan = await prepare_similar_sync(
                    tx,
                    all_nodes,
                    threshold=config.embed.similar_to_creation_threshold,
                    typed_edges=tuple(all_edges),
                )
            # TX1a committed — Neo4j lock released before NLI HTTP calls

            desired_edges = await enrich_plan_with_nli(
                sim_plan,
                all_nodes,
                config.nli,
            )

            async with store.transaction() as tx:
                await commit_similar_sync(tx, sim_plan, desired_edges)
                all_edges = await get_all_edges(tx)
                adjacency = await get_adjacency_map(tx)
                snapshot = await get_snapshot(tx)
            # TX1b committed — Neo4j lock released before CPU-heavy work

            candidates = expand(
                task,
                all_nodes,
                adjacency,
                goal_query_emb,
                config.context,
                edges=all_edges,
                budget_pressure=pressure,
            )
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
            )
            warn_tokens = estimate_tokens("".join(warn_lines))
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
            context_bottleneck = n_ev_candidates > 10 and n_ev_packed < n_ev_candidates * 0.2
            if context_bottleneck:
                warn_lines = (
                    *warn_lines,
                    "Your research has produced many findings. "
                    "Consider synthesizing or narrowing your focus.",
                )
            id_to_short: dict[NodeId, ShortId] = {t.id: t.short_id for t in iter_tasks(all_nodes)}
            for n in all_nodes.values():
                if isinstance(n, EvidenceNode) and n.short_id:
                    id_to_short[n.id] = n.short_id
            din_read = serialize(
                positioned,
                warnings=warn_lines,
                goal_description=goal_desc,
                edges=all_edges,
                id_to_short=id_to_short,
                tool_hints=TOOL_HINTS,
                continuation_note=prev_continuation_note,
            )
            break
        except TransientError:
            if _tx_attempt == _TX_RETRIES - 1:
                raise
            log.warning("NEO4J_TRANSIENT: retry %d/%d", _tx_attempt + 1, _TX_RETRIES)
            await asyncio.sleep(0.5 * (_tx_attempt + 1))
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
        log.warning(
            "PREFLIGHT_OVERSIZE: prompt=%d tokens > ceiling=%d "
            "(n_ctx=%d - thinking=%d) — LLM may truncate or 400",
            actual_prompt_tokens,
            prompt_ceiling,
            n_ctx,
            thinking_budget,
        )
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
        return IterationResult(
            task_id=task.id,
            ops_applied=0,
            errors=1,
            signals=prev_signals,
        )
    llm_response = structured.llm_response
    parse_result = structured.parse_result
    budget.record_tokens(structured.total_prompt_tokens, structured.total_completion_tokens)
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
                )

    # Phase 2+3: parallel tool calls + evidence ingest (no write lock held)
    call_result = ApplyResult(0, 0, 0)
    if pending_calls:
        call_result = await execute_calls_and_ingest(
            pending_calls,
            ctx,
            graph_result,
            session_pressure=session_pressure,
            time_budget_s=time_budget_s,
        )
        ops_applied += call_result.ops_applied
        if call_result.ops_applied > 0:
            log.warning(
                "GRAPH_LAG: %d evidence nodes ingested AFTER context/SIMILAR_TO "
                "was composed — new evidence invisible to PPR scoring and NLI "
                "enrichment until next iteration",
                call_result.ops_applied,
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
        evidence_delta=n_ev_post - n_evidence_pre,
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
    pre_iter_ev_embs: np.ndarray,
) -> tuple[IterationSignals, dict[NodeId, NodeType]]:
    """Compute post-iteration signals from current graph state.

    pre_iter_ev_embs: evidence embedding matrix from *before* this iteration,
    used as the novelty baseline. Comparing against post-iteration evidence
    would suppress novelty (result_emb ≈ centroid of corpus it just expanded).

    Returns (signals, all_nodes_post) to avoid a redundant graph read.
    """
    raw_post = await get_all_nodes_map(tx)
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
            result_emb = unit_vector(np.mean(ev_embs, axis=0).astype(np.float32))
            _emb_source = "evidence_centroid"
    else:
        result_emb = task_emb
        _emb_source = "task_embedding_fallback"
    if _emb_source == "evidence_centroid":
        log.warning(
            "SIGNAL_EMB_CENTROID: result_emb is evidence mean (n_ev=%d) — "
            "novelty structurally suppressed (centroid ≈ corpus center), "
            "convergence may trigger early",
            ev_embs.shape[0],
        )
    else:
        log.debug("SIGNAL_EMB_SOURCE: result_emb from %s (n_ev=%d)", _emb_source, ev_embs.shape[0])

    signal_inputs = SignalInputs(
        task_emb=task_emb,
        goal_emb=goal_query_emb,
        result_emb=result_emb,
        evidence_embs=ev_embs,
        evidence_strengths=ev_strengths,
        existing_embs=pre_iter_ev_embs if pre_iter_ev_embs.shape[0] > 0 else ev_embs,
        iterations_completed=budget.iterations_completed,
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
        n_bad = int(((ev_norms < 0.8) | (ev_norms > 1.2)).sum())
        if n_bad > 0:
            log.warning(
                "GRAPH_HEALTH: %d/%d evidence embeddings have abnormal norms",
                n_bad,
                n_ev_post,
            )

    prev_ga = prev_signals.goal_alignment
    if (
        signals.goal_alignment < prev_ga * 0.8
        and prev_ga > 0.3
        and budget.iterations_completed >= 2
    ):
        log.warning(
            "SIGNAL_REGRESSION: ga %.3f → %.3f (%.0f%% decline)",
            prev_ga,
            signals.goal_alignment,
            (1 - signals.goal_alignment / prev_ga) * 100,
        )
    return signals, all_nodes_post


# -- Coverage thresholds for qualitative WARN tags (two-world separation) --
_EMPTY_SELECTION_COUNTS: Final[Mapping[NodeId, int]] = {}
_COV_WELL: Final = 0.75
_COV_PARTIAL: Final = 0.4
_COV_SPARSE: Final = 0.15
_SVD_ENERGY_FLOOR: Final = 1e-16
_RESULT_TRUNCATE: Final = 500


def _build_warn_lines(
    task: TaskNode,
    all_nodes: dict[NodeId, NodeType],
    all_edges: tuple[Edge, ...],
    svd: SharedSVD,
    prev_zero_yield: int,
    parent_id: NodeId | None,
    selection_counts: Mapping[NodeId, int] = _EMPTY_SELECTION_COUNTS,
) -> tuple[str, ...]:
    """Assemble WARN block lines for the LLM prompt.

    Provides qualitative cues about subtask status, coverage tags, parent
    goal, dead-end siblings, zero-yield hints, and graph-size indicators.
    No numeric signals — two-world separation.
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
        lines.append(
            "Previous searches yielded no new evidence. "
            "Try reformulating with site-specific operators (site:protocol.org), "
            "alternative terminology, or narrower subtask decomposition."
        )

    n_sel = selection_counts.get(task.id, 0)
    if n_sel >= 3:
        lines.append("This task has been revisited multiple times without resolution.")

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

    return tuple(lines)

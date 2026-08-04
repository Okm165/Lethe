"""DIN operation interpreter: applies parsed LLM operations to the graph.

Owns the dispatch from DINOperation variants to graph mutations.
Phase 1 (``apply_graph_ops``) runs graph mutations inside a Neo4j tx;
Phase 2+3 (``execute_calls_and_ingest``) runs tool I/O and evidence
ingest in parallel outside the write lock.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

from lethe.din.operations import (
    CallOp,
    ComposeOp,
    ContinueOp,
    CreateOp,
    DeadEndOp,
    DINOperation,
    EvidenceOp,
    SynthesizeOp,
    UpdateOp,
)
from lethe.embed.batch_ops import evidence_strength
from lethe.embed.smooth import soft_gate
from lethe.embed.static_ops import cosine_similarity as _cos_sim
from lethe.embed.static_ops import normalize_cosine
from lethe.graph.evidence_ingest import (
    GATE_REJECTION_THRESHOLD,
    EvidenceIndex,
    clean_for_embedding,
    content_fingerprint,
    extract_evidence_url,
    ingest_evidence,
    make_evidence,
    split_evidence_header,
)
from lethe.graph.queries import get_children, iter_tasks
from lethe.graph.schema import (
    EMPTY_EMBEDDING,
    EMPTY_NODE_ID,
    Edge,
    EdgeType,
    EvidenceNode,
    EvidencePatch,
    GraphSnapshot,
    NodeId,
    NodeLabel,
    NodeType,
    ShortId,
    ShortIdPrefix,
    TaskNode,
    TaskPatch,
    TaskStatus,
    is_empty_embedding,
    new_node_id,
)
from lethe.graph.store import ImmutableNodeError, NodeNotFoundError
from lethe.llm.embed_text import resolve_embed_text
from lethe.search.adapters import normalize_url
from lethe.tools.executor import IdempotencyStore, ToolOutcome, ToolResult, execute_tool

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from lethe.config.config import Config
    from lethe.embed.client import EmbedClient
    from lethe.graph.store import GraphStore, Tx
    from lethe.llm.client import LLMClient
    from lethe.loop.iterate import SessionDeps

log = logging.getLogger(__name__)


def _op_ref(op: DINOperation) -> str:
    """Extract the most diagnostic identifier from an operation."""
    if isinstance(op, UpdateOp):
        return op.short_id
    if isinstance(op, DeadEndOp):
        return op.task_short_id
    if isinstance(op, ComposeOp):
        return op.parent_short_id
    if isinstance(op, SynthesizeOp):
        return ",".join(op.evidence_short_ids[:3])
    if isinstance(op, CreateOp):
        return op.short_id or op.description[:40]
    if isinstance(op, CallOp):
        return f"{op.tool_name}({op.task_short_id})"
    if isinstance(op, EvidenceOp):
        return op.task_short_id
    return op.note[:40] if op.note else "continue"


def _compose_parent_status(children: tuple[TaskNode, ...]) -> TaskStatus:
    """Derive parent status from children when the agent composes.

    The agent explicitly issued ComposeOp — it decided the available
    results are sufficient. All-terminal children (DONE or FAILED) mean
    the parent is DONE: failed children contributed dead-end information
    the agent incorporated into its synthesis. Non-terminal children
    mean composition is partial and the parent stays ACTIVE.
    """
    if not children:
        return TaskStatus.ACTIVE
    if any(not child.is_terminal for child in children):
        return TaskStatus.ACTIVE
    return TaskStatus.DONE


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Outcome of apply_graph_ops / execute_calls_and_ingest — ops + diagnostics."""

    ops_applied: int
    op_failures: int = 0
    zero_yield_calls: int = 0


@dataclass(slots=True)
class GraphOpsResult:
    """Shared dedup state carried from graph ops into call execution."""

    ev_index: EvidenceIndex
    seen_urls: dict[str, NodeId]
    content_hashes: set[int]
    all_nodes: dict[NodeId, NodeType]
    ops_applied: int
    op_failures: int


@dataclass(frozen=True, slots=True)
class PendingCall:
    """Deferred CallOp — resolved task_nid and idempotency key."""

    op: CallOp
    task_nid: NodeId
    idem_key: str


_EMBED_SLICE_SIZE: Final[int] = 256
"""Max items per slice during evidence ingest (≈ batch_size × 16).

Slices are embedded concurrently; each slice's HTTP batches compete
for semaphore slots with other slices and sessions."""


def _sanitize_text(text: str) -> str:
    """Remove surrogate characters that crash UTF-8 encoding."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


async def _embed_slice_with_retry(
    embedder: EmbedClient,
    chunk: list[str],
    dim: int,
) -> np.ndarray:
    """Embed a single slice; on failure retry item-by-item to isolate bad items.

    Always returns exactly ``len(chunk)`` rows. Failed items get zero vectors
    so downstream shape invariants hold (no silent queue drops).
    """
    try:
        return await embedder.embed_batch(chunk)
    except (OSError, httpx.HTTPError, ValueError) as exc:
        log.warning(
            "EV_SLICE_RETRY: n=%d err=%s — retrying item-by-item",
            len(chunk),
            type(exc).__name__,
        )
        result = np.zeros((len(chunk), dim), dtype=np.float32)
        for i, text in enumerate(chunk):
            try:
                emb = await embedder.embed_doc(text)
                result[i] = emb
            except (OSError, httpx.HTTPError, ValueError):
                log.warning("EV_ITEM_EMBED_FAIL: skipping item %d (%d chars)", i, len(text))
        return result


async def _embed_in_slices(
    embedder: EmbedClient,
    texts: list[str],
    dim: int,
) -> np.ndarray:
    """Embed texts in fixed-size slices with progress logging.

    Sanitizes surrogate characters upfront and retries failed slices
    item-by-item so a single bad item cannot crash the entire batch.
    Always returns exactly ``len(texts)`` rows.
    """
    texts = [_sanitize_text(t) for t in texts]
    if len(texts) <= _EMBED_SLICE_SIZE:
        return await _embed_slice_with_retry(embedder, texts, dim)
    n_slices = (len(texts) + _EMBED_SLICE_SIZE - 1) // _EMBED_SLICE_SIZE
    slice_chunks = [
        texts[i : i + _EMBED_SLICE_SIZE] for i in range(0, len(texts), _EMBED_SLICE_SIZE)
    ]
    parts = list(
        await asyncio.gather(
            *(_embed_slice_with_retry(embedder, chunk, dim) for chunk in slice_chunks)
        )
    )
    log.info("EV_EMBED_PROGRESS: slices=%d items=%d", n_slices, len(texts))
    return np.concatenate(parts, axis=0)


@dataclass(frozen=True, slots=True)
class _IngestItem:
    """Evidence candidate queued for batch embedding and ingestion.

    Collects per-item metadata (header, URL, fingerprint, source task)
    so that Phase 3 can map batch-embedded vectors back to their
    originating CallOp and task node for PRODUCED edge creation.
    ``query_emb``: GA reference — query-local when available, else session goal.
    ``precomputed_emb``: when non-empty, skip re-embedding for this item.
    """

    body: str
    header: str
    url: str
    fp: int
    task_nid: NodeId
    src_desc: str
    call_idx: int
    query_emb: np.ndarray
    precomputed_emb: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass(frozen=True, slots=True)
class PrecomputedEmb:
    """Embedding vector and the resolved embed_text that produced it."""

    vec: np.ndarray
    resolved_text: str


@dataclass(slots=True)
class _OpCtx:
    store: GraphStore
    config: Config
    embedder: EmbedClient
    goal_query_emb: np.ndarray
    llm: LLMClient
    tx: Tx
    task: TaskNode
    live_map: dict[ShortId, NodeId]
    seen_urls: dict[str, NodeId]
    content_hashes: set[int]
    all_nodes: dict[NodeId, NodeType]
    ev_index: EvidenceIndex
    pending_calls: list[PendingCall]
    pre_embs: dict[int, PrecomputedEmb]
    session_id: str = ""
    ops_applied: int = 0
    op_failures: int = 0


async def precompute_embeddings(
    operations: tuple[DINOperation, ...],
    llm: LLMClient,
    embedder: EmbedClient,
) -> dict[int, PrecomputedEmb]:
    """Resolve embed texts and batch-embed for ops needing embeddings.

    Returns mapping from op index to pre-computed embedding + resolved text.
    Call and Continue ops are skipped — they manage their own pipelines.
    """
    indices: list[int] = []
    coros: list[Coroutine[None, None, str]] = []

    for i, op in enumerate(operations):
        if isinstance(op, CreateOp):
            coros.append(resolve_embed_text(op.description, llm, stored=op.embed_text))
            indices.append(i)
        elif isinstance(op, UpdateOp) and op.result_summary:
            coros.append(resolve_embed_text(op.result_summary, llm, stored=op.embed_text))
            indices.append(i)
        elif isinstance(op, DeadEndOp):
            coros.append(resolve_embed_text(op.description, llm, stored=op.embed_text or ""))
            indices.append(i)
        elif isinstance(op, ComposeOp):
            coros.append(resolve_embed_text(op.synthesis, llm, stored=op.embed_text))
            indices.append(i)
        elif isinstance(op, EvidenceOp):
            coros.append(resolve_embed_text(op.content, llm, stored=op.embed_text))
            indices.append(i)
        elif isinstance(op, SynthesizeOp):
            coros.append(resolve_embed_text(op.summary, llm, stored=op.embed_text))
            indices.append(i)

    if not coros:
        return {}

    resolved = await asyncio.gather(*coros, return_exceptions=True)

    texts: list[str] = []
    valid_indices: list[int] = []
    resolved_map: dict[int, str] = {}
    result: dict[int, PrecomputedEmb] = {}

    for idx, res in zip(indices, resolved, strict=True):
        if isinstance(res, BaseException):
            log.warning("PREEMBED_RESOLVE_FAIL: op[%d] err=%s", idx, res)
            continue
        texts.append(res)
        valid_indices.append(idx)
        resolved_map[idx] = res

    if not texts:
        return result

    try:
        vecs = await embedder.embed_batch(texts)
        for idx, vec in zip(valid_indices, vecs, strict=True):
            result[idx] = PrecomputedEmb(vec=vec, resolved_text=resolved_map[idx])
    except (OSError, httpx.HTTPError, ValueError) as exc:
        log.warning(
            "PREEMBED_BATCH_FAIL: n=%d err=%s(%s) — falling back to singles",
            len(texts),
            type(exc).__name__,
            exc,
        )
        for idx, text in zip(valid_indices, texts, strict=True):
            try:
                vec = await embedder.embed_doc(text)
                result[idx] = PrecomputedEmb(vec=vec, resolved_text=resolved_map[idx])
            except (OSError, httpx.HTTPError, ValueError):
                log.debug("PREEMBED_SINGLE_FAIL: op[%d]", idx)

    return result


def _compose_last(
    operations: tuple[DINOperation, ...],
) -> list[tuple[int, DINOperation]]:
    """Reorder ops: CreateOps topologically by depends, then others, ComposeOps last.

    Prevents premature parent-DONE when CreateOps in the same batch
    haven't yet added children, and ensures dependency targets are
    created before dependents. Preserves original index for pre_embs lookup.
    """
    creates: list[tuple[int, DINOperation]] = []
    others: list[tuple[int, DINOperation]] = []
    composes: list[tuple[int, DINOperation]] = []
    for i, op in enumerate(operations):
        if isinstance(op, ComposeOp):
            composes.append((i, op))
        elif isinstance(op, CreateOp):
            creates.append((i, op))
        else:
            others.append((i, op))
    if creates:
        creates = _topo_sort_creates(creates)
    return creates + others + composes


def _topo_sort_creates(
    items: list[tuple[int, DINOperation]],
) -> list[tuple[int, DINOperation]]:
    """Topological sort of CreateOps by their depends short IDs."""
    sid_to_idx: dict[str, int] = {}
    for pos, (_, op) in enumerate(items):
        assert isinstance(op, CreateOp)
        sid_to_idx[op.short_id] = pos
    in_degree = [0] * len(items)
    adj: dict[int, list[int]] = {}
    for pos, (_, op) in enumerate(items):
        assert isinstance(op, CreateOp)
        for dep_sid in op.depends:
            dep_pos = sid_to_idx.get(dep_sid)
            if dep_pos is not None:
                adj.setdefault(dep_pos, []).append(pos)
                in_degree[pos] += 1
    queue = deque(i for i, d in enumerate(in_degree) if d == 0)
    result: list[tuple[int, DINOperation]] = []
    while queue:
        n = queue.popleft()
        result.append(items[n])
        for m in adj.get(n, []):
            in_degree[m] -= 1
            if in_degree[m] == 0:
                queue.append(m)
    if len(result) < len(items):
        log.warning(
            "TOPO_CYCLE: %d CreateOps in dependency cycle — appending in original order",
            len(items) - len(result),
        )
        result_set = set(id(x) for x in result)
        remaining = [items[i] for i in range(len(items)) if id(items[i]) not in result_set]
        result.extend(remaining)
    return result


async def _apply_create(op: CreateOp, op_idx: int, c: _OpCtx) -> None:
    child_id = new_node_id()
    child_sid = (
        op.short_id
        if op.short_id and op.short_id not in c.live_map
        else c.store.next_short_id(ShortIdPrefix.TASK)
    )
    pre = c.pre_embs.get(op_idx)
    if pre is not None:
        child_emb = pre.vec
        child_et = pre.resolved_text or op.embed_text
    else:
        log.warning(
            "EMBED_IN_TX: op[%d] missing precomputed embedding — "
            "embedding inside transaction (increases deadlock risk)",
            op_idx,
        )
        child_et = await resolve_embed_text(op.description, c.llm, stored=op.embed_text)
        child_emb = await c.embedder.embed_doc(child_et)

    for existing_task in iter_tasks(c.all_nodes):
        if not existing_task.has_embedding:
            continue
        sim = _cos_sim(child_emb, existing_task.embedding)
        if sim >= c.config.embed.semantic_dedup_threshold:
            log.warning(
                "CREATE_DEDUP: aliasing %s to existing '%s' (sim=%.3f)",
                child_sid,
                existing_task.description[:60],
                sim,
            )
            c.live_map[child_sid] = existing_task.id
            await c.store.create_edge(
                c.tx,
                Edge(
                    src=existing_task.id,
                    tgt=c.task.id,
                    etype=EdgeType.SUBTASK_OF,
                ),
            )
            for dep_sid in op.depends:
                dep_nid = c.live_map.get(dep_sid)
                if dep_nid and dep_nid != c.task.id:
                    await c.store.create_edge(
                        c.tx,
                        Edge(
                            src=existing_task.id,
                            tgt=dep_nid,
                            etype=EdgeType.DEPENDS_ON,
                        ),
                    )
            c.ops_applied += 1
            break
    else:
        child = TaskNode(
            id=child_id,
            short_id=child_sid,
            description=op.description,
            embed_text=child_et,
            prepared_prompt=op.prompt,
            antifocus=op.antifocus,
            embedding=child_emb,
            created_at=time.time(),
        )
        await c.store.create_node(c.tx, child)
        edge_ok = await c.store.create_edge(
            c.tx,
            Edge(src=child_id, tgt=c.task.id, etype=EdgeType.SUBTASK_OF),
        )
        if not edge_ok:
            log.warning(
                "CREATE_ORPHAN_CLEANUP: %s edge to parent %s failed — "
                "deleting orphaned node to prevent graph contamination",
                child_sid,
                c.task.short_id,
            )
            await c.tx.run(
                "MATCH (n:Node {id: $id}) DETACH DELETE n",
                id=str(child_id),
            )
            c.op_failures += 1
            return
        c.live_map[child_sid] = child_id
        c.all_nodes[child_id] = child
        for dep_sid in op.depends:
            dep_nid = c.live_map.get(dep_sid)
            if dep_nid and dep_nid != c.task.id:
                await c.store.create_edge(
                    c.tx,
                    Edge(src=child_id, tgt=dep_nid, etype=EdgeType.DEPENDS_ON),
                )
            elif dep_nid == c.task.id:
                log.debug(
                    "SKIP_CIRCULAR_DEP: child=%s depends_on parent=%s",
                    child_sid,
                    c.task.short_id,
                )
            elif dep_nid is None:
                log.warning(
                    "DEP_REF_MISS: child=%s depends_on=%s not in live_map — "
                    "ordering constraint lost",
                    child_sid,
                    dep_sid,
                )
        c.ops_applied += 1


async def _apply_update(op: UpdateOp, op_idx: int, c: _OpCtx) -> None:
    upd_nid = c.live_map.get(op.short_id)
    if not upd_nid:
        log.warning(
            "OP_REF_MISS: UpdateOp short_id=%s not in live_map",
            op.short_id,
        )
        c.op_failures += 1
        return
    existing = await c.store.get_node(c.tx, upd_nid, NodeLabel.TASK)
    if isinstance(existing, TaskNode) and existing.is_terminal:
        log.warning(
            "OP_TERMINAL_SKIP: UpdateOp on %s ignored (status=%s)",
            op.short_id,
            existing.status.value,
        )
        c.op_failures += 1
        return
    pre_upd = c.pre_embs.get(op_idx)
    rs_emb = pre_upd.vec if pre_upd is not None else EMPTY_EMBEDDING
    summary = op.result_summary.strip() if op.result_summary else ""
    if summary and is_empty_embedding(rs_emb):
        result_et = await resolve_embed_text(summary, c.llm, stored=op.embed_text)
        rs_emb = await c.embedder.embed_doc(result_et)
    patch = TaskPatch(
        status=TaskStatus.DONE if summary else None,
        result_summary=summary or None,
        result_embedding=rs_emb if not is_empty_embedding(rs_emb) else None,
    )
    if patch.status is None and patch.result_summary is None and patch.result_embedding is None:
        c.op_failures += 1
        log.debug("OP_EMPTY_PATCH: UpdateOp %s — nothing to apply", op.short_id)
        return
    await c.store.update_node(c.tx, upd_nid, patch)
    refreshed = await c.store.get_node(c.tx, upd_nid, NodeLabel.TASK)
    if refreshed is not None:
        c.all_nodes[upd_nid] = refreshed
    c.ops_applied += 1


async def _apply_evidence(op: EvidenceOp, op_idx: int, c: _OpCtx) -> None:
    task_nid = c.live_map.get(op.task_short_id)
    if not task_nid:
        log.warning(
            "OP_REF_MISS: EvidenceOp task=%s — skipping",
            op.task_short_id,
        )
        c.op_failures += 1
        return
    task_node = c.all_nodes.get(task_nid)
    if isinstance(task_node, TaskNode) and task_node.is_terminal:
        log.warning(
            "EV_TERMINAL_SKIP: task=%s status=%s — evidence not attached "
            "(LLM submitted evidence for a terminal task)",
            op.task_short_id,
            task_node.status.value,
        )
        c.op_failures += 1
        return
    pre_ev = c.pre_embs.get(op_idx)
    if pre_ev is not None and not is_empty_embedding(pre_ev.vec):
        dup_nid = c.ev_index.find_dup(pre_ev.vec, c.config.embed.semantic_dedup_threshold)
        if dup_nid != EMPTY_NODE_ID:
            log.debug(
                "EV_OP_DEDUP: EvidenceOp content matched %s",
                dup_nid,
            )
            await c.store.create_edge(
                c.tx,
                Edge(src=task_nid, tgt=dup_nid, etype=EdgeType.PRODUCED),
            )
            c.ops_applied += 1
            return
    ev_nodes = await ingest_evidence(
        c.store,
        c.tx,
        op.content,
        c.embedder,
        c.goal_query_emb,
        c.content_hashes,
        embed_text=op.embed_text,
        ga_floor=c.config.embed.evidence_ga_floor,
        strength_floor=c.config.embed.strength_floor,
        strength_ceil=c.config.embed.strength_ceil,
        precomputed_emb=pre_ev.vec if pre_ev is not None else EMPTY_EMBEDDING,
    )
    for ev in ev_nodes:
        c.live_map[ev.short_id] = ev.id
        c.all_nodes[ev.id] = ev
        c.ev_index.add(ev.id, ev.embedding)
        raw_ev_url = extract_evidence_url(ev.content) or extract_evidence_url(
            ev.source_description
        )
        if raw_ev_url:
            c.seen_urls[normalize_url(raw_ev_url)] = ev.id
        await c.store.create_edge(
            c.tx,
            Edge(src=task_nid, tgt=ev.id, etype=EdgeType.PRODUCED),
        )
    if ev_nodes:
        c.ops_applied += 1
    else:
        log.debug(
            "EV_OP_EMPTY: EvidenceOp for task=%s returned no nodes "
            "(GA-gated, deduped, or embed failed)",
            op.task_short_id,
        )
        c.op_failures += 1


async def _apply_dead_end(op: DeadEndOp, op_idx: int, c: _OpCtx) -> None:
    task_nid = c.live_map.get(op.task_short_id)
    if not task_nid:
        log.warning(
            "OP_REF_MISS: DeadEndOp task=%s — skipping orphan",
            op.task_short_id,
        )
        c.op_failures += 1
        return
    existing = await c.store.get_node(c.tx, task_nid, NodeLabel.TASK)
    if isinstance(existing, TaskNode) and existing.is_terminal:
        log.warning(
            "OP_TERMINAL_SKIP: DeadEndOp on %s ignored (status=%s)",
            op.task_short_id,
            existing.status.value,
        )
        c.op_failures += 1
        return
    pre_de = c.pre_embs.get(op_idx)
    if pre_de is not None:
        de_emb = pre_de.vec
    else:
        de_et = await resolve_embed_text(op.description, c.llm, stored=op.embed_text or "")
        de_emb = await c.embedder.embed_doc(de_et)
    await c.store.update_node(
        c.tx,
        task_nid,
        TaskPatch(
            status=TaskStatus.FAILED,
            result_summary=op.description,
            result_embedding=de_emb,
        ),
    )
    refreshed = await c.store.get_node(c.tx, task_nid, NodeLabel.TASK)
    if refreshed is not None:
        c.all_nodes[task_nid] = refreshed
    c.ops_applied += 1


async def _apply_call(op: CallOp, c: _OpCtx) -> None:
    task_nid = c.live_map.get(op.task_short_id)
    if not task_nid:
        log.warning(
            "OP_REF_MISS: CallOp task=%s tool=%s not in live_map",
            op.task_short_id,
            op.tool_name,
        )
        c.op_failures += 1
        return
    existing = c.all_nodes.get(task_nid)
    if isinstance(existing, TaskNode) and existing.is_terminal:
        log.warning(
            "OP_TERMINAL_SKIP: CallOp on %s ignored (status=%s)",
            op.task_short_id,
            existing.status.value,
        )
        c.op_failures += 1
        return
    idem_key = IdempotencyStore.make_key(task_nid, op.tool_name, op.params_json)
    c.pending_calls.append(PendingCall(op=op, task_nid=task_nid, idem_key=idem_key))


async def _apply_compose(op: ComposeOp, op_idx: int, c: _OpCtx) -> None:
    parent_nid = c.live_map.get(op.parent_short_id)
    if not parent_nid:
        log.warning(
            "OP_REF_MISS: ComposeOp parent=%s not in live_map",
            op.parent_short_id,
        )
        c.op_failures += 1
        return
    existing = await c.store.get_node(c.tx, parent_nid, NodeLabel.TASK)
    if isinstance(existing, TaskNode) and existing.is_terminal:
        log.warning(
            "OP_TERMINAL_SKIP: ComposeOp on %s ignored (status=%s)",
            op.parent_short_id,
            existing.status.value,
        )
        c.op_failures += 1
        return
    siblings = await get_children(c.tx, parent_nid, session_id=c.session_id)
    p_status = _compose_parent_status(siblings)
    pre_comp = c.pre_embs.get(op_idx)
    if pre_comp is not None:
        res_emb = pre_comp.vec
    else:
        compose_et = await resolve_embed_text(op.synthesis, c.llm, stored=op.embed_text)
        res_emb = await c.embedder.embed_doc(compose_et)
    patch = TaskPatch(
        result_summary=op.synthesis,
        status=p_status,
        result_embedding=res_emb,
    )
    await c.store.update_node(c.tx, parent_nid, patch)
    refreshed = await c.store.get_node(c.tx, parent_nid, NodeLabel.TASK)
    if refreshed is not None:
        c.all_nodes[parent_nid] = refreshed
    c.ops_applied += 1


async def _apply_synthesize(op: SynthesizeOp, op_idx: int, c: _OpCtx) -> None:
    pre = c.pre_embs.get(op_idx)
    if pre is not None:
        syn_emb = pre.vec
    else:
        syn_et = op.embed_text or clean_for_embedding(op.summary)
        syn_emb = await c.embedder.embed_doc(syn_et)
    dup_nid = c.ev_index.find_dup(syn_emb, c.config.embed.semantic_dedup_threshold)
    if dup_nid != EMPTY_NODE_ID:
        log.debug(
            "SYNTH_DEDUP: synthesis matched existing evidence %s at threshold=%.2f",
            dup_nid,
            c.config.embed.semantic_dedup_threshold,
        )
        await c.store.create_edge(c.tx, Edge(src=c.task.id, tgt=dup_nid, etype=EdgeType.PRODUCED))
        for src_sid in op.evidence_short_ids:
            if not src_sid.startswith("e-"):
                continue
            src_nid = c.live_map.get(src_sid)
            if src_nid and src_nid != dup_nid:
                await c.store.create_edge(
                    c.tx,
                    Edge(src=dup_nid, tgt=src_nid, etype=EdgeType.SUPERSEDES),
                )
                await c.store.update_node(c.tx, src_nid, EvidencePatch(superseded=True))
                c.ev_index.remove(src_nid)
                old = c.all_nodes.get(src_nid)
                if isinstance(old, EvidenceNode):
                    c.all_nodes[src_nid] = replace(old, superseded=True)
        c.ops_applied += 1
        return
    syn_ga = normalize_cosine(_cos_sim(syn_emb, c.goal_query_emb))
    gate_val = soft_gate(syn_ga, c.config.embed.evidence_ga_floor)
    if gate_val < GATE_REJECTION_THRESHOLD:
        log.info(
            "SYNTH_GA_GATE: synthesis ga=%.3f gate=%.3f < rejection=%.3f — skipped",
            syn_ga,
            gate_val,
            GATE_REJECTION_THRESHOLD,
        )
        c.op_failures += 1
        return
    syn_strength = evidence_strength(
        syn_ga, c.config.embed.strength_floor, c.config.embed.strength_ceil
    )
    syn_ev = await make_evidence(
        c.store,
        c.tx,
        op.summary,
        syn_strength,
        c.embedder,
        source_description="synthesis",
        embed_text=op.embed_text,
        precomputed_emb=syn_emb,
    )
    c.live_map[syn_ev.short_id] = syn_ev.id
    c.all_nodes[syn_ev.id] = syn_ev
    c.ev_index.add(syn_ev.id, syn_ev.embedding)
    await c.store.create_edge(c.tx, Edge(src=c.task.id, tgt=syn_ev.id, etype=EdgeType.PRODUCED))
    superseded_sids: list[str] = []
    for src_sid in op.evidence_short_ids:
        if not src_sid.startswith("e-"):
            log.warning("SYNTH_SKIP: %s is not evidence, cannot supersede", src_sid)
            continue
        src_nid = c.live_map.get(src_sid)
        if src_nid:
            await c.store.create_edge(
                c.tx,
                Edge(src=syn_ev.id, tgt=src_nid, etype=EdgeType.SUPERSEDES),
            )
            await c.store.update_node(c.tx, src_nid, EvidencePatch(superseded=True))
            c.ev_index.remove(src_nid)
            old = c.all_nodes.get(src_nid)
            if isinstance(old, EvidenceNode):
                c.all_nodes[src_nid] = replace(old, superseded=True)
            superseded_sids.append(src_sid)
    if superseded_sids:
        log.info(
            "SYNTH_SUPERSEDE: %s replaces %s (ga=%.3f str=%.3f)",
            syn_ev.short_id,
            superseded_sids,
            syn_ga,
            syn_strength,
        )
    c.ops_applied += 1


async def apply_graph_ops(
    operations: tuple[DINOperation, ...],
    ctx: SessionDeps,
    tx: Tx,
    task: TaskNode,
    snapshot: GraphSnapshot,
    all_nodes: dict[NodeId, NodeType],
    *,
    pre_embs: dict[int, PrecomputedEmb],
) -> tuple[GraphOpsResult, tuple[PendingCall, ...]]:
    """Apply non-CallOp DIN operations inside a Neo4j transaction.

    Dispatches CreateOp, UpdateOp, ComposeOp, DeadEndOp, EvidenceOp,
    and SynthesizeOp to graph mutations. ContinueOp is handled
    upstream in iterate() for note extraction. CallOps are collected
    as PendingCall records for parallel execution after the
    transaction commits (Phase 2).

    Mutates ``all_nodes`` in place so that ops later in the same batch
    see nodes created by earlier ops (intra-iteration dedup). Returns
    shared dedup state (URL fingerprints, content hashes, evidence
    index) that Phase 2 carries forward into call execution.
    """
    live_map: dict[ShortId, NodeId] = dict(snapshot.short_id_map)
    seen_urls: dict[str, NodeId] = {}
    content_hashes: set[int] = set()
    for nid, node in all_nodes.items():
        if isinstance(node, EvidenceNode):
            raw_ev_url = extract_evidence_url(node.content)
            if not raw_ev_url:
                raw_ev_url = extract_evidence_url(node.source_description)
            if raw_ev_url:
                seen_urls[normalize_url(raw_ev_url)] = nid
            _, body = split_evidence_header(node.content)
            content_hashes.add(content_fingerprint(body or node.content))

    c = _OpCtx(
        store=ctx.store,
        config=ctx.config,
        embedder=ctx.embedder,
        goal_query_emb=ctx.goal_query_emb,
        llm=ctx.llm,
        tx=tx,
        task=task,
        live_map=live_map,
        seen_urls=seen_urls,
        content_hashes=content_hashes,
        all_nodes=all_nodes,
        ev_index=EvidenceIndex(all_nodes),
        pending_calls=[],
        pre_embs=pre_embs,
        session_id=ctx.session_id,
    )

    ordered_ops = _compose_last(operations)

    for op_idx, op in ordered_ops:
        if isinstance(op, ContinueOp):
            continue
        try:
            if isinstance(op, CreateOp):
                await _apply_create(op, op_idx, c)
            elif isinstance(op, UpdateOp):
                await _apply_update(op, op_idx, c)
            elif isinstance(op, EvidenceOp):
                await _apply_evidence(op, op_idx, c)
            elif isinstance(op, DeadEndOp):
                await _apply_dead_end(op, op_idx, c)
            elif isinstance(op, CallOp):
                await _apply_call(op, c)
            elif isinstance(op, ComposeOp):
                await _apply_compose(op, op_idx, c)
            elif isinstance(op, SynthesizeOp):  # pyright: ignore[reportUnnecessaryIsInstance]
                await _apply_synthesize(op, op_idx, c)
        except ImmutableNodeError as exc:
            c.op_failures += 1
            log.warning("OP_IMMUTABLE: op=%s ref=%s node=%s", type(op).__name__, _op_ref(op), exc)
        except NodeNotFoundError as exc:
            c.op_failures += 1
            log.warning("OP_NOT_FOUND: op=%s ref=%s node=%s", type(op).__name__, _op_ref(op), exc)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            c.op_failures += 1
            log.warning(
                "OP_NETWORK_FAIL: op=%s ref=%s err=%s(%s)",
                type(op).__name__,
                _op_ref(op),
                type(exc).__name__,
                str(exc)[:200],
            )
        except Exception as exc:
            c.op_failures += 1
            log.error(
                "OP_UNEXPECTED: op=%s ref=%s err=%s(%s)",
                type(op).__name__,
                _op_ref(op),
                type(exc).__name__,
                str(exc)[:200],
            )

    op_summary = dict(Counter(type(op).__name__ for _, op in ordered_ops))
    log.info(
        "GRAPH_OPS: applied=%d failed=%d calls=%d types=%s",
        c.ops_applied,
        c.op_failures,
        len(c.pending_calls),
        op_summary,
    )

    graph_result = GraphOpsResult(
        ev_index=c.ev_index,
        seen_urls=c.seen_urls,
        content_hashes=c.content_hashes,
        all_nodes=c.all_nodes,
        ops_applied=c.ops_applied,
        op_failures=c.op_failures,
    )
    return graph_result, tuple(c.pending_calls)


async def execute_calls_and_ingest(
    pending: tuple[PendingCall, ...],
    ctx: SessionDeps,
    graph_result: GraphOpsResult,
    *,
    session_pressure: float,
    time_budget_s: float,
) -> ApplyResult:
    """Execute deferred CallOps in parallel, then ingest evidence in one tx.

    Phase 2: dedup pending calls by idempotency key, dispatch unique
    calls via ``asyncio.gather``, collect evidence items with URL and
    content-fingerprint dedup against ``graph_result``, and batch-embed
    all bodies in a single call.

    Phase 3: open a new transaction, semantic-dedup each embedded item
    against the evidence index, ingest non-duplicates, create PRODUCED
    edges, and update shared state (all_nodes, ev_index, seen_urls).
    """
    store = ctx.store
    config = ctx.config
    embedder = ctx.embedder
    goal_query_emb = ctx.goal_query_emb

    idem_counts = Counter(pc.idem_key for pc in pending)
    seen_keys: set[str] = set()
    unique_pending: list[PendingCall] = []
    for pc in pending:
        if pc.idem_key in seen_keys:
            continue
        seen_keys.add(pc.idem_key)
        unique_pending.append(pc)

    n_unique = max(1, len(unique_pending))
    per_call_budget = max(30.0, time_budget_s / n_unique) if time_budget_s > 0 else 0.0
    raw_results = await asyncio.gather(
        *(
            execute_tool(
                pc.op.tool_name,
                pc.task_nid,
                pc.op.params_json,
                ctx.idempotency,
                research_engine=ctx.research_engine,
                session_pressure=session_pressure,
                time_budget_s=per_call_budget,
            )
            for pc in unique_pending
        ),
        return_exceptions=True,
    )

    ops_applied = 0
    op_failures = 0
    zero_yield_calls = 0
    url_dedup_edges: list[tuple[NodeId, NodeId]] = []
    ingest_queue: list[_IngestItem] = []
    batch_fps: set[int] = set()
    batch_url_dedup_count = 0
    call_item_counts: list[int] = []
    call_ingested: list[int] = []
    call_dedup_linked: list[int] = []

    seen_urls = graph_result.seen_urls
    content_hashes = graph_result.content_hashes

    for call_idx, (pc, raw) in enumerate(zip(unique_pending, raw_results, strict=True)):
        n_dup = idem_counts[pc.idem_key]
        call_item_counts.append(0)
        call_ingested.append(0)
        call_dedup_linked.append(0)

        if isinstance(raw, BaseException):
            log.warning(
                "CALL_EXEC_FAIL: tool=%s task=%s err=%s(%s)",
                pc.op.tool_name,
                pc.op.task_short_id,
                type(raw).__name__,
                str(raw)[:200],
            )
            op_failures += n_dup
            zero_yield_calls += n_dup
            continue

        result: ToolResult = raw
        if result.outcome is not ToolOutcome.SUCCESS:
            log.warning(
                "CALL_FAIL: tool=%s task=%s reason=%s",
                pc.op.tool_name,
                pc.op.task_short_id,
                result.content[:120],
            )
            op_failures += n_dup
            zero_yield_calls += n_dup
            continue

        ev_items = result.evidence_items
        src_desc = f"tool:{pc.op.tool_name}"
        call_item_counts[call_idx] = len(ev_items)
        has_precomputed = (
            result.evidence_embeddings.ndim == 2
            and result.evidence_embeddings.shape[0] == len(ev_items)
        )
        if not has_precomputed and result.evidence_embeddings.size > 0:
            log.warning(
                "EV_EMBED_MISMATCH: tool=%s emb_shape=%s ev_count=%d",
                pc.op.tool_name,
                result.evidence_embeddings.shape,
                len(ev_items),
            )

        for item_idx, item in enumerate(ev_items):
            if not item:
                continue
            raw_url = extract_evidence_url(item)
            url = normalize_url(raw_url) if raw_url else ""
            if url and url in seen_urls:
                url_dedup_edges.append((pc.task_nid, seen_urls[url]))
                call_dedup_linked[call_idx] += 1
                continue
            header, body = split_evidence_header(item)
            fp = content_fingerprint(body)
            if fp in content_hashes or fp in batch_fps:
                batch_url_dedup_count += 1
                continue
            batch_fps.add(fp)
            pre_emb = result.evidence_embeddings[item_idx] if has_precomputed else np.empty(0)
            ingest_queue.append(
                _IngestItem(
                    body=body,
                    header=header,
                    url=url,
                    fp=fp,
                    task_nid=pc.task_nid,
                    src_desc=src_desc,
                    call_idx=call_idx,
                    query_emb=(
                        result.query_emb if result.query_emb.shape[0] > 0 else goal_query_emb
                    ),
                    precomputed_emb=pre_emb,
                )
            )

    batch_embs: np.ndarray = np.empty((0, 0))
    if ingest_queue:
        embed_t0 = time.perf_counter()
        embed_dim = config.embed_server.model_dimensions
        n_precomputed = sum(
            1 for item in ingest_queue if item.precomputed_emb.shape[0] == embed_dim
        )
        if n_precomputed == len(ingest_queue):
            batch_embs = np.stack([item.precomputed_emb for item in ingest_queue])
            embed_dt = time.perf_counter() - embed_t0
            log.info("EV_EMBED_CACHED: n=%d (all pre-computed, skipped GPU)", len(ingest_queue))
        elif n_precomputed > 0:
            rows: list[np.ndarray] = []
            to_embed_idx: list[int] = []
            for i, item in enumerate(ingest_queue):
                if item.precomputed_emb.shape[0] == embed_dim:
                    rows.append(item.precomputed_emb)
                else:
                    to_embed_idx.append(i)
                    rows.append(np.empty(0))
            embed_texts = [clean_for_embedding(ingest_queue[i].body) for i in to_embed_idx]
            fresh_embs = await _embed_in_slices(embedder, embed_texts, embed_dim)
            for j, idx in enumerate(to_embed_idx):
                rows[idx] = fresh_embs[j]
            batch_embs = np.stack(rows)
            embed_dt = time.perf_counter() - embed_t0
            log.info(
                "EV_EMBED_PARTIAL: n=%d precomputed=%d fresh=%d duration=%.1fs",
                len(ingest_queue),
                n_precomputed,
                len(to_embed_idx),
                embed_dt,
            )
        else:
            embed_texts = [clean_for_embedding(item.body) for item in ingest_queue]
            batch_embs = await _embed_in_slices(embedder, embed_texts, embed_dim)
            embed_dt = time.perf_counter() - embed_t0
            log.info(
                "EV_DEDUP_EMBED: n=%d duration=%.1fs rate=%.1f/s",
                len(ingest_queue),
                embed_dt,
                len(ingest_queue) / max(embed_dt, 0.01),
            )

    ev_index = graph_result.ev_index
    all_nodes = graph_result.all_nodes
    sem_dedup_count = 0
    staged_hashes: set[int] = set()

    async with store.transaction() as tx:
        for src, tgt in url_dedup_edges:
            await store.create_edge(tx, Edge(src=src, tgt=tgt, etype=EdgeType.PRODUCED))

        for ingest_item, raw_emb in zip(ingest_queue, batch_embs, strict=True):
            if is_empty_embedding(raw_emb):
                log.warning("EV_ZERO_NORM_SKIP: src=%s", ingest_item.src_desc[:60])
                content_hashes.add(ingest_item.fp)
                continue
            dup_nid_sem = ev_index.find_dup(
                raw_emb, threshold=config.embed.semantic_dedup_threshold
            )
            if dup_nid_sem != EMPTY_NODE_ID:
                sem_dedup_count += 1
                staged_hashes.add(ingest_item.fp)
                call_dedup_linked[ingest_item.call_idx] += 1
                if ingest_item.url:
                    seen_urls[ingest_item.url] = dup_nid_sem
                await store.create_edge(
                    tx,
                    Edge(src=ingest_item.task_nid, tgt=dup_nid_sem, etype=EdgeType.PRODUCED),
                )
                continue
            ev_src = ingest_item.header or ingest_item.src_desc
            ga_ref = ingest_item.query_emb
            ev_nodes = await ingest_evidence(
                store,
                tx,
                ingest_item.body,
                embedder,
                ga_ref,
                content_hashes,
                source_description=ev_src,
                precomputed_emb=raw_emb,
                ga_floor=config.embed.evidence_ga_floor,
                strength_floor=config.embed.strength_floor,
                strength_ceil=config.embed.strength_ceil,
                staged_hashes=staged_hashes,
            )
            if ev_nodes:
                staged_hashes.add(ingest_item.fp)
            call_ingested[ingest_item.call_idx] += len(ev_nodes)
            for ev in ev_nodes:
                all_nodes[ev.id] = ev
                ev_index.add(ev.id, ev.embedding)
                await store.create_edge(
                    tx,
                    Edge(src=ingest_item.task_nid, tgt=ev.id, etype=EdgeType.PRODUCED),
                )
            if ingest_item.url and ev_nodes:
                seen_urls[ingest_item.url] = ev_nodes[0].id

    content_hashes.update(staged_hashes)

    total_items = 0
    total_ingested = 0
    total_url_dedup = len(url_dedup_edges)
    total_embed_fail = 0

    for call_idx, pc in enumerate(unique_pending):
        raw = raw_results[call_idx]
        n_dup = idem_counts[pc.idem_key]
        if isinstance(raw, BaseException) or raw.outcome is not ToolOutcome.SUCCESS:
            continue
        n_items = call_item_counts[call_idx]
        n_ingested = call_ingested[call_idx]
        total_items += n_items
        total_ingested += n_ingested
        if n_items > 0:
            log.debug(
                "CALL_EVIDENCE: tool=%s items=%d ingested=%d",
                pc.op.tool_name,
                n_items,
                n_ingested,
            )
        n_dedup_linked = call_dedup_linked[call_idx]
        has_yield = n_ingested > 0 or n_dedup_linked > 0
        if n_items == 0 or not has_yield:
            zero_yield_calls += n_dup
        else:
            ops_applied += n_dup

    if ingest_queue:
        for raw_emb in batch_embs:
            if float(np.linalg.norm(raw_emb)) < 1e-8:
                total_embed_fail += 1

    op_failures += total_embed_fail

    fp_dedup_count = total_items - total_url_dedup - batch_url_dedup_count - len(ingest_queue)
    log.info(
        "INGEST_FUNNEL: items=%d -> url_dedup=%d batch_fp=%d content_fp=%d "
        "queued=%d -> embed_fail=%d sem_dedup=%d persisted=%d (%.0f%% yield)",
        total_items,
        total_url_dedup,
        batch_url_dedup_count,
        fp_dedup_count,
        len(ingest_queue),
        total_embed_fail,
        sem_dedup_count,
        total_ingested,
        total_ingested / max(total_items, 1) * 100,
    )
    if total_embed_fail > 0:
        log.warning(
            "EMBED_LOSS: %d/%d items lost to embedding failure — evidence silently dropped",
            total_embed_fail,
            len(ingest_queue),
        )

    log.debug(
        "CALLS_INGEST_DONE: ops=%d fail=%d zero_yield=%d unique_calls=%d",
        ops_applied,
        op_failures,
        zero_yield_calls,
        len(unique_pending),
    )

    n_tasks = sum(1 for n in all_nodes.values() if isinstance(n, TaskNode))
    n_evidence = sum(1 for n in all_nodes.values() if isinstance(n, EvidenceNode))
    n_done = sum(
        1 for n in all_nodes.values() if isinstance(n, TaskNode) and n.status is TaskStatus.DONE
    )
    n_has_emb = sum(
        1
        for n in all_nodes.values()
        if isinstance(n, TaskNode) and not is_empty_embedding(n.embedding)
    )
    log.info(
        "GRAPH_HEALTH: tasks=%d(done=%d embedded=%d) evidence=%d total_nodes=%d",
        n_tasks,
        n_done,
        n_has_emb,
        n_evidence,
        len(all_nodes),
    )

    from lethe.progress import emit as _emit_graph

    _emit_graph(f"Organized {n_evidence} findings across {n_tasks} topics")

    return ApplyResult(
        ops_applied=ops_applied, op_failures=op_failures, zero_yield_calls=zero_yield_calls
    )

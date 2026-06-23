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
from collections import Counter
from dataclasses import dataclass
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
from lethe.embed.static_ops import cosine_similarity as _cos_sim
from lethe.embed.static_ops import normalize_cosine
from lethe.graph.evidence_ingest import (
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
)
from lethe.graph.store import ImmutableNodeError, NodeNotFoundError
from lethe.llm.embed_text import resolve_embed_text
from lethe.search.adapters import normalize_url
from lethe.tools.executor import IdempotencyStore, ToolResult, execute_tool

if TYPE_CHECKING:
    from lethe.embed.client import EmbedClient
    from lethe.graph.store import Tx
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

Prevents a single massive embed_batch from monopolizing the embedding
semaphore for the entire ingest queue (which can be 10,000+ items after
dedup). Each slice acquires and releases the semaphore independently,
allowing concurrent research sessions to make embedding progress."""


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
    parts: list[np.ndarray] = []
    n_slices = (len(texts) + _EMBED_SLICE_SIZE - 1) // _EMBED_SLICE_SIZE
    for i in range(0, len(texts), _EMBED_SLICE_SIZE):
        chunk = texts[i : i + _EMBED_SLICE_SIZE]
        part = await _embed_slice_with_retry(embedder, chunk, dim)
        parts.append(part)
        slice_num = i // _EMBED_SLICE_SIZE + 1
        log.info(
            "EV_EMBED_PROGRESS: slice=%d/%d items=%d/%d",
            slice_num,
            n_slices,
            i + len(chunk),
            len(texts),
        )
    return np.concatenate(parts, axis=0)


@dataclass(frozen=True, slots=True)
class _IngestItem:
    """Evidence candidate queued for batch embedding and ingestion.

    Collects per-item metadata (header, URL, fingerprint, source task)
    so that Phase 3 can map batch-embedded vectors back to their
    originating CallOp and task node for PRODUCED edge creation.
    ``query_emb``: GA reference — query-local when available, else session goal.
    """

    body: str
    header: str
    url: str
    fp: int
    task_nid: NodeId
    src_desc: str
    call_idx: int
    query_emb: np.ndarray


async def precompute_embeddings(
    operations: tuple[DINOperation, ...],
    llm: LLMClient,
    embedder: EmbedClient,
) -> dict[int, np.ndarray]:
    """Resolve embed texts and batch-embed for Create/Update/DeadEnd/Compose ops.

    Returns mapping from op index to pre-computed embedding vector.
    Ops that don't need pre-computation (Evidence, Call, Synthesize, Continue)
    are skipped — they manage their own embedding pipelines.
    """
    indices: list[int] = []
    coros: list[asyncio.Task[str]] = []

    for i, op in enumerate(operations):
        if isinstance(op, CreateOp):
            coros.append(
                asyncio.ensure_future(
                    resolve_embed_text(op.description, llm, stored=op.embed_text)
                )
            )
            indices.append(i)
        elif isinstance(op, UpdateOp) and op.result_summary:
            coros.append(
                asyncio.ensure_future(
                    resolve_embed_text(op.result_summary, llm, stored=op.embed_text)
                )
            )
            indices.append(i)
        elif isinstance(op, DeadEndOp):
            coros.append(
                asyncio.ensure_future(
                    resolve_embed_text(op.description, llm, stored=op.embed_text or "")
                )
            )
            indices.append(i)
        elif isinstance(op, ComposeOp):
            coros.append(
                asyncio.ensure_future(resolve_embed_text(op.synthesis, llm, stored=op.embed_text))
            )
            indices.append(i)

    if not coros:
        return {}

    resolved = await asyncio.gather(*coros, return_exceptions=True)

    texts: list[str] = []
    valid_indices: list[int] = []
    result: dict[int, np.ndarray] = {}

    for idx, res in zip(indices, resolved, strict=True):
        if isinstance(res, BaseException):
            log.warning("PREEMBED_RESOLVE_FAIL: op[%d] err=%s", idx, res)
            continue
        texts.append(res)
        valid_indices.append(idx)

    if not texts:
        return result

    try:
        vecs = await embedder.embed_batch(texts)
        for idx, vec in zip(valid_indices, vecs, strict=True):
            result[idx] = vec
    except (OSError, httpx.HTTPError, ValueError) as exc:
        log.warning("PREEMBED_BATCH_FAIL: n=%d err=%s(%s)", len(texts), type(exc).__name__, exc)

    return result


def _compose_last(
    operations: tuple[DINOperation, ...],
) -> list[tuple[int, DINOperation]]:
    """Reorder ops so ComposeOps execute after all other graph mutations.

    Prevents premature parent-DONE when CreateOps in the same batch
    haven't yet added children. Preserves original index for pre_embs lookup.
    """
    first: list[tuple[int, DINOperation]] = []
    deferred: list[tuple[int, DINOperation]] = []
    for i, op in enumerate(operations):
        (deferred if isinstance(op, ComposeOp) else first).append((i, op))
    first.extend(deferred)
    return first


async def apply_graph_ops(
    operations: tuple[DINOperation, ...],
    ctx: SessionDeps,
    tx: Tx,
    task: TaskNode,
    snapshot: GraphSnapshot,
    all_nodes: dict[NodeId, NodeType],
    *,
    pre_embs: dict[int, np.ndarray],
) -> tuple[GraphOpsResult, tuple[PendingCall, ...]]:
    """Apply non-CallOp DIN operations inside a Neo4j transaction.

    Dispatches CreateOp, UpdateOp, ComposeOp, DeadEndOp, EvidenceOp,
    SynthesizeOp, and ContinueOp to graph mutations. CallOps are
    collected as PendingCall records for parallel execution after the
    transaction commits (Phase 2).

    Mutates ``all_nodes`` in place so that ops later in the same batch
    see nodes created by earlier ops (intra-iteration dedup). Returns
    shared dedup state (URL fingerprints, content hashes, evidence
    index) that Phase 2 carries forward into call execution.
    """
    store = ctx.store
    config = ctx.config
    embedder = ctx.embedder
    goal_query_emb = ctx.goal_query_emb
    llm = ctx.llm

    ops_applied = 0
    op_failures = 0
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
            content_hashes.add(content_fingerprint(node.content))

    ev_index = EvidenceIndex(all_nodes)
    pending_calls: list[PendingCall] = []

    ordered_ops = _compose_last(operations)

    for op_idx, op in ordered_ops:
        try:
            if isinstance(op, CreateOp):
                child_id = store.generate_node_id()
                child_sid = (
                    op.short_id
                    if op.short_id and op.short_id not in live_map
                    else store.next_short_id(ShortIdPrefix.TASK)
                )
                child_emb = pre_embs.get(op_idx)
                if child_emb is None:
                    resolved_et = await resolve_embed_text(
                        op.description, ctx.llm, stored=op.embed_text
                    )
                    child_emb = await embedder.embed_doc(resolved_et)

                for existing_task in iter_tasks(all_nodes):
                    if not existing_task.has_embedding:
                        continue
                    sim = _cos_sim(child_emb, existing_task.embedding)
                    if sim >= config.embed.semantic_dedup_threshold:
                        log.warning(
                            "CREATE_DEDUP: aliasing %s to existing '%s' (sim=%.3f)",
                            child_sid,
                            existing_task.description[:60],
                            sim,
                        )
                        live_map[child_sid] = existing_task.id
                        await store.create_edge(
                            tx,
                            Edge(
                                src=existing_task.id,
                                tgt=task.id,
                                etype=EdgeType.SUBTASK_OF,
                            ),
                        )
                        for dep_sid in op.depends:
                            dep_nid = live_map.get(dep_sid)
                            if dep_nid and dep_nid != task.id:
                                await store.create_edge(
                                    tx,
                                    Edge(
                                        src=existing_task.id,
                                        tgt=dep_nid,
                                        etype=EdgeType.DEPENDS_ON,
                                    ),
                                )
                        ops_applied += 1
                        break
                else:
                    child = TaskNode(
                        id=child_id,
                        short_id=child_sid,
                        description=op.description,
                        embed_text=op.embed_text,
                        prepared_prompt=op.prompt,
                        antifocus=op.antifocus,
                        embedding=child_emb,
                        created_at=time.time(),
                    )
                    await store.create_node(tx, child)
                    live_map[child_sid] = child_id
                    all_nodes[child_id] = child
                    await store.create_edge(
                        tx,
                        Edge(src=child_id, tgt=task.id, etype=EdgeType.SUBTASK_OF),
                    )
                    for dep_sid in op.depends:
                        dep_nid = live_map.get(dep_sid)
                        if dep_nid and dep_nid != task.id:
                            await store.create_edge(
                                tx,
                                Edge(src=child_id, tgt=dep_nid, etype=EdgeType.DEPENDS_ON),
                            )
                        elif dep_nid == task.id:
                            log.debug(
                                "SKIP_CIRCULAR_DEP: child=%s depends_on parent=%s",
                                child_sid,
                                task.short_id,
                            )
                        elif dep_nid is None:
                            log.warning(
                                "DEP_REF_MISS: child=%s depends_on=%s not in live_map — "
                                "ordering constraint lost",
                                child_sid,
                                dep_sid,
                            )
                    ops_applied += 1

            elif isinstance(op, UpdateOp):
                upd_nid = live_map.get(op.short_id)
                if not upd_nid:
                    log.warning(
                        "OP_REF_MISS: UpdateOp short_id=%s not in live_map",
                        op.short_id,
                    )
                    op_failures += 1
                    continue
                existing = await store.get_node(tx, upd_nid, NodeLabel.TASK)
                if isinstance(existing, TaskNode) and existing.is_terminal:
                    log.warning(
                        "OP_TERMINAL_SKIP: UpdateOp on %s ignored (status=%s)",
                        op.short_id,
                        existing.status.value,
                    )
                    op_failures += 1
                    continue
                rs_emb = pre_embs.get(op_idx, EMPTY_EMBEDDING)
                if op.result_summary and is_empty_embedding(rs_emb):
                    result_et = await resolve_embed_text(
                        op.result_summary, llm, stored=op.embed_text
                    )
                    rs_emb = await embedder.embed_doc(result_et)
                patch = TaskPatch(
                    status=TaskStatus.DONE if op.marks_done else None,
                    result_summary=op.result_summary or None,
                    result_embedding=rs_emb if not is_empty_embedding(rs_emb) else None,
                )
                if patch.is_empty:
                    op_failures += 1
                    log.debug("OP_EMPTY_PATCH: UpdateOp %s — nothing to apply", op.short_id)
                    continue
                await store.update_node(tx, upd_nid, patch)
                ops_applied += 1

            elif isinstance(op, EvidenceOp):
                task_nid = live_map.get(op.task_short_id)
                if not task_nid:
                    log.warning(
                        "OP_REF_MISS: EvidenceOp task=%s — skipping",
                        op.task_short_id,
                    )
                    op_failures += 1
                    continue
                ev_nodes = await ingest_evidence(
                    store,
                    tx,
                    op.content,
                    embedder,
                    goal_query_emb,
                    content_hashes,
                    embed_text=op.embed_text,
                    ga_floor=config.embed.evidence_ga_floor,
                    strength_floor=config.embed.strength_floor,
                    strength_ceil=config.embed.strength_ceil,
                )
                for ev in ev_nodes:
                    live_map[ev.short_id] = ev.id
                    all_nodes[ev.id] = ev
                    ev_index.add(ev.id, ev.embedding)
                    raw_ev_url = extract_evidence_url(ev.content) or extract_evidence_url(
                        ev.source_description
                    )
                    if raw_ev_url:
                        seen_urls[normalize_url(raw_ev_url)] = ev.id
                    await store.create_edge(
                        tx,
                        Edge(src=task_nid, tgt=ev.id, etype=EdgeType.PRODUCED),
                    )
                if ev_nodes:
                    ops_applied += 1

            elif isinstance(op, DeadEndOp):
                task_nid = live_map.get(op.task_short_id)
                if not task_nid:
                    log.warning(
                        "OP_REF_MISS: DeadEndOp task=%s — skipping orphan",
                        op.task_short_id,
                    )
                    op_failures += 1
                    continue
                de_emb = pre_embs.get(op_idx)
                if de_emb is None:
                    de_et = await resolve_embed_text(
                        op.description, llm, stored=op.embed_text or ""
                    )
                    de_emb = await embedder.embed_doc(de_et)
                await store.update_node(
                    tx,
                    task_nid,
                    TaskPatch(
                        status=TaskStatus.FAILED,
                        result_summary=op.description,
                        result_embedding=de_emb,
                    ),
                )
                ops_applied += 1

            elif isinstance(op, CallOp):
                task_nid = live_map.get(op.task_short_id)
                if not task_nid:
                    log.warning(
                        "OP_REF_MISS: CallOp task=%s tool=%s not in live_map",
                        op.task_short_id,
                        op.tool_name,
                    )
                    op_failures += 1
                    continue
                idem_key = IdempotencyStore.make_key(task_nid, op.tool_name, op.params_json)
                pending_calls.append(PendingCall(op=op, task_nid=task_nid, idem_key=idem_key))

            elif isinstance(op, ComposeOp):
                parent_nid = live_map.get(op.parent_short_id)
                if not parent_nid:
                    log.warning(
                        "OP_REF_MISS: ComposeOp parent=%s not in live_map",
                        op.parent_short_id,
                    )
                    op_failures += 1
                    continue
                existing = await store.get_node(tx, parent_nid, NodeLabel.TASK)
                if isinstance(existing, TaskNode) and existing.is_terminal:
                    log.warning(
                        "OP_TERMINAL_SKIP: ComposeOp on %s ignored (status=%s)",
                        op.parent_short_id,
                        existing.status.value,
                    )
                    op_failures += 1
                    continue
                siblings = await get_children(tx, parent_nid)
                p_status = _compose_parent_status(siblings)
                res_emb = pre_embs.get(op_idx)
                if res_emb is None:
                    compose_et = await resolve_embed_text(op.synthesis, llm, stored=op.embed_text)
                    res_emb = await embedder.embed_doc(compose_et)
                patch = TaskPatch.compose_full(op.synthesis, p_status, res_emb)
                await store.update_node(tx, parent_nid, patch)
                ops_applied += 1

            elif isinstance(op, SynthesizeOp):
                syn_et = op.embed_text or clean_for_embedding(op.summary)
                syn_emb = await embedder.embed_doc(syn_et)
                syn_ga = normalize_cosine(_cos_sim(syn_emb, goal_query_emb))
                syn_strength = evidence_strength(
                    syn_ga, config.embed.strength_floor, config.embed.strength_ceil
                )
                syn_ev = await make_evidence(
                    store,
                    tx,
                    op.summary,
                    syn_strength,
                    embedder,
                    source_description="synthesis",
                    embed_text=op.embed_text,
                    precomputed_emb=syn_emb,
                )
                live_map[syn_ev.short_id] = syn_ev.id
                all_nodes[syn_ev.id] = syn_ev
                ev_index.add(syn_ev.id, syn_ev.embedding)
                await store.create_edge(
                    tx, Edge(src=task.id, tgt=syn_ev.id, etype=EdgeType.PRODUCED)
                )
                for src_sid in op.evidence_short_ids:
                    if not src_sid.startswith("e-"):
                        log.warning("SYNTH_SKIP: %s is not evidence, cannot supersede", src_sid)
                        continue
                    src_nid = live_map.get(src_sid)
                    if src_nid:
                        await store.create_edge(
                            tx,
                            Edge(src=syn_ev.id, tgt=src_nid, etype=EdgeType.SUPERSEDES),
                        )
                        await store.update_node(tx, src_nid, EvidencePatch(superseded=True))
                ops_applied += 1

            elif isinstance(op, ContinueOp):  # pyright: ignore[reportUnnecessaryIsInstance]
                pass

        except ImmutableNodeError as exc:
            op_failures += 1
            log.warning("OP_IMMUTABLE: op=%s ref=%s node=%s", type(op).__name__, _op_ref(op), exc)
        except NodeNotFoundError as exc:
            op_failures += 1
            log.warning("OP_NOT_FOUND: op=%s ref=%s node=%s", type(op).__name__, _op_ref(op), exc)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            op_failures += 1
            log.warning(
                "OP_NETWORK_FAIL: op=%s ref=%s err=%s(%s)",
                type(op).__name__,
                _op_ref(op),
                type(exc).__name__,
                str(exc)[:200],
            )

    log.debug(
        "GRAPH_OPS_DONE: ops=%d fail=%d pending_calls=%d total_attempted=%d pre_emb=%d",
        ops_applied,
        op_failures,
        len(pending_calls),
        len(operations),
        len(pre_embs),
    )

    graph_result = GraphOpsResult(
        ev_index=ev_index,
        seen_urls=seen_urls,
        content_hashes=content_hashes,
        all_nodes=all_nodes,
        ops_applied=ops_applied,
        op_failures=op_failures,
    )
    return graph_result, tuple(pending_calls)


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

    raw_results = await asyncio.gather(
        *(
            execute_tool(
                pc.op.tool_name,
                pc.task_nid,
                pc.op.params_json,
                ctx.idempotency,
                research_engine=ctx.research_engine,
                session_pressure=session_pressure,
                time_budget_s=time_budget_s,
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
    call_item_counts: list[int] = []
    call_ingested: list[int] = []

    seen_urls = graph_result.seen_urls
    content_hashes = graph_result.content_hashes

    for call_idx, (pc, raw) in enumerate(zip(unique_pending, raw_results, strict=True)):
        n_dup = idem_counts[pc.idem_key]
        call_item_counts.append(0)
        call_ingested.append(0)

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
        if not result.success:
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

        for item in ev_items:
            if not item:
                continue
            raw_url = extract_evidence_url(item)
            url = normalize_url(raw_url) if raw_url else ""
            if url and url in seen_urls:
                url_dedup_edges.append((pc.task_nid, seen_urls[url]))
                continue
            header, body = split_evidence_header(item)
            fp = content_fingerprint(body)
            if fp in content_hashes or fp in batch_fps:
                continue
            batch_fps.add(fp)
            ingest_queue.append(
                _IngestItem(
                    body=body,
                    header=header,
                    url=url,
                    fp=fp,
                    task_nid=pc.task_nid,
                    src_desc=src_desc,
                    call_idx=call_idx,
                    query_emb=result.query_emb if result.query_emb is not None else goal_query_emb,
                )
            )

    batch_embs: np.ndarray = np.empty((0, 0))
    if ingest_queue:
        embed_t0 = time.perf_counter()
        embed_dim = config.embed_server.model_dimensions
        try:
            batch_embs = await _embed_in_slices(
                embedder, [clean_for_embedding(item.body) for item in ingest_queue], embed_dim
            )
        except (OSError, httpx.HTTPError) as exc:
            log.warning(
                "EV_BATCH_EMBED_FAIL: n=%d err=%s(%s) — retrying per-item",
                len(ingest_queue),
                type(exc).__name__,
                str(exc)[:150],
            )
            batch_embs = await _embed_in_slices(
                embedder, [clean_for_embedding(item.body) for item in ingest_queue], embed_dim
            )
        embed_dt = time.perf_counter() - embed_t0
        log.info(
            "EV_DEDUP_EMBED: n=%d duration=%.1fs rate=%.1f/s",
            len(ingest_queue),
            embed_dt,
            len(ingest_queue) / max(embed_dt, 0.01),
        )

    ev_index = graph_result.ev_index
    all_nodes = graph_result.all_nodes

    async with store.transaction() as tx:
        for src, tgt in url_dedup_edges:
            await store.create_edge(tx, Edge(src=src, tgt=tgt, etype=EdgeType.PRODUCED))

        for ingest_item, raw_emb in zip(ingest_queue, batch_embs, strict=True):
            if float(np.linalg.norm(raw_emb)) < 1e-8:
                log.debug("EV_ZERO_NORM_SKIP: src=%s", ingest_item.src_desc[:60])
                continue
            if ingest_item.url and ingest_item.url in seen_urls:
                await store.create_edge(
                    tx,
                    Edge(
                        src=ingest_item.task_nid,
                        tgt=seen_urls[ingest_item.url],
                        etype=EdgeType.PRODUCED,
                    ),
                )
                continue
            dup_nid_sem = ev_index.find_dup(
                raw_emb, threshold=config.embed.semantic_dedup_threshold
            )
            if dup_nid_sem != EMPTY_NODE_ID:
                content_hashes.add(ingest_item.fp)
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
            )
            content_hashes.add(ingest_item.fp)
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

    for call_idx, pc in enumerate(unique_pending):
        raw = raw_results[call_idx]
        n_dup = idem_counts[pc.idem_key]
        if isinstance(raw, BaseException) or not raw.success:
            continue
        n_items = call_item_counts[call_idx]
        n_ingested = call_ingested[call_idx]
        if n_items > 0:
            log.debug(
                "CALL_EVIDENCE: tool=%s items=%d ingested=%d",
                pc.op.tool_name,
                n_items,
                n_ingested,
            )
        if n_items == 0:
            zero_yield_calls += n_dup
        else:
            ops_applied += n_dup

    log.debug(
        "CALLS_INGEST_DONE: ops=%d fail=%d zero_yield=%d unique_calls=%d",
        ops_applied,
        op_failures,
        zero_yield_calls,
        len(unique_pending),
    )

    return ApplyResult(
        ops_applied=ops_applied, op_failures=op_failures, zero_yield_calls=zero_yield_calls
    )

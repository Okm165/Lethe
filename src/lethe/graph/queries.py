"""Graph reads and in-memory derivations.

Neo4j reads: ready_set, get_snapshot, get_children, get_all_nodes_map,
get_adjacency_map, get_all_edges.

In-memory derivations: extract_* (embedding matrices for signals),
detect_cycles, task_depth_weights, typed iterators.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, cast

import numpy as np

from lethe.graph.schema import (
    EMPTY_EMBEDDING,
    EMPTY_EMBEDDING_2D,
    Edge,
    EdgeProps,
    EdgeType,
    EvidenceNode,
    GraphSnapshot,
    NodeId,
    NodeLabel,
    NodeType,
    ShortId,
    TaskNode,
)
from lethe.graph.store import record_to_node

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from lethe.graph.store import Tx


# ---------------------------------------------------------------------------
# Typed iterators — eliminate isinstance dispatch at call sites
# ---------------------------------------------------------------------------


def _iter_by_type[N: NodeType](
    all_nodes: dict[NodeId, NodeType],
    node_cls: type[N],
) -> Iterator[N]:
    """Yield all nodes of a specific type from a heterogeneous node map."""
    for n in all_nodes.values():
        if isinstance(n, node_cls):
            yield n


def iter_tasks(all_nodes: dict[NodeId, NodeType]) -> Iterator[TaskNode]:
    """Yield all TaskNode instances."""
    return _iter_by_type(all_nodes, TaskNode)


def _iter_evidence(all_nodes: dict[NodeId, NodeType]) -> Iterator[EvidenceNode]:
    """Yield all EvidenceNode instances."""
    return _iter_by_type(all_nodes, EvidenceNode)


async def ready_set(tx: Tx) -> tuple[TaskNode, ...]:
    """Return tasks eligible for selection.

    A task is "ready" when:
    - status is PENDING or ACTIVE
    - all incoming DEPENDS_ON source nodes have status DONE
    - either has no children, OR at least 1 child is done/failed
      (enables partial composition while siblings still run)
    """
    result = await tx.run(
        """
        MATCH (t:Task)
        WHERE t.status IN ['pending', 'active']
        AND NOT EXISTS {
            MATCH (t)-[:DEPENDS_ON]->(dep:Task)
            WHERE NOT dep.status IN ['done', 'failed']
        }
        AND (
            NOT EXISTS { MATCH (:Task)-[:SUBTASK_OF]->(t) }
            OR EXISTS {
                MATCH (child:Task)-[:SUBTASK_OF]->(t)
                WHERE child.status IN ['done', 'failed']
            }
        )
        RETURN t
        ORDER BY t.created_at ASC
        """
    )

    tasks: list[TaskNode] = []
    async for record in result:
        node = record_to_node(dict(record["t"]), NodeLabel.TASK)
        tasks.append(node)
    return tuple(tasks)


async def get_snapshot(tx: Tx) -> GraphSnapshot:
    """Build an immutable graph snapshot for DIN validation.

    Includes Task and Evidence short_id→NodeId mappings so that
    SUPERSEDE and DEPENDS referencing short IDs are valid.
    """
    short_id_map: dict[ShortId, NodeId] = {}

    _LABEL_QUERIES: tuple[str, ...] = (
        "MATCH (t:Task) RETURN t.short_id AS sid, t.id AS nid",
        "MATCH (e:Evidence) WHERE e.short_id IS NOT NULL RETURN e.short_id AS sid, e.id AS nid",
    )
    for cypher in _LABEL_QUERIES:
        result = await tx.run(cypher)
        async for record in result:
            sid = ShortId(str(record["sid"]))
            nid = NodeId(str(record["nid"]))
            short_id_map[sid] = nid

    return GraphSnapshot(short_id_map=short_id_map)


async def get_children(
    tx: Tx,
    parent_id: NodeId,
) -> tuple[TaskNode, ...]:
    """Get all child tasks (SUBTASK_OF) for a parent."""
    result = await tx.run(
        "MATCH (child:Task)-[:SUBTASK_OF]->(parent:Task {id: $id}) RETURN child",
        id=str(parent_id),
    )

    children: list[TaskNode] = []
    async for record in result:
        node = record_to_node(dict(record["child"]), NodeLabel.TASK)
        children.append(node)
    return tuple(children)


# ---------------------------------------------------------------------------
# Phase 5+: full graph extraction for context + signals
# ---------------------------------------------------------------------------


async def get_all_nodes_map(
    tx: Tx,
) -> dict[NodeId, NodeType]:
    """Fetch all nodes from the graph, keyed by NodeId.

    Returns a dict mapping NodeId → NodeType for PPR expansion,
    signal input extraction, and context scoring.
    """
    nodes: dict[NodeId, NodeType] = {}
    for label in NodeLabel:
        result = await tx.run(f"MATCH (n:{label.value}) RETURN n")
        async for record in result:
            node = record_to_node(dict(record["n"]), label)
            nodes[node.id] = node
    return nodes


async def get_adjacency_map(
    tx: Tx,
) -> dict[NodeId, tuple[NodeId, ...]]:
    """Build adjacency list for PPR expansion.

    Bidirectional edges for PRODUCED and SUBTASK_OF (evidence can reach
    its parent task and siblings via task hub). Forward-only for other
    types. Self-loops and SIMILAR_TO excluded (SIMILAR_TO handled separately
    via NLI-weighted transition kernels in ``expand``).
    """
    result = await tx.run(
        "MATCH (a:Node)-[r]->(b:Node) RETURN a.id AS src, b.id AS tgt, type(r) AS rtype"
    )
    adj: dict[NodeId, list[NodeId]] = {}
    async for record in result:
        src = NodeId(str(record["src"]))
        tgt = NodeId(str(record["tgt"]))
        rtype = str(record["rtype"])
        if rtype == EdgeType.SIMILAR_TO.value or src == tgt:
            continue
        adj.setdefault(src, []).append(tgt)
        if rtype in (EdgeType.SUBTASK_OF.value, EdgeType.PRODUCED.value):
            adj.setdefault(tgt, []).append(src)
    return {k: tuple(v) for k, v in adj.items()}


async def get_all_edges(tx: Tx) -> tuple[Edge, ...]:
    """Fetch all edges in a single Cypher query.

    Returns typed Edge objects with EdgeProps.
    """
    result = await tx.run(
        "MATCH (a:Node)-[r]->(b:Node) "
        "RETURN a.id AS src, b.id AS tgt, type(r) AS etype, properties(r) AS props"
    )
    edges: list[Edge] = []
    async for record in result:
        raw_props = cast("dict[str, object]", record["props"]) if record["props"] else {}
        edges.append(
            Edge(
                src=NodeId(str(record["src"])),
                tgt=NodeId(str(record["tgt"])),
                etype=EdgeType(str(record["etype"])),
                props=EdgeProps(
                    similarity=_float_prop(raw_props, "similarity"),
                    support=_float_prop(raw_props, "support"),
                    contradiction=_float_prop(raw_props, "contradiction"),
                    confidence=_float_prop(raw_props, "confidence"),
                    independence=_float_prop(raw_props, "independence"),
                    equivalence=_float_prop(raw_props, "equivalence"),
                ),
            )
        )
    return tuple(edges)


def _float_prop(props: dict[str, object], key: str) -> float:
    """Extract a [0,1] float from Neo4j relationship properties, clamped.

    Non-finite values (NaN, ±Inf) collapse to 0.0 to prevent
    downstream NaN propagation through PPR transition weights.
    """
    val = props.get(key, 0.0)
    f = float(val) if isinstance(val, (int, float)) else 0.0
    if not math.isfinite(f):
        return 0.0
    return max(0.0, min(1.0, f))


def extract_evidence_data(
    all_nodes: dict[NodeId, NodeType],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract evidence embeddings and strengths. Returns (embs [N×D], strengths [N]).

    Guards against mixed embedding dimensions (model change, partial
    failure rows) — mismatched dims are skipped with a warning instead
    of crashing np.stack.
    """
    embs: list[np.ndarray] = []
    strengths: list[float] = []
    expected_dim: int | None = None
    n_dim_skip = 0
    for ev in _iter_evidence(all_nodes):
        if ev.has_embedding and ev.is_active:
            dim = ev.embedding.shape[0]
            if expected_dim is None:
                expected_dim = dim
            if dim != expected_dim:
                n_dim_skip += 1
                continue
            embs.append(ev.embedding)
            strengths.append(ev.strength)
    if n_dim_skip > 0:
        log.warning(
            "EXTRACT_DIM_MISMATCH: %d evidence nodes skipped (dim≠%d)",
            n_dim_skip,
            expected_dim,
        )
    if not embs:
        return EMPTY_EMBEDDING_2D, EMPTY_EMBEDDING
    return np.stack(embs), np.array(strengths, dtype=np.float32)


def detect_cycles(
    edges: tuple[Edge, ...],
) -> tuple[NodeId, ...]:
    """Detect cycles in SUBTASK_OF / DEPENDS_ON edges via DFS.

    Returns the cycle path if found, empty tuple if DAG is acyclic.
    Called after apply_graph_ops to guard graph integrity.
    """
    adj: dict[NodeId, list[NodeId]] = {}
    nodes_in_graph: set[NodeId] = set()
    for edge in edges:
        if edge.etype in (EdgeType.SUBTASK_OF, EdgeType.DEPENDS_ON):
            adj.setdefault(edge.src, []).append(edge.tgt)
            nodes_in_graph.add(edge.src)
            nodes_in_graph.add(edge.tgt)

    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[NodeId, int] = {n: WHITE for n in nodes_in_graph}
    parent: dict[NodeId, NodeId | None] = {}

    def _dfs(u: NodeId) -> tuple[NodeId, ...]:
        color[u] = GRAY
        for v in adj.get(u, []):
            if color.get(v, WHITE) == GRAY:
                cycle = [v, u]
                cur: NodeId = u
                while cur != v:
                    prev = parent.get(cur)
                    if prev is None:
                        break
                    cur = prev
                    cycle.append(cur)
                return tuple(reversed(cycle))
            if color.get(v, WHITE) == WHITE:
                parent[v] = u
                result = _dfs(v)
                if result:
                    return result
        color[u] = BLACK
        return ()

    for node in nodes_in_graph:
        if color[node] == WHITE:
            result = _dfs(node)
            if result:
                return result
    return ()


def task_depth_weights(
    all_nodes: dict[NodeId, NodeType],
    root_id: NodeId,
    edges: tuple[Edge, ...],
) -> dict[NodeId, float]:
    """Compute continuous depth weight for each task via BFS from root.

    Returns 1/(1+depth) for each task — tasks closer to root get
    higher weight (more downstream dependents, structurally critical).
    Pure graph algebra: no boolean flags, no magic constants.
    """
    children_of: dict[NodeId, list[NodeId]] = {}
    for edge in edges:
        if edge.etype in (EdgeType.SUBTASK_OF, EdgeType.DEPENDS_ON):
            children_of.setdefault(edge.tgt, []).append(edge.src)

    task_ids = {t.id for t in iter_tasks(all_nodes)}
    depths: dict[NodeId, int] = {root_id: 0}
    frontier = [root_id]
    while frontier:
        nxt: list[NodeId] = []
        for nid in frontier:
            for child in children_of.get(nid, ()):
                if child in task_ids and child not in depths:
                    depths[child] = depths[nid] + 1
                    nxt.append(child)
        frontier = nxt

    weights = {nid: 1.0 / (1.0 + d) for nid, d in depths.items()}
    n_orphans = len(task_ids - set(depths))
    if n_orphans > 0:
        log.warning(
            "DEPTH_ORPHANS: %d/%d tasks unreachable from root "
            "— will get near-zero selection weight",
            n_orphans,
            len(task_ids),
        )
    return weights

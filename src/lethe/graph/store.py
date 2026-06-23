"""Transactional CRUD for the Neo4j graph substrate.

Only module that writes to Neo4j (P6). One ACID transaction per iteration.
Enforces node immutability (P5): update_node rejects writes to terminal nodes.

Primary writer called from ``loop/iterate.py`` and ``loop/apply_ops.py``.
Node/edge types from ``graph/schema.py``.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol, cast, overload

import numpy as np
from neo4j import (  # noqa: TCH002
    AsyncDriver,
    AsyncManagedTransaction,
    AsyncSession,
    AsyncTransaction,
)
from neo4j.exceptions import Neo4jError

from lethe.graph.schema import (
    EMPTY_EMBEDDING,
    TERMINAL_STATUSES,
    Edge,
    EdgeProps,
    EvidenceNode,
    NodeId,
    NodeLabel,
    NodePatch,
    NodeType,
    ShortId,
    ShortIdPrefix,
    TaskNode,
    TaskStatus,
    is_empty_embedding,
)

log = logging.getLogger(__name__)

Tx = AsyncManagedTransaction | AsyncTransaction

Neo4jProps = dict[str, object]
"""Neo4j node/edge property dict — values are primitives, lists, or None."""

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


class _Driver(Protocol):
    """Typed subset of neo4j AsyncDriver for session creation.

    Upstream stub declares ``session(**config: Unknown)`` — this
    Protocol narrows the no-arg call to a known return type.
    """

    def session(self) -> AsyncSession: ...


class ImmutableNodeError(Exception):
    """Raised when attempting to mutate a terminal node (P5)."""


class NodeNotFoundError(Exception):
    """Raised when a node reference resolves to nothing in Neo4j."""


class GraphStore:
    """Neo4j graph substrate with ACID transaction lifecycle.

    Provides create/read/update for 2 node types and 5 edge types.
    """

    def __init__(self, driver: AsyncDriver) -> None:
        self._driver: _Driver = cast("_Driver", driver)

    def _session(self) -> AsyncSession:
        """Open a neo4j session."""
        return self._driver.session()

    async def initialize(self) -> None:
        """Create constraints and indexes if they don't exist."""
        async with self._session() as session:
            await session.run(
                "CREATE CONSTRAINT node_id_unique IF NOT EXISTS "
                "FOR (n:Node) REQUIRE n.id IS UNIQUE"
            )
            for label in NodeLabel:
                await session.run(
                    f"CREATE CONSTRAINT {label.value.lower()}_id IF NOT EXISTS "
                    f"FOR (n:{label.value}) REQUIRE n.id IS UNIQUE"
                )
            await session.run("CREATE INDEX task_status IF NOT EXISTS FOR (n:Task) ON (n.status)")
            await session.run(
                "CREATE INDEX evidence_short_id IF NOT EXISTS FOR (n:Evidence) ON (n.short_id)"
            )

    def next_short_id(self, prefix: ShortIdPrefix) -> ShortId:
        """Generate hex short IDs: t-a3f1, e-7c0b, etc."""
        hex4 = uuid.uuid4().hex[:4]
        return ShortId(f"{prefix.value}-{hex4}")

    @staticmethod
    def generate_node_id() -> NodeId:
        """Generate a UUID-based globally unique node identifier."""
        return NodeId(str(uuid.uuid4()))

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[AsyncTransaction]:
        """Yield a read-write transaction.

        This is the only way iterate.py and main.py should access
        transactions, avoiding private _driver access and neo4j
        stub typing issues. Handles pre-rolled-back transactions
        gracefully (e.g. from cycle detection).
        """
        async with self._session() as session:
            tx = await session.begin_transaction()
            try:
                yield tx
            except BaseException:
                if not tx.closed():
                    await tx.rollback()
                raise
            else:
                if not tx.closed():
                    await tx.commit()

    # ------------------------------------------------------------------
    # Node CRUD
    # ------------------------------------------------------------------

    async def create_node(
        self,
        tx: Tx,
        node: NodeType,
    ) -> None:
        """Create a node in Neo4j. Embedding stored as list[float]."""
        label = node.label.value
        props = _node_to_props(node)
        await tx.run(
            f"CREATE (n:{label} $props) SET n:Node",
            props=props,
        )

    async def update_node(
        self,
        tx: Tx,
        node_id: NodeId,
        updates: NodePatch,
    ) -> None:
        """Update node properties via typed patch.

        Rejects writes to terminal nodes (P5).
        """
        status_result = await tx.run(
            "MATCH (n:Node {id: $id}) RETURN n.status AS status",
            id=str(node_id),
        )
        record = await status_result.single()
        if record is None:
            raise NodeNotFoundError(f"Node {node_id} not found — graph state inconsistent")

        current_status = record["status"]
        if current_status and TaskStatus(current_status) in TERMINAL_STATUSES:
            raise ImmutableNodeError(
                f"Cannot update terminal node {node_id} (status={current_status})"
            )

        props: Neo4jProps = {k: _serialize_prop(v) for k, v in updates.to_props().items()}
        await tx.run(
            "MATCH (n:Node {id: $id}) SET n += $props",
            id=str(node_id),
            props=props,
        )

    async def get_node(
        self,
        tx: Tx,
        node_id: NodeId,
        label: NodeLabel,
    ) -> NodeType | None:
        """Read a single node by ID and label."""
        result = await tx.run(
            f"MATCH (n:{label.value} {{id: $id}}) RETURN n",
            id=str(node_id),
        )
        record = await result.single()
        if record is None:
            return None
        return record_to_node(dict(record["n"]), label)

    # ------------------------------------------------------------------
    # Edge CRUD
    # ------------------------------------------------------------------

    async def create_edge(
        self,
        tx: Tx,
        edge: Edge,
    ) -> None:
        """Create a typed edge between two nodes.

        Raises ``ValueError`` if either endpoint node is missing (MATCH yields
        zero rows). Callers create edges within the same transaction as their
        nodes, so a missing endpoint indicates a logic bug.
        """
        props = _edge_props_to_dict(edge.props)
        result = await tx.run(
            f"MATCH (a:Node {{id: $src}}), (b:Node {{id: $tgt}}) "
            f"MERGE (a)-[r:{edge.etype.value}]->(b) SET r += $props "
            "RETURN a.id AS src_found",
            src=str(edge.src),
            tgt=str(edge.tgt),
            props=props,
        )
        record = await result.single()
        if record is None:
            raise ValueError(
                f"EDGE_MISS: {edge.etype.value} {str(edge.src)[:12]}→{str(edge.tgt)[:12]}"
                " — endpoint node missing"
            )

    async def clear_session(self) -> None:
        """Wipe all graph data and session state for a fresh start.

        Retries on transient Neo4j errors (e.g. deadlock during concurrent access).
        """
        for attempt in range(3):
            try:
                async with self._session() as session:
                    await session.run("MATCH (n) DETACH DELETE n")
                return
            except Neo4jError as exc:
                if attempt == 2:
                    raise
                log.warning(
                    "NEO4J_CLEAR_RETRY: attempt=%d/3 err=%s(%s)",
                    attempt + 1,
                    type(exc).__name__,
                    str(exc)[:200],
                )
                await asyncio.sleep(0.5 * (attempt + 1))


# ---------------------------------------------------------------------------
# Typed getters for Neo4j record dicts (Neo4jProps)
# ---------------------------------------------------------------------------


def _f(d: Neo4jProps, key: str, default: float = 0.0) -> float:
    """Extract float from Neo4j record dict."""
    v = d.get(key, default)
    return float(v) if isinstance(v, (int, float)) else default


def _s(d: Neo4jProps, key: str, default: str = "") -> str:
    """Extract str from Neo4j record dict."""
    v = d.get(key, default)
    return str(v) if v is not None else default


def _b(d: Neo4jProps, key: str, *, default: bool = False) -> bool:
    """Extract bool from Neo4j record dict."""
    v = d.get(key, default)
    return bool(v)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _asdict_typed(obj: NodeType | EdgeProps) -> Neo4jProps:
    """Typed wrapper around dataclasses.asdict.

    asdict returns dict[str, Any] — cast at this single boundary so
    callers get proper type narrowing via isinstance.
    """
    return cast("Neo4jProps", asdict(obj))


def _node_to_props(node: NodeType) -> Neo4jProps:
    """Convert a node dataclass to a Neo4j-compatible property dict."""
    props: Neo4jProps = {}
    for k, v in _asdict_typed(node).items():
        props[k] = _serialize_prop(v)
    return props


def _serialize_prop(v: object) -> object:
    """Convert a single dataclass field value to Neo4j-compatible type."""
    if isinstance(v, np.ndarray):
        emb = np.array(v, dtype=np.float32)
        return [] if is_empty_embedding(emb) else emb.tolist()
    if isinstance(v, Enum):
        return v.value
    return v


def _edge_props_to_dict(props: EdgeProps) -> Neo4jProps:
    raw = _asdict_typed(props)
    return {k: v for k, v in raw.items() if v != EdgeProps.__dataclass_fields__[k].default}


Embedding = np.ndarray[tuple[int], np.dtype[np.float32]]
"""1-D float32 embedding vector."""


def _extract_emb(props: Neo4jProps, key: str) -> Embedding:
    """Extract a float32 embedding array from Neo4j record props."""
    raw = props.get(key)
    if isinstance(raw, np.ndarray):
        return np.array(raw, dtype=np.float32)
    if isinstance(raw, list) and raw:
        return np.array(raw, dtype=np.float32)
    return EMPTY_EMBEDDING


@overload
def record_to_node(props: Neo4jProps, label: Literal[NodeLabel.TASK]) -> TaskNode: ...
@overload
def record_to_node(props: Neo4jProps, label: NodeLabel) -> NodeType: ...
def record_to_node(props: Neo4jProps, label: NodeLabel) -> NodeType:
    """Reconstruct a node dataclass from Neo4j record properties."""
    node_id = NodeId(str(props["id"]))
    emb_arr = _extract_emb(props, "embedding")

    if label == NodeLabel.TASK:
        r_arr = _extract_emb(props, "result_embedding")
        return TaskNode(
            id=node_id,
            short_id=ShortId(_s(props, "short_id")),
            description=_s(props, "description"),
            embed_text=_s(props, "embed_text"),
            status=TaskStatus(_s(props, "status", TaskStatus.PENDING.value)),
            result_summary=_s(props, "result_summary"),
            prepared_prompt=_s(props, "prepared_prompt"),
            antifocus=_s(props, "antifocus"),
            embedding=emb_arr,
            result_embedding=r_arr,
            created_at=_f(props, "created_at"),
        )
    return EvidenceNode(
        id=node_id,
        content=_s(props, "content"),
        embed_text=_s(props, "embed_text"),
        strength=_f(props, "strength", 0.5),
        source_description=_s(props, "source_description"),
        short_id=ShortId(_s(props, "short_id")),
        embedding=emb_arr,
        superseded=_b(props, "superseded"),
    )

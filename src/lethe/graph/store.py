"""Transactional CRUD for the Neo4j graph substrate.

Only module that writes to Neo4j (P6). One ACID transaction per iteration.
Enforces node immutability (P5): update_node rejects writes to terminal nodes.

Primary writer called from ``loop/iterate.py`` and ``loop/apply_ops.py``.
Node/edge types from ``graph/schema.py``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from enum import Enum
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast, overload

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

Neo4jProps = dict[str, Any]
"""Neo4j node/edge property dict — values are dynamically typed."""

_SHORT_ID_RETRY_ATTEMPTS: Final[int] = 10
"""Collision retries before falling back to 6-hex ID."""

_SHORT_ID_HEX_LEN: Final[int] = 4
"""Hex chars in standard short IDs (e.g. t-a3f1)."""

_SHORT_ID_FALLBACK_HEX_LEN: Final[int] = 6
"""Hex chars in fallback IDs after exhausting retries."""

_SESSION_RETENTION_DAYS: Final[int] = int(os.environ.get("LETHE_SESSION_RETENTION_DAYS", "7"))
"""Days to retain session data. Sessions older than this are pruned on startup."""

_RESET_MAX_ATTEMPTS: Final[int] = 3
"""Neo4j retry attempts for reset_tasks."""

_RESET_BACKOFF_S: Final[float] = 0.5
"""Base backoff between reset_tasks retries (multiplied by attempt)."""

_LOG_ID_TRUNC: Final[int] = 12
"""Characters shown for node IDs in log messages."""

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

    def __init__(self, driver: AsyncDriver, session_id: str = "") -> None:
        self._driver: _Driver = cast("_Driver", driver)
        self._used_short_ids: set[str] = set()
        self._session_id = session_id

    async def initialize(self) -> None:
        """Create constraints and indexes if they don't exist."""
        async with self._driver.session() as session:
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
                "CREATE INDEX node_session_id IF NOT EXISTS FOR (n:Node) ON (n.session_id)"
            )
            await session.run("DROP CONSTRAINT task_short_id_unique IF EXISTS")
            await session.run("DROP CONSTRAINT evidence_short_id_unique IF EXISTS")
            await session.run(
                "CREATE CONSTRAINT task_short_id_unique IF NOT EXISTS "
                "FOR (n:Task) REQUIRE (n.session_id, n.short_id) IS UNIQUE"
            )
            await session.run(
                "CREATE CONSTRAINT evidence_short_id_unique IF NOT EXISTS "
                "FOR (n:Evidence) REQUIRE (n.session_id, n.short_id) IS UNIQUE"
            )
            if self._session_id:
                result = await session.run(
                    "MATCH (n:Node) WHERE n.short_id IS NOT NULL "
                    "AND n.session_id = $sid RETURN n.short_id AS sid",
                    sid=self._session_id,
                )
            else:
                result = await session.run(
                    "MATCH (n:Node) WHERE n.short_id IS NOT NULL RETURN n.short_id AS sid"
                )
            records = await result.data()
            for rec in records:
                self._used_short_ids.add(rec["sid"])
            if records:
                log.info("SHORT_ID_HYDRATE: loaded %d existing short IDs", len(records))
            await self._cleanup_old_sessions(session)

    async def _cleanup_old_sessions(self, session: AsyncSession) -> None:
        """Remove nodes and edges from sessions older than retention period.

        Runs in batches to avoid long-running transactions. Only affects
        sessions with a non-empty session_id and a created_at timestamp.
        Skips the current session to prevent deleting active work.
        """
        if _SESSION_RETENTION_DAYS <= 0:
            return
        cutoff = time.time() - (_SESSION_RETENTION_DAYS * 86_400)
        result = await session.run(
            "MATCH (n:Node) "
            "WHERE n.session_id IS NOT NULL AND n.session_id <> '' "
            "AND n.session_id <> $current_session "
            "AND n.created_at IS NOT NULL AND n.created_at < $cutoff "
            "WITH n LIMIT 5000 "
            "DETACH DELETE n "
            "RETURN count(*) AS deleted",
            cutoff=cutoff,
            current_session=self._session_id,
        )
        record = await result.single()
        deleted = record["deleted"] if record else 0
        if deleted > 0:
            log.info(
                "SESSION_CLEANUP: deleted %d nodes older than %d days",
                deleted,
                _SESSION_RETENTION_DAYS,
            )
            while deleted >= 5000:
                result = await session.run(
                    "MATCH (n:Node) "
                    "WHERE n.session_id IS NOT NULL AND n.session_id <> '' "
                    "AND n.session_id <> $current_session "
                    "AND n.created_at IS NOT NULL AND n.created_at < $cutoff "
                    "WITH n LIMIT 5000 "
                    "DETACH DELETE n "
                    "RETURN count(*) AS deleted",
                    cutoff=cutoff,
                    current_session=self._session_id,
                )
                record = await result.single()
                deleted = record["deleted"] if record else 0
                if deleted > 0:
                    log.info("SESSION_CLEANUP: batch deleted %d more nodes", deleted)

    def next_short_id(self, prefix: ShortIdPrefix) -> ShortId:
        """Generate hex short IDs with collision retry: t-a3f1, e-7c0b, etc."""
        used = self._used_short_ids
        for _ in range(_SHORT_ID_RETRY_ATTEMPTS):
            hex_str = uuid.uuid4().hex[:_SHORT_ID_HEX_LEN]
            sid = f"{prefix.value}-{hex_str}"
            if sid not in used:
                used.add(sid)
                return ShortId(sid)
        for _ in range(_SHORT_ID_RETRY_ATTEMPTS):
            hex_str = uuid.uuid4().hex[:_SHORT_ID_FALLBACK_HEX_LEN]
            sid = f"{prefix.value}-{hex_str}"
            if sid not in used:
                used.add(sid)
                return ShortId(sid)
        sid = f"{prefix.value}-{uuid.uuid4().hex[:_SHORT_ID_FALLBACK_HEX_LEN]}"
        used.add(sid)
        return ShortId(sid)

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[AsyncTransaction]:
        """Yield a read-write transaction.

        This is the only way iterate.py and main.py should access
        transactions, avoiding private _driver access and neo4j
        stub typing issues. Handles pre-rolled-back transactions
        gracefully (e.g. from cycle detection).
        """
        async with self._driver.session() as session:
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
        if self._session_id:
            props["session_id"] = self._session_id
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
            "MATCH (n:Node {id: $id}) RETURN n.status AS status, labels(n) AS labels",
            id=str(node_id),
        )
        record = await status_result.single()
        if record is None:
            raise NodeNotFoundError(f"Node {node_id} not found — graph state inconsistent")

        current_status = record["status"]
        is_task = "Task" in record["labels"]
        if is_task:
            if not current_status:
                parsed = TaskStatus.PENDING
            else:
                try:
                    parsed = TaskStatus(current_status)
                except ValueError:
                    log.warning(
                        "CORRUPT_STATUS: node=%s status=%r — treating as PENDING",
                        node_id,
                        current_status,
                    )
                    parsed = TaskStatus.PENDING
            if parsed in TERMINAL_STATUSES:
                raise ImmutableNodeError(
                    f"Cannot update terminal node {node_id} (status={current_status})"
                )

        props: Neo4jProps = {k: _serialize_prop(v) for k, v in updates.to_props().items()}
        await tx.run(
            "MATCH (n:Node {id: $id}) SET n += $props",
            id=str(node_id),
            props=props,
        )

    async def persist_final_answer(
        self,
        tx: Tx,
        root_id: NodeId,
        answer: str,
    ) -> None:
        """Write the assembled final answer to the root task node.

        Bypasses terminal-immutability (P5) because the answer is produced
        *after* the agent loop closes the task.  Only ``result_summary`` is
        touched — no status change, no embedding overwrite.
        """
        await tx.run(
            "MATCH (n:Task {id: $id}) SET n.result_summary = $answer",
            id=str(root_id),
            answer=answer,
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
    ) -> bool:
        """Create a typed edge between two nodes.

        Returns True on success, False if either endpoint is missing.
        Logs a warning instead of crashing — a single missing edge should
        not abort the entire research session.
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
            src_check = await tx.run("MATCH (n:Node {id: $id}) RETURN n.id", id=str(edge.src))
            tgt_check = await tx.run("MATCH (n:Node {id: $id}) RETURN n.id", id=str(edge.tgt))
            has_src = await src_check.single() is not None
            has_tgt = await tgt_check.single() is not None
            missing: list[str] = []
            if not has_src:
                missing.append(f"src={str(edge.src)[:_LOG_ID_TRUNC]}")
            if not has_tgt:
                missing.append(f"tgt={str(edge.tgt)[:_LOG_ID_TRUNC]}")
            log.warning(
                "EDGE_MISS: %s %s→%s — missing: %s (edge skipped)",
                edge.etype.value,
                str(edge.src)[:_LOG_ID_TRUNC],
                str(edge.tgt)[:_LOG_ID_TRUNC],
                ", ".join(missing) or "neither endpoint confirmed missing (race condition?)",
            )
            return False
        return True

    async def reset_tasks(self) -> int:
        """Clear task nodes and their edges, preserving evidence.

        When session_id is set, only deletes tasks for that session.
        Evidence nodes and SIMILAR_TO edges survive across sessions,
        building cumulative knowledge within a session.

        Returns the number of task nodes deleted.
        """
        if self._session_id:
            count_q = "MATCH (t:Task {session_id: $sid}) RETURN count(t) AS cnt"
            delete_q = "MATCH (t:Task {session_id: $sid}) DETACH DELETE t"
            params: dict[str, object] = {"sid": self._session_id}
        else:
            count_q = "MATCH (t:Task) RETURN count(t) AS cnt"
            delete_q = "MATCH (t:Task) DETACH DELETE t"
            params = {}

        for attempt in range(_RESET_MAX_ATTEMPTS):
            try:
                async with self._driver.session() as session:
                    count_result = await session.run(count_q, params)
                    count_record = await count_result.single()
                    deleted = int(count_record["cnt"]) if count_record else 0
                    if deleted > 0:
                        await session.run(delete_q, params)

                task_prefixes = {sid for sid in self._used_short_ids if sid.startswith("t-")}
                self._used_short_ids -= task_prefixes

                if deleted > 0:
                    log.info(
                        "RESET_TASKS: deleted %d task nodes%s, evidence preserved",
                        deleted,
                        f" (session={self._session_id})" if self._session_id else "",
                    )
                return deleted
            except Neo4jError as exc:
                if attempt == _RESET_MAX_ATTEMPTS - 1:
                    raise
                log.warning(
                    "NEO4J_RESET_RETRY: attempt=%d/%d err=%s(%s)",
                    attempt + 1,
                    _RESET_MAX_ATTEMPTS,
                    type(exc).__name__,
                    str(exc)[:200],
                )
                await asyncio.sleep(_RESET_BACKOFF_S * (attempt + 1))
        raise AssertionError("unreachable")

    async def reset_session(self, session_id: str | None = None) -> int:
        """Delete all nodes (tasks + evidence) for a session.

        If session_id is None, uses self._session_id.
        If both empty, deletes EVERYTHING (full graph wipe).

        Returns total nodes deleted.
        """
        sid = session_id or self._session_id
        if sid:
            count_q = "MATCH (n:Node {session_id: $sid}) RETURN count(n) AS cnt"
            delete_q = "MATCH (n:Node {session_id: $sid}) DETACH DELETE n"
            params: dict[str, object] = {"sid": sid}
        else:
            count_q = "MATCH (n) RETURN count(n) AS cnt"
            delete_q = "MATCH (n) DETACH DELETE n"
            params = {}

        for attempt in range(_RESET_MAX_ATTEMPTS):
            try:
                async with self._driver.session() as session:
                    count_result = await session.run(count_q, params)
                    count_record = await count_result.single()
                    deleted = int(count_record["cnt"]) if count_record else 0
                    if deleted > 0:
                        await session.run(delete_q, params)
                    self._used_short_ids.clear()
                    if deleted > 0:
                        log.info(
                            "RESET_SESSION: deleted %d nodes%s",
                            deleted,
                            f" (session={sid})" if sid else " (full wipe)",
                        )
                    return deleted
            except Neo4jError as exc:
                if attempt == _RESET_MAX_ATTEMPTS - 1:
                    raise
                log.warning(
                    "NEO4J_RESET_SESSION_RETRY: attempt=%d/%d err=%s(%s)",
                    attempt + 1,
                    _RESET_MAX_ATTEMPTS,
                    type(exc).__name__,
                    str(exc)[:200],
                )
                await asyncio.sleep(_RESET_BACKOFF_S * (attempt + 1))
        raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Typed getters for Neo4j record dicts (Neo4jProps)
# ---------------------------------------------------------------------------


def _f(d: Neo4jProps, key: str, default: float = 0.0) -> float:
    """Extract float from Neo4j record dict.

    Handles native numerics and string-encoded floats (e.g. timestamps
    round-tripped through JSON export). Non-parseable strings fall back
    to *default* with a warning.
    """
    v = d.get(key, default)
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            log.warning("FLOAT_PARSE: key=%s value=%r — using default %.2f", key, v, default)
            return default
    return default


def _s(d: Neo4jProps, key: str, default: str = "") -> str:
    """Extract str from Neo4j record dict."""
    v = d.get(key, default)
    return str(v) if v is not None else default


def _b(d: Neo4jProps, key: str, *, default: bool = False) -> bool:
    """Extract bool from Neo4j record dict.

    Strict: only native ``bool`` and ``int`` (0/1) are truthy.
    String ``"false"`` is NOT truthy (unlike ``bool("false")``).
    """
    v = d.get(key, default)
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v != 0
    return default


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _asdict_typed(obj: NodeType | EdgeProps) -> Neo4jProps:
    """Typed wrapper around dataclasses.asdict."""
    return asdict(obj)


def _node_to_props(node: NodeType) -> Neo4jProps:
    """Convert a node dataclass to a Neo4j-compatible property dict."""
    props: Neo4jProps = {k: _serialize_prop(v) for k, v in _asdict_typed(node).items()}
    if not is_empty_embedding(node.embedding) and props.get("embedding") == []:
        log.warning(
            "EMB_CORRUPT_NODE: sid=%s id=%s — non-finite embedding persisted as empty",
            node.short_id,
            node.id,
        )
    return props


def _serialize_prop(v: object) -> object:
    """Convert a single dataclass field value to Neo4j-compatible type."""
    if isinstance(v, np.ndarray):
        emb = np.array(v, dtype=np.float32)
        if not is_empty_embedding(emb) and not np.all(np.isfinite(emb)):
            log.warning(
                "EMB_NON_FINITE_WRITE: dim=%d nan=%d inf=%d — persisting empty",
                emb.shape[0],
                int(np.isnan(emb).sum()),
                int(np.isinf(emb).sum()),
            )
            return []
        return [] if is_empty_embedding(emb) else emb.tolist()
    if isinstance(v, list):
        if v and isinstance(v[0], (int, float)):
            num_list = cast("list[float]", v)
            arr = np.asarray(num_list, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                log.warning(
                    "LIST_NON_FINITE_WRITE: len=%d nan=%d inf=%d — persisting empty",
                    len(num_list),
                    int(np.isnan(arr).sum()),
                    int(np.isinf(arr).sum()),
                )
                return []
            return num_list
        return cast("list[object]", v)
    if isinstance(v, Enum):
        return v.value
    return v


def _edge_props_to_dict(props: EdgeProps) -> Neo4jProps:
    """Serialize all EdgeProps fields — including zeros.

    Prior implementation filtered fields equal to their default (0.0),
    which prevented clearing stale values via ``SET r += $props`` MERGE.
    """
    return _asdict_typed(props)


Embedding = np.ndarray[tuple[int], np.dtype[np.float32]]
"""1-D float32 embedding vector."""


def _extract_emb(props: Neo4jProps, key: str) -> Embedding:
    """Extract a float32 embedding array from Neo4j record props.

    Non-finite values (NaN, Inf) are replaced with zero vectors to prevent
    downstream algebra corruption from persisted bad data.
    """
    raw = props.get(key)
    if isinstance(raw, np.ndarray) or (isinstance(raw, list) and raw):
        arr = np.array(raw, dtype=np.float32).ravel()
    else:
        return EMPTY_EMBEDDING
    if arr.ndim != 1 or arr.shape[0] == 0:
        log.warning("EMB_BAD_SHAPE: key=%s shape=%s — replacing with empty", key, arr.shape)
        return EMPTY_EMBEDDING
    if not np.all(np.isfinite(arr)):
        log.warning("EMB_NON_FINITE: key=%s dim=%d — replacing with empty", key, arr.shape[0])
        return EMPTY_EMBEDDING
    return arr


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
        raw_status = _s(props, "status", TaskStatus.PENDING.value)
        try:
            status = TaskStatus(raw_status)
        except ValueError:
            log.warning(
                "CORRUPT_STATUS: node=%s raw='%s' — defaulting to PENDING",
                node_id,
                raw_status,
            )
            status = TaskStatus.PENDING
        return TaskNode(
            id=node_id,
            short_id=ShortId(_s(props, "short_id")),
            description=_s(props, "description"),
            embed_text=_s(props, "embed_text"),
            status=status,
            result_summary=_s(props, "result_summary"),
            prepared_prompt=_s(props, "prepared_prompt"),
            antifocus=_s(props, "antifocus"),
            embedding=emb_arr,
            result_embedding=r_arr,
            created_at=_f(props, "created_at"),
            session_id=_s(props, "session_id"),
        )
    raw_strength = _f(props, "strength", 0.5)
    clamped_strength = max(0.0, min(1.0, raw_strength))
    raw_base = _f(props, "base_strength", 0.0)
    resolved_base = max(0.0, min(1.0, raw_base)) if raw_base > 0 else clamped_strength
    return EvidenceNode(
        id=node_id,
        content=_s(props, "content"),
        embed_text=_s(props, "embed_text"),
        strength=clamped_strength,
        base_strength=resolved_base,
        source_description=_s(props, "source_description"),
        short_id=ShortId(_s(props, "short_id")),
        embedding=emb_arr,
        superseded=_b(props, "superseded"),
        session_id=_s(props, "session_id"),
    )

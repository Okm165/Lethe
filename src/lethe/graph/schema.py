"""Type vocabulary for the graph substrate.

Defines 2 node types (Task, Evidence), 5 edge types, and all
cross-package contract types. Canonical types consumed by every package;
no module may invent ad-hoc dicts where a named type exists here.

Every type is a frozen dataclass with slots=True. Invariants validated
in __post_init__. Collections use tuple (immutable) over list.

Relationships:
    TaskNode: PENDING→DONE/FAILED lifecycle, one per subtask.
    EvidenceNode: immutable content with embedding + strength.
    Edges: SUBTASK_OF, DEPENDS_ON, PRODUCED, SUPERSEDES, SIMILAR_TO.
    ShortIds: DIN-protocol identifiers bridging ``din/operations.py``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NewType

if TYPE_CHECKING:
    from collections.abc import Mapping

import numpy as np

# ---------------------------------------------------------------------------
# Strong ID types (prevent accidental mixing)
# ---------------------------------------------------------------------------

NodeId = NewType("NodeId", str)
"""UUID primary key for graph nodes."""

ShortId = NewType("ShortId", str)
"""Hex-truncated identifier like git short hashes: t-a3f1, e-7c0b, etc."""

EMPTY_NODE_ID: Final[NodeId] = NodeId("")

# Sentinels for "no embedding computed yet" — distinct from zero vectors
EMPTY_EMBEDDING: Final[np.ndarray] = np.empty(0, dtype=np.float32)
EMPTY_EMBEDDING_2D: Final[np.ndarray] = np.empty((0, 0), dtype=np.float32)

EMPTY_RELS: Final[MappingProxyType[NodeId, list[str]]] = MappingProxyType({})


def is_empty_embedding(emb: np.ndarray) -> bool:
    """Check if embedding is the empty sentinel or a zero vector."""
    return emb.shape == (0,) or float(np.linalg.norm(emb)) < 1e-8


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TaskStatus(Enum):
    """Lifecycle state of a task node in the reasoning graph."""

    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"


TERMINAL_STATUSES: Final[frozenset[TaskStatus]] = frozenset({TaskStatus.DONE, TaskStatus.FAILED})


class NodeLabel(Enum):
    """Neo4j label for each node kind in the reasoning graph."""

    TASK = "Task"
    EVIDENCE = "Evidence"


class EdgeType(Enum):
    """Relationship type between nodes in the reasoning graph."""

    SUBTASK_OF = "SUBTASK_OF"
    DEPENDS_ON = "DEPENDS_ON"
    PRODUCED = "PRODUCED"
    SUPERSEDES = "SUPERSEDES"
    SIMILAR_TO = "SIMILAR_TO"


class Verbosity(Enum):
    """Context inclusion level for budget-fitting during knapsack packing.

    VERBATIM: full content. GIST: first sentence.
    Knapsack tries VERBATIM first, falls back to GIST when a node
    exceeds the remaining token budget.
    """

    VERBATIM = "verbatim"
    GIST = "gist"


class ShortIdPrefix(Enum):
    """Lowercase prefix for hex short IDs: t-xxxx, e-xxxx, etc."""

    TASK = "t"
    EVIDENCE = "e"


# ---------------------------------------------------------------------------
# Edge property types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EdgeProps:
    """Typed edge properties for SIMILAR_TO edges."""

    similarity: float = 0.0

    def __post_init__(self) -> None:
        _validate_unit_float(self.similarity, "similarity")


@dataclass(frozen=True, slots=True)
class Edge:
    """Directed typed relationship between two nodes in the reasoning graph."""

    src: NodeId
    tgt: NodeId
    etype: EdgeType
    props: EdgeProps = field(default_factory=EdgeProps)

    def __post_init__(self) -> None:
        if not self.src:
            raise ValueError("Edge.src must not be empty")
        if not self.tgt:
            raise ValueError("Edge.tgt must not be empty")


# ---------------------------------------------------------------------------
# Orchestrator node types
# ---------------------------------------------------------------------------


def _default_embedding() -> np.ndarray:
    return EMPTY_EMBEDDING


@dataclass(frozen=True, slots=True)
class TaskNode:
    """A unit of work in the agent's DAG."""

    id: NodeId
    short_id: ShortId
    description: str
    embed_text: str = ""
    status: TaskStatus = TaskStatus.PENDING
    result_summary: str = ""
    prepared_prompt: str = ""
    antifocus: str = ""
    embedding: np.ndarray = field(default_factory=_default_embedding)
    result_embedding: np.ndarray = field(default_factory=_default_embedding)
    created_at: float = 0.0

    def __post_init__(self) -> None:
        _require_non_empty(self.description, "TaskNode.description")

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def has_embedding(self) -> bool:
        return not is_empty_embedding(self.embedding)

    @property
    def has_result_embedding(self) -> bool:
        return not is_empty_embedding(self.result_embedding)

    @property
    def is_done(self) -> bool:
        return self.status == TaskStatus.DONE

    @property
    def is_failed(self) -> bool:
        return self.status == TaskStatus.FAILED

    @property
    def display_result(self) -> str:
        """Best available textual result for composition."""
        return self.result_summary or self.description

    def selection_score(
        self,
        goal_alignment: float,
        *,
        depth_weight: float,
        times_selected: int = 0,
    ) -> float:
        """Selection priority: GA × depth_weight × 1/√(1+n) diminishing.

        depth_weight = 1/(1+depth) from BFS root distance. Tasks closer
        to root (more downstream dependents) get higher structural weight.
        Orphan tasks (not reachable from root) receive near-zero weight
        (~1e-4), strongly deprioritizing them in selection.
        """
        diminishing = 1.0 / math.sqrt(1.0 + times_selected)
        return goal_alignment * depth_weight * diminishing

    @property
    def label(self) -> NodeLabel:
        return NodeLabel.TASK

    @property
    def primary_text(self) -> str:
        return self.description

    def serialize_context(
        self,
        verbosity: Verbosity,
        rels: Mapping[NodeId, list[str]] = EMPTY_RELS,
    ) -> str:
        """Render this task as a DIN-Read line for the LLM prompt.

        VERBATIM includes PROMPT/ANTI sub-lines and full RESULT.
        GIST includes only the description and first-sentence RESULT.
        """
        status_tag = f" st={self.status.value}" if self.is_terminal else ""
        line = f'=TASK {self.short_id} "{self.description}"{status_tag}'
        if verbosity == Verbosity.VERBATIM and self.prepared_prompt:
            line += f'\n  >PROMPT "{self.prepared_prompt}"'
        if verbosity == Verbosity.VERBATIM and self.antifocus:
            line += f'\n  >ANTI "{self.antifocus}"'
        if self.result_summary:
            summary = gist(self.result_summary, verbosity)
            line += f'\n  >RESULT "{summary}"'
        if rels and self.id in rels:
            for rel_line in rels[self.id]:
                line += f"\n{rel_line}"
        return line


@dataclass(frozen=True, slots=True)
class EvidenceNode:
    """A finding or conclusion with a strength score. Full content, zero truncation."""

    id: NodeId
    content: str
    embed_text: str = ""
    strength: float = 0.5
    source_description: str = ""
    short_id: ShortId = ShortId("")
    embedding: np.ndarray = field(default_factory=_default_embedding)
    superseded: bool = False

    def __post_init__(self) -> None:
        _require_non_empty(self.content, "EvidenceNode.content")
        _validate_unit_float(self.strength, "strength")

    @property
    def is_active(self) -> bool:
        """True when not superseded — still contributing to reasoning."""
        return not self.superseded

    @property
    def has_embedding(self) -> bool:
        return not is_empty_embedding(self.embedding)

    @property
    def label(self) -> NodeLabel:
        return NodeLabel.EVIDENCE

    @property
    def primary_text(self) -> str:
        return self.content

    def serialize_context(
        self,
        verbosity: Verbosity,
        rels: Mapping[NodeId, list[str]] = EMPTY_RELS,
    ) -> str:
        """Render this evidence as a DIN-Read ``>EVI`` line for the LLM prompt."""
        content = gist(self.content, verbosity, max_chars=400)
        sup = " SUPERSEDED" if self.superseded else ""
        sid = f" {self.short_id}" if self.short_id else ""
        src = f' src="{self.source_description}"' if self.source_description else ""
        return f'  >EVI{sid}{src} "{content}"{sup}'


NodeType = TaskNode | EvidenceNode

# ---------------------------------------------------------------------------
# Graph state snapshots
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GraphSnapshot:
    """Immutable view for DIN validation. Created once per parse call."""

    short_id_map: dict[ShortId, NodeId]


# ---------------------------------------------------------------------------
# Typed node patches — replace dict[str, object] for store.update_node
# ---------------------------------------------------------------------------


def _sparse_patch_props(
    patch: TaskPatch | EvidencePatch,
) -> dict[str, object]:
    """Extract set (non-None) fields from a frozen patch dataclass."""
    return {f.name: v for f in fields(patch) if (v := getattr(patch, f.name)) is not None}


@dataclass(frozen=True, slots=True)
class TaskPatch:
    """Sparse typed update for TaskNode fields. Only set fields are written."""

    status: TaskStatus | None = None
    result_summary: str | None = None
    result_embedding: np.ndarray | None = None

    def to_props(self) -> dict[str, object]:
        """Convert set fields to store-compatible dict."""
        return _sparse_patch_props(self)

    @property
    def is_empty(self) -> bool:
        """True when no fields are set — applying this patch is a no-op."""
        return (
            self.status is None and self.result_summary is None and self.result_embedding is None
        )

    @classmethod
    def compose_full(
        cls,
        synthesis: str,
        parent_status: TaskStatus,
        result_embedding: np.ndarray,
    ) -> TaskPatch:
        """Build patch for FULL bottom-up composition."""
        return cls(
            result_summary=synthesis,
            status=parent_status,
            result_embedding=result_embedding,
        )


@dataclass(frozen=True, slots=True)
class EvidencePatch:
    """Sparse typed update for EvidenceNode."""

    superseded: bool | None = None

    def to_props(self) -> dict[str, object]:
        return _sparse_patch_props(self)


NodePatch = TaskPatch | EvidencePatch


# ---------------------------------------------------------------------------
# Context composition intermediates
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateNode:
    """A node considered for inclusion in the LLM context window."""

    node: NodeType
    pagerank_score: float

    def __post_init__(self) -> None:
        if self.pagerank_score < 0.0:
            raise ValueError("pagerank_score must be >= 0")

    _CHARS_PER_TOKEN: Final[int] = 3
    """Conservative chars-per-token ratio.

    Default tokenizers average ~4 chars/token for English prose, but
    scientific/technical text (microplastics, polyethylene, BERT) averages
    ~3. Using 3 prevents context overflow on dense content.
    """

    def estimated_tokens(self, verbosity: Verbosity = Verbosity.VERBATIM) -> int:
        """Estimated serialized token count at the given verbosity.

        Computes from actual serialized char estimate (content + DIN
        overhead) divided by _CHARS_PER_TOKEN. Must track serialize_context
        output closely — the knapsack budget depends on it.
        """
        content_chars = self._estimated_content_chars(verbosity)
        overhead_chars = self.serialization_overhead_chars()
        return max(5, (content_chars + overhead_chars) // self._CHARS_PER_TOKEN)

    def _estimated_content_chars(self, verbosity: Verbosity) -> int:
        """Chars of content that serialize_context will emit.

        For VERBATIM TaskNodes, includes prepared_prompt and antifocus
        sub-lines plus relationship lines — these are emitted by
        serialize_context and must be budgeted or knapsack overflows.
        """
        n = self.node
        if verbosity == Verbosity.GIST:
            if isinstance(n, EvidenceNode):
                return min(400, len(n.content))
            base = min(120, len(n.primary_text))
            if n.result_summary:
                base += min(120, len(n.result_summary))
            return base
        if isinstance(n, EvidenceNode):
            return len(n.primary_text)
        base = len(n.primary_text)
        if n.prepared_prompt:
            base += len(n.prepared_prompt) + 12
        if n.antifocus:
            base += len(n.antifocus) + 10
        if n.result_summary:
            base += len(n.result_summary)
        return base

    def serialization_overhead_chars(self) -> int:
        """Fixed chars from DIN markers, short_id, source, quotes."""
        n = self.node
        if isinstance(n, EvidenceNode):
            chars = 17 + (len(n.short_id) + 1 if n.short_id else 0)
            if n.source_description:
                chars += len(n.source_description) + 7
            return chars
        chars = 10 + (len(n.short_id) + 1 if n.short_id else 0)
        return chars


@dataclass(frozen=True, slots=True)
class Subgraph:
    """Output of knapsack packing — selected nodes with verbosity assignments."""

    nodes: tuple[tuple[CandidateNode, Verbosity], ...]


@dataclass(frozen=True, slots=True)
class PositionedSubgraph:
    """2-zone layout exploiting U-shape attention bias."""

    head: tuple[tuple[CandidateNode, Verbosity], ...]
    bulk: tuple[tuple[CandidateNode, Verbosity], ...]
    tail: tuple[tuple[CandidateNode, Verbosity], ...]

    def __len__(self) -> int:
        return len(self.head) + len(self.bulk) + len(self.tail)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_non_empty(value: str, owner: str) -> None:
    """Raise ValueError if a required text field is empty."""
    if not value:
        raise ValueError(f"{owner} must not be empty")


def _validate_unit_float(value: float, name: str) -> None:
    if not (0.0 <= value <= 1.0):
        msg = f"{name} must be in [0, 1], got {value}"
        raise ValueError(msg)


_SENTENCE_END_RE: Final = re.compile(r"[.!?]\s+")


def gist(text: str, verbosity: Verbosity, max_chars: int = 120) -> str:
    """Return full text for VERBATIM, first sentence for GIST."""
    if verbosity == Verbosity.VERBATIM:
        return text
    line = text.lstrip().split("\n", 1)[0]
    line = re.sub(r"^#{1,6}\s*", "", line)
    match = _SENTENCE_END_RE.search(line)
    if match and match.end() <= max_chars:
        return line[: match.end()].strip()
    return line[:max_chars].strip()

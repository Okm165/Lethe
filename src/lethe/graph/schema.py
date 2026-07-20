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

import re
import uuid
from dataclasses import dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NewType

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


def new_node_id() -> NodeId:
    """Generate a UUID-based globally unique node identifier."""
    return NodeId(str(uuid.uuid4()))


# Sentinels for "no embedding computed yet" — distinct from zero vectors
EMPTY_EMBEDDING: Final[np.ndarray] = np.empty(0, dtype=np.float32)
EMPTY_EMBEDDING_2D: Final[np.ndarray] = np.empty((0, 0), dtype=np.float32)

_EMPTY_RELS: Final[MappingProxyType[NodeId, list[str]]] = MappingProxyType({})


def is_empty_embedding(emb: np.ndarray) -> bool:
    """Check if embedding is the empty sentinel, zero vector, or non-finite."""
    if emb.shape == (0,):
        return True
    if not np.all(np.isfinite(emb)):
        return True
    return float(np.linalg.norm(emb)) < 1e-8


_CONTROL_RE: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE: Final = re.compile(r"[\u200b-\u200f\u2028-\u202f\ufeff\u2060\u180e]")


def din_escape(s: str) -> str:
    """Escape characters that would break DIN line-oriented quoted strings.

    Handles: backslash, double-quote, newline, tab, carriage return,
    null bytes, C0 control characters, and Unicode zero-width/separator chars.
    """
    s = _ZERO_WIDTH_RE.sub("", s)
    s = _CONTROL_RE.sub("", s)
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", " ")
        .replace("\r", "")
    )


CHARS_PER_TOKEN: Final[int] = 3
"""Conservative chars-per-token ratio for budget estimation.

Default tokenizers average ~4 chars/token for English prose, but
scientific/technical text averages ~3. Using 3 prevents context overflow.
"""


def estimate_tokens(text: str, floor: int = 1) -> int:
    """Estimate token count from character length."""
    return max(floor, len(text) // CHARS_PER_TOKEN)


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
    """Typed edge properties for SIMILAR_TO edges.

    Primary scores (support, contradiction, confidence) drive the PPR
    kernel: κ = c·h + (1−c)·sim·(1−contra). Independence gates the
    kernel. Equivalence (min entailment both directions) informs MIG
    redundancy: true paraphrases get full penalty, subsumptions don't.
    """

    similarity: float = 0.0
    support: float = 0.0
    contradiction: float = 0.0
    confidence: float = 0.0
    independence: float = 0.0
    equivalence: float = 0.0

    def __post_init__(self) -> None:
        _validate_unit_float(self.similarity, "similarity")
        _validate_unit_float(self.support, "support")
        _validate_unit_float(self.contradiction, "contradiction")
        _validate_unit_float(self.confidence, "confidence")
        _validate_unit_float(self.independence, "independence")
        _validate_unit_float(self.equivalence, "equivalence")


NLI_CONFIDENCE_FLOOR: Final[float] = 0.01
"""Confidence below which NLI scores are treated as noise/unenriched.
Shared across DIN serialization, graph sync, context coherence, and
assembly filtering to ensure consistent treatment of zero-confidence edges."""

NLI_SCORING_THRESHOLD: Final[float] = 0.1
"""Minimum confidence for NLI scores to influence scoring decisions.
Edges below this are treated as unenriched for coherence, PPR weighting,
and sync enrichment planning. Higher than NLI_CONFIDENCE_FLOOR to avoid
relying on borderline classifications."""

_CONTRA_BASELINE_FLOOR: Final[float] = 0.10
"""Minimum baseline at confidence=0."""

_CONTRA_BASELINE_SLOPE: Final[float] = 0.30
"""Linear slope: baseline grows by this amount per unit of confidence.
At conf=0.5: baseline=0.25; at conf=0.8: baseline=0.34; at conf=1.0:
baseline=0.40. Calibrated against 176K-evidence production data where
high-confidence edges (conf>0.5) have median contradiction=0.434 and
low-confidence edges have median contradiction=0.057. The flat 0.15
baseline falsely penalized 84% of high-conf edges."""


def deberta_contra_baseline(confidence: float = 0.0) -> float:
    """Confidence-adaptive contradiction baseline.

    DeBERTa's contradiction scores are strongly correlated with NLI
    confidence: semantically rich pairs (high confidence) naturally
    show higher contradiction due to detectable nuance differences,
    not genuine disputes. A flat baseline misclassifies most high-conf
    edges as contradictory.

    Returns ``_CONTRA_BASELINE_FLOOR + confidence × _CONTRA_BASELINE_SLOPE``,
    clamped to [0, 1].
    """
    return min(1.0, _CONTRA_BASELINE_FLOOR + confidence * _CONTRA_BASELINE_SLOPE)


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
    session_id: str = ""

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

    @property
    def label(self) -> NodeLabel:
        return NodeLabel.TASK

    @property
    def primary_text(self) -> str:
        return self.description

    def serialize_context(
        self,
        verbosity: Verbosity,
        rels: Mapping[NodeId, list[str]] = _EMPTY_RELS,
    ) -> str:
        """Render this task as a DIN-Read line for the LLM prompt.

        VERBATIM includes PROMPT/ANTI sub-lines and full RESULT.
        GIST includes only the description and first-sentence RESULT.
        """
        status_tag = f" st={self.status.value}" if self.is_terminal else ""
        line = f'=TASK {self.short_id} "{din_escape(self.description)}"{status_tag}'
        if self.prepared_prompt:
            prompt_text = gist(self.prepared_prompt, verbosity, max_chars=200)
            line += f'\n  >PROMPT "{din_escape(prompt_text)}"'
        if self.antifocus:
            anti_text = gist(self.antifocus, verbosity, max_chars=120)
            line += f'\n  >ANTI "{din_escape(anti_text)}"'
        if self.result_summary:
            summary = gist(self.result_summary, verbosity)
            line += f'\n  >RESULT "{din_escape(summary)}"'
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
    base_strength: float = 0.0
    source_description: str = ""
    short_id: ShortId = ShortId("")
    embedding: np.ndarray = field(default_factory=_default_embedding)
    superseded: bool = False
    session_id: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.content, "EvidenceNode.content")
        _validate_unit_float(self.strength, "strength")
        if self.base_strength == 0.0:
            object.__setattr__(self, "base_strength", self.strength)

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
        rels: Mapping[NodeId, list[str]] = _EMPTY_RELS,
    ) -> str:
        """Render this evidence as a DIN-Read ``>EVI`` line for the LLM prompt."""
        content = gist(self.content, verbosity, max_chars=800)
        sup = " SUPERSEDED" if self.superseded else ""
        sid = f" {self.short_id}" if self.short_id else ""
        src = f' src="{din_escape(self.source_description)}"' if self.source_description else ""
        line = f'  >EVI{sid}{src} "{din_escape(content)}"{sup}'
        if rels and self.id in rels:
            for rel_line in rels[self.id]:
                line += f"\n{rel_line}"
        return line


NodeType = TaskNode | EvidenceNode

# ---------------------------------------------------------------------------
# Graph state snapshots
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GraphSnapshot:
    """Immutable view for DIN validation. Created once per parse call."""

    short_id_map: Mapping[ShortId, NodeId]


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


@dataclass(frozen=True, slots=True)
class EvidencePatch:
    """Sparse typed update for EvidenceNode.

    ``superseded`` is ``Literal[True]`` only — evidence lifecycle is
    one-way (active → superseded). Set to ``True`` to mark superseded,
    leave as ``None`` for no-op (sparse patch convention).
    """

    superseded: Literal[True] | None = None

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

    def estimated_tokens(self, verbosity: Verbosity = Verbosity.VERBATIM, n_rels: int = 0) -> int:
        """Estimated serialized token count at the given verbosity.

        Derived from actual serialize_context output — no separate char
        model to keep in sync. Floor of 5 accounts for DIN protocol overhead.
        ``n_rels`` adds ~15 tokens per relationship line
        (e.g. ``  >SUPPORTS e-a3f1 [strong]``). An additional flat 30-token
        allowance covers the per-node NLI summary line
        (``  >NLI: 3 corroborating ...``) which is added during serialization
        but not measured at knapsack time.
        """
        _TOKENS_PER_REL = 15
        _NLI_SUMMARY_OVERHEAD = 30
        base = estimate_tokens(self.node.serialize_context(verbosity), floor=5)
        rel_overhead = n_rels * _TOKENS_PER_REL + (_NLI_SUMMARY_OVERHEAD if n_rels > 0 else 0)
        return base + rel_overhead


@dataclass(frozen=True, slots=True)
class Subgraph:
    """Output of knapsack packing — selected nodes with verbosity assignments."""

    nodes: tuple[tuple[CandidateNode, Verbosity], ...]
    node_scores: tuple[tuple[NodeId, float], ...] = ()


@dataclass(frozen=True, slots=True)
class PositionedSubgraph:
    """3-zone (head / bulk / tail) layout exploiting U-shape attention bias."""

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

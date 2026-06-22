"""Graph operation types and diagnostic types.

8 operation types representing parsed, validated graph mutations
from the LLM's JSON response. DINDiagnostic describes parse failures
with actionable suggestions for retry.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from lethe.graph.schema import ShortId  # noqa: TCH001

# ---------------------------------------------------------------------------
# DIN-Write operation types (8 JSON-mapped verbs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CreateOp:
    """``{"op": "create", ...}`` — new task node."""

    short_id: ShortId
    description: str
    embed_text: str = ""
    prompt: str = ""
    antifocus: str = ""
    depends: tuple[ShortId, ...] = ()

    def __post_init__(self) -> None:
        if not self.description:
            raise ValueError("CREATE requires a non-empty description")


@dataclass(frozen=True, slots=True)
class UpdateOp:
    """``{"op": "update", ...}`` — provide a result for a task.

    ``result_summary`` is the answer text. Providing it marks the task done.
    """

    short_id: ShortId
    result_summary: str = ""
    embed_text: str = ""

    @property
    def marks_done(self) -> bool:
        """True when result_summary has non-whitespace content."""
        return bool(self.result_summary.strip())


@dataclass(frozen=True, slots=True)
class EvidenceOp:
    """``{"op": "evidence", ...}`` — new finding.

    Strength is computed downstream from goal-alignment (embedding
    algebra), not set by the LLM.
    """

    task_short_id: ShortId
    content: str
    embed_text: str = ""

    def __post_init__(self) -> None:
        if not self.content:
            raise ValueError("EVIDENCE requires non-empty content")


@dataclass(frozen=True, slots=True)
class DeadEndOp:
    """``{"op": "dead_end", ...}`` — record failed approach."""

    task_short_id: ShortId
    description: str
    embed_text: str = ""

    def __post_init__(self) -> None:
        if not self.description:
            raise ValueError("DEADEND requires non-empty description")


@dataclass(frozen=True, slots=True)
class CallOp:
    """``{"op": "call", ...}`` — request tool execution."""

    task_short_id: ShortId
    tool_name: str
    params_json: str

    def __post_init__(self) -> None:
        if not self.tool_name:
            raise ValueError("CALL requires non-empty tool_name")


@dataclass(frozen=True, slots=True)
class ComposeOp:
    """``{"op": "compose", ...}`` — synthesize children into parent."""

    parent_short_id: ShortId
    synthesis: str
    embed_text: str = ""

    def __post_init__(self) -> None:
        if not self.synthesis:
            raise ValueError("COMPOSE requires non-empty synthesis")


@dataclass(frozen=True, slots=True)
class ContinueOp:
    """``{"op": "continue", ...}`` — signal that another iteration is needed."""

    note: str = ""


@dataclass(frozen=True, slots=True)
class SynthesizeOp:
    """``{"op": "synthesize", ...}`` — compress evidence chunks into one summary."""

    evidence_short_ids: tuple[ShortId, ...]
    summary: str
    embed_text: str = ""

    def __post_init__(self) -> None:
        if not self.summary:
            raise ValueError("SYNTHESIZE requires non-empty summary")
        if len(self.evidence_short_ids) < 2:
            raise ValueError("SYNTHESIZE requires at least 2 evidence IDs")


DINOperation = (
    CreateOp | UpdateOp | EvidenceOp | DeadEndOp | CallOp | ComposeOp | ContinueOp | SynthesizeOp
)

# ---------------------------------------------------------------------------
# Diagnostic types
# ---------------------------------------------------------------------------


class DiagnosticType(Enum):
    """Category of DIN parse failure used to select repair strategy."""

    BAD_SYNTAX = "bad_syntax"
    UNKNOWN_REF = "unknown_ref"
    VALIDATION = "validation"


@dataclass(frozen=True, slots=True)
class DINDiagnostic:
    """Parse error with actionable suggestion for the next iteration."""

    raw_text: str
    error_type: DiagnosticType
    suggestion: str

    def __post_init__(self) -> None:
        if not self.raw_text:
            raise ValueError("raw_text must not be empty")


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Output of DIN-Write parsing."""

    operations: tuple[DINOperation, ...]
    diagnostics: tuple[DINDiagnostic, ...]

    @property
    def is_clean(self) -> bool:
        """True when operations were produced and no errors remain."""
        return bool(self.operations) and not self.diagnostics

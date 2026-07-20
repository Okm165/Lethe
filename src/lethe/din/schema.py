"""Pydantic models for structured LLM response validation.

Strict JSON schema enforcement via discriminated union on ``op``.
Validation errors produce the Pydantic error spec — fed back to the
LLM on retry with the full schema so it can self-correct.

Canonical JSON types live here — imported by ``llm/client.py`` and other
modules that handle parsed JSON data.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

# -- Canonical JSON type hierarchy -----------------------------------------

_JsonLeaf = str | int | float | bool | None

JsonDict = dict[str, "JsonDict | list[JsonDict | _JsonLeaf] | _JsonLeaf"]
"""Recursive type for parsed JSON objects (dicts with string keys)."""

JsonScalar = str | int | float | bool | None
"""JSON-safe scalar type for tool parameters."""

JsonValue = JsonScalar | list[str]
"""JSON-safe value type for tool parameters — includes string arrays for multi-query."""


def parse_json_object(text: str) -> JsonDict | None:
    """Parse JSON text into a typed dict, returning None if not a JSON object.

    Single typed boundary for json.loads → Any. isinstance + strict mode
    produces dict[Unknown, Unknown]; cast is the correct mechanism here
    because json.loads always produces str-keyed dicts at the top level.
    """
    raw: Any = json.loads(text)
    if not isinstance(raw, dict):
        return None
    return cast("JsonDict", raw)


_ID_DESCRIPTION: Final = "Hex short ID (e.g. t-a3f1, e-7c0b)"
_ID_PATTERN: Final = r"^[te]-[0-9a-f]{4}$"
_TASK_ID_DESCRIPTION: Final = "Task hex short ID (e.g. t-a3f1)"
_TASK_ID_PATTERN: Final = r"^t-[0-9a-f]{4}$"
_EVIDENCE_ID_DESCRIPTION: Final = "Evidence hex short ID (e.g. e-7c0b)"
_EVIDENCE_ID_PATTERN: Final = r"^e-[0-9a-f]{4}$"


class _Frozen(BaseModel):
    """Immutable Pydantic base for all DIN schema operation models."""

    model_config = ConfigDict(frozen=True)


class CreateTask(_Frozen):
    """Create a new subtask in the reasoning graph."""

    op: Literal["create"] = "create"
    id: str = Field(description=_TASK_ID_DESCRIPTION, pattern=_TASK_ID_PATTERN)
    description: str = Field(min_length=1)
    embed_text: str = Field(
        min_length=1,
        description="Concise factual claim summarizing the content",
    )
    prompt: str = ""
    antifocus: str = ""
    depends: list[str] = Field(default_factory=list)


class UpdateTask(_Frozen):
    """Update a task's properties or provide its answer."""

    op: Literal["update"] = "update"
    id: str = Field(description=_TASK_ID_DESCRIPTION, pattern=_TASK_ID_PATTERN)
    result: str = Field(default="", description="Answer — non-empty result marks the task done")
    embed_text: str = Field(
        default="",
        description="Concise semantic label for the result",
    )


class AddEvidence(_Frozen):
    """Record a finding or piece of evidence for a task."""

    op: Literal["evidence"] = "evidence"
    task_id: str = Field(description=_TASK_ID_DESCRIPTION, pattern=_TASK_ID_PATTERN)
    content: str = Field(min_length=1)
    embed_text: str = Field(
        min_length=1,
        description="Concise semantic label for the finding",
    )


class CallTool(_Frozen):
    """Request a tool execution (e.g. web_search)."""

    op: Literal["call"] = "call"
    task_id: str = Field(description=_TASK_ID_DESCRIPTION, pattern=_TASK_ID_PATTERN)
    tool: str = Field(min_length=1)
    params: dict[str, JsonValue] = Field(default_factory=dict)


class Compose(_Frozen):
    """Synthesize subtask results into a parent task's answer."""

    op: Literal["compose"] = "compose"
    parent_id: str = Field(description=_TASK_ID_DESCRIPTION, pattern=_TASK_ID_PATTERN)
    synthesis: str = Field(min_length=1)
    embed_text: str = Field(
        default="",
        description="Concise semantic label for the synthesis",
    )


class MarkDeadEnd(_Frozen):
    """Abandon a failing approach."""

    op: Literal["dead_end"] = "dead_end"
    task_id: str = Field(description=_TASK_ID_DESCRIPTION, pattern=_TASK_ID_PATTERN)
    reason: str = Field(min_length=1)
    embed_text: str = Field(
        min_length=1,
        description="Concise semantic label for the obstacle",
    )


class Continue(_Frozen):
    """Carry a note forward to the next iteration (appears as =NOTE in context)."""

    op: Literal["continue"] = "continue"
    note: str = Field(
        default="",
        description="Text carried forward as =NOTE on next turn",
    )


class Synthesize(_Frozen):
    """Compress multiple evidence chunks into a single summary node."""

    op: Literal["synthesize"] = "synthesize"
    evidence_ids: list[Annotated[str, Field(pattern=_EVIDENCE_ID_PATTERN)]] = Field(
        min_length=2, description="Evidence short IDs to compress"
    )
    summary: str = Field(min_length=1)
    embed_text: str = Field(
        min_length=1,
        description="Concise semantic label for the synthesized content",
    )


Operation = Annotated[
    CreateTask
    | UpdateTask
    | AddEvidence
    | CallTool
    | Compose
    | MarkDeadEnd
    | Continue
    | Synthesize,
    Field(discriminator="op"),
]


class LLMResponseSchema(_Frozen):
    """Top-level schema the LLM must produce.

    Pydantic validation errors are serialized and sent back on retry
    alongside this schema so the LLM can self-correct.
    """

    operations: list[Operation] = Field(min_length=1)


def _redact_numeric_constraints(schema: JsonDict) -> JsonDict:
    """Strip min/max validation constraints from JSON schema for LLM context.

    Keeps structural information (types, properties, discriminators) but
    removes numeric thresholds that leak algebra-world values into text.
    Pydantic still validates the full schema server-side.
    """
    _STRIP = frozenset(("minLength", "maxLength", "minItems", "maxItems", "minimum", "maximum"))
    out: JsonDict = {}
    for k, v in schema.items():
        if k in _STRIP:
            continue
        if isinstance(v, dict):
            out[k] = _redact_numeric_constraints(v)
        elif isinstance(v, list):
            out[k] = [
                _redact_numeric_constraints(item) if isinstance(item, dict) else item for item in v
            ]
        else:
            out[k] = v
    return out


GUIDED_SCHEMA: Final = LLMResponseSchema.model_json_schema()
"""Full JSON schema for vLLM guided decoding (xgrammar token-level constraint)."""

SCHEMA_JSON: Final[str] = json.dumps(_redact_numeric_constraints(GUIDED_SCHEMA), indent=2)

"""Pydantic models for structured LLM response validation.

Strict JSON schema enforcement via discriminated union on ``op``.
Validation errors produce the Pydantic error spec — fed back to the
LLM on retry with the full schema so it can self-correct.
"""

from __future__ import annotations

import json
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

JsonScalar = str | int | float | bool | None
"""JSON-safe scalar type for tool parameters."""

JsonValue = JsonScalar | list[str]
"""JSON-safe value type for tool parameters — includes string arrays for multi-query."""

_ID_DESCRIPTION: Final = "Hex short ID (e.g. t-a3f1, e-7c0b)"
_ID_PATTERN: Final = r"^[te]-[0-9a-f]{4}$"


class _Frozen(BaseModel):
    """Immutable Pydantic base for all DIN schema operation models."""

    model_config = ConfigDict(frozen=True)


class CreateTask(_Frozen):
    """Create a new subtask in the reasoning graph."""

    op: Literal["create"] = "create"
    id: str = Field(description=_ID_DESCRIPTION, pattern=_ID_PATTERN)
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
    id: str = Field(description=_ID_DESCRIPTION, pattern=_ID_PATTERN)
    result: str = Field(default="", description="Answer — providing this marks the task done")
    embed_text: str = Field(
        default="",
        description="Concise semantic label for the result",
    )


class AddEvidence(_Frozen):
    """Record a finding or piece of evidence for a task."""

    op: Literal["evidence"] = "evidence"
    task_id: str = Field(description=_ID_DESCRIPTION, pattern=_ID_PATTERN)
    content: str = Field(min_length=1)
    embed_text: str = Field(
        min_length=1,
        description="Concise semantic label for the finding",
    )


class CallTool(_Frozen):
    """Request a tool execution (e.g. web_search)."""

    op: Literal["call"] = "call"
    task_id: str = Field(description=_ID_DESCRIPTION, pattern=_ID_PATTERN)
    tool: str = Field(min_length=1)
    params: dict[str, JsonValue] = Field(default_factory=dict)


class Compose(_Frozen):
    """Synthesize subtask results into a parent task's answer."""

    op: Literal["compose"] = "compose"
    parent_id: str = Field(description=_ID_DESCRIPTION, pattern=_ID_PATTERN)
    synthesis: str = Field(min_length=1)
    embed_text: str = Field(
        default="",
        description="Concise semantic label for the synthesis",
    )


class MarkDeadEnd(_Frozen):
    """Abandon a failing approach."""

    op: Literal["dead_end"] = "dead_end"
    task_id: str = Field(description=_ID_DESCRIPTION, pattern=_ID_PATTERN)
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
    evidence_ids: list[str] = Field(min_length=2, description="Evidence short IDs to compress")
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


def _redact_numeric_constraints(schema: object) -> object:
    """Strip min/max validation constraints from JSON schema for LLM context.

    Keeps structural information (types, properties, discriminators) but
    removes numeric thresholds that leak algebra-world values into text.
    Pydantic still validates the full schema server-side.
    """
    if isinstance(schema, dict):
        return {
            k: _redact_numeric_constraints(v)
            for k, v in schema.items()
            if k not in ("minLength", "maxLength", "minItems", "maxItems", "minimum", "maximum")
        }
    if isinstance(schema, list):
        return [_redact_numeric_constraints(item) for item in schema]
    return schema


GUIDED_SCHEMA: Final = LLMResponseSchema.model_json_schema()
"""Full JSON schema for vLLM guided decoding (xgrammar token-level constraint)."""

SCHEMA_JSON: Final[str] = json.dumps(_redact_numeric_constraints(GUIDED_SCHEMA), indent=2)

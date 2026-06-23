"""JSON response parser: validates LLM output against Pydantic schema.

Receives pre-extracted JSON from ``llm/client.py``, validates against
LLMResponseSchema, and converts to internal operation types consumed
by ``apply_graph_ops``.

On validation failure, ``format_errors_for_retry()`` produces the full
Pydantic error detail + schema so the LLM can self-correct.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

from pydantic import ValidationError

from lethe.din.operations import (
    CallOp,
    ComposeOp,
    ContinueOp,
    CreateOp,
    DeadEndOp,
    DiagnosticType,
    DINDiagnostic,
    DINOperation,
    EvidenceOp,
    ParseResult,
    SynthesizeOp,
    UpdateOp,
)
from lethe.din.schema import (
    AddEvidence,
    CallTool,
    Compose,
    Continue,
    CreateTask,
    LLMResponseSchema,
    MarkDeadEnd,
    Operation,
    UpdateTask,
)
from lethe.graph.schema import GraphSnapshot, ShortId

log = logging.getLogger(__name__)

_INVALID_ESCAPE_RE: Final = re.compile(r'\\(?!["\\/bfnrtu])')


def _fix_invalid_escapes(text: str) -> str:
    r"""Replace invalid JSON escape sequences (e.g. \t, \(, \[) with \\."""
    return _INVALID_ESCAPE_RE.sub(r"\\\\", text)


_NUMERIC_CONSTRAINT_RE: Final = re.compile(
    r"\b(?:at least|at most|greater than|less than|minimum|maximum)\s+\d+"
)


def _qualitative_error(err: object) -> str:
    """Convert Pydantic validation error to qualitative text.

    Strips numeric thresholds ("at least 1 character") into
    qualitative descriptions ("must not be empty") to maintain
    two-world separation.
    """
    e = err if isinstance(err, dict) else {}
    msg = str(e.get("msg", ""))
    err_type = str(e.get("type", ""))
    if "too_short" in err_type or "string_too_short" in err_type:
        return "must not be empty"
    if "missing" in err_type:
        return "required field missing"
    if _NUMERIC_CONSTRAINT_RE.search(msg):
        return re.sub(_NUMERIC_CONSTRAINT_RE, "insufficient", msg)
    return msg


def _validate_ref(
    sid: str,
    snapshot: GraphSnapshot,
    pending_ids: AbstractSet[ShortId] = frozenset(),
) -> DINDiagnostic | None:
    """Return a diagnostic if the short ID doesn't exist in the snapshot or pending set."""
    short = ShortId(sid)
    if short in snapshot.short_id_map:
        return None
    if short in pending_ids:
        return None
    known = sorted(str(s) for s in snapshot.short_id_map)
    hint = ", ".join(known[:20])
    suffix = " (and more)" if len(known) > 20 else ""
    return DINDiagnostic(
        raw_text=sid,
        error_type=DiagnosticType.UNKNOWN_REF,
        suggestion=f"ID '{sid}' not found in graph. Known IDs: {hint}{suffix}",
    )


def _to_op(
    item: Operation,
    snapshot: GraphSnapshot,
    diagnostics: list[DINDiagnostic],
    pending_ids: AbstractSet[ShortId] = frozenset(),
) -> DINOperation | None:
    """Convert a Pydantic schema model to the internal DIN operation type.

    Validates all ID references against the graph snapshot and pending
    IDs from earlier operations in the same batch. Appends diagnostics
    for unknown refs; returns ``None`` if the operation is invalid.
    """
    if isinstance(item, UpdateTask):
        diag = _validate_ref(item.id, snapshot, pending_ids)
        if diag:
            diagnostics.append(diag)
            return None
        return UpdateOp(
            short_id=ShortId(item.id),
            result_summary=item.result,
            embed_text=item.embed_text,
        )
    if isinstance(item, CreateTask):
        valid_deps: list[ShortId] = []
        has_bad_dep = False
        for dep_id in item.depends:
            dep_diag = _validate_ref(dep_id, snapshot, pending_ids)
            if dep_diag:
                diagnostics.append(dep_diag)
                has_bad_dep = True
            else:
                valid_deps.append(ShortId(dep_id))
        if has_bad_dep:
            return None
        return CreateOp(
            short_id=ShortId(item.id),
            description=item.description,
            embed_text=item.embed_text,
            prompt=item.prompt,
            antifocus=item.antifocus,
            depends=tuple(valid_deps),
        )
    if isinstance(item, AddEvidence):
        diag = _validate_ref(item.task_id, snapshot, pending_ids)
        if diag:
            diagnostics.append(diag)
            return None
        return EvidenceOp(
            task_short_id=ShortId(item.task_id),
            content=item.content,
            embed_text=item.embed_text,
        )
    if isinstance(item, CallTool):
        diag = _validate_ref(item.task_id, snapshot, pending_ids)
        if diag:
            diagnostics.append(diag)
            return None
        return CallOp(
            task_short_id=ShortId(item.task_id),
            tool_name=item.tool,
            params_json=json.dumps(item.params),
        )
    if isinstance(item, Compose):
        diag = _validate_ref(item.parent_id, snapshot, pending_ids)
        if diag:
            diagnostics.append(diag)
            return None
        return ComposeOp(
            parent_short_id=ShortId(item.parent_id),
            synthesis=item.synthesis,
            embed_text=item.embed_text,
        )
    if isinstance(item, MarkDeadEnd):
        diag = _validate_ref(item.task_id, snapshot, pending_ids)
        if diag:
            diagnostics.append(diag)
            return None
        return DeadEndOp(
            task_short_id=ShortId(item.task_id),
            description=item.reason,
            embed_text=item.embed_text,
        )
    if isinstance(item, Continue):
        return ContinueOp(note=item.note)
    ref_diags = [_validate_ref(eid, snapshot, pending_ids) for eid in item.evidence_ids]
    bad = [d for d in ref_diags if d is not None]
    if bad:
        diagnostics.extend(bad)
        return None
    return SynthesizeOp(
        evidence_short_ids=tuple(ShortId(eid) for eid in item.evidence_ids),
        summary=item.summary,
        embed_text=item.embed_text,
    )


def parse(raw_text: str, snapshot: GraphSnapshot) -> ParseResult:
    """Parse JSON LLM response into operations.

    Expects pre-extracted JSON (llm/client.py applies _find_json_in
    before calling this). Handles residual markdown fencing as fallback.
    On Pydantic validation failure, the error detail is captured as
    a diagnostic for format_errors_for_retry().
    """
    extracted = raw_text.strip()
    if extracted.startswith("```"):
        extracted = extracted.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    if not extracted or not extracted.startswith("{"):
        return ParseResult(
            operations=(),
            diagnostics=(
                DINDiagnostic(
                    raw_text=raw_text[:200] or "(empty)",
                    error_type=DiagnosticType.BAD_SYNTAX,
                    suggestion="Response must be a JSON object with an 'operations' array.",
                ),
            ),
        )

    try:
        data = json.loads(extracted)
    except json.JSONDecodeError:
        fixed = _fix_invalid_escapes(extracted)
        try:
            data = json.loads(fixed)
            log.debug("JSON_PARSE: recovered from invalid escapes")
        except json.JSONDecodeError:
            return ParseResult(
                operations=(),
                diagnostics=(
                    DINDiagnostic(
                        raw_text=extracted or "(empty)",
                        error_type=DiagnosticType.BAD_SYNTAX,
                        suggestion=(
                            "Invalid JSON syntax — check for missing commas, brackets, or quotes."
                        ),
                    ),
                ),
            )

    try:
        response = LLMResponseSchema.model_validate(data)
    except ValidationError as exc:
        error_lines = ["Validation errors:"]
        for err in exc.errors():
            loc = " -> ".join(str(seg) for seg in err["loc"])
            error_lines.append(f"  {loc}: {_qualitative_error(err)}")
        return ParseResult(
            operations=(),
            diagnostics=(
                DINDiagnostic(
                    raw_text=extracted or "(empty)",
                    error_type=DiagnosticType.VALIDATION,
                    suggestion="\n".join(error_lines),
                ),
            ),
        )

    ops: list[DINOperation] = []
    ref_diagnostics: list[DINDiagnostic] = []
    pending_ids: set[ShortId] = set()
    for item in response.operations:
        op = _to_op(item, snapshot, ref_diagnostics, pending_ids)
        if op is not None:
            if isinstance(op, CreateOp):
                sid = op.short_id
                if sid in pending_ids or sid in snapshot.short_id_map:
                    ref_diagnostics.append(
                        DINDiagnostic(
                            raw_text=str(sid),
                            error_type=DiagnosticType.VALIDATION,
                            suggestion=f"Duplicate create ID '{sid}' — "
                            "already exists or used earlier in batch",
                        )
                    )
                    continue
                pending_ids.add(sid)
            ops.append(op)

    log.debug(
        "JSON_PARSE: ops=%d ref_errors=%d types=%s",
        len(ops),
        len(ref_diagnostics),
        [type(o).__name__ for o in ops],
    )
    return ParseResult(operations=tuple(ops), diagnostics=tuple(ref_diagnostics))


def format_errors_for_retry(
    diagnostics: tuple[DINDiagnostic, ...],
) -> str:
    """Format parse/validation errors for LLM self-correction.

    Provides qualitative error descriptions without numeric constraints.
    Schema is already in the system prompt — not re-appended here to
    avoid bloating retry context.
    """
    if not diagnostics:
        return ""
    parts = ["Validation failed."]
    for d in diagnostics:
        parts.append(f"[{d.error_type.value}] {d.suggestion}")
        parts.append(f"  Previous output:\n{d.raw_text}")
    return "\n".join(parts)

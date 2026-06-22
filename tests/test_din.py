"""Tests for JSON response parser + DIN-Read serialization.

Focused on contractual behavior: does the parse→op pipeline enforce
embed_text requirements, reject invalid input, and serialize correctly?
"""

from __future__ import annotations

import pytest

from lethe.din.operations import (
    ContinueOp,
    CreateOp,
    DiagnosticType,
    DINDiagnostic,
    EvidenceOp,
    SynthesizeOp,
    UpdateOp,
)
from lethe.din.parse_json import format_errors_for_retry, parse
from lethe.din.read import serialize
from lethe.graph.schema import (
    CandidateNode,
    EvidenceNode,
    GraphSnapshot,
    NodeId,
    PositionedSubgraph,
    ShortId,
    Verbosity,
)


def _snapshot(*ids: str) -> GraphSnapshot:
    sid_map = {ShortId(i): NodeId(f"uuid-{i}") for i in ids}
    return GraphSnapshot(short_id_map=sid_map)


class TestParseJSON:
    """Core parse pipeline: JSON → Pydantic → internal ops."""

    def test_full_operation_mix(self) -> None:
        """Multiple op types in one response parse correctly with field threading."""
        raw = (
            '{"operations":['
            '{"op":"create","id":"t-b2c4","description":"Research memory",'
            '"embed_text":"Research memory management"},'
            '{"op":"evidence","task_id":"t-a3f1",'
            '"content":"Key finding","embed_text":"Key finding about memory"},'
            '{"op":"update","id":"t-a3f1","result":"42","embed_text":"Answer is 42"},'
            '{"op":"continue","note":"Synthesize next"}'
            "]}"
        )
        result = parse(raw, _snapshot("t-a3f1"))
        assert len(result.operations) == 4
        assert result.is_clean

        create = result.operations[0]
        assert isinstance(create, CreateOp)
        assert create.embed_text == "Research memory management"
        assert create.description == "Research memory"

        evidence = result.operations[1]
        assert isinstance(evidence, EvidenceOp)
        assert evidence.embed_text == "Key finding about memory"

        update = result.operations[2]
        assert isinstance(update, UpdateOp)
        assert update.result_summary == "42"
        assert update.embed_text == "Answer is 42"

        assert isinstance(result.operations[3], ContinueOp)

    def test_update_marks_done_with_result(self) -> None:
        raw = '{"operations":[{"op":"update","id":"t-a3f1","result":"The answer is 42"}]}'
        result = parse(raw, _snapshot("t-a3f1"))
        op = result.operations[0]
        assert isinstance(op, UpdateOp)
        assert op.result_summary == "The answer is 42"
        assert op.marks_done

    def test_markdown_fence_extraction(self) -> None:
        raw = '```json\n{"operations":[{"op":"continue","note":"wrapped"}]}\n```'
        result = parse(raw, _snapshot())
        assert len(result.operations) == 1


class TestEmbedTextValidation:
    """embed_text enforcement: required on create/evidence/dead_end/synthesize,
    optional on update/compose."""

    @pytest.mark.parametrize(
        "raw,snapshot_ids",
        [
            (
                '{"operations":[{"op":"create","id":"t-b2c4","description":"Do X"}]}',
                (),
            ),
            (
                '{"operations":[{"op":"evidence","task_id":"t-a3f1",'
                '"strength":0.8,"content":"finding"}]}',
                ("t-a3f1",),
            ),
            (
                '{"operations":[{"op":"dead_end","task_id":"t-a3f1","reason":"approach failed"}]}',
                ("t-a3f1",),
            ),
            (
                '{"operations":[{"op":"synthesize",'
                '"evidence_ids":["e-a3f1","e-b2c4"],'
                '"summary":"combined finding"}]}',
                ("e-a3f1", "e-b2c4"),
            ),
        ],
        ids=["create", "evidence", "dead_end", "synthesize"],
    )
    def test_missing_embed_text_rejected(self, raw: str, snapshot_ids: tuple[str, ...]) -> None:
        result = parse(raw, _snapshot(*snapshot_ids))
        assert len(result.operations) == 0
        assert result.diagnostics[0].error_type == DiagnosticType.VALIDATION
        assert "embed_text" in result.diagnostics[0].suggestion

    @pytest.mark.parametrize(
        "raw",
        [
            '{"operations":[{"op":"update","id":"t-a3f1","result":"done"}]}',
            '{"operations":[{"op":"compose","parent_id":"t-a3f1","synthesis":"combined"}]}',
        ],
        ids=["update", "compose"],
    )
    def test_optional_embed_text_allowed(self, raw: str) -> None:
        result = parse(raw, _snapshot("t-a3f1"))
        assert len(result.operations) == 1


class TestParseErrors:
    """Parse failure modes: invalid JSON, missing fields, unknown refs."""

    @pytest.mark.parametrize(
        "raw,error_type",
        [
            ("{bad json", DiagnosticType.BAD_SYNTAX),
            ('{"foo":"bar"}', DiagnosticType.VALIDATION),
            ("", DiagnosticType.BAD_SYNTAX),
            (
                '{"operations":[{"op":"update","id":"T0","result":"x"}]}',
                DiagnosticType.VALIDATION,
            ),
        ],
        ids=["invalid_json", "missing_operations", "empty", "bad_id_pattern"],
    )
    def test_parse_failure(self, raw: str, error_type: DiagnosticType) -> None:
        result = parse(raw, _snapshot())
        assert len(result.diagnostics) >= 1
        assert result.diagnostics[0].error_type == error_type

    def test_unknown_ref_rejected(self) -> None:
        raw = '{"operations":[{"op":"update","id":"t-a3f1","result":"x"}]}'
        result = parse(raw, _snapshot())
        assert len(result.operations) == 0
        assert result.diagnostics[0].error_type == DiagnosticType.UNKNOWN_REF


class TestParseResultProperties:
    """ParseResult.is_clean contract."""

    def test_clean_parse(self) -> None:
        raw = '{"operations":[{"op":"continue","note":"ok"}]}'
        result = parse(raw, _snapshot())
        assert result.is_clean
        assert result.operations
        assert not result.diagnostics

    def test_empty_input(self) -> None:
        result = parse("", _snapshot())
        assert not result.is_clean
        assert result.diagnostics

    def test_validation_failure_has_errors(self) -> None:
        raw = '{"operations":[{"op":"create","id":"t-b2c4","description":"X"}]}'
        result = parse(raw, _snapshot())
        assert not result.is_clean
        assert result.diagnostics


class TestFormatRetry:
    def test_retry_format_qualitative_no_schema(self) -> None:
        diags = (
            DINDiagnostic(
                raw_text="bad",
                error_type=DiagnosticType.BAD_SYNTAX,
                suggestion="fix it",
            ),
        )
        text = format_errors_for_retry(diags)
        assert "Validation failed" in text
        assert "bad_syntax" in text
        assert "minLength" not in text

    def test_empty_diags_returns_empty(self) -> None:
        assert format_errors_for_retry(()) == ""


class TestSynthesizeRoundTrip:
    def test_parse_and_field_threading(self) -> None:
        import json

        raw = json.dumps(
            {
                "operations": [
                    {
                        "op": "synthesize",
                        "evidence_ids": ["e-0001", "e-0002"],
                        "summary": "Combined finding.",
                        "embed_text": "Combined finding from evidence",
                    }
                ]
            }
        )
        snap = GraphSnapshot(
            short_id_map={ShortId(i): NodeId(f"uuid-{i}") for i in ("e-0001", "e-0002")},
        )
        result = parse(raw, snap)
        assert len(result.operations) == 1
        op = result.operations[0]
        assert isinstance(op, SynthesizeOp)
        assert len(op.evidence_short_ids) == 2
        assert op.embed_text == "Combined finding from evidence"


class TestDINReadSerialize:
    def test_evidence_verbatim_vs_gist(self) -> None:
        ev = EvidenceNode(
            id=NodeId("e1"), content="finding xyz", embed_text="finding xyz", strength=0.9
        )
        candidate = CandidateNode(node=ev, pagerank_score=0.5)

        gist_sg = PositionedSubgraph(head=(), bulk=((candidate, Verbosity.GIST),), tail=())
        assert "finding xyz" in serialize(gist_sg)

        verbatim_sg = PositionedSubgraph(head=(), bulk=((candidate, Verbosity.VERBATIM),), tail=())
        assert "finding xyz" in serialize(verbatim_sg)

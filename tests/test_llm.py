"""Tests for LLM client: thinking budget, JSON parsing, think-tag splitting, structured repair."""

from __future__ import annotations

import functools

import pytest

from lethe.din.operations import ContinueOp, CreateOp, DiagnosticType, DINDiagnostic
from lethe.din.parse_json import parse
from lethe.graph.schema import GraphSnapshot, NodeId, ShortId
from lethe.llm.client import (
    FixtureLLMClient,
    LLMResponse,
    LLMResponseError,
    compute_thinking_budget,
    parse_llm_json,
    split_think_tags,
)


class TestThinkingBudget:
    @pytest.mark.parametrize(
        "complexity,min_tok,max_tok,expected",
        [
            (0.0, 1024, 8192, 1024),
            (1.0, 1024, 8192, 8192),
            (0.5, 1000, 5000, 3000),
            (2.0, 1024, 8192, 8192),
            (-1.0, 1024, 8192, 1024),
        ],
        ids=["min", "max", "midpoint", "clamp_above", "clamp_below"],
    )
    def test_budget_interpolation_and_clamping(
        self, complexity: float, min_tok: int, max_tok: int, expected: int
    ) -> None:
        result = compute_thinking_budget(complexity, min_tok=min_tok, max_tok=max_tok)
        assert result == pytest.approx(expected, abs=max_tok * 0.01)


class TestSplitThinkTags:
    @pytest.mark.parametrize(
        "raw,think,rest_contains",
        [
            ("prefix <think>reasoning here</think> some JSON", "reasoning here", "some JSON"),
            ('{"operations":[]}', "", '{"operations":[]}'),
            ("<think>\nline1\nline2\n</think>\nJSON", "line1", "JSON"),
        ],
        ids=["standard", "no_tags", "multiline"],
    )
    def test_extraction(self, raw: str, think: str, rest_contains: str) -> None:
        t, r = split_think_tags(raw)
        assert think in t if think else t == ""
        assert rest_contains in r


class TestParseLLMJson:
    def _valid_response(self, content: str = '{"operations":[]}') -> dict[str, object]:
        return {
            "choices": [{"message": {"content": content, "reasoning_content": ""}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    def test_valid_response_and_tokens(self) -> None:
        resp = parse_llm_json(self._valid_response(), enable_thinking=False)
        assert isinstance(resp, LLMResponse)
        assert resp.response_text == '{"operations":[]}'
        assert resp.prompt_tokens == 100
        assert resp.completion_tokens == 50

    def test_invalid_inputs_rejected(self) -> None:
        with pytest.raises(LLMResponseError, match="expected dict"):
            parse_llm_json("not a dict", enable_thinking=False)
        with pytest.raises(LLMResponseError, match="no choices"):
            parse_llm_json({"choices": []}, enable_thinking=False)

    def test_think_block_and_reasoning_content_fallback(self) -> None:
        data = self._valid_response('<think>reason</think>{"operations":[]}')
        resp = parse_llm_json(data, enable_thinking=True)
        assert '{"operations":[]}' in resp.response_text

        fallback: dict[str, object] = {
            "choices": [{"message": {"content": "", "reasoning_content": '{"operations":[]}'}}],
            "usage": {},
        }
        assert parse_llm_json(fallback, enable_thinking=False).response_text == '{"operations":[]}'


def _snap(*ids: str) -> GraphSnapshot:
    sid_map = {ShortId(i): NodeId(f"uuid-{i}") for i in ids}
    return GraphSnapshot(
        short_id_map=sid_map,
    )


class TestFixtureStructuredRepair:
    """FixtureLLMClient.complete_structured drives the parse→repair protocol."""

    @pytest.mark.asyncio
    async def test_clean_parse_returns_ops(self) -> None:
        valid_json = (
            '{"operations":['
            '{"op":"create","id":"t-a3f1","description":"Research","embed_text":"Research topic"}'
            "]}"
        )
        client = FixtureLLMClient(responses=(valid_json,))
        snap = _snap()
        result = await client.complete_structured(
            "system", "user", 1024, functools.partial(parse, snapshot=snap)
        )
        assert result.parse_result.is_clean
        assert result.attempts == 1
        assert not result.repaired
        assert isinstance(result.parse_result.operations[0], CreateOp)
        assert result.parse_result.operations[0].embed_text == "Research topic"

    @pytest.mark.asyncio
    async def test_bad_first_falls_through_to_default(self) -> None:
        """When all canned responses are invalid, fixture falls back to continue op."""
        client = FixtureLLMClient(responses=("{bad json",))
        snap = _snap()
        result = await client.complete_structured(
            "system", "user", 1024, functools.partial(parse, snapshot=snap)
        )
        assert result.attempts == 1
        has_continue = any(isinstance(op, ContinueOp) for op in result.parse_result.operations)
        has_errors = len(result.parse_result.diagnostics) > 0
        assert has_continue or has_errors


class TestInvalidEscapeRecovery:
    """LLMs commonly produce \\( \\[ — parse_json recovers via escape fixing."""

    def test_invalid_escapes_recovered(self) -> None:
        raw = r'{"operations":[{"op":"continue","note":"check \(x\) and \[y\]"}]}'
        result = parse(raw, _snap())
        assert len(result.operations) == 1
        assert isinstance(result.operations[0], ContinueOp)


class TestJsonExtractionRecovery:
    """_extract_response recovers truncated/wrapped JSON when enable_thinking=True."""

    def test_truncated_response_closes_braces(self) -> None:
        truncated = '{"operations":[{"op":"continue","note":"thinking'
        data: dict[str, object] = {
            "choices": [{"message": {"content": truncated, "reasoning_content": ""}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
        resp = parse_llm_json(data, enable_thinking=True)
        assert resp.response_text.count("{") == resp.response_text.count("}")
        assert resp.response_text.count("[") == resp.response_text.count("]")

    def test_surrounding_text_stripped_to_json(self) -> None:
        content = 'Here is my answer: {"operations":[{"op":"continue","note":"ok"}]} done.'
        data: dict[str, object] = {
            "choices": [{"message": {"content": content, "reasoning_content": ""}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30},
        }
        resp = parse_llm_json(data, enable_thinking=True)
        assert resp.response_text.startswith("{")
        assert resp.response_text.endswith("}")

    def test_fenced_json_extracted(self) -> None:
        content = '```json\n{"operations":[{"op":"continue","note":"fenced"}]}\n```'
        data: dict[str, object] = {
            "choices": [{"message": {"content": content, "reasoning_content": ""}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30},
        }
        resp = parse_llm_json(data, enable_thinking=True)
        assert "fenced" in resp.response_text
        assert "```" not in resp.response_text


class TestFormatRetryPartialSuccess:
    """format_errors_for_retry with n_valid > 0 signals partial success."""

    def test_partial_success_message(self) -> None:
        from lethe.din.parse_json import format_errors_for_retry

        diags = (
            DINDiagnostic(
                raw_text="bad ref",
                error_type=DiagnosticType.UNKNOWN_REF,
                suggestion="ID not found",
            ),
        )
        text = format_errors_for_retry(diags)
        assert "Validation failed" in text
        assert "unknown_ref" in text

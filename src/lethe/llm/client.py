"""LLM client: async HTTP to llama.cpp reasoning server.

Single-turn stateless interface: ``complete(system, user, thinking_budget)``.
Hides slot management, cache_prompt injection, KV cache-hit tracking.
Extracts thinking content and JSON response body from Qwen-format responses.

Structured calls: ``complete_structured()`` validates against Pydantic schema
with retry+repair. On parse/validation failure, feeds back the error and schema
so the LLM can self-correct. Inspired by the repair-loop pattern where the
LLM always gets a chance to fix its own output before we give up.

Concurrency bounded internally via ``asyncio.Semaphore(config.max_concurrent)``.
Structured JSON parsing uses ``din/parse_json.py``. Sole LLM I/O module.
Real seam: HTTP (prod) + FixtureLLMClient (test).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, cast

import httpx

from lethe.din.parse_json import format_errors_for_retry

if TYPE_CHECKING:
    from collections.abc import Callable

    from lethe.config.config import LLMServerConfig
    from lethe.din.operations import ParseResult

log = logging.getLogger(__name__)

_THINK_RE: Final = re.compile(r"<think>([\s\S]*?)</think>", re.DOTALL)

JsonDict = dict[str, "JsonDict | list[JsonDict] | str | int | float | bool | None"]
_EMPTY_JSON: Final[JsonDict] = {}


def _require_dict(val: object, context: str) -> JsonDict:
    if not isinstance(val, dict):
        raise LLMResponseError(f"{context}: expected dict, got {type(val).__name__}")
    return cast("JsonDict", val)


class LLMResponseError(Exception):
    """LLM returned an unparseable, empty, or structurally invalid response.

    Raised during HTTP call retries and response parsing. Callers typically
    catch alongside ``httpx.HTTPError`` for unified error handling.
    """


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Response from a single-turn LLM call."""

    response_text: str
    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0:
            raise ValueError("prompt_tokens must be >= 0")
        if self.completion_tokens < 0:
            raise ValueError("completion_tokens must be >= 0")


def compute_thinking_budget(
    complexity: float,
    min_tok: int,
    max_tok: int,
) -> int:
    """Adaptive thinking budget: lerp(min, max, clamp(complexity, 0, 1))."""
    c = max(0.0, min(1.0, complexity))
    return max(min_tok, int(min_tok + c * (max_tok - min_tok)))


def _int_val(d: JsonDict, key: str) -> int:
    v = d.get(key, 0)
    if isinstance(v, (int, float)):
        return int(v)
    return 0


def _str_val(d: JsonDict, key: str) -> str:
    v = d.get(key, "")
    if v is None:
        return ""
    if not isinstance(v, str):
        raise LLMResponseError(f"Expected string for '{key}', got {type(v).__name__}")
    return v


def _extract_response(content: str, reasoning: str) -> tuple[str, str]:
    """Extract (thinking, response_text) from Qwen response shapes."""
    content = content.strip()
    reasoning = reasoning.strip()

    think = reasoning
    body = content or reasoning

    if body == think and think:
        body = _strip_think_tags(body)

    if not think:
        think, body = split_think_tags(body)

    body = _find_json_in(body)
    if not body and think:
        body = _find_json_in(think)

    return think, body


def _strip_think_tags(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def split_think_tags(text: str) -> tuple[str, str]:
    """Split ``<think>...</think>`` block from response text.

    Returns ``(thinking_content, remaining_text)``. If no think block
    is found, returns ``("", text)``.
    """
    m = _THINK_RE.search(text)
    if m:
        think = m.group(1).strip()
        rest = (text[: m.start()] + text[m.end() :]).strip()
        return think, rest
    return "", text


_JSON_FENCE_RE: Final = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)


def _find_json_in(text: str) -> str:
    """Find JSON object in text — handles fenced blocks and raw JSON.

    Uses brace matching to avoid grabbing trailing non-JSON text.
    """
    text = text.strip()
    if text.startswith("{"):
        return _extract_braced(text)
    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    idx = text.find("{")
    if idx >= 0:
        return _extract_braced(text[idx:])
    return text


def _extract_braced(text: str) -> str:
    """Extract from first '{' to its matching '}', respecting strings.

    If the response is truncated (unbalanced braces), attempts recovery
    by closing unclosed strings, arrays, and objects.
    """
    depth = 0
    bracket_depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[: i + 1]
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
    if depth > 0:
        recovered = text
        if in_string:
            recovered += '"'
        recovered += "]" * max(0, bracket_depth)
        recovered += "}" * depth
        log.warning(
            "JSON_TRUNCATION_RECOVERY: closed %d braces, %d brackets — response was incomplete",
            depth,
            bracket_depth,
        )
        return recovered
    return text


def _parse_content(data: object) -> tuple[str, str, int, int]:
    """Extract raw fields from llama.cpp /v1/chat/completions JSON.

    Returns (content, reasoning, prompt_tokens, completion_tokens).
    """
    root = _require_dict(data, "LLM response root")
    raw_choices = root.get("choices")
    if not isinstance(raw_choices, list) or not raw_choices:
        raise LLMResponseError("LLM returned no choices")
    first = _require_dict(raw_choices[0], "LLM choice")
    msg = _require_dict(first.get("message"), "LLM message")
    content = _str_val(msg, "content")
    reasoning = _str_val(msg, "reasoning_content")
    usage = (
        _require_dict(root.get("usage"), "usage")
        if isinstance(root.get("usage"), dict)
        else _EMPTY_JSON
    )
    return (
        content,
        reasoning,
        _int_val(usage, "prompt_tokens"),
        _int_val(usage, "completion_tokens"),
    )


def parse_reasoning_response(data: object) -> LLMResponse:
    """Parse a reasoning (thinking-enabled) LLM response — extracts JSON body."""
    content, reasoning, pt, ct = _parse_content(data)
    _, response_text = _extract_response(content, reasoning)
    return LLMResponse(response_text=response_text, prompt_tokens=pt, completion_tokens=ct)


def parse_text_response(data: object) -> LLMResponse:
    """Parse a non-thinking LLM response — strips think tags, returns raw text."""
    content, reasoning, pt, ct = _parse_content(data)
    response_text = _strip_think_tags(content or reasoning)
    return LLMResponse(response_text=response_text, prompt_tokens=pt, completion_tokens=ct)


@dataclass(frozen=True, slots=True)
class StructuredResult:
    """Result of a structured LLM call with parse+validate+repair."""

    llm_response: LLMResponse
    parse_result: ParseResult
    total_prompt_tokens: int
    total_completion_tokens: int
    attempts: int
    repaired: bool


class LLMClient(Protocol):
    """LLM client protocol. Two adapters: HTTP (prod) + Fixture (test)."""

    async def complete(
        self,
        system: str,
        user: str,
        thinking_budget: int,
    ) -> LLMResponse: ...

    async def complete_no_think(
        self,
        system: str,
        user: str,
    ) -> LLMResponse: ...

    async def complete_structured(
        self,
        system: str,
        user: str,
        thinking_budget: int,
        parser: Callable[[str], ParseResult],
        *,
        max_repair_attempts: int = 2,
    ) -> StructuredResult: ...

    async def close(self) -> None: ...


class HttpLLMClient:
    """Production adapter: HTTP to llama.cpp reasoning server.

    Concurrency bounded internally via semaphore (from config.max_concurrent).
    No external wrapper needed.
    """

    def __init__(self, config: LLMServerConfig) -> None:
        self._config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=config.timeout_s,
        )
        self._sem = asyncio.Semaphore(config.max_concurrent)

    def _build_payload(self, system: str, user: str) -> JsonDict:
        """Build the llama.cpp /v1/chat/completions request payload."""
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self._config.temperature,
            "top_k": self._config.top_k,
            "top_p": self._config.top_p,
            "presence_penalty": self._config.presence_penalty,
            "max_tokens": -1,
            "cache_prompt": True,
        }

    async def complete(
        self,
        system: str,
        user: str,
        thinking_budget: int,
    ) -> LLMResponse:
        """Send a reasoning request with thinking budget."""
        payload = self._build_payload(system, user)
        if thinking_budget > 0:
            payload["chat_template_kwargs"] = {
                "enable_thinking": True,
                "thinking_budget": thinking_budget,
            }
        async with self._sem:
            data = await self._http_call(payload)
        result = parse_reasoning_response(data)
        if not result.response_text.strip():
            raise LLMResponseError("LLM returned empty response")
        return result

    async def complete_no_think(
        self,
        system: str,
        user: str,
    ) -> LLMResponse:
        """Send a request with thinking disabled (embed_text, goal reformulation)."""
        payload = self._build_payload(system, user)
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        async with self._sem:
            data = await self._http_call(payload)
        result = parse_text_response(data)
        if not result.response_text.strip():
            raise LLMResponseError("LLM returned empty response")
        return result

    async def complete_structured(
        self,
        system: str,
        user: str,
        thinking_budget: int,
        parser: Callable[[str], ParseResult],
        *,
        max_repair_attempts: int = 2,
    ) -> StructuredResult:
        """Call LLM, parse+validate JSON, repair on failure.

        ``parser`` is a callable that validates raw LLM text and returns
        a ParseResult. Typically ``functools.partial(parse, snapshot=snap)``.
        This keeps llm/ independent of graph/ types.

        On parse or validation failure, feeds back the error with the full
        Pydantic schema so the LLM can self-correct. Each repair attempt
        uses exponential backoff with jitter and carries forward the latest
        error context so the model sees cumulative feedback.
        """
        total_prompt = 0
        total_completion = 0

        llm_resp = await self.complete(system, user, thinking_budget)
        total_prompt += llm_resp.prompt_tokens
        total_completion += llm_resp.completion_tokens

        parse_result = parser(llm_resp.response_text)
        if parse_result.is_clean:
            return StructuredResult(
                llm_response=llm_resp,
                parse_result=parse_result,
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                attempts=1,
                repaired=False,
            )

        error_block = format_errors_for_retry(parse_result.diagnostics)
        log.warning(
            "STRUCTURED_PARSE_FAIL: n_diags=%d n_ops=%d first=%s",
            len(parse_result.diagnostics),
            len(parse_result.operations),
            parse_result.diagnostics[0].suggestion[:200] if parse_result.diagnostics else "?",
        )
        if parse_result.operations:
            return StructuredResult(
                llm_response=llm_resp,
                parse_result=parse_result,
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                attempts=1,
                repaired=False,
            )

        last_parse = parse_result
        for attempt in range(1, max_repair_attempts + 1):
            delay = (2**attempt) * 0.5 + random.uniform(0, 0.25)
            await asyncio.sleep(delay)

            log.debug(
                "STRUCTURED_REPAIR: attempt=%d/%d delay=%.1fs",
                attempt,
                max_repair_attempts,
                delay,
            )
            repair_user = f"{user}\n\n{error_block}"
            try:
                repair_resp = await self.complete(system, repair_user, thinking_budget // 2)
                total_prompt += repair_resp.prompt_tokens
                total_completion += repair_resp.completion_tokens
            except (LLMResponseError, httpx.HTTPError) as exc:
                log.warning("STRUCTURED_REPAIR: LLM call failed: %s", exc)
                continue

            repair_parsed = parser(repair_resp.response_text)
            last_parse = repair_parsed
            if repair_parsed.operations:
                log.info(
                    "STRUCTURED_REPAIR: recovered %d ops on attempt %d",
                    len(repair_parsed.operations),
                    attempt,
                )
                return StructuredResult(
                    llm_response=repair_resp,
                    parse_result=repair_parsed,
                    total_prompt_tokens=total_prompt,
                    total_completion_tokens=total_completion,
                    attempts=1 + attempt,
                    repaired=True,
                )

            error_block = format_errors_for_retry(repair_parsed.diagnostics)

        log.error(
            "STRUCTURED_REPAIR: exhausted %d attempts — last_errors=[%s]",
            max_repair_attempts,
            "; ".join(d.suggestion[:60] for d in last_parse.diagnostics[:3]),
        )
        return StructuredResult(
            llm_response=llm_resp,
            parse_result=last_parse,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            attempts=1 + max_repair_attempts,
            repaired=False,
        )

    async def _http_call(self, payload: JsonDict) -> object:
        """POST to llama.cpp with retry. Returns parsed JSON response."""
        max_retries = self._config.max_http_retries
        base_delay = self._config.http_retry_base_s
        last_exc: Exception = LLMResponseError("no attempts made")

        for attempt in range(max_retries + 1):
            try:
                response = await self._client.post("/v1/chat/completions", json=payload)
                response.raise_for_status()
                try:
                    return response.json()
                except json.JSONDecodeError as exc:
                    raise LLMResponseError(f"LLM returned non-JSON body: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400:
                    raise LLMResponseError(
                        "Context overflow (400): prompt too large for model context window"
                    ) from exc
                last_exc = exc
            except (httpx.HTTPError, LLMResponseError) as exc:
                last_exc = exc

            if attempt < max_retries:
                delay = base_delay * (2**attempt) + random.uniform(0, base_delay * 0.5)
                log.warning(
                    "LLM_RETRY: attempt=%d/%d err=%s(%s) delay=%.1fs",
                    attempt + 1,
                    max_retries + 1,
                    type(last_exc).__name__,
                    str(last_exc)[:150],
                    delay,
                )
                await asyncio.sleep(delay)
        raise last_exc

    async def close(self) -> None:
        """Close the underlying httpx client."""
        await self._client.aclose()


class FixtureLLMClient:
    """Test adapter: returns canned JSON responses."""

    def __init__(self, responses: tuple[str, ...] = ()) -> None:
        self._responses = list(responses)
        self._call_count = 0

    async def complete(
        self,
        system: str,
        user: str,
        thinking_budget: int,
    ) -> LLMResponse:
        return self._next(system)

    async def complete_no_think(
        self,
        system: str,
        user: str,
    ) -> LLMResponse:
        return self._next(system)

    async def complete_structured(
        self,
        system: str,
        user: str,
        thinking_budget: int,
        parser: Callable[[str], ParseResult],
        *,
        max_repair_attempts: int = 2,
    ) -> StructuredResult:
        resp = self._next(system)
        pr = parser(resp.response_text)
        return StructuredResult(
            llm_response=resp,
            parse_result=pr,
            total_prompt_tokens=resp.prompt_tokens,
            total_completion_tokens=resp.completion_tokens,
            attempts=1,
            repaired=False,
        )

    def _next(self, system: str) -> LLMResponse:
        if self._call_count < len(self._responses):
            text = self._responses[self._call_count]
        else:
            text = '{"operations":[{"op":"continue"}]}'
        self._call_count += 1
        return LLMResponse(
            response_text=text,
            prompt_tokens=len(system) // 4,
            completion_tokens=len(text) // 4,
        )

    async def close(self) -> None:
        pass

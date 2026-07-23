"""LLM client: async HTTP to llama.cpp or vLLM reasoning server.

Single-turn stateless interface: ``complete(system, user, thinking_budget)``.
Supports two backends (selected via ``LLMServerConfig.backend``):

  - **llamacpp**: cache_prompt, max_tokens=-1, chat_template_kwargs for
    thinking control. Default.
  - **vllm**: model field required, reasoning handled server-side via
    --reasoning-parser (no chat_template_kwargs). Continuous batching.

Structured calls: ``complete_structured()`` validates against Pydantic schema
with retry+repair. Concurrency bounded via ``asyncio.Semaphore``.
Sole LLM I/O module. Real seam: HTTP (prod) + FixtureLLMClient (test).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time as _time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, cast

import httpx

from lethe.din.parse_json import format_errors_for_retry

if TYPE_CHECKING:
    from collections.abc import Callable

    from lethe.din.operations import ParseResult
    from lethe.din.schema import JsonDict

from lethe.config.config import LLMBackend, LLMServerConfig  # noqa: TCH001

log = logging.getLogger(__name__)

_THINK_RE: Final = re.compile(r"<think>([\s\S]*?)</think>", re.DOTALL)

_BPE_ARTIFACTS: Final = str.maketrans(
    {"\u0120": " ", "\u010a": "\n", "\u0109": "\t", "\u000d": "\r"}
)
"""GPT-2/Llama BPE token artifacts in decoded text.

Some vLLM + AWQ configurations emit raw BPE byte tokens instead of
decoded characters. Ġ (U+0120) = space, Ċ (U+010A) = newline."""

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
    """Extract (thinking, response_text) from reasoning model responses.

    Only falls back to reasoning/thinking when content is truly empty.
    Prevents extracting JSON-like drafts from the thinking block when
    the actual response is in content.
    """
    content = content.strip()
    reasoning = reasoning.strip()

    think = reasoning
    body = content or reasoning

    if body == think and think:
        body = _strip_think_tags(body)

    if not think:
        think, body = split_think_tags(body)

    extracted = _find_json_in(body)
    if not extracted and think:
        extracted = _find_json_in(think)
        if extracted:
            log.debug("JSON_FROM_THINKING: fell back to thinking block for JSON extraction")

    return think, extracted if extracted else body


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


_OPERATIONS_RE: Final = re.compile(r'\{\s*"operations"\s*:')
"""Anchor pattern: structured LLM responses always contain {"operations":...}."""


def _find_json_in(text: str) -> str:
    """Find the operations JSON object in text.

    Anchors to ``{"operations":`` to avoid extracting JSON-like drafts
    from the thinking block. Falls back to first ``{`` only when the
    anchor isn't found (non-structured responses).
    """
    text = text.strip()
    anchor = _OPERATIONS_RE.search(text)
    if anchor:
        return _extract_braced(text[anchor.start() :])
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
        if depth >= 3:
            log.warning(
                "JSON_TRUNCATION_SEVERE: %d unclosed braces — response too truncated to recover",
                depth,
            )
            return ""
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
    """Extract raw fields from /v1/chat/completions JSON (llama.cpp or vLLM).

    Returns (content, reasoning, prompt_tokens, completion_tokens).
    Reasoning field: tries ``reasoning_content`` (OpenAI convention) then
    ``reasoning`` (vLLM with --reasoning-parser). BPE artifacts cleaned.
    """
    root = _require_dict(data, "LLM response root")
    raw_choices = root.get("choices")
    if not isinstance(raw_choices, list) or not raw_choices:
        raise LLMResponseError("LLM returned no choices")
    first = _require_dict(raw_choices[0], "LLM choice")
    msg = _require_dict(first.get("message"), "LLM message")
    content = _str_val(msg, "content").translate(_BPE_ARTIFACTS)
    raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    reasoning = (raw_reasoning if isinstance(raw_reasoning, str) else "").translate(_BPE_ARTIFACTS)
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
        *,
        timeout_s: float = 0.0,
    ) -> LLMResponse: ...

    async def complete_structured(
        self,
        system: str,
        user: str,
        thinking_budget: int,
        parser: Callable[[str], ParseResult],
        *,
        guided_json_schema: JsonDict | None = None,
        max_repair_attempts: int = 2,
    ) -> StructuredResult: ...

    async def close(self) -> None: ...


class HttpLLMClient:
    """Production adapter: HTTP to llama.cpp or vLLM reasoning server.

    Backend-aware payload construction via ``_backend`` enum (from config).
    Concurrency bounded internally via semaphore (from config.max_concurrent).
    """

    _CB_TRIP_THRESHOLD: int = 3
    """Consecutive timeout/connection failures before circuit opens."""
    _CB_COOLDOWN_S: float = 60.0
    """Seconds to wait before retrying after circuit breaker trips."""

    def __init__(self, config: LLMServerConfig) -> None:
        self._config = config
        self._backend = config.backend
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=config.timeout_s,
        )
        self._sem = asyncio.Semaphore(config.max_concurrent)
        self._consecutive_failures: int = 0
        self._circuit_open_until: float = 0.0

    def _build_payload(self, system: str, user: str) -> JsonDict:
        """Build /v1/chat/completions payload, adapted per backend."""
        payload: JsonDict = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self._config.temperature,
            "top_k": self._config.top_k,
            "top_p": self._config.top_p,
            "presence_penalty": self._config.presence_penalty,
        }
        if self._backend is LLMBackend.VLLM:
            payload["model"] = self._config.llm_model
        else:
            payload["max_tokens"] = -1
            payload["cache_prompt"] = True
        return payload

    async def complete(
        self,
        system: str,
        user: str,
        thinking_budget: int,
        *,
        guided_json: JsonDict | None = None,
    ) -> LLMResponse:
        """Send a reasoning request with thinking budget.

        ``guided_json``: when set and backend is vLLM, constrains
        non-thinking output to the JSON schema via xgrammar guided
        decoding (~99% JSON validity at token level).
        """
        payload = self._build_payload(system, user)
        if self._backend is LLMBackend.VLLM:
            payload["max_tokens"] = thinking_budget + 16384
            if guided_json is not None:
                payload["guided_json"] = guided_json
        elif thinking_budget > 0:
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

    _NO_THINK_TIMEOUT_S: float = 30.0
    """Timeout for non-thinking calls (embed_text, goal reformulation).

    These generate a single short sentence — 2-5s typical. A 30s cap
    prevents waiting the full thinking timeout (1200s) on failures,
    which otherwise stalls the pipeline for 20+ minutes when multiple
    embed_text calls queue behind a dead LLM."""

    async def complete_no_think(
        self,
        system: str,
        user: str,
        *,
        timeout_s: float = 0.0,
    ) -> LLMResponse:
        """Send a request with thinking disabled.

        ``timeout_s=0`` (default) uses ``_NO_THINK_TIMEOUT_S`` (30s), suitable
        for short calls like embed_text / goal reformulation.  Callers that
        generate longer output (e.g. assembly composition) should pass an
        explicit higher timeout.
        """
        effective_timeout = timeout_s if timeout_s > 0 else self._NO_THINK_TIMEOUT_S
        payload = self._build_payload(system, user)
        if self._backend is LLMBackend.LLAMACPP:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif self._backend is LLMBackend.VLLM:
            payload["max_tokens"] = 4096
        async with self._sem:
            data = await self._http_call(payload, timeout_override=effective_timeout)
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
        guided_json_schema: JsonDict | None = None,
        max_repair_attempts: int = 2,
    ) -> StructuredResult:
        """Call LLM, parse+validate JSON, repair on failure.

        ``parser`` is a callable that validates raw LLM text and returns
        a ParseResult. Typically ``functools.partial(parse, snapshot=snap)``.
        This keeps llm/ independent of graph/ types.

        ``guided_json_schema``: when set and backend is vLLM, constrains
        output to the schema via xgrammar guided decoding (~99% JSON validity).

        On parse or validation failure, feeds back the diagnostic errors
        so the LLM can self-correct. Each repair attempt uses exponential
        backoff with jitter and sees the latest error context.
        """
        total_prompt = 0
        total_completion = 0

        llm_resp = await self.complete(
            system,
            user,
            thinking_budget,
            guided_json=guided_json_schema,
        )
        total_prompt += llm_resp.prompt_tokens
        total_completion += llm_resp.completion_tokens

        parse_result = parser(llm_resp.response_text)
        if parse_result.operations:
            if parse_result.diagnostics:
                log.info(
                    "STRUCTURED_PARTIAL: %d ops usable, %d dropped (first=%s)",
                    len(parse_result.operations),
                    len(parse_result.diagnostics),
                    parse_result.diagnostics[0].suggestion[:120],
                )
            return StructuredResult(
                llm_response=llm_resp,
                parse_result=parse_result,
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                attempts=1,
            )

        error_block = format_errors_for_retry(parse_result.diagnostics)
        if parse_result.diagnostics:
            log.warning(
                "STRUCTURED_PARSE_FAIL: n_diags=%d first=%s",
                len(parse_result.diagnostics),
                parse_result.diagnostics[0].suggestion[:200],
            )
            log.debug(
                "STRUCTURED_RAW_RESPONSE: len=%d preview=%s",
                len(llm_resp.response_text),
                repr(llm_resp.response_text[:500]),
            )

        last_parse = parse_result
        last_resp = llm_resp
        for attempt in range(1, max_repair_attempts + 1):
            delay = (2**attempt) * 0.5 + random.uniform(0, 0.25)
            await asyncio.sleep(delay)

            log.debug(
                "STRUCTURED_REPAIR_NO_THINK: attempt=%d/%d delay=%.1fs",
                attempt,
                max_repair_attempts,
                delay,
            )
            repair_user = f"{user}\n\n---\n\n{error_block}"
            _repair_t0 = _time.monotonic()
            try:
                repair_resp = await self.complete_no_think(
                    system,
                    repair_user,
                    timeout_s=self._config.timeout_s,
                )
                total_prompt += repair_resp.prompt_tokens
                total_completion += repair_resp.completion_tokens
            except (LLMResponseError, httpx.HTTPError) as exc:
                log.warning("STRUCTURED_REPAIR: LLM call failed: %s", exc)
                continue

            _repair_dt = _time.monotonic() - _repair_t0
            repair_parsed = parser(repair_resp.response_text)
            last_parse = repair_parsed
            last_resp = repair_resp
            if repair_parsed.operations:
                log.info(
                    "STRUCTURED_REPAIR: recovered %d ops on attempt %d (no_think, %.1fs)",
                    len(repair_parsed.operations),
                    attempt,
                    _repair_dt,
                )
                return StructuredResult(
                    llm_response=repair_resp,
                    parse_result=repair_parsed,
                    total_prompt_tokens=total_prompt,
                    total_completion_tokens=total_completion,
                    attempts=1 + attempt,
                )

            error_block = format_errors_for_retry(repair_parsed.diagnostics)

        log.error(
            "STRUCTURED_REPAIR: exhausted %d attempts — last_errors=[%s]",
            max_repair_attempts,
            "; ".join(d.suggestion[:60] for d in last_parse.diagnostics[:3]),
        )
        return StructuredResult(
            llm_response=last_resp,
            parse_result=last_parse,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            attempts=1 + max_repair_attempts,
        )

    async def _http_call(
        self, payload: JsonDict, *, timeout_override: float | None = None
    ) -> object:
        """POST to LLM server (llama.cpp or vLLM) with retry and circuit breaker.

        Circuit breaker: after ``_CB_TRIP_THRESHOLD`` consecutive timeout/network
        failures, the circuit opens for ``_CB_COOLDOWN_S`` seconds. During this
        window, calls **sleep until cooldown expires** then fall through to the
        normal retry loop.  This prevents the iterate loop from burning through
        8 dead-task attempts in 0.2 s when the LLM is temporarily down.
        Any successful call resets the counter.
        """
        now = _time.monotonic()
        if (
            self._consecutive_failures >= self._CB_TRIP_THRESHOLD
            and now < self._circuit_open_until
        ):
            remaining = self._circuit_open_until - now
            log.info(
                "LLM_CIRCUIT_COOLDOWN: %d consecutive failures — waiting %.0fs before retry",
                self._consecutive_failures,
                remaining,
            )
            await asyncio.sleep(remaining + 0.5)

        max_retries = self._config.max_http_retries
        base_delay = self._config.http_retry_base_s
        last_exc: Exception = LLMResponseError("no attempts made")

        for attempt in range(max_retries + 1):
            try:
                post_kw: dict[str, object] = {"json": payload}
                if timeout_override is not None:
                    post_kw["timeout"] = timeout_override
                response = await self._client.post(
                    "/v1/chat/completions",
                    **post_kw,  # type: ignore[arg-type]
                )
                response.raise_for_status()
                self._consecutive_failures = 0
                try:
                    return response.json()
                except json.JSONDecodeError as exc:
                    raise LLMResponseError(f"LLM returned non-JSON body: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400:
                    body = exc.response.text[:300]
                    log.error(
                        "CTX_OVERFLOW: 400 from %s — reduce context_ratio or "
                        "thinking budget. body=%s",
                        self._config.base_url,
                        body,
                    )
                    raise LLMResponseError(
                        f"Context overflow (400): prompt exceeds n_ctx={self._config.n_ctx}. "
                        f"Server: {body[:200]}"
                    ) from exc
                self._consecutive_failures += 1
                last_exc = exc
            except (httpx.HTTPError, LLMResponseError) as exc:
                self._consecutive_failures += 1
                last_exc = exc

            if attempt < max_retries:
                delay = base_delay * (2**attempt) + random.uniform(0, base_delay * 0.5)
                log.warning(
                    "LLM_RETRY: attempt=%d/%d err=%s(%s) delay=%.1fs consecutive_fails=%d",
                    attempt + 1,
                    max_retries + 1,
                    type(last_exc).__name__,
                    str(last_exc)[:150],
                    delay,
                    self._consecutive_failures,
                )
                await asyncio.sleep(delay)

        if self._consecutive_failures >= self._CB_TRIP_THRESHOLD:
            self._circuit_open_until = _time.monotonic() + self._CB_COOLDOWN_S
            log.error(
                "LLM_CIRCUIT_OPEN: %d consecutive failures — circuit open for %.0fs",
                self._consecutive_failures,
                self._CB_COOLDOWN_S,
            )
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
        *,
        timeout_s: float = 0.0,
    ) -> LLMResponse:
        return self._next(system)

    async def complete_structured(
        self,
        system: str,
        user: str,
        thinking_budget: int,
        parser: Callable[[str], ParseResult],
        *,
        guided_json_schema: JsonDict | None = None,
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

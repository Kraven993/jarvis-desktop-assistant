"""Gemini, via the ``google-genai`` SDK.

The default brain, because this laptop has no usable GPU and a 7B model on its CPU is
too slow and too unreliable at tool-calling to drive an agent loop. The free tier is
enough to develop against.

Two details worth knowing:

**Schema simplification.** Gemini accepts a subset of JSON Schema and returns a 400 on
keywords it does not recognise (``additionalProperties`` and ``default`` among them).
:func:`_simplify_schema` strips anything outside a conservative allowlist. Dropping
those constraints costs nothing, because :mod:`jarvis.tools.executor` validates the
model's arguments against the *full* schema locally before anything runs -- Gemini's
copy is a hint, not the enforcement.

**Automatic function calling is disabled.** The SDK will happily call Python functions
for you. It must not: every tool call in this system goes through the permission gate,
and a convenience feature that executes code behind the executor's back would be a hole
straight through it.

**Transient failures are retried.** ``gemini-flash-latest`` is a moving alias onto
whatever preview model is current, and under load it returns 503 UNAVAILABLE often
enough that a single unlucky request would otherwise fail a turn -- the same prompt
then "works on retry" seconds later, which looks like a prompt-specific bug and is not.
:meth:`complete` retries 503/500, and 429 when the server says the wait is short,
with exponential backoff. 400s, auth errors and malformed requests fail immediately.
"""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from typing import Any

from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.errors import ProviderError, ProviderUnavailable
from jarvis.tools.base import ToolCall

log = logging.getLogger("jarvis.providers.llm.gemini")

#: JSON Schema keywords Gemini reliably accepts. Everything else is stripped.
_SUPPORTED_SCHEMA_KEYS = frozenset(
    {"type", "description", "enum", "items", "properties", "required", "nullable", "format"}
)

#: How many times to re-send a request that failed for a transient reason.
_MAX_ATTEMPTS = 4

#: Base seconds for exponential backoff between attempts (1, 2, 4 ... plus jitter).
_BACKOFF_BASE = 1.0

#: A 429 is only retried when the server's advertised wait is at most this long.
#: A daily-quota 429 says "retry in 54s" -- pointless to sit on; a burst-limit 429
#: says "retry in 3s" -- worth waiting for.
_MAX_429_WAIT_S = 15.0


class GeminiLLM:
    """Adapter for Google's Gemini models."""

    name = "gemini"
    supports_tools = True
    #: Can be asked for JSON on a single call (Phase 10A). See `complete`.
    supports_json_mode = True
    #: Gemini's models are natively multimodal, and the installed SDK takes inline
    #: bytes through `types.Part.from_bytes`. Nothing here uploads to the File API:
    #: a screenshot is used once and should not outlive the request that asked about it.
    supports_vision = True

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-flash-latest",
        temperature: float = 0.4,
        max_output_tokens: int = 1536,
        timeout_s: float = 120.0,
    ) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderUnavailable(
                "the google-genai package is not installed",
                remediation='Install it with: pip install -e ".[gemini]"',
            ) from exc

        self.model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._client = genai.Client(
            api_key=api_key,
            http_options={"timeout": int(timeout_s * 1000)},  # SDK wants milliseconds
        )

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        """``json_mode`` asks Gemini itself for an ``application/json`` response.

        A request, not a guarantee: the answer meets the same parser and the same
        deterministic validator either way, because a provider saying "this is JSON" is
        a claim about formatting rather than about content.
        """
        from google.genai import types

        system_instruction, contents = _to_gemini_contents(messages, types)

        config_kwargs: dict[str, Any] = {
            "temperature": self._temperature,
            "max_output_tokens": self._max_output_tokens,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if tools:
            config_kwargs["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=tool["name"],
                            description=tool["description"],
                            # Built as a real Schema rather than handed over as a dict:
                            # a malformed schema then fails here, with a pydantic error
                            # naming the field, instead of as an opaque 400 from the API.
                            parameters=types.Schema(**_simplify_schema(tool["parameters"])),
                        )
                        for tool in tools
                    ]
                )
            ]
            # See the module docstring: the executor owns tool execution, not the SDK.
            config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )

        if json_mode and not tools:
            # Gemini will not combine a JSON mime type with function declarations, and
            # a structured proposal never offers tools anyway -- the planner decides what
            # to do, it does not do it. Guarded rather than assumed, so a future caller
            # that passes both gets ordinary behaviour instead of a 400.
            config_kwargs["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_kwargs)
        response = await self._generate_with_retry(contents, config)
        return _from_gemini_response(response)

    async def _generate_with_retry(self, contents: Any, config: Any) -> Any:
        """Send the request, retrying transient failures with backoff.

        A 503 or 500 is the server having a bad moment; re-sending the identical
        request usually works. A 429 is retried only when the server's own
        ``retryDelay`` is short (a burst limit), not when it is a daily-quota wall.
        Everything else -- 400, auth, a malformed request -- is a fault this retry
        loop cannot fix, so it is raised on the first attempt.
        """
        last_exc: Exception | None = None
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                return await self._client.aio.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as exc:
                last_exc = exc
                wait = _retry_after_seconds(exc)
                if wait is None or attempt == _MAX_ATTEMPTS:
                    break
                delay = wait if wait > 0 else _BACKOFF_BASE * (2 ** (attempt - 1))
                delay += random.uniform(0, 0.4)  # jitter, so parallel clients desync
                log.warning(
                    "gemini request failed (attempt %d/%d), retrying in %.1fs: %s",
                    attempt, _MAX_ATTEMPTS, delay, _one_line(exc),
                )
                await asyncio.sleep(delay)

        log.warning("gemini request failed: %s", last_exc)
        raise ProviderError(
            f"Gemini request failed: {last_exc}",
            remediation=(
                "Check GEMINI_API_KEY and your connection. If this is a quota error, "
                "wait, or switch provider with --llm ollama."
            ),
        ) from last_exc


def _one_line(exc: Exception) -> str:
    """First line of an exception message -- Gemini's 429 body is a paragraph."""
    return str(exc).splitlines()[0][:200]


def _retry_after_seconds(exc: Exception) -> float | None:
    """How long to wait before retrying, or ``None`` if this error is not retriable.

    ``0.0`` means "retriable, but the server gave no delay -- use backoff".
    A positive value is the server's own advertised wait.
    """
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc)

    # 503 UNAVAILABLE / 500 INTERNAL: transient, no useful delay from the server.
    if code in (500, 503) or "UNAVAILABLE" in text or "INTERNAL" in text:
        return 0.0

    # 429 RESOURCE_EXHAUSTED: retry only if the advertised wait is short.
    if code == 429 or "RESOURCE_EXHAUSTED" in text:
        wait = _parse_retry_delay(exc)
        if wait is not None and wait <= _MAX_429_WAIT_S:
            return wait
        return None  # daily-quota wall -- sitting on it for a minute helps nobody

    return None


def _parse_retry_delay(exc: Exception) -> float | None:
    """Pull ``retryDelay`` out of a Google API error, in seconds."""
    import re

    # The SDK sometimes exposes structured details; fall back to the message text.
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        for item in details.get("error", {}).get("details", []):
            if "RetryInfo" in item.get("@type", ""):
                raw = str(item.get("retryDelay", "")).rstrip("s")
                digits = re.match(r"[\d.]+", raw)
                if digits:
                    return float(digits.group())

    match = re.search(r"[Rr]etry (?:in|after) ([\d.]+)s", str(exc))
    return float(match.group(1)) if match else None


def _to_gemini_contents(messages: list[Message], types: Any) -> tuple[str, list[Any]]:
    """Translate our messages into (system_instruction, contents).

    Gemini takes the system prompt out of band rather than as a first message, and
    names the assistant role "model".
    """
    system_parts: list[str] = []
    contents: list[Any] = []
    # Calls in this history that Gemini did not make, and so cannot be handed back to it
    # as function calls. See the `provider_token is None` branch below.
    unsigned: set[str] = set()

    for message in messages:
        if message.role == "system":
            system_parts.append(message.content)
        elif message.role == "user":
            parts: list[Any] = []
            if message.content:
                parts.append(types.Part(text=message.content))
            for image in message.images:
                # Inline bytes rather than a File API upload. The whole request has to
                # stay under Google's inline ceiling, which is why the vision layer
                # bounds image size before anything reaches here -- but a screenshot is
                # a one-shot observation, and uploading it would leave a copy on
                # Google's side of a picture of somebody's screen.
                parts.append(
                    types.Part.from_bytes(data=image.data, mime_type=image.mime_type)
                )
            contents.append(
                types.Content(role="user", parts=parts or [types.Part(text="")])
            )
        elif message.role == "assistant":
            parts = []
            if message.content:
                parts.append(types.Part(text=message.content))
            for call in message.tool_calls:
                if call.provider_token is None:
                    # This call did not come from Gemini. The router fell back to another
                    # provider earlier in the same conversation, and that adapter attaches
                    # no signature -- so there is nothing to send back, and Gemini rejects
                    # an unsigned `functionCall` part outright:
                    #   400 INVALID_ARGUMENT -- "Function call is missing a
                    #   thought_signature in functionCall parts"
                    # That is a failed *request*, not a model reasoning less well: the
                    # whole turn dies, which is how a mid-task provider switch used to
                    # end a task that was going perfectly well. Found by the Phase 10A
                    # convergence benchmark, where it was the single largest cause of
                    # lost attempts.
                    #
                    # So the call is rendered as text instead, and its result is rendered
                    # as text on the following turn (the `unsigned` set below). The
                    # history stays truthful about what was called and what came back,
                    # and Gemini accepts it. Deliberately *not* a fabricated signature:
                    # the field is opaque provider state, and inventing a value is both
                    # dishonest and something Gemini would reject anyway.
                    unsigned.add(call.id)
                    parts.append(types.Part(text=f"[called {call.name}]"))
                    continue
                # The signature must travel back attached to the very part it came from.
                # Gemini's thinking models bind reasoning state to each function call and
                # reject the follow-up request outright without it, which makes every
                # tool-using turn fail on its second request -- i.e. the moment a tool
                # result comes back.
                part = types.Part(
                    function_call=types.FunctionCall(name=call.name, args=call.arguments)
                )
                part.thought_signature = call.provider_token
                parts.append(part)
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif message.role == "tool":
            if message.tool_call_id in unsigned:
                # The call this answers was rendered as text, so its result has to be too
                # -- a `functionResponse` with no `functionCall` to match is the same 400
                # from the other direction.
                label = message.tool_name or "tool"
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part(text=f"[{label} returned] {message.content}")],
                    )
                )
                continue
            # Gemini carries function results on a user-role turn.
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=message.tool_name or "tool",
                            response={"result": message.content},
                        )
                    ],
                )
            )

    return "\n\n".join(system_parts), contents


def _from_gemini_response(response: Any) -> LLMResponse:
    """Pull text and function calls out of a Gemini response.

    Written defensively: a blocked or empty candidate list is a normal outcome (safety
    filters, quota), not an exception, and it must not crash the turn.
    """
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    finish_reason = "stop"

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        candidate = candidates[0]
        finish_reason = str(getattr(candidate, "finish_reason", "stop") or "stop")
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            function_call = getattr(part, "function_call", None)
            if function_call is not None and getattr(function_call, "name", None):
                tool_calls.append(
                    ToolCall(
                        id=uuid.uuid4().hex[:8],  # Gemini does not supply call ids
                        name=function_call.name,
                        arguments=dict(getattr(function_call, "args", None) or {}),
                        # Carried, never inspected. Required verbatim on the next request.
                        provider_token=getattr(part, "thought_signature", None),
                    )
                )
            elif getattr(part, "thought", False):
                # A thinking summary, not an answer. Including it would have JARVIS
                # speak its own reasoning aloud.
                continue
            elif getattr(part, "text", None):
                text_parts.append(part.text)

    usage: dict[str, Any] = {}
    metadata = getattr(response, "usage_metadata", None)
    if metadata is not None:
        usage = {
            "prompt_tokens": getattr(metadata, "prompt_token_count", None),
            "output_tokens": getattr(metadata, "candidates_token_count", None),
        }

    return LLMResponse(
        text="".join(text_parts).strip(),
        tool_calls=tuple(tool_calls),
        finish_reason=finish_reason,
        usage=usage,
    )


def _simplify_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively strip JSON Schema keywords Gemini rejects. See the module docstring."""
    simplified: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _SUPPORTED_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            simplified[key] = {
                prop: _simplify_schema(sub) for prop, sub in value.items() if isinstance(sub, dict)
            }
        elif key == "items" and isinstance(value, dict):
            simplified[key] = _simplify_schema(value)
        else:
            simplified[key] = value
    return simplified

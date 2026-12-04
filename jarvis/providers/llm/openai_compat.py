"""One adapter for every provider that speaks OpenAI's chat-completions shape.

Groq, OpenRouter and Cloudflare Workers AI all expose `/chat/completions` with the same
request and response bodies. Writing three adapters would mean writing the same message
translation, the same tool-schema conversion, the same error classification and the same
retry loop three times, and then fixing each bug three times. So there is one adapter and
three small configurations of it.

What actually differs between them is captured in :class:`Endpoint`: the base URL, how
the account is identified, and which extra headers the provider wants. Everything else is
the same protocol.

**Tool calls are translated, never executed.** The adapter converts JARVIS's neutral tool
declarations into OpenAI function schemas on the way out and converts the model's
`tool_calls` back into :class:`~jarvis.tools.base.ToolCall` on the way in. It never runs
one: execution belongs to the executor, behind the permission gate, and an adapter that
called a function would be a hole straight through it.

**Rate-limit headers are surfaced, not swallowed.** A 429, and the `x-ratelimit-*` headers
that come with a success, are handed to the caller through :class:`ProviderRateLimited`
and :attr:`OpenAICompatibleLLM.last_rate_limit` so the router can learn a provider's real
limits rather than trusting a number in a document.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from jarvis.providers.llm import retry as retry_policy
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.errors import ProviderError, ProviderUnavailable
from jarvis.tools.base import ToolCall

log = logging.getLogger("jarvis.providers.llm.openai_compat")

#: Response headers worth keeping. An allow-list: a provider's headers can carry
#: anything, and copying them wholesale into runtime state risks logging something that
#: was never meant to be kept.
_RATE_LIMIT_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "retry-after",
)


class ProviderRateLimited(ProviderError):
    """The provider said no, for now. Distinct from a failure.

    The router treats this differently from a broken model: nothing is wrong with the
    model, the quota is spent or the burst was too fast, and the right response is to
    ask somebody else rather than to mark it unhealthy forever.
    """

    def __init__(self, message: str, *, retry_after_s: float | None = None, **kw: Any) -> None:
        super().__init__(message, **kw)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class Endpoint:
    """Everything that differs between one OpenAI-compatible provider and another."""

    name: str
    base_url: str
    api_key: str
    #: Sent alongside Authorization. OpenRouter asks for referer/title attribution
    #: headers; the others want nothing.
    extra_headers: dict[str, str] = field(default_factory=dict)
    #: Some providers reject `parallel_tool_calls`, some reject `response_format`.
    #: Named rather than sniffed, because discovering it from a 400 mid-turn is a
    #: failed turn.
    supports_response_format: bool = True

    def url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }

    def __repr__(self) -> str:
        """Never let an API key into a traceback."""
        return f"Endpoint(name={self.name!r}, base_url={self.base_url!r}, api_key=<set>)"

    __str__ = __repr__


class OpenAICompatibleLLM:
    """Adapter for any provider speaking OpenAI's chat-completions API."""

    supports_tools = True
    #: This adapter can be asked for JSON on a *single* call (Phase 10A). Opt-in and
    #: read by the router, because no adapter accepts unknown keyword arguments -- so a
    #: caller has to know which ones understand the request before making it. A provider
    #: that rejects `response_format` is excluded by `Endpoint.supports_response_format`
    #: below, which is named per provider rather than discovered from a 400 mid-turn.
    supports_json_mode = True

    def __init__(
        self,
        endpoint: Endpoint,
        model: str,
        *,
        temperature: float = 0.4,
        max_output_tokens: int = 1536,
        timeout_s: float = 120.0,
        supports_vision: bool = False,
        response_format: dict[str, Any] | None = None,
    ) -> None:
        self._endpoint = endpoint
        self.name = endpoint.name
        self.model = model
        self.supports_vision = supports_vision
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._timeout_s = timeout_s
        self._response_format = response_format
        #: The most recent rate-limit headers seen, for the health tracker to read.
        self.last_rate_limit: dict[str, str] = {}

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        """``json_mode`` asks the provider itself to emit a JSON object.

        Keyword-only and defaulted off, so every existing caller is unchanged. It is a
        *request*, never a guarantee: the answer still goes through the same parser and
        the same deterministic validator, because a provider saying "this is JSON" is a
        claim about formatting and not about content. Nothing downstream trusts a
        response more for having arrived this way.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_to_openai_message(m, self.supports_vision) for m in messages],
            "temperature": self._temperature,
            "max_tokens": self._max_output_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["parameters"],
                    },
                }
                for tool in tools
            ]
            payload["tool_choice"] = "auto"
        response_format = self._response_format
        if json_mode and not response_format:
            # The plain object mode, not a schema: every provider here understands
            # `json_object`, while per-provider JSON *schema* support varies and getting
            # it wrong is a 400 in the middle of a turn.
            response_format = {"type": "json_object"}
        if response_format and self._endpoint.supports_response_format:
            payload["response_format"] = response_format

        body = await self._post_with_retry(payload)
        return _from_openai_body(body)

    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send the request, retrying only what a retry can fix."""
        url = self._endpoint.url("chat/completions")
        last: Exception | None = None

        for attempt in range(1, retry_policy.MAX_ATTEMPTS + 1):
            try:
                async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                    response = await client.post(
                        url, json=payload, headers=self._endpoint.headers()
                    )
            except httpx.ConnectError as exc:
                raise ProviderUnavailable(
                    f"cannot reach {self.name} at {self._endpoint.base_url}",
                    remediation="Check your connection, or disable this provider in "
                    f"[router.{self.name}].",
                ) from exc
            except httpx.TimeoutException as exc:
                last = exc
                if attempt == retry_policy.MAX_ATTEMPTS:
                    break
                await retry_policy.sleep(retry_policy.backoff(attempt))
                continue
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"{self.name} request failed: {retry_policy.one_line(exc)}"
                ) from exc

            self._remember_rate_limits(response)

            if response.status_code == 200:
                try:
                    body = dict(response.json())
                except (ValueError, TypeError) as exc:
                    # A 200 whose body is not JSON is a real failure mode for
                    # aggregators returning an HTML error page through a CDN.
                    raise ProviderError(
                        f"{self.name} returned a malformed response body."
                    ) from exc
                _raise_if_error_body(self.name, self.model, body)
                return body

            decision = retry_policy.classify_status(
                response.status_code,
                retry_policy.parse_retry_after(response.headers.get("retry-after"))
                or _retry_after_from_body(response),
                attempt,
            )
            detail = _error_detail(response)

            if decision.rate_limited and not decision.retry:
                raise ProviderRateLimited(
                    f"{self.name} rate limit reached for {self.model}: {detail}",
                    retry_after_s=retry_policy.parse_retry_after(
                        response.headers.get("retry-after")
                    ),
                    remediation="JARVIS will try another model.",
                )
            if not decision.retry or attempt == retry_policy.MAX_ATTEMPTS:
                raise _fatal_error(self.name, self.model, response.status_code, detail)

            log.warning(
                "%s %s failed (attempt %d/%d), retrying in %.1fs: %s",
                self.name, self.model, attempt, retry_policy.MAX_ATTEMPTS,
                decision.delay_s, detail,
            )
            await retry_policy.sleep(decision.delay_s)

        raise ProviderError(
            f"{self.name} did not respond within {self._timeout_s:.0f}s.",
            remediation="Raise llm.request_timeout_s, or let the router try another model.",
        ) from last

    def _remember_rate_limits(self, response: httpx.Response) -> None:
        seen = {
            name: response.headers[name]
            for name in _RATE_LIMIT_HEADERS
            if name in response.headers
        }
        if seen:
            self.last_rate_limit = seen



def _raise_if_error_body(provider: str, model: str, body: dict[str, Any]) -> None:
    """Catch a failure wearing a 200.

    Aggregators do this. OpenRouter answers `200 OK` with
    ``{"error": {"message": "Upstream error from Nvidia: Service temporarily
    overloaded", "code": 502}}`` -- the HTTP layer succeeded and the generation did not.

    Left unhandled it is worse than a 500, because the body parses, `choices` is absent,
    and the caller receives an empty completion. A benchmark then records that as a
    *genuine* answer scored zero, which is how a provider outage turns into a permanent
    verdict that a model is bad. So an error object in a 200 is raised as the failure it
    is, and a 429 hiding in one is raised as a rate limit so the router routes around it
    rather than marking the model unhealthy.
    """
    error = body.get("error")
    if not isinstance(error, dict):
        return

    message = str(error.get("message") or "provider error")
    code = error.get("code")
    metadata = error.get("metadata")
    if isinstance(metadata, dict) and metadata.get("raw"):
        message = f"{message}: {str(metadata['raw'])[:200]}"

    if str(code) == "429" or "rate-limited" in message.lower() or "rate limit" in message.lower():
        raise ProviderRateLimited(
            f"{provider} rate limit reached for {model}: {retry_policy.one_line(message)}",
            remediation="JARVIS will try another model.",
        )
    raise ProviderError(
        f"{provider} failed for {model}: {retry_policy.one_line(message)}",
        remediation="The upstream provider returned an error inside a 200 response.",
    )


def _fatal_error(provider: str, model: str, status: int, detail: str) -> ProviderError:
    """Turn a non-retriable status into an error that says what to do about it."""
    if status in (401, 403):
        # A 403 means two very different things, and telling someone to check a key that
        # is perfectly fine is worse than saying nothing.
        if "not available on" in detail or "upgrade" in detail.lower():
            return ProviderUnavailable(
                f"{provider} does not offer {model} on this plan.",
                remediation="Run `jarvis models refresh` so the registry stops offering it.",
            )
        return ProviderUnavailable(
            f"{provider} rejected the credentials.",
            remediation=f"Check {provider.upper()}_API_KEY in .env.",
        )
    if status == 404:
        return ProviderUnavailable(
            f"{provider} has no model {model!r}.",
            remediation="Run `jarvis models refresh` to re-read the provider's catalogue.",
        )
    return ProviderError(f"{provider} returned {status}: {detail}")


def _error_detail(response: httpx.Response) -> str:
    """A short, safe description of an error body.

    Bounded and single-line: provider error bodies embed whole quota tables, and one of
    them is not something to paste into a log.
    """
    try:
        body = response.json()
    except (ValueError, TypeError):
        return retry_policy.one_line(response.text)
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return retry_policy.one_line(str(error.get("message") or error))
    if isinstance(body, dict) and body.get("errors"):
        # Cloudflare's envelope: {"success": false, "errors": [{"message": ...}]}
        first = body["errors"][0] if body["errors"] else {}
        if isinstance(first, dict):
            return retry_policy.one_line(str(first.get("message") or first))
    return retry_policy.one_line(response.text)


def _retry_after_from_body(response: httpx.Response) -> float | None:
    """Some providers put the wait in the message rather than in a header."""
    try:
        return retry_policy.parse_retry_after(_error_detail(response))
    except Exception:  # pragma: no cover - defensive; this is a best-effort read
        return None


def _to_openai_message(message: Message, supports_vision: bool) -> dict[str, Any]:
    """Translate one JARVIS message into OpenAI's shape.

    Images become the `content` parts array only when the adapter declares vision. A
    provider that cannot see gets plain text rather than a parts array it would reject
    -- and the vision service refuses such a model long before this point anyway, so
    reaching here with images and no vision means something upstream is wrong and the
    text is the safer thing to send.
    """
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id or "",
            "content": message.content,
        }

    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            # Empty string rather than null. `null` is valid OpenAI and Groq accepts it,
            # but Cloudflare's schema validation rejects the whole request with a
            # `oneOf ... not met` error -- so every tool-using scenario failed there for
            # a reason that had nothing to do with the model.
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ],
        }

    if message.role == "user" and message.images and supports_vision:
        parts: list[dict[str, Any]] = []
        if message.content:
            parts.append({"type": "text", "text": message.content})
        for image in message.images:
            import base64

            encoded = base64.b64encode(image.data).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image.mime_type};base64,{encoded}"},
                }
            )
        return {"role": "user", "content": parts}

    return {"role": message.role, "content": message.content}


def _from_openai_body(body: dict[str, Any]) -> LLMResponse:
    """Read one chat completion back into JARVIS's shape."""
    choices = body.get("choices") or []
    if not choices:
        return LLMResponse(text="", finish_reason="empty", usage=_usage(body))

    choice = choices[0] or {}
    message = choice.get("message") or {}
    tool_calls: list[ToolCall] = []

    for raw in message.get("tool_calls") or []:
        function = (raw or {}).get("function") or {}
        name = function.get("name")
        if not name:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                # A model that emits unparseable arguments has failed this call, but
                # the turn can continue: the executor rejects an empty argument object
                # against the tool's schema and tells the model what was wrong.
                log.warning("model returned unparseable tool arguments for %s", name)
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        tool_calls.append(
            ToolCall(
                id=str(raw.get("id") or uuid.uuid4().hex[:8]),
                name=str(name),
                arguments=dict(arguments),
            )
        )

    content = message.get("content")
    if isinstance(content, list):
        # A few providers answer with a parts array even for plain text.
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )

    return LLMResponse(
        text=str(content or "").strip(),
        tool_calls=tuple(tool_calls),
        finish_reason=str(choice.get("finish_reason") or "stop"),
        usage=_usage(body),
    )


def _usage(body: dict[str, Any]) -> dict[str, Any]:
    usage = body.get("usage") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


__all__ = ["Endpoint", "OpenAICompatibleLLM", "ProviderRateLimited"]

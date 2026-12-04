"""A deterministic LLM that needs no key, no network and no model file.

Two jobs, both real:

  * **tests** -- ``ScriptedLLM([...])`` returns queued responses in order, so the agent
    loop, the executor and the permission gate can be exercised exactly;
  * **first run** -- ``RuleBasedLLM`` recognises a handful of phrasings and issues real
    tool calls, so ``jarvis chat --llm scripted`` proves the whole loop works before you
    have signed up for anything.

``RuleBasedLLM`` is pattern matching and says so. It is not pretending to reason, and
it is never the default.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, ClassVar

from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.errors import ProviderError
from jarvis.tools.base import ToolCall


class ScriptedLLM:
    """Replays a fixed list of responses. Test double."""

    name = "scripted"
    supports_tools = True
    supports_vision = False

    def __init__(self, responses: list[LLMResponse], model: str = "scripted") -> None:
        self.model = model
        self._responses = list(responses)
        #: Every call's messages, so tests can assert on what the loop actually sent.
        self.calls: list[list[Message]] = []

    async def complete(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise ProviderError(
                "ScriptedLLM ran out of queued responses",
                remediation="Queue one response per expected agent iteration.",
            )
        return self._responses.pop(0)


class RuleBasedLLM:
    """Keyword routing to real tool calls, for a keyless first run.

    Deliberately small. If it does not recognise the input it says so plainly rather
    than improvising, because a fake that bluffs is worse than one that admits its
    limits.
    """

    name = "scripted"
    supports_tools = True
    supports_vision = False

    # (pattern, tool name)
    _RULES: ClassVar[list[tuple[re.Pattern[str], str]]] = [
        (re.compile(r"\b(time|date|day|today|clock)\b", re.I), "get_time"),
        (re.compile(r"\b(system|memory|ram|disk|cpu|specs?)\b", re.I), "system_info"),
    ]

    def __init__(self, model: str = "rule-based") -> None:
        self.model = model

    async def complete(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        available = {tool["name"] for tool in (tools or [])}
        last_user = next(
            (message for message in reversed(messages) if message.role == "user"), None
        )

        # A tool message means we were called back with a result: report it and stop.
        if messages and messages[-1].role == "tool":
            return LLMResponse(text=_unwrap_tool_output(messages[-1].content))

        text = last_user.content if last_user else ""
        for pattern, tool_name in self._RULES:
            if tool_name in available and pattern.search(text):
                return LLMResponse(
                    tool_calls=(
                        ToolCall(id=uuid.uuid4().hex[:8], name=tool_name, arguments={}),
                    ),
                    finish_reason="tool_calls",
                )

        return LLMResponse(
            text=(
                "I am running on the scripted provider, which only recognises questions "
                "about the time or this machine's specifications. Set GEMINI_API_KEY, or "
                "point me at Ollama, for anything more interesting."
            )
        )


_TOOL_OUTPUT_RE = re.compile(
    r"--- BEGIN TOOL OUTPUT \(.*?\) ---\n(.*?)\n--- END TOOL OUTPUT ---", re.S
)


def _unwrap_tool_output(framed: str) -> str:
    """Pull the payload out of the untrusted-content wrapper.

    A real model reads the framing, understands the content is data, and paraphrases
    it. This one is not a model, so it unwraps the block itself -- otherwise it would
    read the safety notice aloud, which is both absurd and unhelpful.
    """
    match = _TOOL_OUTPUT_RE.search(framed)
    return (match.group(1) if match else framed).strip()

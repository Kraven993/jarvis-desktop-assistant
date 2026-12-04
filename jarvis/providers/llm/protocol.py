"""The LLM seam.

A ``Protocol`` rather than a base class, so an adapter is anything with the right
shape and a test double is a fifteen-line class that inherits nothing. Swapping brains
is meant to be a configuration change, not a refactor.

The message shape here is deliberately the *lowest common denominator* of Gemini,
Ollama and the OpenAI-compatible APIs: a role, some text, optional tool calls, and a
way to attach a tool's answer to the call that asked for it. Adapters translate to and
from their vendor's shape; nothing above this layer ever sees a vendor type.

Streaming is not in this protocol yet. It is Phase 2 work, and it only pays off
together with sentence-chunked speech synthesis -- declaring a ``stream()`` method now
that nothing calls would be an interface pretending to be a feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from jarvis.tools.base import ToolCall

Role = Literal["system", "user", "assistant", "tool"]


#: Image formats every vision-capable provider in scope accepts. An allow-list, so a
#: format nobody verified cannot arrive by accident.
IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})


@dataclass(frozen=True)
class ImagePart:
    """One image attached to a message.

    Bytes rather than a path, deliberately. A path in a message is a filesystem read
    performed by whichever adapter happens to receive it, at a point with no sandbox --
    so the only thing that crosses this seam is data somebody already decided to send.
    """

    data: bytes
    mime_type: str = "image/png"
    #: What the image is, for logs and errors. Never the model's instructions.
    label: str = "screenshot"

    def __repr__(self) -> str:
        """Never dump image bytes into a traceback or a log line."""
        return f"ImagePart(label={self.label!r}, mime={self.mime_type}, bytes={len(self.data)})"

    __str__ = __repr__


@dataclass(frozen=True)
class Message:
    """One entry in the conversation sent to the model."""

    role: Role
    content: str = ""
    #: Present on assistant messages when the model wants to call tools.
    tool_calls: tuple[ToolCall, ...] = ()
    #: Present on tool messages: which call this answers.
    tool_call_id: str | None = None
    tool_name: str | None = None
    #: Images on a user message. Empty for every ordinary turn, so a provider that
    #: cannot see them never has to care -- and the agent loop is untouched by vision
    #: existing at all.
    images: tuple[ImagePart, ...] = ()


@dataclass(frozen=True)
class LLMResponse:
    """What came back.

    ``text`` and ``tool_calls`` are not exclusive: some models narrate before acting.
    The agent loop treats any non-empty ``tool_calls`` as "not finished yet".
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class LLMProvider(Protocol):
    """A brain."""

    name: str
    model: str
    supports_tools: bool
    #: Whether this adapter can see images on a message. Declared rather than assumed:
    #: an adapter that silently dropped them would make a vision result that was never
    #: looked at indistinguishable from one that was.
    supports_vision: bool

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Produce one response.

        ``tools`` are provider-neutral declarations from
        :meth:`jarvis.tools.registry.ToolRegistry.schemas`; the adapter converts them.

        Raises :class:`~jarvis.runtime.errors.ProviderError` on a genuine failure, and
        :class:`~jarvis.runtime.errors.ProviderUnavailable` when the provider could not
        start at all, so callers can distinguish "try again" from "try something else".
        """
        ...


class JsonCapableLLM(Protocol):
    """An adapter that can additionally be asked, on a *single* call, for JSON.

    A separate protocol rather than an optional argument on :class:`LLMProvider`,
    because widening that signature would make every existing adapter and every
    fifteen-line test double wrong until it grew a parameter it has no use for. Here,
    the ones that can say so do, and nothing else changes.

    ``supports_json_mode`` is the declaration a caller checks before making the request:
    Python has no way to ask a function whether it would accept a keyword, so an adapter
    that cannot must be identifiable *before* the call rather than by the ``TypeError``
    that follows it.

    Asking is not trusting. The provider is being told what shape to emit, not being
    given authority over what it may say -- the answer meets the same parser and the
    same deterministic validation either way.
    """

    supports_json_mode: bool

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        ...

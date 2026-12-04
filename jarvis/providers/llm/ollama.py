"""Ollama, over its HTTP API.

The local option. Included from day one so the trade-off is something you can measure
rather than take on faith -- on this machine (Ryzen 5 5500U, no usable GPU) expect
roughly 4-7 tokens per second from a 7B model at Q4, and expect tool-calling to be
noticeably less reliable than Gemini's. It is genuinely useful for offline chat, and
genuinely frustrating for multi-step tasks.

Spoken to with plain ``httpx`` rather than the ``ollama`` package: the API is two
endpoints, and this keeps a dependency out of the tree for no loss.

Tool support depends on the *model*, not on Ollama. ``qwen2.5``, ``llama3.1`` and
``mistral-nemo`` handle tools; many others silently ignore the ``tools`` field and
answer in prose. The agent loop copes -- it treats a text-only reply as a final answer
-- but a model that ignores tools cannot do agentic work.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import httpx

from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.errors import ProviderError, ProviderUnavailable
from jarvis.tools.base import ToolCall

log = logging.getLogger("jarvis.providers.llm.ollama")


class OllamaLLM:
    """Adapter for a local Ollama server."""

    name = "ollama"
    supports_tools = True  # subject to the model; see the module docstring
    #: Can be asked for JSON on a single call (Phase 10A). See `complete`.
    supports_json_mode = True
    #: Off. Ollama *can* serve vision models (llava, qwen2-vl), but this adapter does
    #: not translate images and the machine JARVIS runs on has no usable GPU -- a
    #: vision model here would be slow enough to be useless for verification. Declared
    #: false rather than left ambiguous, so the vision service refuses cleanly instead
    #: of sending pictures that get silently dropped.
    supports_vision = False

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        host: str = "http://127.0.0.1:11434",
        temperature: float = 0.4,
        max_output_tokens: int = 1536,
        timeout_s: float = 120.0,
    ) -> None:
        self.model = model
        self._host = host.rstrip("/")
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._timeout_s = timeout_s

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        """``json_mode`` sets Ollama's own ``format: json``.

        A request, not a guarantee -- the answer still meets the same parser and the same
        deterministic validator.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_to_ollama_message(message) for message in messages],
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_output_tokens,
            },
        }
        if json_mode and not tools:
            # Ollama's own JSON mode. Withheld when tools are offered: a structured
            # proposal never offers them, and combining the two is not something every
            # local model handles the same way.
            payload["format"] = "json"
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

        try:
            async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                response = await client.post(f"{self._host}/api/chat", json=payload)
                response.raise_for_status()
                body = response.json()
        except httpx.ConnectError as exc:
            raise ProviderUnavailable(
                f"cannot reach Ollama at {self._host}",
                remediation=(
                    "Install Ollama from https://ollama.com, then start it and run: "
                    f"ollama pull {self.model}"
                ),
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            remediation = (
                f"Run: ollama pull {self.model}"
                if exc.response.status_code == 404
                else "Check the Ollama server logs."
            )
            raise ProviderError(
                f"Ollama returned {exc.response.status_code}: {detail}",
                remediation=remediation,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Ollama request failed: {exc}",
                remediation=(
                    "A local model on this CPU can be slow; "
                    "try raising llm.request_timeout_s."
                ),
            ) from exc

        return _from_ollama_body(body)


def _to_ollama_message(message: Message) -> dict[str, Any]:
    """Translate one message to Ollama's chat format."""
    if message.role == "tool":
        entry: dict[str, Any] = {"role": "tool", "content": message.content}
        if message.tool_name:
            entry["tool_name"] = message.tool_name
        return entry

    entry = {"role": message.role, "content": message.content}
    if message.tool_calls:
        entry["tool_calls"] = [
            {"function": {"name": call.name, "arguments": call.arguments}}
            for call in message.tool_calls
        ]
    return entry


def _from_ollama_body(body: dict[str, Any]) -> LLMResponse:
    message = body.get("message") or {}
    tool_calls: list[ToolCall] = []

    for raw in message.get("tool_calls") or []:
        function = raw.get("function") or {}
        name = function.get("name")
        if not name:
            continue
        arguments = function.get("arguments")
        # Some models emit arguments as a JSON string rather than an object.
        if isinstance(arguments, str):
            import json

            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                log.warning("model returned unparseable tool arguments for %s", name)
                arguments = {}
        tool_calls.append(
            ToolCall(id=uuid.uuid4().hex[:8], name=name, arguments=dict(arguments or {}))
        )

    return LLMResponse(
        text=str(message.get("content") or "").strip(),
        tool_calls=tuple(tool_calls),
        finish_reason=str(body.get("done_reason") or "stop"),
        usage={
            "prompt_tokens": body.get("prompt_eval_count"),
            "output_tokens": body.get("eval_count"),
        },
    )

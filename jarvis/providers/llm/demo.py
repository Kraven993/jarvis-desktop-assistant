"""The offline demonstration model: keyword routing to real local tools, and says so.

For showing JARVIS where there is no internet (so no language model) -- a classroom, a
lab, a hall with captive Wi-Fi. Everything around it is the real system: the voice
pipeline (Whisper, wake word, Kokoro speech), the agent loop, the permission broker and
its approval dialog, the executor, the audit log and the memory store. Only the
*reasoning* is replaced, by pattern matching, and the interface labels the whole run
"OFFLINE DEMO · SIMULATED REASONING" so nobody mistakes one for the other.

Rules it never breaks:

* It only calls local, non-Google tools. Anything about Classroom, Gmail, Calendar or
  Drive gets a plain statement that those services are not reachable in this mode --
  never an invented result, never a pretend submission.
* File writes go to one folder, ``documents/jarvis-demo``, through ``create_file`` -- a
  CONFIRM-level tool, so the real approval dialog appears and the user decides.
* What it does not recognise, it says it does not recognise.
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.providers.llm.scripted import _unwrap_tool_output
from jarvis.tools.base import ToolCall

#: The one folder the demo model writes to (a sandbox label path).
DEMO_FOLDER = "documents/jarvis-demo"

_CAPABILITIES = (
    "I'm running in offline demo mode: speech recognition, the wake word, my voice, "
    "memory and the permission system are all real and local, but my reasoning is "
    "simulated by keyword matching because no language model is reachable. You can ask "
    "me the time, about this computer's resources, to remember something, what I "
    "remember, to create a note -- I'll ask your permission first -- or to list the demo "
    "notes."
)
_GOOGLE = (
    "Google Classroom, Gmail, Calendar and Drive are not reachable in offline demo mode, "
    "so I haven't contacted them and I won't pretend to. In live mode they are read-only, "
    "and turning in assignments is disabled in this build."
)
_UNKNOWN = (
    "That needs a language model, and none is reachable in offline demo mode, so I can't "
    "answer it properly. Try asking the time, about system resources, to remember "
    "something, or to create a note."
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" .!?\"'")


class OfflineDemoLLM:
    """Pattern matching over the user's words, issuing real local tool calls."""

    name = "offline-demo"
    model = "offline demo (simulated reasoning)"
    supports_tools = True
    supports_vision = False

    async def complete(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        available = {tool["name"] for tool in (tools or [])}
        if messages and messages[-1].role == "tool":
            return LLMResponse(text=_report(messages))

        last_user = next((m for m in reversed(messages) if m.role == "user"), None)
        text = _clean(str(last_user.content)) if last_user else ""
        lowered = text.lower()

        def call(name: str, arguments: dict[str, Any]) -> LLMResponse:
            return LLMResponse(
                tool_calls=(ToolCall(id=uuid.uuid4().hex[:8], name=name, arguments=arguments),),
                finish_reason="tool_calls",
            )

        if re.search(r"\b(classroom|assignment|gmail|e-?mails?|calendar|drive|google|"
                     r"submit|turn in)\b", lowered):
            return LLMResponse(text=_GOOGLE)
        if re.search(r"\b(what can you do|help|capabilit|who are you|introduce)\b", lowered):
            return LLMResponse(text=_CAPABILITIES)
        if re.fullmatch(r"(hi|hello|hey)( there)?( jarvis)?|good (morning|afternoon|evening)"
                        r"( jarvis)?", lowered):
            return LLMResponse(
                text="Hello. I'm JARVIS, running in offline demo mode. Ask me what I can do."
            )

        remember = re.match(r"(?:please )?remember(?: that)? (.+)", text, re.I)
        if remember and "remember" in available:
            return call("remember", {"content": remember.group(1)})
        recall = re.search(r"what do you (?:remember|know)(?: about (.+))?", text, re.I)
        if recall and "recall" in available:
            return call("recall", {"query": recall.group(1) or "me"})

        note = re.search(
            r"(?:create|make|write|take|save) (?:a )?note(?: (?:saying|that says|about|:))? ?(.*)",
            text, re.I,
        )
        if note and "create_file" in available:
            body = note.group(1).strip() or "A note created during the JARVIS demonstration."
            stamp = time.strftime("%Y%m%d-%H%M%S")
            return call(
                "create_file",
                {
                    "path": f"{DEMO_FOLDER}/note-{stamp}.md",
                    "content": f"# Note\n\n{body}\n\n_Created by JARVIS (offline demo) at "
                    f"{time.strftime('%d %b %Y %H:%M')}._\n",
                },
            )
        if re.search(r"\b(list|show)\b.*\bnotes?\b", lowered) and "list_directory" in available:
            return call("list_directory", {"path": DEMO_FOLDER})

        if re.search(r"\b(time|date|day|today|clock)\b", lowered) and "get_time" in available:
            return call("get_time", {})
        if (
            re.search(r"\b(system|memory|ram|disk|cpu|specs?|resources?|computer)\b", lowered)
            and "system_info" in available
        ):
            return call("system_info", {})
        return LLMResponse(text=_UNKNOWN)


def _report(messages: list[Message]) -> str:
    """Say what the tool returned, in a sentence -- the tool's own words, not invented.

    A refused or failed call is reported as exactly that: "Note saved" is only ever said
    when the tool itself said it created the file.
    """
    last = messages[-1]
    output = _unwrap_tool_output(str(last.content))
    tool = last.tool_name or ""
    first = output.splitlines()[0] if output else ""
    if re.search(r"refused|declined|denied|not allowed", output, re.I):
        # The permission gate said no. Its message carries guidance meant for a language
        # model ("do not retry..."), which is not something to read out to a person.
        return "Understood -- you declined, so I didn't do it. Nothing was changed."
    if tool == "get_time":
        return f"It's {output}."
    if tool == "system_info":
        lines = [ln for ln in output.splitlines() if ln.startswith(("Memory", "Disk"))]
        return "System probe: " + "; ".join(lines or output.splitlines()[:3]) + "."
    if tool == "create_file":
        if first.startswith("Created"):
            return f"Note saved. {first}"
        return f"The note was not saved: {first}"
    if tool == "list_directory":
        return output if len(output) < 600 else output[:600] + " ..."
    return output[:600] or "Done."


__all__ = ["DEMO_FOLDER", "OfflineDemoLLM"]

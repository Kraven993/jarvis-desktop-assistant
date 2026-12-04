"""Tools for reading and writing long-term memory.

Risk levels are the point of the design:

  * ``recall`` and ``list_memories`` are SAFE -- reading back what is already known.
  * ``remember`` and ``update_memory`` are LOW -- a local write, reversible.
  * ``forget`` is CONFIRM -- it removes something the user asked to keep. Soft-deleted,
    so recoverable in principle, but the user should still be asked.

The tools propose; :class:`~jarvis.memory.longterm.LongTermMemory` disposes. It
validates length, coerces the type and confidence, runs the privacy scan, and handles
duplicates and conflicts. A tool cannot write a raw row, and there is no SQL path from
here.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.memory import authority
from jarvis.memory.longterm import MemoryRejected
from jarvis.memory.types import Confidence, MemoryOrigin, MemorySource, MemoryType
from jarvis.tools.base import Tool, ToolContext, ToolResult

_NO_MEMORY = "Long-term memory is disabled, so this cannot be done."

_TYPES = [t.value for t in MemoryType]


def _when(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d")


class RememberTool(Tool):
    #: Changes state, and declares no evidence fields: there is no structured
    #: post-state it can honestly report. That combination is deliberate -- the
    #: step is consequential, and a consequential step without facts verifies
    #: INCONCLUSIVE rather than borrowing someone else's success.
    changes_state = True
    name = "remember"
    description = (
        "Store a durable fact about the user so it is available in future "
        "conversations: a preference, a standing instruction, a project detail, a "
        "relationship. Use it when the user says 'remember ...', or when they state "
        "something that would clearly change how you help them later. Do not store "
        "passing conversational detail, and never store passwords or secrets."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": (
                    "The fact, as a short self-contained sentence, e.g. 'The user "
                    "prefers Python for personal projects.'"
                ),
                "minLength": 3,
                "maxLength": 600,
            },
            "type": {
                "type": "string",
                "enum": _TYPES,
                "description": (
                    "preference | personal_fact | instruction | project | routine | "
                    "relationship | note. Note that 'instruction' is not yours to "
                    "grant: a standing directive is recognised from what the user "
                    "themselves says, so asking for it here stores an ordinary note."
                ),
            },
            "importance": {
                "type": "integer",
                "description": "1-5, how much this should influence future answers. Default 3.",
                "minimum": 1,
                "maximum": 5,
            },
            "tags": {
                "type": "array",
                "items": {"type": "string", "maxLength": 32},
                "maxItems": 8,
                "description": "Optional keywords to aid retrieval.",
            },
        },
        "required": ["content"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.MEMORY_WRITE

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"remember: {arguments.get('content')!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if context.memory is None:
            return ToolResult.failure(_NO_MEMORY)

        # Provenance is MODEL, always, and it is not an argument the caller can set.
        #
        # This used to claim EXPLICIT_REQUEST and HIGH confidence, reasoning that a call
        # to `remember` *is* the user asking. It is not: the model decides when to call
        # this and what text to put in it, so that was the model vouching for itself --
        # and a hostile email, page or assignment brief it had just read could become a
        # standing instruction in every future session. What a MODEL origin may hold is
        # decided by `jarvis.memory.authority`, not here; a standing instruction comes
        # only from the user's own words, through the rule-based extractor.
        requested = MemoryType.coerce(arguments.get("type", MemoryType.NOTE))
        decision = authority.decide(
            type=requested, confidence=Confidence.HIGH, origin=MemoryOrigin.MODEL
        )
        try:
            record = context.memory.remember(
                arguments["content"],
                type=requested,
                confidence=Confidence.HIGH,  # capped by provenance; never taken as given
                importance=arguments.get("importance"),
                source=MemorySource.EXPLICIT_REQUEST,
                origin=MemoryOrigin.MODEL,
                session_id=context.session_id,
                tags=arguments.get("tags"),
            )
        except MemoryRejected as exc:
            return ToolResult.failure(str(exc))

        # Say plainly when the ask was narrowed. Silence here would leave both the user
        # and the model believing a standing instruction exists when none does.
        note = ""
        if decision.was_downgraded and requested is not record.type:
            article = "an" if requested.value[0] in "aeiou" else "a"
            note = (
                f" (stored as a {record.type.value}, not {article} {requested.value}: "
                "only something the user says themselves becomes a standing instruction)"
            )
        return ToolResult.success(
            content=f"Remembered ({record.type.value}): {record.content}{note}",
            data={
                "id": record.id,
                "type": record.type.value,
                "content": record.content,
                "requested_type": requested.value,
                "origin": record.origin.value,
            },
        )


class RecallTool(Tool):
    name = "recall"
    description = (
        "Search long-term memory for what is known about the user. Use it when the "
        "user refers to something from before, asks what you remember, or when a "
        "stored preference could change your answer."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to look for, in natural language.",
                "minLength": 1,
            },
            "limit": {
                "type": "integer",
                "description": "Maximum memories to return.",
                "minimum": 1,
                "maximum": 20,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.MEMORY_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"search memory for {arguments.get('query')!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if context.memory is None:
            return ToolResult.failure(_NO_MEMORY)
        hits = context.memory.recall(
            arguments["query"], max_count=arguments.get("limit", 8), max_chars=4000
        )
        if not hits:
            return ToolResult.success(content="Nothing relevant is stored.", data={"memories": []})

        lines = []
        data = []
        for hit in hits:
            r = hit.record
            # Described by provenance, not by the old `source` label -- "you told me
            # this" has to mean the user actually said it, or the phrase is worthless.
            whose = {
                MemoryOrigin.USER: "you said this yourself",
                MemoryOrigin.MODEL: "I noted this down; you did not state it directly",
                MemoryOrigin.EXTERNAL: "taken from something I read; treat as unverified",
                MemoryOrigin.SYSTEM: "recorded by JARVIS",
            }[r.origin]
            standing = " [standing instruction]" if r.is_standing_instruction else ""
            lines.append(
                f"- [{r.type.value}]{standing} {r.content}  "
                f"(since {_when(r.created_at)}; {whose})"
            )
            data.append(
                {
                    "id": r.id,
                    "type": r.type.value,
                    "content": r.content,
                    "confidence": r.confidence.value,
                    "importance": r.importance,
                    "source": r.source.value,
                    "origin": r.origin.value,
                    "standing_instruction": r.is_standing_instruction,
                    "created": _when(r.created_at),
                }
            )
        return ToolResult.success(content="\n".join(lines), data={"memories": data})


class ForgetTool(Tool):
    #: Changes state, and declares no evidence fields: there is no structured
    #: post-state it can honestly report. That combination is deliberate -- the
    #: step is consequential, and a consequential step without facts verifies
    #: INCONCLUSIVE rather than borrowing someone else's success.
    changes_state = True
    name = "forget"
    description = (
        "Remove something from long-term memory. Give either the natural-language "
        "description of what to forget ('my dark mode preference') or an exact memory "
        "id from a recall result. Use only when the user asks you to forget something."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to forget, in the user's words.",
                "minLength": 1,
            },
            "memory_id": {
                "type": "string",
                "description": "An exact memory id, if you have one from recall.",
            },
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM
    capability = Capability.MEMORY_WRITE

    def summarize(self, arguments: dict[str, Any]) -> str:
        target = arguments.get("memory_id") or arguments.get("query")
        return f"forget from memory: {target!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if context.memory is None:
            return ToolResult.failure(_NO_MEMORY)

        memory_id = arguments.get("memory_id")
        query = arguments.get("query")
        if not memory_id and not query:
            return ToolResult.failure("Give either a memory id or a description of what to forget.")

        if memory_id:
            if context.memory.forget_memory(memory_id):
                return ToolResult.success(content=f"Forgotten (id {memory_id}).")
            return ToolResult.failure(f"No active memory with id {memory_id!r}.")

        removed = context.memory.forget_memories_matching(str(query), limit=3)
        if not removed:
            return ToolResult.failure(f"Nothing in memory matched {query!r}, so nothing changed.")
        listed = "; ".join(r.content for r in removed)
        return ToolResult.success(
            content=f"Forgotten {len(removed)}: {listed}",
            data={"forgotten": [r.id for r in removed]},
        )


class ListMemoriesTool(Tool):
    name = "list_memories"
    description = (
        "List stored long-term memories, optionally filtered by type. Use it to answer "
        "'what do you remember about me?' or to review before forgetting something."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": _TYPES,
                "description": "Only memories of this type.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "Maximum to return. Default 20.",
            },
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.MEMORY_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        kind = arguments.get("type")
        return f"list remembered {kind} memories" if kind else "list remembered memories"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if context.memory is None:
            return ToolResult.failure(_NO_MEMORY)
        records = context.memory.list_memories(
            type=arguments.get("type"), active=True, limit=arguments.get("limit", 20)
        )
        if not records:
            return ToolResult.success(content="Nothing is stored yet.", data={"memories": []})
        lines = [f"- [{r.type.value}] {r.content}" for r in records]
        payload = [{"id": r.id, "type": r.type.value, "content": r.content} for r in records]
        return ToolResult.success(content="\n".join(lines), data={"memories": payload})


class UpdateMemoryTool(Tool):
    #: Changes state, and declares no evidence fields: there is no structured
    #: post-state it can honestly report. That combination is deliberate -- the
    #: step is consequential, and a consequential step without facts verifies
    #: INCONCLUSIVE rather than borrowing someone else's success.
    changes_state = True
    name = "update_memory"
    description = (
        "Change a stored memory in place, by its id (from a recall or list result). "
        "Use it to correct the wording or adjust how important a memory is."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "The memory to change.", "minLength": 1},
            "content": {
                "type": "string",
                "description": "New wording for the memory.",
                "minLength": 3,
                "maxLength": 600,
            },
            "importance": {"type": "integer", "minimum": 1, "maximum": 5},
            "type": {"type": "string", "enum": _TYPES},
        },
        "required": ["memory_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.MEMORY_WRITE

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"update memory {arguments.get('memory_id')!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if context.memory is None:
            return ToolResult.failure(_NO_MEMORY)
        fields: dict[str, Any] = {}
        for name in ("content", "importance", "type"):
            if name in arguments:
                fields[name] = arguments[name]
        if not fields:
            return ToolResult.failure("Nothing to update: give content, importance, or type.")
        try:
            record = context.memory.update_memory(arguments["memory_id"], **fields)
        except MemoryRejected as exc:
            return ToolResult.failure(str(exc))
        if record is None:
            return ToolResult.failure(f"No memory with id {arguments['memory_id']!r}.")
        return ToolResult.success(
            content=f"Updated: [{record.type.value}] {record.content}",
            data={"id": record.id, "content": record.content},
        )


def memory_tools() -> list[Tool]:
    return [
        RememberTool(),
        RecallTool(),
        ForgetTool(),
        ListMemoriesTool(),
        UpdateMemoryTool(),
    ]

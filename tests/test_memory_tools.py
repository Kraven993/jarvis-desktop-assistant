"""The memory tools, through the real executor and gate.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory_tools.py
"""

from __future__ import annotations

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.memory.service import MemoryService
from jarvis.memory.types import MemoryOrigin
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.memory_tools import (
    ForgetTool,
    ListMemoriesTool,
    RecallTool,
    RememberTool,
    UpdateMemoryTool,
    memory_tools,
)
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


def _ctx(memory: MemoryService | None) -> ToolContext:
    return ToolContext(session_id="mem-tools", settings=Settings(_env_file=None), memory=memory)  # type: ignore[call-arg]


# --- risk levels ------------------------------------------------------


def test_risk_levels_match_the_spec() -> None:
    by_name = {t.name: t.risk for t in memory_tools()}
    assert by_name == {
        "remember": RiskLevel.LOW,
        "recall": RiskLevel.SAFE,
        "forget": RiskLevel.CONFIRM,
        "list_memories": RiskLevel.SAFE,
        "update_memory": RiskLevel.LOW,
    }


def test_schemas_forbid_unknown_arguments() -> None:
    for tool in memory_tools():
        assert tool.parameters.get("additionalProperties") is False, tool.name


# --- disabled memory ------------------------------------------------


@pytest.mark.parametrize("tool", memory_tools(), ids=lambda t: t.name)
async def test_every_tool_reports_when_memory_is_disabled(tool: object) -> None:
    args = {"content": "x", "query": "x", "memory_id": "x"}
    result = await tool.execute(args, _ctx(None))  # type: ignore[attr-defined]
    assert result.ok is False
    assert "disabled" in result.content


# --- remember -----------------------------------------------------


async def test_remember_stores_a_memory(memory: MemoryService) -> None:
    result = await RememberTool().execute(
        {"content": "The user prefers Python.", "type": "preference"}, _ctx(memory)
    )
    assert result.ok
    stored = memory.list_memories()[0]
    assert stored.content == "The user prefers Python."
    # Not HIGH, and not the user's: a tool call is the model's word for what the user
    # meant. This assertion used to read `== "high"  # explicit == high`, which was the
    # vulnerability written down as an expectation.
    assert stored.confidence.value == "medium"
    assert stored.origin is MemoryOrigin.MODEL


async def test_remember_refuses_a_credential(memory: MemoryService) -> None:
    result = await RememberTool().execute(
        {"content": "my password is s3cr3t-pass-value"}, _ctx(memory)
    )
    assert result.ok is False
    assert "not be saved" in result.content
    assert memory.list_memories() == []


async def test_remember_deduplicates(memory: MemoryService) -> None:
    await RememberTool().execute({"content": "The user prefers concise answers."}, _ctx(memory))
    await RememberTool().execute({"content": "The user prefers concise replies."}, _ctx(memory))
    assert len(memory.list_memories()) == 1


# --- recall -----------------------------------------------------


async def test_recall_finds_a_relevant_memory(memory: MemoryService) -> None:
    # A genuine standing instruction now comes from the user's own utterance.
    memory.extract_and_store("mem-tools", "always use SI units in my physics answers")
    result = await RecallTool().execute(
        {"query": "how should I format physics answers?"}, _ctx(memory)
    )
    assert result.ok
    assert "SI units" in result.content
    assert result.data["memories"][0]["origin"] == "user"
    assert result.data["memories"][0]["standing_instruction"] is True


async def test_recall_returns_nothing_for_an_unrelated_query(memory: MemoryService) -> None:
    memory.remember("The user prefers Python.", type="preference")
    result = await RecallTool().execute({"query": "what is the weather like?"}, _ctx(memory))
    assert result.ok
    assert result.data["memories"] == []


# --- forget (CONFIRM) --------------------------------------------


async def test_forget_needs_approval(memory: MemoryService, audit: AuditLog) -> None:
    record = memory.remember("The user prefers dark mode.", type="preference")
    registry = ToolRegistry()
    registry.register(ForgetTool())
    executor = make_executor(registry, audit, _ctx(memory).settings, answers=[])  # says no

    result = await executor.execute(
        ToolCall(id="1", name="forget", arguments={"memory_id": record.id}), _ctx(memory)
    )
    assert result.ok is False
    assert memory.get_memory(record.id).active is True  # type: ignore[union-attr]


async def test_forget_by_query_when_approved(memory: MemoryService, audit: AuditLog) -> None:
    memory.remember("The user prefers dark mode in the editor.", type="preference")
    registry = ToolRegistry()
    registry.register(ForgetTool())
    executor = make_executor(registry, audit, _ctx(memory).settings, answers=[True])

    result = await executor.execute(
        ToolCall(id="1", name="forget", arguments={"query": "dark mode editor preference"}),
        _ctx(memory),
    )
    assert result.ok
    assert memory.list_memories() == []


async def test_forget_an_unknown_id_reports_cleanly(memory: MemoryService) -> None:
    result = await ForgetTool().execute({"memory_id": "does-not-exist"}, _ctx(memory))
    assert result.ok is False


# --- list_memories ----------------------------------------------


async def test_list_memories_filters_by_type(memory: MemoryService) -> None:
    memory.remember("The user prefers Python.", type="preference")
    memory.remember("The user's project is Daskalos.", type="project")
    result = await ListMemoriesTool().execute({"type": "project"}, _ctx(memory))
    assert result.ok
    assert len(result.data["memories"]) == 1
    assert result.data["memories"][0]["type"] == "project"


# --- update_memory --------------------------------------------


async def test_update_memory_changes_wording(memory: MemoryService) -> None:
    record = memory.remember("The user likes tea.", type="preference", importance=2)
    result = await UpdateMemoryTool().execute(
        {"memory_id": record.id, "content": "The user strongly prefers loose-leaf tea.",
         "importance": 4},
        _ctx(memory),
    )
    assert result.ok
    updated = memory.get_memory(record.id)
    assert updated is not None
    assert "loose-leaf" in updated.content
    assert updated.importance == 4


async def test_update_memory_rejects_a_credential(memory: MemoryService) -> None:
    record = memory.remember("The user has an account somewhere.", type="note")
    result = await UpdateMemoryTool().execute(
        {"memory_id": record.id, "content": "the password is abcd1234efgh"}, _ctx(memory)
    )
    assert result.ok is False


# --- malformed arguments through the executor -----------------


async def test_malformed_remember_is_rejected_before_execution(
    memory: MemoryService, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(RememberTool())
    executor = make_executor(registry, audit, _ctx(memory).settings, answers=[])
    result = await executor.execute(
        ToolCall(id="1", name="remember", arguments={"wrong": "key"}), _ctx(memory)
    )
    assert result.ok is False
    assert "Invalid arguments" in result.content


# --- integration: LLM -> tool -> executor -> db ---------------


async def test_remember_then_recall_through_the_agent_loop(
    memory: MemoryService, audit: AuditLog
) -> None:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.memory.working import WorkingMemory
    from jarvis.providers.llm.protocol import LLMResponse
    from jarvis.providers.llm.scripted import ScriptedLLM

    registry = ToolRegistry()
    registry.register_all(memory_tools())
    settings = _ctx(memory).settings

    store_llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        id="1",
                        name="remember",
                        arguments={
                            "content": "The user's physics teacher wants SI units.",
                            "type": "instruction",
                        },
                    ),
                )
            ),
            LLMResponse(text="Noted."),
        ]
    )
    agent = AgentLoop(
        llm=store_llm,
        registry=registry,
        executor=make_executor(registry, audit, settings, answers=[]),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
        memory=memory,
    )
    await agent.run("remember my physics teacher wants SI units", "s1")

    stored = memory.list_memories()
    assert any("SI units" in r.content for r in stored)

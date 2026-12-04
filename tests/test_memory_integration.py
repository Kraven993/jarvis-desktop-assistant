"""End-to-end memory: retrieval into context, extraction from a turn, failure isolation.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory_integration.py

These drive the real agent loop with a ScriptedLLM, so each test states what the
"model" says and asserts on what the memory subsystem did around it.
"""

from __future__ import annotations

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.context import ContextBuilder
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.audit.log import AuditLog
from jarvis.memory.service import MemoryService
from jarvis.memory.store import MemoryStore
from jarvis.memory.working import WorkingMemory
from jarvis.providers.llm.protocol import LLMResponse
from jarvis.providers.llm.scripted import ScriptedLLM
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


def _agent(
    llm: object,
    memory: MemoryService | None,
    settings: Settings,
    audit: AuditLog,
) -> AgentLoop:
    registry = ToolRegistry()
    return AgentLoop(
        llm=llm,  # type: ignore[arg-type]
        registry=registry,
        executor=make_executor(registry, audit, settings, answers=[]),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
        memory=memory,
        max_iterations=3,
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


# --- retrieval -> context injection -> LLM --------------------------


async def test_a_relevant_memory_is_injected_into_the_prompt(
    settings: Settings, audit: AuditLog
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    # USER provenance cannot be asserted by a caller (Phase 8D): it is produced only by
    # the deterministic extractor reading what the user actually said.
    memory.extract_and_store("s1", "always use SI units in my physics answers")

    llm = ScriptedLLM([LLMResponse(text="Use SI units throughout.")])
    agent = _agent(llm, memory, settings, audit)
    await agent.run("how should I format my physics answers?", "s1")

    system_prompt = llm.calls[0][0].content
    assert "LONG-TERM MEMORY" in system_prompt
    assert "SI units" in system_prompt
    # The label is earned from provenance, not read off the row's type.
    assert "[standing instruction]" in system_prompt


async def test_an_irrelevant_turn_injects_no_memory(
    settings: Settings, audit: AuditLog
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    memory.remember("The user prefers Python.", type="preference")
    memory.remember("The user lives in Chennai.", type="personal_fact")

    llm = ScriptedLLM([LLMResponse(text="It is nearly nine.")])
    agent = _agent(llm, memory, settings, audit)
    await agent.run("what time is it?", "s1")

    system_prompt = llm.calls[0][0].content
    assert "LONG-TERM MEMORY" not in system_prompt


async def test_memory_is_context_not_a_user_message(
    settings: Settings, audit: AuditLog
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    memory.remember("The user prefers metric units.", type="preference")

    llm = ScriptedLLM([LLMResponse(text="Noted.")])
    agent = _agent(llm, memory, settings, audit)
    await agent.run("what units should I use here?", "s1")

    for message in llm.calls[0]:
        if message.role == "user":
            assert "metric units" not in message.content  # only in the system block


# --- conversation -> extraction -> db ------------------------------


async def test_a_durable_statement_is_remembered_after_the_turn(
    settings: Settings, audit: AuditLog
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    llm = ScriptedLLM([LLMResponse(text="Understood.")])
    agent = _agent(llm, memory, settings, audit)

    await agent.run("I prefer Python for personal projects", "s1")

    stored = memory.list_memories()
    assert any("Python" in r.content for r in stored)
    assert stored[0].source.value == "auto_extracted"
    assert stored[0].confidence.value == "medium"  # never high from extraction


async def test_a_throwaway_line_is_not_remembered(
    settings: Settings, audit: AuditLog
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    llm = ScriptedLLM([LLMResponse(text="Right you are.")])
    agent = _agent(llm, memory, settings, audit)

    await agent.run("yeah that sounds fine", "s1")
    assert memory.list_memories() == []


async def test_auto_extract_can_be_disabled(settings: Settings, audit: AuditLog) -> None:
    settings.memory.auto_extract = False
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    agent = _agent(ScriptedLLM([LLMResponse(text="ok")]), memory, settings, audit)

    await agent.run("I prefer Celsius", "s1")
    assert memory.list_memories() == []


async def test_extracted_memory_is_recalled_in_a_later_turn(
    settings: Settings, audit: AuditLog
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)

    a = _agent(ScriptedLLM([LLMResponse(text="Noted.")]), memory, settings, audit)
    await a.run("my favourite editor is VS Code", "s1")

    llm = ScriptedLLM([LLMResponse(text="Open VS Code, then.")])
    b = _agent(llm, memory, settings, audit)
    await b.run("what editor do I like?", "s1")

    assert "VS Code" in llm.calls[0][0].content


# --- failure isolation --------------------------------------------


async def test_a_broken_recall_does_not_break_the_turn(
    settings: Settings, audit: AuditLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    monkeypatch.setattr(
        memory, "recall", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    agent = _agent(ScriptedLLM([LLMResponse(text="Still here.")]), memory, settings, audit)

    result = await agent.run("hello", "s1")
    assert result.ok
    assert result.text == "Still here."


async def test_a_broken_extraction_does_not_break_the_turn(
    settings: Settings, audit: AuditLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    monkeypatch.setattr(
        memory._extractor,
        "extract",
        lambda text: (_ for _ in ()).throw(RuntimeError("bad regex")),
    )
    agent = _agent(ScriptedLLM([LLMResponse(text="Fine.")]), memory, settings, audit)

    result = await agent.run("I prefer tabs", "s1")
    assert result.ok


async def test_a_broken_embedder_does_not_break_recall(settings: Settings) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    memory.remember("The user prefers Python.", type="preference")

    def _boom(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("onnx died")

    memory.embedder.embed = _boom  # type: ignore[method-assign]
    hits = memory.recall("python preference")  # keyword path still works
    assert any("Python" in h.record.content for h in hits)


async def test_a_disabled_memory_service_is_simply_absent(
    settings: Settings, audit: AuditLog
) -> None:
    llm = ScriptedLLM([LLMResponse(text="No memory, no problem.")])
    agent = _agent(llm, None, settings, audit)  # memory=None

    result = await agent.run("I prefer Python", "s1")
    assert result.ok
    assert "LONG-TERM MEMORY" not in llm.calls[0][0].content


async def test_a_locked_database_error_in_recall_is_swallowed(
    settings: Settings, audit: AuditLog
) -> None:
    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    memory.remember("The user prefers Python.", type="preference")
    memory.store.close()  # any subsequent query raises

    agent = _agent(ScriptedLLM([LLMResponse(text="OK.")]), memory, settings, audit)
    result = await agent.run("what do I prefer?", "s1")
    assert result.ok  # the turn completed despite the dead database

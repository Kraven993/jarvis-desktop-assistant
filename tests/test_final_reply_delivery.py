"""F-1: every route's final answer reaches the ordinary text surfaces.

    .venv\\Scripts\\python.exe -m pytest tests/test_final_reply_delivery.py -q

The Phase 8 final audit found that only the direct tool loop published
``AgentReplyReady``. The two routes Phase 8 exists for -- PLANNED_TASK and ASSIGNMENT --
returned their answer on the ``AgentResult`` and published nothing, so `jarvis chat`
printed the acknowledgement and then fell silent, and the desktop transcript showed
"On it." and no answer. The voice path was unaffected because it reads ``result.text``
directly, which is why the defect presented as "JARVIS says the answer aloud but never
writes it down".

The reason 2,922 tests missed it is the thing these tests are written to avoid: every
existing transcript test *hand-publishes* the event it then asserts on, so the suite
proved "if this event is published the surface renders it" and never asked whether it
was published. So nothing below constructs an ``AgentReplyReady``. Each test drives the
real :class:`~jarvis.core.agent.loop.AgentLoop` with the production task service and
asserts against what a real surface -- :class:`~jarvis.ui.console.ConsoleRenderer`
writing into a ``StringIO``, or the desktop view model's own transcript -- ended up
holding.
"""

from __future__ import annotations

import io
import json
from typing import Any, ClassVar

import pytest
from rich.console import Console

from jarvis.config.settings import Settings
from jarvis.core.agent.context import ContextBuilder
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.service import build_task_service
from jarvis.memory.working import WorkingMemory
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.bus import EventBus
from jarvis.runtime.errors import ProviderError
from jarvis.runtime.events import AgentReplyReady, TurnFailed
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from jarvis.ui.console import ConsoleRenderer
from tests.conftest import make_executor

# The sentence every test looks for. Distinctive on purpose: it must be findable in a
# console buffer that also holds acknowledgements, step lines and task status lines.
ANSWER = "THE-ANSWER-THE-USER-NEEDS-TO-SEE"


# --- doubles ------------------------------------------------------------------


class NoteTool(Tool):
    """A SAFE, side-effect-free tool, so a planned task has something to call."""

    name = "note_something"
    description = "Record a short note. Does nothing else."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success(f"noted: {arguments['text']}")


class PlanningLLM:
    """Plans one step, runs it, then produces `ANSWER` as the task's final summary."""

    supports_tools = True
    supports_vision = False
    name = model = "planning"

    def __init__(self, *, final: str = ANSWER, fail_step: bool = False) -> None:
        self._final = final
        self._fail_step = fail_step
        self.calls: list[str] = []

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        system = messages[0].content if messages else ""
        if "Summarise what the task" in system:
            self.calls.append("final")
            return LLMResponse(text=self._final)
        if "recovery component" in system or "checking whether a step" in system:
            self.calls.append("other")
            return LLMResponse(text="Nothing further.")
        if any("plan" in m.content.lower() for m in messages if m.role == "system"):
            pass
        # The planner asks for JSON; a step asks for prose or tools.
        if "steps" in system and "JSON" in system:
            self.calls.append("plan")
            return LLMResponse(
                text=json.dumps(
                    {
                        "steps": [
                            {
                                "id": "s1",
                                "objective": "record the note",
                                "tools": ["note_something"],
                            }
                        ]
                    }
                )
            )
        self.calls.append("step")
        if self._fail_step:
            raise ProviderError("the model is unreachable")
        return LLMResponse(
            text="",
            tool_calls=(ToolCall(id="c1", name="note_something", arguments={"text": "hi"}),),
        )


class CasualLLM:
    """Answers in one turn with no tool call."""

    supports_tools = True
    supports_vision = False
    name = model = "casual"

    def __init__(self, text: str = ANSWER) -> None:
        self._text = text

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        return LLMResponse(text=self._text)


class ToolThenAnswerLLM:
    """Calls one tool, then answers -- the DIRECT_TOOL shape."""

    supports_tools = True
    supports_vision = False
    name = model = "direct"

    def __init__(self) -> None:
        self._turn = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self._turn += 1
        if self._turn == 1:
            return LLMResponse(
                text="",
                tool_calls=(ToolCall(id="c1", name="note_something", arguments={"text": "x"}),),
            )
        return LLMResponse(text=ANSWER)


class FailingLLM:
    supports_tools = True
    supports_vision = False
    name = model = "failing"

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        raise ProviderError("the model is unreachable")


class StubCoordinator:
    """Stands in for the assignment coordinator's two outcome shapes."""

    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome

    async def handle(self, *a: Any, **kw: Any) -> Any:
        return self._outcome


class Outcome:
    def __init__(self, task: Any = None, message: str = "") -> None:
        self.task = task
        self.message = message


# --- wiring -------------------------------------------------------------------


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(NoteTool())
    return reg


def build_agent(
    llm: Any,
    registry: ToolRegistry,
    settings: Settings,
    bus: EventBus,
    *,
    with_tasks: bool = False,
    assignments: Any = None,
) -> AgentLoop:
    """Production wiring, with only the model and the approver scripted."""
    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings, answers=[True] * 4, bus=bus)
    tasks = None
    if with_tasks:
        settings.planner.enabled = True
        tasks = build_task_service(settings, llm, executor, registry, audit=audit, bus=bus)
    return AgentLoop(
        llm=llm,
        registry=registry,
        executor=executor,
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
        bus=bus,
        tasks=tasks,
        assignments=assignments,
    )


def console_surface(bus: EventBus) -> io.StringIO:
    """A real `jarvis chat` renderer, attached exactly as `cli._chat` attaches it."""
    buf = io.StringIO()
    renderer = ConsoleRenderer(console=Console(file=buf, force_terminal=False, width=200))
    renderer.attach(bus)
    return buf


def desktop_surface(bus: EventBus) -> Any:
    """The real desktop view model, wired exactly as `ui/desktop/app.py` wires it."""
    pytest.importorskip("PySide6")
    from jarvis.providers.wake.manual import HybridTrigger, ManualTrigger
    from jarvis.ui.desktop.view_model import JarvisViewModel

    manual = ManualTrigger()
    return JarvisViewModel(bus, manual, HybridTrigger(manual))


def assistant_rows(vm: Any) -> list[str]:
    """Every row the transcript attributes to JARVIS, in order."""
    model = vm.transcript
    return [
        str(entry["text"])
        for entry in model._entries
        if entry["speaker"] == "JARVIS"
    ]


# --- planned task ---------------------------------------------------------------


async def test_a_planned_tasks_answer_reaches_the_cli(
    registry: ToolRegistry, settings: Settings
) -> None:
    bus = EventBus()
    buf = console_surface(bus)
    agent = build_agent(PlanningLLM(), registry, settings, bus, with_tasks=True)

    result = await agent.run("plan and then note something for me", "s1")

    assert result.route == "planned_task", "this test is only meaningful on the planned route"
    assert ANSWER in result.text
    assert ANSWER in buf.getvalue(), "the planned answer never reached `jarvis chat`"


async def test_a_planned_tasks_answer_reaches_the_desktop_transcript(
    registry: ToolRegistry, settings: Settings
) -> None:
    bus = EventBus()
    vm = desktop_surface(bus)
    agent = build_agent(PlanningLLM(), registry, settings, bus, with_tasks=True)

    result = await agent.run("plan and then note something for me", "s1")

    assert result.route == "planned_task"
    rows = assistant_rows(vm)
    assert any(ANSWER in row for row in rows), f"answer missing from transcript: {rows}"


async def test_the_acknowledgement_does_not_replace_the_answer(
    registry: ToolRegistry, settings: Settings
) -> None:
    """Phase 8F's "On it." is an acknowledgement, not a reply.

    The regression this pins is the one that made the defect hard to notice: the
    transcript looked populated, so a silent turn read as a finished one.
    """
    bus = EventBus()
    vm = desktop_surface(bus)
    agent = build_agent(PlanningLLM(), registry, settings, bus, with_tasks=True)

    await agent.run("plan and then note something for me", "s1")

    rows = assistant_rows(vm)
    assert len(rows) >= 2, "the acknowledgement alone is not a reply"
    assert ANSWER in rows[-1]


# --- assignment ------------------------------------------------------------------


async def test_an_assignment_question_reaches_both_surfaces(
    registry: ToolRegistry, settings: Settings
) -> None:
    """The coordinator's "which assignment did you mean?" goes through `_direct_answer`."""
    bus = EventBus()
    buf = console_surface(bus)
    vm = desktop_surface(bus)
    agent = build_agent(
        CasualLLM(),
        registry,
        settings,
        bus,
        assignments=StubCoordinator(Outcome(message=ANSWER)),
    )

    result = await agent.run("work on my physics assignment", "s1")

    assert result.text == ANSWER
    assert ANSWER in buf.getvalue()
    assert any(ANSWER in row for row in assistant_rows(vm))


async def test_a_prepared_assignment_reaches_both_surfaces(
    registry: ToolRegistry, settings: Settings
) -> None:
    """The coordinator's finished task goes through `_from_task`."""
    bus = EventBus()
    buf = console_surface(bus)
    vm = desktop_surface(bus)

    class FinishedTask:
        task_id = "t1"
        session_id = "s1"
        final_answer = ANSWER
        failure_reason = ""
        steps: ClassVar[list[Any]] = []
        completed_steps: ClassVar[list[Any]] = []

    agent = build_agent(
        CasualLLM(),
        registry,
        settings,
        bus,
        assignments=StubCoordinator(Outcome(task=FinishedTask())),
    )

    result = await agent.run("work on my physics assignment", "s1")

    assert result.text == ANSWER
    assert ANSWER in buf.getvalue()
    assert any(ANSWER in row for row in assistant_rows(vm))


# --- the routes that already worked must still work exactly once -----------------


async def test_a_casual_turn_produces_exactly_one_reply(
    registry: ToolRegistry, settings: Settings, recorder: Any
) -> None:
    bus = EventBus()
    recorder.attach(bus)
    agent = build_agent(CasualLLM(), registry, settings, bus)

    await agent.run("hello there", "s1")

    assert len(recorder.of_type(AgentReplyReady)) == 1


async def test_a_direct_tool_turn_produces_exactly_one_reply(
    registry: ToolRegistry, settings: Settings, recorder: Any
) -> None:
    bus = EventBus()
    recorder.attach(bus)
    agent = build_agent(ToolThenAnswerLLM(), registry, settings, bus)

    result = await agent.run("note something down for me", "s1")

    assert ANSWER in result.text
    assert len(recorder.of_type(AgentReplyReady)) == 1


async def test_a_planned_task_produces_exactly_one_reply_not_one_per_step(
    registry: ToolRegistry, settings: Settings, recorder: Any
) -> None:
    """Intermediate steps publish their own lifecycle events and no reply."""
    bus = EventBus()
    recorder.attach(bus)
    agent = build_agent(PlanningLLM(), registry, settings, bus, with_tasks=True)

    await agent.run("plan and then note something for me", "s1")

    replies = recorder.of_type(AgentReplyReady)
    assert len(replies) == 1, f"expected one final reply, got {[r.text for r in replies]}"


# --- failure and cancellation ------------------------------------------------------


async def test_a_provider_failure_publishes_a_fault_not_a_reply(
    registry: ToolRegistry, settings: Settings, recorder: Any
) -> None:
    """A system fault is not something JARVIS said, so it must not become a reply."""
    bus = EventBus()
    recorder.attach(bus)
    agent = build_agent(FailingLLM(), registry, settings, bus)

    result = await agent.run("hello there", "s1")

    assert not result.ok
    assert len(recorder.of_type(AgentReplyReady)) == 0
    assert len(recorder.of_type(TurnFailed)) == 1


async def test_an_inconclusive_task_still_tells_the_user_what_happened(
    registry: ToolRegistry, settings: Settings, recorder: Any
) -> None:
    """A task's `failure_reason` is the honest answer, so it *is* published -- while the
    result still reports the failure to its caller. These are different questions and
    the fix must not conflate them."""
    bus = EventBus()
    buf = console_surface(bus)
    recorder.attach(bus)

    class InconclusiveTask:
        task_id = "t1"
        session_id = "s1"
        final_answer = ""
        failure_reason = f"I ran it but could not confirm it worked. {ANSWER}"
        steps: ClassVar[list[Any]] = []
        completed_steps: ClassVar[list[Any]] = []

    agent = build_agent(
        CasualLLM(),
        registry,
        settings,
        bus,
        assignments=StubCoordinator(Outcome(task=InconclusiveTask())),
    )

    result = await agent.run("work on my physics assignment", "s1")

    assert not result.ok, "the caller must still see this as a failure"
    assert ANSWER in buf.getvalue(), "the user must still be told what happened"
    assert len(recorder.of_type(AgentReplyReady)) == 1


async def test_a_cancelled_turn_publishes_no_late_answer(
    registry: ToolRegistry, settings: Settings, recorder: Any
) -> None:
    import asyncio

    bus = EventBus()
    recorder.attach(bus)

    class SlowLLM:
        supports_tools = True
        supports_vision = False
        name = model = "slow"

        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            await asyncio.sleep(5)
            return LLMResponse(text=ANSWER)

    agent = build_agent(SlowLLM(), registry, settings, bus)
    turn = asyncio.create_task(agent.run("hello there", "s1"))
    await asyncio.sleep(0.02)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.sleep(0.02)

    assert recorder.of_type(AgentReplyReady) == []


async def test_an_empty_answer_publishes_nothing(
    registry: ToolRegistry, settings: Settings, recorder: Any
) -> None:
    """A turn with no answer has no reply to announce; both surfaces would otherwise
    render an empty row."""
    bus = EventBus()
    recorder.attach(bus)
    agent = build_agent(CasualLLM(text=""), registry, settings, bus)

    await agent.run("hello there", "s1")

    assert recorder.of_type(AgentReplyReady) == []


# --- the voice path must be unchanged ---------------------------------------------


async def test_voice_still_receives_the_answer_on_the_result(
    registry: ToolRegistry, settings: Settings
) -> None:
    """`VoicePipeline` speaks `result.text`, not the event. Publishing the event must
    not have moved the answer off the result, or voice would go silent instead."""
    bus = EventBus()
    agent = build_agent(PlanningLLM(), registry, settings, bus, with_tasks=True)

    result = await agent.run("plan and then note something for me", "s1")

    assert result.text and ANSWER in result.text


async def test_publishing_the_reply_does_not_speak_it_twice(
    registry: ToolRegistry, settings: Settings
) -> None:
    """The narrator treats `AgentReplyReady` only as a signal to stop narrating. If it
    ever started speaking it, every voice turn would say its answer twice."""
    import inspect

    from jarvis.voice.progress_narrator import ProgressNarrator

    source = inspect.getsource(ProgressNarrator)
    handler = source[source.index("AgentReplyReady") :][:400]
    assert "speak" not in handler.split("def ")[0], "the reply event must not be narrated"

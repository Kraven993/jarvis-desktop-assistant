r"""Phase 11E: a structural signal for "JARVIS is blocked on your answer".

    .venv\Scripts\python.exe -m pytest tests/test_phase11e_clarification.py -q

Phase 11D closed Mechanism A (a failed action reaching COMPLETE) but left two related
gaps open. This module is the regression matrix for the one Phase 11E closes: JARVIS
had no way to tell "I am voluntarily answering" from "I genuinely cannot proceed
without your answer" -- both collapsed into ordinary prose, and a step that only asked
a question landed INCONCLUSIVE (Phase 11B/11D's no-action gate) exactly like a step
that tried and failed to act. That is a true statement but a misleading one: the user
needs "Needs you", not "Not confirmed".

The fix is a single new tool, ``ask_user`` (`jarvis.tools.builtin.clarify`), recognised
by *name*, never by reading what it says -- the same discipline every other structural
signal in this codebase already uses. Calling it lands a step on the existing
``StepStatus.BLOCKED`` / ``TaskStatus.BLOCKED`` / ``TurnOutcome.BLOCKED`` pipeline,
which already existed end-to-end for a declined sign-in and needed no changes to carry
this too. No new task state, no new outcome, no criteria or evidence-fields change.

The other gap Phase 11D left open -- evidence that exists but is objective-irrelevant
(Mechanism B) -- is NOT closed here. Phase 11E's audit concluded a safe general fix
needs either objective-relevance binding or compound-objective tracking, both larger
changes with real regression risk that this phase deliberately did not ship without
empirical validation. The `xfail` tests at the bottom document that choice.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import QueuedApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.completion import blocks_completion
from jarvis.core.tasks.contract import Enforcement
from jarvis.core.tasks.criteria import criteria_for_request, has_stopping_condition
from jarvis.core.tasks.evidence import EvidenceGrade
from jarvis.core.tasks.runner import TaskRunner
from jarvis.core.tasks.service import _risky_tool_names, _tool_capabilities, _tool_verification
from jarvis.core.tasks.state import (
    EvidenceItem,
    Outcome,
    StateFact,
    Step,
    StepStatus,
    Task,
    TaskStatus,
    VerificationState,
)
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.providers.llm.scripted import ScriptedLLM
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.builtin.clarify import AskUserTool
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


def build(tools: list[Tool], settings: Settings, llm: Any) -> tuple[TaskRunner, ToolRegistry]:
    registry = ToolRegistry()
    registry.register_all(tools)
    audit = AuditLog(store=None, jsonl_path=None)
    policy = PermissionPolicy(settings.permissions)
    executor = ToolExecutor(
        registry, PermissionBroker(policy, QueuedApprover([True] * 6), audit), policy, audit
    )
    runner = TaskRunner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=Enforcement.UNSCOPED,
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=False,
    )
    return runner, registry


def task_for(request: str, *, expected_tools: tuple[str, ...] = ()) -> Task:
    task = Task(
        objective=request,
        session_id="s",
        criteria=criteria_for_request(request),
        stop_when_met=has_stopping_condition(request),
    )
    task.steps = [Step(step_id="s1", objective=request, expected_tools=expected_tools)]
    return task


class StepLLM:
    supports_tools = True
    supports_vision = False
    name = model = "x"

    def __init__(self, calls: list[Any] | None = None, *, final: str = "I ran it.") -> None:
        self._calls = list(calls or [])
        self._final = final
        self._i = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        system = messages[0].content if messages else ""
        if "Summarise what the task" in system:
            return LLMResponse(text=self._final)
        if "recovery component" in system or "REMAINING" in system:
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            return LLMResponse(text="cannot confirm")
        i = self._i
        self._i += 1
        if i < len(self._calls):
            entry = self._calls[i]
            if isinstance(entry, str):
                return LLMResponse(text=entry)
            return LLMResponse(
                text="",
                tool_calls=tuple(
                    ToolCall(id=f"c{i}_{j}", name=n, arguments=a)
                    for j, (n, a) in enumerate(entry)
                ),
            )
        return LLMResponse(text="done")


class FakeWrite(Tool):
    """A consequential tool that either succeeds with a fact or fails with none."""

    name = "make_thing"
    description = "Make a thing."
    risk = RiskLevel.SAFE
    changes_state = True
    capability = Capability.WRITE_FILES
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "exists")
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    def __init__(self, *, succeed: bool) -> None:
        self._succeed = succeed

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if self._succeed:
            return ToolResult.success("made it", data={"path": "x", "exists": True})
        return ToolResult.failure("could not make it")


# =================================================================================
# A. Planned-task surface: ask_user lands the task on BLOCKED, not INCONCLUSIVE
# =================================================================================


async def test_1_a_step_that_only_asks_lands_the_task_blocked(settings: Settings) -> None:
    runner, registry = build([AskUserTool()], settings, StepLLM(
        calls=[[("ask_user", {"question": "Which file do you mean?"})]]
    ))
    task = task_for("tidy up the file", expected_tools=("ask_user",))

    out = await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert out.status is TaskStatus.BLOCKED
    assert "Which file do you mean?" in out.failure_reason


async def test_2_the_direct_route_reports_blocked_not_success(
    registry: ToolRegistry, audit: AuditLog, settings: Settings,
) -> None:
    registry.register(AskUserTool())
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(id="1", name="ask_user", arguments={"question": "Which one?"}),
                )
            ),
            LLMResponse(text="Which one did you mean?"),
        ]
    )
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, settings),
        context_builder=_context_builder(),
        settings=settings,
    )

    result = await agent.run("do the thing", "s1")

    assert result.outcome is TurnOutcome.BLOCKED
    assert result.text == "Which one did you mean?"


def _context_builder() -> Any:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.memory.working import WorkingMemory

    return ContextBuilder(WorkingMemory(3000))


# =================================================================================
# B. ask_user must not accidentally win over, or lose to, real work
# =================================================================================


async def test_3_asking_then_answering_in_the_same_step_still_blocks(
    settings: Settings,
) -> None:
    """A model that calls ask_user and then keeps going anyway still cannot talk its
    way to COMPLETE -- the question, once asked, is not retracted by more text."""
    runner, registry = build(
        [AskUserTool(), FakeWrite(succeed=True)], settings,
        StepLLM(calls=[[
            ("ask_user", {"question": "Overwrite the existing file?"}),
            ("make_thing", {}),
        ]]),
    )
    task = task_for("make the thing", expected_tools=("ask_user", "make_thing"))

    out = await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert out.status is TaskStatus.BLOCKED
    assert "Overwrite the existing file?" in out.failure_reason


async def test_4_an_ordinary_step_that_never_asks_is_unaffected(settings: Settings) -> None:
    """Baseline: registering ask_user must not change behaviour for a task that never
    calls it."""
    runner, registry = build(
        [AskUserTool(), FakeWrite(succeed=True)], settings,
        StepLLM(calls=[[("make_thing", {})]], final="Made it."),
    )
    task = task_for("make the thing", expected_tools=("make_thing",))

    out = await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert out.status is TaskStatus.COMPLETE


async def test_5_a_failed_write_still_blocks_completion_without_ask_user(
    settings: Settings,
) -> None:
    """Baseline: Phase 11D's Mechanism-A guard is unaffected by this tool existing."""
    runner, registry = build(
        [AskUserTool(), FakeWrite(succeed=False)], settings,
        StepLLM(calls=[[("make_thing", {})]], final="Tried to make it."),
    )
    task = task_for("make the thing", expected_tools=("make_thing",))

    out = await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert out.status is TaskStatus.INCONCLUSIVE
    assert "did not actually do anything" in out.failure_reason


# =================================================================================
# C. Security: the question text is not evidence of anything
# =================================================================================


def test_6_ask_user_declares_no_evidence_fields() -> None:
    """The tool cannot manufacture a StateFact under any circumstance -- it declares
    none, so `evidence_for` has nothing to extract regardless of what the question
    says. This is what stops "confirm you want to delete X" from ever satisfying a
    FILE_ABSENT-shaped criterion just because the word "delete" appears in it."""
    tool = AskUserTool()
    assert tool.evidence_fields == ()
    assert tool.evidence_fields_on_failure == ()
    assert tool.changes_state is False


async def test_7_terminal_reason_catches_a_blocked_step_unconditionally(
    settings: Settings,
) -> None:
    """The real guarantee lives in `_terminal_reason`, not in `blocks_completion`.

    Tried first as a direct `blocks_completion` check and found that function does
    *not*, on its own, refuse a task with a BLOCKED step when the task has no criteria
    -- its RUNNING/pending-call/approval-required guards are all scoped to
    `if task.criteria:` by design (see its own docstring), and a no-criteria task
    relies on the caller never asking it while a step is still open. That reliance is
    real: `_terminal_reason` checks `step.status is StepStatus.BLOCKED` unconditionally,
    every iteration, immediately after `_run_step` -- before `_settle`/
    `blocks_completion` could ever be reached -- for every task, criteria or none. This
    tests the mechanism that actually provides the guarantee, directly, rather than
    asserting a stronger contract of `blocks_completion` than it was ever designed to
    have (test_1 already proves the true end-to-end result through the real runner)."""
    runner, _registry = build([AskUserTool()], settings, StepLLM())
    step = Step("s1", "tidy up", status=StepStatus.BLOCKED, outcome=Outcome.OK,
                verification=VerificationState.INCONCLUSIVE)
    step.tools_called = ["ask_user"]
    step.evidence = [EvidenceItem(tool="ask_user", ok=True, signal="asked")]
    step.error = "Which file do you mean?"
    task = Task(objective="tidy up the file")
    task.steps = [step]
    task.status = TaskStatus.EXECUTING

    terminal = runner._terminal_reason(task, step)

    assert terminal is not None
    kind, reason = terminal
    assert kind == "block"
    assert reason == "Which file do you mean?"


# =================================================================================
# D. Deferred: objective-relevance / compound-objective binding (documented, not fixed)
# =================================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Phase 11E audit, Design 4 (objective-relevance binding), deferred: a "
        "diagnose-and-fix request that only diagnoses (no fix attempted) still "
        "satisfies the no-action gate, because the investigation step legitimately "
        "called and succeeded at a real read. Closing this needs compound-objective "
        "tracking (a 'cause established' fact AND a 'fix applied' fact), judged too "
        "large and too empirically unvalidated to ship without a dedicated live "
        "benchmark, per this phase's own instruction not to bulldoze through a major "
        "architectural change."
    ),
)
def test_8_investigation_only_should_not_complete_a_diagnose_and_fix_request() -> None:
    step = Step("s1", "find out why the config is broken", status=StepStatus.DONE,
                outcome=Outcome.OK, verification=VerificationState.INCONCLUSIVE)
    step.tools_called = ["read_file"]
    step.evidence = [
        EvidenceItem(
            tool="read_file", ok=True, signal="read",
            facts=(StateFact(tool="read_file", key="path", value="config.toml"),),
            grade=EvidenceGrade.READBACK,
        )
    ]
    step.result = "The config sets a port that is already in use. I have not changed it."
    task = Task(objective="find why this config is broken and fix it")
    task.steps = [step]
    task.status = TaskStatus.EXECUTING

    assert blocks_completion(task) != "", (
        "diagnosis alone should not satisfy a request that also asked for a fix"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Phase 11D's Mechanism B, restated for Phase 11E's own Example A: a successful "
        "but objective-irrelevant write still satisfies the no-action gate on the "
        "planned-task side. See test_phase11d_completion_semantics.py's equivalent "
        "xfail for the read-only shape; this is the write-tool shape of the same gap."
    ),
)
def test_9_an_unrelated_successful_write_should_not_complete_a_create_x_request() -> None:
    step = Step("s1", "create the requested file", status=StepStatus.DONE,
                outcome=Outcome.OK, verification=VerificationState.INCONCLUSIVE)
    step.tools_called = ["make_thing"]
    step.evidence = [
        EvidenceItem(
            tool="make_thing", ok=True, signal="made",
            facts=(StateFact(tool="make_thing", key="path", value="scratch/unrelated.tmp"),),
            grade=EvidenceGrade.STRUCTURED, changes_state=True,
        )
    ]
    step.result = "I created scratch/unrelated.tmp."
    task = Task(objective="create a file named report.md with today's summary")
    task.steps = [step]
    task.status = TaskStatus.EXECUTING

    assert blocks_completion(task) != "", (
        "a write to something never named in the request should not satisfy it"
    )

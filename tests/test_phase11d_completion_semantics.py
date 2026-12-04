r"""Phase 11D: truthful no-criterion completion, on both completion surfaces.

    .venv\Scripts\python.exe -m pytest tests/test_phase11d_completion_semantics.py -q

Phase 11C found that the Phase 11B rule -- "a no-criterion task may not complete unless
some step called a tool" -- was too weak: a no-criterion task whose only consequential
step failed outright (``create_directory: already exists``) still reached COMPLETE,
because ``tools_called`` records that a call was *attempted*, not that it produced
anything. A stricter rule (require a *successful* call) was tried and rejected live: it
also broke "run the tests, they legitimately report failure, complete honestly", because
``run_task``/``run_command`` tie ``ok`` to the *command's own* exit code, not to whether
the invocation worked.

This module is the regression matrix for Phase 11D's actual fix: a call now
contributes if it succeeded (``ok``) *or* if it established a declared fact
(``item.facts``) -- and a failed call can only ever carry a fact through a tool's
separate, explicit ``evidence_fields_on_failure`` opt-in, never through
``evidence_fields``, which is a promise about the successful case only. That split
list is what keeps a tool from smuggling a claim through its own failure message.

Section D documents the one thing this phase's audit found but did not fix: a
successful, real, but objective-irrelevant call also satisfies every check here,
because nothing in this fix binds a call to what the user actually asked for. That
gap (Mechanism B) needs criterion-binding or a clarification signal, which the audit
judged a larger and riskier change than this phase's scope -- so it is `xfail`-marked
rather than silently left uncovered.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.core.agent.loop import AgentLoop
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.completion import blocks_completion
from jarvis.core.tasks.evidence import EvidenceGrade, ToolVerification, evidence_for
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
from jarvis.providers.llm.protocol import LLMResponse
from jarvis.providers.llm.scripted import ScriptedLLM
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.builtin.clock import GetTimeTool
from jarvis.tools.builtin.commands import RunCommandTool, RunTaskTool
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


def uncheckable_task(*steps: Step) -> Task:
    """A task whose request states nothing a criterion could be built from."""
    task = Task(objective="download the release notes and tell me the version")
    task.steps = list(steps)
    task.status = TaskStatus.EXECUTING
    return task


# =================================================================================
# A. evidence_for() / ToolVerification -- the Mechanism-A machinery (1-4)
# =================================================================================


def test_1_a_declared_on_failure_field_is_extracted_from_a_failed_call() -> None:
    declared = ToolVerification(
        changes_state=True, evidence_fields=(), evidence_fields_on_failure=("exit_code",)
    )
    derived = evidence_for("run_task", declared, ok=False, data={"exit_code": 1}, arguments={})

    assert derived.ok is False
    assert derived.grade is EvidenceGrade.OBSERVATION
    assert derived.facts == (StateFact(tool="run_task", key="exit_code", value="1"),)


def test_2_a_field_declared_only_for_success_is_not_trusted_on_failure() -> None:
    """The security boundary Mechanism A must not weaken.

    Same field name, same data, declared only in `evidence_fields` -- the allowlist for
    the *successful* case. A tool cannot borrow that promise for a failure just by
    returning the same-shaped `data`; it must opt in separately.
    """
    declared = ToolVerification(changes_state=True, evidence_fields=("exists",))
    derived = evidence_for("create_file", declared, ok=False, data={"exists": True}, arguments={})

    assert derived.grade is EvidenceGrade.NONE
    assert derived.facts == (), "a failed call contributed a fact via the wrong allowlist"


def test_3_an_on_failure_field_absent_from_data_yields_nothing() -> None:
    declared = ToolVerification(changes_state=True, evidence_fields_on_failure=("exit_code",))
    derived = evidence_for("run_task", declared, ok=False, data={"other": 1}, arguments={})

    assert derived.grade is EvidenceGrade.NONE
    assert derived.facts == ()


def test_4_tool_verification_of_reads_the_new_field_and_defaults_to_empty() -> None:
    class WithFailureFields(Tool):
        name = "x"
        description = "x"
        evidence_fields_on_failure: ClassVar[tuple[str, ...]] = ("a", "b")

        async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
            raise NotImplementedError

    class WithoutFailureFields(Tool):
        name = "y"
        description = "y"

        async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
            raise NotImplementedError

    assert ToolVerification.of(WithFailureFields()).evidence_fields_on_failure == ("a", "b")
    assert ToolVerification.of(WithoutFailureFields()).evidence_fields_on_failure == ()


def test_5_run_command_declares_the_same_fields_on_failure_as_on_success() -> None:
    tool = RunCommandTool()
    assert tool.evidence_fields_on_failure == tool.evidence_fields == (
        "command", "exit_code", "timed_out",
    )


def test_6_run_task_declares_the_same_fields_on_failure_as_on_success() -> None:
    """Plus `check` since the Phase 15 final gate: whether the configured task is diagnostic
    (`TaskRule.check`), which is what lets its failure be a finding. `run_command` runs an
    arbitrary allowlisted program, so nothing can say that for it, and it declares no such
    field -- its failures are never findings."""
    tool = RunTaskTool()
    assert tool.evidence_fields_on_failure == tool.evidence_fields == (
        "command", "exit_code", "timed_out", "check",
    )
    assert "check" not in RunCommandTool().evidence_fields_on_failure


# =================================================================================
# B. blocks_completion() -- the planned-task surface (7-12)
# =================================================================================


def test_7_a_failed_write_with_no_data_still_blocks_a_no_criteria_task() -> None:
    """T7 Mechanism A, the Phase 11C live finding: a no-criterion task whose only
    consequential step failed outright must not reach COMPLETE."""
    step = Step("s1", "make the folder", status=StepStatus.DONE, outcome=Outcome.TOOL_ERROR,
                verification=VerificationState.INCONCLUSIVE)
    step.tools_called = ["create_directory"]
    step.evidence = [EvidenceItem(tool="create_directory", ok=False, signal="error")]
    step.result = "The folder already exists."
    task = uncheckable_task(step)

    block = blocks_completion(task)

    assert block, "a failed action with no data must not count as having done something"
    assert "did not actually do anything" in block


def test_8_a_failed_command_with_declared_exit_fields_does_not_block() -> None:
    """"Run the tests" honestly failing must still complete -- the case the stricter,
    rejected Phase 11C fix broke."""
    step = Step("s1", "run the tests", status=StepStatus.DONE, outcome=Outcome.TOOL_ERROR,
                verification=VerificationState.INCONCLUSIVE)
    step.tools_called = ["run_task"]
    step.evidence = [
        EvidenceItem(
            tool="run_task", ok=False, signal="1 failed",
            facts=(StateFact(tool="run_task", key="exit_code", value="1"),),
            grade=EvidenceGrade.OBSERVATION,
        )
    ]
    step.result = "1 test failed."
    task = uncheckable_task(step)

    assert blocks_completion(task) == ""


def test_9_an_informational_read_with_no_declared_fields_does_not_block() -> None:
    step = Step("s1", "find what is due", status=StepStatus.DONE, outcome=Outcome.OK,
                verification=VerificationState.VERIFIED)
    step.tools_called = ["search_classroom"]
    step.evidence = [EvidenceItem(tool="search_classroom", ok=True, signal="found 2 item(s)")]
    task = uncheckable_task(step)

    assert blocks_completion(task) == ""


def test_10_a_search_that_succeeded_and_found_nothing_does_not_block() -> None:
    step = Step("s1", "find overdue work", status=StepStatus.EMPTY, outcome=Outcome.EMPTY,
                verification=VerificationState.VERIFIED)
    step.tools_called = ["search_classroom"]
    step.evidence = [EvidenceItem(tool="search_classroom", ok=True, signal="returned nothing")]
    task = uncheckable_task(step)

    assert blocks_completion(task) == ""


def test_11_a_plan_that_called_no_tool_at_all_still_blocks() -> None:
    """The original 11A/11B finding, still guarded: prose alone is not doing."""
    step = Step("s1", "ask the user which project they mean", status=StepStatus.DONE,
                outcome=Outcome.OK, verification=VerificationState.INCONCLUSIVE)
    step.result = "Which project did you mean?"
    task = uncheckable_task(step)

    assert blocks_completion(task), "a plan that called no tool must not complete"


def test_12_a_criterion_backed_task_is_unaffected_by_this_gate() -> None:
    """The no-action gate is scoped to tasks with no required criterion; a stated and
    satisfied criterion must not need this check at all."""
    from jarvis.core.tasks.criteria import CriterionKind, SuccessCriterion

    step = Step("s1", "run the tests", status=StepStatus.DONE, outcome=Outcome.OK,
                verification=VerificationState.VERIFIED)
    step.tools_called = []
    step.evidence = [
        EvidenceItem(
            tool="run_task", ok=True, signal="3 passed",
            facts=(
                StateFact(tool="run_task", key="command", value="tests"),
                StateFact(tool="run_task", key="exit_code", value="0"),
            ),
            grade=EvidenceGrade.STRUCTURED, changes_state=True,
        )
    ]
    criterion = SuccessCriterion(
        criterion_id="c1", description="the tests pass", kind=CriterionKind.COMMAND_SUCCEEDED,
        target="tests", status=VerificationState.VERIFIED, evidence="run_task: tests exited 0",
    )
    task = Task(objective="run the tests until they pass", criteria=[criterion])
    task.steps = [step]

    assert blocks_completion(task) == ""


# =================================================================================
# C. AgentLoop direct route -- the same question, asked without a task (13-15)
# =================================================================================


class _Write(Tool):
    """A consequential tool whose result is supplied per test."""

    name = "write_thing"
    description = "Write a thing."
    changes_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "exists")
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    def __init__(self, result: ToolResult) -> None:
        self._result = result

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return self._result


class _RunLike(Tool):
    """A consequential tool shaped like run_task: data on both branches.

    Like the real `run_task` since the Phase 15 final gate, it also reports `check` -- whether
    the command it ran is a configured diagnostic one. ``check=True`` is the tests; ``False`` is
    an install or a build, whose failure is not something the user asked to hear about.
    """

    name = "run_thing"
    description = "Run a thing."
    changes_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "check")
    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = ("command", "exit_code", "check")
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    def __init__(self, *, exit_code: int, check: bool = True) -> None:
        self._exit_code = exit_code
        self._check = check

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        ok = self._exit_code == 0
        data = {
            "command": "tests" if self._check else "install",
            "exit_code": self._exit_code,
            "check": self._check,
        }
        return ToolResult(ok=ok, content="ran", data=data)


def _direct_loop(llm: Any, registry: ToolRegistry, audit: AuditLog, settings: Any) -> AgentLoop:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.memory.working import WorkingMemory

    return AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, settings),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
    )


async def test_13_a_failed_write_with_no_data_is_inconclusive_on_the_direct_route(
    registry: ToolRegistry, audit: AuditLog, settings: Any,
) -> None:
    registry.register(_Write(ToolResult.failure("already exists")))
    llm = ScriptedLLM(
        [
            LLMResponse(tool_calls=(ToolCall(id="1", name="write_thing", arguments={}),)),
            LLMResponse(text="Done, it's there."),
        ]
    )
    agent = _direct_loop(llm, registry, audit, settings)

    result = await agent.run("make the thing", "s1")

    assert result.outcome is TurnOutcome.INCONCLUSIVE, (
        "a consequential attempt that established no fact must not report SUCCESS "
        "just because the model's own sentence sounded finished"
    )


async def test_14_a_failed_command_shaped_call_with_declared_exit_fields_stays_success(
    registry: ToolRegistry, audit: AuditLog, settings: Any,
) -> None:
    registry.register(_RunLike(exit_code=1))
    llm = ScriptedLLM(
        [
            LLMResponse(tool_calls=(ToolCall(id="1", name="run_thing", arguments={}),)),
            LLMResponse(text="The tests failed."),
        ]
    )
    agent = _direct_loop(llm, registry, audit, settings)

    result = await agent.run("run the tests", "s1")

    assert result.outcome is TurnOutcome.SUCCESS, (
        "an honest failing-command report establishes a fact and must not be downgraded"
    )


async def test_14b_a_failed_install_is_not_a_success_however_accurately_it_was_reported(
    registry: ToolRegistry, audit: AuditLog, settings: Any,
) -> None:
    """The counterpart (Phase 15 final gate): same exit code, same declared fields, but the
    command is not a configured check -- an install that failed did not do its job."""
    registry.register(_RunLike(exit_code=1, check=False))
    llm = ScriptedLLM(
        [
            LLMResponse(tool_calls=(ToolCall(id="1", name="run_thing", arguments={}),)),
            LLMResponse(text="The install failed with exit code 1."),
        ]
    )
    agent = _direct_loop(llm, registry, audit, settings)

    result = await agent.run("install the dependencies", "s1")

    assert result.outcome is TurnOutcome.INCONCLUSIVE


@pytest.mark.parametrize(
    "build_llm_and_registry",
    ["successful_write", "read_only", "casual"],
)
async def test_15_baseline_shapes_stay_success_on_the_direct_route(
    build_llm_and_registry: str, registry: ToolRegistry, audit: AuditLog, settings: Any,
) -> None:
    if build_llm_and_registry == "successful_write":
        registry.register(
            _Write(ToolResult.success("done", data={"path": "x", "exists": True}))
        )
        llm = ScriptedLLM(
            [
                LLMResponse(tool_calls=(ToolCall(id="1", name="write_thing", arguments={}),)),
                LLMResponse(text="Done."),
            ]
        )
        text = "make the thing"
    elif build_llm_and_registry == "read_only":
        registry.register(GetTimeTool())
        llm = ScriptedLLM(
            [
                LLMResponse(tool_calls=(ToolCall(id="1", name="get_time", arguments={}),)),
                LLMResponse(text="It is late."),
            ]
        )
        text = "what time is it?"
    else:
        llm = ScriptedLLM([LLMResponse(text="Good evening.")])
        text = "hello"

    agent = _direct_loop(llm, registry, audit, settings)
    result = await agent.run(text, "s1")

    assert result.outcome is TurnOutcome.SUCCESS


# =================================================================================
# D. Mechanism B -- audited, deliberately not fixed this phase (16)
# =================================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Phase 11D Mechanism B: a real, successful, but objective-irrelevant call "
        "still satisfies the no-action gate. Closing it needs criterion-binding or a "
        "clarification signal -- judged a larger, riskier change than this phase's "
        "narrow ok-or-facts fix. xfail_strict will fail this the day it is closed, so "
        "the fix gets an explicit acknowledgment here instead of a silent pass."
    ),
)
def test_16_an_irrelevant_but_successful_read_should_not_complete_a_no_criteria_task() -> None:
    step = Step("s1", "look into it", status=StepStatus.DONE, outcome=Outcome.OK,
                verification=VerificationState.VERIFIED)
    step.tools_called = ["read_file"]
    step.evidence = [
        EvidenceItem(
            tool="read_file", ok=True, signal="read",
            facts=(StateFact(tool="read_file", key="path", value="/unrelated/notes.txt"),),
            grade=EvidenceGrade.READBACK,
        )
    ]
    step.result = "I looked at an unrelated file and found nothing about release notes."
    task = uncheckable_task(step)

    assert blocks_completion(task) != "", (
        "a call that never touched what was asked should not be enough to finish"
    )

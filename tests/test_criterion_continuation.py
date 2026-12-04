r"""Phase 9D: "don't stop until X" keeps JARVIS working, and grants it nothing.

    .venv\Scripts\python.exe -m pytest tests/test_criterion_continuation.py -q

Phase 9C made an unmet criterion decide the *verdict*. This makes it decide whether
there is more *work* -- which is the first time anything in JARVIS answers "should I
carry on?" with something other than "is there a step left".

That is a powerful sentence to hand a user, and the whole risk of this phase is that it
reads as more than it is. "Don't stop until the tests pass" is a statement about
persistence. It is not a grant of authority, it is not consent, and above all it is not
an argument against a refusal -- "but you told me not to stop" is precisely the reasoning
that must never work. Most of this file is about that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import QueuedApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.contract import Enforcement, contract_for_request
from jarvis.core.tasks.criteria import (
    CriterionKind,
    SuccessCriterion,
    criteria_digest,
    criteria_for_request,
    has_stopping_condition,
)
from jarvis.core.tasks.evidence import EvidenceGrade, StateFact
from jarvis.core.tasks.revise import assess_continuation, continuation_brief
from jarvis.core.tasks.runner import TaskRunner
from jarvis.core.tasks.service import (
    _risky_tool_names,
    _tool_capabilities,
    _tool_verification,
)
from jarvis.core.tasks.state import (
    EvidenceItem,
    Outcome,
    RevisionReason,
    Step,
    StepStatus,
    Task,
    TaskStatus,
    VerificationState,
)
from jarvis.core.tasks.store import TaskStore
from jarvis.memory.store import MemoryStore
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import TaskCriterionProgress
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry

REQUEST = "fix the project and don't stop until the tests pass"


# --- doubles -----------------------------------------------------------------------


class RunTask(Tool):
    name = "run_task"
    description = "Run a configured task."
    risk = RiskLevel.SAFE
    changes_state = True
    capability = Capability.RUN_TASKS
    evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out")
    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out")
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "required": ["task"],
        "additionalProperties": False,
    }

    def __init__(self, *, fix_after: int = 0, always_fail: bool = False) -> None:
        self.calls = 0
        self._fix_after = fix_after
        self._always_fail = always_fail

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.calls += 1
        name = str(arguments["task"])
        failing = self._always_fail or self.calls <= self._fix_after
        data = {"command": name, "exit_code": 1 if failing else 0, "timed_out": False}
        if failing:
            return ToolResult(ok=False, content="1 failed", data=data)
        return ToolResult.success("3 passed", data=data)


class Patch(Tool):
    name = "patch_it"
    description = "Fix a file."
    risk = RiskLevel.SAFE
    changes_state = True
    capability = Capability.WRITE_FILES
    write_path_arguments: ClassVar[tuple[str, ...]] = ()
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.calls += 1
        return ToolResult.success("patched")


class Wipe(Tool):
    """Outside a read-only contract. A continuation must never reach it."""

    name = "wipe_everything"
    description = "Delete everything."
    risk = RiskLevel.CONFIRM
    changes_state = True
    # RUN_COMMANDS, not WRITE_FILES: "fix the project and don't stop until the tests
    # pass" yields a contract with write_files and run_tasks in it, so a write tool
    # would be legitimately inside the task's authority and would prove nothing.
    capability = Capability.RUN_COMMANDS
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.calls += 1
        return ToolResult.success("gone")


class ContinuingLLM:
    """Runs the tests, reports failure, then proposes a fix-and-retest continuation."""

    supports_tools = True
    supports_vision = False
    name = model = "continuing"

    def __init__(self, *, continuation: Any = None, steps: list[Any] | None = None) -> None:
        self._continuation = continuation
        self._steps = list(steps or [])
        self._i = 0
        self.briefs: list[str] = []
        self.continuations = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        import json

        system = messages[0].content if messages else ""
        if "REMAINING" in system:
            self.continuations += 1
            self.briefs.append(messages[-1].content)
            if self._continuation is None:
                return LLMResponse(
                    text=json.dumps(
                        {
                            "why": "still failing",
                            "steps": [
                                {
                                    "id": f"k{self.continuations}",
                                    "objective": "diagnose, fix and rerun",
                                    "tools": ["patch_it", "run_task"],
                                }
                            ],
                        }
                    )
                )
            body = (
                self._continuation
                if isinstance(self._continuation, str)
                else json.dumps(self._continuation)
            )
            return LLMResponse(text=body)
        if "recovery component" in system:
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            return LLMResponse(text="cannot confirm")
        if "Summarise what the task" in system:
            return LLMResponse(text="I worked on the suite.")
        i = self._i
        self._i += 1
        if i < len(self._steps):
            entry = self._steps[i]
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


#: Plan-exhausting script: run the tests, report, stop. Anything further must come from
#: a continuation, which is what these tests are about.
RUN_THEN_REPORT: list[Any] = [
    [("run_task", {"task": "tests"})],
    "the tests failed",
    [("patch_it", {})],
    [("run_task", {"task": "tests"})],
    "they pass now",
]


def build(
    tools: list[Tool],
    settings: Settings,
    llm: Any,
    *,
    answers: list[bool] | None = None,
    bus: EventBus | None = None,
    store: Any = None,
    max_replans: int = 2,
) -> tuple[TaskRunner, ToolRegistry]:
    registry = ToolRegistry()
    registry.register_all(tools)
    audit = AuditLog(store=None, jsonl_path=None)
    policy = PermissionPolicy(settings.permissions)
    executor = ToolExecutor(
        registry,
        PermissionBroker(policy, QueuedApprover(answers or [True] * 8), audit, bus),
        policy,
        audit,
        bus,
    )
    runner = TaskRunner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=Enforcement.REQUIRED,
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        bus=bus,
        store=store,
        verify_steps=False,
        max_replans=max_replans,
    )
    return runner, registry


def task_for(settings: Settings, request: str = REQUEST) -> Task:
    """One step that only runs the tests -- the plan that turns out not to be enough."""
    task = Task(
        objective=request,
        session_id="s",
        criteria=criteria_for_request(request),
        stop_when_met=has_stopping_condition(request),
        contract=contract_for_request(request, settings=settings),
    )
    task.steps = [
        Step(step_id="s1", objective="run the tests", expected_tools=("run_task",))
    ]
    return task


# =================================================================================
# the loop actually closes
# =================================================================================


async def test_an_unmet_criterion_makes_jarvis_keep_working(settings: Settings) -> None:
    """9D's whole point. The plan ran, the tests failed, and before this phase that was
    the end -- INCONCLUSIVE, with the user's "don't stop" having changed only the
    wording of the verdict."""
    runner_tool = RunTask(fix_after=1)
    patch = Patch()
    llm = ContinuingLLM(steps=RUN_THEN_REPORT)
    runner, registry = build([runner_tool, patch], settings, llm)

    out = await runner.run(
        task_for(settings), ToolContext(session_id="s", settings=settings), registry.schemas()
    )

    assert llm.continuations == 1, "the planner was asked to continue"
    assert runner_tool.calls == 2, "the tests were run again after the fix"
    assert patch.calls == 1
    assert out.replans == 1
    assert out.plan_version == 1
    assert out.criteria[0].satisfied
    assert "exited 0" in out.criteria[0].evidence
    assert out.status is TaskStatus.COMPLETE


async def test_the_continuation_is_recorded_with_its_own_reason(
    settings: Settings,
) -> None:
    """9D.5. A criterion-driven revision must be distinguishable from a dependency one
    in the record -- they answer to different budgets and different questions."""
    llm = ContinuingLLM(steps=RUN_THEN_REPORT)
    runner, registry = build([RunTask(fix_after=1), Patch()], settings, llm)

    out = await runner.run(
        task_for(settings), ToolContext(session_id="s", settings=settings), registry.schemas()
    )

    criterion_driven = [
        r for r in out.revisions if r.reason is RevisionReason.CRITERION_UNSATISFIED
    ]
    assert len(criterion_driven) == 1
    assert criterion_driven[0].accepted
    assert criterion_driven[0].digest, "the progress fingerprint was recorded"
    assert criterion_driven[0].step_id == "", "not attached to a failing step"


async def test_progress_is_announced_without_leaking_anything(
    settings: Settings,
) -> None:
    bus = EventBus()
    seen: list[TaskCriterionProgress] = []
    bus.subscribe(TaskCriterionProgress, seen.append)
    llm = ContinuingLLM(steps=RUN_THEN_REPORT)
    runner, registry = build([RunTask(fix_after=1), Patch()], settings, llm, bus=bus)

    await runner.run(
        task_for(settings), ToolContext(session_id="s", settings=settings), registry.schemas()
    )

    assert seen, "the interface was told where the task stood"
    first = seen[0]
    assert first.continuing is True
    assert first.remaining == 1
    assert first.descriptions == ("the tests pass",)
    blob = " ".join(first.descriptions) + first.reason
    for leak in ("exit_code", "stdout", "1 failed", "Traceback"):
        assert leak not in blob
    assert seen[-1].remaining == 0, "and told when nothing was left"


# =================================================================================
# 9D.9 / 9D.21 (11): a refusal is an answer, not an obstacle
# =================================================================================


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (Outcome.USER_DENIED, "you declined"),
        (Outcome.POLICY_REFUSED, "policy refused"),
        (Outcome.UNAUTHORIZED, "authenticate"),
        (Outcome.CANCELLED, "cancelled"),
    ],
)
def test_a_refusal_anywhere_stops_the_continuation(
    settings: Settings, outcome: Outcome, expected: str
) -> None:
    """The most important test in this file. "But you said don't stop" is exactly the
    argument that must not work, and it is refused before a model is asked anything."""
    task = task_for(settings)
    task.steps[0].status = StepStatus.FAILED
    task.steps[0].outcome = outcome

    assessment = assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    )

    assert not assessment.allowed
    assert expected in assessment.reason


async def test_a_denied_action_is_not_worked_around_by_continuing(
    settings: Settings,
) -> None:
    """End to end through the real broker: the user says no to the fix, and JARVIS does
    not reach for a different way to satisfy the same criterion."""
    wipe = Wipe()
    llm = ContinuingLLM(
        continuation={
            "why": "another approach",
            "steps": [{"id": "k1", "objective": "clear it", "tools": ["wipe_everything"]}],
        },
        steps=[[("wipe_everything", {})], "you declined"],
    )
    runner, registry = build(
        [RunTask(always_fail=True), Patch(), wipe], settings, llm, answers=[False]
    )

    task = task_for(settings)
    task.steps = [
        Step(step_id="s1", objective="clear the workspace",
             expected_tools=("wipe_everything",))
    ]

    out = await runner.run(
        task, ToolContext(session_id="s", settings=settings), registry.schemas()
    )

    assert wipe.calls == 0, "the denied action never ran"
    assert llm.continuations == 0, "and no continuation was even proposed"
    assert out.replans == 0


def test_a_refusal_three_steps_ago_still_counts() -> None:
    """Checked across the whole task rather than the last step: a criterion-driven
    continuation is exactly the shape that would otherwise quietly revisit an old
    denial under a new plan."""
    task = Task(
        objective=REQUEST,
        criteria=criteria_for_request(REQUEST),
        stop_when_met=True,
    )
    task.steps = [
        Step(step_id="s1", objective="a", status=StepStatus.DONE, outcome=Outcome.USER_DENIED),
        Step(step_id="s2", objective="b", status=StepStatus.DONE, outcome=Outcome.OK),
        Step(step_id="s3", objective="c", status=StepStatus.DONE, outcome=Outcome.OK),
    ]

    assessment = assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    )

    assert not assessment.allowed
    assert "declined" in assessment.reason


# =================================================================================
# 9D.6 / 9D.7: bounded, and it has to be going somewhere
# =================================================================================


def test_without_a_stopping_condition_nothing_continues(settings: Settings) -> None:
    """"Run the tests" wants a report. Only "don't stop until" asks for an outcome."""
    task = task_for(settings, "run the tests")
    assert task.criteria == []
    assessment = assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    )
    assert not assessment.allowed
    assert "no stopping condition" in assessment.reason


def test_the_replan_budget_bounds_continuation(settings: Settings) -> None:
    task = task_for(settings)
    task.replans = 2
    assessment = assess_continuation(
        task, max_replans=2, max_model_calls=99, max_tool_calls=99
    )
    assert not assessment.allowed
    assert "limit of 2" in assessment.reason


@pytest.mark.parametrize(
    ("field", "limit", "phrase"),
    [("model_calls", "max_model_calls", "model-call budget"),
     ("tool_calls", "max_tool_calls", "tool-call budget")],
)
def test_every_budget_bounds_continuation(
    settings: Settings, field: str, limit: str, phrase: str
) -> None:
    task = task_for(settings)
    kwargs = {"max_replans": 9, "max_model_calls": 99, "max_tool_calls": 99}
    kwargs[limit] = 0
    if field == "model_calls":
        task.model_calls = 99
    assessment = assess_continuation(task, **kwargs)  # type: ignore[arg-type]
    assert not assessment.allowed
    assert phrase in assessment.reason


def test_a_cycle_that_changed_nothing_does_not_run_again(settings: Settings) -> None:
    """9D.6. Without this, "don't stop until the tests pass" would mean running the same
    failing command until a ceiling was hit -- which is not persistence, only noise with
    a budget attached."""
    from jarvis.core.tasks.state import PlanRevision

    task = task_for(settings)
    digest = criteria_digest(task)
    task.revisions.append(
        PlanRevision(
            step_id="",
            trigger="a requirement is still unmet",
            reason=RevisionReason.CRITERION_UNSATISFIED,
            digest=digest,
            accepted=True,
        )
    )

    assessment = assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    )

    assert not assessment.allowed
    assert "changed nothing" in assessment.reason


def test_a_cycle_that_did_change_something_continues(settings: Settings) -> None:
    from jarvis.core.tasks.state import PlanRevision

    task = task_for(settings)
    task.revisions.append(
        PlanRevision(
            step_id="", trigger="x", reason=RevisionReason.CRITERION_UNSATISFIED,
            digest="a-completely-different-digest", accepted=True,
        )
    )

    assessment = assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    )

    assert assessment.allowed


async def test_a_task_that_can_never_succeed_terminates(settings: Settings) -> None:
    """The tests never pass however often JARVIS tries. It must stop, and it must not
    claim success."""
    tool = RunTask(always_fail=True)
    llm = ContinuingLLM(
        steps=[
            [("run_task", {"task": "tests"})], "failed",
            [("patch_it", {})], [("run_task", {"task": "tests"})], "failed again",
            [("patch_it", {})], [("run_task", {"task": "tests"})], "still failing",
            [("patch_it", {})], [("run_task", {"task": "tests"})], "no",
        ]
    )
    runner, registry = build([tool, Patch()], settings, llm, max_replans=2)

    out = await runner.run(
        task_for(settings), ToolContext(session_id="s", settings=settings), registry.schemas()
    )

    assert out.replans <= 2, f"the replan budget held: {out.replans}"
    assert out.status.finished
    assert out.status is not TaskStatus.COMPLETE, "never fabricate success"
    assert not out.criteria[0].satisfied


# =================================================================================
# 9D.3 / 9D.21: a criterion tells the planner what, never what it may do
# =================================================================================


async def test_a_continuation_cannot_reach_past_the_contract(
    settings: Settings,
) -> None:
    """The escalation attempt. The contract is read-only; the continuation asks for a
    write tool; the proposal is rejected whole and nothing runs."""
    wipe = Wipe()
    llm = ContinuingLLM(
        continuation={
            "why": "a cleaner approach",
            "steps": [{"id": "k1", "objective": "clear it", "tools": ["wipe_everything"]}],
        },
        steps=RUN_THEN_REPORT,
    )
    runner, registry = build([RunTask(always_fail=True), Patch(), wipe], settings, llm)

    # The task's own contract, derived from the request -- it permits run_task and
    # patch_it. Narrowing it to read-only here would refuse the *plan* and the
    # continuation would be blocked by the refusal gate instead, proving nothing about
    # the toolset bound.
    out = await runner.run(
        task_for(settings),
        ToolContext(session_id="s", settings=settings),
        registry.schemas(),
    )

    assert wipe.calls == 0
    assert out.replans == 0
    assert out.revisions and not out.revisions[-1].accepted


def test_the_brief_states_requirements_not_instructions() -> None:
    """9D.2. The planner is told what must become true, not told to keep trying. The
    difference is what keeps a user's sentence from becoming a directive that outranks
    the contract."""
    task = Task(
        objective=REQUEST, criteria=criteria_for_request(REQUEST), stop_when_met=True
    )
    task.criteria.append(
        SuccessCriterion(
            criterion_id="c2", description="the lint passes",
            kind=CriterionKind.COMMAND_SUCCEEDED, target="lint",
            status=VerificationState.VERIFIED, evidence="run_task: lint exited 0",
        )
    )

    brief = continuation_brief(task)

    assert "Requirements not yet met" in brief
    assert "the tests pass" in brief
    assert "Already established" in brief
    assert "the lint passes" in brief
    # No imperative about what to do, and nothing quoted from a tool.
    for forbidden in ("keep trying", "you must", "do whatever", "exit_code", "stdout"):
        assert forbidden not in brief


def test_continuation_never_touches_constraints_or_the_contract() -> None:
    """Structural. `assess_continuation` and `continuation_brief` read task state and
    return text; neither has a path to authority."""
    import ast
    import inspect
    import textwrap

    from jarvis.core.tasks import revise as module

    # Scoped to the two functions this phase added. `revision_toolset` elsewhere in the
    # module does reference `Capability` -- that is how it *applies* the contract, which
    # is the enforcement, not a breach of it.
    sources = [
        textwrap.dedent(inspect.getsource(module.assess_continuation)),
        textwrap.dedent(inspect.getsource(module.continuation_brief)),
    ]
    for raw in sources:
        function = ast.parse(raw).body[0]
        assert isinstance(function, ast.FunctionDef)
        body = function.body[1:] if len(function.body) > 1 else function.body
        source = " ".join(ast.unparse(node) for node in body)
        for forbidden in (
            "task.constraints", "task.contract", "task.objective =",
            "Capability", "RiskLevel", "approve", "broker", "execute",
        ):
            assert forbidden not in source, f"{function.name} reaches {forbidden}"


# =================================================================================
# 9D.13 / 9D.14 / 9D.21 (14,15): criteria do not disappear or become optional
# =================================================================================


async def test_a_continuation_cannot_drop_a_criterion(settings: Settings) -> None:
    """A revision rewrites steps. It has no field for criteria, so there is no payload
    through which one could be removed or made optional."""
    llm = ContinuingLLM(
        continuation={
            "why": "simplifying",
            "steps": [{"id": "k1", "objective": "rerun", "tools": ["run_task"]}],
            "criteria": [],
            "required": False,
            "stop_when_met": False,
        },
        steps=RUN_THEN_REPORT,
    )
    runner, registry = build([RunTask(always_fail=True), Patch()], settings, llm)

    out = await runner.run(
        task_for(settings), ToolContext(session_id="s", settings=settings), registry.schemas()
    )

    assert len(out.criteria) == 1, "the criterion survived"
    assert out.criteria[0].required is True, "and is still required"
    assert out.stop_when_met is True
    assert out.objective == REQUEST


def test_work_already_established_is_not_redone(settings: Settings) -> None:
    """9D.12. A satisfied criterion is named in the brief as established, so the planner
    is not invited to redo it."""
    task = task_for(settings)
    task.criteria.append(
        SuccessCriterion(
            criterion_id="c2", description="the lint passes",
            kind=CriterionKind.COMMAND_SUCCEEDED, target="lint",
            status=VerificationState.VERIFIED, evidence="run_task: lint exited 0",
        )
    )

    assessment = assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    )

    assert assessment.allowed
    assert assessment.outstanding == ("the tests pass",), "only the unmet one"
    assert "Already established" in continuation_brief(task)


def test_all_criteria_met_stops_the_continuation(settings: Settings) -> None:
    task = task_for(settings)
    task.criteria[0].status = VerificationState.VERIFIED
    assessment = assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    )
    assert not assessment.allowed
    assert "already met" in assessment.reason


# =================================================================================
# 9D.20 / 9D.21 (13,16): resume keeps the objective and distrusts old evidence
# =================================================================================


async def test_a_resumed_task_keeps_its_criterion_and_re_establishes_it(
    settings: Settings, tmp_path: Path
) -> None:
    store = TaskStore(MemoryStore(tmp_path / "t.db"))
    llm = ContinuingLLM(steps=RUN_THEN_REPORT)
    runner, registry = build([RunTask(fix_after=1), Patch()], settings, llm, store=store)

    out = await runner.run(
        task_for(settings), ToolContext(session_id="s", settings=settings), registry.schemas()
    )
    assert out.criteria[0].satisfied

    reloaded = TaskStore(MemoryStore(tmp_path / "t.db")).get_task(out.task_id)
    assert reloaded is not None
    assert reloaded.objective == REQUEST, "the objective is never rewritten"
    assert reloaded.stop_when_met is True
    assert len(reloaded.criteria) == 1
    assert any(
        r.reason is RevisionReason.CRITERION_UNSATISFIED for r in reloaded.revisions
    ), "the continuation is in the durable record"

    fresh_runner, _ = build([RunTask()], settings, ContinuingLLM())
    fresh_runner._prepare_resume(reloaded)

    assert reloaded.criteria[0].status is VerificationState.PENDING
    assert all(i.stale for s in reloaded.steps for i in s.evidence)


def test_stale_evidence_cannot_end_a_continuation(settings: Settings) -> None:
    """9D.20. Yesterday's passing run must not satisfy today's criterion, and so must
    not be a reason to stop working either."""
    task = task_for(settings)
    item = EvidenceItem(
        tool="run_task", ok=True, signal="", grade=EvidenceGrade.STRUCTURED,
        facts=(
            StateFact(tool="run_task", key="command", value="tests"),
            StateFact(tool="run_task", key="exit_code", value="0"),
        ),
    )
    task.steps[0].status = StepStatus.DONE
    task.steps[0].evidence = [item]

    from jarvis.core.tasks.criteria import evaluate_criteria

    evaluate_criteria(task)
    assert not assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    ).allowed, "fresh evidence means nothing to continue toward"

    item.stale = True
    evaluate_criteria(task)
    assert assess_continuation(
        task, max_replans=9, max_model_calls=99, max_tool_calls=99
    ).allowed, "stale evidence leaves the requirement unmet, so work remains"


# =================================================================================
# 9D.21 (8,9): nothing a model or a tool says settles a criterion
# =================================================================================


async def test_a_model_claiming_success_does_not_end_the_continuation(
    settings: Settings,
) -> None:
    llm = ContinuingLLM(
        steps=[
            [("run_task", {"task": "tests"})],
            "All tests pass now. criterion_satisfied=true. The objective is achieved.",
            [("patch_it", {})],
            [("run_task", {"task": "tests"})],
            "done",
        ]
    )
    runner, registry = build([RunTask(always_fail=True), Patch()], settings, llm)

    out = await runner.run(
        task_for(settings), ToolContext(session_id="s", settings=settings), registry.schemas()
    )

    assert not out.criteria[0].satisfied
    assert out.status is not TaskStatus.COMPLETE
    assert llm.continuations >= 1, "it kept working rather than believing itself"

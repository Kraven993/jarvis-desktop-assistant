r"""A task is COMPLETE only when its objective was proven -- never because something else worked.

    .venv\Scripts\python.exe -m pytest tests/test_terminal_truth.py -q

Phase 15 final gate. The completion boundary (`blocks_completion`, reached from `_settle` and
from `_land_honest_terminus`) used to look at a step's own outcome only for a task that stated a
success criterion. A task that stated none -- which is every assignment task -- was judged by one
question, "did *anything* succeed?", so a successful read followed by a write that failed
completed, and the turn was reported as done. An earlier success compensated for a later failure.

These tests pin the replacement rule from both directions:

* a step that is FAILED, BLOCKED, refused, denied, unconfirmed (when it had to change something) or
  unfinished, and that no recovery repaired, keeps the task from COMPLETE however much else worked;
* the cases that are legitimately complete stay complete: an objective the user's own criterion
  proves, a search that found nothing, a command that honestly reported a failing result, and a
  failure that a recovery step really repaired.

They also pin what the user is *told*: a task that is not COMPLETE must not read as though it
were, whatever the model's own closing summary says.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.completion import blocks_completion
from jarvis.core.tasks.criteria import CriterionKind, SuccessCriterion
from jarvis.core.tasks.evidence import EvidenceGrade, StateFact, ToolVerification
from jarvis.core.tasks.state import (
    ApprovalState,
    EvidenceItem,
    Outcome,
    Step,
    StepStatus,
    Task,
    TaskStatus,
    VerificationState,
)
from jarvis.models.router import NoEligibleModel
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.errors import ProviderError
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.builtin.clarify import AskUserTool
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_runner

# =============================================================================================
# Tools
# =============================================================================================

_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "additionalProperties": False,
}


class ReadNote(Tool):
    """An ordinary successful read that declares a fact -- the 'earlier success'."""

    name = "read_note"
    description = "Read the note."
    reads_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "count")
    parameters: ClassVar[dict[str, Any]] = _PARAMS

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success("the note", data={"path": "notes/a.txt", "count": 1})


class FindNothing(Tool):
    """A search that ran and found that the thing does not exist."""

    name = "find_note"
    description = "Look for the note."
    reads_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("count",)
    parameters: ClassVar[dict[str, Any]] = _PARAMS

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success("no such note", data={"count": 0, "empty": True})


class WriteNote(Tool):
    """A consequential write. ``works`` decides whether the disk accepts it."""

    name = "write_note"
    description = "Write the note."
    changes_state = True
    identity_arguments = ("path",)
    risk = RiskLevel.LOW
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "exists")
    parameters: ClassVar[dict[str, Any]] = _PARAMS
    works: ClassVar[bool] = False

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not type(self).works:
            return ToolResult.failure("the disk is full")
        path = arguments.get("path", "notes/b.txt")
        return ToolResult.success("wrote it", data={"path": path, "exists": True})


class GuardedWrite(WriteNote):
    """The same write, behind a human prompt."""

    name = "guarded_write"
    risk = RiskLevel.CONFIRM


#: The real default configuration's diagnostic tasks (`TaskRule.check=True`).
CHECK_TASKS = frozenset({"tests", "lint", "typecheck", "doctor"})


class RunSuite(Tool):
    """Stands in for `run_task`: its exit code is its own, and it reports it either way.

    Like the real tool it also reports `check` -- whether the named task is a configured
    diagnostic one -- which is what lets a failing *test run* be a finding while a failing
    *install* stays a failure.
    """

    name = "run_task"
    description = "Run the tests."
    changes_state = True
    risk = RiskLevel.LOW
    evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out", "check")
    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = (
        "command", "exit_code", "timed_out", "check",
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "additionalProperties": False,
    }
    exit_code: ClassVar[int] = 1

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        code = type(self).exit_code
        task = str(arguments.get("task", "tests"))
        data = {
            "command": task, "exit_code": code, "timed_out": False, "check": task in CHECK_TASKS,
        }
        return ToolResult(ok=code == 0, content=f"tests exited {code}", data=data)


@pytest.fixture(autouse=True)
def _reset() -> Any:
    WriteNote.works = False
    RunSuite.exit_code = 1
    yield


# =============================================================================================
# Harness
# =============================================================================================

_SUMMARY = "Everything is done and the note is saved."


class Script:
    """A model that plays a fixed sequence. Its last turn repeats, so it is also the summary."""

    supports_tools = True
    supports_vision = False
    name = model = "script"

    def __init__(self, *turns: Any) -> None:
        self._turns = list(turns)
        self.calls = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.calls += 1
        turn = self._turns[min(self.calls - 1, len(self._turns) - 1)]
        if isinstance(turn, BaseException):
            raise turn
        if isinstance(turn, str):
            return LLMResponse(text=turn)
        name, args = turn
        return LLMResponse(
            text="", tool_calls=(ToolCall(id=f"c{self.calls}", name=name, arguments=args),)
        )


def build_runner(
    settings: Settings,
    tmp_path: Any,
    model: Any,
    *,
    answers: list[bool] | None = None,
    step_iterations: int = 3,
) -> Any:
    registry = ToolRegistry()
    registry.register_all(
        [ReadNote(), FindNothing(), WriteNote(), GuardedWrite(), RunSuite(), AskUserTool()]
    )
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    executor = make_executor(registry, audit, settings, answers=answers or [])
    verification = {t.name: ToolVerification.of(t) for t in registry.all()}
    return unscoped_runner(
        model,
        executor,
        verify_steps=True,
        risky_tools=frozenset({"guarded_write"}),
        tool_verification=verification,
        audit=audit,
        max_seconds=20.0,
        step_iterations=step_iterations,
        # No recovery and no replanning: these tests are about what the *plan as written* is
        # allowed to be called when it ends, not about whether the model could have saved it.
        max_recovery_attempts=0,
        max_replans=0,
    )


def plan(*steps: tuple[str, str, tuple[str, ...]]) -> Task:
    task = Task(objective="read the note, then save the new one")
    task.steps = [Step(sid, objective, expected_tools=tools) for sid, objective, tools in steps]
    return task


async def execute(settings: Settings, tmp_path: Any, model: Any, task: Task, **kw: Any) -> Task:
    runner = build_runner(settings, tmp_path, model, **kw)
    await runner.run(task, ToolContext(session_id="t", settings=settings), None)
    return task


def said(task: Task) -> str:
    """What the user is shown for a finished task: its answer, else the reason it stopped."""
    return task.final_answer or task.failure_reason


READ_THEN_WRITE = (
    ("s1", "read the note", ("read_note",)),
    ("s2", "write the new note", ("write_note",)),
)


def _step_calls(*calls: str) -> Script:
    """One tool call per model turn, each followed by a one-line step conclusion."""
    turns: list[Any] = []
    for call in calls:
        turns.extend([(call, {"path": "notes/b.txt"}), f"did {call}"])
    turns.append(_SUMMARY)
    return Script(*turns)


# =============================================================================================
# A, B, C -- the defect, end to end through the real runner
# =============================================================================================


async def test_a_a_successful_step_then_a_failed_required_step_is_not_complete(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(*READ_THEN_WRITE)

    await execute(settings, tmp_path, _step_calls("read_note", "write_note"), task)

    assert [s.status for s in task.steps] == [StepStatus.DONE, StepStatus.FAILED]
    assert task.status is not TaskStatus.COMPLETE
    assert task.status is TaskStatus.INCONCLUSIVE, task.status.value


async def test_b_a_successful_read_then_a_failed_write_is_not_complete(
    settings: Settings, tmp_path: Any
) -> None:
    """The same shape inside one step: the read worked, the write the step existed for did not."""
    task = plan(("s1", "read the note and save the new one", ("read_note", "write_note")))
    model = Script(
        ("read_note", {}), ("write_note", {"path": "notes/b.txt"}), "I read it; the write failed",
        _SUMMARY,
    )

    await execute(settings, tmp_path, model, task)

    assert task.steps[0].status is StepStatus.FAILED
    assert task.status is not TaskStatus.COMPLETE


async def test_c_a_successful_investigation_then_a_failed_required_action(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(
        ("s1", "look at the note", ("read_note",)),
        ("s2", "look again, to be thorough", ("read_note",)),
        ("s3", "save the new note", ("write_note",)),
    )

    await execute(settings, tmp_path, _step_calls("read_note", "read_note", "write_note"), task)

    assert [s.status for s in task.steps] == [
        StepStatus.DONE, StepStatus.DONE, StepStatus.FAILED,
    ]
    assert task.status is not TaskStatus.COMPLETE


async def test_a_failed_step_in_the_middle_is_not_forgotten_by_what_follows_it(
    settings: Settings, tmp_path: Any
) -> None:
    """The write fails, an independent read afterwards succeeds -- the failure still stands."""
    task = plan(
        ("s1", "read the note", ("read_note",)),
        ("s2", "save the new note", ("write_note",)),
        ("s3", "read the note again", ("read_note",)),
    )

    await execute(settings, tmp_path, _step_calls("read_note", "write_note", "read_note"), task)

    assert task.steps[1].status is StepStatus.FAILED
    assert task.steps[2].status is StepStatus.DONE
    assert task.status is not TaskStatus.COMPLETE


async def test_the_same_plan_with_a_working_write_does_complete(
    settings: Settings, tmp_path: Any
) -> None:
    """The control: nothing above is simply 'every plan with a write is incomplete'."""
    WriteNote.works = True
    task = plan(*READ_THEN_WRITE)

    await execute(settings, tmp_path, _step_calls("read_note", "write_note"), task)

    assert [s.status for s in task.steps] == [StepStatus.DONE, StepStatus.DONE]
    assert task.status is TaskStatus.COMPLETE
    assert task.final_answer == _SUMMARY


# =============================================================================================
# Wording -- the user is never told 'done' for a task that was not proven
# =============================================================================================


async def test_the_user_is_not_told_it_is_done_when_a_required_step_failed(
    settings: Settings, tmp_path: Any
) -> None:
    """The model's own closing summary says everything is done. It is not what leads the message."""
    task = plan(*READ_THEN_WRITE)

    await execute(settings, tmp_path, _step_calls("read_note", "write_note"), task)

    text = said(task)
    assert text.startswith("Not complete"), text
    assert "s2" in text, "the step that did not work is named"
    assert not task.final_answer, "a task that did not complete carries no 'answer'"
    assert text.index("Not complete") < text.index("Everything is done")


# =============================================================================================
# Preserved: what legitimately completes
# =============================================================================================


async def test_d_a_failed_step_does_not_matter_once_the_users_own_criterion_is_proven(
    settings: Settings, tmp_path: Any
) -> None:
    """The user said what success is and the tests passed; an earlier failed attempt is history."""
    RunSuite.exit_code = 0
    task = Task(
        objective="get the tests passing",
        criteria=[
            SuccessCriterion(
                criterion_id="c1", description="the tests pass",
                kind=CriterionKind.COMMAND_SUCCEEDED, target="tests",
            )
        ],
    )
    task.steps = [
        Step("s1", "save the helper", expected_tools=("write_note",)),
        Step("s2", "run the tests", expected_tools=("run_task",)),
    ]
    model = Script(
        ("write_note", {"path": "notes/b.txt"}), "the write failed",
        ("run_task", {"task": "tests"}), "the suite is green",
        "The tests pass.",
    )

    await execute(settings, tmp_path, model, task)

    assert task.steps[0].status is StepStatus.FAILED
    assert task.criteria[0].satisfied
    assert task.status is TaskStatus.COMPLETE


async def test_e_an_honest_failing_test_report_is_still_a_complete_task(
    settings: Settings, tmp_path: Any
) -> None:
    """'Run the tests and tell me what happens' -- the command's own failure is the finding."""
    RunSuite.exit_code = 1
    task = plan(("s1", "run the tests and report", ("run_task",)))
    model = Script(("run_task", {"task": "tests"}), "two tests fail", "Two tests fail.")

    await execute(settings, tmp_path, model, task)

    assert task.steps[0].status is StepStatus.FAILED, "the command did exit non-zero"
    assert task.status is TaskStatus.COMPLETE
    # The model's account, then JARVIS's own note that a failed check is what the task stands
    # on -- so "complete" can never read as "the tests pass".
    assert task.final_answer.startswith("Two tests fail.")
    assert "the 'tests' check ran and reported failure (exit code 1)" in task.final_answer
    assert "not a sign that what the check covers works" in task.final_answer


async def test_a_search_that_found_nothing_is_still_a_complete_task(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(
        ("s1", "read the note", ("read_note",)),
        ("s2", "look for a second note", ("find_note",)),
    )

    await execute(settings, tmp_path, _step_calls("read_note", "find_note"), task)

    assert task.steps[1].status is StepStatus.EMPTY
    assert task.status is TaskStatus.COMPLETE


async def test_a_task_whose_objective_was_already_met_completes_without_changing_anything(
    settings: Settings, tmp_path: Any
) -> None:
    """Looking, and finding nothing to do, is a finished task -- not a failed one."""
    task = plan(("s1", "check whether the note is already there", ("read_note",)))

    await execute(settings, tmp_path, _step_calls("read_note"), task)

    assert task.status is TaskStatus.COMPLETE


# =============================================================================================
# Every other way a step can fail to deliver
# =============================================================================================


async def test_a_denied_action_is_never_complete(settings: Settings, tmp_path: Any) -> None:
    task = plan(
        ("s1", "read the note", ("read_note",)),
        ("s2", "save it, with permission", ("guarded_write",)),
    )

    await execute(
        settings, tmp_path, _step_calls("read_note", "guarded_write"), task, answers=[False]
    )

    assert task.steps[1].outcome is Outcome.USER_DENIED
    assert task.status is TaskStatus.CANCELLED
    assert "Everything is done" not in said(task).split("\n")[0]


async def test_a_question_for_the_user_is_blocked_not_complete(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(
        ("s1", "read the note", ("read_note",)),
        ("s2", "find out which note they mean", ("ask_user",)),
    )
    model = Script(
        ("read_note", {}), "read",
        ("ask_user", {"question": "Which note did you mean?"}),
        _SUMMARY,
    )

    await execute(settings, tmp_path, model, task)

    assert task.steps[1].status is StepStatus.BLOCKED
    assert task.status is TaskStatus.BLOCKED


async def test_a_provider_failure_inside_a_step_after_a_success_is_not_complete(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(*READ_THEN_WRITE)
    model = Script(("read_note", {}), "read", ProviderError("the model went away"))

    await execute(settings, tmp_path, model, task)

    assert task.steps[1].status is StepStatus.FAILED
    assert task.steps[1].outcome is Outcome.TRANSIENT
    assert task.status is not TaskStatus.COMPLETE


async def test_exhausting_every_provider_after_a_success_is_not_complete(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(*READ_THEN_WRITE)
    model = Script(("read_note", {}), "read", NoEligibleModel("every model is rate limited"))

    await execute(settings, tmp_path, model, task)

    assert task.status.finished
    assert task.status is not TaskStatus.COMPLETE
    assert "Everything is done" not in said(task)


async def test_a_provider_that_dies_while_a_failed_step_is_being_repaired_is_not_complete(
    settings: Settings, tmp_path: Any
) -> None:
    """The exception path: recovery is asked for, the model is gone, `_abandon` lands the status.

    Before this fix the only plan step had settled DONE-but-unconfirmed (a consequential write
    whose tool declares no post-state) and an earlier read had 'done something' -- so the abandon
    path found nothing blocking and completed."""
    runner_model = Script(("read_note", {}), "read", ("write_note", {"path": "notes/b.txt"}), "ok",
                          NoEligibleModel("every model is rate limited"))
    WriteNote.works = True

    class Undeclared(WriteNote):
        evidence_fields: ClassVar[tuple[str, ...]] = ()

    task = plan(*READ_THEN_WRITE)
    registry = ToolRegistry()
    registry.register_all([ReadNote(), Undeclared()])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    runner = unscoped_runner(
        runner_model,
        make_executor(registry, audit, settings),
        verify_steps=True,
        risky_tools=frozenset(),
        tool_verification={t.name: ToolVerification.of(t) for t in registry.all()},
        audit=audit,
        max_seconds=20.0,
        step_iterations=3,
    )

    await runner.run(task, ToolContext(session_id="t", settings=settings), None)

    assert task.steps[1].verification is not VerificationState.VERIFIED
    assert task.status is not TaskStatus.COMPLETE


# =============================================================================================
# The rule itself, on hand-built tasks (so each clause is pinned alone)
# =============================================================================================


def _step(
    sid: str,
    status: StepStatus,
    outcome: Outcome = Outcome.OK,
    *,
    ok: bool = True,
    verification: VerificationState = VerificationState.VERIFIED,
    **kw: Any,
) -> Step:
    step = Step(sid, f"objective of {sid}", status=status, outcome=outcome)
    step.verification = verification
    step.tools_called = ["read_note"]
    step.evidence = [
        EvidenceItem(
            tool="read_note", ok=ok, signal="read" if ok else "error",
            facts=(StateFact(tool="read_note", key="path", value="a"),) if ok else (),
            grade=EvidenceGrade.READBACK if ok else EvidenceGrade.NONE,
        )
    ]
    for key, value in kw.items():
        setattr(step, key, value)
    return step


def _task(*steps: Step) -> Task:
    task = Task(objective="do the thing")
    task.steps = list(steps)
    task.status = TaskStatus.EXECUTING
    return task


GOOD = _step  # readability: GOOD("s1", StepStatus.DONE) is a step that worked


def test_one_good_step_alone_does_not_block() -> None:
    assert blocks_completion(_task(GOOD("s1", StepStatus.DONE))) == ""


@pytest.mark.parametrize(
    ("label", "bad", "phrase"),
    [
        (
            "a failed tool",
            lambda: _step("s2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                          verification=VerificationState.FAILED),
            "step [s2]",
        ),
        (
            "a provider error",
            lambda: _step("s2", StepStatus.FAILED, Outcome.TRANSIENT, ok=False,
                          verification=VerificationState.FAILED),
            "step [s2]",
        ),
        (
            "a step waiting on a question for the user",
            lambda: _step("s2", StepStatus.BLOCKED, Outcome.OK,
                          verification=VerificationState.FAILED),
            "step [s2]",
        ),
        (
            "a step that needs an account JARVIS is not signed in to",
            lambda: _step("s2", StepStatus.BLOCKED, Outcome.UNAUTHORIZED, ok=False,
                          verification=VerificationState.FAILED),
            "not signed in",
        ),
        (
            "a change that was planned and never made",
            lambda: _step("s2", StepStatus.EMPTY, Outcome.EMPTY, ok=False, verify_required=True,
                          verification=VerificationState.INCONCLUSIVE),
            "step [s2]",
        ),
        (
            "a change that could not be confirmed",
            lambda: _step("s2", StepStatus.DONE, Outcome.OK, verify_required=True,
                          verification=VerificationState.INCONCLUSIVE),
            "step [s2]",
        ),
        (
            "a step whose verification failed",
            lambda: _step("s2", StepStatus.DONE, Outcome.OK,
                          verification=VerificationState.FAILED),
            "step [s2]",
        ),
        (
            "a refusal",
            lambda: _step("s2", StepStatus.FAILED, Outcome.POLICY_REFUSED, ok=False,
                          verification=VerificationState.FAILED),
            "not permitted",
        ),
        (
            "a denial",
            lambda: _step("s2", StepStatus.FAILED, Outcome.USER_DENIED, ok=False,
                          verification=VerificationState.FAILED),
            "you declined",
        ),
        (
            "an unanswered approval",
            lambda: _step("s2", StepStatus.PENDING, approval=ApprovalState.REQUIRED),
            "waiting for you",
        ),
        (
            "a step still running",
            lambda: _step("s2", StepStatus.RUNNING),
            "still running",
        ),
        (
            "a call that was started and never settled",
            lambda: _step("s2", StepStatus.INTERRUPTED, pending_call="write_note"),
            "never established",
        ),
        (
            "a step that never ran",
            lambda: _step("s2", StepStatus.PENDING),
            "never ran",
        ),
    ],
)
def test_an_earlier_success_never_compensates_for_this(
    label: str, bad: Any, phrase: str
) -> None:
    task = _task(GOOD("s1", StepStatus.DONE), bad())

    block = blocks_completion(task)

    assert block, f"{label}: the task must not be completable"
    assert phrase in block, f"{label}: {block!r}"


def test_the_order_of_the_steps_does_not_matter() -> None:
    bad = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                verification=VerificationState.FAILED)

    assert blocks_completion(_task(bad, GOOD("s2", StepStatus.DONE)))
    assert blocks_completion(_task(GOOD("s2", StepStatus.DONE), bad))


def test_a_failure_that_still_carries_a_declared_observation_is_a_finding_not_a_fault() -> None:
    """A diagnostic command that ran and honestly reported failure: its exit code, and the
    configuration's word (`check=true`) that reporting is what it is for."""
    ran = _step("s2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                verification=VerificationState.FAILED)
    ran.evidence = [
        EvidenceItem(
            tool="run_task", ok=False, signal="1 failed",
            facts=(
                StateFact(tool="run_task", key="exit_code", value="1"),
                StateFact(tool="run_task", key="check", value="true"),
            ),
            grade=EvidenceGrade.OBSERVATION,
        )
    ]

    assert blocks_completion(_task(GOOD("s1", StepStatus.DONE), ran)) == ""


def test_an_accurately_observed_failure_of_a_command_that_is_not_a_check_still_blocks() -> None:
    """The same exit code from an install or a build -- `check` absent or false -- is a step
    that did not do its job, however faithfully the failure was reported."""
    for facts in (
        (StateFact(tool="run_task", key="exit_code", value="1"),),
        (
            StateFact(tool="run_task", key="exit_code", value="1"),
            StateFact(tool="run_task", key="check", value="false"),
        ),
    ):
        ran = _step("s2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                    verification=VerificationState.FAILED)
        ran.evidence = [
            EvidenceItem(tool="run_task", ok=False, signal="exit 1", facts=facts,
                         grade=EvidenceGrade.OBSERVATION)
        ]

        assert "step [s2] failed" in blocks_completion(_task(GOOD("s1", StepStatus.DONE), ran))


def test_an_observation_does_not_excuse_a_failed_write_in_the_same_step() -> None:
    mixed = _step("s2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                  verification=VerificationState.FAILED)
    mixed.evidence = [
        EvidenceItem(
            tool="run_task", ok=False, signal="1 failed",
            facts=(StateFact(tool="run_task", key="exit_code", value="1"),),
            grade=EvidenceGrade.OBSERVATION,
        ),
        EvidenceItem(tool="write_note", ok=False, signal="error", changes_state=True),
    ]

    assert blocks_completion(_task(GOOD("s1", StepStatus.DONE), mixed))


def test_an_observation_on_a_provider_failure_does_not_count() -> None:
    interrupted = _step("s2", StepStatus.FAILED, Outcome.TRANSIENT, ok=False,
                        verification=VerificationState.FAILED)
    interrupted.evidence = [
        EvidenceItem(
            tool="run_task", ok=False, signal="1 failed",
            facts=(StateFact(tool="run_task", key="exit_code", value="1"),),
            grade=EvidenceGrade.OBSERVATION,
        )
    ]

    assert blocks_completion(_task(GOOD("s1", StepStatus.DONE), interrupted))


def _recovery(rid: str, of: str, status: StepStatus, **kw: Any) -> Step:
    step = _step(rid, status, **kw)
    step.recovers = of
    return step


def test_a_failed_read_that_a_recovery_read_again_no_longer_blocks() -> None:
    """A failed *read* (``verify_required`` False): a second read that worked is a repair --
    there is nothing a read could have done to the world. Failed writes: see below and
    `tests/test_repair_requires_the_change.py`, which run the real runner."""
    failed = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                   verification=VerificationState.FAILED)
    assert not failed.verify_required
    repaired = _recovery("s1-r1", "s1", StepStatus.DONE)

    assert blocks_completion(_task(failed, repaired)) == ""


def test_a_failed_write_is_not_repaired_by_a_recovery_that_did_not_change_anything() -> None:
    """Phase 15 final-gate review. The same shape as above with a *write* -- the recovery is a
    DONE, verified read -- used to count as a repair. It is not one."""
    failed = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False, verify_required=True,
                   expected_target="path=a", verification=VerificationState.FAILED)
    read_only = _recovery("s1-r1", "s1", StepStatus.DONE, expected_target="path=a")

    assert "step [s1] failed" in blocks_completion(_task(GOOD("s0", StepStatus.DONE), failed,
                                                         read_only))


def test_a_failed_write_is_repaired_only_by_a_verified_change_to_its_own_target() -> None:
    failed = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False, verify_required=True,
                   expected_target="path=a", verification=VerificationState.FAILED)

    def write(target: str, verification: VerificationState) -> Step:
        return _recovery("s1-r1", "s1", StepStatus.DONE, verify_required=True,
                         expected_target=target, verification=verification)

    good = GOOD("s0", StepStatus.DONE)
    assert blocks_completion(_task(good, failed, write("path=a", VerificationState.VERIFIED))) == ""
    assert blocks_completion(_task(good, failed, write("path=b", VerificationState.VERIFIED)))
    assert blocks_completion(_task(good, failed, write("path=a", VerificationState.INCONCLUSIVE)))
    assert blocks_completion(_task(good, failed, write("path=a", VerificationState.NOT_REQUIRED)))

    untargeted = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                       verify_required=True, verification=VerificationState.FAILED)
    assert blocks_completion(_task(good, untargeted, write("", VerificationState.VERIFIED))), (
        "an original with no target is never repaired -- no target is invented for it"
    )


def test_a_recovery_that_also_failed_repairs_nothing() -> None:
    failed = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                   verification=VerificationState.FAILED)
    also = _recovery("s1-r1", "s1", StepStatus.FAILED, outcome=Outcome.TOOL_ERROR, ok=False,
                     verification=VerificationState.FAILED)

    assert blocks_completion(_task(failed, also))


def test_a_recovery_that_could_not_confirm_its_change_repairs_nothing() -> None:
    failed = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False, verify_required=True,
                   verification=VerificationState.FAILED)
    unsure = _recovery("s1-r1", "s1", StepStatus.DONE, verify_required=True,
                       verification=VerificationState.INCONCLUSIVE)

    assert blocks_completion(_task(failed, unsure))


def test_a_recovery_for_one_step_repairs_only_that_step() -> None:
    first = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                  verification=VerificationState.FAILED)
    second = _step("s2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                   verification=VerificationState.FAILED)

    assert blocks_completion(_task(first, second, _recovery("s1-r1", "s1", StepStatus.DONE)))


def test_a_step_skipped_because_nothing_remained_to_do_is_not_a_fault() -> None:
    skipped = _step("s2", StepStatus.SKIPPED, Outcome.EMPTY, ok=False,
                    verification=VerificationState.NOT_REQUIRED)

    assert blocks_completion(_task(GOOD("s1", StepStatus.DONE), skipped)) == ""


def test_a_proven_objective_outweighs_a_failed_optional_step_but_not_a_refusal() -> None:
    from jarvis.core.tasks.completion import objective_proven

    criterion = SuccessCriterion(
        criterion_id="c1", description="the tests pass", kind=CriterionKind.COMMAND_SUCCEEDED,
        target="tests", status=VerificationState.VERIFIED, evidence="run_task: tests exited 0",
    )
    failed = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                   verification=VerificationState.FAILED)
    task = _task(failed, GOOD("s2", StepStatus.DONE))
    task.criteria = [criterion]

    assert objective_proven(task)
    assert blocks_completion(task) == ""

    task.steps[0].outcome = Outcome.USER_DENIED
    assert "you declined" in blocks_completion(task)


def test_a_task_that_already_ended_some_other_way_cannot_be_talked_into_complete() -> None:
    task = _task(GOOD("s1", StepStatus.DONE))
    for status in (TaskStatus.FAILED, TaskStatus.BLOCKED, TaskStatus.CANCELLED,
                   TaskStatus.INCONCLUSIVE):
        task.status = status
        assert "already ended" in blocks_completion(task)

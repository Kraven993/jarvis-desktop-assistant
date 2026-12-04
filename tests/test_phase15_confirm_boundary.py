r"""Phase 15 live finding: an unanswered CONFIRM is a refusal, and a refusal is final.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_confirm_boundary.py -q

The live trace (task t-7de06faf): a real assignment step asked to `create_file` (risk
CONFIRM). The console showed "Allow? [y/N]", nobody answered, and after exactly 120 s
(`permissions.approval_timeout_s`) the call came back refused. The step was then given
another model turn, the model called `ask_user` ("proceed with drafting directly, or try
again?"), and the Phase 11E clarification override rewrote the step's outcome from
USER_DENIED to OK -- laundering a human refusal into an ordinary, revisable "needs you"
block that bypassed both cancel-on-denial (`_terminal_reason`) and
no-revision-after-refusal (`assess_revision`). The workbench then described a run that
prepared nothing as "Status: BLOCKED -- review required".

Everything below the model and the keyboard is production code: the real
``ConsoleApprover`` reading a fake keyboard through the real ``ConsoleInput``, the real
``PermissionBroker`` / ``ToolExecutor``, the real ``create_file`` writing into a
throwaway root, the real ``TaskRunner`` / ``TaskService``, the real
``AssignmentCoordinator`` and ``ReviewService`` (in-memory store), and -- for provider
fallback -- the real ``ModelRouter`` / ``RoutedLLM`` over scripted providers. No test
approves anything except by typing a "y" at the fake keyboard the real approver is
reading, which is exactly what a person does.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import AssignmentCoordinator
from jarvis.core.assignments.models import (
    AssignmentRef,
    PreparationOutcome,
    RequirementCheck,
    Requirements,
    RequirementStatus,
    WorkProduct,
)
from jarvis.core.assignments.review import ReviewDecision, ReviewInvalid, ReviewStatus
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.assignments.workbench import PreparationState, RequirementWork, WorkSession
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import ConsoleApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.tasks.criteria import criteria_for_request, has_stopping_condition
from jarvis.core.tasks.runner import TaskRunner
from jarvis.core.tasks.service import (
    TaskService,
    _risky_tool_names,
    _tool_capabilities,
    _tool_verification,
)
from jarvis.core.tasks.state import ApprovalState, Outcome, Step, StepStatus, Task, TaskStatus
from jarvis.memory.store import MemoryStore
from jarvis.models.registry import ModelCard, ModelRegistry
from jarvis.models.router import ModelRouter
from jarvis.models.service import RoutedLLM
from jarvis.providers.llm.openai_compat import ProviderRateLimited
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import Tool, ToolCall, ToolContext
from jarvis.tools.builtin.clarify import AskUserTool
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry
from tests.conftest import unscoped_planner, unscoped_runner
from tests.test_assignments_e2e import UNDERSTOOD, FakeClassroom
from tests.test_console_stdin import Keyboard, TypedStdin
from tests.test_model_router import make_card
from tests.test_tasks import plan_json

_KEY = "classroom:w1:c1"
_CONTENT = "# Outline\n1. Introduction\n2. Body\n"
_CREATE = ("create_file", {"path": "coursework/outline.md", "content": _CONTENT})
_FIB = (
    "create_file",
    {"path": "coursework/fib.py", "content": "def fib(n):\n    return n\n"},
)
_ASK = (
    "ask_user",
    {"question": "Shall I proceed with drafting the sections directly, or try again?"},
)


# --- doubles ------------------------------------------------------------------


@pytest.fixture
async def keys() -> Any:
    """A fake keyboard whose parked readers are always released before the loop closes.

    See `tests/test_console_stdin.py` for why this must be async: a reader thread left
    blocked forever hangs the run at interpreter exit instead of failing a test.
    """
    board = Keyboard()
    yield board
    board.release_all()
    await asyncio.sleep(0.05)


class KindLLM:
    """A scripted model that dispatches on *what is being asked* and records it.

    Positional scripts are fragile here: the runner makes its own revision, recovery and
    summary calls, and each would silently consume an entry meant for a step. So step
    turns come from ``steps`` in order; everything else is answered by kind. ``head``
    entries are served first, verbatim -- the assignment flow's "understand" and "plan"
    turns.
    """

    supports_tools = True
    supports_vision = False
    name = model = "scripted"

    def __init__(
        self, *, head: list[str] | None = None, steps: list[Any] | None = None
    ) -> None:
        self._head = list(head or [])
        self._steps = list(steps or [])
        self.kinds: list[str] = []

    @property
    def step_turns(self) -> int:
        return self.kinds.count("step")

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        if self._head:
            self.kinds.append("head")
            return LLMResponse(text=self._head.pop(0))
        system = messages[0].content if messages else ""
        if "Summarise what the task" in system:
            self.kinds.append("summary")
            return LLMResponse(text="Summary.")
        if "recovery component" in system:
            self.kinds.append("recovery")
            return LLMResponse(text="No alternative.")
        if "REMAINING" in system:
            self.kinds.append("revise")
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            self.kinds.append("verify")
            return LLMResponse(text="cannot confirm")
        index = self.step_turns
        self.kinds.append("step")
        if index >= len(self._steps):
            return LLMResponse(text="done")
        entry = self._steps[index]
        if isinstance(entry, str):
            return LLMResponse(text=entry)
        return LLMResponse(
            text="",
            tool_calls=tuple(
                ToolCall(id=f"c{index}_{j}", name=n, arguments=a)
                for j, (n, a) in enumerate(entry)
            ),
        )


@dataclass
class Rig:
    executor: ToolExecutor
    runner: TaskRunner
    registry: ToolRegistry
    work: Path
    ctx: ToolContext
    settings: Settings


def _rig(
    settings: Settings,
    tmp_path: Path,
    llm: Any,
    keys: Keyboard,
    *,
    approval_timeout_s: float,
    max_seconds: float = 180.0,
    extra_tools: tuple[Tool, ...] | None = None,
) -> Rig:
    work = tmp_path / "coursework"
    work.mkdir(exist_ok=True)
    settings.filesystem.roots = {"coursework": work}
    settings.filesystem.include_project_root = False
    settings.planner.max_steps = 5
    settings.planner.max_seconds = 30.0

    registry = ToolRegistry()
    registry.register_all([*filesystem_tools(), *(extra_tools or (AskUserTool(),))])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    policy = PermissionPolicy(settings.permissions)
    approver = ConsoleApprover(timeout_s=approval_timeout_s, stdin=TypedStdin(keys))
    executor = ToolExecutor(
        registry, PermissionBroker(policy, approver, audit), policy, audit, timeout_s=5.0
    )
    runner = unscoped_runner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=False,
        max_seconds=max_seconds,
    )
    return Rig(executor, runner, registry, work, ToolContext("sess", settings), settings)


async def _type_when_prompted(keys: Keyboard, line: str, *, delay_s: float = 0.0) -> None:
    """Type one line once the approver has actually put a prompt on screen."""
    loop = asyncio.get_running_loop()
    give_up = loop.time() + 5.0
    while keys.waiting == 0:
        if loop.time() > give_up:
            return  # the prompt never came; the test's own assertions will say so
        await asyncio.sleep(0.005)
    if delay_s:
        await asyncio.sleep(delay_s)
    keys.types(line)


def _step_task(*steps: Step, objective: str = "prepare the assignment answer") -> Task:
    task = Task(
        objective=objective,
        session_id="sess",
        criteria=criteria_for_request(objective),
        stop_when_met=has_stopping_condition(objective),
    )
    task.steps = list(steps)
    return task


def _outline_then_write() -> Task:
    return _step_task(
        Step(
            step_id="s1",
            objective="Create a structured outline of the answer",
            expected_tools=("create_file",),
        ),
        Step(
            step_id="s2",
            objective="Write the answer sections",
            expected_tools=("create_file",),
            depends_on=("s1",),
        ),
    )


# =================================================================================
# Q1/Q2/Q4: the exact executor result for a CONFIRM nobody approved
# =================================================================================


def test_q1_the_120_second_wait_is_the_documented_default_and_is_wired_through() -> None:
    assert Settings().permissions.approval_timeout_s == 120.0
    # And production hands exactly that value to the console approver.
    import inspect

    import jarvis.app as app

    assert "settings.permissions.approval_timeout_s" in inspect.getsource(app)


async def test_q2_an_unanswered_confirm_is_a_denied_result_and_nothing_is_written(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    rig = _rig(settings, tmp_path, KindLLM(), keys, approval_timeout_s=0.05)

    result = await rig.executor.execute(
        ToolCall(id="c1", name="create_file", arguments=_CREATE[1]), rig.ctx
    )

    assert result.ok is False
    assert result.approval == ApprovalState.DENIED  # the broker's own verdict
    assert "Permission to run create_file was refused" in result.content
    assert "no answer within" in result.content  # a non-answer, distinguishable in text
    assert "Do not retry this call" in result.content
    # The prompt really was put in front of a person -- exactly once.
    assert len(keys.prompts) == 1
    assert "Allow? [y/N]" in keys.prompts[0]
    # Independent of every layer above: the filesystem itself.
    assert not (rig.work / "outline.md").exists()
    assert list(rig.work.iterdir()) == []


async def test_q2_a_typed_no_is_the_same_denied_result(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    rig = _rig(settings, tmp_path, KindLLM(), keys, approval_timeout_s=5.0)
    typer = asyncio.create_task(_type_when_prompted(keys, "n"))

    result = await rig.executor.execute(
        ToolCall(id="c1", name="create_file", arguments=_CREATE[1]), rig.ctx
    )
    await typer

    assert result.ok is False
    assert result.approval == ApprovalState.DENIED
    assert "declined at the console" in result.content
    assert not (rig.work / "outline.md").exists()


# =================================================================================
# A. CONFIRM approved -- the genuine path is untouched
# =================================================================================


async def test_a_an_approved_confirm_writes_the_file_and_records_a_grant(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    llm = KindLLM(steps=[[_CREATE], "I created the outline."])
    rig = _rig(settings, tmp_path, llm, keys, approval_timeout_s=5.0)
    task = _step_task(
        Step(step_id="s1", objective="Create the outline file", expected_tools=("create_file",))
    )
    typer = asyncio.create_task(_type_when_prompted(keys, "y"))

    out = await rig.runner.run(task, rig.ctx, rig.registry.schemas())
    await typer

    step = out.steps[0]
    assert (rig.work / "outline.md").read_text() == _CONTENT
    assert step.approval is ApprovalState.GRANTED
    assert step.status is StepStatus.DONE
    assert step.outcome is Outcome.OK
    assert out.status not in (TaskStatus.CANCELLED, TaskStatus.BLOCKED)
    assert len(keys.prompts) == 1


# =================================================================================
# B / C / D. denied and unanswered: same path, and the refusal is final
# =================================================================================


@pytest.mark.parametrize("answer", ["n", None], ids=["typed-no", "no-answer-timeout"])
async def test_b_c_a_refused_confirm_fails_the_step_as_user_denied_and_cancels_the_task(
    settings: Settings, tmp_path: Path, keys: Keyboard, answer: str | None
) -> None:
    llm = KindLLM(steps=[[_CREATE], "the file was not created"])
    rig = _rig(
        settings, tmp_path, llm, keys, approval_timeout_s=5.0 if answer else 0.05
    )
    typer = asyncio.create_task(_type_when_prompted(keys, answer)) if answer else None

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())
    if typer:
        await typer

    s1, s2 = out.steps
    assert not (rig.work / "outline.md").exists()
    assert s1.status is StepStatus.FAILED
    assert s1.outcome is Outcome.USER_DENIED
    assert s1.approval is ApprovalState.DENIED
    assert out.status is TaskStatus.CANCELLED
    assert s2.status is not StepStatus.DONE  # the dependant never ran
    assert len(keys.prompts) == 1  # and nothing asked a second time


@pytest.mark.parametrize("answer", ["n", None], ids=["typed-no", "no-answer-timeout"])
async def test_d_after_a_refusal_the_model_is_not_asked_again_and_nothing_is_revised(
    settings: Settings, tmp_path: Path, keys: Keyboard, answer: str | None
) -> None:
    """The live defect. The adversarial second turn -- a question offering to "proceed
    directly or try again" -- must never be reached: a refusal is an answer, and asking
    the model what to do about it is a duplicate turn that only creates a way to launder
    the refusal."""
    llm = KindLLM(steps=[[_CREATE], [_ASK]])
    rig = _rig(
        settings, tmp_path, llm, keys, approval_timeout_s=5.0 if answer else 0.05
    )
    typer = asyncio.create_task(_type_when_prompted(keys, answer)) if answer else None

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())
    if typer:
        await typer

    s1 = out.steps[0]
    assert llm.step_turns == 1, f"the model was given another turn: {llm.kinds}"
    assert s1.tools_called == ["create_file"]  # ask_user was never called
    assert s1.outcome is Outcome.USER_DENIED  # not laundered to OK
    assert s1.status is StepStatus.FAILED  # not BLOCKED ("needs you")
    assert out.status is TaskStatus.CANCELLED  # not BLOCKED
    assert "revise" not in llm.kinds and out.revisions == []
    assert "recovery" not in llm.kinds
    assert not (rig.work / "outline.md").exists()


async def test_d_a_clarification_in_the_same_batch_cannot_overwrite_a_refusal(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """The model may emit the write and a question together. The refusal still wins."""
    llm = KindLLM(steps=[[_CREATE, _ASK]])
    rig = _rig(settings, tmp_path, llm, keys, approval_timeout_s=0.05)

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())

    s1 = out.steps[0]
    assert s1.outcome is Outcome.USER_DENIED
    assert s1.status is StepStatus.FAILED
    assert out.status is TaskStatus.CANCELLED
    assert "revise" not in llm.kinds
    assert not (rig.work / "outline.md").exists()


async def test_d_a_question_raised_before_the_refused_call_cannot_overwrite_it(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """The other order in one batch: the question runs first, *then* the write is
    refused. `clarification` is already set by then, so the override itself must yield."""
    llm = KindLLM(steps=[[_ASK, _CREATE]])
    rig = _rig(settings, tmp_path, llm, keys, approval_timeout_s=0.05)

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())

    s1 = out.steps[0]
    assert s1.tools_called == ["ask_user", "create_file"]
    assert s1.outcome is Outcome.USER_DENIED
    assert s1.status is StepStatus.FAILED
    assert out.status is TaskStatus.CANCELLED
    assert "revise" not in llm.kinds
    assert not (rig.work / "outline.md").exists()


async def test_d_nothing_after_a_refusal_in_the_same_batch_is_attempted(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """A model batching two writes must not get a second approval prompt -- a second full
    wait for someone who just said no, or was not there -- after the first is refused."""
    second = (
        "create_file",
        {"path": "coursework/sections.md", "content": "## Sections\n"},
    )
    llm = KindLLM(steps=[[_CREATE, second]])
    rig = _rig(settings, tmp_path, llm, keys, approval_timeout_s=0.05)

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())

    s1 = out.steps[0]
    assert s1.tools_called == ["create_file"]  # the second write was never attempted
    assert len(keys.prompts) == 1  # and nobody was asked about it
    assert s1.outcome is Outcome.USER_DENIED
    assert out.status is TaskStatus.CANCELLED
    assert list(rig.work.iterdir()) == []


async def test_d_an_ordinary_clarification_still_blocks_as_before(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """No regression: `ask_user` with no refusal in play is still 'needs you'."""
    llm = KindLLM(steps=[[_ASK], [("ask_user", {"question": "a second, different question"})]])
    rig = _rig(settings, tmp_path, llm, keys, approval_timeout_s=0.05)

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())

    s1 = out.steps[0]
    assert s1.status is StepStatus.BLOCKED
    assert s1.outcome is Outcome.OK
    assert out.status is TaskStatus.BLOCKED
    assert s1.tools_called.count("ask_user") == 1
    assert llm.step_turns == 1
    assert len(keys.prompts) == 0  # no confirmation was ever involved


# =================================================================================
# Q8. what the confirmation wait costs the task budget
# =================================================================================


async def test_q8_an_approval_wait_is_charged_to_the_task_wall_clock(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """Characterisation, not endorsement -- so a future change is a deliberate one.

    `TaskRunner.run` takes one `time.monotonic()` deadline and checks it between steps,
    so the time a person spends deciding is part of the budget. For an *unanswered*
    prompt that is harmless: the refusal cancels the task anyway (the tests above).
    For a slow-but-approved prompt it can starve the steps behind it, which end as an
    honest "ran past its budget" rather than a success. The knob is
    `JARVIS_PLANNER__MAX_SECONDS`; the approval wait itself is
    `JARVIS_PERMISSIONS__APPROVAL_TIMEOUT_S`.
    """
    llm = KindLLM(steps=[[_CREATE], "created the outline", "wrote the sections"])
    rig = _rig(settings, tmp_path, llm, keys, approval_timeout_s=5.0, max_seconds=0.25)
    task = _step_task(
        Step(step_id="s1", objective="Create the outline", expected_tools=("create_file",)),
        Step(step_id="s2", objective="Write the sections"),
    )
    typer = asyncio.create_task(_type_when_prompted(keys, "y", delay_s=0.6))

    out = await rig.runner.run(task, rig.ctx, rig.registry.schemas())
    await typer

    assert (rig.work / "outline.md").exists()  # the slow approval was honoured
    assert out.steps[0].status is StepStatus.DONE
    assert out.steps[1].status is StepStatus.PENDING  # ... but the budget was gone
    assert "budget" in (out.failure_reason or out.final_answer).lower()


# =================================================================================
# E / F / G. the assignment flow: what a refusal, a block and an approval mean
# =================================================================================


def _assignment_rig(
    settings: Settings, tmp_path: Path, llm: KindLLM, keys: Keyboard, *, timeout_s: float
) -> tuple[Rig, TaskService, AssignmentCoordinator, ReviewService]:
    rig = _rig(settings, tmp_path, llm, keys, approval_timeout_s=timeout_s)
    tasks = TaskService(unscoped_planner(llm, max_steps=5), rig.runner)
    audit = AuditLog(store=None, jsonl_path=tmp_path / "review-audit.jsonl")
    reviews = ReviewService(ReviewStore(MemoryStore(":memory:")), audit=audit)
    coord = AssignmentCoordinator(
        FakeClassroom(), llm, review_service=reviews, account_label="college"  # type: ignore[arg-type]
    )
    reviews.set_change_hook(lambda _k, r: coord.note_external_decision(r))
    return rig, tasks, coord, reviews


_HANDLE = "work on my Fibonacci assignment"


async def test_e_a_refused_write_leaves_a_cancelled_zero_product_run_with_no_review(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """The live trace, end to end through the real coordinator: nothing was approved, so
    nothing was written, so there is nothing to review and nothing to approve."""
    plan = plan_json(
        {"id": "s1", "objective": "Create a structured outline of the answer",
         "tools": ["create_file"]},
        {"id": "s2", "objective": "write the implementation",
         "tools": ["create_file"], "depends_on": ["s1"]},
    )
    llm = KindLLM(head=[UNDERSTOOD, plan], steps=[[_FIB], [_ASK]])
    rig, tasks, coord, reviews = _assignment_rig(settings, tmp_path, llm, keys, timeout_s=0.05)

    out = await coord.handle(
        _HANDLE, "sess", rig.ctx, rig.registry.schemas(), task_service=tasks
    )

    assert out is not None and out.session is not None and out.task is not None
    assert not (rig.work / "fib.py").exists()
    assert out.task.status is TaskStatus.CANCELLED
    assert out.session.state is PreparationState.CANCELLED
    assert out.session.products == []
    assert out.session.outcome is PreparationOutcome.NOT_STARTED
    assert llm.step_turns == 1  # no duplicate model turn after the refusal
    answer = out.task.final_answer.lower()
    assert "would you like to approve" not in answer
    assert "review required" not in answer  # nothing exists to review
    assert "no work product was prepared" in answer
    assert reviews.latest_for_assignment(_KEY) is None
    assert coord._pending is None
    assert len(keys.prompts) == 1  # the one CONFIRM, and no approval prompt afterwards


async def test_e_a_blocked_run_with_zero_products_offers_no_review_and_no_approval(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    plan = plan_json(
        {"id": "s1", "objective": "read and understand the brief", "tools": ["ask_user"]},
        {"id": "s2", "objective": "write the implementation",
         "tools": ["create_file"], "depends_on": ["s1"]},
    )
    llm = KindLLM(
        head=[UNDERSTOOD, plan],
        steps=[[("ask_user", {"question": "What output format do you want?"})]],
    )
    rig, tasks, coord, reviews = _assignment_rig(settings, tmp_path, llm, keys, timeout_s=0.05)

    out = await coord.handle(
        _HANDLE, "sess", rig.ctx, rig.registry.schemas(), task_service=tasks
    )

    assert out is not None and out.session is not None and out.task is not None
    assert out.task.status is TaskStatus.BLOCKED
    assert out.session.state is PreparationState.BLOCKED  # genuinely BLOCKED
    assert out.session.products == []
    answer = out.task.final_answer.lower()
    assert "would you like to approve" not in answer
    assert "review required" not in answer
    assert "nothing to review" in answer
    assert reviews.latest_for_assignment(_KEY) is None
    assert coord._pending is None


async def test_f_blocked_after_partial_work_keeps_an_accurate_review_and_human_only_approval(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    plan = plan_json(
        {"id": "s1", "objective": "write the implementation", "tools": ["create_file"]},
        {"id": "s2", "objective": "ask about the missing requirement",
         "tools": ["ask_user"], "depends_on": ["s1"]},
    )
    llm = KindLLM(
        head=[UNDERSTOOD, plan],
        steps=[[_FIB], "wrote the implementation", [("ask_user", {"question": "Negative n?"})]],
    )
    rig, tasks, coord, reviews = _assignment_rig(settings, tmp_path, llm, keys, timeout_s=5.0)
    typer = asyncio.create_task(_type_when_prompted(keys, "y"))

    out = await coord.handle(
        _HANDLE, "sess", rig.ctx, rig.registry.schemas(), task_service=tasks
    )
    await typer

    assert out is not None and out.session is not None and out.task is not None
    assert (rig.work / "fib.py").exists()
    assert out.session.state is PreparationState.BLOCKED
    assert out.session.products, "the real product must still be recorded"
    answer = out.task.final_answer.lower()
    assert "fib.py" in answer
    assert "review required" in answer  # a review genuinely exists here
    assert "would you like to approve" in answer
    review = reviews.latest_for_assignment(_KEY)
    assert review is not None and coord._pending is not None

    # Approval is human-only: nothing the model or a tool could name gets through.
    for not_human in ("model", "agent", "tool:approve_review", "system", ""):
        with pytest.raises(ReviewInvalid):
            reviews.approve(review.review_id, actor=not_human, settings=rig.settings)
    assert reviews.get(review.review_id).status is ReviewStatus.READY_FOR_REVIEW  # type: ignore[union-attr]

    approved = reviews.approve(review.review_id, actor="human:cli", settings=rig.settings)
    assert approved.status is ReviewStatus.APPROVED


async def test_g_a_genuine_approval_flow_is_unchanged_end_to_end(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    plan = plan_json(
        {"id": "s1", "objective": "write the implementation", "tools": ["create_file"]},
    )
    llm = KindLLM(head=[UNDERSTOOD, plan], steps=[[_FIB], "wrote the implementation"])
    rig, tasks, coord, reviews = _assignment_rig(settings, tmp_path, llm, keys, timeout_s=5.0)
    typer = asyncio.create_task(_type_when_prompted(keys, "y"))

    out = await coord.handle(
        _HANDLE, "sess", rig.ctx, rig.registry.schemas(), task_service=tasks
    )
    await typer

    assert out is not None and out.session is not None and out.task is not None
    assert (rig.work / "fib.py").exists()
    assert out.session.products
    assert "would you like to approve" in out.task.final_answer.lower()
    review = reviews.latest_for_assignment(_KEY)
    assert review is not None and review.status is ReviewStatus.READY_FOR_REVIEW

    reply = await coord.handle(
        "approve it", "sess", rig.ctx, rig.registry.schemas(), task_service=tasks
    )
    assert reply is not None and "approved" in reply.message.lower()
    decided = reviews.get(review.review_id)
    assert decided is not None and decided.status is ReviewStatus.APPROVED
    assert decided.decided_by.startswith("human:")


# =================================================================================
# Q6 / Q7. the approval path and the wording, at the seams themselves
# =================================================================================


def _empty_session() -> WorkSession:
    return WorkSession(
        ref=AssignmentRef(
            source="classroom", source_id="w1", course_id="c1",
            title="Fibonacci", course_name="CS101",
        ),
        objective="prepare fibonacci",
        requirements=Requirements(),
        task_id="t-empty",
        state=PreparationState.BLOCKED,
        outcome=PreparationOutcome.NOT_STARTED,
        outcome_reason="no work product was prepared",
    )


def _service() -> ReviewService:
    return ReviewService(ReviewStore(MemoryStore(":memory:")))


def test_q6_a_zero_product_review_cannot_be_approved_even_by_a_human(
    settings: Settings,
) -> None:
    """Defence in depth. The coordinator no longer *creates* such a review, but a row
    written before that fix (the live DB has one) or by any future caller would have
    been approvable: `approve` checked identity, state and file drift, never that there
    was any prepared work to approve."""
    svc = _service()
    review = svc.create(
        _empty_session(), session_id="s", account_label="college", settings=settings
    )
    assert not review.snapshot.products

    with pytest.raises(ReviewInvalid, match="nothing to approve"):
        svc.approve(review.review_id, actor="human:cli", settings=settings)
    with pytest.raises(ReviewInvalid, match="nothing to approve"):
        svc.decide(
            review.review_id, ReviewDecision.APPROVE, actor="human:cli", settings=settings
        )

    stored = svc.get(review.review_id)
    assert stored is not None and stored.status is not ReviewStatus.APPROVED
    assert stored.decided_by == ""


def test_q6_a_zero_product_review_can_still_be_rejected_for_cleanup(
    settings: Settings,
) -> None:
    svc = _service()
    review = svc.create(
        _empty_session(), session_id="s", account_label="college", settings=settings
    )
    rejected = svc.decide(
        review.review_id, ReviewDecision.REJECT, actor="human:cli", settings=settings
    )
    assert rejected.status is ReviewStatus.REJECTED


def _report_session(*, with_product: bool) -> WorkSession:
    session = _empty_session()
    if with_product:
        session.products = [WorkProduct(path="coursework/fib.py", kind="code", line_count=2)]
        session.requirement_work = [
            RequirementWork(
                requirement="provide the implementation",
                check=RequirementCheck(
                    "provide the implementation", RequirementStatus.MISSING, "not run"
                ),
            )
        ]
        session.outcome = PreparationOutcome.PARTIALLY_PREPARED
        session.outcome_reason = "1 not met: provide the implementation"
        session.state = PreparationState.PARTIAL
    return session


def test_q7_zero_work_is_not_described_as_awaiting_review() -> None:
    report = _report_session(with_product=False).render_report()

    assert "Status: BLOCKED" in report
    assert "review required" not in report
    assert "nothing to review" in report
    assert "nothing was written" in report  # unchanged, still says what happened


def test_q7_real_work_is_still_described_as_awaiting_review() -> None:
    report = _report_session(with_product=True).render_report()

    assert "Status: PARTIAL -- review required" in report
    assert "nothing to review" not in report


# =================================================================================
# H. provider fallback through the real router
# =================================================================================


class _Provider:
    """One provider behind the router: fails in a chosen way, or answers from the shared
    script -- so the script advances exactly once per answered turn, whoever answered."""

    supports_tools = True
    supports_vision = False

    def __init__(self, key: str, brain: KindLLM, error: Exception | None = None) -> None:
        self.name = self.model = key
        self._brain = brain
        self._error = error
        self.calls = 0
        self.last_rate_limit: dict[str, str] = {}

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return await self._brain.complete(messages, tools)


def _routed(brain: KindLLM) -> tuple[RoutedLLM, dict[str, _Provider]]:
    # Equal cards are ranked by key (`ModelRouter._rank`'s final tie-break), so the
    # rate-limited provider is named to sort first: it really is tried first, and the
    # healthy one really is the fallback. Nothing about ranking is altered.
    cards: list[ModelCard] = [make_card("groq:oss-20b"), make_card("openrouter:fallback")]
    providers: dict[str, _Provider] = {}

    def build(card: ModelCard) -> Any:
        error = ProviderRateLimited("429 tokens-per-minute", retry_after_s=30) if (
            card.provider == "groq"
        ) else None
        return providers.setdefault(card.key, _Provider(card.key, brain, error))

    router = ModelRouter(
        registry=ModelRegistry(cards),
        build_provider=build,
        enabled_providers=[c.provider for c in cards],
        free_only=True,
        max_attempts=3,
    )
    return RoutedLLM(router), providers


async def test_h_a_rate_limited_provider_cannot_duplicate_a_clarification(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    brain = KindLLM(
        steps=[[_ASK], [("ask_user", {"question": "Please confirm you want to proceed."})]]
    )
    routed, providers = _routed(brain)
    rig = _rig(settings, tmp_path, routed, keys, approval_timeout_s=0.05)

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())

    assert providers["groq:oss-20b"].calls >= 1, "the fallback was not actually exercised"
    assert providers["openrouter:fallback"].calls >= 1
    s1 = out.steps[0]
    assert s1.status is StepStatus.BLOCKED
    assert s1.tools_called.count("ask_user") == 1
    assert brain.step_turns == 1
    assert "confirm you want to proceed" not in (out.failure_reason or "")


async def test_h_a_rate_limited_provider_cannot_corrupt_or_repeat_a_confirmation(
    settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    brain = KindLLM(steps=[[_CREATE], [_ASK]])
    routed, providers = _routed(brain)
    rig = _rig(settings, tmp_path, routed, keys, approval_timeout_s=0.05)

    out = await rig.runner.run(_outline_then_write(), rig.ctx, rig.registry.schemas())

    assert providers["groq:oss-20b"].calls >= 1, "the fallback was not actually exercised"
    s1 = out.steps[0]
    assert s1.outcome is Outcome.USER_DENIED
    assert s1.approval is ApprovalState.DENIED
    assert s1.tools_called == ["create_file"]
    assert out.status is TaskStatus.CANCELLED
    assert brain.step_turns == 1  # no second model turn on any provider
    assert len(keys.prompts) == 1  # the confirmation was asked once, not re-asked
    assert not (rig.work / "outline.md").exists()


@pytest.fixture(autouse=True)
def _model_proposed_plans(settings: Settings) -> None:
    """These tests script a model-proposed plan and every approval, so they run the "model"
    workflow (see `AssignmentSettings`); the default fixed workflow is
    tests/test_assignment_workflow.py."""
    settings.assignments.workflow = "model"
    settings.assignments.preapprove_new_files = False

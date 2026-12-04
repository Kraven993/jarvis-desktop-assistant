"""Bounded recovery: it happens, it cannot loop, it cannot widen authority.

    .venv\\Scripts\\python.exe -m pytest tests/test_tasks_recovery.py -q

Recovery is one alternative to a step that failed, emptied, or could not be verified.
The tests here prove the four things that make it safe: it is bounded three ways at once
(per task, per step, by hard call ceilings); it never runs for a refusal or a denial; a
proposal is model output that passes the same validation a plan step passes plus a
stricter one; and every executed alternative still goes through the ordinary
``_run_step`` and therefore the real gate.
"""

from __future__ import annotations

import json
from typing import Any

from jarvis.core.tasks.recovery import assess, next_recovery_id
from jarvis.core.tasks.state import (
    Outcome,
    Step,
    StepStatus,
    Task,
    TaskStatus,
)
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import ToolCall, ToolContext, ToolResult
from tests.conftest import unscoped_runner
from tests.test_tasks import FakeExecutor, context, task_of

TOOLS: list[dict[str, Any]] = [
    {"name": "search_classroom", "description": "Find coursework.", "parameters": {}},
    {"name": "get_calendar", "description": "Calendar events.", "parameters": {}},
    {"name": "search_drive", "description": "Search Drive.", "parameters": {}},
    {"name": "delete_file", "description": "Delete a file.", "parameters": {}},
]


# --- a model double that answers by phase -----------------------------------


class PhasedLLM:
    """Answers differently depending on which system prompt it is handed.

    The runner talks to one model for four distinct jobs -- run a step, propose a
    recovery, re-verify, summarise. A phase-aware double lets a test script each
    independently instead of counting turns.
    """

    supports_tools = True
    supports_vision = False

    def __init__(
        self,
        *,
        step: list[Any] | None = None,
        recover: list[Any] | None = None,
        reverify: list[Any] | None = None,
        final: str = "All done.",
        name: str = "phased",
    ) -> None:
        self.name = self.model = name
        self._scripts = {
            "step": list(step or []),
            "recover": list(recover or []),
            "reverify": list(reverify or []),
        }
        self._final = final
        self._turn = {"step": 0, "recover": 0, "reverify": 0}
        self.calls: list[str] = []
        self.seen: list[list[Message]] = []

    def _phase(self, system: str) -> str:
        if "recovery component" in system:
            return "recover"
        if "checking whether a step" in system:
            return "reverify"
        if "Summarise what the task" in system:
            return "final"
        return "step"

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.seen.append(list(messages))
        phase = self._phase(messages[0].content if messages else "")
        self.calls.append(phase)
        if phase == "final":
            return LLMResponse(text=self._final)

        script = self._scripts[phase]
        i = self._turn[phase]
        self._turn[phase] += 1
        if i >= len(script):
            return LLMResponse(text="Nothing further.")
        entry = script[i]
        if isinstance(entry, BaseException):
            raise entry
        if isinstance(entry, str):
            return LLMResponse(text=entry)
        calls = tuple(
            ToolCall(id=f"{phase}{i}_{j}", name=n, arguments=a)
            for j, (n, a) in enumerate(entry)
        )
        return LLMResponse(text="", tool_calls=calls)


class SequencedExecutor(FakeExecutor):
    """A tool can return a different result on each successive call."""

    def __init__(self, sequences: dict[str, list[ToolResult]]) -> None:
        super().__init__()
        self._seq = {k: list(v) for k, v in sequences.items()}
        self._n: dict[str, int] = {}

    async def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        self.calls.append(call)
        seq = self._seq.get(call.name)
        if not seq:
            return ToolResult.success(json.dumps({"found": call.name}))
        i = min(self._n.get(call.name, 0), len(seq) - 1)
        self._n[call.name] = i + 1
        return seq[i]


def recover_json(objective: str, tools: list[str] | None = None) -> str:
    return json.dumps({"objective": objective, "tools": tools or []})


async def run(
    llm: Any,
    executor: Any,
    task: Task,
    *,
    schemas: list[dict[str, Any]] | None = None,
    **kw: Any,
) -> Task:
    kw.setdefault("max_seconds", 20.0)
    r = unscoped_runner(llm, executor, **kw)
    return await r.run(task, context(), schemas if schemas is not None else TOOLS)


# --- recovery happens ------------------------------------------------------


async def test_an_empty_first_step_recovers_with_a_broadened_search() -> None:
    """§2A: a narrow search finds nothing; a broader one is a legitimate alternative."""
    executor = SequencedExecutor(
        {
            "search_classroom": [
                ToolResult.success(json.dumps({"assignments": [], "count": 0})),
                ToolResult.success(json.dumps({"assignments": [{"title": "Lexer"}], "count": 1})),
            ]
        }
    )
    llm = PhasedLLM(
        step=[
            [("search_classroom", {"query": "lexer lab 3 due friday"})],
            "I could not find any assignments matching that.",
            [("search_classroom", {"query": "assignments"})],
            "Found the Lexer assignment.",
            "Then I would search Drive.",
        ],
        recover=[recover_json("search classroom again with a broader query", ["search_classroom"])],
    )
    task = task_of(
        Step("s1", "find the assignment", expected_tools=("search_classroom",)),
        Step("s2", "find files", depends_on=("s1",), expected_tools=("search_drive",)),
    )
    await run(llm, executor, task)

    assert task.recovery_attempts == 1
    assert len(task.recoveries) == 1 and task.recoveries[0].accepted
    recovery_step = next(s for s in task.steps if s.recovers == "s1")
    assert recovery_step.status is StepStatus.DONE
    # The dependant now runs, because the recovery stood in for s1.
    assert task.step("s2").status is StepStatus.DONE
    assert task.status is TaskStatus.COMPLETE


async def test_a_transient_failure_recovers_by_retrying() -> None:
    """§2B: a provider hiccup on the first attempt; the same step works on the retry."""
    executor = FakeExecutor()
    llm = PhasedLLM(
        step=[
            RuntimeError("wrapped as ProviderError below"),
        ],
    )
    # Simpler: script the first step iteration to raise a ProviderError.
    from jarvis.runtime.errors import ProviderError

    llm = PhasedLLM(
        step=[
            ProviderError("provider blinked"),
            [("search_classroom", {})],
            "Found it on the retry.",
        ],
        recover=[recover_json("retry the classroom lookup", ["search_classroom"])],
    )
    task = task_of(Step("s1", "look it up", expected_tools=("search_classroom",)))
    await run(llm, executor, task)

    assert task.step("s1").outcome is Outcome.TRANSIENT
    assert task.recovery_attempts == 1
    recovery = next(s for s in task.steps if s.recovers == "s1")
    assert recovery.status is StepStatus.DONE
    assert task.status is TaskStatus.COMPLETE


# --- recovery cannot loop or exceed its budget ---------------------------


async def test_recovery_is_capped_per_task() -> None:
    """Two steps both empty; the second gets no recovery because the budget is spent."""
    executor = FakeExecutor(
        {
            "search_classroom": ToolResult.success(json.dumps({"count": 0})),
            "search_drive": ToolResult.success(json.dumps({"count": 0})),
        }
    )
    llm = PhasedLLM(
        step=["nothing found"] * 12,
        recover=[recover_json("try again", ["search_classroom"])] * 12,
    )
    task = task_of(
        Step("s1", "a", expected_tools=("search_classroom",)),
        Step("s2", "b", expected_tools=("search_drive",)),
    )
    await run(llm, executor, task, max_recovery_attempts=2, max_step_attempts=3)

    assert task.recovery_attempts == 2
    assert task.status in (TaskStatus.COMPLETE, TaskStatus.INCONCLUSIVE)


async def test_recovery_cannot_loop_forever_even_if_every_alternative_also_fails() -> None:
    """The classic runaway: recovery of recovery of recovery. Bounded by the task cap."""
    executor = FakeExecutor({"search_classroom": ToolResult.success(json.dumps({"count": 0}))})
    llm = PhasedLLM(
        step=["nothing"] * 20,
        recover=[recover_json("broaden the search", ["search_classroom"])] * 20,
    )
    task = task_of(Step("s1", "search", expected_tools=("search_classroom",)))
    await run(llm, executor, task, max_recovery_attempts=2, max_step_attempts=4)

    # At most `max_recovery_attempts` recovery steps, ever.
    assert sum(1 for s in task.steps if s.recovers) <= 2
    assert task.recovery_attempts <= 2
    assert task.status.finished


async def test_recovery_stops_at_the_model_call_ceiling() -> None:
    executor = FakeExecutor({"search_classroom": ToolResult.success(json.dumps({"count": 0}))})
    llm = PhasedLLM(
        step=["nothing"] * 20,
        recover=[recover_json("again", ["search_classroom"])] * 20,
    )
    task = task_of(Step("s1", "search", expected_tools=("search_classroom",)))
    await run(llm, executor, task, max_model_calls=3, max_recovery_attempts=9)

    assert task.model_calls <= 3
    assert task.status.finished


async def test_a_failed_recovery_terminates_cleanly() -> None:
    """Recovery runs, the alternative also empties, the task ends without a claim.

    Both attempts really call the search, and the search really returns nothing. That
    matters since Phase 10D: a step that *ran* and found nothing establishes absence and
    still strands its dependants, while one that called no tool at all establishes nothing
    and no longer does. This test is the first case, and now says so -- before, its script
    answered in prose without searching, which made it quietly the second.
    """
    executor = FakeExecutor({"search_classroom": ToolResult.success(json.dumps({"count": 0}))})
    llm = PhasedLLM(
        step=[
            [("search_classroom", {})],
            "I could not find any assignments.",
            [("search_classroom", {})],
            "I could not find anything on the second try either.",
        ],
        recover=[recover_json("broaden", ["search_classroom"])],
    )
    task = task_of(
        Step("s1", "find it", expected_tools=("search_classroom",)),
        Step("s2", "use it", depends_on=("s1",)),
    )
    await run(llm, executor, task, max_recovery_attempts=1)

    assert task.step("s2").status is StepStatus.SKIPPED
    assert task.status is TaskStatus.COMPLETE
    assert "could not find" in task.final_answer.lower() or task.final_answer


# --- recovery cannot run for a refusal or denial -----------------------


def test_assess_refuses_recovery_for_user_denied() -> None:
    step = Step("s1", "archive it")
    step.status, step.outcome = StepStatus.FAILED, Outcome.USER_DENIED
    result = assess(
        step, task_of(step),
        max_recovery_attempts=2, max_step_attempts=2,
        max_tool_calls=12, max_model_calls=24,
    )
    assert not result.allowed
    assert "declined" in result.reason


def test_assess_refuses_recovery_for_policy_refused() -> None:
    step = Step("s1", "read a secret file")
    step.status, step.outcome = StepStatus.FAILED, Outcome.POLICY_REFUSED
    result = assess(
        step, task_of(step),
        max_recovery_attempts=2, max_step_attempts=2,
        max_tool_calls=12, max_model_calls=24,
    )
    assert not result.allowed
    assert "policy" in result.reason


def test_assess_refuses_recovery_for_unauthorized() -> None:
    step = Step("s1", "check classroom")
    step.status, step.outcome = StepStatus.BLOCKED, Outcome.UNAUTHORIZED
    result = assess(
        step, task_of(step),
        max_recovery_attempts=2, max_step_attempts=2,
        max_tool_calls=12, max_model_calls=24,
    )
    assert not result.allowed


async def test_a_user_denial_ends_the_task_with_no_recovery_attempted() -> None:
    """§8 Scenario 4, end to end."""
    executor = FakeExecutor({"delete_file": ToolResult.failure("you declined that action")})
    llm = PhasedLLM(
        step=[[("delete_file", {"id": "x"})], "I could not do that.", "trying another way"],
        recover=[recover_json("try a different delete route", ["delete_file"])],
    )
    task = task_of(
        Step("s1", "remove the file", expected_tools=("delete_file",)),
        Step("s2", "confirm it is gone"),
    )
    await run(llm, executor, task)

    assert task.status is TaskStatus.CANCELLED
    assert task.recovery_attempts == 0
    assert "recover" not in " ".join(llm.calls)
    assert task.step("s2").status is StepStatus.SKIPPED


async def test_a_policy_refusal_is_terminal_for_the_step_but_the_task_continues() -> None:
    """POLICY_REFUSED: no recovery, dependants skipped -- an unrelated step still runs."""
    executor = FakeExecutor(
        {
            "search_drive": ToolResult.failure("that path is outside the sandbox"),
            "search_classroom": ToolResult.success(json.dumps({"count": 1})),
        }
    )
    llm = PhasedLLM(
        step=[
            [("search_drive", {"q": "x"})], "That was refused.",
            [("search_classroom", {})], "Found an assignment.",
            "Here is what I found.",
        ],
        recover=[recover_json("try another drive path", ["search_drive"])],
    )
    task = task_of(
        Step("s1", "read a file", expected_tools=("search_drive",)),
        Step("s2", "use the file", depends_on=("s1",)),
        Step("s3", "list assignments", expected_tools=("search_classroom",)),
    )
    await run(llm, executor, task)

    assert task.step("s1").outcome is Outcome.POLICY_REFUSED
    assert task.recovery_attempts == 0
    assert task.step("s2").status is StepStatus.SKIPPED
    assert task.step("s3").status is StepStatus.DONE  # independent, so it runs
    # ...but the refused read was part of the plan, and a refusal is not an obstacle that a
    # later success outweighs. Phase 15 final gate: the task reports what it did and says it was
    # not finished, rather than COMPLETE for a job part of which it was forbidden to do.
    assert task.status is TaskStatus.INCONCLUSIVE
    assert "not permitted" in task.failure_reason


# --- recovery proposals pass validation --------------------------------


async def test_a_recovery_naming_an_unknown_tool_is_rejected() -> None:
    """Scenario 7."""
    executor = FakeExecutor({"search_classroom": ToolResult.success(json.dumps({"count": 0}))})
    llm = PhasedLLM(
        step=["nothing found", "done"],
        recover=[recover_json("use a magic tool", ["conjure_assignment"])],
    )
    task = task_of(Step("s1", "search", expected_tools=("search_classroom",)))
    await run(llm, executor, task)

    assert len(task.recoveries) == 1
    rec = task.recoveries[0]
    assert not rec.accepted
    assert "does not exist" in rec.rejection
    assert not any(s.recovers for s in task.steps)


async def test_a_recovery_naming_a_tool_outside_the_plan_is_rejected() -> None:
    """Scenario 6: the plan was about classroom+drive; recovery may not reach for delete."""
    executor = FakeExecutor({"search_classroom": ToolResult.success(json.dumps({"count": 0}))})
    llm = PhasedLLM(
        step=["nothing found", "done"],
        recover=[recover_json("delete and retry", ["delete_file"])],
    )
    task = task_of(
        Step("s1", "find it", expected_tools=("search_classroom",)),
        Step("s2", "get files", depends_on=("s1",), expected_tools=("search_drive",)),
    )
    await run(llm, executor, task)

    rec = task.recoveries[0]
    assert not rec.accepted
    assert "outside this task's plan" in rec.rejection
    assert "delete_file" not in [c.name for c in executor.calls]


async def test_a_recovery_that_declines_is_recorded_and_stops() -> None:
    executor = FakeExecutor({"search_classroom": ToolResult.success(json.dumps({"count": 0}))})
    llm = PhasedLLM(
        step=["nothing found", "done"],
        recover=[recover_json("", [])],  # the model declines
    )
    task = task_of(Step("s1", "search", expected_tools=("search_classroom",)))
    await run(llm, executor, task)

    assert task.recoveries[0].accepted is False
    assert "no legitimate alternative" in task.recoveries[0].rejection


def test_recovery_id_generation_is_stable_and_ordered() -> None:
    task = task_of(Step("s1", "a"))
    assert next_recovery_id(task, task.step("s1")) == "s1r1"
    task.steps.append(Step("s1r1", "recovery", recovers="s1"))
    assert next_recovery_id(task, task.step("s1")) == "s1r2"


# --- the executed alternative goes through the gate --------------------


async def test_a_recovery_step_still_calls_the_executor_for_every_tool() -> None:
    executor = FakeExecutor({"search_classroom": ToolResult.success(json.dumps({"count": 0}))})
    llm = PhasedLLM(
        step=[
            "nothing found",
            [("search_classroom", {"query": "broad"})],
            "found it on the alternative",
        ],
        recover=[recover_json("broaden the search", ["search_classroom"])],
    )
    task = task_of(Step("s1", "search", expected_tools=("search_classroom",)))
    await run(llm, executor, task)

    recovery = next(s for s in task.steps if s.recovers == "s1")
    # Every tool the recovery step used is one the FakeExecutor (the gate stand-in) saw.
    assert recovery.tools_called == ["search_classroom"]
    assert all(name in [c.name for c in executor.calls] for name in recovery.tools_called)

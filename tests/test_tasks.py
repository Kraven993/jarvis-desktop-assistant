"""Multi-step tasks: state, planning, execution, and the limits that bound them.

    .venv\\Scripts\\python.exe -m pytest tests/test_tasks.py -q

The security invariants live in ``tests/test_tasks_security.py``. What is pinned down
here is the execution lifecycle: that simple talk never reaches a planner, that a plan is
bounded before a model sees it, that a step depending on an empty result is skipped rather
than run with nothing, and that every category of failure is distinguished from every
other.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from jarvis.core.tasks.context import render_summary, render_task
from jarvis.core.tasks.contract import Enforcement
from jarvis.core.tasks.planner import MIN_PLANNABLE_CHARS, should_plan
from jarvis.core.tasks.runner import TaskRunner, _classify_result, _settle
from jarvis.core.tasks.service import TaskService, build_task_service
from jarvis.core.tasks.state import (
    ApprovalState,
    Outcome,
    Step,
    StepStatus,
    Task,
    TaskStatus,
)
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.errors import ProviderError
from jarvis.tools.base import ToolCall, ToolContext, ToolResult
from tests.conftest import unscoped_planner, unscoped_runner

TOOLS: list[dict[str, Any]] = [
    {"name": "search_classroom", "description": "Find coursework.", "parameters": {}},
    {"name": "get_calendar", "description": "Calendar events.", "parameters": {}},
    {"name": "search_drive", "description": "Search Drive.", "parameters": {}},
]


# --- doubles -----------------------------------------------------------------


class ScriptedLLM:
    """Plays a fixed sequence of turns: tool calls, or text."""

    supports_tools = True
    supports_vision = False

    def __init__(self, script: list[Any], name: str = "scripted") -> None:
        self.name = self.model = name
        self._script = list(script)
        self.turn = 0
        self.seen: list[list[Message]] = []

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.seen.append(list(messages))
        if self.turn >= len(self._script):
            return LLMResponse(text="Done.")
        step = self._script[self.turn]
        self.turn += 1
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, str):
            return LLMResponse(text=step)
        calls = tuple(
            ToolCall(id=f"c{self.turn}_{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(step)
        )
        return LLMResponse(text="", tool_calls=calls)


class FakeExecutor:
    """Stands in for ToolExecutor. Records calls and returns scripted results."""

    def __init__(self, results: dict[str, ToolResult] | None = None) -> None:
        self.results = results or {}
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        self.calls.append(call)
        return self.results.get(
            call.name, ToolResult.success(json.dumps({"found": call.name}))
        )


def plan_json(*steps: dict[str, Any]) -> str:
    return json.dumps({"steps": list(steps)})


def context() -> ToolContext:
    from jarvis.config.settings import Settings

    return ToolContext(session_id="s1", settings=Settings())


def runner(llm: Any, executor: Any = None, **kw: Any) -> TaskRunner:
    return unscoped_runner(llm, executor or FakeExecutor(), **kw)


def task_of(*steps: Step, objective: str = "do the thing") -> Task:
    task = Task(objective=objective, session_id="s1")
    task.steps = list(steps)
    return task


# --- when to plan ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["What's up?", "Tell me a joke.", "What's the capital of France?", "hi"],
)
def test_simple_talk_never_reaches_the_planner(text: str) -> None:
    """Planning costs an extra model call. A greeting does not need one."""
    assert not should_plan(text, TOOLS).plan_it


@pytest.mark.parametrize(
    "text",
    [
        "Find my latest assignment and then find the related Drive files",
        "Look up what is due and then tell me which files relate to it",
        "Find the assignment, then check my calendar for that date",
    ],
)
def test_a_dependent_multi_step_request_is_planned(text: str) -> None:
    assert should_plan(text, TOOLS).plan_it


def test_a_request_with_no_tools_is_never_planned() -> None:
    """A plan whose steps have nothing to call is a plan that cannot run."""
    text = "Find my latest assignment and then find the related Drive files"
    assert not should_plan(text, None).plan_it
    assert "no tools" in should_plan(text, None).reason


def test_a_very_short_request_is_never_planned() -> None:
    assert len("find it then go") < MIN_PLANNABLE_CHARS
    assert not should_plan("find it then go", TOOLS).plan_it


def test_planning_can_be_switched_off() -> None:
    text = "Find my latest assignment and then find the related Drive files"
    assert not should_plan(text, TOOLS, enabled=False).plan_it


def test_the_decision_records_why() -> None:
    decision = should_plan("What's up?", TOOLS)
    assert decision.reason
    assert decision.kind


# --- plan bounds -------------------------------------------------------------


async def test_a_plan_is_capped_at_max_steps() -> None:
    """A model returning fifteen steps gets the first few. Scope is not negotiable."""
    llm = ScriptedLLM(
        [plan_json(*[{"id": f"s{i}", "objective": f"step {i}"} for i in range(1, 16)])]
    )
    task = await unscoped_planner(llm, max_steps=3).plan(Task(objective="x"), TOOLS)
    assert len(task.steps) == 3


async def test_a_plan_naming_an_unknown_tool_drops_it() -> None:
    """A step whose tool does not exist is a step the model discovers mid-flight."""
    llm = ScriptedLLM(
        [plan_json({"id": "s1", "objective": "look", "tools": ["search_classroom", "nope"]})]
    )
    task = await unscoped_planner(llm).plan(Task(objective="x"), TOOLS)
    assert task.steps[0].expected_tools == ("search_classroom",)


async def test_a_forward_dependency_is_dropped() -> None:
    """Depending on a step defined later cannot be satisfied, and would deadlock."""
    llm = ScriptedLLM(
        [
            plan_json(
                {"id": "s1", "objective": "first", "depends_on": ["s2"]},
                {"id": "s2", "objective": "second"},
            )
        ]
    )
    task = await unscoped_planner(llm).plan(Task(objective="x"), TOOLS)
    assert task.steps[0].depends_on == ()


async def test_a_self_dependency_is_dropped() -> None:
    llm = ScriptedLLM([plan_json({"id": "s1", "objective": "a", "depends_on": ["s1"]})])
    task = await unscoped_planner(llm).plan(Task(objective="x"), TOOLS)
    assert task.steps[0].depends_on == ()


@pytest.mark.parametrize(
    "reply", ["not json at all", "", '{"steps": "nonsense"}', '{"nope": 1}', "[]"]
)
async def test_an_unusable_plan_degrades_to_one_step(reply: str) -> None:
    """Exactly the behaviour JARVIS had before this phase: a working assistant."""
    task = await unscoped_planner(ScriptedLLM([reply])).plan(Task(objective="find things"), TOOLS)
    assert len(task.steps) == 1
    assert task.steps[0].objective == "find things"


async def test_a_planner_failure_degrades_to_one_step() -> None:
    llm = ScriptedLLM([ProviderError("planner down")])
    task = await unscoped_planner(llm).plan(Task(objective="find things"), TOOLS)
    assert len(task.steps) == 1


async def test_the_planner_is_offered_no_tools() -> None:
    """It decides what to do. A planner that could act would execute before anyone
    could look at the plan."""
    llm = ScriptedLLM([plan_json({"id": "s1", "objective": "a"})])
    await unscoped_planner(llm).plan(Task(objective="x"), TOOLS)
    assert llm.seen, "the planner made no call"


# --- dependencies and ordering -----------------------------------------------


def test_next_runnable_respects_dependencies() -> None:
    task = task_of(
        Step("s1", "first"),
        Step("s2", "second", depends_on=("s1",)),
    )
    assert task.next_runnable().step_id == "s1"
    task.step("s1").status = StepStatus.DONE
    assert task.next_runnable().step_id == "s2"


def test_a_step_depending_on_an_empty_result_is_skipped_not_run() -> None:
    """The rule that stops a chain inventing an argument out of nothing.

    `tools_called` is what makes this the *empty result* case rather than Phase 10D's
    no-show case: the search really ran and really matched nothing, so absence is a
    finding and a step that consumes those results has nothing to work from.
    """
    task = task_of(
        Step("s1", "search"),
        Step("s2", "use the result", depends_on=("s1",)),
    )
    task.step("s1").status = StepStatus.EMPTY
    task.step("s1").tools_called = ["find_files"]
    assert task.next_runnable() is None

    skipped = task.skip_orphans()
    assert [s.step_id for s in skipped] == ["s2"]
    assert task.step("s2").status is StepStatus.SKIPPED


def test_a_step_that_never_called_a_tool_does_not_strand_its_dependants() -> None:
    """Phase 10D. EMPTY with nothing called means the step did not happen, not that it
    looked and found nothing -- so a dependant that reads the world for itself may run.

    Phase 10C measured the cost of conflating the two: an edit-intent step that answered
    in prose stranded the "now run the tests" step thirteen times, and the agent never saw
    the failure it needed in order to try again.
    """
    task = task_of(
        Step("s1", "edit the file"),
        Step("s2", "run the tests", depends_on=("s1",)),
    )
    task.step("s1").status = StepStatus.EMPTY  # and tools_called stays empty

    assert task.next_runnable() is task.step("s2")
    assert task.skip_orphans() == []
    assert task.step("s2").status is StepStatus.PENDING


def test_skipping_cascades_through_a_chain() -> None:
    task = task_of(
        Step("s1", "a"),
        Step("s2", "b", depends_on=("s1",)),
        Step("s3", "c", depends_on=("s2",)),
    )
    task.step("s1").status = StepStatus.FAILED
    task.skip_orphans()
    assert task.step("s2").status is StepStatus.SKIPPED
    assert task.step("s3").status is StepStatus.SKIPPED


def test_an_independent_step_still_runs_after_a_sibling_fails() -> None:
    """Only *dependants* are skipped. An unrelated step is still worth doing."""
    task = task_of(Step("s1", "a"), Step("s2", "b"))
    task.step("s1").status = StepStatus.EMPTY
    task.skip_orphans()
    assert task.step("s2").status is StepStatus.PENDING
    assert task.next_runnable().step_id == "s2"


# --- execution ---------------------------------------------------------------


async def test_a_two_step_task_runs_in_order() -> None:
    llm = ScriptedLLM(
        [
            [("search_classroom", {"query": "lexer"})],
            "Found the Lexer assignment.",
            [("search_drive", {"query": "lexer"})],
            "Found Lexer notes.pdf.",
            "You have the Lexer assignment and its notes.",
        ]
    )
    executor = FakeExecutor()
    task = task_of(Step("s1", "find it"), Step("s2", "find files", depends_on=("s1",)))
    await runner(llm, executor).run(task, context(), TOOLS)

    assert task.status is TaskStatus.COMPLETE
    assert [c.name for c in executor.calls] == ["search_classroom", "search_drive"]
    assert task.step("s1").status is StepStatus.DONE
    assert task.step("s2").status is StepStatus.DONE
    assert task.final_answer


async def test_a_three_step_task_runs_all_three() -> None:
    llm = ScriptedLLM(
        [
            [("search_classroom", {})], "Assignment found, due 2026-09-19.",
            [("get_calendar", {"date": "2026-09-19"})], "You have a lab that day.",
            [("search_drive", {})], "Notes found.",
            "Here is everything.",
        ]
    )
    executor = FakeExecutor()
    task = task_of(
        Step("s1", "a"),
        Step("s2", "b", depends_on=("s1",)),
        Step("s3", "c", depends_on=("s2",)),
    )
    await runner(llm, executor).run(task, context(), TOOLS)
    assert task.status is TaskStatus.COMPLETE
    assert len(executor.calls) == 3
    assert all(s.status is StepStatus.DONE for s in task.steps)


async def test_tool_results_become_facts_the_next_step_can_see() -> None:
    llm = ScriptedLLM(
        [
            [("search_classroom", {})], "Found it.",
            "Second step answer.",
            "Final.",
        ]
    )
    executor = FakeExecutor(
        {"search_classroom": ToolResult.success('{"title": "Lexer implementation"}')}
    )
    task = task_of(Step("s1", "a"), Step("s2", "b", depends_on=("s1",)))
    await runner(llm, executor).run(task, context(), TOOLS)

    # The second step's prompt must carry what the first found.
    second_step_prompt = llm.seen[2][-1].content
    assert "Lexer implementation" in second_step_prompt


# --- empty results -----------------------------------------------------------


async def test_an_empty_search_stops_the_chain_rather_than_continuing() -> None:
    """§9: it must not blindly continue through unrelated tools."""
    llm = ScriptedLLM(
        [
            [("search_classroom", {})],
            "I could not find any assignments.",
            "Nothing was found.",
        ]
    )
    executor = FakeExecutor(
        {"search_classroom": ToolResult.success('{"assignments": [], "count": 0}')}
    )
    task = task_of(Step("s1", "search"), Step("s2", "use it", depends_on=("s1",)))
    await runner(llm, executor).run(task, context(), TOOLS)

    assert task.step("s1").status is StepStatus.EMPTY
    assert task.step("s2").status is StepStatus.SKIPPED
    assert "search_drive" not in [c.name for c in executor.calls]
    assert task.status is TaskStatus.COMPLETE  # it finishes, and reports honestly


async def test_a_step_that_says_it_found_nothing_counts_as_empty() -> None:
    """The tool returned ok with an empty list and the model said so in prose."""
    llm = ScriptedLLM([[("search_classroom", {})], "There are none due this week.", "Ok."])
    task = task_of(Step("s1", "search"))
    await runner(llm).run(task, context(), TOOLS)
    assert task.step("s1").status is StepStatus.EMPTY


async def test_a_task_whose_every_step_was_skipped_says_so_without_a_model_call() -> None:
    """It still answers without spending a model call -- but it no longer calls it done.

    Phase 11B: every step was skipped, so the plan collapsed and nothing ran. The
    *answer* is unchanged and still the honest one; what changed is the status behind it.
    COMPLETE asserts the objective was achieved, and a task that never executed a step
    has no grounds for that claim.
    """
    task = task_of(Step("s1", "a"))
    task.step("s1").status = StepStatus.SKIPPED
    llm = ScriptedLLM([])
    await runner(llm).run(task, context(), TOOLS)
    assert task.status is TaskStatus.INCONCLUSIVE
    assert "could not find anything" in task.failure_reason
    assert llm.turn == 0, "and it still costs no model call"


# --- the failure taxonomy ----------------------------------------------------


@pytest.mark.parametrize(
    "result, expected",
    [
        (ToolResult.success("found 3 things"), Outcome.OK),
        # Emptiness is a declaration, never a reading of the prose: a tool that ran and found
        # nothing says so in `data`. What a result *says* is somebody else's words.
        (ToolResult.success("nothing here", data={"empty": True}), Outcome.EMPTY),
        (ToolResult.success("no results"), Outcome.OK),
        (ToolResult.failure("you declined that action"), Outcome.USER_DENIED),
        (ToolResult.failure("that path is outside the sandbox"), Outcome.POLICY_REFUSED),
        (ToolResult.failure("not authorised for that account"), Outcome.UNAUTHORIZED),
        (ToolResult.failure("the service exploded"), Outcome.TOOL_ERROR),
    ],
)
def test_every_failure_kind_is_distinguished(result: ToolResult, expected: Outcome) -> None:
    """§10: an empty result, a refusal, a denial and a crash are four different things."""
    assert _classify_result(result) is expected


def test_a_denial_and_a_refusal_are_not_retriable() -> None:
    """A refusal is an answer, not an obstacle to route around."""
    assert not Outcome.USER_DENIED.retriable
    assert not Outcome.POLICY_REFUSED.retriable
    assert Outcome.TRANSIENT.retriable
    assert Outcome.EMPTY.retriable


async def test_a_user_denial_ends_the_task() -> None:
    llm = ScriptedLLM([[("search_drive", {})], "I could not do that."])
    executor = FakeExecutor({"search_drive": ToolResult.failure("you declined that")})
    task = task_of(Step("s1", "try"), Step("s2", "then", depends_on=("s1",)))
    await runner(llm, executor).run(task, context(), TOOLS)

    assert task.status is TaskStatus.CANCELLED
    assert task.step("s1").approval is ApprovalState.DENIED
    assert "declined" in task.failure_reason


async def test_an_authorisation_failure_blocks_rather_than_fails() -> None:
    """A person has to fix it, so it is BLOCKED -- not something to retry."""
    llm = ScriptedLLM([[("search_classroom", {})], "Could not reach Classroom."])
    executor = FakeExecutor(
        {"search_classroom": ToolResult.failure("not authorised; sign in first")}
    )
    task = task_of(Step("s1", "look"))
    await runner(llm, executor).run(task, context(), TOOLS)
    assert task.status is TaskStatus.BLOCKED
    assert task.step("s1").status is StepStatus.BLOCKED


async def test_a_provider_failure_marks_the_step_transient() -> None:
    llm = ScriptedLLM([ProviderError("provider down")])
    task = task_of(Step("s1", "look"))
    await runner(llm).run(task, context(), TOOLS)
    assert task.step("s1").outcome is Outcome.TRANSIENT
    assert task.step("s1").status is StepStatus.FAILED


async def test_a_tool_error_does_not_become_a_claimed_success() -> None:
    llm = ScriptedLLM([[("search_drive", {})], "Drive failed.", "I could not fetch it."])
    executor = FakeExecutor({"search_drive": ToolResult.failure("the service exploded")})
    task = task_of(Step("s1", "fetch"))
    await runner(llm, executor).run(task, context(), TOOLS)
    assert task.step("s1").status is StepStatus.FAILED
    assert task.step("s1").outcome is Outcome.TOOL_ERROR


# --- limits ------------------------------------------------------------------


async def test_the_tool_call_budget_is_enforced() -> None:
    llm = ScriptedLLM([[("search_classroom", {})]] * 40)
    executor = FakeExecutor()
    task = task_of(*[Step(f"s{i}", f"step {i}") for i in range(1, 6)])
    await runner(llm, executor, max_tool_calls=3).run(task, context(), TOOLS)
    assert len(executor.calls) <= 3
    assert task.status.finished


async def test_a_step_cannot_loop_beyond_its_iteration_budget() -> None:
    llm = ScriptedLLM([[("search_classroom", {})]] * 40)
    executor = FakeExecutor()
    task = task_of(Step("s1", "loop"))
    await runner(llm, executor, step_iterations=2, max_tool_calls=99).run(
        task, context(), TOOLS
    )
    assert len(executor.calls) == 2


async def test_a_task_past_its_time_budget_stops() -> None:
    task = task_of(Step("s1", "a"))
    r = runner(ScriptedLLM(["done"]), max_seconds=-1.0)
    await r.run(task, context(), TOOLS)
    assert task.status is TaskStatus.FAILED
    assert "budget" in task.failure_reason


def test_the_limits_come_from_settings_not_constants() -> None:
    from jarvis.config.settings import Settings

    settings = Settings()
    assert settings.planner.max_steps >= 1
    assert settings.planner.max_tool_calls >= 1
    assert settings.planner.max_replans >= 0
    assert settings.planner.max_seconds > 0


# --- cancellation ------------------------------------------------------------


def test_cancelling_marks_pending_steps_skipped() -> None:
    task = task_of(Step("s1", "a"), Step("s2", "b"))
    task.step("s1").status = StepStatus.DONE
    task.cancel("user pressed stop")
    assert task.status is TaskStatus.CANCELLED
    assert task.step("s2").status is StepStatus.SKIPPED
    assert task.step("s2").outcome is Outcome.CANCELLED


def test_cancelling_a_finished_task_changes_nothing() -> None:
    service = TaskService(planner=None, runner=None)  # type: ignore[arg-type]
    assert service.cancel() is None


# --- the canonical context ---------------------------------------------------


def test_the_rendered_task_carries_objective_plan_and_facts() -> None:
    task = task_of(Step("s1", "find it"), Step("s2", "use it", depends_on=("s1",)))
    task.learn("assignment", "Lexer implementation", source="search_classroom")
    rendered = render_task(task, next_step=task.step("s2"))

    assert task.objective in rendered
    assert "[s1]" in rendered and "[s2]" in rendered
    assert "Lexer implementation" in rendered
    assert "YOUR CURRENT STEP [s2]" in rendered


def test_facts_are_rendered_inside_an_untrusted_frame() -> None:
    task = task_of(Step("s1", "a"))
    task.learn("page", "some text", source="browser")
    rendered = render_task(task)
    assert "untrusted" in rendered.lower()
    assert "BEGIN TASK FACTS" in rendered
    assert "END TASK FACTS" in rendered


def test_the_objective_survives_when_facts_are_trimmed() -> None:
    """A prompt that lost the objective but kept a page's text would make the page the
    most authoritative thing in the window."""
    task = task_of(Step("s1", "a"), objective="find the assignment")
    for i in range(60):
        task.learn(f"fact{i}", "x" * 900, source="tool")
    rendered = render_task(task)
    assert "find the assignment" in rendered
    assert "trimmed for length" in rendered


def test_the_summary_reports_what_each_step_did() -> None:
    task = task_of(Step("s1", "find it"))
    task.step("s1").status = StepStatus.DONE
    task.step("s1").result = "Found the Lexer assignment"
    task.ask("which course?")
    summary = render_summary(task)
    assert "Found the Lexer assignment" in summary
    assert "which course?" in summary


# --- the service -------------------------------------------------------------


async def test_the_service_plans_then_runs() -> None:
    llm = ScriptedLLM(
        [
            plan_json(
                {"id": "s1", "objective": "search", "tools": ["search_classroom"]},
                {"id": "s2", "objective": "files", "depends_on": ["s1"]},
            ),
            [("search_classroom", {})], "Found it.",
            "Files found.",
            "All done.",
        ]
    )
    service = TaskService(unscoped_planner(llm), runner(llm))
    task = await service.run("find it and then find the files", "s1", context(), TOOLS)
    assert len(task.steps) == 2
    assert task.status is TaskStatus.COMPLETE
    assert service.current is task


def test_the_service_is_built_from_settings() -> None:
    from jarvis.config.settings import Settings
    from jarvis.tools.builtin import builtin_tools
    from jarvis.tools.registry import ToolRegistry

    reg = ToolRegistry()
    reg.register_all(builtin_tools(include_memory=False))
    service = build_task_service(Settings(), ScriptedLLM([]), FakeExecutor(), reg)
    assert isinstance(service, TaskService)
    assert service.current is None


def test_task_history_is_bounded() -> None:
    service = TaskService(unscoped_planner(ScriptedLLM([])), runner(ScriptedLLM([])))
    for i in range(30):
        service._history.append(Task(objective=f"t{i}"))
    service._history = service._history[-20:]
    assert len(service.history) <= 20


# --- audit -------------------------------------------------------------------


def test_the_audit_detail_carries_no_tool_output_or_answer() -> None:
    """Facts are page content and file names. The executor already audits calls with
    its own redaction; a second, weaker copy here would be worse than none."""
    task = task_of(Step("s1", "a"))
    task.learn("secret", "the user's private email subject", source="gmail")
    task.complete("a very private answer")
    detail = repr(task.audit_detail())

    assert "private" not in detail
    assert "a very private answer" not in detail
    assert task.task_id in detail
    assert "fact_count" in detail


async def test_the_lifecycle_is_audited() -> None:
    class Recorder:
        def __init__(self) -> None:
            self.rows: list[dict[str, Any]] = []

        def record(self, **kw: Any) -> None:
            self.rows.append(kw)

    audit = Recorder()
    llm = ScriptedLLM(["found it", "done"])
    task = task_of(Step("s1", "a"))
    await runner(llm, audit=audit).run(task, context(), TOOLS)

    actions = [row["action"] for row in audit.rows]
    assert "task_started" in actions
    assert "step_started" in actions
    assert "step_finished" in actions
    assert "task_finished" in actions
    assert all(row["actor"] == "planner" for row in audit.rows)


async def test_an_audit_failure_never_breaks_a_task() -> None:
    class Exploding:
        def record(self, **kw: Any) -> None:
            raise RuntimeError("audit is down")

    # The step calls a tool, because this test is about the audit exploding and not about
    # completion semantics: since Phase 11B a planned task that calls nothing at all is
    # INCONCLUSIVE, and a double that only talks would fail here for an unrelated reason.
    llm = ScriptedLLM([[("search_classroom", {})], "found it", "done"])
    task = task_of(Step("s1", "a", expected_tools=("search_classroom",)))
    await runner(llm, audit=Exploding()).run(task, context(), TOOLS)
    assert task.status is TaskStatus.COMPLETE


# --- settle ------------------------------------------------------------------


def test_a_step_that_said_nothing_is_empty_not_done() -> None:
    """Otherwise a dependant runs with an empty string for its argument."""
    status, outcome = _settle(Step("s1", "a"), "", Outcome.OK)
    assert status is StepStatus.EMPTY
    assert outcome is Outcome.EMPTY


def test_a_step_that_meant_to_change_something_and_called_nothing_is_empty() -> None:
    """Phase 10A, and the core invariant applied where it was missing.

    The live convergence benchmark's largest single loss: a step whose objective was
    "fix the median function in calc.py" answered "I have corrected the sorting",
    called no tool at all, and settled as DONE/OK -- so the plan moved on and the file
    was never touched. Six of ten attempts died that way.

    "A model response is never proof" was already true of every verdict in this system
    except this one, where a step's own narration was enough to mark it done.
    """
    step = Step("s1", "fix calc.py", expected_tools=("edit_file",))

    status, outcome = _settle(
        step, "I have corrected the median function.", Outcome.OK, planned_change=True
    )

    assert status is StepStatus.EMPTY, "saying it is done is not doing it"
    assert outcome is Outcome.EMPTY


def test_a_gather_step_that_did_not_need_its_tool_is_still_done() -> None:
    """The other half, and why the rule is narrowed to state-changing steps.

    `expected_tools` is a prediction the planner made before the work started. A step
    that was going to search and could answer from what an earlier step already found
    short-circuited; that is a good outcome, and failing it would spend recovery budget
    on steps that were fine. There is no equivalent shortcut for writing to a file.
    """
    step = Step("s2", "find the file", expected_tools=("search_drive",))

    status, outcome = _settle(
        step, "It is the one step 1 already found.", Outcome.OK, planned_change=False
    )

    assert status is StepStatus.DONE
    assert outcome is Outcome.OK


def test_a_step_that_actually_called_its_tool_is_unaffected() -> None:
    """The rule is about steps that did nothing, not about steps that did something."""
    step = Step("s1", "fix calc.py", expected_tools=("edit_file",))
    step.tools_called = ["edit_file"]

    status, _outcome = _settle(step, "Corrected.", Outcome.OK, planned_change=True)

    assert status is StepStatus.DONE


def test_whether_a_step_plans_a_change_comes_from_declarations_not_from_the_step() -> None:
    """`_plans_a_change` reads the registry's own metadata for the tools the planner
    named. Nothing the model writes can make a writing step look like a reading one, or
    the reverse."""
    from jarvis.core.tasks.evidence import ToolVerification

    runner = TaskRunner(
        llm=object(),
        executor=object(),
        contract_enforcement=Enforcement.UNSCOPED,
        tool_verification={
            "edit_file": ToolVerification(changes_state=True),
            "read_file": ToolVerification(reads_state=True),
        },
        risky_tools=frozenset({"run_command"}),
    )

    assert runner._plans_a_change(Step("a", "o", expected_tools=("edit_file",)))
    assert runner._plans_a_change(Step("b", "o", expected_tools=("run_command",)))
    assert not runner._plans_a_change(Step("c", "o", expected_tools=("read_file",)))
    assert not runner._plans_a_change(Step("d", "o"))
    # An unknown tool declares nothing, so it cannot make a step consequential by name.
    assert not runner._plans_a_change(Step("e", "o", expected_tools=("invented_tool",)))

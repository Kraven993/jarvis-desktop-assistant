r"""Phase 15 finding: a run that is cut short must not be reported as a completed task.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_interrupted_plan.py -q

Found by the production-graph suite (`test_phase15_production_stack.py`, test 5e): a real
assignment run had one approved, verified write behind it when every provider became rate
limited on the *next* step's model call. The task ended ``COMPLETE`` and the turn a
``success`` -- with step 3 still ``running`` and step 4 never started.

Why: ``TaskRunner._land_honest_terminus`` -- the one place that settles a run that is
stopping *for a reason unrelated to the plan finishing* (an exception such as
``NoEligibleModel``, or the wall-clock budget) -- reasoned "nothing blocks completion, so
the objective was established". That is true when the user's own success **criteria** were
proven before the interruption, and Phases 10B/11C pinned it (a proven criterion still
completes when the clock runs out). But ``blocks_completion`` is *also* empty for a task
that stated no criteria whenever any earlier step did anything -- and every assignment task
states none. There it means only "the plan may finish now", not "the plan finished".

The correction is the smallest that separates them: an interrupted run may still be called
complete when the objective is **proven**, or when nothing was left to run. Otherwise it is
INCONCLUSIVE if any step began, FAILED if none did -- the two states this function already
chose between.

It also matters for the time budget: an approval prompt's wait is charged to the same
wall-clock (`planner.max_seconds`, default 180 s), so a slow-but-approved confirmation can
cut a long plan short and it used to be reported as a success.
"""

from __future__ import annotations

from pathlib import Path

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.service import _risky_tool_names, _tool_capabilities, _tool_verification
from jarvis.core.tasks.state import Step, StepStatus, Task, TaskStatus
from jarvis.models.router import NoEligibleModel
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_runner
from tests.phase15_harness import RoleLLM

_READ = ("read_file", {"path": "work/notes.md"})


def _step(task: Task, step_id: str) -> Step:
    found = task.step(step_id)
    assert found is not None, f"no step {step_id}"
    return found


async def _run(
    settings: Settings, tmp_path: Path, llm: RoleLLM, *, max_seconds: float = 180.0
) -> Task:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.md").write_text("the notes\n", encoding="utf-8")
    settings.filesystem.roots = {"work": work}
    settings.filesystem.include_project_root = False
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    executor = make_executor(registry, AuditLog(store=None, jsonl_path=None), settings, answers=[])
    runner = unscoped_runner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=True,
        max_seconds=max_seconds,
    )
    # No criteria: the task states no checkable condition -- exactly an assignment task.
    task = Task(objective="read the notes and then summarise them", session_id="s")
    task.steps = [
        Step("s1", "Read the notes", expected_tools=("read_file",)),
        Step("s2", "Summarise the notes", expected_tools=("read_file",), depends_on=("s1",)),
    ]
    context = ToolContext(session_id="s", settings=settings)
    return await runner.run(task, context, registry.schemas())


async def test_provider_exhaustion_mid_plan_is_not_a_completed_task(
    settings: Settings, tmp_path: Path
) -> None:
    llm = RoleLLM(
        plan="",
        steps=[[_READ], "I read the notes.",
               NoEligibleModel("tried 3 model(s) and none could answer: all rate limited")],
    )

    task = await _run(settings, tmp_path, llm)

    assert _step(task, "s1").status is StepStatus.DONE  # real work happened first
    assert _step(task, "s2").status is not StepStatus.DONE
    assert task.status is TaskStatus.INCONCLUSIVE, (
        f"a run cut short with a step unfinished was reported {task.status.value}"
    )
    assert "none could answer" in task.failure_reason  # the user is told why it stopped


async def test_a_wall_clock_budget_that_runs_out_mid_plan_is_not_a_completed_task(
    settings: Settings, tmp_path: Path
) -> None:
    llm = RoleLLM(plan="", steps=[[_READ], "I read the notes.", "Summary."], delay_s=0.03)

    task = await _run(settings, tmp_path, llm, max_seconds=0.05)

    assert _step(task, "s1").status is StepStatus.DONE
    assert _step(task, "s2").status is StepStatus.PENDING, "the budget must genuinely cut it short"
    assert task.status is TaskStatus.INCONCLUSIVE, (
        f"a run cut short by its budget was reported {task.status.value}"
    )
    assert "budget" in task.failure_reason


async def test_an_exception_before_any_step_began_still_fails_the_task(
    settings: Settings, tmp_path: Path
) -> None:
    """The other branch of the same function, unchanged: nothing ran, nothing to preserve."""
    llm = RoleLLM(plan="", steps=[NoEligibleModel("every model is rate limited")])

    task = await _run(settings, tmp_path, llm)

    assert _step(task, "s1").status is not StepStatus.DONE
    assert task.status in (TaskStatus.FAILED, TaskStatus.INCONCLUSIVE)
    assert task.status is not TaskStatus.COMPLETE


async def test_a_plan_that_finishes_normally_still_completes(
    settings: Settings, tmp_path: Path
) -> None:
    """The guard on the guard: nothing about an ordinary run is touched."""
    llm = RoleLLM(plan="", steps=[[_READ], "I read the notes.", [_READ], "Summarised."])

    task = await _run(settings, tmp_path, llm)

    assert [s.status for s in task.steps] == [StepStatus.DONE, StepStatus.DONE]
    assert task.status is TaskStatus.COMPLETE

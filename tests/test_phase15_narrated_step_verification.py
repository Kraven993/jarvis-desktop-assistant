r"""Phase 15 finding: a write the model only *described* must not be reported as verified.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_narrated_step_verification.py -q

Found by driving the production graph (`tests/test_phase15_production_stack.py`, section
4/8): a plan step whose job was to *write the answer file* got a model turn that said "I
have written answer.md" and called no tool. Phase 10A already settles that step ``EMPTY``
-- narration is not action -- and the file is absent on disk. But ``verify_step`` then
treated *every* ``EMPTY`` step as "the search ran and returned nothing" and recorded
``success``, so the step was stored, published and printed as
``✓ step 3/4 empty (verified)``: a green, verified-looking line for a step that, by the
disk's own account, did nothing.

The rule this module restores is the one ``tests/test_tasks_verify.py`` opens with: *text
is not evidence*, and when nothing a tool declared confirms a change, the honest verdict is
INCONCLUSIVE. The fix is deliberately narrow:

* only a step that **planned a state change** (decided from the registry's own declarations
  via ``TaskRunner._plans_a_change`` -- neither the planner nor the model can opt out) **and
  called no tool** is affected;
* a plain empty *search* is still a true, verified result (pinned by
  ``test_an_empty_step_verifies_success_not_failure``);
* a planned *read* that answered from context is untouched;
* task-level completion is deliberately **not** changed: Phase 10D lets a plan carry on past a
  narrated step to gather real feedback, and Phase 11B/11D drew the completion line where it
  is on purpose.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.criteria import criteria_for_request
from jarvis.core.tasks.service import _risky_tool_names, _tool_capabilities, _tool_verification
from jarvis.core.tasks.state import (
    Outcome,
    Step,
    StepStatus,
    Task,
    VerificationState,
)
from jarvis.core.tasks.verify import verify_step
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_runner

# --- the verdict itself --------------------------------------------------------


def _empty_step(*, verify_required: bool, tools_called: list[str] | None = None) -> Step:
    step = Step("s3", "Write the full answer", expected_tools=("create_file",))
    step.status = StepStatus.EMPTY
    step.outcome = Outcome.EMPTY
    step.verify_required = verify_required
    step.tools_called = list(tools_called or [])
    return step


def _task_with(step: Step) -> Task:
    task = Task(objective="prepare the answer", session_id="s")
    task.steps = [step]
    return task


def test_a_planned_change_that_called_no_tool_is_not_verified() -> None:
    step = _empty_step(verify_required=True)

    verdict = verify_step(step, _task_with(step))

    assert verdict.status == "inconclusive", "a described write is not a verified write"
    assert "no tool" in verdict.evidence.lower()
    assert "search" not in verdict.evidence.lower(), "no search ran; do not claim one did"


def test_a_plain_empty_search_still_verifies_as_a_true_result() -> None:
    step = Step("s1", "search the drive")
    step.status = StepStatus.EMPTY
    step.outcome = Outcome.EMPTY
    step.tools_called = ["search_drive"]  # a search that actually ran

    verdict = verify_step(step, _task_with(step))

    assert verdict.status == "success"
    assert "nothing" in verdict.evidence


def test_an_empty_step_that_really_ran_a_tool_keeps_its_verdict() -> None:
    step = _empty_step(verify_required=False, tools_called=["search_drive"])

    verdict = verify_step(step, _task_with(step))

    assert verdict.status == "success"


# --- the runner: who is marked, and who is not ------------------------------------


def _step(task: Task, step_id: str) -> Step:
    found = task.step(step_id)
    assert found is not None, f"no step {step_id}"
    return found


class _Narrator:
    """A model that answers every step turn in prose and never calls a tool."""

    supports_tools = True
    supports_vision = False
    name = model = "narrator"

    def __init__(self, text: str) -> None:
        self._text = text

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        system = messages[0].content if messages else ""
        if "Summarise what the task" in system:
            return LLMResponse(text="Summary.")
        if "recovery component" in system or "REMAINING" in system:
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            return LLMResponse(text="cannot confirm")
        return LLMResponse(text=self._text)


async def _run(settings: Settings, tmp_path: Path, step: Step, narration: str) -> Task:
    work = tmp_path / "work"
    work.mkdir()
    settings.filesystem.roots = {"work": work}
    settings.filesystem.include_project_root = False
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings, answers=[])
    runner = unscoped_runner(
        _Narrator(narration),
        executor,
        risky_tools=_risky_tool_names(registry),
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=True,  # the production default; other rigs switch it off
    )
    task = Task(
        objective="prepare the answer",
        session_id="s",
        criteria=criteria_for_request("prepare the answer"),
    )
    task.steps = [step]
    context = ToolContext(session_id="s", settings=settings)
    return await runner.run(task, context, registry.schemas())


async def test_a_write_step_that_only_narrates_is_marked_and_not_verified(
    settings: Settings, tmp_path: Path
) -> None:
    step = Step("s1", "Write the answer to answer.md", expected_tools=("create_file",))

    task = await _run(settings, tmp_path, step, "I have written answer.md with the full answer.")

    ran = _step(task, "s1")
    assert ran.status is StepStatus.EMPTY, "narration is still not action"
    assert not ran.tools_called
    assert ran.verify_required, "it planned a state change, so a state change had to be shown"
    assert ran.verification is VerificationState.INCONCLUSIVE
    assert not (tmp_path / "work" / "answer.md").exists()  # the independent oracle


async def test_a_read_step_that_answers_from_context_is_untouched(
    settings: Settings, tmp_path: Path
) -> None:
    """The narrowing that keeps this a fix and not a regression: a gather step that
    answered without a tool is a legitimate short-circuit, exactly as Phase 10A ruled."""
    step = Step("s1", "Recall what the brief asks for", expected_tools=("read_file",))

    task = await _run(settings, tmp_path, step, "The brief asks for an explanation.")

    ran = _step(task, "s1")
    assert ran.status is StepStatus.DONE
    assert not ran.verify_required

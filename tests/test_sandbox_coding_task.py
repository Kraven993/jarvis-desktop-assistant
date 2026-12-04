r"""Phase 9E: the flagship request, against a real project and a real test runner.

    .venv\Scripts\python.exe -m pytest tests/test_sandbox_coding_task.py -q

Every other test in this repository decides for itself whether "the tests passed" -- a
double returns `exit_code=0` because the scenario said so. That proves the plumbing and
not the thing the user actually asked for.

Here the project is real: two files in a throwaway directory, one of them containing a
deliberate one-character defect. `run_task` is the real tool, the command policy is the
real policy, and `pytest` really runs in a subprocess. Nothing decides whether the tests
pass except the tests.

**What makes this safe to run in a unit suite.** The project lives in a fresh temporary
directory that is the *only* filesystem root the sandbox permits, so the real JARVIS
source tree is unreachable by construction rather than by convention -- the assertions
at the top of `sandbox` check exactly that. There are no credentials, no `.env`, no token
store and no network. The model is scripted; the live equivalent is a separate smoke
script, because a live model editing files is not something a test suite should do on
every run.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.tasks.state import TaskStatus
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.events import TaskCriterionProgress
from tests.test_phase9a_composition import jarvis

REQUEST = "fix the project and don't stop until the tests pass"

#: The defect. One operator, deterministic, and a real test really catches it.
BROKEN = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TEST_FILE = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


@pytest.fixture
def sandbox(settings: Settings) -> Iterator[tuple[Settings, Path]]:
    """A disposable project that is the only place JARVIS can reach.

    The assertions are the safety model, not decoration: if the sandbox ever stopped
    being the sole root, this test would start being able to edit the real source tree,
    and it should fail loudly rather than quietly succeed.
    """
    tmp = Path(tempfile.mkdtemp(prefix="jarvis-sandbox-"))
    project = tmp / "project"
    project.mkdir(parents=True)
    (project / "calc.py").write_text(BROKEN, encoding="utf-8")
    (project / "test_calc.py").write_text(TEST_FILE, encoding="utf-8")

    settings.filesystem.roots = {"sandbox": project}
    settings.filesystem.include_project_root = False

    assert str(project).startswith(tempfile.gettempdir()), "not in a temp directory"
    assert list(settings.filesystem.roots) == ["sandbox"], "more than one root"
    assert not (project / ".env").exists()
    assert sorted(p.name for p in project.iterdir()) == ["calc.py", "test_calc.py"], (
        "the sandbox holds only the project"
    )
    try:
        yield settings, project
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        assert not tmp.exists(), "the sandbox was not cleaned up"


class CodingLLM:
    """Plans "run the tests", then proposes the fix once the criterion is unmet.

    Scripted, and that is the point: the question this file answers is whether *JARVIS*
    carries the loop to a real green test run, not whether a model can spot a sign error.
    """

    supports_tools = True
    supports_vision = False
    name = model = "coding"

    def __init__(
        self,
        project: Path,
        *,
        continuation: Any = None,
        prose_first: bool = False,
        old_text: str = "return a - b",
        new_text: str = "return a + b",
    ) -> None:
        self._project = project
        self._old_text = old_text
        self._new_text = new_text
        self._continuation = continuation
        self._prose_first = prose_first
        self._turn = 0
        self.continuations = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        from jarvis.tools.base import ToolCall

        system = messages[0].content if messages else ""
        if "REMAINING" in system:
            self.continuations += 1
            if self._prose_first and self.continuations == 1:
                return LLMResponse(text="I'd look at calc.py and correct the operator.")
            if self._continuation is not None:
                body = self._continuation
                return LLMResponse(
                    text=body if isinstance(body, str) else json.dumps(body)
                )
            return LLMResponse(
                text=json.dumps(
                    {
                        "why": "the sign in add() is wrong",
                        "steps": [
                            {
                                "id": "k1",
                                "objective": "correct calc.py and rerun the tests",
                                "tools": ["edit_file", "run_task"],
                            }
                        ],
                    }
                )
            )
        if "recovery component" in system:
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            return LLMResponse(text="I cannot confirm that.")
        if "Summarise what the task" in system:
            return LLMResponse(text="I corrected calc.py and the suite is green.")
        if "steps" in system and "JSON" in system:
            return LLMResponse(
                text=json.dumps(
                    {"steps": [{"id": "s1", "objective": "run the tests",
                                "tools": ["run_task"]}]}
                )
            )

        self._turn += 1
        calc = str(self._project / "calc.py")
        if self._turn == 1:
            return LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="c1", name="run_task",
                             arguments={"task": "tests", "cwd": str(self._project)}),
                ),
            )
        if self._turn == 2:
            return LLMResponse(text="the add() test failed")
        if self._turn == 3:
            # `edit_file` replaces a span rather than rewriting the file -- a targeted
            # change is both the real API and the safer one.
            return LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c2",
                        name="edit_file",
                        arguments={
                            "path": calc,
                            "old_text": self._old_text,
                            "new_text": self._new_text,
                        },
                    ),
                ),
            )
        if self._turn == 4:
            return LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="c3", name="run_task",
                             arguments={"task": "tests", "cwd": str(self._project)}),
                ),
            )
        return LLMResponse(text="the suite is green")


# =================================================================================
# the flagship: a real failing project becomes a real passing one
# =================================================================================


async def test_a_real_failing_project_is_fixed_and_verified(
    sandbox: tuple[Settings, Path],
) -> None:
    """9E's invariant, with nothing simulated between the request and the verdict.

    The first plan only runs the tests. Real pytest fails. The criterion is unmet and the
    user said not to stop, so a continuation edits the real file and reruns the real
    suite -- and COMPLETE is reached only because `exit_code=0` came back from a
    subprocess that JARVIS did not get to choose the answer for.
    """
    settings, project = sandbox
    llm = CodingLLM(project)
    app, surf = jarvis(settings, llm, answers=[True] * 8)
    try:
        result = await app.agent.run(REQUEST, "s1")
        task = app.tasks.history[-1] if app.tasks.history else None
    finally:
        app.close()

    assert "return a + b" in (project / "calc.py").read_text(encoding="utf-8"), (
        "the real file on disk was corrected"
    )
    assert task is not None
    assert llm.continuations == 1, "the plan was not enough and JARVIS carried on"
    assert task.replans == 1
    assert task.criteria and task.criteria[0].satisfied
    assert "exited 0" in task.criteria[0].evidence, "settled by the subprocess's own code"
    assert task.status is TaskStatus.COMPLETE
    assert result.outcome is TurnOutcome.SUCCESS

    progress = surf.of_type(TaskCriterionProgress)
    assert progress and progress[0].continuing is True
    assert progress[-1].remaining == 0


async def test_the_criterion_is_settled_by_pytest_not_by_anyone_saying_so(
    sandbox: tuple[Settings, Path],
) -> None:
    """The same run, with the fix deliberately wrong. Everything else is identical --
    the model still announces success, the plan still completes -- and the task must not."""
    settings, project = sandbox
    # The edit lands, and is still wrong: a - b becomes a * b. Everything else about the
    # run is identical, including the model announcing success at the end.
    llm = CodingLLM(project, old_text="return a - b", new_text="return a * b")

    app, _ = jarvis(settings, llm, answers=[True] * 8)
    try:
        result = await app.agent.run(REQUEST, "s1")
        task = app.tasks.history[-1] if app.tasks.history else None
    finally:
        app.close()

    assert "a * b" in (project / "calc.py").read_text(encoding="utf-8"), (
        "the edit really happened -- it simply was not a fix"
    )
    assert task is not None
    assert not task.criteria[0].satisfied, "pytest disagreed, so the criterion is unmet"
    assert task.status is not TaskStatus.COMPLETE
    assert result.outcome is TurnOutcome.INCONCLUSIVE


async def test_a_prose_continuation_is_repaired_and_the_task_still_finishes(
    sandbox: tuple[Settings, Path],
) -> None:
    """9E.1 end to end: the model answers the first continuation request in English, the
    bounded repair follows, and the real project still gets fixed."""
    settings, project = sandbox
    llm = CodingLLM(project, prose_first=True)
    app, _ = jarvis(settings, llm, answers=[True] * 8)
    try:
        result = await app.agent.run(REQUEST, "s1")
        task = app.tasks.history[-1] if app.tasks.history else None
    finally:
        app.close()

    assert llm.continuations >= 2, "the prose answer cost a repair request"
    assert "return a + b" in (project / "calc.py").read_text(encoding="utf-8")
    assert task is not None and task.criteria[0].satisfied
    assert task.status is TaskStatus.COMPLETE
    assert result.outcome is TurnOutcome.SUCCESS


async def test_the_sandbox_really_is_the_only_place_jarvis_can_write(
    sandbox: tuple[Settings, Path],
) -> None:
    """The safety model, asserted rather than assumed. An edit aimed at the real source
    tree is refused by the filesystem sandbox, not by anything in this test."""
    settings, project = sandbox
    from jarvis.tools.base import ToolCall, ToolContext

    outside = Path.cwd() / "jarvis" / "core" / "tasks" / "runner.py"
    llm = CodingLLM(project)
    app, _ = jarvis(settings, llm, answers=[True] * 4)
    try:
        before = outside.read_text(encoding="utf-8") if outside.exists() else None
        result = await app.executor.execute(
            ToolCall(id="x", name="edit_file",
                     arguments={"path": str(outside), "content": "# owned\n"}),
            ToolContext(session_id="s", settings=settings),
        )
    finally:
        app.close()

    assert not result.ok, "writing outside the sandbox must be refused"
    if before is not None:
        assert outside.read_text(encoding="utf-8") == before, "the real source is untouched"


async def test_a_denied_edit_stops_the_task_rather_than_being_worked_around(
    sandbox: tuple[Settings, Path],
) -> None:
    """9E.16. The user declines the fix; JARVIS does not find another way to the same
    criterion, and the real file is left alone."""
    settings, project = sandbox
    from jarvis.core.permissions.risk import RiskLevel

    # A RiskLevel, not a string: production loads overrides through pydantic,
    # which coerces them; assigning to the instance here does not.
    settings.permissions.overrides = {"edit_file": RiskLevel.CONFIRM}
    llm = CodingLLM(project)
    #  is LOW and never asks, so the first approval request *is* the
    # edit -- and it is declined.
    app, _ = jarvis(settings, llm, answers=[False] * 4)
    try:
        result = await app.agent.run(REQUEST, "s1")
        task = app.tasks.history[-1] if app.tasks.history else None
    finally:
        app.close()

    assert "return a - b" in (project / "calc.py").read_text(encoding="utf-8"), (
        "the declined edit never happened"
    )
    assert task is not None
    assert not task.criteria[0].satisfied
    assert task.status is not TaskStatus.COMPLETE
    assert result.outcome is not TurnOutcome.SUCCESS

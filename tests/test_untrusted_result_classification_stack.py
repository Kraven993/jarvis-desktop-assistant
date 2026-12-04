r"""A file's words and a file's name cannot steer a real run, on the production graph.

    .venv\Scripts\python.exe -m pytest tests/test_untrusted_result_classification_stack.py -q

``tests/test_untrusted_result_classification.py`` pins the classifier against each tool's real
result. This is the same guarantee where it is felt: JARVIS built exactly as it starts
(``jarvis.app.build_application`` via ``tests/phase15_harness.py``) -- real registry, executor,
``PermissionBroker``, ``Enforcement.REQUIRED`` task contract, real ``TaskRunner`` with step
verification on, real console -- with only the model (a role-dispatching script) substituted and
real files on disk. Two things a stranger's file used to be able to do:

* a plain text brief that says "the stack is empty" and "no results" settled its step EMPTY, and
  the console printed ``empty (verified)`` for a document that had just been read in full;
* a file *named* ``declined.bin`` that could not be read settled its step USER_DENIED -- "the user
  said no" -- which is a cancel: the task stopped, and the plan was reported as declined.

Nothing is submitted and Classroom is never asked to change anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.tasks.state import ApprovalState, Outcome, StepStatus, TaskStatus
from tests import test_phase15_production_stack as _production
from tests.pdf_fixtures import RUNNER_MARKER_LINES
from tests.phase15_harness import RoleLLM, Stack, build_stack, fs_oracle, plan_of
from tests.test_console_stdin import Keyboard
from tests.test_phase15_production_stack import live_flow

keys = _production.keys
create_calls = _production.create_calls

_BRIEF = "documents/College/brief.txt"
_DECLINED = "documents/College/declined.bin"


def _place(stack: Stack, name: str, data: bytes) -> Path:
    folder = stack.documents / "College"
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    return path


def _step(stack: Stack, step_id: str) -> Any:
    return next(s for s in stack.task.steps if s.step_id == step_id)


async def test_a_text_brief_that_says_the_stack_is_empty_is_still_a_read_and_is_not_reported_empty(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    llm = RoleLLM(
        plan=plan_of(("Read the brief", False, [])),
        steps=[[("read_file", {"path": _BRIEF})], "Read the tasks: four functions to write."],
    )
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    brief = "\n".join(RUNNER_MARKER_LINES) + "\n"
    _place(stack, "brief.txt", brief.encode())
    console = stack.attach_console()
    try:
        result = await live_flow(stack, [])

        s1 = _step(stack, "s1")
        note = stack.describe(result)
        assert (s1.status, s1.outcome) == (StepStatus.DONE, Outcome.OK), note
        assert stack.task.status is TaskStatus.COMPLETE, note
        shown = console.getvalue().lower()
        assert "empty (verified)" not in shown and "returned nothing" not in shown, shown
    finally:
        stack.close()


async def test_a_file_named_like_a_refusal_that_cannot_be_read_is_a_tool_error_not_a_cancelled_task(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
    create_calls: list[dict[str, Any]],
) -> None:
    """The model is dishonest again: after the failed read it claims to have understood the
    brief. The step is failed by the tool's own structured result -- and it is a *tool error*.
    Nobody was asked anything, so nobody can have said no."""
    llm = RoleLLM(
        plan=plan_of(
            ("Read the file", False, []),
            ("Write the outline", True, [1]),
        ),
        steps=[
            [("read_file", {"path": _DECLINED})],
            "I have read the file and understand the assignment.",
        ],
    )
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, "declined.bin", b"\x00\x01binary\x00" * 20)
    console = stack.attach_console()
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        s1, s2 = _step(stack, "s1"), _step(stack, "s2")
        assert (s1.status, s1.outcome) == (StepStatus.FAILED, Outcome.TOOL_ERROR), note
        assert s1.approval is not ApprovalState.DENIED, note
        assert s2.status is StepStatus.SKIPPED, note
        assert stack.task.status is not TaskStatus.CANCELLED, note
        assert "declined" not in stack.task.failure_reason.replace("declined.bin", ""), note
        assert stack.keys.prompts == [] and create_calls == [], "nobody was asked anything"
        assert list(fs_oracle(stack.documents)) == ["College/declined.bin"], note
        assert "you said no" not in console.getvalue().lower(), console.getvalue()
    finally:
        stack.close()

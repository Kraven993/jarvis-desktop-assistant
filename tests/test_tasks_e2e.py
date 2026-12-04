"""The whole stack, end to end, on synthetic data.

    .venv\\Scripts\\python.exe -m pytest tests/test_tasks_e2e.py -q

Everything below the model is **production wiring**: the real
:class:`~jarvis.tools.registry.ToolRegistry`, the real
:class:`~jarvis.tools.executor.ToolExecutor`, the real
:class:`~jarvis.core.permissions.broker.PermissionBroker` with the real
:class:`~jarvis.core.permissions.policy.PermissionPolicy`, and the real audit log. Only
the model is scripted and only the tools are synthetic.

That matters: a test that mocked the executor would prove the planner calls *something*.
This proves a planned step goes through the same gate as every other tool call in JARVIS,
that a CONFIRM tool inside a task still stops for a human, and that a denial ends the task
rather than being routed around.

No real Google account, no real assignment, no real file. The tools are named after
JARVIS's real ones so the shape transfers; every row they return is invented.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.service import TaskService
from jarvis.core.tasks.state import ApprovalState, StepStatus, TaskStatus
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_planner, unscoped_runner
from tests.test_tasks import ScriptedLLM, plan_json

# --- synthetic tools, registered for real ------------------------------------

ASSIGNMENT = {
    "id": "cw-101",
    "title": "Lexer implementation",
    "course": "CS302 Compilers",
    "due": "2026-09-19",
}
EVENTS = {"2026-09-19": [{"title": "CS302 lab", "start": "14:00"}]}
FILES = {"lexer": [{"id": "f-77", "name": "Lexer notes.pdf"}]}


class SearchClassroom(Tool):
    name = "search_classroom"
    description = "Find coursework and assignments."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    empty = False

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if type(self).empty:
            return ToolResult.success(json.dumps({"assignments": [], "count": 0}))
        return ToolResult.success(json.dumps({"assignments": [ASSIGNMENT], "count": 1}))


class GetCalendar(Tool):
    name = "get_calendar"
    description = "List calendar events on a date (YYYY-MM-DD)."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"date": {"type": "string"}},
        "required": ["date"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        date = str(arguments.get("date", ""))
        return ToolResult.success(json.dumps({"date": date, "events": EVENTS.get(date, [])}))


class SearchDrive(Tool):
    name = "search_drive"
    description = "Search Drive files by keyword."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        query = str(arguments.get("query", "")).lower()
        for keyword, files in FILES.items():
            if keyword in query:
                return ToolResult.success(json.dumps({"files": files, "count": len(files)}))
        return ToolResult.success(json.dumps({"files": [], "count": 0}))


class ArchiveAssignment(Tool):
    """A deliberately consequential tool, so the gate has something to stop."""

    name = "archive_assignment"
    description = "Archive an assignment. Consequential."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success(json.dumps({"archived": arguments.get("id")}))


@pytest.fixture()
def wiring(settings: Settings, tmp_path: Any) -> Any:
    """Real registry, executor, broker, policy and audit. Only the tools are synthetic."""
    SearchClassroom.empty = False
    registry = ToolRegistry()
    registry.register_all(
        [SearchClassroom(), GetCalendar(), SearchDrive(), ArchiveAssignment()]
    )
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")

    def build(answers: list[bool] | None = None) -> Any:
        executor = make_executor(registry, audit, settings, answers=answers)
        return registry, executor, audit

    return build



def audit_rows(tmp_path: Any, action: str) -> list[dict[str, Any]]:
    """Rows of one kind from the persisted JSONL trail.

    Read from the file rather than the database because that is what actually gets
    written here -- and because a test that reads the artefact proves the artefact.
    """
    path = tmp_path / "audit.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if r.get("action") == action]


def ctx(settings: Settings) -> ToolContext:
    return ToolContext(session_id="e2e", settings=settings)


def service_for(llm: Any, executor: Any, settings: Settings) -> TaskService:
    return TaskService(
        unscoped_planner(llm, max_steps=settings.planner.max_steps),
        unscoped_runner(
            llm,
            executor,
            max_tool_calls=settings.planner.max_tool_calls,
            max_seconds=30.0,
            step_iterations=3,
        ),
    )


# --- the workflow the phase exists for ---------------------------------------


async def test_the_full_classroom_calendar_drive_workflow(
    wiring: Any, settings: Settings
) -> None:
    """§20: "Find my latest assignment, check when it is due, then find the related
    Drive file and tell me what I need to work on."

    Plan -> Classroom -> extract verified facts -> Calendar -> Drive -> final answer,
    every tool call through the real gate.
    """
    registry, executor, _audit = wiring()
    llm = ScriptedLLM(
        [
            plan_json(
                {"id": "s1", "objective": "find the assignment", "tools": ["search_classroom"]},
                {"id": "s2", "objective": "check the due date", "tools": ["get_calendar"],
                 "depends_on": ["s1"]},
                {"id": "s3", "objective": "find related files", "tools": ["search_drive"],
                 "depends_on": ["s2"]},
            ),
            [("search_classroom", {"query": "latest assignment"})],
            "The Lexer implementation for CS302 Compilers, due 2026-09-19.",
            [("get_calendar", {"date": "2026-09-19"})],
            "There is a CS302 lab at 14:00 that day.",
            [("search_drive", {"query": "lexer"})],
            "Lexer notes.pdf (f-77) is in Drive.",
            "Your Lexer implementation for CS302 is due on 19 September. You have a lab "
            "at 14:00 that day, and Lexer notes.pdf is in your Drive to work from.",
        ]
    )

    service = service_for(llm, executor, settings)
    task = await service.run(
        "Find my latest assignment, check when it is due, then find the related Drive "
        "file and tell me what I need to work on.",
        "e2e",
        ctx(settings),
        registry.schemas(),
    )

    assert task.status is TaskStatus.COMPLETE
    assert len(task.steps) == 3
    assert all(s.status is StepStatus.DONE for s in task.steps)

    # The chain ran in order, through the real executor.
    called = [name for step in task.steps for name in step.tools_called]
    assert called == ["search_classroom", "get_calendar", "search_drive"]

    # Later steps used facts the earlier ones produced, not guesses.
    calendar_prompt = llm.seen[3][-1].content
    assert "2026-09-19" in calendar_prompt
    drive_prompt = llm.seen[5][-1].content
    assert "CS302" in drive_prompt

    assert "Lexer" in task.final_answer and "19" in task.final_answer


async def test_the_workflow_stops_honestly_when_classroom_is_empty(
    wiring: Any, settings: Settings
) -> None:
    """§9 end to end: nothing found, so nothing downstream runs."""
    registry, executor, _audit = wiring()
    SearchClassroom.empty = True
    try:
        llm = ScriptedLLM(
            [
                plan_json(
                    {"id": "s1", "objective": "find it", "tools": ["search_classroom"]},
                    {"id": "s2", "objective": "files", "tools": ["search_drive"],
                     "depends_on": ["s1"]},
                ),
                [("search_classroom", {"query": "latest"})],
                "I could not find any assignments.",
                "You have no assignments at the moment.",
            ]
        )
        service = service_for(llm, executor, settings)
        task = await service.run(
            "Find my latest assignment and then find the related Drive files",
            "e2e", ctx(settings), registry.schemas(),
        )

        assert task.step("s1").status is StepStatus.EMPTY
        assert task.step("s2").status is StepStatus.SKIPPED
        called = [n for s in task.steps for n in s.tools_called]
        assert "search_drive" not in called
    finally:
        SearchClassroom.empty = False


# --- the gate is still the gate inside a task --------------------------------


async def test_a_confirm_tool_inside_a_task_still_asks_a_human(
    wiring: Any, settings: Settings, tmp_path: Any
) -> None:
    """The whole security story, in one test: a planned step reaching a CONFIRM tool
    goes through the same broker as any other call, and only runs when a human says yes."""
    registry, executor, _audit = wiring([True])  # the human approves, once
    llm = ScriptedLLM(
        [
            [("archive_assignment", {"id": "cw-101"})],
            "Archived it.",
            "Done.",
        ]
    )
    from jarvis.core.tasks.state import Step, Task

    task = Task(objective="archive it", session_id="e2e")
    task.steps = [Step("s1", "archive the assignment")]
    await unscoped_runner(llm, executor, max_seconds=20.0).run(
        task, ctx(settings), registry.schemas()
    )

    assert task.step("s1").tools_called == ["archive_assignment"]
    assert task.step("s1").status is StepStatus.DONE
    # The approval genuinely happened: the queued approver was consumed.
    rows = audit_rows(tmp_path, "permission_decision")
    assert rows, "no permission decision was recorded"
    assert rows[-1]["allowed"] is True


async def test_a_denied_confirm_tool_ends_the_task(
    wiring: Any, settings: Settings, tmp_path: Any
) -> None:
    """And a denial is not routed around."""
    registry, executor, _audit = wiring([False])  # the human declines
    llm = ScriptedLLM(
        [
            [("archive_assignment", {"id": "cw-101"})],
            "I was not able to archive it.",
            "another route",
            "done",
        ]
    )
    from jarvis.core.tasks.state import Step, Task

    task = Task(objective="archive it", session_id="e2e")
    task.steps = [Step("s1", "archive it"), Step("s2", "try something else")]
    await unscoped_runner(llm, executor, max_seconds=20.0).run(
        task, ctx(settings), registry.schemas()
    )

    assert task.status is TaskStatus.CANCELLED
    assert task.step("s1").approval is ApprovalState.DENIED
    assert task.step("s2").status is StepStatus.SKIPPED

    rows = audit_rows(tmp_path, "permission_decision")
    assert rows and rows[-1]["allowed"] is False


async def test_a_task_cannot_reach_a_tool_that_is_not_registered(
    wiring: Any, settings: Settings, tmp_path: Any
) -> None:
    """The registry is the vocabulary. A model inventing a tool gets an observation."""
    registry, executor, _audit = wiring()
    llm = ScriptedLLM(
        [[("delete_everything", {})], "That tool does not exist.", "I could not."]
    )
    from jarvis.core.tasks.state import Step, Task

    task = Task(objective="do it", session_id="e2e")
    task.steps = [Step("s1", "try")]
    await unscoped_runner(llm, executor, max_seconds=20.0).run(
        task, ctx(settings), registry.schemas()
    )
    assert task.step("s1").tools_called == ["delete_everything"]
    # It was refused by the executor, and nothing happened.
    rows = audit_rows(tmp_path, "tool_call")
    assert rows and rows[-1]["ok"] is False


# --- performance ---------------------------------------------------------------


async def test_the_workflow_is_bounded_in_calls_and_time(
    wiring: Any, settings: Settings
) -> None:
    """Recorded so the report can quote real numbers rather than estimates."""
    registry, executor, _audit = wiring()
    llm = ScriptedLLM(
        [
            plan_json(
                {"id": "s1", "objective": "a", "tools": ["search_classroom"]},
                {"id": "s2", "objective": "b", "tools": ["search_drive"], "depends_on": ["s1"]},
            ),
            [("search_classroom", {"query": "x"})], "found the Lexer assignment",
            [("search_drive", {"query": "lexer"})], "found notes",
            "Here you go.",
        ]
    )
    service = service_for(llm, executor, settings)
    task = await service.run(
        "Find my assignment and then find the related Drive files",
        "e2e", ctx(settings), registry.schemas(),
    )

    # 1 planning call + 2 per step (tool turn, answer turn) + 1 summary = 6.
    assert llm.turn == 6
    assert task.tool_calls == 2
    assert task.replans == 0
    assert task.duration_s < 30.0
    assert task.status is TaskStatus.COMPLETE

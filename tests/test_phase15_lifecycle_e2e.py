r"""Phase 15: the real lifecycle, disambiguation through the first CONFIRM boundary.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_lifecycle_e2e.py -q

Answers the operating question directly: does the coordinator's pending-disambiguation
state actually survive a turn boundary in the *real* stack -- the same `AgentLoop`
instance, calling `decide_route()` fresh each turn, the same `AssignmentCoordinator`
instance held across both calls -- exactly the shape `jarvis chat`'s own per-line loop
produces? Every earlier test of `_PendingResolution` called `coordinator.handle()`
directly; this file is the one that goes through `AgentLoop.run()` twice, on one
instance, the way the real CLI does.

RETRIEVE (fake Classroom, deterministic) -> UNDERSTAND (one scripted model call) ->
PLAN (Phase 13's `propose_plan`, scripted) -> EXECUTE (Phase 14's bridge, real
`TaskRunner`) -> the first real `create_file` call reaching the real `PermissionBroker`.
Real registry, executor, broker, policy, audit, filesystem sandbox. Only the model is
scripted and only Classroom is a fake. Nothing is submitted -- there is no code that
could be, and Classroom is never asked to mutate anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.context import ContextBuilder
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.assignments.coordinator import AssignmentCoordinator
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.service import TaskService
from jarvis.memory.working import WorkingMemory
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_planner, unscoped_runner
from tests.test_assignments_e2e import sandbox_settings, space  # noqa: F401 - fixtures
from tests.test_assignments_pending_resolution import FakeClassroom
from tests.test_tasks import ScriptedLLM

UNDERSTOOD = json.dumps(
    {
        "objective": "Explain the Transformer architecture and related LLM concepts",
        "deliverables": ["a written explanation"],
        "explicit_requirements": ["explain the Transformer architecture"],
        "constraints": [],
        "rubric": [],
        "required_format": "",
        "language": "",
        "questions": [],
        "resources": [],
        "ambiguities": [],
        "missing_info": [],
    }
)

PLAN = json.dumps(
    {
        "steps": [
            {
                "objective": "Write a short answers file explaining the topic",
                "expected_output": "answers.md",
                "is_action": True,
                "requirement": "explain the Transformer architecture",
                "depends_on": [],
            }
        ],
        "notes": "",
    }
)


def _build_agent(
    sandbox_settings: Settings,  # noqa: F811
    tmp_path: Path, llm: ScriptedLLM, answers: list[bool],
) -> AgentLoop:
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    executor = make_executor(registry, audit, sandbox_settings, answers=answers)
    tasks = TaskService(
        unscoped_planner(llm, max_steps=3),
        unscoped_runner(llm, executor, max_seconds=20.0, verify_steps=False),
    )
    coordinator = AssignmentCoordinator(FakeClassroom(), llm)  # type: ignore[arg-type]
    return AgentLoop(
        llm=llm,
        registry=registry,
        executor=executor,
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=sandbox_settings,
        tasks=tasks,
        assignments=coordinator,
    )


async def test_pending_resolution_survives_a_real_agent_loop_turn_boundary(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    """Phase A: the exact real-stack reproduction. Two calls to `agent.run()` on one
    `AgentLoop` instance, one session id -- the same shape `jarvis chat`'s per-line
    loop produces. No model call is needed for either turn: resolution is pure Python."""
    llm = ScriptedLLM([])  # would raise if either turn touched the model
    agent = _build_agent(sandbox_settings, tmp_path, llm, answers=[True])

    turn1 = await agent.run("execute the plan for my GenAI and LLM assignment", "sess-1")
    assert "Which did you mean?" in turn1.text
    assert "ASSIGNMENT 2" in turn1.text and "Assignment 1" in turn1.text

    coordinator = agent._assignments
    pending = coordinator._pending_resolution
    assert pending is not None, "the ambiguity must have registered a pending resolution"
    assert pending.session_id == "sess-1"
    assert pending.wants_plan is True
    assert len(pending.candidates) == 2

    turn2 = await agent.run("assignment 2", "sess-1")
    # Resolved deterministically (title-number match) -- not re-asked, not routed to
    # the generic tool loop, and the pending state is now cleared.
    assert "Which did you mean?" not in turn2.text
    assert coordinator._pending_resolution is None


async def test_full_pipeline_reaches_the_real_confirm_boundary_and_is_approved(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    """Phase C: disambiguation -> authoritative retrieval -> briefing -> WorkPlan ->
    TaskPlan -> TaskRunner -> the real PermissionBroker -> an approved local write."""
    answer_text = "# Answers\n\nSee below.\n"
    llm = ScriptedLLM(
        [
            UNDERSTOOD,
            PLAN,
            [("create_file", {"path": "coursework/answers.md", "content": answer_text})],
            "Wrote the answers.",
        ]
    )
    agent = _build_agent(sandbox_settings, tmp_path, llm, answers=[True])

    ambiguous = await agent.run("execute the plan for my GenAI and LLM assignment", "sess-2")
    assert "Which did you mean?" in ambiguous.text

    resolved = await agent.run("assignment 2", "sess-2")

    # Independent oracle: read the real filesystem directly, not the task's own prose.
    written = space / "answers.md"
    assert written.exists()
    assert "Answers" in written.read_text()
    assert "review" in resolved.text.lower()
    lowered = resolved.text.lower()
    assert "nothing was submitted" in lowered or "not submitted" in lowered


async def test_full_pipeline_honours_a_denied_confirmation(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    """The same pipeline, but the human says no at the real CONFIRM gate -- proving
    the boundary is real, not decorative, even after two full turns of disambiguation."""
    llm = ScriptedLLM(
        [
            UNDERSTOOD,
            PLAN,
            [("create_file", {"path": "coursework/answers.md", "content": "# Answers\n"})],
            "Tried to write the answers.",
        ]
    )
    agent = _build_agent(sandbox_settings, tmp_path, llm, answers=[False])

    await agent.run("execute the plan for my GenAI and LLM assignment", "sess-3")
    resolved = await agent.run("assignment 2", "sess-3")

    assert not (space / "answers.md").exists()
    task = getattr(resolved, "text", "")
    assert "completed the assignment" not in task.lower()


async def test_a_transient_classroom_error_degrades_honestly_not_falsely(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    """Phase D: a `ClassroomTransientError` raised from the board fetch (the same
    family the httplib2 fix now correctly classifies a DNS hiccup into) must not
    crash the turn, must not be silently swallowed, and must not be reported as
    though the assignment were resolved or the work were done."""
    from jarvis.google.classroom.errors import ClassroomTransientError
    from jarvis.google.classroom.service import AssignmentBoard

    class FlakyClassroom(FakeClassroom):
        async def assignment_board(self) -> AssignmentBoard:
            raise ClassroomTransientError("could not list courses: the network is unavailable.")

    llm = ScriptedLLM([])  # must never be reached
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    executor = make_executor(registry, audit, sandbox_settings, answers=[True])
    tasks = TaskService(
        unscoped_planner(llm, max_steps=3),
        unscoped_runner(llm, executor, max_seconds=20.0, verify_steps=False),
    )
    coordinator = AssignmentCoordinator(FlakyClassroom(), llm)  # type: ignore[arg-type]
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=executor,
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=sandbox_settings,
        tasks=tasks,
        assignments=coordinator,
    )

    result = await agent.run("execute the plan for my GenAI and LLM assignment", "sess-4")

    assert "network is unavailable" in result.text.lower()
    assert "completed" not in result.text.lower()
    assert not (space / "answers.md").exists()
    # No pending state was ever registered -- the failure happened before any
    # candidates were even fetched, so there is nothing to be stuck waiting on.
    assert coordinator._pending_resolution is None


@pytest.fixture(autouse=True)
def _model_proposed_plans(settings: Settings) -> None:
    """These tests script a model-proposed plan and every approval, so they run the "model"
    workflow (see `AssignmentSettings`); the default fixed workflow is
    tests/test_assignment_workflow.py."""
    settings.assignments.workflow = "model"
    settings.assignments.preapprove_new_files = False

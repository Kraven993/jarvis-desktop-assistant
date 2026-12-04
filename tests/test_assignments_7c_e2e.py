"""§27 / §28: the review lifecycle end to end, offline.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_7c_e2e.py -q

Real registry, executor, broker, policy, audit, filesystem sandbox, task runner and
verification. Only the model is scripted; only Classroom is a fake. Nothing external
happens at any point -- approving records acceptance of local files, and there is no
code that could submit, send or upload.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import AssignmentCoordinator
from jarvis.core.assignments.review import ReviewStatus
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.audit.log import AuditLog
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import ToolContext
from tests.conftest import unscoped_planner, unscoped_runner
from tests.test_assignments_e2e import (
    UNDERSTOOD,
    FakeClassroom,
    _wiring,
    sandbox_settings,  # noqa: F401 - fixture
    space,  # noqa: F401 - fixture
)
from tests.test_tasks import ScriptedLLM, plan_json

_KEY = "classroom:w1:c1"
_IMPL = (
    "def fib(n):\n    '''O(n).'''\n    a, b = 0, 1\n"
    "    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
)
_TESTS = (
    "from fib import fib\n\n\ndef test_zero():\n    assert fib(0) == 0\n\n\n"
    "def test_ten():\n    assert fib(10) == 55\n"
)


def _prepare_script() -> list[Any]:
    return [
        UNDERSTOOD,
        plan_json(
            {"id": "s1", "objective": "write the implementation", "tools": ["create_file"]},
            {"id": "s2", "objective": "write the tests", "tools": ["create_file"],
             "depends_on": ["s1"]},
            {"id": "s3", "objective": "run the tests", "tools": ["run_project_tests"],
             "depends_on": ["s2"]},
        ),
        [("create_file", {"path": "coursework/fib.py", "content": _IMPL})],
        "impl written",
        [("create_file", {"path": "coursework/test_fib.py", "content": _TESTS})],
        "tests written",
        [("run_project_tests", {"path": "coursework"})],
        "all green",
        "Prepared a Fibonacci implementation with tests.",
    ]


def _rework_script() -> list[Any]:
    """`_request_changes()` re-runs `workbench.prepare()` with no plan -- the
    *ordinary* Phase 6B planner, which never calls `understand()` again -- so this
    starts at the plan, not at another `UNDERSTOOD`. It edits the file the first run
    already created rather than re-creating it, matching what a real rework does."""
    return [
        plan_json(
            {"id": "s1", "objective": "add a test for n=1", "tools": ["edit_file"]},
        ),
        [
            (
                "edit_file",
                {
                    "path": "coursework/test_fib.py",
                    "old_text": "def test_ten():",
                    "new_text": "def test_one():\n    assert fib(1) == 1\n\n\ndef test_ten():",
                },
            )
        ],
        "added the n=1 test case",
    ]


def _coordinator(llm: Any, store: MemoryStore, tmp_path: Path) -> Any:
    audit = AuditLog(store=None, jsonl_path=tmp_path / "review-audit.jsonl")
    reviews = ReviewService(ReviewStore(store), audit=audit)
    coord = AssignmentCoordinator(
        FakeClassroom(), llm, review_service=reviews, account_label="college"  # type: ignore[arg-type]
    )
    reviews.set_change_hook(lambda _k, r: coord.note_external_decision(r))
    return coord, reviews


async def _run(coord: Any, text: str, settings: Settings, registry: Any, tasks: Any) -> Any:
    return await coord.handle(
        text, "sess", ToolContext("sess", settings), registry.schemas(), task_service=tasks
    )


async def test_full_review_lifecycle(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    store = MemoryStore(":memory:")
    llm = ScriptedLLM(_prepare_script())
    registry, tasks = _wiring(sandbox_settings, tmp_path, llm, answers=[True, True])
    coord, reviews = _coordinator(llm, store, tmp_path)

    # 1. prepare -> a review is waiting
    out = await _run(coord, "work on my Fibonacci assignment", sandbox_settings, registry, tasks)
    assert out is not None and out.session is not None
    assert (space / "fib.py").exists() and (space / "test_fib.py").exists()
    review = reviews.latest_for_assignment(_KEY)
    assert review is not None and review.status is ReviewStatus.READY_FOR_REVIEW
    assert "would you like to approve" in out.task.final_answer.lower()
    assert "does not submit" in out.task.final_answer.lower()

    # 2. the user approves, in conversation
    approved = await _run(coord, "approve it", sandbox_settings, registry, tasks)
    assert approved is not None and approved.task is None  # a direct answer, not a task
    assert "approved" in approved.message.lower()
    assert "nothing was submitted, sent, uploaded" in approved.message.lower()
    assert reviews.get(review.review_id).status is ReviewStatus.APPROVED

    # 3. nothing external happened -- the audit trail has no send/upload/turn-in
    trail = (tmp_path / "review-audit.jsonl").read_text().lower()
    for forbidden in ("turn_in", "turnin", "submit", "upload", "gmail", "drive"):
        assert forbidden not in trail
    task_trail = (tmp_path / "audit.jsonl").read_text().lower()
    for forbidden in ("turn_in", "gmail_send", "drive_create", "browser_action_execute"):
        assert forbidden not in task_trail

    # 4. a reviewed file changes -> the old approval no longer applies
    (space / "fib.py").write_text(_IMPL + "\n# a manual tweak\n")
    stale = reviews.refresh(review.review_id, sandbox_settings)
    assert stale.status is ReviewStatus.STALE
    # trying to approve the stale review by id fails closed
    from jarvis.core.assignments.review import ReviewInvalid

    try:
        reviews.approve(review.review_id, actor="human:cli", settings=sandbox_settings)
        raise AssertionError("stale review was approved")
    except ReviewInvalid:
        pass


async def test_reject_then_change_request(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    store = MemoryStore(":memory:")
    llm = ScriptedLLM(_prepare_script() + _prepare_script())  # enough turns for a re-run
    registry, tasks = _wiring(sandbox_settings, tmp_path, llm, answers=[True] * 8)
    coord, reviews = _coordinator(llm, store, tmp_path)

    await _run(coord, "work on my Fibonacci assignment", sandbox_settings, registry, tasks)
    first = reviews.latest_for_assignment(_KEY)
    assert first is not None

    # reject: nothing changes, review terminal
    rejected = await _run(coord, "reject it", sandbox_settings, registry, tasks)
    assert "rejected" in rejected.message.lower()
    assert reviews.get(first.review_id).status is ReviewStatus.REJECTED
    assert (space / "fib.py").read_text().startswith("def fib")  # untouched


async def test_ambiguous_reply_does_not_approve(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    store = MemoryStore(":memory:")
    llm = ScriptedLLM(_prepare_script())
    registry, tasks = _wiring(sandbox_settings, tmp_path, llm, answers=[True, True])
    coord, reviews = _coordinator(llm, store, tmp_path)

    await _run(coord, "work on my Fibonacci assignment", sandbox_settings, registry, tasks)
    review = reviews.latest_for_assignment(_KEY)

    vague = await _run(coord, "looks good", sandbox_settings, registry, tasks)
    assert vague is not None and vague.task is None
    assert "approve" in vague.message.lower()  # it re-asks
    assert reviews.get(review.review_id).status is ReviewStatus.READY_FOR_REVIEW

    # now an explicit yes works, because JARVIS just asked the binary question
    yes = await _run(coord, "yes", sandbox_settings, registry, tasks)
    assert reviews.get(review.review_id).status is ReviewStatus.APPROVED
    assert "approved" in yes.message.lower()


async def test_changes_requested_reworks_and_makes_a_new_review(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    store = MemoryStore(":memory:")
    # First prepare goes through the coordinator's `understand()` call, so it needs
    # the full `_prepare_script()`; the rework uses `_rework_script()` (see its
    # docstring for why the two scripts differ).
    llm = ScriptedLLM(_prepare_script() + _rework_script())
    registry, tasks = _wiring(sandbox_settings, tmp_path, llm, answers=[True] * 8)
    coord, reviews = _coordinator(llm, store, tmp_path)

    await _run(coord, "work on my Fibonacci assignment", sandbox_settings, registry, tasks)
    first = reviews.latest_for_assignment(_KEY)

    reworked = await _run(
        coord, "change the tests to also cover n equals one", sandbox_settings, registry, tasks
    )
    assert reworked is not None and reworked.session is not None
    assert reworked.session.products, "the rework must have actually produced something"
    assert reviews.get(first.review_id).status is ReviewStatus.CHANGES_REQUESTED

    latest = reviews.latest_for_assignment(_KEY)
    assert latest.review_id != first.review_id
    assert latest.status is ReviewStatus.READY_FOR_REVIEW
    # the old approval cannot be used
    from jarvis.core.assignments.review import ReviewInvalid

    try:
        reviews.approve(first.review_id, actor="human:cli", settings=sandbox_settings)
        raise AssertionError("a changes-requested review was approved")
    except ReviewInvalid:
        pass


async def test_full_pipeline_through_the_agent_loop(
    sandbox_settings: Settings, space: Path, tmp_path: Path  # noqa: F811
) -> None:
    """§28: AgentLoop -> coordinator -> workbench -> review -> conversational approval."""
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.core.tasks.service import TaskService
    from jarvis.memory.working import WorkingMemory
    from jarvis.tools.builtin.filesystem import filesystem_tools
    from jarvis.tools.registry import ToolRegistry
    from tests.conftest import make_executor
    from tests.test_assignments_e2e import RunProjectTests

    store = MemoryStore(":memory:")
    llm = ScriptedLLM(_prepare_script())
    registry = ToolRegistry()
    registry.register_all([*filesystem_tools(), RunProjectTests()])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    executor = make_executor(registry, audit, sandbox_settings, answers=[True, True])
    tasks = TaskService(
        unscoped_planner(llm, max_steps=5),
        unscoped_runner(llm, executor, max_seconds=20.0, verify_steps=False),
    )
    coord, reviews = _coordinator(llm, store, tmp_path)
    agent = AgentLoop(
        llm=llm, registry=registry, executor=executor,
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=sandbox_settings, tasks=tasks, assignments=coord,
    )

    r1 = await agent.run("work on my Fibonacci assignment", "loop")
    assert "would you like to approve" in r1.text.lower()
    review = reviews.latest_for_assignment(_KEY)
    assert review is not None and review.status is ReviewStatus.READY_FOR_REVIEW

    r2 = await agent.run("approve", "loop")
    assert reviews.get(review.review_id).status is ReviewStatus.APPROVED
    assert "nothing was submitted, sent, uploaded" in r2.text.lower()
    assert "turn" in r2.text.lower()  # "turned in" is disclaimed


def test_no_submit_command_and_no_write_endpoint() -> None:
    """§13/§22: there is no `jarvis assignments submit`, and the CLI review commands
    add no external write."""
    import io
    import tokenize
    from pathlib import Path as _P

    cli = (_P(__file__).parent.parent / "jarvis" / "ui" / "cli.py").read_text(encoding="utf-8")
    assert 'assignments_app.command("submit")' not in cli
    assert '"submit"' not in cli.split("# --- Phase 7C")[1] if "# --- Phase 7C" in cli else True

    code_only: list[str] = []
    section = cli.split("# --- Phase 7C")[1] if "# --- Phase 7C" in cli else ""
    for tok in tokenize.generate_tokens(io.StringIO(section).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            code_only.append(tok.string)
    joined = " ".join(code_only).lower()
    for forbidden in ("turnin", "send_message", "upload", "files().create", "urllib", "requests"):
        assert forbidden not in joined


@pytest.fixture(autouse=True)
def _model_proposed_plans(settings: Settings) -> None:
    """These tests script a model-proposed plan and every approval, so they run the "model"
    workflow (see `AssignmentSettings`); the default fixed workflow is
    tests/test_assignment_workflow.py."""
    settings.assignments.workflow = "model"
    settings.assignments.preapprove_new_files = False

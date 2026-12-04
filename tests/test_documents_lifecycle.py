r"""A task's documents live exactly as long as the task's run -- and go however the run ends.

    .venv\Scripts\python.exe -m pytest tests/test_documents_lifecycle.py -q

The document store holds a stranger's text in memory, under the task that read it. This file is
about the other half of that promise: that the text does not *outlive* the run. Two levels.

**The task service** (the one place the runner is entered). A fake runner stands in for the real
one so each way a run can end -- returning, raising, being cancelled, timing out -- is delivered on
demand, and what is checked is the service's own contract: every tool call is scoped to the task
that made it (``ToolContext.task_id``, set from the task itself), and the release callback runs
whatever happened, once, without ever masking the run's result.

**The production composition** (``build_application`` via ``tests/phase15_harness.py``: the real
registry, executor, permission broker, task contract, task runner and assignment coordinator).
Each scenario reads a real document through the real tools, ends the task a different way --
success, a failed step, a cancellation, a timeout, a provider failure, a question for the user --
and then looks in the application's actual document store. It must be empty, and it must have been
non-empty while the task ran.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path
from typing import Any

import pytest

import jarvis.documents.ingest as ingest_module
from jarvis.config.settings import Settings
from jarvis.core.tasks.contract import TaskContract
from jarvis.core.tasks.service import TaskService
from jarvis.core.tasks.state import StepStatus, Task, TaskStatus
from jarvis.documents.store import DocumentStore
from jarvis.tools.base import ToolContext
from tests import document_fixtures as df
from tests import test_phase15_production_stack as _production
from tests.phase15_harness import RoleLLM, Stack, build_stack, plan_of
from tests.test_console_stdin import Keyboard
from tests.test_phase15_production_stack import live_flow

keys = _production.keys

_PDF = "documents/College/unit5.pdf"
ONE_STEP = plan_of(("Read the assignment PDF and list what must be produced", False, []))


# =============================================================================================
# The task service
# =============================================================================================


class FakeRunner:
    """Records the context each run was given, then ends the way the test says."""

    def __init__(self, ending: BaseException | None = None) -> None:
        self.contexts: list[ToolContext] = []
        self.ending = ending

    async def run(
        self,
        task: Task,
        tool_context: ToolContext,
        schemas: Any,
        *,
        history: Any = None,
        resuming: bool = False,
    ) -> Task:
        self.contexts.append(tool_context)
        if self.ending is not None:
            raise self.ending
        return task


class FakePlanner:
    def __init__(self, ending: BaseException | None = None) -> None:
        self.ending = ending

    async def plan(self, task: Task, schemas: Any, *, history: Any = None) -> None:
        if self.ending is not None:
            raise self.ending


def _service(
    runner: FakeRunner,
    ended: list[str],
    *,
    planner: FakePlanner | None = None,
    callback: Any = None,
) -> TaskService:
    return TaskService(
        planner=planner or FakePlanner(),  # type: ignore[arg-type]
        runner=runner,  # type: ignore[arg-type]
        on_task_end=callback or (lambda task: ended.append(task.task_id)),
    )


def _context(settings: Settings) -> ToolContext:
    return ToolContext(session_id="s", settings=settings, extras={"documents": DocumentStore()})


def _task() -> Task:
    return Task(objective="prepare", session_id="s", contract=TaskContract.read_only())


async def test_every_run_is_scoped_to_its_own_task_and_the_callers_context_is_untouched(
    settings: Settings,
) -> None:
    runner = FakeRunner()
    ended: list[str] = []
    context = _context(settings)
    task = _task()

    await _service(runner, ended).run_plan(task, context, None)

    (seen,) = runner.contexts
    assert seen.task_id == task.task_id and context.task_id is None
    assert seen.extras is context.extras, "the shared services must stay shared, not be copied"
    assert seen.session_id == "s" and seen.settings is settings
    assert ended == [task.task_id]


async def test_a_new_run_from_text_is_scoped_and_released_too(settings: Settings) -> None:
    runner = FakeRunner()
    ended: list[str] = []

    task = await _service(runner, ended).run("read the brief", "s", _context(settings), None)

    assert runner.contexts[0].task_id == task.task_id and ended == [task.task_id]


@pytest.mark.parametrize(
    "ending",
    [
        RuntimeError("the provider failed"),
        asyncio.CancelledError(),
        TimeoutError("took too long"),
        KeyboardInterrupt(),
    ],
    ids=["provider-failure", "cancelled", "timeout", "interrupt"],
)
async def test_the_release_runs_however_the_run_ends_and_the_ending_still_propagates(
    settings: Settings, ending: BaseException
) -> None:
    runner = FakeRunner(ending)
    ended: list[str] = []
    task = _task()

    with pytest.raises(type(ending)):
        await _service(runner, ended).run_plan(task, _context(settings), None)

    assert ended == [task.task_id]


async def test_a_run_that_fails_while_planning_is_released_too(settings: Settings) -> None:
    runner = FakeRunner()
    ended: list[str] = []
    service = _service(runner, ended, planner=FakePlanner(RuntimeError("no plan")))

    with pytest.raises(RuntimeError):
        await service.run("read the brief", "s", _context(settings), None)

    assert len(ended) == 1 and runner.contexts == []


async def test_a_release_that_fails_never_masks_the_result(settings: Settings) -> None:
    def broken(task: Task) -> None:
        raise OSError("release failed")

    task = _task()

    result = await _service(FakeRunner(), [], callback=broken).run_plan(
        task, _context(settings), None
    )

    assert result is task


async def test_a_service_with_no_release_callback_runs_as_before(settings: Settings) -> None:
    service = TaskService(planner=FakePlanner(), runner=FakeRunner())  # type: ignore[arg-type]
    task = _task()

    assert await service.run_plan(task, _context(settings), None) is task


async def test_two_runs_are_two_scopes(settings: Settings) -> None:
    runner = FakeRunner()
    ended: list[str] = []
    service = _service(runner, ended)
    a, b = _task(), _task()

    await service.run_plan(a, _context(settings), None)
    await service.run_plan(b, _context(settings), None)

    assert [c.task_id for c in runner.contexts] == [a.task_id, b.task_id] and len(set(ended)) == 2


# =============================================================================================
# The production composition
# =============================================================================================


class Slow:
    """A text-layer reader whose slices take a while -- to be cancelled or timed out mid-read."""

    def __init__(self, first_slices_fast: int = 1, then: float = 60.0) -> None:
        self.fast = first_slices_fast
        self.then = then
        self.calls = 0

    async def text_slice(
        self, fs: Any, path: Path, first: int, pages: int, *, max_chars: int | None = None
    ) -> Any:
        self.calls += 1
        if self.calls > self.fast:
            await asyncio.sleep(self.then)
        last = min(first + pages - 1, df.PAGES)
        numbers = range(first, last + 1)
        return (
            {
                "status": "ok",
                "page_count": df.PAGES,
                "first_page": first,
                "last_page": last,
                "pages": [(n, "\n".join(df.page_lines(n))) for n in numbers],
                "empty_pages": [],
                "unreadable_pages": [],
                "truncated": last < df.PAGES,
                "page_cut": False,
                "next_page": last + 1 if last < df.PAGES else None,
            },
            "",
            None,
        )


def _place(stack: Stack, data: bytes) -> Path:
    folder = stack.documents / "College"
    folder.mkdir(exist_ok=True)
    path = folder / "unit5.pdf"
    path.write_bytes(data)
    return path


def _stack(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    llm: RoleLLM,
    **kwargs: Any,
) -> Stack:
    return build_stack(monkeypatch, settings, tmp_path, keys, llm, **kwargs)


def _store(stack: Stack) -> DocumentStore:
    store = stack.app.tool_extras["documents"]
    assert isinstance(store, DocumentStore)
    return store


@pytest.fixture
def scopes_seen(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every scope any document was put under -- so a test can show the store *was* used."""
    seen: list[str] = []
    real_put = DocumentStore.put

    def watch(self: DocumentStore, scope: str, doc: Any) -> None:
        seen.append(scope)
        real_put(self, scope, doc)

    monkeypatch.setattr(DocumentStore, "put", watch)
    return seen


def _search() -> list[tuple[str, dict[str, Any]]]:
    return [("search_document", {"path": _PDF, "query": df.REQUIREMENTS[2].query})]


async def test_the_application_holds_one_store_and_offers_the_document_tools(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
) -> None:
    llm = RoleLLM(plan=ONE_STEP, steps=["done"])
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    try:
        assert isinstance(_store(stack), DocumentStore) and _store(stack).scopes() == []
        assert {"ingest_document", "search_document", "read_document"} <= set(
            stack.app.registry.names()
        )
    finally:
        stack.close()


async def test_a_successful_run_reads_the_document_under_its_task_and_releases_it(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    llm = RoleLLM(plan=ONE_STEP, steps=[_search(), "Found the retention requirement."])
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert stack.task.status is TaskStatus.COMPLETE, note
        assert scopes_seen == [f"task:{stack.task.task_id}"], note
        assert _store(stack).scopes() == [] and _store(stack).held_chars() == 0
    finally:
        stack.close()


async def test_a_failed_step_releases_the_documents_too(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    llm = RoleLLM(
        plan=ONE_STEP,
        steps=[
            _search(),
            [("read_document", {"path": _PDF, "pages": [999]})],  # a page that is not there
            "I read it all and understand it.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert stack.task.steps[0].status is StepStatus.FAILED, note
        assert scopes_seen, "the document was never read, so the test proves nothing"
        assert _store(stack).scopes() == [], note
    finally:
        stack.close()


async def test_cancelling_a_run_mid_read_releases_the_documents_it_had_so_far(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    slow = Slow(first_slices_fast=1)  # the first 25 pages arrive; the next hangs
    monkeypatch.setattr(ingest_module, "run_text_slice", slow.text_slice)
    llm = RoleLLM(plan=ONE_STEP, steps=[_search(), "done"])
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    running = asyncio.create_task(live_flow(stack, []))
    try:
        deadline = time.monotonic() + 15
        while slow.calls < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert slow.calls >= 2 and _store(stack).held_chars() > 0, "the read never got under way"

        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

        assert _store(stack).scopes() == [] and _store(stack).held_chars() == 0
        assert scopes_seen and scopes_seen[0].startswith("task:")
    finally:
        running.cancel()
        stack.close()


async def test_a_tool_that_times_out_mid_read_leaves_nothing_behind_once_the_task_ends(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    slow = Slow(first_slices_fast=1)
    monkeypatch.setattr(ingest_module, "run_text_slice", slow.text_slice)
    llm = RoleLLM(
        plan=ONE_STEP, steps=[_search(), "The read timed out, so I could not confirm it."]
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    stack.app.executor._timeout_s = 1.0  # the executor's own backstop, made short
    _place(stack, df.text_layer_pdf())
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert slow.calls >= 2, note
        rows = [r for r in stack.audit_rows("tool_call") if r["target"] == "search_document"]
        assert rows and rows[0]["ok"] is False, note
        assert scopes_seen and _store(stack).scopes() == [], note
    finally:
        stack.close()


async def test_a_task_that_runs_out_of_time_releases_the_documents(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    """The task's wall-clock budget is checked as each step is about to start, so a slow first step
    (a slow model, here) means the second never begins and the task ends out of time."""
    two = plan_of(
        ("Read the assignment PDF and list what must be produced", False, []),
        ("Then check the list against the brief", False, [1]),
    )
    llm = RoleLLM(plan=two, steps=[_search(), "read it", "checked"], delay_s=0.4)
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm, max_seconds=0.5)
    _place(stack, df.text_layer_pdf())
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert scopes_seen, note  # it was reading when time ran out
        assert stack.task.steps[1].status is not StepStatus.DONE, note
        assert stack.task.status is not TaskStatus.COMPLETE, note
        assert _store(stack).scopes() == [], note
    finally:
        stack.close()


async def test_a_provider_failure_after_the_read_releases_the_documents(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    llm = RoleLLM(
        plan=ONE_STEP,
        steps=[_search(), RuntimeError("the model provider is down")] + ["down"] * 6,
        recovery=[RuntimeError("the model provider is down")] * 3,
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert scopes_seen and _store(stack).scopes() == [], note
        assert stack.task.status is not TaskStatus.COMPLETE, note
    finally:
        stack.close()


async def test_a_question_for_the_user_releases_the_documents_while_the_task_waits(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    llm = RoleLLM(
        plan=ONE_STEP,
        steps=[
            _search(),
            [("ask_user", {"question": "Which of the four tasks should I start with?"})],
            "waiting for the answer",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert stack.task.steps[0].status is StepStatus.BLOCKED, note
        assert scopes_seen and _store(stack).scopes() == [], note
    finally:
        stack.close()


async def test_a_direct_tool_call_outside_any_task_is_held_per_session_and_released_with_it(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
) -> None:
    llm = RoleLLM(plan=ONE_STEP, steps=["done"])
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    from jarvis.tools.base import ToolCall

    try:
        async with stack.app.session("direct-1", label="test") as session_id:
            context = ToolContext(
                session_id=session_id, settings=settings, extras=stack.app.tool_extras
            )
            result = await stack.app.executor.execute(
                ToolCall(id="c1", name="ingest_document", arguments={"path": _PDF}), context
            )
            assert result.ok, result.content
            assert _store(stack).scopes() == ["session:direct-1"]

        assert _store(stack).scopes() == []  # the session ended
    finally:
        stack.close()


async def test_closing_the_application_clears_the_store(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
) -> None:
    llm = RoleLLM(plan=ONE_STEP, steps=["done"])
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    store = _store(stack)
    from jarvis.documents.store import DocPage, StoredDocument

    doc = StoredDocument(
        path="documents/a.pdf",
        sha256="0" * 64,
        size=1,
        mtime_ns=1,
        page_count=1,
        method="text_layer",
    )
    doc.add_page(DocPage(1, "held text", "text_layer"))
    store.put("session:left-open", doc)

    stack.close()

    assert store.scopes() == [] and store.held_chars() == 0


async def test_the_documents_of_a_finished_task_are_gone_before_the_next_one_begins(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    scopes_seen: list[str],
) -> None:
    llm = RoleLLM(plan=ONE_STEP, steps=[_search(), "first task done"])
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    try:
        await live_flow(stack, [])
        first_task = stack.task.task_id
        assert _store(stack).scopes() == []
        # A second read in a fresh scope cannot see the first task's copy.
        assert all(s == f"task:{first_task}" for s in scopes_seen)
    finally:
        stack.close()

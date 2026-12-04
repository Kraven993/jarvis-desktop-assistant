"""F-7: the session lifecycle events are published at the real boundaries.

    .venv\\Scripts\\python.exe -m pytest tests/test_session_lifecycle.py -q

`SessionStarted` and `SessionEnded` were declared in `runtime/events.py` and
`SessionStarted` was consumed -- the desktop view model logs "System online" on it -- but
nothing in production ever published either. So the reactor UI had a startup line that
could never appear, and the bus described every boundary in the system except the
outermost one.

The boundaries were never missing: every entrypoint already bracketed its work with
`memory.start_session` / `end_session`. They are now one bracket, `Application.session`,
which owns both halves -- so "exactly once per session, in order, whatever happens in
between" is a property of the code rather than a convention repeated at five call sites.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

import pytest

from jarvis.app import Application
from jarvis.core.agent.loop import AgentLoop
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import SessionEnded, SessionStarted
from jarvis.tools.registry import ToolRegistry


class FakeMemory:
    def __init__(self, turns: int = 0) -> None:
        self.started: list[tuple[str, str]] = []
        self.ended: list[str] = []
        self.episodic = self
        self._turns = turns

    def start_session(self, session_id: str, label: str | None = None) -> None:
        self.started.append((session_id, label or ""))

    def end_session(self, session_id: str) -> None:
        self.ended.append(session_id)

    def session_turn_count(self, session_id: str) -> int:
        return self._turns


def application_with(bus: EventBus, memory: Any) -> Application:
    """An `Application` with only the two collaborators this bracket touches.

    Built directly rather than through `build_application` so the test says what it
    depends on: a bus to publish to and a memory to record against, and nothing else.
    """
    return Application(
        settings=None,  # type: ignore[arg-type]
        bus=bus,
        registry=ToolRegistry(),
        executor=None,  # type: ignore[arg-type]
        broker=None,  # type: ignore[arg-type]
        audit=None,  # type: ignore[arg-type]
        agent=None,  # type: ignore[arg-type]
        llm=None,  # type: ignore[arg-type]
        memory=memory,
    )


# --- the bracket --------------------------------------------------------------


async def test_a_session_publishes_started_then_ended(
    bus: EventBus, recorder: Any
) -> None:
    memory = FakeMemory(turns=4)
    app = application_with(bus, memory)

    async with app.session("sess-1", label="chat"):
        assert recorder.of_type(SessionStarted), "started must be published on entry"
        assert not recorder.of_type(SessionEnded), "ended must not be published early"

    started = recorder.of_type(SessionStarted)
    ended = recorder.of_type(SessionEnded)
    assert len(started) == 1 and started[0].session_id == "sess-1"
    assert len(ended) == 1 and ended[0].session_id == "sess-1"


async def test_the_turn_count_comes_from_what_memory_recorded(
    bus: EventBus, recorder: Any
) -> None:
    """Not from anything a turn reported about itself."""
    app = application_with(bus, FakeMemory(turns=7))

    async with app.session("sess-1", label="chat"):
        pass

    assert recorder.of_type(SessionEnded)[0].turns == 7


async def test_memory_is_started_and_ended_around_the_block(bus: EventBus) -> None:
    memory = FakeMemory()
    app = application_with(bus, memory)

    async with app.session("sess-1", label="voice"):
        assert memory.started == [("sess-1", "voice")]
        assert memory.ended == []

    assert memory.ended == ["sess-1"]


async def test_an_exception_inside_the_block_still_closes_the_session(
    bus: EventBus, recorder: Any
) -> None:
    """The whole reason for a context manager rather than two calls."""
    memory = FakeMemory()
    app = application_with(bus, memory)

    with pytest.raises(RuntimeError):
        async with app.session("sess-1", label="chat"):
            raise RuntimeError("the turn blew up")

    assert recorder.of_type(SessionEnded), "a crash must not leave the session open"
    assert memory.ended == ["sess-1"]


async def test_a_cancellation_still_closes_the_session(
    bus: EventBus, recorder: Any
) -> None:
    """Ctrl-C in `jarvis chat`, and the desktop cancelling its pipeline task."""
    memory = FakeMemory()
    app = application_with(bus, memory)

    async def run() -> None:
        async with app.session("sess-1", label="desktop"):
            await asyncio.sleep(10)

    task = asyncio.create_task(run())
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert memory.ended == ["sess-1"]
    assert recorder.of_type(SessionEnded)


async def test_a_session_without_memory_still_publishes_both(
    bus: EventBus, recorder: Any
) -> None:
    """Memory is optional throughout the application; the boundary is not."""
    app = application_with(bus, None)

    async with app.session("sess-1", label="chat"):
        pass

    assert len(recorder.of_type(SessionStarted)) == 1
    assert len(recorder.of_type(SessionEnded)) == 1
    assert recorder.of_type(SessionEnded)[0].turns == 0


async def test_a_failing_subscriber_does_not_break_the_session(
    bus: EventBus, recorder: Any
) -> None:
    """Observability is never authoritative -- the bus already swallows this, and the
    bracket must not reintroduce a way for a UI bug to take down a session."""
    bus.subscribe(SessionStarted, lambda e: (_ for _ in ()).throw(RuntimeError("ui bug")))
    memory = FakeMemory()
    app = application_with(bus, memory)

    async with app.session("sess-1", label="chat"):
        pass

    assert memory.ended == ["sess-1"]


async def test_two_sessions_do_not_interleave(bus: EventBus, recorder: Any) -> None:
    app = application_with(bus, FakeMemory())

    async with app.session("sess-1", label="chat"):
        pass
    async with app.session("sess-2", label="chat"):
        pass

    assert [e.session_id for e in recorder.of_type(SessionStarted)] == ["sess-1", "sess-2"]
    assert [e.session_id for e in recorder.of_type(SessionEnded)] == ["sess-1", "sess-2"]


# --- every entrypoint uses it ----------------------------------------------------


@pytest.mark.parametrize(
    "function",
    ["_chat", "_listen", "_resume_task_entrypoint", "assignments_work"],
)
def test_no_entrypoint_brackets_a_session_by_hand(function: str) -> None:
    """The guard that keeps the bracket single. A call site that went back to calling
    `start_session` itself would be one that can forget the other half."""
    from jarvis.ui import cli as cli_module

    source = inspect.getsource(cli_module)
    assert "application.memory.start_session" not in source, (
        "a CLI entrypoint is opening a session outside `Application.session`"
    )
    assert "application.memory.end_session" not in source
    del function


def test_every_cli_session_goes_through_the_bracket() -> None:
    from jarvis.ui import cli as cli_module

    source = inspect.getsource(cli_module)
    labels = {"chat", "voice", "resume", "assignments-work"}
    for label in labels:
        assert f'label="{label}"' in source, f"no session bracket for {label}"


def test_the_desktop_brackets_its_pipeline_task() -> None:
    """The desktop's session lasts exactly as long as its pipeline task, which is what
    makes `SessionStarted` reach the view model that has always listened for it."""
    pytest.importorskip("PySide6")
    from jarvis.ui.desktop import app as desktop_module

    source = inspect.getsource(desktop_module._run_session)
    assert 'application.session(session_id, label="desktop")' in source

    whole = inspect.getsource(desktop_module)
    assert "application.memory.start_session" not in whole


def test_the_view_model_still_renders_the_started_event() -> None:
    """The consumer that made publishing worth doing rather than deleting."""
    pytest.importorskip("PySide6")
    from jarvis.ui.desktop import view_model as vm_module

    source = inspect.getsource(vm_module)
    assert "SessionStarted" in source


async def test_the_desktop_view_model_logs_the_session_start(bus: EventBus) -> None:
    pytest.importorskip("PySide6")
    from jarvis.providers.wake.manual import HybridTrigger, ManualTrigger
    from jarvis.ui.desktop.view_model import JarvisViewModel

    manual = ManualTrigger()
    vm = JarvisViewModel(bus, manual, HybridTrigger(manual))

    await bus.publish(SessionStarted(session_id="sess-1"))

    rows = [row[0] for row in vm._feed._rows]
    assert any("online" in row.lower() for row in rows), (
        f"the startup line never appeared: {rows}"
    )


# --- nothing here is authority ------------------------------------------------------


def test_the_session_events_carry_no_authority() -> None:
    """They are observations about a boundary. A subscriber can render them and nothing
    else -- the same standing as every other lifecycle event on this bus."""
    from jarvis.runtime import events as events_module

    started = events_module.SessionStarted(session_id="s")
    ended = events_module.SessionEnded(session_id="s", turns=3)

    assert set(vars(started)) <= {"session_id", "ts"}
    assert set(vars(ended)) <= {"session_id", "turns", "ts"}


def test_the_agent_loop_does_not_listen_for_them() -> None:
    """A turn's behaviour must not depend on a session event having been delivered."""
    source = inspect.getsource(AgentLoop)
    assert "SessionStarted" not in source
    assert "SessionEnded" not in source

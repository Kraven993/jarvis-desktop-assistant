"""ConsoleRenderer: the `jarvis chat` text surface picks up task lifecycle events too.

    .venv\\Scripts\\python.exe -m pytest tests/test_console_renderer.py -q

Phase 8F gave the desktop UI and voice output progress narration; this is the same
thing for the plain-text CLI, which previously showed nothing between "you said X" and
the final reply for a planned task. A `rich.console.Console` writing into a
``StringIO`` lets these assert on the printed text without a terminal.
"""

from __future__ import annotations

import io

from rich.console import Console

from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import (
    TaskFinished,
    TaskRecoveryStarted,
    TaskStarted,
    TaskStepCompleted,
    TaskStepStarted,
    TaskStepVerifying,
    TurnAcknowledged,
)
from jarvis.ui.console import ConsoleRenderer


def _renderer() -> tuple[ConsoleRenderer, io.StringIO]:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=200)
    return ConsoleRenderer(console=console), buf


async def test_a_planned_task_prints_its_whole_lifecycle() -> None:
    renderer, buf = _renderer()
    bus = EventBus()
    renderer.attach(bus)

    await bus.publish(TurnAcknowledged(text="On it.", route="planned_task"))
    await bus.publish(TaskStarted(task_id="t", objective="fix it", step_count=1))
    await bus.publish(
        TaskStepStarted(task_id="t", step_id="s1", ordinal=1, total=1, objective="run tests")
    )
    await bus.publish(
        TaskStepCompleted(
            task_id="t", step_id="s1", ordinal=1, total=1, status="done", verification="verified"
        )
    )
    await bus.publish(TaskFinished(task_id="t", status="complete", steps_completed=1, step_count=1))

    out = buf.getvalue()
    assert "On it." in out
    assert "task started" in out
    assert "run tests" in out
    assert "verified" in out
    assert "task complete" in out


async def test_recovery_and_verifying_are_printed() -> None:
    renderer, buf = _renderer()
    bus = EventBus()
    renderer.attach(bus)

    await bus.publish(TaskRecoveryStarted(task_id="t", step_id="s1", ordinal=1, total=1))
    await bus.publish(TaskStepVerifying(task_id="t", step_id="s1", ordinal=1, total=1))

    out = buf.getvalue()
    assert "trying another way" in out
    assert "double-checking" in out


async def test_detach_stops_further_printing() -> None:
    renderer, buf = _renderer()
    bus = EventBus()
    renderer.attach(bus)
    renderer.detach()

    await bus.publish(TaskStarted(task_id="t", objective="x", step_count=1))

    assert buf.getvalue() == ""


async def test_a_long_objective_is_truncated_not_dumped_in_full() -> None:
    """Planner text is JARVIS-authored and safe, but the console line is still bounded
    -- an unbounded objective could still make the transcript unreadable."""
    renderer, buf = _renderer()
    bus = EventBus()
    renderer.attach(bus)

    long_objective = "x" * 500
    await bus.publish(
        TaskStepStarted(task_id="t", step_id="s1", ordinal=1, total=1, objective=long_objective)
    )

    out = buf.getvalue()
    assert len(out) < 500

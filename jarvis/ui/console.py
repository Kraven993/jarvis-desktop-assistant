"""Rendering the bus to a terminal.

A subscriber, not a participant. It reads events and prints; nothing in the pipeline
knows it exists, and removing it would change nothing but what you can see. That is
the payoff of the bus, demonstrated in about eighty lines.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.markup import escape

from jarvis.core.agent.outcome import TurnOutcome, label_for
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import (
    AgentReplyReady,
    Event,
    ListeningStarted,
    PermissionRequested,
    SpeechStarted,
    TaskCriterionProgress,
    TaskFinished,
    TaskRecoveryStarted,
    TaskStarted,
    TaskStepCompleted,
    TaskStepStarted,
    TaskStepVerifying,
    ToolCallCompleted,
    TranscriptReady,
    TriggerFired,
    TurnAcknowledged,
    TurnFailed,
)

_STYLE_DIM = "dim"
_STYLE_JARVIS = "bold cyan"
_STYLE_USER = "bold white"
_STYLE_ERROR = "bold red"


class ConsoleRenderer:
    """Prints a live account of what JARVIS is doing."""

    def __init__(self, console: Console | None = None, verbose: bool = False) -> None:
        self._console = console or Console()
        self._verbose = verbose
        self._unsubscribers: list[Callable[[], None]] = []

    def attach(self, bus: EventBus) -> None:
        """Subscribe to the events worth showing."""
        # Typed loosely because the pairs are heterogeneous; each handler's own
        # signature is what actually documents which event it takes.
        handlers: list[tuple[type[Event], Any]] = [
            (TriggerFired, self._on_trigger),
            (ListeningStarted, self._on_listening),
            (TranscriptReady, self._on_transcript),
            (ToolCallCompleted, self._on_tool),
            (PermissionRequested, self._on_permission),
            (TurnAcknowledged, self._on_acknowledged),
            (TaskStarted, self._on_task_started),
            (TaskStepStarted, self._on_step_started),
            (TaskCriterionProgress, self._on_criterion_progress),
            (TaskRecoveryStarted, self._on_recovery_started),
            (TaskStepVerifying, self._on_step_verifying),
            (TaskStepCompleted, self._on_step_completed),
            (TaskFinished, self._on_task_finished),
            (AgentReplyReady, self._on_reply),
            (SpeechStarted, self._on_speech),
            (TurnFailed, self._on_failure),
        ]
        for event_type, handler in handlers:
            self._unsubscribers.append(bus.subscribe(event_type, handler))

    def detach(self) -> None:
        for unsubscribe in self._unsubscribers:
            unsubscribe()
        self._unsubscribers.clear()

    # --- handlers ----------------------------------------------------------

    def _on_trigger(self, event: TriggerFired) -> None:
        detail = f" ({event.score:.2f})" if event.score is not None else ""
        self._console.print(f"[{_STYLE_DIM}]— {event.source}{detail}[/]")

    def _on_listening(self, event: ListeningStarted) -> None:
        self._console.print(f"[{_STYLE_DIM}]listening…[/]")

    def _on_transcript(self, event: TranscriptReady) -> None:
        # Transcripts and model replies are escaped: they are text from outside this
        # program, and a stray "[" should not be able to reformat the console.
        if event.text.strip():
            self._console.print(f"[{_STYLE_USER}]you:[/] {escape(event.text)}")
        if self._verbose:
            self._console.print(f"[{_STYLE_DIM}]  (heard in {event.latency_s:.2f}s)[/]")

    def _on_tool(self, event: ToolCallCompleted) -> None:
        mark = "✓" if event.ok else "✗"
        self._console.print(
            f"[{_STYLE_DIM}]  {mark} {event.tool} ({event.latency_s:.2f}s)[/]"
        )

    def _on_permission(self, event: PermissionRequested) -> None:
        # The approver prints its own prompt; this only marks that one is coming, so
        # the y/n does not appear out of nowhere.
        self._console.print(f"[yellow]  permission needed for {event.tool}[/]")

    def _on_acknowledged(self, event: TurnAcknowledged) -> None:
        # Fixed, deterministic text (Phase 8F) -- safe to print exactly as-is.
        self._console.print(f"[{_STYLE_JARVIS}]JARVIS:[/] {event.text}")

    def _on_task_started(self, event: TaskStarted) -> None:
        verb = "resuming" if event.resumed else "task started"
        self._console.print(f"[{_STYLE_DIM}]  {verb}: {event.step_count} step(s)[/]")

    def _on_step_started(self, event: TaskStepStarted) -> None:
        # `event.objective` is planner text (JARVIS-authored), not tool output.
        self._console.print(
            f"[{_STYLE_DIM}]  step {event.ordinal}/{event.total}: "
            f"{escape(event.objective[:60])}[/]"
        )

    def _on_criterion_progress(self, event: TaskCriterionProgress) -> None:
        """Where the task stands against what the user said had to become true.

        Two shapes, because they mean different things: JARVIS is carrying on, or it has
        stopped and the user should know what was left. Both name the requirement in the
        words it was extracted from, never a tool's account of itself.
        """
        if event.continuing:
            what = event.descriptions[0] if len(event.descriptions) == 1 else (
                f"{event.remaining} requirements"
            )
            self._console.print(
                f"[{_STYLE_DIM}]  {what} not met yet -- adjusting the approach[/]"
            )
            return
        if event.remaining == 0:
            self._console.print(f"[{_STYLE_DIM}]  every requirement met[/]")
            return
        self._console.print(
            f"[{_STYLE_DIM}]  stopped with {event.remaining} requirement(s) unmet: "
            f"{escape(event.reason)}[/]"
        )

    def _on_recovery_started(self, event: TaskRecoveryStarted) -> None:
        self._console.print(
            f"[{_STYLE_DIM}]  step {event.ordinal}/{event.total}: trying another way[/]"
        )

    def _on_step_verifying(self, event: TaskStepVerifying) -> None:
        self._console.print(
            f"[{_STYLE_DIM}]  step {event.ordinal}/{event.total}: double-checking[/]"
        )

    def _on_step_completed(self, event: TaskStepCompleted) -> None:
        mark = "✓" if event.status in ("done", "empty", "skipped") else "✗"
        self._console.print(
            f"[{_STYLE_DIM}]  {mark} step {event.ordinal}/{event.total} "
            f"{event.status} ({event.verification})[/]"
        )

    def _on_task_finished(self, event: TaskFinished) -> None:
        self._console.print(
            f"[{_STYLE_DIM}]  task {event.status} "
            f"({event.steps_completed}/{event.step_count} steps)[/]"
        )

    def _on_reply(self, event: AgentReplyReady) -> None:
        # The label goes in front of the answer, not instead of it. "Not confirmed" tells
        # the user how to read what follows; the answer itself still says what happened,
        # because a bare status word is not an answer (Phase 9A).
        label = label_for(TurnOutcome(event.outcome))
        prefix = f"[{_STYLE_DIM}]({label})[/] " if label else ""
        self._console.print(
            f"[{_STYLE_JARVIS}]JARVIS:[/] {prefix}{escape(event.text)}"
        )
        if self._verbose:
            self._console.print(
                f"[{_STYLE_DIM}]  ({event.iterations} iteration(s), {event.latency_s:.2f}s)[/]"
            )

    def _on_speech(self, event: SpeechStarted) -> None:
        if self._verbose:
            self._console.print(f"[{_STYLE_DIM}]  speaking…[/]")

    def _on_failure(self, event: TurnFailed) -> None:
        self._console.print(f"[{_STYLE_ERROR}]{event.stage} failed:[/] {escape(event.error)}")

"""Typed events published on the bus.

Every stage of a turn announces itself here rather than calling the UI directly.
That is the whole reason the bus exists: the voice pipeline should not know whether
anything is watching, and a future tray icon, overlay, or remote control should be
able to watch without the pipeline changing.

Events are frozen dataclasses -- a subscriber cannot mutate one and affect another
subscriber. They are facts about the past, not requests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Event:
    """Base event. ``ts`` is a wall-clock timestamp, set at construction."""

    ts: float = field(default_factory=time.time, kw_only=True)


# --- session lifecycle -----------------------------------------------------


@dataclass(frozen=True)
class SessionStarted(Event):
    session_id: str


@dataclass(frozen=True)
class SessionEnded(Event):
    session_id: str
    turns: int


# --- voice input -----------------------------------------------------------


@dataclass(frozen=True)
class TriggerFired(Event):
    """The wake word matched, or the user asked to talk some other way."""

    source: str
    score: float | None = None


@dataclass(frozen=True)
class ListeningStarted(Event):
    pass


@dataclass(frozen=True)
class ListeningStopped(Event):
    duration_s: float
    reason: str  # "silence" | "max_duration" | "aborted"


@dataclass(frozen=True)
class TranscriptionStarted(Event):
    """Audio has been captured and handed to speech-to-text.

    Added for the desktop UI, which needs to distinguish "still listening" from
    "thinking about what you said" -- on this CPU transcription is a visible ~1.2s,
    and a interface that shows nothing during it looks frozen.
    """

    duration_s: float


@dataclass(frozen=True)
class TranscriptReady(Event):
    text: str
    latency_s: float


# --- agent -----------------------------------------------------------------


@dataclass(frozen=True)
class AgentThinking(Event):
    iteration: int


@dataclass(frozen=True)
class ToolCallRequested(Event):
    call_id: str
    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolCallCompleted(Event):
    call_id: str
    tool: str
    ok: bool
    latency_s: float
    preview: str


@dataclass(frozen=True)
class PermissionRequested(Event):
    tool: str
    risk: str
    summary: str


@dataclass(frozen=True)
class PermissionResolved(Event):
    tool: str
    allowed: bool
    approver: str
    reason: str


@dataclass(frozen=True)
class AgentReplyReady(Event):
    text: str
    latency_s: float
    iterations: int
    #: How the turn ended: "success" / "failed" / "blocked" / "inconclusive" /
    #: "cancelled" (Phase 9A). Carried here because this event is already the one
    #: channel every text surface subscribes to for the final answer, so a surface that
    #: renders the answer can label it without a second subscription or a join.
    #:
    #: Defaulted, and defaulted to success: an older publisher that does not set it is
    #: reporting an ordinary answer, which is what the field meant before it existed.
    #: This is a label on a finished turn -- nothing reads it to decide anything.
    outcome: str = "success"


# --- voice output ----------------------------------------------------------


@dataclass(frozen=True)
class SpeechStarted(Event):
    text: str


@dataclass(frozen=True)
class SpeechFinished(Event):
    duration_s: float


# --- turn lifecycle --------------------------------------------------------


@dataclass(frozen=True)
class TurnCompleted(Event):
    """A turn has finished, however it finished.

    Every path out of a turn publishes this -- a spoken answer, a false wake with no
    speech, a cancellation, a failure. Without it, a subscriber can tell when work
    *starts* but has to guess when it stops, and guessing produces an interface that
    sits on "thinking" forever after something goes quietly wrong.

    ``reason`` is deliberately coarse. This is a lifecycle marker, not a second status
    system layered over the specific events above.
    """

    reason: str  # "answered" | "no_speech" | "cancelled" | "failed"


# --- failure ---------------------------------------------------------------


@dataclass(frozen=True)
class TurnFailed(Event):
    """A turn died. ``stage`` says where, so the CLI can say something useful."""

    stage: str  # "capture" | "stt" | "agent" | "tts"
    error: str


# --- planned tasks (Phase 6B execution, Phase 8B observability) ----------
#
# A planned multi-step task can run for minutes across several tool calls and CONFIRM
# prompts. Without these it starts, goes quiet, and eventually an answer appears -- the
# UI cannot show progress and the CLI cannot follow along. Every payload here is safe
# metadata: the objective is the user's own words, a step objective is planner text,
# and a reason is JARVIS-authored. No tool output, no facts, no file names.
#
# The runner persists durable state *before* it publishes any of these, so an observer
# never learns of something that was not first recorded.


@dataclass(frozen=True)
class TaskStarted(Event):
    task_id: str
    objective: str
    step_count: int
    resumed: bool = False


@dataclass(frozen=True)
class TaskStepStarted(Event):
    task_id: str
    step_id: str
    ordinal: int  # 1-based, for "step 2 of 4"
    total: int
    objective: str


@dataclass(frozen=True)
class TaskStepCompleted(Event):
    task_id: str
    step_id: str
    ordinal: int
    total: int
    status: str  # a StepStatus value: done | empty | failed | skipped | blocked
    verification: str  # a VerificationState value


@dataclass(frozen=True)
class TaskFinished(Event):
    task_id: str
    status: str  # a TaskStatus value: complete | failed | blocked | inconclusive | cancelled
    steps_completed: int
    step_count: int
    reason: str = ""  # the failure/block reason, when there is one


@dataclass(frozen=True)
class TaskInterrupted(Event):
    """Announced at startup when a task from a previous process did not finish.

    Not resumed automatically -- surfaced so the user can ask JARVIS to continue it or
    run ``jarvis task resume``. Carries no step detail beyond a count."""

    task_id: str
    objective: str
    steps_completed: int
    step_count: int


@dataclass(frozen=True)
class TaskStepVerifying(Event):
    """A step's outcome was inconclusive and JARVIS is about to double-check it.

    Published only immediately before a re-verification pass (Phase 6C's bounded
    recheck) -- the one point in the deterministic 8E verification path that costs
    real wall-clock time, because it makes one more model call to observe the current
    state. An ordinary verification is instant and gets no event of its own; narrating
    it would be noise for something the user could not perceive anyway.
    """

    task_id: str
    step_id: str
    ordinal: int
    total: int


@dataclass(frozen=True)
class TaskCriterionProgress(Event):
    """Where a task stands against what the user said had to become true (Phase 9D).

    Published when a criterion-driven continuation is decided -- either because JARVIS is
    about to keep working, or because it has stopped and the user should know what was
    left undone. Lets an interface say "2 requirements remain" without inventing a status
    of its own.

    `descriptions` are JARVIS's own sentences, built from the user's words by
    `criteria_for_request`. Never a tool result, a page, or a model's account of itself.
    """

    task_id: str
    satisfied: int
    remaining: int
    #: The unmet ones, in JARVIS's words. Bounded by the criterion cap.
    descriptions: tuple[str, ...]
    #: Whether JARVIS is continuing, and when it is not, why it stopped.
    continuing: bool
    reason: str


@dataclass(frozen=True)
class TaskPlanRevised(Event):
    """The remaining plan was reconsidered and changed (Phase 9B).

    Published only for an *accepted* revision -- a rejected proposal changed nothing, and
    an interface that announced "I rethought the plan" when it had not would be lying in
    the direction that matters.

    Payload is counts and a JARVIS-authored sentence built from step ids and statuses
    (`revise.revision_reason`). Never the observation that prompted it: a revision can be
    triggered by reading a hostile email, and the event is drawn on a screen.
    """

    task_id: str
    #: The step whose outcome put the rest of the plan in doubt.
    step_id: str
    from_version: int
    to_version: int
    dropped: int
    added: int
    #: Why, in JARVIS's own words. Derived from the dependency graph, not from content.
    trigger: str


@dataclass(frozen=True)
class TaskRecoveryStarted(Event):
    """JARVIS is proposing a bounded alternative for a step that did not work out.

    Published before the recovery model call, not after -- that call is the slow part,
    and the point of the event is to explain the silence while it runs. Carries no
    proposal text and no failure detail: what went wrong and what is being tried next
    are not safe to narrate (the former may echo tool output, the latter is not decided
    yet), so this says only that JARVIS is trying another way.
    """

    task_id: str
    step_id: str
    ordinal: int
    total: int


@dataclass(frozen=True)
class TurnAcknowledged(Event):
    """A deterministic, immediate acknowledgement that a turn is under way.

    Published only for routes JARVIS already knows, before any model call, will take
    more than a moment -- a planned task or assignment preparation. ``text`` is chosen
    from a small fixed set (:mod:`jarvis.core.agent.progress`), never generated by a
    model, so it costs nothing and can never imply a result that has not happened yet:
    it is phrased as "on it", never "done".
    """

    text: str
    route: str


# --- assignment review (Phase 7C) ----------------------------------------


@dataclass(frozen=True)
class ReviewReady(Event):
    """Prepared assignment work has a review awaiting the user's decision.

    Carries the rendered review text so a surface can show it without reaching back
    into the assignment layer. ``review_id`` is what a decision refers to.
    """

    review_id: str
    title: str
    text: str


@dataclass(frozen=True)
class ReviewResolved(Event):
    """A review left the awaiting-decision state: approved, rejected, changes asked,
    stale, or cancelled. ``status`` is the new :class:`ReviewStatus` value."""

    review_id: str
    status: str
    detail: str = ""

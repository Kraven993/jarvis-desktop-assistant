"""What the interface is showing, derived from the event stream.

**This is not a second source of truth.** Nothing here decides anything; it reads the
events the pipeline already publishes and works out which visual the user should be
looking at. The pipeline remains the only thing that knows what is actually happening,
and if these two ever disagree the events are right.

The mapping is deliberately in one place. Scattering "now show the thinking animation"
across a dozen event handlers is how an interface ends up stuck on a spinner after a
path nobody thought about.
"""

from __future__ import annotations

from enum import StrEnum

from jarvis.runtime.events import (
    AgentReplyReady,
    AgentThinking,
    Event,
    ListeningStarted,
    SpeechFinished,
    SpeechStarted,
    TaskRecoveryStarted,
    TaskStarted,
    TaskStepStarted,
    TaskStepVerifying,
    ToolCallCompleted,
    ToolCallRequested,
    TranscriptionStarted,
    TriggerFired,
    TurnAcknowledged,
    TurnCompleted,
    TurnFailed,
)


class AssistantState(StrEnum):
    """The visual states the central core animates between."""

    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    TOOL = "tool"
    SPEAKING = "speaking"
    ERROR = "error"


#: Event type -> the state it puts the interface into. Events not listed here
#: (transcripts, permission decisions) carry content rather than changing the state.
_TRANSITIONS: list[tuple[type[Event], AssistantState]] = [
    (TriggerFired, AssistantState.LISTENING),
    (ListeningStarted, AssistantState.LISTENING),
    (TranscriptionStarted, AssistantState.TRANSCRIBING),
    (AgentThinking, AssistantState.THINKING),
    # A planned task runs without emitting AgentThinking; its own lifecycle keeps the
    # core animating between "working through steps" and "running a tool".
    (TaskStarted, AssistantState.THINKING),
    (TaskStepStarted, AssistantState.THINKING),
    # Recovery and a verification recheck are both still "thinking" from the user's
    # perspective (Phase 8F) -- neither is a new visual state, just the reason the icon
    # stays animated a little longer than the ordinary step-to-step transition would.
    (TaskRecoveryStarted, AssistantState.THINKING),
    (TaskStepVerifying, AssistantState.THINKING),
    (TurnAcknowledged, AssistantState.THINKING),
    (ToolCallRequested, AssistantState.TOOL),
    # A finished tool means back to reasoning about its result -- not idle, and not
    # still "running a tool", which would leave the icon on after the work was done.
    (ToolCallCompleted, AssistantState.THINKING),
    (AgentReplyReady, AssistantState.THINKING),
    (SpeechStarted, AssistantState.SPEAKING),
    (TurnFailed, AssistantState.ERROR),
    (TurnCompleted, AssistantState.IDLE),
]


def next_state(event: Event, current: AssistantState) -> AssistantState:
    """The state ``event`` implies, or ``current`` when it implies nothing.

    ``SpeechFinished`` is handled separately: a turn normally ends with
    ``TurnCompleted`` just after it, and going IDLE -> IDLE is harmless, but a turn that
    speaks and then fails should stay on the error state rather than being reset by the
    speech ending.
    """
    if isinstance(event, SpeechFinished):
        return AssistantState.THINKING if current is AssistantState.SPEAKING else current

    if isinstance(event, TriggerFired) and event.source == "typed":
        # A typed request is not listened for; it goes straight to reasoning.
        return AssistantState.THINKING

    for event_type, state in _TRANSITIONS:
        if isinstance(event, event_type):
            # An error stands until the turn ends, so a late event from the failed turn
            # cannot quietly clear it.
            if current is AssistantState.ERROR and state is not AssistantState.IDLE:
                return current
            return state
    return current


#: What the status line reads in each state. Short, because it sits under the core and
#: is read at a glance rather than studied.
STATUS_TEXT: dict[AssistantState, str] = {
    AssistantState.IDLE: "Standing by",
    AssistantState.LISTENING: "Listening",
    AssistantState.TRANSCRIBING: "Transcribing",
    AssistantState.THINKING: "Thinking",
    AssistantState.TOOL: "Working",
    AssistantState.SPEAKING: "Speaking",
    AssistantState.ERROR: "Something went wrong",
}

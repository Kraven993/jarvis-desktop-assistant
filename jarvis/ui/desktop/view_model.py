"""The bridge between the event bus and QML.

This is the *only* place the interface touches the backend, and it is deliberately
thin: it subscribes to events, works out what to display, and exposes that to QML as
properties and signals. It does not call tools, does not talk to providers, does not
decide anything about permissions, and holds no logic that exists elsewhere.

The other direction is equally narrow. User actions become three slots -- start a turn,
cancel a turn, toggle the wake word -- each of which pokes an object the backend already
owns. The interface cannot reach the agent or the executor even by accident.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from PySide6.QtCore import (
    Property,
    QAbstractListModel,
    QByteArray,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    Qt,
    QTimer,
    Signal,
    Slot,
)

from jarvis.core.agent.outcome import TurnOutcome, label_for
from jarvis.providers.wake.manual import HybridTrigger, ManualTrigger
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import (
    AgentReplyReady,
    Event,
    ListeningStarted,
    PermissionRequested,
    PermissionResolved,
    ReviewReady,
    ReviewResolved,
    SessionStarted,
    SpeechStarted,
    TaskFinished,
    TaskInterrupted,
    TaskRecoveryStarted,
    TaskStarted,
    TaskStepCompleted,
    TaskStepStarted,
    TaskStepVerifying,
    ToolCallCompleted,
    ToolCallRequested,
    TranscriptionStarted,
    TranscriptReady,
    TriggerFired,
    TurnAcknowledged,
    TurnCompleted,
    TurnFailed,
)
from jarvis.ui.desktop.state import STATUS_TEXT, AssistantState, next_state

log = logging.getLogger("jarvis.ui.desktop.view_model")

#: Keep the visible transcript bounded. This is a display buffer, not storage -- the
#: full history is in SQLite, and an unbounded QML list eventually costs frames.
_MAX_ENTRIES = 200

#: Recent-activity entries kept on screen.
_MAX_ACTIVITY = 12

#: Tool name -> what the HUD calls the subsystem doing the work.
#:
#: The interface should say which faculty is engaged, not leak the function name the
#: model happened to call. "CHRONOMETER" belongs on an instrument panel; "get_time"
#: belongs in the audit log, which is where it still goes.
_SUBSYSTEMS: dict[str, str] = {
    "get_time": "CHRONOMETER",
    "system_info": "SYSTEM PROBE",
    "remember": "MEMORY CORE",
    "recall": "MEMORY CORE",
    "forget": "MEMORY CORE",
}


#: Task status -> what the activity line says once it ends. Only the outcomes that
#: leave something undone get a line; COMPLETE and CANCELLED clear it, because neither
#: is waiting on anybody. Fixed strings, never assembled from a task's own prose.
_TASK_ACTIVITY: dict[str, str] = {
    "blocked": "Blocked -- needs you",
    "inconclusive": "Not confirmed",
    "failed": "Didn't work",
}


def subsystem_for(tool: str) -> str:
    """The HUD label for a tool, falling back to a tidied version of its name."""
    return _SUBSYSTEMS.get(tool, tool.replace("_", " ").upper())


class TranscriptModel(QAbstractListModel):
    """The conversation, as a Qt list model so QML can animate insertions."""

    RoleSpeaker = Qt.ItemDataRole.UserRole + 1
    RoleText = Qt.ItemDataRole.UserRole + 2
    RoleKind = Qt.ItemDataRole.UserRole + 3

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._entries: list[dict[str, str]] = []

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        return len(self._entries)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._entries):
            return None
        entry = self._entries[index.row()]
        if role == self.RoleSpeaker:
            return entry["speaker"]
        if role == self.RoleText:
            return entry["text"]
        if role == self.RoleKind:
            return entry["kind"]
        return None

    def roleNames(self) -> dict[int, QByteArray]:
        return {
            self.RoleSpeaker: QByteArray(b"speaker"),
            self.RoleText: QByteArray(b"text"),
            self.RoleKind: QByteArray(b"kind"),
        }

    def append(self, speaker: str, text: str, kind: str = "message") -> None:
        if len(self._entries) >= _MAX_ENTRIES:
            self.beginRemoveRows(QModelIndex(), 0, 0)
            self._entries.pop(0)
            self.endRemoveRows()
        row = len(self._entries)
        self.beginInsertRows(QModelIndex(), row, row)
        self._entries.append({"speaker": speaker, "text": text, "kind": kind})
        self.endInsertRows()

    def clear(self) -> None:
        self.beginResetModel()
        self._entries.clear()
        self.endResetModel()


class RowModel(QAbstractListModel):
    """A tiny two-field list model, for the HUD's feeds and readouts.

    Deliberately generic: the activity feed and the module list want the same shape
    (a label and a qualifier) and differ only in what fills them.
    """

    RolePrimary = Qt.ItemDataRole.UserRole + 1
    RoleSecondary = Qt.ItemDataRole.UserRole + 2
    RoleOk = Qt.ItemDataRole.UserRole + 3

    def __init__(self, cap: int = 0, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rows: list[tuple[str, str, bool]] = []
        self._cap = cap

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        return len(self._rows)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._rows):
            return None
        primary, secondary, ok = self._rows[index.row()]
        if role == self.RolePrimary:
            return primary
        if role == self.RoleSecondary:
            return secondary
        if role == self.RoleOk:
            return ok
        return None

    def roleNames(self) -> dict[int, QByteArray]:
        return {
            self.RolePrimary: QByteArray(b"primary"),
            self.RoleSecondary: QByteArray(b"secondary"),
            self.RoleOk: QByteArray(b"ok"),
        }

    def prepend(self, primary: str, secondary: str, ok: bool = True) -> None:
        """Newest first -- the feed reads downward from the most recent event."""
        if self._cap and len(self._rows) >= self._cap:
            last = len(self._rows) - 1
            self.beginRemoveRows(QModelIndex(), last, last)
            self._rows.pop()
            self.endRemoveRows()
        self.beginInsertRows(QModelIndex(), 0, 0)
        self._rows.insert(0, (primary, secondary, ok))
        self.endInsertRows()

    def append(self, primary: str, secondary: str, ok: bool = True) -> None:
        row = len(self._rows)
        self.beginInsertRows(QModelIndex(), row, row)
        self._rows.append((primary, secondary, ok))
        self.endInsertRows()


class JarvisViewModel(QObject):
    """Everything QML is allowed to know about."""

    stateChanged = Signal()
    statusChanged = Signal()
    activityChanged = Signal()
    wakeEnabledChanged = Signal()
    hasHistoryChanged = Signal()
    subsystemChanged = Signal()
    hasActivityChanged = Signal()
    clockChanged = Signal()
    reviewChanged = Signal()
    runtimeChanged = Signal()
    #: Fires when a reply lands, so the view can scroll the transcript.
    replyReceived = Signal()

    def __init__(
        self,
        bus: EventBus,
        manual: ManualTrigger,
        hybrid: HybridTrigger,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._bus = bus
        self._manual = manual
        self._hybrid = hybrid

        self._state = AssistantState.IDLE
        self._status = STATUS_TEXT[AssistantState.IDLE]
        self._activity = ""  # the fine-grained line: which tool, what error
        self._transcript = TranscriptModel(self)
        self._feed = RowModel(cap=_MAX_ACTIVITY, parent=self)
        self._modules = RowModel(parent=self)
        self._subsystem = ""
        self._clock = ""
        self._date = ""
        #: Set by the controller so Cancel has something to cancel.
        self.cancel_requested: Any = None

        #: Phase 7C review, presented in a panel. The service and settings are bound
        #: by the composition root; the interface never reaches the assignment layer
        #: directly, and there is no model-facing path to a decision.
        self._reviews: Any = None
        self._review_settings: Any = None
        self._review_id = ""
        self._review_title = ""
        self._review_text = ""
        self._review_note = ""

        #: How this run is thinking, and which outside services it can reach -- set once
        #: by the composition root, which is the only thing that knows.
        self._mode_label = ""
        self._simulated = False
        self._services_label = ""

        # The clock ticks every second so it never sits visibly a minute behind. One
        # timer for a string assignment is nothing; a stale clock on an instrument
        # panel undermines every other reading on it.
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start()
        self._tick_clock()

        bus.subscribe(Event, self._on_event)

    def describe_modules(self, rows: list[tuple[str, str, bool]]) -> None:
        """Populate the module readout from the assembled application.

        Called once by the composition root, which is the only thing that actually
        knows which providers were built. The interface does not go looking.
        """
        for primary, secondary, ok in rows:
            self._modules.append(primary, secondary, ok)

    def describe_runtime(self, mode: str, simulated: bool, services: str) -> None:
        """The corner readout: live or offline demo, and the state of outside services.

        ``simulated`` marks a run whose replies are not produced by a language model, so
        the interface can say so in the one colour reserved for caveats.
        """
        self._mode_label, self._simulated, self._services_label = mode, simulated, services
        self.runtimeChanged.emit()

    # --- properties QML binds to -------------------------------------------

    @Property(str, notify=runtimeChanged)
    def modeLabel(self) -> str:
        return self._mode_label

    @Property(bool, notify=runtimeChanged)
    def simulated(self) -> bool:
        return self._simulated

    @Property(str, notify=runtimeChanged)
    def servicesLabel(self) -> str:
        return self._services_label

    @Property(bool, constant=True)
    def wakeAvailable(self) -> bool:
        """Whether a wake-word detector was built. Without one, "armed" would be a lie."""
        return self._hybrid.wake_available

    @Property(str, notify=stateChanged)
    def state(self) -> str:
        return self._state.value

    @Property(str, notify=statusChanged)
    def status(self) -> str:
        return self._status

    @Property(str, notify=activityChanged)
    def activity(self) -> str:
        return self._activity

    @Property(bool, notify=wakeEnabledChanged)
    def wakeEnabled(self) -> bool:
        return self._hybrid.wake_enabled

    @Property(bool, notify=hasHistoryChanged)
    def hasHistory(self) -> bool:
        """Whether the transcript has anything in it.

        The transcript panel stays hidden until there is something to show, so a fresh
        launch is the core and nothing else.
        """
        return self._transcript.rowCount() > 0

    @Property(QObject, constant=True)
    def transcript(self) -> QObject:
        return self._transcript

    @Property(QObject, constant=True)
    def feed(self) -> QObject:
        """Recent activity, newest first."""
        return self._feed

    @Property(bool, notify=hasActivityChanged)
    def hasActivity(self) -> bool:
        """Whether anything has happened yet.

        A notifying property rather than a rowCount() call in the binding: QML cannot
        re-evaluate a plain method when the model grows, so binding to one leaves the
        panel invisible forever -- which is exactly what it did.
        """
        return self._feed.rowCount() > 0

    @Property(QObject, constant=True)
    def modules(self) -> QObject:
        """Which faculties are actually loaded, as reported by the composition root."""
        return self._modules

    @Property(str, notify=subsystemChanged)
    def subsystem(self) -> str:
        """The faculty currently working, e.g. "MEMORY CORE". Empty when idle."""
        return self._subsystem

    @Property(str, notify=clockChanged)
    def clock(self) -> str:
        return self._clock

    @Property(str, notify=clockChanged)
    def date(self) -> str:
        return self._date

    # --- actions QML can take ----------------------------------------------

    @Slot()
    def startListening(self) -> None:
        """Microphone button. Asks the trigger for a turn; the pipeline does the rest."""
        if self._ready_for_a_turn():
            self._manual.request()

    @Slot(str)
    def submitText(self, text: str) -> None:
        """The command line. A typed request runs the same turn a spoken one does."""
        if text.strip() and self._ready_for_a_turn():
            self._manual.request(text)

    def _ready_for_a_turn(self) -> bool:
        """Idle, failed, or talking -- talking is interrupted, the way you would cut in on
        a person. While listening or working, a new request is refused with a reason
        rather than silently dropped."""
        if self._state in (AssistantState.IDLE, AssistantState.ERROR):
            return True
        if self._state is AssistantState.SPEAKING and self.cancel_requested is not None:
            self.cancel_requested()
            return True
        log.debug("ignoring a request while %s", self._state.value)
        self._set_activity("Busy -- press Esc to cancel first")
        return False

    @Slot()
    def cancel(self) -> None:
        """Stop button. Abandons the turn in flight and silences playback."""
        if self.cancel_requested is None:
            return
        if self.cancel_requested():
            self._set_activity("Cancelled")

    @Slot(bool)
    def setWakeEnabled(self, enabled: bool) -> None:
        """Turn "Hey Jarvis" on or off without restarting."""
        if self._hybrid.wake_enabled == enabled:
            return
        if enabled and not self._hybrid.wake_available:
            self._set_activity("Wake word unavailable -- use the microphone button")
            return
        self._hybrid.wake_enabled = enabled
        log.info("wake word %s", "enabled" if enabled else "disabled")
        self.wakeEnabledChanged.emit()

    @Slot()
    def clearTranscript(self) -> None:
        """Clear what is on screen. Does not touch stored memory."""
        self._transcript.clear()
        self.hasHistoryChanged.emit()

    # --- Phase 7C review panel -------------------------------------------

    def bind_reviews(self, reviews: Any, settings: Any) -> None:
        """Give the panel the review service to record a decision through.

        Called once by the composition root. A GUI decision is recorded with the actor
        ``human:desktop`` -- a person clicking a button -- exactly as the CLI records
        ``human:cli``. There is no path here the language model can take.
        """
        self._reviews = reviews
        self._review_settings = settings

    @Property(bool, notify=reviewChanged)
    def hasReview(self) -> bool:
        return bool(self._review_id)

    @Property(str, notify=reviewChanged)
    def reviewId(self) -> str:
        return self._review_id

    @Property(str, notify=reviewChanged)
    def reviewTitle(self) -> str:
        return self._review_title

    @Property(str, notify=reviewChanged)
    def reviewText(self) -> str:
        return self._review_text

    @Property(str, notify=reviewChanged)
    def reviewNote(self) -> str:
        return self._review_note

    @Slot(str, str)
    def decideReview(self, decision: str, reason: str) -> None:
        """Approve / reject / request changes on the panel's review. User-originated."""
        if not self._review_id or self._reviews is None:
            return
        review_id = self._review_id
        try:
            from jarvis.core.assignments.review import ReviewDecision, ReviewInvalid

            if decision == "approve":
                self._reviews.approve(
                    review_id, actor="human:desktop", settings=self._review_settings
                )
                self._append("JARVIS", "Approved the prepared work. Nothing was "
                             "submitted, sent or uploaded.", "assistant")
            elif decision == "reject":
                self._reviews.decide(
                    review_id, ReviewDecision.REJECT, actor="human:desktop",
                    settings=self._review_settings, reason=reason,
                )
                self._append("JARVIS", "Marked the prepared work as rejected. Nothing "
                             "was changed.", "assistant")
            else:
                self._reviews.decide(
                    review_id, ReviewDecision.REQUEST_CHANGES, actor="human:desktop",
                    settings=self._review_settings, reason=reason,
                )
                self._append("JARVIS", "Noted -- ask me in chat to prepare the revised "
                             "version.", "assistant")
        except ReviewInvalid as exc:
            self._review_note = str(exc)
            self.reviewChanged.emit()
            return
        except Exception:
            log.exception("recording the review decision failed")
            self._review_note = "That decision could not be recorded."
            self.reviewChanged.emit()
            return
        self._clear_review()

    def _clear_review(self) -> None:
        self._review_id = ""
        self._review_title = ""
        self._review_text = ""
        self._review_note = ""
        self.reviewChanged.emit()

    # --- the event subscription --------------------------------------------

    def _on_event(self, event: Event) -> None:
        """Every backend event arrives here.

        Runs on the asyncio loop, which qasync makes the same thread as Qt's, so
        touching Qt objects directly is safe -- there is no cross-thread hop to guard.
        """
        self._apply_state(event)
        self._apply_content(event)

    def _apply_state(self, event: Event) -> None:
        new_state = next_state(event, self._state)
        if new_state is self._state:
            return
        self._state = new_state
        self._status = STATUS_TEXT[new_state]
        self.stateChanged.emit()
        self.statusChanged.emit()

    def _apply_content(self, event: Event) -> None:
        if isinstance(event, TriggerFired):
            # A new turn: last turn's "Cancelled" or fault line no longer describes anything.
            self._set_activity("")
            return

        if isinstance(event, TranscriptReady):
            if event.text.strip():
                self._append("You", event.text, "user")
            return

        if isinstance(event, AgentReplyReady):
            outcome = TurnOutcome(event.outcome)
            label = label_for(outcome)
            text = f"({label}) {event.text}" if label else event.text
            # Non-success answers are still JARVIS speaking, so they stay attributed to
            # JARVIS and keep the assistant styling -- only `TurnFailed` is the system
            # reporting on itself. The label says how to read the answer (Phase 9A).
            self._append("JARVIS", text, "assistant")
            if outcome.needs_the_user:
                self._set_activity(label)
            self.replyReceived.emit()
            return

        if isinstance(event, ReviewReady):
            self._review_id = event.review_id
            self._review_title = event.title
            self._review_text = event.text
            self._review_note = ""
            self.reviewChanged.emit()
            return

        if isinstance(event, ReviewResolved):
            if event.review_id == self._review_id:
                self._clear_review()
            return

        if isinstance(event, ToolCallRequested):
            name = subsystem_for(event.tool)
            self._set_subsystem(name)
            self._set_activity(name)
            self._log(f"{name} engaged")
            return

        if isinstance(event, ToolCallCompleted):
            name = subsystem_for(event.tool)
            # Cleared as soon as the tool returns. Holding the label until the end of
            # the turn left "CHRONOMETER" glowing under the readout while JARVIS was
            # already speaking, which claims work is happening that has finished.
            self._set_subsystem("")
            self._set_activity("" if event.ok else f"{name} fault")
            self._log(f"{name} {'complete' if event.ok else 'fault'}", ok=event.ok)
            return

        if isinstance(event, TaskInterrupted):
            done = event.steps_completed
            self._log(
                f"Interrupted task waiting: {done}/{event.step_count} step(s) done", ok=False
            )
            self._append(
                "JARVIS",
                f"A task from before was interrupted ({done}/{event.step_count} steps "
                f'done): "{event.objective}". Ask me to continue it, or run '
                "`jarvis task resume`.",
                "assistant",
            )
            return

        if isinstance(event, TaskStarted):
            verb = "Resuming task" if event.resumed else "Task started"
            self._set_activity(f"{verb}: {event.step_count} step(s)")
            self._log(f"{verb}: {event.step_count} step(s)")
            return

        if isinstance(event, TaskStepStarted):
            self._set_activity(f"Step {event.ordinal}/{event.total}")
            self._log(f"Step {event.ordinal}/{event.total}: {event.objective[:60]}")
            return

        if isinstance(event, TaskStepCompleted):
            good = event.status in ("done", "empty", "skipped")
            self._log(f"Step {event.ordinal}/{event.total} {event.status}", ok=good)
            return

        if isinstance(event, TaskRecoveryStarted):
            self._set_activity(f"Retrying step {event.ordinal}/{event.total}")
            self._log(f"Step {event.ordinal}/{event.total}: trying another way")
            return

        if isinstance(event, TaskStepVerifying):
            self._set_activity(f"Double-checking step {event.ordinal}/{event.total}")
            self._log(f"Step {event.ordinal}/{event.total}: double-checking the result")
            return

        if isinstance(event, TurnAcknowledged):
            self._append("JARVIS", event.text, "assistant")
            return

        if isinstance(event, PermissionRequested):
            # Until Phase 9A the interface said "thinking" while an approval dialog sat
            # waiting on the user -- so the one moment JARVIS is genuinely blocked *on
            # them* looked identical to the moment it is busy. The dialog itself arrives
            # on the approver's own signal; this is the surrounding status catching up.
            #
            # The reactor state is deliberately left alone. Its vocabulary is consumed by
            # frozen QML that tests specific strings, so an unrecognised state would fall
            # through every branch and render as idle -- which would be a worse lie than
            # the one being fixed. The core keeps animating, which is honest: the turn is
            # still open.
            self._set_activity(f"Waiting for you: {event.summary}")
            self._log(f"Approval needed: {event.tool}", ok=False)
            return

        if isinstance(event, PermissionResolved):
            self._set_activity("")
            self._log(
                f"{'Approved' if event.allowed else 'Declined'}: {event.tool}",
                ok=event.allowed,
            )
            return

        if isinstance(event, TaskFinished):
            good = event.status in ("complete",)
            # The activity line keeps the distinction the log line already made. A task
            # that ended BLOCKED or INCONCLUSIVE is not finished business, and clearing
            # the line to "" would present it as though it were (Phase 9A).
            self._set_activity(_TASK_ACTIVITY.get(event.status, ""))
            self._log(
                f"Task {event.status} ({event.steps_completed}/{event.step_count} steps)",
                ok=good,
            )
            return

        if isinstance(event, SessionStarted):
            self._log("System online")
            return

        if isinstance(event, ListeningStarted):
            self._log("Listening")
            return

        if isinstance(event, TranscriptionStarted):
            self._log("Transcribing")
            return

        if isinstance(event, SpeechStarted):
            self._log("Voice synthesis")
            return

        if isinstance(event, TurnFailed):
            self._set_activity(event.error)
            self._log("Fault", ok=False)
            # Labelled "Error", not "JARVIS": a failure is the system reporting on
            # itself, and attributing it to the assistant reads like something it said.
            self._append("Error", event.error, "error")
            return

        if isinstance(event, TurnCompleted):
            self._set_subsystem("")
            if event.reason == "cancelled":
                self._set_activity("Cancelled")
            elif event.reason == "no_speech" or event.reason == "answered":
                self._set_activity("")
            return

    # --- helpers -----------------------------------------------------------

    def _append(self, speaker: str, text: str, kind: str) -> None:
        had_history = self._transcript.rowCount() > 0
        self._transcript.append(speaker, text, kind)
        if not had_history:
            self.hasHistoryChanged.emit()

    def _tick_clock(self) -> None:
        stamp = time.localtime()
        clock = time.strftime("%I:%M %p", stamp).lstrip("0")
        date = time.strftime("%a, %d %b %Y", stamp).upper()
        if (clock, date) == (self._clock, self._date):
            return
        self._clock, self._date = clock, date
        self.clockChanged.emit()

    def _log(self, text: str, ok: bool = True) -> None:
        """Add a line to the activity feed, stamped with the time it happened."""
        first = self._feed.rowCount() == 0
        self._feed.prepend(text, time.strftime("%I:%M %p").lstrip("0"), ok)
        if first:
            self.hasActivityChanged.emit()

    def _set_subsystem(self, name: str) -> None:
        if name == self._subsystem:
            return
        self._subsystem = name
        self.subsystemChanged.emit()

    def _set_activity(self, text: str) -> None:
        if text == self._activity:
            return
        self._activity = text
        self.activityChanged.emit()

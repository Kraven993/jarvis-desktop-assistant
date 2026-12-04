"""The desktop entry point.

The whole trick here is ``qasync``: it runs the asyncio event loop *on* Qt's event
loop, in one thread. So the existing voice pipeline, agent loop and providers run
completely unmodified -- no worker threads to marshal across, no second loop, no
duplicated backend. The blocking parts (Whisper, audio playback) already hand
themselves to ``asyncio.to_thread``, which is what keeps the window painting while the
assistant is thinking.

What this module actually does is small: build the same ``Application`` the CLI builds,
swap in two objects that are user-interface flavoured but implement existing protocols
(a trigger backed by a button, an approver backed by a dialog), and hand the pipeline a
session to run in the background.

Run it with ``jarvis-gui``, or ``python -m jarvis.ui.desktop``. Add ``--demo`` (or set
``JARVIS_DEMO=1``) for the offline demonstration mode: everything real except the
reasoning, which is keyword matching and is labelled as simulated on screen.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRect, Qt, QUrl
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication, QMessageBox, QSplashScreen

from jarvis.app import build_application, build_voice_pipeline
from jarvis.config.settings import load_settings
from jarvis.core.agent.loop import new_session_id
from jarvis.providers import factory
from jarvis.providers.wake.manual import HybridTrigger, ManualTrigger
from jarvis.runtime.errors import JarvisError
from jarvis.ui.desktop.approver import GuiApprover
from jarvis.ui.desktop.icon import draw_mark, ensure_icon
from jarvis.ui.desktop.telemetry import SystemTelemetry
from jarvis.ui.desktop.view_model import JarvisViewModel

log = logging.getLogger("jarvis.ui.desktop")

_QML_DIR = Path(__file__).parent / "qml"

#: The single-instance channel. A second launch hands over to the running window
#: instead of opening a second microphone, database connection and voice on top of it.
_INSTANCE_KEY = "Jarvis.Assistant.Desktop"

#: The Windows AppUserModelID: what the taskbar groups and labels this process by.
_APP_ID = "Jarvis.Assistant.Desktop"

#: The designed window size, and how much screen it leaves free when it has to shrink.
_DESIGN_SIZE = (1120, 820)
_SCREEN_MARGIN = 40


def _route_qt_messages() -> None:
    """Send Qt's own warnings -- QML binding errors above all -- to jarvis.log.

    Under pythonw.exe there is no stderr, so a broken binding was invisible: the window
    simply looked wrong. Now it is a line in the log with the file and line number.
    """
    from PySide6.QtCore import QtMsgType, qInstallMessageHandler

    qt_log = logging.getLogger("jarvis.ui.desktop.qt")
    levels = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }

    def handler(kind: Any, context: Any, message: str) -> None:
        where = f" ({context.file}:{context.line})" if getattr(context, "file", None) else ""
        qt_log.log(levels.get(kind, logging.WARNING), "%s%s", message, where)

    qInstallMessageHandler(handler)


def _demo_requested(argv: list[str]) -> bool:
    return "--demo" in argv or os.environ.get("JARVIS_DEMO", "").strip() in ("1", "true", "yes")


def _hand_over_to_running_instance() -> bool:
    """True when another JARVIS window is already running (and was asked to come forward)."""
    socket = QLocalSocket()
    socket.connectToServer(_INSTANCE_KEY)
    if not socket.waitForConnected(400):
        return False
    socket.write(b"show")
    socket.flush()
    socket.waitForBytesWritten(400)
    socket.disconnectFromServer()
    return True


def _listen_for_second_launches(windows: list[Any]) -> QLocalServer:
    """Bring the window forward whenever JARVIS is launched again.

    Claimed straight after start-up, before the models load, so a second double-click
    during the splash is caught too. ``windows`` is filled in once the window exists.
    """
    QLocalServer.removeServer(_INSTANCE_KEY)  # a stale name left by a crashed run
    server = QLocalServer()
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)

    def _on_connection() -> None:
        connection = server.nextPendingConnection()
        if connection is not None:
            connection.disconnectFromServer()
        for window in windows:
            window.showNormal()
            window.raise_()
            window.requestActivate()

    server.newConnection.connect(_on_connection)
    if not server.listen(_INSTANCE_KEY):
        log.warning("single-instance guard unavailable: %s", server.errorString())
    return server


def _splash() -> QSplashScreen:
    """Shown while the models load, so a launch is never several seconds of nothing --
    which is exactly when people double-click the icon a second time."""
    width, height = 440, 300
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor("#00030A"))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.drawImage((width - 140) // 2, 44, draw_mark(140))
    painter.setPen(QColor("#8FB2C4"))
    font = QFont("Segoe UI", 9)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.4)
    painter.setFont(font)
    painter.drawText(QRect(0, 206, width, 24), Qt.AlignmentFlag.AlignCenter, "J A R V I S")
    painter.setPen(QColor("#2B93BC"))
    small = QFont("Segoe UI", 7)
    small.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.6)
    painter.setFont(small)
    painter.drawText(
        QRect(0, 236, width, 20), Qt.AlignmentFlag.AlignCenter, "INITIALISING SYSTEMS"
    )
    painter.end()
    return QSplashScreen(pixmap, Qt.WindowType.WindowStaysOnTopHint)


def _fit_to_screen(window: Any, app: QApplication) -> None:
    """Centre the window on the screen, shrinking it only if the screen is smaller.

    The window is frameless and declared at 1120 x 820, which at 125 % scaling on a
    1920 x 1080 laptop is taller than the space above the taskbar: it opened in the
    top-left corner with its bottom edge under the taskbar.
    """
    screen = app.primaryScreen()
    if screen is None:
        return
    area = screen.availableGeometry()
    width = min(_DESIGN_SIZE[0], area.width() - _SCREEN_MARGIN)
    height = min(_DESIGN_SIZE[1], area.height() - _SCREEN_MARGIN)
    window.setMinimumWidth(min(window.minimumWidth(), width))
    window.setMinimumHeight(min(window.minimumHeight(), height))
    window.setGeometry(
        area.x() + (area.width() - width) // 2,
        area.y() + (area.height() - height) // 2,
        width,
        height,
    )


def _google_label(settings: Any, memory: Any, demo: bool) -> str:
    """What the corner says about Google, from local records only -- nothing is contacted.

    A stored sign-in is reported as *unverified*: refreshes made during a run are kept in
    memory only, so a grant Google has since rejected can still look connected here, and
    the interface must not claim more than it knows.
    """
    if demo:
        return "GOOGLE · OFF IN DEMO MODE"
    if not settings.google.enabled:
        return "GOOGLE · NOT SET UP"
    try:
        from jarvis.google.service import GoogleAuthService
        from jarvis.google.types import AuthState

        state = GoogleAuthService(
            settings, store=memory.store if memory is not None else None
        ).status().state
    except Exception:
        log.debug("could not read the Google sign-in state", exc_info=True)
        return "GOOGLE · STATE UNKNOWN"
    if state in (AuthState.AUTHENTICATED, AuthState.TOKEN_EXPIRED):
        return "GOOGLE · STORED SIGN-IN, UNVERIFIED"
    if state is AuthState.REAUTH_REQUIRED:
        return "GOOGLE · RECONNECT NEEDED"
    if state is AuthState.NOT_AUTHENTICATED:
        return "GOOGLE · NOT CONNECTED"
    if state is AuthState.ERROR:
        return "GOOGLE · ERROR"
    return "GOOGLE · NOT SET UP"


def _mode_label(application: Any, demo: bool) -> str:
    if demo:
        return "OFFLINE DEMO · SIMULATED REASONING"
    name = str(getattr(application.llm, "name", "") or "model")
    return "LIVE · CLOUD MODEL ROUTER" if name == "router" else f"LIVE · {name.upper()}"


def _build_trigger(settings: object) -> tuple[ManualTrigger, HybridTrigger]:
    """The microphone button, plus an optional wake word behind the same interface.

    The wake detector is constructed but starts switched off. Building it is cheap --
    the model only loads on first use -- and having it ready means the toggle in the
    interface is instant rather than a two-second pause the first time.
    """
    manual = ManualTrigger()
    wake = None
    try:
        wake = factory.build_trigger(settings)  # type: ignore[arg-type]
        if not wake.is_available():
            log.info("wake word unavailable; the microphone button will be the only trigger")
            wake = None
    except JarvisError as exc:
        log.info("wake word could not be prepared (%s); continuing without it", exc)
        wake = None
    return manual, HybridTrigger(manual, wake, wake_enabled=False)


async def _run_session(application: Any, pipeline: object, session_id: str) -> None:
    """Drive the voice pipeline for as long as the window is open.

    Errors are logged rather than raised: the loop already handles a bad turn, so
    reaching here means the microphone is genuinely gone, and the window should stay up
    to say so rather than vanishing.

    The session bracket is here because this task's lifetime *is* the session's: it
    starts when the window is ready and is cancelled when the window closes. Opening it
    here is also what finally makes the view model's "System online" line appear -- it
    has always listened for `SessionStarted`, which nothing published (F-7).
    """
    async with application.session(session_id, label="desktop"):
        await _drive(pipeline, session_id)


async def _drive(pipeline: object, session_id: str) -> None:
    try:
        await pipeline.run_forever(session_id)  # type: ignore[attr-defined]
    except asyncio.CancelledError:
        raise
    except JarvisError as exc:
        log.error("the voice pipeline stopped: %s", exc)
    except Exception:
        log.exception("the voice pipeline stopped unexpectedly")


def _claim_windows_identity() -> None:
    """Tell Windows this process is JARVIS, not Python.

    The taskbar groups windows and picks their icon by *AppUserModelID*, which every
    process inherits from its launcher unless it says otherwise. Because the pip
    gui-script stub runs the app through pythonw.exe, the window was inheriting
    Python's identity -- Python's icon on the taskbar, and JARVIS grouped under Python.

    Setting an explicit ID before the first window is created fixes both. It must
    happen early: Windows caches the value the moment a window appears.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(_APP_ID)
    except Exception:
        # Cosmetic only; never worth failing a launch over.
        log.debug("could not set the Windows application id", exc_info=True)


def _claim_taskbar_button(window: Any, icon_path: Path | None) -> None:
    """Give the window's taskbar button the JARVIS icon and name.

    With an explicit AppUserModelID (see :func:`_claim_windows_identity`), the taskbar no
    longer shows Python's icon -- but, with no shortcut registered for that ID, it showed
    Windows' generic application icon instead of the window's own. The documented fix is
    the window's relaunch properties: icon, display name and command. Set before the
    window is first shown. Cosmetic: any failure is logged and ignored.
    """
    if sys.platform != "win32" or icon_path is None:
        return
    try:
        from win32com.propsys import propsys, pscon

        launcher = Path(sys.prefix) / "Scripts" / "jarvis-gui.exe"
        command = (
            f'"{launcher}"' if launcher.exists() else f'"{sys.executable}" -m jarvis.ui.desktop'
        )
        store = propsys.SHGetPropertyStoreForWindow(
            int(window.winId()), propsys.IID_IPropertyStore
        )
        for key, value in (
            (pscon.PKEY_AppUserModel_ID, _APP_ID),
            (pscon.PKEY_AppUserModel_RelaunchCommand, command),
            (pscon.PKEY_AppUserModel_RelaunchDisplayNameResource, "JARVIS"),
            (pscon.PKEY_AppUserModel_RelaunchIconResource, f"{icon_path},0"),
        ):
            store.SetValue(key, propsys.PROPVARIANTType(value))
        store.Commit()
    except Exception:
        log.debug("could not set the taskbar identity", exc_info=True)


def _describe_modules(application: Any, settings: Any) -> list[tuple[str, str, bool]]:
    """What the MODULES readout shows.

    Read from the application that was actually assembled, so the panel reports what is
    genuinely loaded rather than a hard-coded list that would keep claiming a provider
    is up after it had failed.
    """
    rows: list[tuple[str, str, bool]] = [
        ("Speech Recognition", settings.stt.model, True),
        ("Language Model", getattr(application.llm, "model", application.llm.name), True),
        ("Voice Synthesis", settings.tts.provider, True),
        ("Memory", "online" if application.memory is not None else "disabled",
         application.memory is not None),
        ("System Tools", f"{len(application.registry.all())} registered", True),
    ]
    return rows


def _fatal(title: str, error: Exception) -> int:
    """Report a startup failure in a window, and return the exit code.

    This exists because ``jarvis-gui.exe`` is a *windowed* program -- pip builds
    gui-scripts against pythonw.exe, which has no console attached. Anything written to
    stderr from here goes nowhere at all, so a fatal error looked, from the Start Menu,
    exactly like nothing happening. That is how the missing GEMINI_API_KEY became an
    invisible failure rather than a message.

    Both destinations are used: the dialog for the person who double-clicked the icon,
    and stderr for the case where somebody ran it from a terminal on purpose.
    """
    message = getattr(error, "message", None) or str(error)
    remediation = getattr(error, "remediation", None)

    print(f"{title}:\n{error}", file=sys.stderr)

    box = QMessageBox()
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle("JARVIS")
    box.setText(title)
    box.setInformativeText(
        f"{message}\n\n{remediation}" if remediation else message
    )
    box.exec()
    return 1


def main() -> int:
    """Launch the interface."""
    import qasync

    # The application object comes first, before anything that can fail, so that every
    # failure below this line has a way to show itself. Nothing here touches the screen
    # until something goes wrong or the window loads.
    _claim_windows_identity()
    _route_qt_messages()
    demo = _demo_requested(sys.argv)

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("JARVIS")
    qt_app.setApplicationDisplayName("JARVIS")
    qt_app.setOrganizationName("JARVIS")
    qt_app.setDesktopFileName("JARVIS")

    if _hand_over_to_running_instance():
        return 0  # the running window was brought forward: one JARVIS at a time
    windows: list[Any] = []
    instance_server = _listen_for_second_launches(windows)

    splash = _splash()
    splash.show()
    qt_app.processEvents()

    try:
        settings = load_settings()
        settings.ensure_dirs()
    except Exception as exc:
        # Usually a malformed config.toml. There are no settings yet, so there is no
        # log directory to point at either -- the message is all we have.
        splash.close()
        return _fatal("JARVIS could not read its configuration", exc)

    loop = qasync.QEventLoop(qt_app)
    asyncio.set_event_loop(loop)

    approver = GuiApprover(timeout_s=settings.permissions.approval_timeout_s)

    demo_llm = None
    if demo:
        from jarvis.providers.llm.demo import OfflineDemoLLM

        demo_llm = OfflineDemoLLM()
        # Google off for the whole run, not just unused by the keyword model: an
        # "assignment" request is routed to the assignment coordinator, which would call
        # Classroom itself. In demo mode nothing outside this machine is contacted.
        settings.google.enabled = False
        # The planner hands the model its own scaffolding rather than the user's words,
        # which keyword matching cannot read; multi-step requests run direct instead.
        settings.planner.enabled = False
    try:
        application = build_application(settings, approver=approver, llm=demo_llm)
    except JarvisError as exc:
        splash.close()
        return _fatal("JARVIS could not start", exc)
    if demo:
        log.info("offline demo mode: replies come from keyword matching, not a model")

    icon_path = ensure_icon(Path(settings.paths.home))
    qt_app.setWindowIcon(QIcon(str(icon_path)) if icon_path is not None else QIcon())

    manual, hybrid = _build_trigger(settings)
    view_model = JarvisViewModel(application.bus, manual, hybrid)
    view_model.describe_modules(_describe_modules(application, settings))
    view_model.describe_runtime(
        _mode_label(application, demo),
        demo,
        _google_label(settings, application.memory, demo) + " · SUBMISSION OFF",
    )
    if application.reviews is not None:
        # The prepared-work review panel records the user's decision through the same
        # ReviewService the CLI uses -- as "human:desktop". There is no model path here.
        view_model.bind_reviews(application.reviews, settings)
    telemetry = SystemTelemetry()

    try:
        pipeline = build_voice_pipeline(application, trigger=hybrid)
    except JarvisError as exc:
        application.close()
        splash.close()
        return _fatal("JARVIS could not open the audio stack", exc)

    # Cancel is the pipeline's own; the view model only pulls the handle.
    view_model.cancel_requested = pipeline.cancel_turn

    engine = QQmlApplicationEngine()
    engine.addImportPath(str(_QML_DIR))
    context = engine.rootContext()
    context.setContextProperty("vm", view_model)
    context.setContextProperty("approver", approver)
    context.setContextProperty("telemetry", telemetry)
    engine.load(QUrl.fromLocalFile(str(_QML_DIR / "Main.qml")))

    if not engine.rootObjects():
        application.close()
        splash.close()
        return _fatal(
            "JARVIS could not load its interface",
            JarvisError(
                "The QML failed to load.",
                remediation=f"See the QML errors in {settings.paths.log_dir / 'jarvis.log'}",
            ),
        )

    window: Any = engine.rootObjects()[0]  # the QML Window: a QQuickWindow
    # Declared hidden in QML: placed, sized and given its taskbar identity first, then shown
    # once -- rather than appearing in a corner and jumping, with a generic taskbar icon.
    _fit_to_screen(window, qt_app)
    _claim_taskbar_button(window, icon_path)
    window.show()
    splash.close()  # the QML window is a QWindow, not a widget, so not splash.finish()
    window.raise_()
    window.requestActivate()  # the splash held the focus; give it to the window
    windows.append(window)

    session_id = new_session_id()
    session_task: asyncio.Task[None] | None = None

    def _shutdown() -> None:
        """Stop the pipeline and close the database once, on the way out."""
        instance_server.close()
        telemetry.stop()
        pipeline.stop()
        pipeline.cancel_turn()
        if session_task is not None:
            session_task.cancel()
        if application.memory is not None:
            # The durable half, done synchronously because Qt's shutdown is
            # synchronous and the event loop may not get another turn: cancelling the
            # session task above *should* run its `finally`, but "should" is not good
            # enough for the record of when a session ended. `end_session` is an
            # UPDATE, so doing it here and again in the bracket is harmless.
            #
            # The `SessionEnded` *event* may be lost on an abrupt window close. That is
            # the ordinary standing of everything on this bus -- observability is never
            # authoritative -- and nothing reads it to make a decision.
            application.memory.end_session(session_id)
        application.close()

    qt_app.aboutToQuit.connect(_shutdown)

    # Ctrl+C in a terminal should still close the window when launched for debugging.
    # signal.signal refuses to work off the main thread, which is not worth crashing over.
    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGINT, lambda *_: qt_app.quit())

    log.info("desktop interface ready (session %s)", session_id)

    async def _announce_resumable() -> None:
        """One notice on the bus if a task from a previous run did not finish."""
        pending = application.resumable_task()
        if pending is None:
            return
        from jarvis.runtime.events import TaskInterrupted

        done = len([s for s in pending.steps if s.status.finished])
        await application.bus.publish(
            TaskInterrupted(
                task_id=pending.task_id,
                objective=pending.objective,
                steps_completed=done,
                step_count=len(pending.steps),
            )
        )

    with loop:
        loop.create_task(_announce_resumable())
        session_task = loop.create_task(_run_session(application, pipeline, session_id))
        loop.run_forever()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

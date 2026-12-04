"""Does the interface actually load?

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_desktop_qml.py

QML errors are runtime errors -- a typo in a binding produces a window that is blank or
missing, not an import failure. So this loads the real QML with the real view model and
asserts both that a window came back and that Qt logged no warnings, which is the only
way a broken binding gets caught before it is on screen.

Runs on Qt's ``offscreen`` platform, so it needs no display. Note that offscreen has no
fonts at all, which is why this checks structure and warnings rather than appearance.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="the desktop extra is not installed")

# Must be set before any Qt application object exists.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication, QMessageBox

from jarvis.providers.wake.manual import HybridTrigger, ManualTrigger
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import SpeechStarted
from jarvis.ui.desktop.approver import GuiApprover
from jarvis.ui.desktop.telemetry import SystemTelemetry
from jarvis.ui.desktop.view_model import JarvisViewModel

QML_DIR = Path(__file__).parent.parent / "jarvis" / "ui" / "desktop" / "qml"


@pytest.fixture(scope="module")
def qt_app():
    """One QApplication for the module. Qt allows exactly one per process.

    QApplication rather than QGuiApplication because the startup error path shows a
    QMessageBox, and the widgets dialogs need the widgets application object.
    """
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def loaded(qt_app):
    """Load Main.qml, collecting any warnings Qt emits while doing so."""
    manual = ManualTrigger()
    view_model = JarvisViewModel(EventBus(), manual, HybridTrigger(manual))
    approver = GuiApprover()

    warnings: list[str] = []
    engine = QQmlApplicationEngine()
    engine.warnings.connect(
        lambda errors: warnings.extend(error.toString() for error in errors)
    )
    engine.addImportPath(str(QML_DIR))
    engine.rootContext().setContextProperty("vm", view_model)
    engine.rootContext().setContextProperty("approver", approver)
    engine.rootContext().setContextProperty("telemetry", SystemTelemetry())
    engine.load(QUrl.fromLocalFile(str(QML_DIR / "Main.qml")))

    yield engine, warnings, view_model
    engine.deleteLater()


def test_the_qml_files_are_all_present() -> None:
    """They are package data; a missing one only shows up at launch otherwise."""
    expected = {
        "Main.qml",
        "Theme.qml",
        "ReactorCore.qml",
        "MarkerRing.qml",
        "OrbitDot.qml",
        "TickRing.qml",
        "ArcRing.qml",
        "Waveform.qml",
        "HudPanel.qml",
        "Horizon.qml",
        "MicControl.qml",
        "TelemetryPanel.qml",
        "FeedList.qml",
        "StatusDot.qml",
        "TranscriptView.qml",
        "WindowButton.qml",
        "DialogButton.qml",
        "qmldir",
    }
    assert expected <= {path.name for path in QML_DIR.iterdir()}


def test_every_reusable_component_is_declared_in_qmldir() -> None:
    """A component missing from qmldir resolves by filename until one day it does not.

    ``Main.qml`` is excluded on purpose: it is the root document, loaded by URL, and is
    not a component anything else instantiates.
    """
    qmldir = (QML_DIR / "qmldir").read_text(encoding="utf-8")
    for path in QML_DIR.glob("*.qml"):
        if path.name == "Main.qml":
            continue
        assert path.name in qmldir, f"{path.name} is not registered in qmldir"


def test_the_window_loads(loaded) -> None:
    engine, _warnings, _vm = loaded
    roots = engine.rootObjects()

    assert roots, "Main.qml produced no root object"
    assert roots[0].property("title") == "JARVIS"


def test_loading_produces_no_qml_warnings(loaded) -> None:
    """The real value of this file.

    A binding typo, a `parent` that does not resolve, an anchor Qt refuses -- all of
    these are warnings that leave a window standing but subtly broken.
    """
    _engine, warnings, _vm = loaded
    assert warnings == [], "QML emitted warnings:\n  " + "\n  ".join(warnings)


def test_the_window_reads_state_from_the_view_model(loaded) -> None:
    engine, _warnings, view_model = loaded
    window = engine.rootObjects()[0]

    assert window.property("state_") == "idle"

    view_model._on_event(SpeechStarted(text="hi"))

    assert window.property("state_") == "speaking", (
        "the window must follow the view model, which follows the bus"
    )


# --- the startup error path ------------------------------------------------
#
# Regression guard for a real failure: jarvis-gui.exe is built against pythonw.exe and
# has no console, so a fatal error reported only to stderr was invisible -- launching
# from the Start Menu looked exactly like nothing happening. Every fatal path must put
# something on the screen.


def test_a_startup_failure_shows_a_dialog(qt_app) -> None:
    from jarvis.runtime.errors import ConfigError
    from jarvis.ui.desktop.app import _fatal

    seen: dict[str, str] = {}

    def capture() -> None:
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, QMessageBox):
                seen["text"] = widget.text()
                seen["informative"] = widget.informativeText()
                widget.accept()

    QTimer.singleShot(100, capture)
    code = _fatal(
        "JARVIS could not start",
        ConfigError("GEMINI_API_KEY is not set.", remediation="Put it in .env"),
    )

    assert code == 1
    assert seen, "a fatal startup error must be shown on screen, not only on stderr"
    assert seen["text"] == "JARVIS could not start"
    assert "GEMINI_API_KEY is not set." in seen["informative"]
    assert "Put it in .env" in seen["informative"], "the remedy must reach the user too"


def test_every_fatal_startup_path_uses_the_dialog() -> None:
    """No fatal path may go back to printing at a console that does not exist."""
    source = (
        Path(__file__).parent.parent / "jarvis" / "ui" / "desktop" / "app.py"
    ).read_text(encoding="utf-8")
    body = source.split("def main()", 1)[1]

    assert "return 1" not in body, "a bare 'return 1' in main() is a silent exit"
    assert body.count("_fatal(") >= 4, "a startup failure path is not reporting itself"


# --- interaction -----------------------------------------------------------
#
# These drive the real QML hit targets rather than calling the view model's slots, so
# they catch the class of bug where the control is present, bound and visible, but
# something invisible sits over it -- which a slot-level test cannot see.


def test_clicking_the_microphone_asks_for_a_turn(loaded) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    engine, _warnings, view_model = loaded
    window = engine.rootObjects()[0]
    window.setWidth(1080)
    window.setHeight(720)
    window.setVisible(True)
    _settle(500)

    centre = window.property("micCentre")
    assert centre is not None and centre.x() > 0, "the microphone is not laid out"

    trigger = view_model._manual
    assert trigger.pending is False

    QTest.mouseClick(
        window,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        QPoint(int(centre.x()), int(centre.y())),
    )
    _settle(200)

    assert trigger.pending is True, "the click never reached the trigger"


def test_escape_cancels_the_turn(loaded) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    engine, _warnings, view_model = loaded
    window = engine.rootObjects()[0]
    window.setWidth(1080)
    window.setHeight(720)
    window.setVisible(True)
    _settle(400)

    calls: list[bool] = []
    view_model.cancel_requested = lambda: (calls.append(True), True)[1]

    QTest.keyClick(window, Qt.Key.Key_Escape)
    _settle(200)

    assert calls == [True]


def test_the_review_sheet_does_not_cover_the_window_without_a_review(loaded) -> None:
    """`anchors.fill` on the panel once pinned an empty review sheet over everything."""
    from PySide6.QtCore import QObject

    engine, _warnings, view_model = loaded
    window = engine.rootObjects()[0]
    window.setWidth(1080)
    window.setHeight(720)
    window.setVisible(True)
    _settle(30)  # not after an animation: it must never have been on screen at all

    panel = window.findChild(QObject, "reviewPanel")
    assert panel is not None
    assert view_model.hasReview is False
    assert panel.property("visible") is False
    assert panel.property("y") >= window.height() - 4


def test_typing_anywhere_submits_a_typed_request(loaded) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    engine, _warnings, view_model = loaded
    window = engine.rootObjects()[0]
    window.setWidth(1080)
    window.setHeight(720)
    window.setVisible(True)
    _settle(400)

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QKeyEvent

    for ch in "what time is it":
        key = Qt.Key.Key_Space if ch == " " else Qt.Key(ord(ch.upper()))
        for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            QCoreApplication.sendEvent(
                window, QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier, ch)
            )
    QTest.keyClick(window, Qt.Key.Key_Return)
    _settle(200)

    info = view_model._manual.take()
    assert info.source == "typed" and info.text == "what time is it"


def _settle(ms: int) -> None:
    """Run the event loop briefly so bindings and animations catch up."""
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()

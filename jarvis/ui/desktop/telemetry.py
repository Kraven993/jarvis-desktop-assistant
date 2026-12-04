"""Live machine readings for the interface.

Every number the HUD displays is measured. Nothing here invents a plausible-looking
value: an instrument panel that shows made-up figures is worse than one that shows
nothing, because you cannot tell which readings to believe.

Sampling is deliberately slow (two seconds) and non-blocking. This is decoration at the
edge of the screen, and it must never take time away from transcription, which is the
one thing on this machine that is genuinely CPU-bound.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Property, QObject, QTimer, Signal

log = logging.getLogger("jarvis.ui.desktop.telemetry")

#: Milliseconds between samples. Slow enough to be free, quick enough that the bars
#: visibly respond when the assistant starts thinking.
_INTERVAL_MS = 2000


class SystemTelemetry(QObject):
    """CPU, memory and disk, as fractions between 0 and 1."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cpu = 0.0
        self._ram = 0.0
        self._disk = 0.0
        self._available = True

        try:
            import psutil

            # The first call to cpu_percent establishes a baseline and always returns
            # 0.0; get it out of the way here so the first displayed value is real.
            psutil.cpu_percent(interval=None)
        except Exception:
            log.info("psutil unavailable; telemetry will stay blank", exc_info=True)
            self._available = False

        self._timer = QTimer(self)
        self._timer.setInterval(_INTERVAL_MS)
        self._timer.timeout.connect(self._sample)
        if self._available:
            self._timer.start()
            self._sample()

    @Property(float, notify=changed)
    def cpu(self) -> float:
        return self._cpu

    @Property(float, notify=changed)
    def ram(self) -> float:
        return self._ram

    @Property(float, notify=changed)
    def disk(self) -> float:
        return self._disk

    @Property(bool, constant=True)
    def available(self) -> bool:
        return self._available

    def stop(self) -> None:
        self._timer.stop()

    def _sample(self) -> None:
        try:
            import psutil

            cpu = psutil.cpu_percent(interval=None) / 100.0
            ram = psutil.virtual_memory().percent / 100.0
            disk = psutil.disk_usage("/").percent / 100.0
        except Exception:
            # A reading that fails once should not kill the timer or the interface.
            log.debug("telemetry sample failed", exc_info=True)
            return

        if (cpu, ram, disk) == (self._cpu, self._ram, self._disk):
            return
        self._cpu, self._ram, self._disk = cpu, ram, disk
        self.changed.emit()

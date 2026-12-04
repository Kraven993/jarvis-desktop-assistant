"""The application icon, drawn rather than shipped.

Generated from the same palette and geometry as the reactor, so the icon and the
interface cannot drift apart, and there is no binary in the repository to keep in sync
with a design that is still moving.

The ``.ico`` container is assembled by hand. Qt's ICO plugin is read-only in most
builds, but the format has allowed a PNG payload since Vista, and the wrapper around it
is a six-byte header plus one sixteen-byte directory entry -- considerably less trouble
than taking on Pillow for one file.
"""

from __future__ import annotations

import logging
import struct
from math import cos, pi, sin
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen

log = logging.getLogger("jarvis.ui.desktop.icon")

SIZE = 256

_BACKGROUND = QColor("#00030A")
_GLOW = QColor("#3FC6EE")
_GLOW_DIM = QColor("#0E4A63")
_GLOW_HOT = QColor("#DFF7FF")


def draw_mark(size: int = SIZE) -> QImage:
    """The reactor reduced to what still reads at sixteen pixels.

    Three elements survive that far down: the dark tile, one bright ring, and the ring
    of segments. Everything else -- graduations, arcs, bloom -- becomes noise well
    before then, so it is left out rather than scaled down.
    """
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)

    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    centre = QPointF(size / 2, size / 2)

    # A rounded tile, so the mark has a body on light and dark taskbars alike.
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_BACKGROUND)
    painter.drawRoundedRect(0, 0, size, size, size * 0.22, size * 0.22)

    # Outer graduation ring.
    painter.setBrush(_GLOW_DIM)
    for index in range(36):
        angle = index * 2 * pi / 36
        radius = size * 0.010
        painter.drawEllipse(
            QPointF(
                centre.x() + size * 0.395 * cos(angle),
                centre.y() + size * 0.395 * sin(angle),
            ),
            radius,
            radius,
        )

    # The containing ring.
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(_GLOW, size * 0.020))
    painter.drawEllipse(centre, size * 0.30, size * 0.30)

    # The segments: ten chevrons on a ring, the icon's whole identity.
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_GLOW_HOT)
    for index in range(10):
        angle = index * 2 * pi / 10 - pi / 2
        painter.save()
        painter.translate(
            centre.x() + size * 0.205 * cos(angle),
            centre.y() + size * 0.205 * sin(angle),
        )
        painter.rotate(index * 36)
        w, h = size * 0.070, size * 0.105
        painter.drawRoundedRect(QRectF(-w / 2, -h / 2, w, h), w * 0.3, w * 0.3)
        painter.restore()

    # The hub.
    painter.setBrush(_BACKGROUND)
    painter.setPen(QPen(_GLOW, size * 0.008))
    painter.drawEllipse(centre, size * 0.115, size * 0.115)

    painter.end()
    return image


def to_ico(image: QImage) -> bytes:
    """Wrap a PNG in an ICO container."""
    buffer = QBuffer(QByteArray())
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    # PySide6's stub declares `format` as bytes and keyword-capable; the runtime
    # accepts neither. A plain positional str is what actually works, so the stub is
    # what gets overridden here, not the behaviour.
    image.save(buffer, "PNG")  # type: ignore[call-overload]
    png = buffer.data().data()
    buffer.close()

    header = struct.pack("<HHH", 0, 1, 1)  # reserved, type 1 (icon), one image
    entry = struct.pack(
        "<BBBBHHII",
        0 if image.width() >= 256 else image.width(),  # 0 means 256
        0 if image.height() >= 256 else image.height(),
        0,  # palette colours
        0,  # reserved
        1,  # colour planes
        32,  # bits per pixel
        len(png),
        len(header) + 16,  # offset to the payload
    )
    return header + entry + png


def ensure_icon(home: Path) -> Path | None:
    """Return the icon path, drawing it if it is not there yet.

    Returns ``None`` rather than raising if it cannot be drawn: a missing icon is a
    cosmetic problem, and it must never be the reason the assistant fails to start.
    """
    destination = home / "jarvis.ico"
    if destination.exists():
        return destination
    try:
        home.mkdir(parents=True, exist_ok=True)
        image = draw_mark()
        destination.write_bytes(to_ico(image))
        image.save(str(home / "jarvis.png"), "PNG")  # type: ignore[call-overload]
    except Exception:
        # Logged, not swallowed. A silent failure here is how the icon quietly went
        # missing while everything reported success.
        log.warning("could not draw the application icon", exc_info=True)
        return None
    return destination

"""Draw the JARVIS application icon into ~/.jarvis/.

Run:  .venv\Scripts\python.exe scripts/make_icon.py

The drawing itself lives in :mod:`jarvis.ui.desktop.icon`, because the application
needs it at runtime and an app package must not import from a scripts directory. This
is a command-line front door onto it, used by scripts/install_shortcuts.ps1.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtGui import QGuiApplication

from jarvis.config.settings import load_settings
from jarvis.ui.desktop.icon import draw_mark, to_ico


def main() -> int:
    QGuiApplication([])  # a QPainter needs an application object, even offscreen

    settings = load_settings()
    settings.ensure_dirs()
    home = settings.paths.home

    image = draw_mark()
    (home / "jarvis.ico").write_bytes(to_ico(image))
    image.save(str(home / "jarvis.png"), "PNG")  # type: ignore[call-overload]

    print(f"icon written to {home / 'jarvis.ico'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

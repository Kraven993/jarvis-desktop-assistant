"""Logging setup.

A desktop agent has no web server to own its stdout, so it has to configure its own.
This matters more than it sounds: the questions you actually need answered when voice
misbehaves -- why did the wake word fire, where did those four seconds go, what did
the model send back -- are unanswerable without timestamped records.

Two sinks:
  * console, at the configured level, deliberately terse so it does not fight with the
    Rich UI during a conversation;
  * a rotating file at ``~/.jarvis/logs/jarvis.log``, always at DEBUG, because the
    interesting failure is usually the one you have already scrolled past.
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

_CONSOLE_FORMAT = "%(levelname).1s %(name)s: %(message)s"
_FILE_FORMAT = "%(asctime)s %(levelname)-8s %(name)-28s %(message)s"

# 2 MB x 5 keeps roughly a week of chatty voice logs without unbounded growth.
_MAX_BYTES = 2 * 1024 * 1024
_BACKUP_COUNT = 5

_configured = False


def configure_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Install the console and file handlers on the ``jarvis`` logger.

    Idempotent: calling it twice does not double every log line, which would
    otherwise happen when both the CLI and a test fixture configure logging.
    """
    global _configured
    if _configured:
        return

    root = logging.getLogger("jarvis")
    root.setLevel(logging.DEBUG)  # Handlers filter; the logger itself must pass DEBUG through.
    root.propagate = False

    # Imported inside the function so configuring logging does not drag the Google
    # package (and through it, settings) into the import graph of every module that
    # only wanted a logger.
    from jarvis.google.redact import SECRET_FILTER

    console = logging.StreamHandler()
    console.setLevel(getattr(logging, level.upper(), logging.INFO))
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    console.addFilter(SECRET_FILTER)
    root.addHandler(console)

    if log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                log_dir / "jarvis.log",
                maxBytes=_MAX_BYTES,
                backupCount=_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
            # The file handler logs at DEBUG and keeps a week of history, so it is the
            # sink a leaked credential would linger in longest. It gets the filter too.
            file_handler.addFilter(SECRET_FILTER)
            root.addHandler(file_handler)
        except OSError as exc:
            # Losing the file log is survivable; losing the process over it is not.
            # The console handler is already attached, so this warning is visible.
            root.warning("file logging disabled (%s): %s", log_dir, exc)

    _configured = True


def reset_logging() -> None:
    """Tear the handlers down. For tests only."""
    global _configured
    root = logging.getLogger("jarvis")
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    _configured = False

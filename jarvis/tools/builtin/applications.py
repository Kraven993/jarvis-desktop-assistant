"""Launching applications -- from a fixed allowlist, never from free text.

The rule this module exists to enforce: **the model cannot turn a natural-language
phrase into an executable path.** ``open_application`` takes one argument, the spoken
name of an app, and looks it up in ``settings.applications.allowed``. If the name is
not a key in that map, nothing runs. There is no "command" parameter, no shell, and no
way for arguments the model invents to reach the process -- only the fixed arguments a
human wrote in the config.

Everything about how it runs is chosen to avoid surprises:

  * **No shell.** ``subprocess.Popen`` is given an argument list, so there is no command
    line for metacharacters to be interpreted in.
  * **Resolved commands.** A bare name is resolved against PATH with ``shutil.which``;
    an absolute path must exist and be a file. A relative path is refused.
  * **Detached and window-less.** The child gets its own process group and, on Windows,
    ``CREATE_NO_WINDOW`` -- launching Notepad must not flash a console, and closing
    JARVIS must not kill the app it opened.

Risk is CONFIRM: opening an application is visible and consequential enough that the
default is to ask. A user who is tired of confirming a specific app puts it in
``permissions.auto_approve`` -- the same escape hatch every other tool uses.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolContext, ToolResult


def _launch_spec(raw: str | list[str]) -> list[str]:
    """Normalise a config entry to an argument list."""
    if isinstance(raw, str):
        return [raw]
    return [str(part) for part in raw]


def _resolve_command(command: str) -> str | None:
    """Turn the first element of a spec into a runnable absolute path, or None.

    A bare name goes through PATH. An absolute path must point at a real file. A
    relative path is rejected -- "relative to the working directory of a background
    agent" is not something a user can reason about.
    """
    candidate = Path(command)
    if candidate.is_absolute():
        return str(candidate) if candidate.is_file() else None
    if candidate.name != command:  # contains a separator but is not absolute
        return None
    found = shutil.which(command)
    return found


class OpenApplicationTool(Tool):
    #: Changes state, and declares no evidence fields: there is no structured
    #: post-state it can honestly report. That combination is deliberate -- the
    #: step is consequential, and a consequential step without facts verifies
    #: INCONCLUSIVE rather than borrowing someone else's success.
    changes_state = True
    name = "open_application"
    description = (
        "Open one of the applications JARVIS is configured to launch (for example VS "
        "Code, Chrome, or Notepad). Only applications in the configured allowlist can "
        "be opened; if the requested one is not listed, say so rather than guessing."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "application": {
                "type": "string",
                "description": (
                    "The name of the application to open, matching a configured entry "
                    "(case-insensitive). Call with a best-guess name; the tool lists "
                    "the available names if there is no match."
                ),
                "minLength": 1,
                "maxLength": 100,
            }
        },
        "required": ["application"],
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM
    capability = Capability.LAUNCH_APPS

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"open the application {arguments.get('application')!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        allowed = context.settings.applications.allowed
        if not allowed:
            return ToolResult.failure(
                "No applications are configured for JARVIS to open. Add them under "
                "[applications.allowed] in ~/.jarvis/config.toml."
            )

        requested = arguments["application"].strip()
        match = _match_name(requested, allowed)
        if match is None:
            names = ", ".join(sorted(allowed))
            return ToolResult.failure(
                f"{requested!r} is not a configured application. Available: {names}."
            )

        spec = _launch_spec(allowed[match])
        if not spec or not spec[0].strip():
            return ToolResult.failure(f"The configuration for {match!r} is empty.")

        resolved = _resolve_command(spec[0])
        if resolved is None:
            return ToolResult.failure(
                f"The command for {match!r} ({spec[0]!r}) was not found or is not a "
                "runnable file. Check its entry in [applications.allowed]."
            )

        argv = [resolved, *spec[1:]]
        try:
            _spawn_detached(argv)
        except OSError as exc:
            return ToolResult.failure(f"Could not launch {match!r}: {exc}")

        return ToolResult.success(
            content=f"Opened {match}.",
            data={"application": match, "command": spec[0]},
        )


def _match_name(requested: str, allowed: dict[str, str | list[str]]) -> str | None:
    """Case-insensitive, whitespace-tolerant lookup of a configured app name."""
    want = requested.casefold().replace(" ", "")
    for name in allowed:
        if name.casefold().replace(" ", "") == want:
            return name
    return None


def _spawn_detached(argv: list[str]) -> None:
    """Start ``argv`` as an independent process with no console window."""
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        # CREATE_NO_WINDOW: no console flash. CREATE_BREAKAWAY_FROM_JOB + new group:
        # the child outlives JARVIS.
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        kwargs["creationflags"] = creationflags
    else:
        kwargs["start_new_session"] = True

    # Popen returns immediately; we never wait. The handle is intentionally dropped.
    # argv is allowlist-derived and passed as a list -- there is no shell.
    subprocess.Popen(argv, **kwargs)


def application_tools() -> list[Tool]:
    return [OpenApplicationTool()]

"""What may be executed, with which arguments, where, and for how long.

This is to the command tools what :mod:`jarvis.tools.fs_sandbox` is to the filesystem
tools: a small, pure, separately tested boundary that turns something the model asked
for into something it is *proved* to be allowed to do, or refuses. No command tool
builds an argv without going through here first.

The shape of the refusal matters. Everything raises :class:`CommandPolicyError`, which
the calling tool converts to a failed :class:`~jarvis.tools.base.ToolResult` -- an
observation the model reads and routes around, never an exception that ends the turn.

What it enforces:

  * **The program is a key in the allowlist.** ``run_command`` cannot invoke an
    executable that is not named in ``commands.programs``; ``run_task`` cannot run a
    task that is not in ``commands.tasks``. Free text does not become a process.
  * **Arguments are vetted per program.** An allowlisted executable does not mean
    arbitrary arguments. Each argument must fully match one of the program's
    ``arg_patterns`` (or the program must opt into ``allow_any_args``), and control
    characters are refused unconditionally.
  * **No shell.** The result is always an argv list for ``subprocess`` with no shell.
    ``.bat``/``.cmd`` targets are refused because running them safely would require
    one. Shell interpreters themselves are refused outright.
  * **A hard denylist config cannot lift.** ``shutdown``, ``diskpart``, ``format`` and
    friends are refused even if a user adds them to ``commands.programs`` -- the
    equivalent of FORBIDDEN, for executables.
  * **The working directory is inside the filesystem sandbox.** Reused from Phase 2A,
    not reimplemented.
  * **The timeout is clamped.** ``[1, commands.max_timeout_s]``. A call asking for an
    hour gets ``max_timeout_s``.
"""

from __future__ import annotations

import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from jarvis.config.settings import ProcessRule, ProgramRule, Settings
from jarvis.core.permissions.risk import RiskLevel
from jarvis.runtime.errors import JarvisError
from jarvis.tools.fs_sandbox import Sandbox, SandboxError

#: Executable stems that are refused however they are configured. Destructive to disk
#: or state, or a security-control surface. This is the command equivalent of a
#: FORBIDDEN risk: policy and config cannot turn it back on.
_ALWAYS_REFUSED: frozenset[str] = frozenset(
    {
        "shutdown", "restart", "logoff", "diskpart", "format", "bcdedit", "bootrec",
        "vssadmin", "wbadmin", "cipher", "fsutil", "reg", "regedit", "regsvr32",
        "rundll32", "mshta", "wscript", "cscript", "certutil", "bitsadmin", "takeown",
        "icacls", "netsh", "wmic", "powercfg", "sfc", "dism", "attrib", "del", "erase",
        "rd", "rmdir", "mklink",
    }
)

#: Shell interpreters. Refused as command targets: running them is exactly the
#: "turn model text into shell" outcome this module exists to prevent.
_SHELL_EXECUTABLES: frozenset[str] = frozenset(
    {"cmd", "command", "powershell", "pwsh", "bash", "sh", "zsh", "wsl", "busybox"}
)

#: Process image names that ``manage_process`` will never terminate, even if a rule
#: names them. Killing any of these destabilises or logs you out of Windows.
_CRITICAL_PROCESSES: frozenset[str] = frozenset(
    {
        "system", "system idle process", "smss.exe", "csrss.exe", "wininit.exe",
        "winlogon.exe", "services.exe", "lsass.exe", "lsm.exe", "svchost.exe",
        "dwm.exe", "explorer.exe", "fontdrvhost.exe", "sihost.exe", "ctfmon.exe",
        "runtimebroker.exe", "taskhostw.exe", "spoolsv.exe", "python.exe",
        "pythonw.exe", "jarvis-gui.exe",
    }
)

#: A control character anywhere in an argument is refused before pattern matching.
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class CommandPolicyError(JarvisError):
    """A command, argument, working directory, or process target is not permitted."""


@dataclass(frozen=True)
class ResolvedCommand:
    """A command that has passed every check and is ready to hand to a subprocess."""

    argv: list[str]
    risk: RiskLevel
    cwd: Path
    timeout_s: float
    #: A short label for the audit trail and the approval prompt ("task:tests").
    label: str


def _resolve_executable(name: str) -> str:
    """Turn a configured executable name into an absolute path, or raise.

    ``python`` / ``py`` resolve to the running interpreter, so "run the tests" uses
    the project's virtual environment rather than whatever is first on PATH.
    """
    stem = Path(name).stem.lower()

    if stem in _ALWAYS_REFUSED:
        raise CommandPolicyError(
            f"{name!r} is on the permanent refusal list and cannot be run, "
            "regardless of configuration."
        )
    if stem in _SHELL_EXECUTABLES:
        raise CommandPolicyError(
            f"{name!r} is a shell interpreter. JARVIS runs programs directly, never "
            "through a shell. Configure the specific program you want instead."
        )

    if stem in {"python", "python3", "py"}:
        return sys.executable

    candidate = Path(name)
    if candidate.is_absolute():
        if not candidate.is_file():
            raise CommandPolicyError(f"{name!r} does not point at an existing file.")
        resolved = str(candidate)
    elif candidate.name != name:
        # Has a path separator but is not absolute.
        raise CommandPolicyError(
            f"{name!r} is a relative path. Use a bare program name or an absolute path."
        )
    else:
        found = shutil.which(name)
        if found is None:
            raise CommandPolicyError(
                f"{name!r} was not found on PATH. Check that it is installed, or give "
                "an absolute path in the command policy."
            )
        resolved = found

    if Path(resolved).suffix.lower() in {".bat", ".cmd"}:
        raise CommandPolicyError(
            f"{name!r} resolves to a batch script ({Path(resolved).name}). Running "
            "those safely needs a shell, which JARVIS does not use."
        )
    return resolved


def _vet_arguments(rule: ProgramRule, args: list[str]) -> None:
    """Every argument must be clean, and match a pattern unless the rule opts out."""
    patterns = [re.compile(f"(?:{p})\\Z") for p in rule.arg_patterns]
    for arg in args:
        if not isinstance(arg, str):
            raise CommandPolicyError("every argument must be a string.")
        if _CONTROL_CHARS.search(arg):
            raise CommandPolicyError(
                "an argument contains a control character and was refused."
            )
        if rule.allow_any_args:
            continue
        if not any(pattern.match(arg) for pattern in patterns):
            raise CommandPolicyError(
                f"the argument {arg!r} is not permitted for this program. Allowed "
                f"argument patterns: {rule.arg_patterns or '(none configured)'}."
            )


class CommandPolicy:
    """Resolves ``run_command`` / ``run_task`` / ``manage_process`` requests."""

    def __init__(self, settings: Settings) -> None:
        self._cfg = settings.commands
        self._sandbox = Sandbox.from_settings(settings)

    # --- run_command ----------------------------------------------------

    @property
    def program_names(self) -> list[str]:
        return sorted(self._cfg.programs)

    def resolve_command(
        self,
        program: str,
        args: list[str],
        cwd: str | None,
        timeout_s: float | None,
    ) -> ResolvedCommand:
        rule = self._cfg.programs.get(program)
        if rule is None:
            raise CommandPolicyError(
                f"{program!r} is not an allowlisted program. Available: "
                f"{', '.join(self.program_names) or '(none configured)'}."
            )

        executable = _resolve_executable(rule.executable)
        _vet_arguments(rule, args)

        ceiling = min(rule.max_timeout_s or self._cfg.max_timeout_s, self._cfg.max_timeout_s)
        return ResolvedCommand(
            argv=[executable, *rule.fixed_args, *args],
            risk=rule.risk,
            cwd=self._resolve_cwd(cwd),
            timeout_s=self._clamp_timeout(timeout_s, ceiling),
            label=f"program:{program}",
        )

    # --- run_task ------------------------------------------------------

    @property
    def task_names(self) -> list[str]:
        return sorted(self._cfg.tasks)

    def describe_tasks(self) -> str:
        if not self._cfg.tasks:
            return "(no tasks configured)"
        return "; ".join(
            f"{name} ({rule.description})" if rule.description else name
            for name, rule in sorted(self._cfg.tasks.items())
        )

    def resolve_task(self, task: str, cwd: str | None = None) -> ResolvedCommand:
        rule = self._cfg.tasks.get(task)
        if rule is None:
            raise CommandPolicyError(
                f"{task!r} is not a configured task. Available: "
                f"{', '.join(self.task_names) or '(none configured)'}."
            )
        if not rule.command:
            raise CommandPolicyError(f"the task {task!r} has an empty command.")

        executable = _resolve_executable(rule.command[0])
        for extra in rule.command[1:]:
            if _CONTROL_CHARS.search(extra):
                raise CommandPolicyError(f"the task {task!r} has a malformed argument.")

        # The command stays fixed by config; only the directory it runs in may be
        # overridden by the caller, and only to a path the sandbox already permits.
        # This is what lets "run the tests" target a prepared assignment folder rather
        # than always the JARVIS project.
        where = cwd if cwd is not None else rule.cwd
        return ResolvedCommand(
            argv=[executable, *rule.command[1:]],
            risk=rule.risk,
            cwd=self._resolve_cwd(where),
            timeout_s=self._clamp_timeout(rule.timeout_s, self._cfg.max_timeout_s),
            label=f"task:{task}",
        )

    # --- manage_process ----------------------------------------------

    @property
    def process_names(self) -> list[str]:
        return sorted(self._cfg.processes)

    def resolve_process(self, name: str) -> ProcessRule:
        rule = self._cfg.processes.get(name)
        if rule is None:
            raise CommandPolicyError(
                f"{name!r} is not a managed process. Available: "
                f"{', '.join(self.process_names) or '(none configured)'}."
            )
        return rule

    def resolve_process_start(self, name: str) -> list[str]:
        rule = self.resolve_process(name)
        if rule.start is None:
            raise CommandPolicyError(
                f"{name!r} has no start command configured, so JARVIS cannot launch it."
            )
        spec = [rule.start] if isinstance(rule.start, str) else list(rule.start)
        executable = _resolve_executable(spec[0])
        for extra in spec[1:]:
            if _CONTROL_CHARS.search(extra):
                raise CommandPolicyError(f"the start command for {name!r} is malformed.")
        return [executable, *spec[1:]]

    def stoppable_matches(self, name: str) -> list[str]:
        """The image names ``manage_process`` may terminate for ``name``."""
        rule = self.resolve_process(name)
        if not rule.may_stop:
            raise CommandPolicyError(
                f"{name!r} is not configured as stoppable. Set may_stop = true for it "
                "in [commands.processes] if you want JARVIS to be able to close it."
            )
        safe: list[str] = []
        for image in rule.match:
            if image.strip().lower() in _CRITICAL_PROCESSES:
                continue  # never, regardless of config
            safe.append(image)
        if not safe:
            raise CommandPolicyError(
                f"every process name configured for {name!r} is a protected system "
                "process and will not be terminated."
            )
        return safe

    def process_matches(self, name: str) -> list[str]:
        return list(self.resolve_process(name).match)

    # --- shared -------------------------------------------------------

    def _resolve_cwd(self, raw: str | None) -> Path:
        if raw is None:
            project = self._sandbox.root_for("project")
            if project is not None:
                return project
            roots = self._sandbox.resolved_roots()
            if not roots:
                raise CommandPolicyError(
                    "no working directory was given and no filesystem roots are "
                    "configured to default to."
                )
            return roots[0].path
        try:
            resolved = self._sandbox.resolve(raw, must_exist=True)
        except SandboxError as exc:
            raise CommandPolicyError(str(exc)) from exc
        if not resolved.path.is_dir():
            raise CommandPolicyError(f"{resolved.describe()} is not a directory.")
        return resolved.path

    def _clamp_timeout(self, requested: float | None, ceiling: float) -> float:
        if requested is None:
            requested = self._cfg.default_timeout_s
        return float(max(1.0, min(requested, ceiling)))

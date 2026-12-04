"""Terminal and process control -- structured, allowlisted, never a shell.

Three tools, one security model (:mod:`jarvis.tools.command_policy`):

  * ``run_command`` -- an allowlisted program plus arguments the model supplies, each
    vetted against that program's patterns. SAFE for a version check, CONFIRM for
    anything the policy marks consequential.
  * ``run_task`` -- a named project command with a fixed argument vector. "Run the
    tests." Nothing for the model to influence.
  * ``manage_process`` -- check / start / stop a known process. Check is SAFE; start
    and stop are CONFIRM and only work for processes configured to allow them.

How commands run:

  * **No shell.** Always ``subprocess.run`` with an argv list. There is no command
    line for ``;`` or ``&&`` or backticks to live in.
  * **Off the event loop.** ``asyncio.to_thread`` -- a long ``pytest`` run never
    freezes the GUI, and this works under both the CLI's asyncio loop and the
    desktop's Qt loop (which does not support asyncio subprocesses).
  * **Window-less.** ``CREATE_NO_WINDOW`` on Windows: no console flash.
  * **Bounded.** Every call has a timeout the policy clamps; output goes to temp files
    (no pipe deadlock, no half-gigabyte into memory) and is truncated before the model
    sees it. A timed-out process is killed and reaped by ``subprocess.run`` itself.

The result the model gets is structured: exit code, stdout, stderr, duration, and
whether it timed out or was truncated. It is data, framed as untrusted like every
other tool result.
"""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.builtin.applications import _spawn_detached
from jarvis.tools.command_policy import CommandPolicy, CommandPolicyError, ResolvedCommand

#: Never read back more than this from a command's output files, whatever the
#: configured model-facing limit is -- a runaway producer fills disk, not RAM, and
#: not for long given the timeout, but there is no reason to load all of it.
_MAX_READBACK_BYTES = 8_000_000


@dataclass(frozen=True)
class _Outcome:
    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool
    stdout_truncated: bool
    stderr_truncated: bool


def _decode(raw: bytes) -> str:
    """Best-effort text from command output.

    Windows console tools emit a grab-bag of encodings. UTF-8 covers git, python and
    most modern tools; cp1252 catches the rest without raising; the final replace
    guarantees a string.
    """
    for encoding in ("utf-8", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clip(text: str, max_bytes: int, max_lines: int) -> tuple[str, bool]:
    """Trim to the byte and line limits. Returns (text, was_trimmed)."""
    trimmed = False
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) > max_bytes:
        text = encoded[:max_bytes].decode("utf-8", errors="ignore")
        trimmed = True
    lines = text.splitlines()
    if len(lines) > max_lines:
        text = "\n".join(lines[:max_lines])
        trimmed = True
    return text, trimmed


def _run_blocking(
    argv: list[str], cwd: str, timeout_s: float
) -> tuple[int | None, bytes, bytes, bool]:
    """Run the process to completion or timeout. Kills and reaps on timeout.

    argv is fully resolved by the command policy (an absolute executable plus vetted
    arguments) and passed as a list -- there is no shell.
    """
    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        timed_out = False
        code: int | None
        try:
            completed = subprocess.run(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                timeout=timeout_s,
                creationflags=creationflags,
                close_fds=True,
                check=False,
            )
            code = completed.returncode
        except subprocess.TimeoutExpired:
            code, timed_out = None, True
        out.seek(0)
        err.seek(0)
        return code, out.read(_MAX_READBACK_BYTES), err.read(_MAX_READBACK_BYTES), timed_out


async def _execute(resolved: ResolvedCommand, settings: Any) -> _Outcome:
    cfg = settings.commands
    started = time.monotonic()
    code, out_raw, err_raw, timed_out = await asyncio.to_thread(
        _run_blocking, resolved.argv, str(resolved.cwd), resolved.timeout_s
    )
    duration = time.monotonic() - started

    stdout, out_trim = _clip(_decode(out_raw), cfg.max_output_bytes, cfg.max_output_lines)
    stderr, err_trim = _clip(_decode(err_raw), cfg.max_output_bytes, cfg.max_output_lines)
    return _Outcome(
        exit_code=code,
        stdout=stdout,
        stderr=stderr,
        duration_s=round(duration, 2),
        timed_out=timed_out,
        stdout_truncated=out_trim,
        stderr_truncated=err_trim,
    )


def _render(
    label: str, outcome: _Outcome, *, identity: str = "", check: bool | None = None
) -> ToolResult:
    """Turn an outcome into a compact, model-readable result.

    ``identity`` names *what ran* -- a program name or a configured task name -- and is
    carried in the structured payload so a success criterion can bind to the specific
    command it is about (Phase 9C). It is JARVIS's own resolved name for the thing, not
    a string from the command's output.
    """
    if outcome.timed_out:
        head = f"{label} was still running after {outcome.duration_s:.0f}s and was killed."
    elif outcome.exit_code == 0:
        head = f"{label} exited 0 in {outcome.duration_s:.1f}s."
    else:
        head = f"{label} exited {outcome.exit_code} in {outcome.duration_s:.1f}s."

    blocks = [head]
    if outcome.stdout.strip():
        note = " (truncated)" if outcome.stdout_truncated else ""
        blocks.append(f"stdout{note}:\n{outcome.stdout.rstrip()}")
    if outcome.stderr.strip():
        note = " (truncated)" if outcome.stderr_truncated else ""
        blocks.append(f"stderr{note}:\n{outcome.stderr.rstrip()}")
    if not outcome.stdout.strip() and not outcome.stderr.strip():
        blocks.append("(no output)")

    data = {
        "command": identity,
        "exit_code": outcome.exit_code,
        "duration_s": outcome.duration_s,
        "timed_out": outcome.timed_out,
        "truncated": outcome.stdout_truncated or outcome.stderr_truncated,
        "stdout": outcome.stdout,
        "stderr": outcome.stderr,
    }
    if check is not None:
        # Whether this command exists to report (`TaskRule.check`), copied from configuration
        # -- never from what the command printed. It is what lets "the tests fail" be a
        # finding while "the install failed" stays a failure (Phase 15 final gate).
        data["check"] = check
    # A non-zero exit or a timeout is reported as a *successful tool call* with a
    # failing command: the model needs to see the output to reason about it, not just
    # "the tool failed". Only an inability to run at all is a tool failure.
    ok = not outcome.timed_out and outcome.exit_code == 0
    text = "\n\n".join(blocks)
    return ToolResult(ok=ok, content=text, data=data, error=None if ok else text)


_TIMEOUT_ARG: dict[str, Any] = {
    "type": "number",
    "description": (
        "Seconds to allow before the command is killed. Clamped to the configured "
        "maximum; asking for more than that just gets the maximum."
    ),
    "minimum": 1,
    "maximum": 3600,
}
_CWD_ARG: dict[str, Any] = {
    "type": "string",
    "description": (
        "Working directory, as a path inside a permitted filesystem folder (e.g. "
        "'project' or 'project/tests'). Defaults to the JARVIS project directory."
    ),
    "minLength": 1,
    "maxLength": 1024,
}


class RunCommandTool(Tool):
    #: Changes state, and declares no evidence fields: there is no structured
    #: post-state it can honestly report. That combination is deliberate -- the
    #: step is consequential, and a consequential step without facts verifies
    #: INCONCLUSIVE rather than borrowing someone else's success.
    changes_state = True
    name = "run_command"
    description = (
        "Run one allowlisted program with arguments, e.g. 'git status', 'python "
        "--version', 'where ollama'. The program must be configured in the command "
        "policy and every argument is checked against it. Not a shell: you cannot pipe, "
        "chain, or redirect. Use run_task for the project's own commands."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "program": {
                "type": "string",
                "description": (
                    "The allowlisted program name (a key in the command policy), not a "
                    "path. If unsure, the tool lists the available names on a miss."
                ),
                "minLength": 1,
                "maxLength": 64,
            },
            "args": {
                "type": "array",
                "items": {"type": "string", "maxLength": 512},
                "maxItems": 32,
                "description": "Arguments to pass. Each is checked against the program's policy.",
            },
            "cwd": _CWD_ARG,
            "timeout_s": _TIMEOUT_ARG,
        },
        "required": ["program"],
        "additionalProperties": False,
    }
    #: What this tool can honestly establish (Phase 9C). Three fields, and the
    #: distinction between them and a *post-state* is the whole point:
    #:
    #: `command` is JARVIS's own resolved name for what ran, `exit_code` is the number
    #: the operating system reported, and `timed_out` says whether it was killed. None of
    #: them is a claim about what the command *did to the world* -- a command's side
    #: effects remain unknowable, which is why this tool still declares
    #: `changes_state` and why a consequential command step still verifies INCONCLUSIVE.
    #:
    #: `identity_arguments` is deliberately still empty. Declaring one would give these
    #: facts a target, `_binds` would start matching them against the step's expected
    #: target, and a consequential command step would begin verifying as SUCCESS on its
    #: own exit code -- a real loosening of Phase 8E, made as a side effect of a feature.
    #: Criterion verification gets its identity from the `command` fact instead, so the
    #: step-level rules are untouched.
    evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out")
    #: The same three fields stay trustworthy on a non-zero exit or a timeout (Phase
    #: 11D) -- `execute` below builds `data` from the subprocess's own exit status on
    #: both branches, so an honest failing run and a passing one carry the same
    #: execution metadata. This is a separate, deliberately identical-here allowlist
    #: from `evidence_fields`: see `Tool.evidence_fields_on_failure` for why the two are
    #: independent in general.
    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out")
    risk = RiskLevel.SAFE  # floor; risk_for raises it to the program's configured level
    capability = Capability.RUN_COMMANDS
    #: A command writes wherever it is run. Declaring `cwd` here is what lets a task
    #: workspace confine it: given a working directory outside the workspace, the run is
    #: refused before the executor sees it. It cannot confine what the program then does
    #: with an absolute path of its own -- the command policy and the sandbox bound that.
    write_path_arguments = ("cwd",)

    def summarize(self, arguments: dict[str, Any]) -> str:
        argv = " ".join(arguments.get("args", []))
        return f"run: {arguments.get('program')} {argv}".strip()

    def _resolve(self, arguments: dict[str, Any], context: ToolContext) -> ResolvedCommand:
        return CommandPolicy(context.settings).resolve_command(
            arguments["program"],
            list(arguments.get("args", [])),
            arguments.get("cwd"),
            arguments.get("timeout_s"),
        )

    def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
        try:
            self._resolve(arguments, context)
        except CommandPolicyError as exc:
            return str(exc)
        return None

    def risk_for(self, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
        try:
            return self._resolve(arguments, context).risk
        except CommandPolicyError:
            return RiskLevel.CONFIRM  # unreachable in practice: precheck already failed

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            resolved = self._resolve(arguments, context)
        except CommandPolicyError as exc:
            return ToolResult.failure(str(exc))

        try:
            outcome = await _execute(resolved, context.settings)
        except OSError as exc:
            return ToolResult.failure(f"Could not start {arguments['program']!r}: {exc}")
        return _render(
            f"{arguments['program']}", outcome, identity=str(arguments["program"])
        )


class RunTaskTool(Tool):
    #: Changes state, and declares no evidence fields: there is no structured
    #: post-state it can honestly report. That combination is deliberate -- the
    #: step is consequential, and a consequential step without facts verifies
    #: INCONCLUSIVE rather than borrowing someone else's success.
    changes_state = True
    name = "run_task"
    description = (
        "Run a named project command: 'tests', 'lint', 'typecheck', 'doctor' and any "
        "others configured. The command is fixed by configuration -- this is the safe "
        "way to run the project's own tooling. On an unknown name the tool lists what "
        "is available."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "The task name (a key in the command policy's tasks).",
                "minLength": 1,
                "maxLength": 64,
            },
            "cwd": {
                **_CWD_ARG,
                "description": (
                    "Directory to run the fixed task command in, as a path inside a "
                    "permitted folder. Defaults to the task's configured directory (the "
                    "JARVIS project). Use this to run 'tests' against a prepared folder."
                ),
            },
        },
        "required": ["task"],
        "additionalProperties": False,
    }
    #: The same three facts `run_command` declares, for the same reasons -- see there.
    #: `identity_arguments` stays empty here too, so a consequential task step keeps
    #: verifying INCONCLUSIVE and criterion verification binds on the `command` fact.
    #: Plus `check` -- whether the configured task is a diagnostic one (`TaskRule.check`).
    evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out", "check")
    #: Same reasoning as `run_command` -- see `Tool.evidence_fields_on_failure`. `check` is
    #: carried on failure too: it is configuration, not output, and it is the only thing that
    #: says whether a non-zero exit is the answer the step was for.
    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = (
        "command", "exit_code", "timed_out", "check",
    )
    risk = RiskLevel.SAFE  # floor; risk_for raises it to the task's configured level
    capability = Capability.RUN_TASKS
    #: Same reasoning as run_command: the working directory is where the task's output
    #: lands, so a task workspace confines it.
    write_path_arguments = ("cwd",)

    def summarize(self, arguments: dict[str, Any]) -> str:
        where = f" in {arguments['cwd']}" if arguments.get("cwd") else ""
        return f"run the {arguments.get('task')!r} task{where}"

    def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
        try:
            CommandPolicy(context.settings).resolve_task(
                arguments["task"], arguments.get("cwd")
            )
        except CommandPolicyError as exc:
            return str(exc)
        return None

    def risk_for(self, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
        try:
            return (
                CommandPolicy(context.settings)
                .resolve_task(arguments["task"], arguments.get("cwd"))
                .risk
            )
        except CommandPolicyError:
            return RiskLevel.CONFIRM

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            resolved = CommandPolicy(context.settings).resolve_task(
                arguments["task"], arguments.get("cwd")
            )
        except CommandPolicyError as exc:
            return ToolResult.failure(str(exc))

        try:
            outcome = await _execute(resolved, context.settings)
        except OSError as exc:
            return ToolResult.failure(f"Could not start the {arguments['task']!r} task: {exc}")
        rule = context.settings.commands.tasks.get(str(arguments["task"]))
        return _render(
            f"task {arguments['task']!r}",
            outcome,
            identity=str(arguments["task"]),
            check=bool(rule is not None and rule.check),
        )


class ManageProcessTool(Tool):
    #: Changes state, and declares no evidence fields: there is no structured
    #: post-state it can honestly report. That combination is deliberate -- the
    #: step is consequential, and a consequential step without facts verifies
    #: INCONCLUSIVE rather than borrowing someone else's success.
    changes_state = True
    name = "manage_process"
    description = (
        "Check whether a known process is running, or (with confirmation) start or stop "
        "it. Works only for processes named in the command policy, e.g. 'ollama'. "
        "'check' is read-only; 'start' and 'stop' ask first."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The managed process name (a key in commands.processes).",
                "minLength": 1,
                "maxLength": 64,
            },
            "action": {
                "type": "string",
                "enum": ["check", "start", "stop"],
                "description": "check = is it running; start = launch it; stop = terminate it.",
            },
        },
        "required": ["name", "action"],
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE  # floor; start/stop raised to CONFIRM by risk_for
    capability = Capability.RUN_COMMANDS

    def summarize(self, arguments: dict[str, Any]) -> str:
        action = str(arguments.get("action", ""))
        name = arguments.get("name")
        return {
            "check": f"check whether {name} is running",
            "start": f"start {name}",
            "stop": f"stop {name}",
        }.get(action, f"{action} {name}")

    def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
        policy = CommandPolicy(context.settings)
        try:
            policy.resolve_process(arguments["name"])
            if arguments.get("action") == "start":
                policy.resolve_process_start(arguments["name"])
            elif arguments.get("action") == "stop":
                policy.stoppable_matches(arguments["name"])
        except CommandPolicyError as exc:
            return str(exc)
        return None

    def risk_for(self, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
        return RiskLevel.SAFE if arguments.get("action") == "check" else RiskLevel.CONFIRM

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        policy = CommandPolicy(context.settings)
        name = arguments["name"]
        action = arguments["action"]

        try:
            if action == "check":
                return await asyncio.to_thread(self._check, policy, name)
            if action == "start":
                return self._start(policy, name)
            if action == "stop":
                return await asyncio.to_thread(self._stop, policy, name)
        except CommandPolicyError as exc:
            return ToolResult.failure(str(exc))
        return ToolResult.failure(f"Unknown action {action!r}.")

    @staticmethod
    def _psutil() -> Any:
        try:
            import psutil
        except ImportError as exc:  # psutil is a core dep, but degrade rather than crash
            raise CommandPolicyError(
                "process inspection needs psutil, which is not installed."
            ) from exc
        return psutil

    def _matching(self, images: list[str]) -> list[dict[str, Any]]:
        psutil = self._psutil()
        wanted = {image.strip().lower() for image in images}
        found: list[dict[str, Any]] = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                pname = (proc.info["name"] or "").lower()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if pname in wanted:
                found.append({"pid": proc.info["pid"], "name": proc.info["name"]})
        return found

    def _check(self, policy: CommandPolicy, name: str) -> ToolResult:
        images = policy.process_matches(name)
        running = self._matching(images)
        if running:
            pids = ", ".join(str(p["pid"]) for p in running)
            return ToolResult.success(
                content=f"{name} is running ({len(running)} process(es); PIDs {pids}).",
                data={"name": name, "running": True, "processes": running},
            )
        return ToolResult.success(
            content=f"{name} is not running.",
            data={"name": name, "running": False, "processes": []},
        )

    def _start(self, policy: CommandPolicy, name: str) -> ToolResult:
        # If it is already up, do not launch a second copy.
        images = policy.process_matches(name)
        if self._matching(images):
            return ToolResult.success(
                content=f"{name} is already running; nothing to start.",
                data={"name": name, "started": False, "already_running": True},
            )
        argv = policy.resolve_process_start(name)
        try:
            _spawn_detached(argv)
        except OSError as exc:
            return ToolResult.failure(f"Could not start {name}: {exc}")
        return ToolResult.success(
            content=f"Started {name}.",
            data={"name": name, "started": True},
        )

    def _stop(self, policy: CommandPolicy, name: str) -> ToolResult:
        psutil = self._psutil()
        images = policy.stoppable_matches(name)  # raises if not may_stop / all critical
        targets = self._matching(images)
        if not targets:
            return ToolResult.success(
                content=f"{name} is not running; nothing to stop.",
                data={"name": name, "stopped": False, "already_stopped": True},
            )

        procs = []
        for entry in targets:
            with contextlib.suppress(psutil.NoSuchProcess):
                procs.append(psutil.Process(entry["pid"]))
        for proc in procs:
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                proc.terminate()
        _gone, alive = psutil.wait_procs(procs, timeout=5)
        for proc in alive:
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                proc.kill()

        stopped = [entry["pid"] for entry in targets]
        return ToolResult.success(
            content=f"Stopped {name} ({len(stopped)} process(es)).",
            data={"name": name, "stopped": True, "pids": stopped},
        )


def command_tools() -> list[Tool]:
    return [RunCommandTool(), RunTaskTool(), ManageProcessTool()]

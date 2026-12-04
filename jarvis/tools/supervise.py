"""Running a child process that parses hostile input, and stopping it when it misbehaves.

Two tools hand a stranger's file to a parser -- ``read_pdf`` (a text layer) and ``ocr_pdf`` (a
renderer and a recogniser) -- and both do it in a child process, because a parser exploit or a
file built to make one allocate without limit should cost a child, not JARVIS. This module is
the one place that child is started and supervised.

What it enforces, by the parent, whatever the child does:

* **A deadline.** Past it the child and everything it started are killed and reaped.
* **A memory ceiling**, measured over the whole process tree (on Windows a virtual
  environment's ``python.exe`` is a 4 MB launcher whose child holds the real memory).
* **A cap on output**, read as it arrives rather than buffered: a child that floods stdout is
  killed, not waited for.
* **Cancellation.** The executor's timeout cancels the *coroutine*, and a thread cannot be
  cancelled -- so the thread is told through an event and kills the child itself.
* **No stdin, no shell, no console window**, and stderr discarded.

And, when asked for (``contain=``), what the *kernel* enforces on Windows through a job object,
which needs no polling and cannot be talked out of it by the process inside:

* a **limit on how many processes** may exist in the job, so a worker that has been subverted
  cannot start another one;
* a **memory limit** for the whole job, which fails an allocation immediately instead of after
  the next poll;
* a **CPU-time limit** per process, so a spin cannot outlast the wall-clock deadline by hiding
  in a thread;
* **kill-on-close**, so the whole tree dies with the handle whatever else went wrong;
* **UI restrictions** (no clipboard, no desktop switching, no global atoms).

A job object does *not* stop a compromised worker reading files or opening a socket -- it runs
as the user, and that boundary is the operating system's account model, not this module. What
it removes is the ability to become bigger, longer-lived or more numerous than the limits say.

Nothing here patches the standard library. The child is created suspended, put in the job,
then resumed, so it never executes a single instruction outside it.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("jarvis.tools.supervise")

#: How often the parent checks the deadline, the memory ceiling and cancellation. Listing a
#: process tree is not free, and a tenth of a second is fine for all three.
POLL_S = 0.1

#: How long a cancelled call waits for the thread to kill and reap the child before giving up.
_CANCEL_GRACE_S = 10.0

#: The child's whole answer is one JSON line. More than this is the child misbehaving, not a
#: large answer, and it is killed the moment it exceeds it.
MAX_OUTPUT = 1_000_000

_CREATE_SUSPENDED = 0x00000004


@dataclass(frozen=True)
class Run:
    """How the child ended: its stdout if it finished, otherwise why it did not."""

    output: bytes | None
    #: "", "timeout", "memory", "output", "cancelled", "crash", "start" or "containment".
    reason: str
    exit_code: int | None = None


@dataclass(frozen=True)
class Containment:
    """Limits the operating system enforces on the child and everything it starts (Windows)."""

    #: Processes allowed in the job at once, *including* the child itself -- and including a
    #: virtual environment's launcher (see :func:`launcher_processes`).
    max_processes: int
    #: Memory for the whole job, in bytes.
    memory_bytes: int
    #: CPU seconds one process may use before it is terminated.
    cpu_seconds: float


class ContainmentError(RuntimeError):
    """The job object could not be created or applied. The child is never run uncontained."""


def no_window() -> int:
    """``CREATE_NO_WINDOW`` on Windows, so a console does not flash open; nothing elsewhere."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def launcher_processes() -> int:
    """How many processes a Python child occupies: 2 behind a virtual environment's launcher.

    ``sys.executable`` inside a Windows venv is a launcher that starts the real interpreter as
    its child, so a job that allows exactly the processes the worker needs must allow two.
    """
    base = getattr(sys, "_base_executable", None)
    if not (sys.platform == "win32" and base):
        return 1
    return 2 if os.path.normcase(base) != os.path.normcase(sys.executable) else 1


def containment_available() -> bool:
    """Whether job objects exist here. Only Windows has them; elsewhere nothing is contained."""
    return sys.platform == "win32"


# --- the job object -----------------------------------------------------------------------

if sys.platform == "win32":
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _UiRestrictions(ctypes.Structure):
        _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]

    _k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
    ]
    _k32.SetInformationJobObject.restype = wintypes.BOOL
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL

    _LIMIT_PROCESS_TIME = 0x00000002
    _LIMIT_ACTIVE_PROCESS = 0x00000008
    _LIMIT_JOB_MEMORY = 0x00000200
    _LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
    _LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _INFO_BASIC_UI_RESTRICTIONS = 4
    _INFO_EXTENDED_LIMITS = 9
    _UILIMIT_ALL = 0x000000FF
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100


class _Job:
    """A Windows job object with the limits of one :class:`Containment`."""

    def __init__(self, contain: Containment) -> None:
        if sys.platform != "win32":  # pragma: no cover - guarded by the caller
            raise ContainmentError("job objects exist only on Windows")
        handle = _k32.CreateJobObjectW(None, None)
        if not handle:
            raise ContainmentError(f"CreateJobObject failed ({ctypes.get_last_error()})")
        self._handle: int | None = handle
        try:
            limits = _ExtendedLimits()
            basic = limits.BasicLimitInformation
            basic.LimitFlags = (
                _LIMIT_KILL_ON_JOB_CLOSE
                | _LIMIT_DIE_ON_UNHANDLED_EXCEPTION
                | _LIMIT_ACTIVE_PROCESS
                | _LIMIT_JOB_MEMORY
                | _LIMIT_PROCESS_TIME
            )
            basic.ActiveProcessLimit = max(1, contain.max_processes)
            basic.PerProcessUserTimeLimit = max(1, int(contain.cpu_seconds * 10_000_000))
            limits.JobMemoryLimit = max(1, contain.memory_bytes)
            if not _k32.SetInformationJobObject(
                handle, _INFO_EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
            ):
                raise ContainmentError(f"setting the job limits failed ({ctypes.get_last_error()})")
            ui = _UiRestrictions(_UILIMIT_ALL)
            if not _k32.SetInformationJobObject(
                handle, _INFO_BASIC_UI_RESTRICTIONS, ctypes.byref(ui), ctypes.sizeof(ui)
            ):
                raise ContainmentError(f"setting the UI limits failed ({ctypes.get_last_error()})")
        except BaseException:
            self.close()
            raise

    def assign(self, pid: int) -> None:
        """Put the (suspended) process ``pid`` in the job."""
        if self._handle is None:
            raise ContainmentError("the job was already closed")
        process = _k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        if not process:
            raise ContainmentError(f"OpenProcess failed ({ctypes.get_last_error()})")
        try:
            if not _k32.AssignProcessToJobObject(self._handle, process):
                raise ContainmentError(f"assigning to the job failed ({ctypes.get_last_error()})")
        finally:
            _k32.CloseHandle(process)

    def close(self) -> None:
        """Close the handle. With kill-on-close, that ends every process still in the job."""
        if self._handle is not None:
            _k32.CloseHandle(self._handle)
            self._handle = None


# --- supervising the child ----------------------------------------------------------------


def memory_probe(pid: int) -> Any:
    """A callable returning the resident bytes of the child *and everything it started*, or
    ``None`` when they cannot be read.

    The whole tree, because on Windows ``sys.executable`` inside a virtual environment is a
    small launcher that starts the real interpreter as its child: the process this module
    spawns holds 4 MB while the parser, one level down, holds the memory that matters.
    """
    try:
        import psutil

        root = psutil.Process(pid)
    except Exception:
        log.warning("psutil unavailable: the child's memory ceiling is not enforced by polling")
        return None

    def probe() -> int | None:
        try:
            total = int(root.memory_info().rss)
            for child in root.children(recursive=True):
                with contextlib.suppress(Exception):  # exited between listing and reading
                    total += int(child.memory_info().rss)
            return total
        except Exception:
            return None

    return probe


def kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill the child and anything it started, then reap it."""
    with contextlib.suppress(Exception):  # best effort: the child itself is killed below
        import psutil

        for child in psutil.Process(proc.pid).children(recursive=True):
            with contextlib.suppress(Exception):
                child.kill()
    with contextlib.suppress(OSError):
        proc.kill()
    proc.wait()


def _drain(stream: Any, sink: bytearray, limit: int, overflow: threading.Event) -> None:
    """Read the child's stdout into ``sink``, giving up (and flagging it) past ``limit``."""
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                return
            if len(sink) + len(chunk) > limit:
                overflow.set()
                return
            sink += chunk
    except (OSError, ValueError):
        return


def _start(
    argv: list[str], env: dict[str, str], cwd: str, contain: Containment | None
) -> tuple[subprocess.Popen[bytes], _Job | None]:
    """Start the child; with ``contain``, suspended -> in the job -> resumed."""
    flags = no_window()
    if contain is not None:
        flags |= _CREATE_SUSPENDED
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        close_fds=True,
    )
    if contain is None:
        return proc, None
    job: _Job | None = None
    try:
        job = _Job(contain)
        job.assign(proc.pid)
        import psutil

        psutil.Process(proc.pid).resume()   # documented psutil API; NtResumeProcess underneath
    except BaseException as exc:
        if job is not None:
            job.close()
        kill_tree(proc)
        if isinstance(exc, ContainmentError):
            raise
        if isinstance(exc, Exception):
            # Anything else that stopped the child being put in the job -- a psutil error
            # resuming it, say -- means it was never contained, and is treated the same way.
            raise ContainmentError(f"could not contain the child: {type(exc).__name__}") from exc
        raise
    return proc, job


def run_blocking(
    argv: list[str],
    env: dict[str, str],
    cwd: str,
    timeout_s: float,
    memory_limit_bytes: int,
    cancel: threading.Event,
    *,
    contain: Containment | None = None,
    max_output: int = MAX_OUTPUT,
) -> Run:
    """Run the child to completion, or kill it. Never raises for a child that misbehaves."""
    try:
        proc, job = _start(argv, env, cwd, contain)
    except ContainmentError:
        return Run(None, "containment")
    except OSError:
        return Run(None, "start")

    sink = bytearray()
    overflow = threading.Event()
    reader = threading.Thread(
        target=_drain, args=(proc.stdout, sink, max_output, overflow), daemon=True
    )
    reader.start()
    probe = memory_probe(proc.pid)
    deadline = time.monotonic() + timeout_s
    reason = ""
    try:
        while proc.poll() is None:
            if cancel.is_set():
                reason = "cancelled"
            elif time.monotonic() >= deadline:
                reason = "timeout"
            elif overflow.is_set():
                reason = "output"
            elif probe is not None:
                rss = probe()
                if rss is not None and rss > memory_limit_bytes:
                    reason = "memory"
            if reason:
                break
            time.sleep(POLL_S)
    finally:
        if job is not None:
            job.close()                      # kill-on-close: the whole tree, at once
        if proc.poll() is None:
            kill_tree(proc)
        reader.join(timeout=2.0)
        if not reader.is_alive() and proc.stdout is not None:
            proc.stdout.close()

    if reason:
        return Run(None, reason, proc.returncode)
    if overflow.is_set():
        return Run(None, "output", proc.returncode)
    if proc.returncode != 0:
        return Run(None, "crash", proc.returncode)
    return Run(bytes(sink), "", 0)


async def run_async(
    argv: list[str],
    env: dict[str, str],
    timeout_s: float,
    memory_limit_bytes: int,
    *,
    cwd: str | None = None,
    contain: Containment | None = None,
    max_output: int = MAX_OUTPUT,
) -> Run:
    """Off the event loop, and killed if the awaiting call is cancelled.

    The executor's ``wait_for`` cancels this coroutine on its own timeout, but a thread
    cannot be cancelled -- so the flag is how the thread learns to kill the child instead of
    letting it run on unobserved.
    """
    cancel = threading.Event()
    work = asyncio.ensure_future(
        asyncio.to_thread(
            run_blocking,
            argv,
            env,
            cwd if cwd is not None else tempfile.gettempdir(),
            timeout_s,
            memory_limit_bytes,
            cancel,
            contain=contain,
            max_output=max_output,
        )
    )
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        cancel.set()
        # Do not return to the caller until the child and its tree are gone. The caller is about
        # to delete the folder the child was given as its working directory; deleting it while the
        # child is still alive fails on Windows, and the folder -- and anything a subverted worker
        # wrote into it -- would be left behind. The thread kills the tree within one poll.
        await asyncio.wait({work}, timeout=_CANCEL_GRACE_S)
        raise


__all__ = [
    "MAX_OUTPUT",
    "Containment",
    "ContainmentError",
    "Run",
    "containment_available",
    "kill_tree",
    "launcher_processes",
    "memory_probe",
    "no_window",
    "run_async",
    "run_blocking",
]

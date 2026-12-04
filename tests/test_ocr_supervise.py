r"""The shared child-process supervisor and the Windows job object around it.

    .venv\Scripts\python.exe -m pytest tests/test_ocr_supervise.py -q

``jarvis/tools/supervise.py`` starts the child for both ``read_pdf`` and ``ocr_pdf``. For the
OCR worker -- whose renderer is a native parser meeting a stranger's file -- the child is also
put in a job object, and this file checks that what is *claimed* about that is what the kernel
is actually told and actually does, using real processes:

* the limits set on the job are the limits asked for (queried back from the kernel);
* the child runs *inside* the job from its first instruction, never outside it;
* a child cannot start another process past the cap, cannot allocate past the memory limit and
  cannot spin past the CPU limit -- each by the kernel, not by the parent noticing in time;
* everything the child started dies with it when the job closes, on a deadline and on a
  cancelled call;
* if the job cannot be built or applied, the child is never run at all.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil
import pytest

from jarvis.tools import supervise
from jarvis.tools.supervise import (
    Containment,
    ContainmentError,
    Run,
    containment_available,
    launcher_processes,
    run_async,
    run_blocking,
)
from tests.ocr_support import alive, appeared, gone, reap

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows-only")

def _env() -> dict[str, str]:
    import os

    return {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}


def _run(
    code: str,
    *,
    timeout: float = 20.0,
    memory: int = 2**33,
    contain: Containment | None = None,
    max_output: int = supervise.MAX_OUTPUT,
    token: str = "",
    cwd: Path | None = None,
) -> Run:
    return run_blocking(
        [sys.executable, "-I", "-B", "-c", code, token],
        _env(),
        str(cwd or Path.cwd()),
        timeout,
        memory,
        threading.Event(),
        contain=contain,
        max_output=max_output,
    )


def _contain(extra_processes: int = 0, memory_mb: int = 1024, cpu_s: float = 60.0) -> Containment:
    return Containment(
        max_processes=launcher_processes() + extra_processes,
        memory_bytes=memory_mb * 1024 * 1024,
        cpu_seconds=cpu_s,
    )


# =============================================================================================
# Without a job: the parent's own supervision
# =============================================================================================


def test_a_child_that_finishes_returns_exactly_what_it_wrote() -> None:
    run = _run("import sys\nsys.stdout.write('hello')\n")

    assert run == Run(b"hello", "", 0)


def test_a_child_that_cannot_be_started_is_reported_as_start_not_raised(tmp_path: Path) -> None:
    run = run_blocking(
        [str(tmp_path / "no-such.exe")], _env(), str(tmp_path), 5, 2**30, threading.Event()
    )

    assert run.output is None and run.reason == "start"


def test_a_flood_of_output_ends_the_child_and_is_never_buffered() -> None:
    token = "flood-supervise"
    started = time.monotonic()
    run = _run(
        "import sys\nwhile True:\n    sys.stdout.write('x' * 100000)\n    sys.stdout.flush()\n",
        max_output=2_000,
        token=token,
    )

    assert run.output is None and run.reason == "output"
    assert time.monotonic() - started < 10
    assert not alive(token)


def test_a_deadline_kills_the_child_and_says_timeout() -> None:
    token = "hang-supervise-deadline"
    started = time.monotonic()
    run = _run("import time\ntime.sleep(120)\n", timeout=0.6, token=token)

    assert run.reason == "timeout" and run.output is None
    assert 0.5 <= time.monotonic() - started < 6
    assert not alive(token)


def test_a_nonzero_exit_is_a_crash_with_its_code() -> None:
    run = _run("import sys\nsys.stdout.write('partial')\nsys.exit(7)\n")

    assert run.output is None and run.reason == "crash" and run.exit_code == 7


def test_a_set_cancel_flag_kills_the_child_and_says_cancelled() -> None:
    token = "hang-supervise-cancel"
    cancel = threading.Event()
    result: list[Run] = []
    thread = threading.Thread(
        target=lambda: result.append(
            run_blocking(
                [sys.executable, "-I", "-B", "-c", "import time\ntime.sleep(120)\n", token],
                _env(),
                str(Path.cwd()),
                60,
                2**33,
                cancel,
            )
        )
    )
    thread.start()
    try:
        deadline = time.monotonic() + 6
        while not alive(token) and time.monotonic() < deadline:
            time.sleep(0.05)
        cancel.set()
        thread.join(timeout=8)
        assert not thread.is_alive() and result[0].reason == "cancelled"
        assert not alive(token)
    finally:
        cancel.set()
        reap(token)


def test_a_child_over_the_memory_ceiling_is_killed_by_the_parent_polling() -> None:
    token = "hog-supervise-poll"
    run = _run(
        "import time\nkeep = []\nwhile True:\n    keep.append(b'x' * 25_000_000)\n"
        "    time.sleep(0.02)\n",
        memory=150 * 1024 * 1024,
        timeout=30,
        token=token,
    )

    assert run.output is None and run.reason == "memory"
    assert not alive(token)


def test_the_child_gets_no_stdin_and_the_directory_it_was_given(tmp_path: Path) -> None:
    run = _run(
        "import json, os, sys\nsys.stdout.write(json.dumps([sys.stdin.read(), os.getcwd()]))\n",
        cwd=tmp_path,
    )

    assert run.output is not None
    stdin, cwd = json.loads(run.output)
    assert stdin == ""
    assert Path(cwd).resolve() == tmp_path.resolve()


def test_a_grandchild_is_killed_with_the_child_even_without_a_job() -> None:
    """The parent's own backstop: it walks the tree and kills what the child started."""
    token = "grandchild-supervise-tree"
    base = getattr(sys, "_base_executable", sys.executable)
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', {token!r}])\n"
        "time.sleep(120)\n"
    )
    try:
        run = run_blocking(
            [base, "-I", "-B", "-c", code, token],
            _env(),
            str(Path.cwd()),
            1.5,
            2**33,
            threading.Event(),
        )
        assert run.reason == "timeout"
        deadline = time.monotonic() + 6
        while alive(token) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not alive(token), "a process the child started outlived it"
    finally:
        reap(token)


async def test_cancelling_the_awaiting_call_kills_the_child() -> None:
    token = "hang-supervise-async-cancel"
    task = asyncio.create_task(
        run_async(
            [sys.executable, "-I", "-B", "-c", "import time\ntime.sleep(120)\n", token],
            _env(),
            60,
            2**33,
        )
    )
    try:
        assert await appeared(token)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await gone(token), "the child outlived the call that started it"
    finally:
        reap(token)


# =============================================================================================
# What the kernel is told
# =============================================================================================


def test_launcher_processes_counts_the_virtualenv_launcher() -> None:
    base = getattr(sys, "_base_executable", None)
    expected = (
        2 if sys.platform == "win32" and base and base.lower() != sys.executable.lower() else 1
    )

    assert launcher_processes() == expected


def test_containment_exists_only_where_job_objects_do() -> None:
    assert containment_available() is (sys.platform == "win32")


@windows_only
def test_the_job_carries_exactly_the_limits_that_were_asked_for() -> None:
    from ctypes import wintypes

    contain = Containment(max_processes=3, memory_bytes=300 * 1024 * 1024, cpu_seconds=12.5)
    job = supervise._Job(contain)
    try:
        limits = supervise._ExtendedLimits()
        got = supervise._k32.QueryInformationJobObject
        got.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        got.restype = wintypes.BOOL
        assert got(
            job._handle,
            supervise._INFO_EXTENDED_LIMITS,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
            None,
        )
        basic = limits.BasicLimitInformation
        flags = basic.LimitFlags

        assert basic.ActiveProcessLimit == 3
        assert limits.JobMemoryLimit == 300 * 1024 * 1024
        assert basic.PerProcessUserTimeLimit == 125_000_000  # 12.5 s in 100 ns ticks
        for name, bit in (
            ("kill on close", supervise._LIMIT_KILL_ON_JOB_CLOSE),
            ("die on unhandled exception", supervise._LIMIT_DIE_ON_UNHANDLED_EXCEPTION),
            ("active process limit", supervise._LIMIT_ACTIVE_PROCESS),
            ("job memory limit", supervise._LIMIT_JOB_MEMORY),
            ("per-process time limit", supervise._LIMIT_PROCESS_TIME),
        ):
            assert flags & bit, f"the job does not have {name}"

        ui = supervise._UiRestrictions()
        assert got(
            job._handle,
            supervise._INFO_BASIC_UI_RESTRICTIONS,
            ctypes.byref(ui),
            ctypes.sizeof(ui),
            None,
        )
        assert ui.UIRestrictionsClass == supervise._UILIMIT_ALL
    finally:
        job.close()


@windows_only
def test_a_job_asked_for_no_processes_or_no_cpu_still_allows_one_process_and_one_tick() -> None:
    job = supervise._Job(Containment(max_processes=0, memory_bytes=1 << 30, cpu_seconds=0.0))
    job.close()  # constructed without raising: the floors are 1


@windows_only
def test_a_closed_job_cannot_be_assigned_to() -> None:
    job = supervise._Job(_contain())
    job.close()
    job.close()  # closing twice is harmless

    with pytest.raises(ContainmentError):
        job.assign(0)


def _in_job(job: Any, pid: int) -> bool:
    from ctypes import wintypes

    k = supervise._k32
    k.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    k.IsProcessInJob.restype = wintypes.BOOL
    k.OpenProcess.restype = wintypes.HANDLE
    handle = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    assert handle, f"cannot open process {pid}"
    try:
        flag = wintypes.BOOL()
        assert k.IsProcessInJob(handle, job._handle, ctypes.byref(flag))
        return bool(flag.value)
    finally:
        k.CloseHandle(handle)


@windows_only
def test_the_child_and_what_it_started_are_in_the_job_from_the_moment_it_runs() -> None:
    """Asked of the kernel from outside: the process the supervisor started, and the real
    interpreter behind the virtual environment's launcher, both belong to *this* job."""
    token = "in-job-probe"
    proc, job = supervise._start(
        [sys.executable, "-I", "-B", "-c", "import time\ntime.sleep(60)\n", token],
        _env(),
        str(Path.cwd()),
        _contain(),
    )
    try:
        assert job is not None
        family = [proc.pid] + [c.pid for c in psutil.Process(proc.pid).children(recursive=True)]
        assert len(family) == launcher_processes()
        assert all(_in_job(job, pid) for pid in family), family
    finally:
        if job is not None:
            job.close()
        supervise.kill_tree(proc)
        reap(token)


# =============================================================================================
# What the kernel enforces
# =============================================================================================

_SPAWN = (
    "import subprocess, sys\n"
    "try:\n"
    "    done = subprocess.run([sys.executable, '-c', 'pass'], timeout=15)\n"
    "    sys.stdout.write('spawned' if done.returncode == 0 else 'died')\n"
    "except BaseException as exc:\n"
    "    sys.stdout.write('blocked')\n"
)


@windows_only
def test_a_child_cannot_start_another_process_past_the_cap() -> None:
    run = _run(_SPAWN, contain=_contain(extra_processes=0))

    assert run.output is not None and run.output != b"spawned", run


@windows_only
def test_the_cap_is_a_number_not_a_ban() -> None:
    """Room for one more Python process -> the same child can start one. So the test above is
    about the cap, not about spawning being broken in the child."""
    # A Python child behind a virtual environment is a launcher *and* an interpreter: two.
    run = _run(_SPAWN, contain=_contain(extra_processes=launcher_processes()))

    assert run.output == b"spawned", run


_ALLOCATE = (
    "import sys\n"
    "try:\n"
    "    block = bytearray(700 * 1024 * 1024)\n"
    "    for i in range(0, len(block), 4096):\n"
    "        block[i] = 1\n"
    "    sys.stdout.write('allocated')\n"
    "except MemoryError:\n"
    "    sys.stdout.write('denied')\n"
)


@windows_only
def test_a_child_cannot_allocate_past_the_job_memory_limit() -> None:
    """The parent's polling ceiling is set far above; the *job* decides."""
    run = _run(_ALLOCATE, contain=_contain(memory_mb=300), memory=2**34)

    assert run.output != b"allocated", run
    assert run.output == b"denied" or run.reason == "crash", run


@windows_only
def test_without_the_job_the_same_allocation_succeeds() -> None:
    run = _run(_ALLOCATE, memory=2**34)

    assert run.output == b"allocated", run


@windows_only
def test_a_child_cannot_spin_past_the_cpu_limit_even_with_time_to_spare() -> None:
    started = time.monotonic()
    run = _run("while True:\n    pass\n", contain=_contain(cpu_s=1.0), timeout=40)

    assert run.reason == "crash", run  # ended by the kernel, not by the 40 s deadline
    assert time.monotonic() - started < 20


@windows_only
def test_closing_the_job_ends_everything_the_child_started() -> None:
    token = "grandchild-job-tree"
    base = getattr(sys, "_base_executable", sys.executable)
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', {token!r}])\n"
        "time.sleep(120)\n"
    )
    cap = Containment(max_processes=4, memory_bytes=1 << 30, cpu_seconds=120.0)
    try:
        run = run_blocking(
            [base, "-I", "-B", "-c", code, token],
            _env(),
            str(Path.cwd()),
            2.0,
            2**33,
            threading.Event(),
            contain=cap,
        )
        assert run.reason == "timeout"
        deadline = time.monotonic() + 6
        while alive(token) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not alive(token), "a process the child started outlived the job"
    finally:
        reap(token)


@windows_only
async def test_cancelling_a_contained_child_ends_the_whole_tree() -> None:
    token = "grandchild-job-cancel"
    base = getattr(sys, "_base_executable", sys.executable)
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', {token!r}])\n"
        "time.sleep(120)\n"
    )
    cap = Containment(max_processes=4, memory_bytes=1 << 30, cpu_seconds=120.0)
    task = asyncio.create_task(
        run_async([base, "-I", "-B", "-c", code, token], _env(), 60, 2**33, contain=cap)
    )
    try:
        deadline = time.monotonic() + 8
        while len(alive(token)) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert len(alive(token)) >= 2, "the tree never formed, so the test would prove nothing"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await gone(token), "part of the tree outlived the cancelled call"
    finally:
        reap(token)


# =============================================================================================
# If the child cannot be contained, it does not run
# =============================================================================================


@windows_only
def test_the_child_is_still_suspended_at_the_moment_it_is_put_in_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not 'it was killed before it could do anything' (a race the child usually loses): observed
    directly -- when the job takes it, it has not executed a single instruction."""
    seen: list[str] = []
    real_assign = supervise._Job.assign

    def spy(self: Any, pid: int) -> None:
        seen.append(psutil.Process(pid).status())
        real_assign(self, pid)

    monkeypatch.setattr(supervise._Job, "assign", spy)

    run = _run("import sys\nsys.stdout.write('ran')\n", contain=_contain())

    assert run.output == b"ran"                   # and then it was resumed, and ran
    assert seen == [psutil.STATUS_STOPPED], seen


@windows_only
def test_a_job_that_cannot_be_built_means_the_child_never_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "ran.txt"

    def broken(_contain: Containment) -> Any:
        raise ContainmentError("no job today")

    monkeypatch.setattr(supervise, "_Job", broken)
    token = "never-runs-no-job"
    run = _run(f"open({str(marker)!r}, 'w').write('x')\n", contain=_contain(), token=token)

    assert run == Run(None, "containment")
    time.sleep(0.5)
    assert not marker.exists() and not alive(token)


@windows_only
def test_a_child_that_cannot_be_put_in_the_job_never_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "ran.txt"
    monkeypatch.setattr(
        supervise._Job,
        "assign",
        lambda *_a: (_ for _ in ()).throw(ContainmentError("could not assign")),
    )
    token = "never-runs-no-assign"

    run = _run(f"open({str(marker)!r}, 'w').write('x')\n", contain=_contain(), token=token)

    assert run == Run(None, "containment")
    time.sleep(0.5)
    assert not marker.exists() and not alive(token)


@windows_only
def test_a_child_that_cannot_be_resumed_after_being_contained_is_a_containment_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "ran.txt"

    def refuse(_self: Any) -> None:
        raise psutil.AccessDenied(0)

    monkeypatch.setattr(psutil.Process, "resume", refuse)
    token = "never-runs-no-resume"

    run = _run(f"open({str(marker)!r}, 'w').write('x')\n", contain=_contain(), token=token)

    assert run == Run(None, "containment")
    time.sleep(0.5)
    assert not marker.exists() and not alive(token)


def test_without_job_objects_a_contained_run_is_refused_not_silently_uncontained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform == "win32":
        monkeypatch.setattr(
            supervise, "_Job", lambda _c: (_ for _ in ()).throw(ContainmentError("no job objects"))
        )
    else:
        pytest.skip("on a platform without job objects the tool asks for no containment")

    assert _run("pass\n", contain=_contain()) == Run(None, "containment")

r"""What the supervisor leaves behind: no process, no handle, no half-read output, no endless wait.

    .venv\Scripts\python.exe -m pytest tests/test_ocr_supervise_cleanup.py -q

Mutation testing of `supervise.py` after the cancellation fix (a cancelled call now waits for its
worker thread to kill the child tree before returning, so the caller can delete the child's working
folder) found six breaks nothing noticed. One was equivalent -- a `ContainmentError` is re-wrapped
as a `ContainmentError` either way. The rest are cleanup duties that are invisible while everything
goes well, which is exactly why each one is pinned here against a real child process.
"""

from __future__ import annotations

import asyncio
import gc
import time
import warnings
from typing import Any

import pytest

from jarvis.tools import supervise
from jarvis.tools.supervise import run_async
from tests.ocr_support import alive, reap
from tests.test_ocr_supervise import _contain, _run, windows_only

# =============================================================================================
# A cancelled call waits for its worker -- but not forever
# =============================================================================================


def test_the_wait_for_a_cancelled_worker_has_a_sane_bound() -> None:
    assert 0 < supervise._CANCEL_GRACE_S <= 30, (
        "long enough for the thread to kill the tree within a poll, short enough that a wedged "
        "worker cannot hold a cancelled task hostage"
    )


async def test_a_worker_that_never_finishes_cannot_block_a_cancelled_call_for_long(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wedged(*args: Any, **kwargs: Any) -> Any:
        time.sleep(3.0)  # deaf to the cancel flag
        return supervise.Run(None, "cancelled")

    monkeypatch.setattr(supervise, "run_blocking", wedged)
    monkeypatch.setattr(supervise, "_CANCEL_GRACE_S", 0.3)
    task = asyncio.create_task(run_async(["x"], {}, 60, 2**33))
    await asyncio.sleep(0.1)

    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert time.monotonic() - started < 1.5, "the call outwaited its grace period"


# =============================================================================================
# Nothing outlives a run
# =============================================================================================


@windows_only
def test_a_process_the_child_left_running_dies_when_the_child_exits_normally() -> None:
    """The job is closed on the way out of *every* run, not only a killed one: a worker that
    finishes cleanly but leaves a helper behind must not leave the helper behind."""
    token = "left-behind-after-clean-exit"
    code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', sys.argv[1]])\n"
        "sys.stdout.write('done')\n"
    )
    try:
        run = _run(code, contain=_contain(extra_processes=3), token=token)

        assert run.reason == "" and run.output == b"done", run
        deadline = time.monotonic() + 6
        while alive(token) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not alive(token), "the helper outlived the job"
    finally:
        reap(token)


def test_a_child_that_was_killed_is_reaped_so_its_exit_status_is_known() -> None:
    run = _run("import time\ntime.sleep(60)\n", timeout=0.5)

    assert run.reason == "timeout"
    assert run.exit_code is not None, "the killed child was never waited for"


def test_everything_a_child_writes_before_exiting_is_returned() -> None:
    """The reader thread is joined before the output is read; without that, the last of a large
    answer can still be in the pipe when the parent looks."""
    code = "import sys\nsys.stdout.buffer.write(b'x' * 400_000)\n"

    sizes = {len(_run(code).output or b"") for _ in range(12)}

    assert sizes == {400_000}, sizes


def test_the_childs_pipe_is_closed_when_the_run_is_over() -> None:
    gc.collect()  # garbage left by earlier tests is not this run's to answer for
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run("import sys\nsys.stdout.write('hi')\n")
        gc.collect()

    leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaked, [str(w.message) for w in leaked]

"""Helpers shared by the ``ocr_pdf`` test modules. Not a test module.

Two kinds of test use these. Those that need the *real* recogniser take the ``engine`` fixture
(defined in each module from :func:`engine_problem`) and skip, with the reason, on a machine
where Windows OCR cannot run. Those about the tool's *boundary* -- its limits, its supervision,
what it does with a child's answer -- replace the worker's command line with a stub child
(:func:`use_child`) and run on any machine that can start a process.

The pytest process itself never imports ``winrt``: a process that has loaded the Windows
Runtime access-violates if onnxruntime is loaded after it, and this suite loads onnxruntime.
``ocr_available`` reads package metadata for exactly that reason.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import pytest

import jarvis.tools.builtin.ocr_pdf as ocr_module
from jarvis.tools.builtin.ocr_pdf import ocr_available, probe_recognisers
from tests.ocr_fixtures import fonts_available

HANG = "import time\ntime.sleep(120)\n"


@functools.cache
def engine_problem() -> str | None:
    """Why the real OCR engine cannot be used here, or ``None`` if it can."""
    if sys.platform != "win32":
        return "Windows OCR needs Windows"
    if not fonts_available():
        return "the Windows fonts the fixtures are drawn with are missing"
    if not ocr_available():
        return "the pinned OCR support (pip install -e .[ocr]) is not installed"
    languages = probe_recognisers()
    if not languages:
        return "the OCR engine will not start in the isolated child"
    if not any(tag.lower().startswith("en") for tag in languages):
        return "no English OCR pack is installed"
    return None


def require_engine() -> None:
    """Skip the calling test, saying why, unless the real engine can run."""
    problem = engine_problem()
    if problem:
        pytest.skip(problem)


def use_child(monkeypatch: pytest.MonkeyPatch, code: str, token: str = "") -> None:
    """Make the tool run ``code`` in the real, supervised child instead of the worker."""
    monkeypatch.setattr(
        ocr_module,
        "_worker_argv",
        lambda *_a, **_k: [sys.executable, "-I", "-B", "-c", code, token],
    )


def use_base_interpreter_child(monkeypatch: pytest.MonkeyPatch, code: str, token: str = "") -> None:
    """As :func:`use_child`, but the *base* interpreter, not the virtual environment's launcher.

    The launcher puts what it starts in a job object that dies with it, which would make a
    "the grandchild was killed too" test pass for the wrong reason.
    """
    base = getattr(sys, "_base_executable", sys.executable)
    monkeypatch.setattr(
        ocr_module, "_worker_argv", lambda *_a, **_k: [base, "-I", "-B", "-c", code, token]
    )


def alive(token: str) -> list[int]:
    """Processes whose command line carries ``token``."""
    return [p.pid for p in psutil.process_iter(["cmdline"]) if token in (p.info["cmdline"] or [])]


async def gone(token: str, within_s: float = 6.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if not alive(token):
            return True
        await asyncio.sleep(0.05)
    return False


async def appeared(token: str, within_s: float = 6.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if alive(token):
            return True
        await asyncio.sleep(0.05)
    return False


def reap(token: str) -> None:
    """Never leave a test's process behind, whatever happened."""
    for pid in alive(token):
        with contextlib.suppress(psutil.Error):
            psutil.Process(pid).kill()


def put(folder: Path, data: bytes, name: str = "doc.pdf") -> Path:
    path = folder / name
    path.write_bytes(data)
    return path


def reply(payload: object) -> str:
    """Child code that prints ``payload`` as JSON and exits 0 -- what a worker's answer is."""
    return f"import sys, json\nsys.stdout.write(json.dumps({payload!r}))\n"


def quality(page: int, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "page": page,
        "words": 3,
        "chars": 10,
        "alpha": 0.9,
        "common": 0.5,
        "ink": 0.02,
        "non_text": 0.0,
        "layout": "prose",
        "rotation": 0,
        "stability": None,
        "dpi": 200,
        "flags": [],
    }
    return {**base, **overrides}


def ok_answer(**overrides: Any) -> dict[str, Any]:
    """A well-formed worker answer for a two-page document."""
    base: dict[str, Any] = {
        "status": "ok",
        "page_count": 2,
        "first_page": 1,
        "last_page": 2,
        "pages": [[1, "one two three"], [2, "four five six"]],
        "quality": [quality(1), quality(2)],
        "truncated": False,
        "page_cut": False,
        "next_page": None,
        "engine": "en-US",
        "dpi": 200,
    }
    return {**base, **overrides}


__all__ = [
    "HANG",
    "alive",
    "appeared",
    "engine_problem",
    "gone",
    "ok_answer",
    "put",
    "quality",
    "reap",
    "reply",
    "require_engine",
    "use_base_interpreter_child",
    "use_child",
]

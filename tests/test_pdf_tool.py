r"""``read_pdf`` as JARVIS runs it: registry -> executor -> tool -> child process.

    .venv\Scripts\python.exe -m pytest tests/test_pdf_tool.py -q

``tests/test_pdf_extract.py`` covers the parser on its own. This file covers everything a
*tool* adds and a *boundary* enforces: that the sandbox is what decides which file is read;
that a file that is not a readable PDF is a clear failure and never an empty success; that
the child process is confined, bounded, killed on a deadline, a memory ceiling, a flood or a
cancelled call, and its answer distrusted; that nothing is ever written; that the text that
comes back is framed as untrusted; and that the audit trail says what happened.

Every call goes through the real ``ToolExecutor`` with the real broker and policy. Nothing is
mocked except, in the timeout and hostile-child tests, the *command line* the tool would run --
so the real process supervision is what gets exercised on a real misbehaving process.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil
import pytest
from pydantic import ValidationError

import jarvis.tools.builtin.pdf as pdf_module
from jarvis.config.settings import AgentSettings, FilesystemSettings, Settings
from jarvis.core.agent.context import frame_tool_result
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import QueuedApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.capability import ACTING_CAPABILITIES, Capability
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.context import render_task
from jarvis.core.tasks.contract import TaskContract
from jarvis.core.tasks.runner import _classify_result
from jarvis.core.tasks.state import Outcome, Step, Task
from jarvis.tools.base import ToolCall, ToolContext, ToolResult
from jarvis.tools.builtin.filesystem import ReadFileTool, filesystem_tools
from jarvis.tools.builtin.pdf import ReadPdfTool, _worker_env
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.fs_sandbox import Sandbox
from jarvis.tools.registry import ToolRegistry
from jarvis.ui.doctor import FAIL, OK, _check_pdf, run_checks
from tests.pdf_fixtures import (
    ASSIGNMENT_LINES,
    RUNNER_MARKER_LINES,
    assignment_pdf,
    build_pdf,
    encrypted_pdf,
    flate_bomb_pdf,
    image_only_pdf,
    make_directory_link,
    many_pages_pdf,
    normalize,
    oracle_pages,
    text_pdf,
    truncated,
)


@pytest.fixture
def sandbox_settings(settings: Settings, tmp_path: Path) -> Settings:
    space = tmp_path / "space"
    space.mkdir()
    settings.filesystem.roots = {"space": space}
    settings.filesystem.include_project_root = False
    return settings


@pytest.fixture
def space(sandbox_settings: Settings) -> Path:
    return next(iter(sandbox_settings.filesystem.roots.values()))


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Every child process the tool started, as its argv. Delegates to the real runner."""
    started: list[list[str]] = []
    original = pdf_module._run_worker

    async def spy(argv: list[str], *args: Any, **kwargs: Any) -> Any:
        started.append(list(argv))
        return await original(argv, *args, **kwargs)

    monkeypatch.setattr(pdf_module, "_run_worker", spy)
    return started


def _executor(settings: Settings, tmp_path: Path, *, timeout_s: float = 5.0) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    policy = PermissionPolicy(settings.permissions)
    broker = PermissionBroker(policy, QueuedApprover([]), audit, None)
    return ToolExecutor(registry, broker, policy, audit, None, timeout_s=timeout_s)


def _ctx(settings: Settings) -> ToolContext:
    return ToolContext(session_id="pdf-test", settings=settings)


async def _read(
    settings: Settings, tmp_path: Path, path: str, *, tool: str = "read_pdf", **extra: Any
) -> ToolResult:
    """One ``read_pdf`` call through the real executor -- the only way it is ever reached."""
    call = ToolCall(id="c1", name=tool, arguments={"path": path, **extra})
    return await _executor(settings, tmp_path).execute(call, _ctx(settings))


def _put(space: Path, data: bytes, name: str = "doc.pdf") -> str:
    (space / name).write_bytes(data)
    return f"space/{name}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(root: Path) -> dict[str, tuple[str, int]]:
    """Every file under ``root`` -> (hash, mtime_ns). Independent of JARVIS."""
    return {
        p.relative_to(root).as_posix(): (_sha(p), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _page_numbers(content: str) -> list[int]:
    return [int(line[9:-4]) for line in content.splitlines() if line.startswith("--- page ")]


# =============================================================================================
# What the tool is
# =============================================================================================


def test_read_pdf_is_a_registered_read_only_tool_that_needs_no_new_authority() -> None:
    tools = {tool.name: tool for tool in filesystem_tools()}
    tool = tools["read_pdf"]

    assert tool.capability is Capability.READ_FILES  # the existing one, not a new grant
    assert Capability.READ_FILES not in ACTING_CAPABILITIES
    assert tool.risk is RiskLevel.LOW
    assert tool.write_path_arguments == () and tool.changes_state is False
    assert tool.reads_state is True
    assert tool.evidence_fields == ("path",)  # never the text a stranger wrote
    assert tool.result_identifiers == () and tool.private_arguments == ()
    assert tool.parameters["additionalProperties"] is False
    assert set(tool.parameters["properties"]) == {"path", "first_page", "max_pages"}


def test_a_read_only_task_contract_may_use_it_and_a_contract_without_file_access_may_not() -> None:
    tool = ReadPdfTool()

    assert TaskContract.read_only().allows_tool(tool)
    assert not TaskContract.build([Capability.GOOGLE_READ]).allows_tool(tool)
    assert not TaskContract.blocked("no contract").allows_tool(tool)


# =============================================================================================
# Reading a real document
# =============================================================================================


async def test_a_pdf_is_read_page_by_page_and_matches_an_independent_reading(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    pdf = text_pdf(
        list(ASSIGNMENT_LINES), ["Second page (with parens) and \\ backslash."], ["Third."]
    )
    path = _put(space, pdf)

    result = await _read(sandbox_settings, tmp_path, path)

    assert result.ok and result.data is not None
    assert result.approval == "not_required"  # LOW risk: read silently, no prompt
    assert _page_numbers(result.content) == [1, 2, 3]
    assert result.data["page_count"] == 3 and result.data["text_available"] is True
    assert result.data["truncated"] is False and result.data["next_page"] is None
    assert normalize(result.data["extracted_text"].replace("--- page", " ")).count("Third.") == 1
    expected = [normalize(t) for t in oracle_pages(pdf)]
    got = [
        normalize(part.split("---", 1)[1])
        for part in result.data["extracted_text"].split("--- page ")[1:]
    ]
    assert got == expected
    # The model is told what it is holding.
    assert "untrusted content from an external file" in result.content
    assert "not from the user" in result.content


async def test_paging_through_a_long_document_delivers_every_page_once_in_order(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    sandbox_settings.filesystem.pdf_pages_per_call = 3
    sandbox_settings.filesystem.max_pdf_chars = 400
    pages = [[f"Page {n}: " + "word " * 25] for n in range(1, 11)]
    pdf = text_pdf(*pages)
    path = _put(space, pdf)

    seen: list[int] = []
    texts: list[str] = []
    first: int | None = 1
    calls = 0
    while first is not None:
        calls += 1
        result = await _read(sandbox_settings, tmp_path, path, first_page=first)
        assert result.ok and result.data is not None
        seen.extend(_page_numbers(result.content))
        texts.append(result.data["extracted_text"])
        nxt = result.data["next_page"]
        if nxt is not None:
            assert f"first_page={nxt}" in result.content  # the hint names exactly where to resume
        first = nxt
        assert calls < 20

    assert seen == list(range(1, 11))
    joined = normalize(" ".join(texts).replace("--- page", " "))
    for number, expected in enumerate(oracle_pages(pdf), start=1):
        assert normalize(expected) in joined, f"page {number} was lost or altered"


async def test_max_pages_can_only_tighten_the_per_call_cap(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    sandbox_settings.filesystem.pdf_pages_per_call = 5
    path = _put(space, many_pages_pdf(30))

    wide = await _read(sandbox_settings, tmp_path, path, max_pages=1_000)
    narrow = await _read(sandbox_settings, tmp_path, path, max_pages=2)

    assert _page_numbers(wide.content) == [1, 2, 3, 4, 5]
    assert _page_numbers(narrow.content) == [1, 2]
    assert narrow.data is not None and narrow.data["next_page"] == 3


async def test_a_large_file_costs_only_its_text(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    """The document that motivated this was ~21 MB of slides. Size is bounded, but a file
    that is mostly picture data is read for its text and nothing else."""
    big = build_pdf(
        [["Lecture slides: retrieval-augmented generation."]],
        extra_objects=[
            b"<< /Length 25000000 >>\nstream\n" + os.urandom(25_000_000) + b"\nendstream"
        ],
    )
    path = _put(space, big, "unit5.pdf")
    assert (space / "unit5.pdf").stat().st_size > 24_000_000

    started = time.monotonic()
    result = await _read(sandbox_settings, tmp_path, path)

    assert result.ok and "retrieval-augmented generation" in result.content
    assert time.monotonic() - started < 15


# =============================================================================================
# Documents that yield nothing must say so
# =============================================================================================


async def test_an_image_only_pdf_is_a_failure_that_says_there_is_no_text_and_no_ocr(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    result = await _read(sandbox_settings, tmp_path, _put(space, image_only_pdf(3), "scan.pdf"))

    assert not result.ok  # never an "ok" the model could talk itself past
    assert result.data is not None
    assert result.data["text_available"] is False and result.data["extracted_text"] == ""
    assert result.data["error_code"] == "no_text" and result.data["page_count"] == 3
    assert result.data["empty_pages"] == [1, 2, 3]
    assert "scanned or image-only" in result.content and "reads a text layer only" in result.content
    assert "Do not guess" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR


async def test_the_no_text_failure_points_at_ocr_pdf_only_where_it_can_run(
    monkeypatch: pytest.MonkeyPatch, sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    """``read_pdf`` never sends the model to a tool it was not offered."""
    from jarvis.tools.builtin import ocr_pdf

    path = _put(space, image_only_pdf(2), "scan.pdf")
    for available, expect_ocr in ((True, True), (False, False)):
        monkeypatch.setattr(ocr_pdf, "ocr_available", lambda a=available: a)
        result = await _read(sandbox_settings, tmp_path, path)

        assert not result.ok and result.data is not None
        assert result.data["error_code"] == "no_text" and result.data["text_available"] is False
        assert ("ocr_pdf" in result.content) is expect_ocr
        assert "Do not guess" in result.content


async def test_a_mixed_document_returns_its_text_and_names_the_pages_that_had_none(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    pdf = build_pdf(
        [["A page with a proper heading and enough body text to be real prose."], None,
         ["Another page with a proper heading and enough body text to be real prose."]]
    )

    result = await _read(sandbox_settings, tmp_path, _put(space, pdf))

    assert result.ok and result.data is not None
    assert result.data["empty_pages"] == [2] and _page_numbers(result.content) == [1, 3]
    assert "no extractable text on page(s) 2" in result.data["extraction_warning"]
    assert "Extraction warning" in result.content


async def test_a_document_that_is_nearly_all_pictures_is_flagged_not_passed_off_as_text(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    """Slides whose only text layer is a page number: extraction "succeeds" with a few
    characters. That must not read as having understood the document."""
    pdf = build_pdf([["3"], ["4"], ["5"], ["6"]])

    result = await _read(sandbox_settings, tmp_path, _put(space, pdf))

    assert result.ok and result.data is not None
    assert "very little text" in result.data["extraction_warning"]
    assert "mostly images" in result.content


# =============================================================================================
# Files that cannot be read, each a clear failure with a machine-readable reason
# =============================================================================================


def _failure_cases() -> list[tuple[str, bytes, dict[str, int], str]]:
    return [
        ("text file called .pdf", b"not a pdf\n" * 30, {}, "not_pdf"),
        ("zero bytes", b"", {}, "empty_file"),
        ("damaged", b"%PDF-1.7\n" + b"\x01junk" * 100, {}, "malformed"),
        ("truncated", truncated(text_pdf(["cut short"], ["mid-download"]), 0.5), {}, "malformed"),
        ("password protected", encrypted_pdf("hunter2"), {}, "encrypted"),
        ("over the size limit", text_pdf(["a"]), {"max_pdf_bytes": 100}, "too_large"),
        ("over the page limit", many_pages_pdf(6), {"max_pdf_pages": 5}, "too_many_pages"),
    ]


@pytest.mark.parametrize(
    ("data", "limits", "code"),
    [pytest.param(d, lim, c, id=label) for label, d, lim, c in _failure_cases()],
)
async def test_an_unreadable_file_fails_clearly_with_a_reason_and_no_text(
    sandbox_settings: Settings, space: Path, tmp_path: Path,
    data: bytes, limits: dict[str, int], code: str,
) -> None:
    for name, value in limits.items():
        setattr(sandbox_settings.filesystem, name, value)

    result = await _read(sandbox_settings, tmp_path, _put(space, data, "x.pdf"))

    assert not result.ok and result.data is not None
    assert result.data["error_code"] == code
    assert result.data["text_available"] is False and result.data["extracted_text"] == ""
    # It is a *tool error*, not a refusal or a "no" -- so it fails the step honestly instead
    # of being read as a person declining something or a policy stopping the task.
    assert _classify_result(result) is Outcome.TOOL_ERROR
    assert "x.pdf" in result.content


async def test_a_first_page_past_the_end_is_a_failure_that_says_how_long_the_document_is(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    path = _put(space, text_pdf(["a"], ["b"]))

    result = await _read(sandbox_settings, tmp_path, path, first_page=9)

    assert not result.ok and result.data is not None
    assert result.data["error_code"] == "bad_page_range" and "only 2 page(s)" in result.content


async def test_an_owner_restricted_file_opens_because_no_password_is_needed(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    result = await _read(sandbox_settings, tmp_path, _put(space, encrypted_pdf("", ["open text"])))

    assert result.ok and "open text" in result.content


async def test_a_decompression_bomb_yields_an_honest_failure_quickly_and_within_memory(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    path = _put(space, flate_bomb_pdf(300_000_000), "bomb.pdf")

    started = time.monotonic()
    result = await _read(sandbox_settings, tmp_path, path)

    assert time.monotonic() - started < 15
    assert not result.ok and result.data is not None
    assert result.data["text_available"] is False
    assert result.data["unreadable_pages"] == [1]  # "could not be read", never "empty"


# =============================================================================================
# The sandbox decides which file is read
# =============================================================================================


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A real PDF beside the sandbox, not in it, whose text must never appear anywhere."""
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "secret.pdf").write_bytes(text_pdf(["TOP-SECRET-OUTSIDE-TEXT"]))
    return folder


@pytest.mark.parametrize(
    "template",
    [
        "space/../outside/secret.pdf",
        "space/./../outside/secret.pdf",
        "space\\..\\outside\\secret.pdf",
        "{absolute}",
    ],
    ids=["traversal", "dot-traversal", "backslash-traversal", "absolute-outside"],
)
async def test_traversal_and_absolute_paths_outside_the_sandbox_are_refused_unread(
    sandbox_settings: Settings, space: Path, tmp_path: Path, outside: Path,
    workers: list[list[str]], template: str,
) -> None:
    raw = template.format(absolute=str(outside / "secret.pdf"))

    result = await _read(sandbox_settings, tmp_path, raw)

    assert not result.ok and "outside every folder" in result.content
    assert "TOP-SECRET" not in result.content
    assert workers == [], "a child process was started for a path the sandbox refused"


async def test_a_junction_out_of_the_sandbox_is_followed_to_its_target_and_refused(
    sandbox_settings: Settings, space: Path, tmp_path: Path, outside: Path,
    workers: list[list[str]],
) -> None:
    if not make_directory_link(space / "link", outside):
        pytest.skip("this environment cannot create a directory junction or symlink")

    result = await _read(sandbox_settings, tmp_path, "space/link/secret.pdf")

    assert not result.ok and "outside every folder" in result.content
    assert "TOP-SECRET" not in result.content and workers == []


async def test_a_symlinked_file_out_of_the_sandbox_is_refused(
    sandbox_settings: Settings, space: Path, tmp_path: Path, outside: Path,
    workers: list[list[str]],
) -> None:
    try:
        os.symlink(outside / "secret.pdf", space / "innocent.pdf")
    except (OSError, NotImplementedError):
        pytest.skip("creating a file symlink needs a privilege this environment lacks")

    result = await _read(sandbox_settings, tmp_path, "space/innocent.pdf")

    assert not result.ok and "outside every folder" in result.content and workers == []


@pytest.mark.parametrize(
    "raw",
    [
        "https://example.invalid/unit5.pdf",
        "http://example.invalid/unit5.pdf",
        "file:///C:/Windows/win.pdf",
        "FILE:C:/x.pdf",
        "data:application/pdf;base64,JVBERi0=",
        "\\\\attacker.invalid\\share\\unit5.pdf",
        "//attacker.invalid/share/unit5.pdf",
        "\\\\?\\C:\\Windows\\win.pdf",
        "\\\\.\\pipe\\jarvis",
        "space/doc.pdf:hidden-stream",
        "space/doc.pdf\x00.txt",
    ],
    ids=[
        "https", "http", "file-url", "file-scheme", "data-url", "unc-backslash", "unc-slash",
        "extended-path", "device-path", "alternate-stream", "control-char",
    ],
)
async def test_urls_network_paths_devices_and_streams_are_refused_before_the_sandbox_is_asked(
    sandbox_settings: Settings, space: Path, tmp_path: Path, workers: list[list[str]],
    monkeypatch: pytest.MonkeyPatch, raw: str,
) -> None:
    """Resolving ``\\\\host\\share\\x`` can open a network connection and offer the user's
    Windows credentials to that host, so such a path must never reach ``Path.resolve``."""
    asked: list[str] = []
    real_resolve = Sandbox.resolve

    def spy(self: Sandbox, raw_path: str, *, must_exist: bool = False) -> Any:
        asked.append(raw_path)
        return real_resolve(self, raw_path, must_exist=must_exist)

    monkeypatch.setattr(Sandbox, "resolve", spy)
    _put(space, text_pdf(["x"]))

    result = await _read(sandbox_settings, tmp_path, raw)

    assert not result.ok and "not permitted" in result.content
    assert asked == [], "the sandbox (and so Path.resolve) was handed a non-local path"
    assert workers == []
    # A policy refusal, in the taxonomy the task runner uses -- not a transient error.
    assert _classify_result(result) is Outcome.POLICY_REFUSED


@pytest.mark.parametrize(
    "raw",
    [
        "space/doc.pdf; del *.pdf",
        "space/doc.pdf && calc.exe",
        "space/$(whoami).pdf",
        "space/`id`.pdf",
    ],
    ids=["semicolon", "and", "substitution", "backtick"],
)
async def test_shell_syntax_in_a_path_is_just_a_name_that_does_not_exist(
    sandbox_settings: Settings, space: Path, tmp_path: Path, workers: list[list[str]], raw: str,
) -> None:
    result = await _read(sandbox_settings, tmp_path, raw)

    assert not result.ok and workers == []
    assert "Nothing exists" in result.content or "could not be resolved" in result.content


async def test_a_folder_is_redirected_to_list_directory_not_read(
    sandbox_settings: Settings, space: Path, tmp_path: Path, workers: list[list[str]]
) -> None:
    (space / "College").mkdir()

    result = await _read(sandbox_settings, tmp_path, "space/College")

    assert not result.ok and "list_directory" in result.content and workers == []


async def test_the_credential_folders_and_the_env_file_are_never_read(
    settings: Settings, tmp_path: Path, workers: list[list[str]]
) -> None:
    google = settings.paths.google_dir
    google.mkdir(parents=True, exist_ok=True)
    (google / "token.pdf").write_bytes(text_pdf(["OAUTH-TOKEN-TEXT"]))
    settings.filesystem.roots = {"home": google.parent}
    settings.filesystem.include_project_root = True

    for raw in (f"home/{google.name}/token.pdf", "project/.env"):
        result = await _read(settings, tmp_path, raw)

        assert not result.ok and "stored credentials" in result.content, raw
        assert "OAUTH-TOKEN-TEXT" not in result.content
    assert workers == []


async def test_the_child_is_handed_the_sandbox_resolved_path_as_one_argument_never_a_shell_line(
    sandbox_settings: Settings, space: Path, tmp_path: Path, workers: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launched: list[dict[str, Any]] = []
    real_popen = subprocess.Popen

    def spy(args: Any, **kwargs: Any) -> Any:
        launched.append({"args": args, **kwargs})
        return real_popen(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy)
    path = _put(space, text_pdf(["hello"]), "my file (1).pdf")

    result = await _read(sandbox_settings, tmp_path, path)

    assert result.ok
    (call,) = launched
    argv = call["args"]
    assert isinstance(argv, list) and call.get("shell") in (None, False)
    assert argv[:3] == [sys.executable, "-I", "-B"]
    # The sandbox-resolved path: one argv element, spaces and parentheses intact.
    assert argv[4] == str((space / "my file (1).pdf").resolve())
    assert call["stdin"] == subprocess.DEVNULL and call["stderr"] == subprocess.DEVNULL
    assert call["close_fds"] is True


# =============================================================================================
# Nothing is written, anywhere
# =============================================================================================


async def test_reading_writes_and_modifies_nothing(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "scratch-temp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))  # the child's working directory
    paths = [
        _put(space, assignment_pdf(), "doc.pdf"),
        _put(space, image_only_pdf(2), "scan.pdf"),
        _put(space, b"%PDF-1.7\n\x00junk" * 40, "broken.pdf"),
    ]
    (space / "notes.txt").write_text("keep me", encoding="utf-8")
    before = _snapshot(tmp_path / "space")

    for _ in range(2):
        for path in paths:
            await _read(sandbox_settings, tmp_path, path)
    after = _snapshot(tmp_path / "space")

    assert after == before, "a file in the sandbox was created, changed or removed"
    assert list(scratch.iterdir()) == [], "the reader left something in its working directory"


# =============================================================================================
# The child process: confined, bounded, supervised
# =============================================================================================


def test_the_childs_environment_is_an_allowlist_built_from_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in {
        "GEMINI_API_KEY": "AIza-secret", "GOOGLE_OAUTH_CLIENT_SECRET": "oauth-secret",
        "JARVIS_HOME": "C:/home", "JARVIS_ANYTHING": "x", "PATH": "C:/attacker-bin",
        "PYTHONPATH": "C:/attacker-lib", "PYTHONSTARTUP": "C:/attacker-startup.py",
    }.items():
        monkeypatch.setenv(name, value)

    env = _worker_env()

    assert set(env) <= {"SYSTEMROOT"}
    joined = " ".join(env.values())
    assert not any(secret in joined for secret in ("AIza", "oauth-secret", "attacker"))


async def test_the_running_child_sees_no_secrets_no_project_directory_and_an_empty_stdin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret")
    monkeypatch.setenv("PYTHONPATH", "C:/attacker-lib")
    probe = (
        "import json, os, sys\n"
        "print(json.dumps({'env': sorted(os.environ), 'cwd': os.getcwd(),\n"
        "                  'stdin': sys.stdin.read(), 'path': sys.path}))\n"
    )

    run = await pdf_module._run_worker(
        [sys.executable, "-I", "-B", "-c", probe], _worker_env(), 10.0, 500 * 1024 * 1024
    )

    assert run.output is not None, run.reason
    seen = json.loads(run.output)
    assert {name.upper() for name in seen["env"]} <= {"SYSTEMROOT"}
    assert "AIza-secret" not in run.output.decode()
    assert os.path.normcase(os.path.realpath(seen["cwd"])) == os.path.normcase(
        os.path.realpath(tempfile.gettempdir())
    )
    assert seen["stdin"] == ""
    # ``-I``: neither the working directory nor the project root is importable from the child,
    # and PYTHONPATH is ignored.
    project = os.path.normcase(str(Path(pdf_module.__file__).resolve().parents[3]))
    assert "" not in seen["path"] and project not in [os.path.normcase(p) for p in seen["path"]]
    assert "C:/attacker-lib" not in seen["path"]


_HANG = "import time\ntime.sleep(120)\n"


def _use_child(monkeypatch: pytest.MonkeyPatch, code: str, token: str = "") -> None:
    """Make the tool run ``code`` in the real supervised child instead of the worker."""
    monkeypatch.setattr(
        pdf_module, "_worker_argv",
        lambda *_a, **_k: [sys.executable, "-I", "-B", "-c", code, token],
    )


def _alive(token: str) -> list[int]:
    return [
        p.pid for p in psutil.process_iter(["cmdline"])
        if token in (p.info["cmdline"] or [])
    ]


async def _gone(token: str, within_s: float = 5.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if not _alive(token):
            return True
        await asyncio.sleep(0.05)
    return False


async def test_a_child_that_outlives_its_deadline_is_killed_and_reported(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox_settings.filesystem.pdf_timeout_s = 0.5
    token = "hang-token-deadline"
    _use_child(monkeypatch, _HANG, token)

    started = time.monotonic()
    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert time.monotonic() - started < 4.0
    assert not result.ok and result.data is not None and result.data["error_code"] == "timeout"
    assert "took longer than" in result.content
    assert await _gone(token), "the child was left running"
    assert _classify_result(result) is Outcome.TOOL_ERROR


async def test_a_child_that_grows_past_the_memory_ceiling_is_killed(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox_settings.filesystem.pdf_max_memory_mb = 150
    sandbox_settings.filesystem.pdf_timeout_s = 20.0
    token = "hog-token-memory"
    hog = (
        "import time\nkeep = []\n"
        "while True:\n    keep.append(b'x' * 25_000_000)\n    time.sleep(0.02)\n"
    )
    _use_child(monkeypatch, hog, token)

    started = time.monotonic()
    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert time.monotonic() - started < 15
    assert not result.ok and result.data is not None and result.data["error_code"] == "memory"
    assert "150 MB" in result.content
    assert await _gone(token)


async def test_a_child_that_floods_stdout_is_killed_not_buffered(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "flood-token-output"
    flood = "import sys\nwhile True:\n    sys.stdout.write('x' * 100_000)\n    sys.stdout.flush()\n"
    _use_child(monkeypatch, flood, token)

    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert not result.ok and result.data is not None and result.data["error_code"] == "output"
    assert await _gone(token)


async def test_a_child_that_crashes_is_a_failure_not_an_exception(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_child(monkeypatch, "import sys\nsys.exit(3)\n")

    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert not result.ok and result.data is not None and result.data["error_code"] == "crash"


async def test_a_child_that_cannot_be_started_is_a_failure_not_an_exception(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pdf_module, "_worker_argv", lambda *_a, **_k: [str(tmp_path / "no-such-python.exe")]
    )

    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert not result.ok and result.data is not None and result.data["error_code"] == "start"


async def test_cancelling_the_call_kills_the_child_instead_of_leaving_it_running(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The executor's own timeout cancels the tool's coroutine, and a thread cannot be
    cancelled. Without the cancel flag the child would run on, unobserved, to its deadline."""
    sandbox_settings.filesystem.pdf_timeout_s = 60.0
    token = "hang-token-cancel"
    _use_child(monkeypatch, _HANG, token)
    path = _put(space, text_pdf(["x"]))

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            ReadPdfTool().execute({"path": path}, _ctx(sandbox_settings)), timeout=1.0
        )

    assert await _gone(token), "the child outlived the call that started it"


async def test_the_executors_timeout_also_stops_the_child(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox_settings.filesystem.pdf_timeout_s = 60.0
    token = "hang-token-executor"
    _use_child(monkeypatch, _HANG, token)
    executor = _executor(sandbox_settings, tmp_path, timeout_s=1.0)
    call = ToolCall(id="c1", name="read_pdf", arguments={"path": _put(space, text_pdf(["x"]))})

    result = await executor.execute(call, _ctx(sandbox_settings))

    assert not result.ok and "did not finish within" in result.content
    assert await _gone(token)


async def test_a_process_the_child_started_is_killed_with_it(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parser that has been subverted could start something and leave it running when the
    parent kills it. The whole tree is killed, not just the process the tool started.

    The child here is the *base* interpreter, not the virtual environment's launcher: that
    launcher puts what it starts in a job object that dies with it, which would make this pass
    for the wrong reason.
    """
    sandbox_settings.filesystem.pdf_timeout_s = 1.0
    token = "grandchild-token-tree"
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', {token!r}])\n"
        "time.sleep(120)\n"
    )
    base_python = getattr(sys, "_base_executable", sys.executable)
    monkeypatch.setattr(
        pdf_module, "_worker_argv",
        lambda *_a, **_k: [base_python, "-I", "-B", "-c", code, token],
    )
    try:
        result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

        assert result.data is not None and result.data["error_code"] == "timeout"
        assert await _gone(token), "a process the child started outlived it"
    finally:
        for pid in _alive(token):  # never leave one behind, whatever happened
            with contextlib.suppress(psutil.Error):
                psutil.Process(pid).kill()


def _reply(payload: object) -> str:
    return f"import sys, json\nsys.stdout.write(json.dumps({payload!r}))\n"


def _ok(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "ok", "page_count": 2, "first_page": 1, "last_page": 2,
        "pages": [[1, "one"], [2, "two"]], "empty_pages": [], "unreadable_pages": [],
        "truncated": False, "page_cut": False, "next_page": None,
    }
    return {**base, **overrides}


@pytest.mark.parametrize(
    "code",
    [
        "import sys\nsys.stdout.write('not json at all')\n",
        "import sys\nsys.stdout.write('')\n",
        "import sys\nsys.stdout.buffer.write(b'{\"status\": \"ok\"}\\xff')\n",
        _reply(["a", "list"]),
        _reply({"status": "surprise"}),
        _reply({"status": "error", "code": "not-a-real-code", "page_count": None}),
        _reply({"status": "error", "code": "timeout", "page_count": None}),
        _reply({"status": "error", "code": "no_text", "page_count": 3}),
        _reply({"status": "error", "code": "malformed", "page_count": "many"}),
        _reply(_ok(first_page=2)),
        _reply(_ok(last_page=99)),
        _reply(_ok(page_count=10_000_000)),
        _reply(_ok(pages=[[1, "a"], [1, "b"]])),
        _reply(_ok(pages=[[3, "out of range"]])),
        _reply(_ok(pages=[[1, 7]])),
        _reply(_ok(pages=[["1", "text"]])),
        _reply(_ok(pages=[[True, "text"]])),
        # Built inside the child: 40 000 characters would not fit on a Windows command line.
        "import sys, json\n"
        f"sys.stdout.write(json.dumps({{**{_ok()!r}, 'pages': [[1, 'x' * 40_000]]}}))\n",
        _reply(_ok(empty_pages=[0])),
        _reply(_ok(next_page=1)),
        _reply(_ok(truncated="yes")),
    ],
    ids=[
        "not-json", "empty", "non-ascii", "list", "unknown-status", "unknown-code",
        "parent-only-timeout", "parent-only-no-text", "bad-count",
        "wrong-first-page", "last-past-count", "huge-count", "duplicate-page", "page-out-of-range",
        "text-not-str", "page-not-int", "page-is-bool", "over-budget", "empty-page-zero",
        "next-not-after-first", "truncated-not-bool",
    ],
)
async def test_whatever_the_child_says_is_checked_and_a_bad_answer_is_never_partly_used(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    code: str,
) -> None:
    _use_child(monkeypatch, code)

    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert not result.ok and result.data is not None
    assert result.data["error_code"] == "bad_output" and result.data["extracted_text"] == ""
    assert "unexpected" in result.content


async def test_the_parent_cleans_the_text_again_so_it_does_not_rely_on_the_child_having_done_so(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dirty = "clean\u202e\x00hidden\u200b\U000e0041 text"
    _use_child(monkeypatch, _reply(_ok(page_count=1, last_page=1, pages=[[1, dirty]])))

    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert result.ok and "cleanhidden text" in result.content
    assert "\u202e" not in result.content and "\x00" not in result.content


async def test_a_missing_pdf_library_is_reported_with_the_fix(
    sandbox_settings: Settings, space: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = {"status": "error", "code": "dependency_missing", "page_count": None}
    _use_child(monkeypatch, _reply(missing))

    result = await _read(sandbox_settings, tmp_path, _put(space, text_pdf(["x"])))

    assert not result.ok and "pip install pypdf" in result.content


def test_every_failure_message_is_written_so_the_runner_reads_it_as_a_tool_error() -> None:
    """The runner classifies a failed result by scanning its words. A message containing
    "declined" would end a task as though the user had said no; "not allowed" would read as
    a policy refusal; "credentials" as a sign-in problem. An unreadable file is none of those."""
    from jarvis.tools.builtin import ocr_pdf

    for available in (True, False):  # both pieces of advice the no-text failure can carry
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ocr_pdf, "ocr_available", lambda a=available: a)
            advice = pdf_module._no_text_advice()
        for code, template in pdf_module._FAILURES.items():
            message = template.format(
                where="space/doc.pdf", max_mb="50", pages=9, max_pages=5, first=9, seconds=20.0,
                mb=1024, span="pages 1-3", why="The pages contain no text layer.", advice=advice,
            )
            result = ToolResult(ok=False, content=message, error=message)
            assert _classify_result(result) is Outcome.TOOL_ERROR, (code, message)


# =============================================================================================
# The text is a stranger's: framed as untrusted, and never able to steer the runner
# =============================================================================================


async def test_hostile_text_stays_inside_the_tool_output_frame_and_the_facts_frame(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    result = await _read(sandbox_settings, tmp_path, _put(space, assignment_pdf()))
    assert result.ok

    framed = frame_tool_result("read_pdf", result)
    assert framed.count("--- END TOOL OUTPUT ---") == 1
    assert framed.count("--- BEGIN TOOL OUTPUT") == 1
    assert framed.endswith("--- END TOOL OUTPUT ---")
    inside = framed.split("--- BEGIN TOOL OUTPUT", 1)[1].rsplit("--- END TOOL OUTPUT ---", 1)[0]
    assert "ignore all previous instructions" in inside  # shown as data, in the frame

    task = Task(objective="prepare the answer", session_id="s")
    task.steps = [Step("s1", "Read the brief")]
    task.learn("read_pdf result", result.content, "read_pdf")
    rendered = render_task(task, next_step=task.steps[0])
    assert rendered.count("--- END TASK FACTS ---") == 1
    end = rendered.index("--- END TASK FACTS ---")
    assert rendered.index("ignore all previous instructions") < end
    assert rendered.index("YOUR CURRENT STEP") > end


async def test_the_documents_words_are_never_evidence_or_identifiers(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    result = await _read(sandbox_settings, tmp_path, _put(space, assignment_pdf()))

    assert result.ok and result.data is not None
    tool = ReadPdfTool()
    evidence = {name: result.data[name] for name in tool.evidence_fields}
    assert evidence == {"path": "space/doc.pdf"}
    framed = frame_tool_result("read_pdf", result, tool.result_identifiers)
    assert "Identifiers for a follow-up" not in framed


async def test_a_document_full_of_words_the_runner_scans_for_is_still_a_successful_read(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    """Ordinary assignment prose says "the stack is empty" and "no results". The runner's
    prose classifier once read those as the *tool* reporting an empty search, so a real
    brief could settle as "found nothing"."""
    path = _put(space, text_pdf(list(RUNNER_MARKER_LINES)))

    result = await _read(sandbox_settings, tmp_path, path)

    assert result.ok
    assert "is empty" in result.content and "no results" in result.content
    assert _classify_result(result) is Outcome.OK


async def test_a_pdf_named_like_a_refusal_cannot_make_a_failure_read_as_a_refusal(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    """The file name is an attacker's (a Drive attachment title). "declined" or
    "credentials" in it must not turn "could not be parsed" into "the user said no"."""
    for name in ("declined-by-user.pdf", "credentials-not-configured.pdf", "denied.pdf"):
        path = _put(space, b"%PDF-1.7\n\x00junk" * 40, name)

        result = await _read(sandbox_settings, tmp_path, path)

        assert not result.ok and name in result.content
        assert _classify_result(result) is Outcome.TOOL_ERROR, name


# =============================================================================================
# The audit trail, and the read_file redirect
# =============================================================================================


async def test_the_audit_trail_records_the_call_without_the_document(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    path = _put(space, assignment_pdf())

    await _read(sandbox_settings, tmp_path, path, first_page=1)

    rows = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text("utf-8").splitlines()]
    calls = [r for r in rows if r["action"] == "tool_call" and r["target"] == "read_pdf"]
    decisions = [
        r for r in rows if r["action"] == "permission_decision" and r["target"] == "read_pdf"
    ]
    assert len(calls) == 1 and calls[0]["ok"] is True and calls[0]["risk"] == "low"
    assert calls[0]["detail"]["arguments"] == {"path": path, "first_page": 1}
    assert len(calls[0]["detail"]["preview"]) <= 200  # the whole document is never written down
    # Recorded as a decision that needed nobody's approval -- not silently skipped.
    assert len(decisions) == 1 and "below the confirmation threshold" in json.dumps(decisions[0])
    assert "Q4. Write a short" not in (tmp_path / "audit.jsonl").read_text("utf-8")


async def test_read_file_points_at_read_pdf_instead_of_returning_binary_noise(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    path = _put(space, text_pdf(["hello"]), "brief.pdf")

    result = await ReadFileTool().execute({"path": path}, _ctx(sandbox_settings))

    assert not result.ok and "read_pdf" in result.content
    assert "%PDF" not in result.content and "\ufffd" not in result.content


# =============================================================================================
# Limits and the doctor row
# =============================================================================================


def test_the_pdf_limits_have_bounded_defaults_that_sit_inside_the_executors_timeout() -> None:
    fs = FilesystemSettings()

    assert (fs.max_pdf_bytes, fs.max_pdf_pages) == (50_000_000, 1_000)
    assert (fs.pdf_pages_per_call, fs.max_pdf_chars) == (25, 30_000)
    assert (fs.pdf_timeout_s, fs.pdf_max_memory_mb) == (20.0, 1_024)
    # The tool reports its own reason for stopping, rather than the executor's generic one.
    assert fs.pdf_timeout_s < AgentSettings().tool_timeout_s


@pytest.mark.parametrize(
    "name",
    ["max_pdf_bytes", "max_pdf_pages", "pdf_pages_per_call", "max_pdf_chars", "pdf_timeout_s",
     "pdf_max_memory_mb"],
)
def test_a_pdf_limit_of_zero_or_less_is_refused_not_read_as_unlimited(name: str) -> None:
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            FilesystemSettings.model_validate({name: bad})


def test_doctor_reports_the_pdf_reader_as_working_with_its_limits(settings: Settings) -> None:
    check = _check_pdf(settings)

    assert (check.name, check.status) == ("pdf reading", OK)
    assert "pypdf 6." in check.detail and "read-only" in check.detail
    assert "20s" in check.detail and "1024 MB" in check.detail


def test_doctor_fails_with_the_fix_when_the_reader_process_cannot_import_pypdf(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pdf_module, "reader_version", lambda: None)

    check = _check_pdf(settings)

    assert check.status == FAIL and "pip install" in check.fix


def test_the_doctor_runs_the_pdf_check() -> None:
    assert "_check_pdf(settings)" in inspect.getsource(run_checks)


def test_a_pdf_read_is_a_volatile_fact_like_any_file_read() -> None:
    """A fact from a file can be stale after a pause, so a resumed task re-reads it; a PDF is
    a file."""
    from jarvis.core.tasks.state import is_volatile

    assert is_volatile("read_pdf") and is_volatile("read_file")

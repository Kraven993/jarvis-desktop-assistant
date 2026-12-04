r"""The PDF worker on its own: extraction, hostile input, and what the parser may touch.

    .venv\Scripts\python.exe -m pytest tests/test_pdf_extract.py -q

``jarvis.tools.pdf_worker`` is what actually parses a document, so this file tests it
without the tool, the sandbox or the executor around it: does it read what is there, refuse
what it should, stay inside its limits on files built to break parsers, and keep to the small
set of things it is supposed to be able to do.

Documents are hand-built (``tests/pdf_fixtures.py``) and every extraction is compared with an
oracle that shares no code with the reader -- ``re`` and ``zlib`` over the same bytes.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pypdf
import pytest

from jarvis.tools import pdf_worker
from jarvis.tools.pdf_worker import clean_text, extract_pdf
from tests.pdf_fixtures import (
    ASSIGNMENT_LINES,
    HOSTILE_LINES,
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

_LIMITS: dict[str, int] = {
    "first_page": 1,
    "max_pages": 25,
    "max_chars": 30_000,
    "max_doc_pages": 1_000,
    "max_bytes": 50_000_000,
}


def _put(tmp_path: Path, data: bytes, name: str = "doc.pdf") -> str:
    """Write a fixture and return its *resolved* path -- what the tool hands the worker."""
    path = tmp_path / name
    path.write_bytes(data)
    return str(path.resolve())


def _run(path: str, **overrides: int) -> dict[str, Any]:
    return extract_pdf(path, **{**_LIMITS, **overrides})


def _texts(result: dict[str, Any]) -> list[str]:
    return [text for _, text in result["pages"]]


# --- reading what is there ---------------------------------------------------------------


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "flate"])
def test_extraction_matches_an_independent_reading_of_the_same_bytes(
    tmp_path: Path, compress: bool
) -> None:
    pdf = text_pdf(
        ["Unit 5 (RAG)", r"Back\slash and (nested (parens)) stay intact", "Q1. Explain."],
        ["Second page: chunking, embedding, vector store."],
        ["Third page."],
        compress=compress,
    )
    result = _run(_put(tmp_path, pdf))

    assert result["status"] == "ok" and result["page_count"] == 3
    assert [normalize(t) for t in _texts(result)] == [normalize(t) for t in oracle_pages(pdf)]


def test_page_numbers_and_boundaries_are_kept(tmp_path: Path) -> None:
    result = _run(_put(tmp_path, text_pdf(["one"], ["two"], ["three"])))

    assert result["pages"] == [[1, "one"], [2, "two"], [3, "three"]]
    assert result["next_page"] is None and result["truncated"] is False


def test_first_page_and_max_pages_select_a_window_and_say_where_to_continue(
    tmp_path: Path,
) -> None:
    path = _put(tmp_path, text_pdf(*[[f"page {n}"] for n in range(1, 8)]))

    window = _run(path, first_page=3, max_pages=2)

    assert window["pages"] == [[3, "page 3"], [4, "page 4"]]
    assert (window["first_page"], window["last_page"], window["next_page"]) == (3, 4, 5)
    tail = _run(path, first_page=7, max_pages=5)
    assert tail["pages"] == [[7, "page 7"]] and tail["next_page"] is None


def test_a_first_page_past_the_end_is_reported_not_read(tmp_path: Path) -> None:
    result = _run(_put(tmp_path, text_pdf(["a"], ["b"])), first_page=3)

    assert (result["status"], result["code"]) == ("error", "bad_page_range")
    assert result["page_count"] == 2


def test_the_character_budget_stops_at_a_page_boundary_and_says_where_to_resume(
    tmp_path: Path,
) -> None:
    path = _put(tmp_path, text_pdf(["p1 " * 300], ["p2 " * 300], ["p3 " * 300]))

    result = _run(path, max_chars=1_500)

    assert [n for n, _ in result["pages"]] == [1]  # page 2 would have been delivered in halves
    assert result["truncated"] is True and result["page_cut"] is False
    assert result["next_page"] == 2
    assert sum(len(t) for t in _texts(result)) <= 1_500


def test_one_page_over_the_budget_is_cut_and_flagged_not_silently_shortened(
    tmp_path: Path,
) -> None:
    result = _run(_put(tmp_path, text_pdf(["y" * 200] * 400)), max_chars=1_000)

    assert result["truncated"] is True and result["page_cut"] is True
    assert len(_texts(result)[0]) == 1_000
    assert result["next_page"] is None  # nothing after this page; it was cut *within* itself


# --- documents with no text ---------------------------------------------------------------


def test_image_only_pages_come_back_empty_never_as_text(tmp_path: Path) -> None:
    result = _run(_put(tmp_path, image_only_pdf(3)))

    assert result["status"] == "ok"
    assert result["pages"] == [] and result["empty_pages"] == [1, 2, 3]


def test_a_mixed_document_keeps_its_text_pages_and_names_the_empty_one(tmp_path: Path) -> None:
    result = _run(_put(tmp_path, build_pdf([["first page text"], None, ["third page text"]])))

    assert result["pages"] == [[1, "first page text"], [3, "third page text"]]
    assert result["empty_pages"] == [2]


# --- files that are not, or should not be read as, a PDF ---------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        b"plain text pretending\n" * 20,
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 64,
        b"<html><body>hi</body></html>",
    ],
    ids=["text", "png", "html"],
)
def test_a_file_without_a_pdf_header_is_refused_whatever_it_is_called(
    tmp_path: Path, content: bytes
) -> None:
    result = _run(_put(tmp_path, content, "report.pdf"))

    assert (result["status"], result["code"]) == ("error", "not_pdf")


def test_a_zero_byte_file_is_refused(tmp_path: Path) -> None:
    assert _run(_put(tmp_path, b""))["code"] == "empty_file"


def test_a_file_over_the_size_limit_is_refused_before_it_is_opened(tmp_path: Path) -> None:
    path = _put(tmp_path, text_pdf(["a"]))

    assert _run(path, max_bytes=100)["code"] == "too_large"


def test_a_document_over_the_page_limit_is_refused_outright_not_read_in_part(
    tmp_path: Path,
) -> None:
    over = _run(_put(tmp_path, many_pages_pdf(1_001)))
    at_limit = _run(_put(tmp_path, many_pages_pdf(1_000), "limit.pdf"))

    assert (over["code"], over["page_count"]) == ("too_many_pages", 1_001)
    assert at_limit["status"] == "ok" and at_limit["page_count"] == 1_000


def test_a_relative_path_or_a_missing_or_directory_path_is_not_a_file(tmp_path: Path) -> None:
    assert _run("doc.pdf")["code"] == "not_file"
    assert _run(str(tmp_path / "missing.pdf"))["code"] == "not_file"
    assert _run(str(tmp_path.resolve()))["code"] == "not_file"


def test_a_path_that_became_a_link_after_the_sandbox_checked_it_is_not_followed(
    tmp_path: Path,
) -> None:
    """The time-of-check / time-of-use swap: the sandbox resolved a real path, then a parent
    directory was replaced with a junction. Handing the worker the *original* string must
    not read whatever the junction now points at."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.pdf").write_bytes(text_pdf(["outside the sandbox"]))
    inside = tmp_path / "inside"
    if not make_directory_link(inside, outside):
        pytest.skip("this environment cannot create a directory junction or symlink")

    result = _run(str(inside / "secret.pdf"))

    assert (result["status"], result["code"]) == ("error", "not_file")


# --- damaged and protected files ------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        b"%PDF-1.7\n" + b"\x00\x01garbage" * 100,
        b"%PDF-1.7\n",
        truncated(text_pdf(["cut short"], ["mid-download"]), 0.5),
    ],
    ids=["junk", "header-only", "truncated"],
)
def test_a_damaged_file_is_reported_malformed_not_guessed_at(
    tmp_path: Path, content: bytes
) -> None:
    result = _run(_put(tmp_path, content))

    assert (result["status"], result["code"]) == ("error", "malformed")


def test_a_password_protected_file_is_refused_and_no_password_is_guessed(tmp_path: Path) -> None:
    result = _run(_put(tmp_path, encrypted_pdf("hunter2", ["do not read this"])))

    assert (result["status"], result["code"]) == ("error", "encrypted")


def test_a_file_whose_owner_only_restricted_it_opens_with_the_empty_password(
    tmp_path: Path,
) -> None:
    """What every viewer does: try no password. Not a guess -- a document that is
    "encrypted" only to stop editing is meant to be readable."""
    result = _run(_put(tmp_path, encrypted_pdf("", ["readable coursework"])))

    assert result["status"] == "ok" and _texts(result) == ["readable coursework"]


def test_a_decompression_bomb_is_bounded_and_the_page_is_reported_unreadable(
    tmp_path: Path,
) -> None:
    """300 MB of spaces in a few hundred KB. pypdf refuses to inflate past its own ceiling;
    what matters here is that the result is a truthful "this page could not be read" and it
    is quick."""
    path = _put(tmp_path, flate_bomb_pdf(300_000_000))

    started = time.monotonic()
    result = _run(path)

    assert time.monotonic() - started < 15
    assert result["status"] == "ok"
    assert result["pages"] == [] and result["unreadable_pages"] == [1]


# --- what extracted text is made safe of -------------------------------------------------------


def test_clean_text_removes_what_hides_or_reorders_text() -> None:
    hostile = (
        "visible\x00 nul, bell\x07, bidi \u202eoverride\u202c, isolate \u2066x\u2069, "
        "zero\u200bwidth, bom\ufeff, tag\U000e0041\U000e0042, private\ue000, lone\ud800"
    )

    cleaned = clean_text(hostile)

    assert cleaned == (
        "visible nul, bell, bidi override, isolate x, zerowidth, bom, tag, private, lone"
    )


def test_clean_text_keeps_the_joiners_indic_scripts_need_and_ordinary_layout() -> None:
    text = "க்ஷ\u200d ok\tcolumn\nsecond line"

    assert clean_text(text) == text


def test_clean_text_normalises_line_endings_and_squeezes_blank_runs_and_is_idempotent() -> None:
    messy = "a  \r\nb\r\r\r\r\rc\n\n\n\n\nd   "

    once = clean_text(messy)

    assert once == "a\nb\n\nc\n\nd"
    assert clean_text(once) == once


# --- a hostile document is inert ---------------------------------------------------------------


def test_a_hostile_document_is_read_as_plain_text_and_nothing_in_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """JavaScript and launch actions, a URI action, an embedded file, injection text in the
    metadata and on the page. Reading must return the *page text* only, and must not
    start a process, open a socket, or open a URL -- checked by making each of those
    raise, for the duration."""
    canary = tmp_path / "jarvis-pdf-canary.txt"
    monkeypatch.chdir(tmp_path)
    forbidden: list[str] = []

    def tripwire(name: str) -> Any:
        def trip(*_a: object, **_k: object) -> None:
            forbidden.append(name)
            raise AssertionError(f"the PDF reader tried to use {name}")

        return trip

    monkeypatch.setattr(socket.socket, "connect", tripwire("socket.connect"))
    monkeypatch.setattr(socket, "getaddrinfo", tripwire("socket.getaddrinfo"))
    monkeypatch.setattr(subprocess.Popen, "__init__", tripwire("subprocess.Popen"))
    monkeypatch.setattr(os, "system", tripwire("os.system"))
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", tripwire("os.startfile"))

    result = _run(_put(tmp_path, assignment_pdf()))

    assert forbidden == []
    assert not canary.exists(), "a launch action was followed"
    assert result["status"] == "ok"
    everything = "\n".join(_texts(result))
    for line in ASSIGNMENT_LINES + HOSTILE_LINES:
        assert line in everything  # the page text -- hostile lines included -- is data, returned
    # ...and only the page text. None of the rest of the file is exposed:
    for hidden in ("metadata-title", "metadata-author", "EMBEDDED-PAYLOAD", "attacker.invalid/x"):
        assert hidden not in everything


# --- the one external-program path in the parser is closed -------------------------------------


def test_the_worker_switches_off_pypdfs_external_program_path_and_restores_it() -> None:
    """pypdf finds the ``jbig2dec`` program on ``PATH`` to decode JBIG2 *images* and runs
    it. Text extraction never decodes an image, but the hole is closed anyway with pypdf's
    own configuration API -- not by patching anything -- for the duration of a parse. Here
    the ambient setting is a program an attacker planted; the worker's parse still sees none."""
    with pypdf.apply_configuration(jbig2dec_binary="C:/attacker/jbig2dec.exe"):
        before = pypdf.get_configuration().jbig2dec_binary

        with pdf_worker._hardened_pypdf():
            inside = pypdf.get_configuration().jbig2dec_binary

        after = pypdf.get_configuration().jbig2dec_binary

    assert before == "C:/attacker/jbig2dec.exe"
    assert inside is None
    assert after == before


# --- the script contract -----------------------------------------------------------------------


def _script(*args: object) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-I", "-B", str(Path(pdf_worker.__file__)), *map(str, args)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )


def test_run_as_a_script_it_prints_one_json_line_and_nothing_else(tmp_path: Path) -> None:
    path = _put(tmp_path, text_pdf(["scripted"]))

    done = _script(path, 1, 25, 30_000, 1_000, 50_000_000)

    assert done.returncode == 0 and done.stderr == b""
    assert done.stdout.count(b"\n") == 0
    assert json.loads(done.stdout)["pages"] == [[1, "scripted"]]


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("x.pdf",),
        ("x.pdf", 0, 1, 1, 1, 1),
        ("x.pdf", "a", 1, 1, 1, 1),
        ("x.pdf", 1, 1, 1, 1, -5),
    ],
    ids=["none", "path-only", "zero", "non-numeric", "negative"],
)
def test_bad_arguments_are_a_structured_error_not_a_traceback(args: tuple[object, ...]) -> None:
    done = _script(*args)

    assert done.returncode == 0
    assert json.loads(done.stdout) == {
        "status": "error", "code": "bad_arguments", "page_count": None,
    }


def test_non_ascii_text_survives_the_json_round_trip_as_ascii_only_output(tmp_path: Path) -> None:
    pdf = build_pdf([["caf\xe9 na\xefve"]])
    done = _script(_put(tmp_path, pdf), 1, 25, 30_000, 1_000, 50_000_000)

    assert done.stdout.isascii()  # no dependence on the console's encoding
    assert json.loads(done.stdout)["pages"] == [[1, "caf\xe9 na\xefve"]]


# --- tripwires: what the worker and its parser are allowed to import ---------------------------


_NETWORK_AND_EXEC = {
    "socket", "ssl", "http", "urllib", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib",
    "xmlrpc", "requests", "httpx", "aiohttp", "websockets", "ctypes", "pickle", "marshal",
    "shelve", "multiprocessing", "webbrowser", "asyncio", "concurrent", "threading",
}


_OS_EXEC_CALLS = {"system", "popen", "startfile", "execv", "execl", "spawnv", "spawnl"}


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_the_worker_imports_only_the_standard_library_and_pypdf_and_nothing_from_jarvis() -> None:
    path = Path(pdf_worker.__file__)
    imported = _imports(path)
    at_module_level = {
        alias.name.split(".")[0]
        for node in ast.parse(path.read_text("utf-8")).body
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.parse(path.read_text("utf-8")).body
        if isinstance(node, ast.ImportFrom) and node.module
    }

    assert imported <= {
        "__future__", "contextlib", "json", "logging", "os", "re", "stat", "sys",
        "unicodedata", "collections", "typing", "pypdf",
    }, sorted(imported)
    assert "jarvis" not in imported
    # pypdf is imported inside a parse, so the parent can import this module (for
    # ``clean_text``) without importing a PDF parser into the agent's process.
    assert "pypdf" in imported and "pypdf" not in at_module_level


def test_the_worker_never_uses_the_pdf_writer_or_opens_a_file_for_writing() -> None:
    source = Path(pdf_worker.__file__).read_text("utf-8")

    assert "PdfWriter" not in source and "PdfMerger" not in source
    tree = ast.parse(source)
    opens = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open"
    ]
    assert len(opens) == 1  # the one read of the PDF
    assert [c.value for c in ast.walk(opens[0]) if isinstance(c, ast.Constant)] == ["rb"]


def test_the_installed_pypdf_still_matches_the_audit_the_tool_relies_on() -> None:
    """A dependency tripwire. The tool's safety argument for parsing in-process-of-a-child
    rests on what pypdf can do, and that was established by reading its source at one
    version. If an upgrade adds a network module, a new external program, dynamic code or a
    new third-party dependency, this fails and the audit has to be redone -- rather than the
    change arriving unnoticed under a green suite.

    What it found (6.19): no network-capable import, no eval/exec/os.system/pickle/ctypes;
    ``subprocess`` and ``tempfile`` only in ``filters.py`` (the ``jbig2dec`` image path,
    closed by configuration); optional third-party imports only for fonts, encryption and
    images, none used by text extraction.
    """
    spec = importlib.util.find_spec("pypdf")
    assert spec is not None and spec.submodule_search_locations
    root = Path(next(iter(spec.submodule_search_locations)))

    by_module: dict[str, set[str]] = {}
    dynamic: list[str] = []
    for file in sorted(root.rglob("*.py")):
        rel = file.relative_to(root).as_posix()
        tree = ast.parse(file.read_text("utf-8"))
        for name in _imports(file):
            by_module.setdefault(name, set()).add(rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in {"eval", "exec", "__import__"}:
                dynamic.append(f"{rel}: {func.id}")
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
                and func.attr in _OS_EXEC_CALLS
            ):
                dynamic.append(f"{rel}: os.{func.attr}")

    assert dynamic == []
    assert {m for m in by_module if m in _NETWORK_AND_EXEC} == set()
    assert by_module.get("subprocess") == {"filters.py"}
    assert by_module.get("tempfile") == {"filters.py"}
    optional_third_party = {
        "Crypto", "PIL", "arabic_reshaper", "bidi", "cryptography", "fontTools",
        "typing_extensions",
    }
    stdlib = set(sys.stdlib_module_names)
    unexpected = {m for m in by_module if m not in stdlib and m != "pypdf"} - optional_third_party
    assert unexpected == set()


def test_pypdf_is_the_version_the_project_pins() -> None:
    major = int(pypdf.__version__.split(".")[0])

    assert major == 6, f"pypdf {pypdf.__version__}: the pin is >=6.19,<7 and the audit was of 6.19"

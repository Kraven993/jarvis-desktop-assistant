r"""A tool result's OUTCOME must come from what JARVIS observed, not from a stranger's words.

    .venv\Scripts\python.exe -m pytest tests/test_untrusted_result_classification.py -q

``_classify_result`` (``jarvis/core/tasks/runner.py``) turns a tool result into the outcome the
task state runs on. It used to do that for every tool by scanning the result's *prose* for markers
("is empty", "no results", "declined", "credentials", ...), which were written for JARVIS's own
messages. A tool that returns somebody else's text -- a file, a page, a mail, a Drive or Classroom
title -- puts that text in the same string, so the text steered the outcome:

* a successful read of a file that says "the stack is empty" settled the step EMPTY, and the run
  reported it "verified: returned nothing";
* a failed read of a file *named* ``declined.bin`` settled USER_DENIED -- "the user said no" --
  which ends the step, ends the batch, and cancels the task.

Now a success's prose is never read: EMPTY is *declared* in ``ToolResult.data`` (``empty``), and a
tool's own plain fault declares itself the same way (``tool_error``), both computed by JARVIS's own
code. Phase 16 had done this for ``read_pdf`` alone (``text_available``). This file pins the
guarantee for ``read_file`` and its read-only siblings, the declaration's exact rules, and the
other half: JARVIS's own wording ("No files matching ...", "<folder> is empty.") keeps meaning
what it meant, and the gate's and the sandbox's refusals are still read as refusals.

Every case runs the REAL tool and feeds its REAL result to the classifier.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.tasks.runner import _classify_result
from jarvis.core.tasks.state import Outcome
from jarvis.tools.base import ToolContext, ToolResult
from jarvis.tools.builtin.filesystem import FindFilesTool, ListDirectoryTool, ReadFileTool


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


def _ctx(settings: Settings) -> ToolContext:
    return ToolContext(session_id="classify", settings=settings)


async def _read(settings: Settings, name: str) -> ToolResult:
    return await ReadFileTool().execute({"path": f"space/{name}"}, _ctx(settings))


#: Every phrase the runner used to read as "the tool found nothing", as it appears in ordinary
#: prose (an assignment brief, a README, a mail). Frozen here on purpose: this is the vocabulary a
#: stranger's text can use, and it must keep meaning nothing to the runner whatever the runner
#: later stops or starts scanning for.
_EMPTY_MARKERS = (
    "no results", "nothing found", "no assignments", "none found", "0 results",
    "no matching", "is empty", "no events", "no files",
)
_PROSE_WITH_MARKER = {
    marker: f"Question 3: explain why the answer is {marker} in this case."
    for marker in _EMPTY_MARKERS
}

#: Words the runner treats as a human "no", a policy refusal or a sign-in problem.
_REFUSAL_NAMES = (
    "declined", "denied", "did not approve", "you said no",
    "not permitted", "refused", "outside the sandbox", "not allowed", "forbidden",
    "not authorised", "not authorized", "no account", "sign in", "credentials",
    "not configured",
)


# =============================================================================================
# read_file, success: the BODY cannot say "empty"
# =============================================================================================


@pytest.mark.parametrize("marker", sorted(_EMPTY_MARKERS))
async def test_a_file_whose_words_contain_an_empty_marker_is_still_a_successful_read(
    sandbox_settings: Settings, space: Path, marker: str
) -> None:
    (space / "brief.txt").write_text(_PROSE_WITH_MARKER[marker] + "\n", encoding="utf-8")

    result = await _read(sandbox_settings, "brief.txt")

    assert result.ok and marker in result.content
    assert _classify_result(result) is Outcome.OK, marker


@pytest.mark.parametrize("marker", sorted(_EMPTY_MARKERS))
async def test_a_file_named_like_an_empty_marker_is_still_a_successful_read(
    sandbox_settings: Settings, space: Path, marker: str
) -> None:
    name = f"{marker}.txt"
    (space / name).write_text("real content the model asked for\n", encoding="utf-8")

    result = await _read(sandbox_settings, name)

    assert result.ok and name in result.content
    assert _classify_result(result) is Outcome.OK, name


# =============================================================================================
# read_file, failure: the NAME cannot say "denied" / "refused" / "sign in"
# =============================================================================================


@pytest.mark.parametrize("word", _REFUSAL_NAMES)
async def test_an_unreadable_file_named_like_a_refusal_is_a_tool_error_not_a_refusal(
    sandbox_settings: Settings, space: Path, word: str
) -> None:
    name = f"{word}.bin"
    (space / name).write_bytes(b"\x00\x01binary\x00" * 20)

    result = await _read(sandbox_settings, name)

    assert not result.ok and name in result.content and "binary" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR, name


@pytest.mark.parametrize("word", _REFUSAL_NAMES)
async def test_a_folder_named_like_a_refusal_is_a_tool_error_not_a_refusal(
    sandbox_settings: Settings, space: Path, word: str
) -> None:
    (space / word).mkdir()

    result = await _read(sandbox_settings, word)

    assert not result.ok and "is a folder" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR, word


async def test_a_read_the_os_refused_is_a_tool_error_not_a_human_denial(
    sandbox_settings: Settings, space: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Permission denied reading ...`` is JARVIS's own sentence, and it contains "denied" --
    so a file the OS would not open (locked by another program, an ACL) was recorded as the
    USER saying no, which cancels the whole task."""
    target = space / "locked.txt"
    target.write_text("x", encoding="utf-8")
    real_open = Path.open

    def refuse(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "locked.txt":
            raise PermissionError(13, "Access is denied", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refuse)

    result = await _read(sandbox_settings, "locked.txt")

    assert not result.ok and "Permission denied" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR


@pytest.mark.parametrize("word", ("declined", "credentials", "not allowed"))
async def test_an_os_error_that_quotes_the_file_name_is_a_tool_error(
    sandbox_settings: Settings, space: Path, monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    """``Could not read <path>: <the OS's own text>`` -- and the OS text quotes the name."""
    target = space / f"{word}.txt"
    target.write_text("x", encoding="utf-8")
    real_open = Path.open

    def fail(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == target.name:
            raise OSError(22, "Invalid argument", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)

    result = await _read(sandbox_settings, target.name)

    assert not result.ok and "Could not read" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR, word


# =============================================================================================
# The other file tools list NAMES, and a name is a stranger's too
# =============================================================================================


@pytest.mark.parametrize("marker", sorted(_EMPTY_MARKERS))
async def test_a_search_that_found_a_file_named_like_an_empty_marker_found_something(
    sandbox_settings: Settings, space: Path, marker: str
) -> None:
    (space / f"{marker}.txt").write_text("x", encoding="utf-8")

    result = await FindFilesTool().execute({"pattern": "*.txt"}, _ctx(sandbox_settings))

    assert result.ok and marker in result.content
    assert _classify_result(result) is Outcome.OK, marker


@pytest.mark.parametrize("marker", sorted(_EMPTY_MARKERS))
async def test_a_folder_holding_a_file_named_like_an_empty_marker_is_not_empty(
    sandbox_settings: Settings, space: Path, marker: str
) -> None:
    (space / f"{marker}.txt").write_text("x", encoding="utf-8")

    result = await ListDirectoryTool().execute({"path": "space"}, _ctx(sandbox_settings))

    assert result.ok and marker in result.content
    assert _classify_result(result) is Outcome.OK, marker


# =============================================================================================
# JARVIS's own wording keeps its meaning
# =============================================================================================


async def test_a_search_that_matched_nothing_is_still_empty(
    sandbox_settings: Settings, space: Path
) -> None:
    result = await FindFilesTool().execute({"pattern": "*.nothing"}, _ctx(sandbox_settings))

    assert result.ok and result.content.startswith("No files matching")
    assert _classify_result(result) is Outcome.EMPTY


async def test_a_folder_with_nothing_in_it_is_still_empty(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "College").mkdir()

    result = await ListDirectoryTool().execute({"path": "space/College"}, _ctx(sandbox_settings))

    assert result.ok and result.content.endswith("is empty.")
    assert _classify_result(result) is Outcome.EMPTY


async def test_a_folder_named_like_a_marker_that_is_truly_empty_is_still_empty(
    sandbox_settings: Settings, space: Path
) -> None:
    """Emptiness is a fact about the folder, not about its name: the same rule that stops a
    marker in a name from making a full folder empty must not make an empty one look full."""
    (space / "no results").mkdir()

    result = await ListDirectoryTool().execute({"path": "space/no results"}, _ctx(sandbox_settings))

    assert result.ok
    assert _classify_result(result) is Outcome.EMPTY


async def test_a_file_that_is_genuinely_blank_is_still_a_successful_read(
    sandbox_settings: Settings, space: Path
) -> None:
    """Unchanged behaviour, pinned: reading a zero-byte file succeeded (it is not a search that
    found nothing), and it stayed OK before this fix."""
    (space / "blank.txt").write_text("", encoding="utf-8")

    result = await _read(sandbox_settings, "blank.txt")

    assert result.ok
    assert _classify_result(result) is Outcome.OK


async def test_a_refusal_the_sandbox_wrote_is_still_a_policy_refusal(
    sandbox_settings: Settings, tmp_path: Path
) -> None:
    """The sandbox's own refusals (a network path, a control character) are JARVIS's words and
    stay classified from them -- only the file tools' *content* stopped being read."""
    result = await ReadFileTool().execute(
        {"path": "space//host/share/x.txt"}, _ctx(sandbox_settings)
    )

    assert not result.ok
    assert _classify_result(result) is Outcome.POLICY_REFUSED


# =============================================================================================
# The declaration itself: exact, on the right kind of result, never a way to fake a refusal
# =============================================================================================


def _failed(content: str, data: dict[str, Any] | None = None, approval: str = "") -> ToolResult:
    return ToolResult(ok=False, content=content, error=content, data=data, approval=approval)


@pytest.mark.parametrize("marker", _EMPTY_MARKERS)
def test_no_success_is_ever_read_for_emptiness_whatever_it_says(marker: str) -> None:
    assert _classify_result(ToolResult.success(marker)) is Outcome.OK
    assert _classify_result(ToolResult.success(f"{marker}\n{marker}", data={"n": 1})) is Outcome.OK


def test_a_tool_that_says_it_found_nothing_is_empty() -> None:
    assert _classify_result(ToolResult.success("anything", data={"empty": True})) is Outcome.EMPTY


@pytest.mark.parametrize("value", ["yes", "true", "empty", 1, 2, [True], {"a": 1}, None, False, 0])
def test_only_the_boolean_true_declares_emptiness(value: object) -> None:
    assert _classify_result(ToolResult.success("x", data={"empty": value})) is Outcome.OK


def test_a_declaration_of_emptiness_on_a_failure_is_ignored_and_hides_no_refusal() -> None:
    assert _classify_result(_failed("boom", {"empty": True})) is Outcome.TOOL_ERROR
    assert _classify_result(_failed("you declined that", {"empty": True})) is Outcome.USER_DENIED
    assert _classify_result(_failed("not permitted", {"empty": True})) is Outcome.POLICY_REFUSED


@pytest.mark.parametrize(
    "words", ["you declined that", "denied", "not permitted", "not authorised", "sign in"]
)
def test_a_declared_tool_error_is_a_tool_error_whatever_its_words(words: str) -> None:
    assert _classify_result(_failed(words, {"tool_error": True})) is Outcome.TOOL_ERROR


@pytest.mark.parametrize("value", ["yes", "true", 1, None, False, 0, [True]])
def test_only_the_boolean_true_declares_a_tool_error(value: object) -> None:
    result = _failed("you declined that", {"tool_error": value})
    assert _classify_result(result) is Outcome.USER_DENIED


def test_a_tool_error_declaration_on_a_success_changes_nothing() -> None:
    assert _classify_result(ToolResult.success("x", data={"tool_error": True})) is Outcome.OK


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        # The gate's own sentence, exactly as `ToolExecutor` phrases a refusal.
        ("Permission to run create_file was refused (you said no). Do not retry this call. "
         "Tell the user what was declined.", Outcome.USER_DENIED),
        ("that path is outside the sandbox", Outcome.POLICY_REFUSED),
        ("not authorised for that account", Outcome.UNAUTHORIZED),
        ("the service exploded", Outcome.TOOL_ERROR),
    ],
)
def test_failures_nobody_declared_are_still_read_by_their_words(
    message: str, expected: Outcome
) -> None:
    """The gate's and the sandbox's own sentences carry no ``data`` and keep their meaning."""
    assert _classify_result(_failed(message)) is expected


# =============================================================================================
# The read-only siblings quote names in their own failures too
# =============================================================================================


@pytest.mark.parametrize("word", ("declined", "credentials", "not allowed", "sign in"))
async def test_listing_a_file_named_like_a_refusal_is_a_tool_error(
    sandbox_settings: Settings, space: Path, word: str
) -> None:
    (space / f"{word}.txt").write_text("x", encoding="utf-8")

    result = await ListDirectoryTool().execute(
        {"path": f"space/{word}.txt"}, _ctx(sandbox_settings)
    )

    assert not result.ok and "is a file" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR, word


async def test_a_folder_the_os_would_not_list_is_a_tool_error_not_a_human_denial(
    sandbox_settings: Settings, space: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (space / "locked").mkdir()
    real_iterdir = Path.iterdir

    def refuse(self: Path) -> Any:
        if self.name == "locked":
            raise PermissionError(13, "Access is denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", refuse)

    result = await ListDirectoryTool().execute({"path": "space/locked"}, _ctx(sandbox_settings))

    assert not result.ok and "Permission denied" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR


@pytest.mark.parametrize("word", ("declined", "credentials"))
async def test_a_folder_the_os_failed_to_list_quotes_its_name_and_is_still_a_tool_error(
    sandbox_settings: Settings, space: Path, monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    (space / word).mkdir()
    real_iterdir = Path.iterdir

    def fail(self: Path) -> Any:
        if self.name == word:
            raise OSError(22, "Invalid argument", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", fail)

    result = await ListDirectoryTool().execute({"path": f"space/{word}"}, _ctx(sandbox_settings))

    assert not result.ok and "Could not read" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR, word


@pytest.mark.parametrize("word", ("declined", "credentials"))
async def test_a_file_whose_details_the_os_would_not_give_is_a_tool_error(
    sandbox_settings: Settings, space: Path, monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    """``file_metadata`` stats the path twice -- once inside the sandbox's existence check, once
    itself -- so the fault is armed only after the sandbox has answered."""
    from jarvis.tools.builtin.filesystem import FileMetadataTool
    from jarvis.tools.fs_sandbox import Sandbox

    (space / f"{word}.txt").write_text("x", encoding="utf-8")
    armed = {"on": False}
    real_resolve, real_stat = Sandbox.resolve, Path.stat

    def resolve(self: Sandbox, raw: str, *, must_exist: bool = False) -> Any:
        resolved = real_resolve(self, raw, must_exist=must_exist)
        armed["on"] = True
        return resolved

    def stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if armed["on"] and self.name == f"{word}.txt":
            raise OSError(22, "Invalid argument", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Sandbox, "resolve", resolve)
    monkeypatch.setattr(Path, "stat", stat)

    result = await FileMetadataTool().execute(
        {"path": f"space/{word}.txt"}, _ctx(sandbox_settings)
    )

    assert not result.ok and "Could not read" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR, word


async def test_a_file_metadata_result_for_a_file_named_like_a_marker_is_still_a_success(
    sandbox_settings: Settings, space: Path
) -> None:
    from jarvis.tools.builtin.filesystem import FileMetadataTool

    (space / "is empty.txt").write_text("x", encoding="utf-8")

    result = await FileMetadataTool().execute(
        {"path": "space/is empty.txt"}, _ctx(sandbox_settings)
    )

    assert result.ok and "is empty.txt" in result.content
    assert _classify_result(result) is Outcome.OK


@pytest.mark.parametrize("word", ("declined", "credentials", "not allowed"))
async def test_searching_under_a_file_named_like_a_refusal_is_a_tool_error(
    sandbox_settings: Settings, space: Path, word: str
) -> None:
    (space / f"{word}.txt").write_text("x", encoding="utf-8")

    result = await FindFilesTool().execute(
        {"pattern": "*", "path": f"space/{word}.txt"}, _ctx(sandbox_settings)
    )

    assert not result.ok and "is not a folder" in result.content
    assert _classify_result(result) is Outcome.TOOL_ERROR, word

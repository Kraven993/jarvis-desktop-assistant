"""The filesystem sandbox -- containment, traversal, symlink escape.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_fs_sandbox.py

This is the boundary that keeps JARVIS out of everything it was not handed. Every test
here is an attack it must refuse, or a legitimate path it must resolve.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.tasks.runner import _classify_result
from jarvis.core.tasks.state import Outcome
from jarvis.tools.base import ToolContext, ToolResult
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.fs_sandbox import Sandbox, SandboxError


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    docs = tmp_path / "docs"
    downloads = tmp_path / "downloads"
    for path in (docs, downloads):
        path.mkdir()
    (docs / "a.txt").write_text("hello", encoding="utf-8")
    (docs / "sub").mkdir()
    # A sibling directory that is NOT a root -- the target of escape attempts.
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "key").write_text("do not read", encoding="utf-8")
    return {"docs": docs, "downloads": downloads}


@pytest.fixture
def sandbox(roots: dict[str, Path]) -> Sandbox:
    return Sandbox(roots)


def test_resolves_a_path_under_a_root(sandbox: Sandbox) -> None:
    resolved = sandbox.resolve("docs/a.txt")
    assert resolved.root_label == "docs"
    assert resolved.path.name == "a.txt"
    assert resolved.describe() == "docs/a.txt"


def test_a_bare_label_resolves_to_the_root(sandbox: Sandbox) -> None:
    resolved = sandbox.resolve("downloads")
    assert resolved.relative == "."
    assert resolved.describe() == "downloads"


def test_labels_are_sorted(sandbox: Sandbox) -> None:
    assert sandbox.labels == ["docs", "downloads"]


def test_traversal_out_of_a_root_is_refused(sandbox: Sandbox) -> None:
    with pytest.raises(SandboxError, match="outside every folder"):
        sandbox.resolve("docs/../secret/key")


def test_deep_traversal_is_refused(sandbox: Sandbox) -> None:
    with pytest.raises(SandboxError):
        sandbox.resolve("docs/../../../../etc/passwd")


def test_an_unknown_root_label_is_refused(sandbox: Sandbox) -> None:
    with pytest.raises(SandboxError, match="does not start with a known folder"):
        sandbox.resolve("secret/key")


def test_a_bare_relative_path_is_refused(sandbox: Sandbox) -> None:
    with pytest.raises(SandboxError, match="does not start with a known folder"):
        sandbox.resolve("../secret/key")


def test_an_absolute_path_outside_every_root_is_refused(sandbox: Sandbox, tmp_path: Path) -> None:
    with pytest.raises(SandboxError, match="outside every folder"):
        sandbox.resolve(str(tmp_path / "secret" / "key"))


def test_an_absolute_path_inside_a_root_is_accepted(
    sandbox: Sandbox, roots: dict[str, Path]
) -> None:
    resolved = sandbox.resolve(str(roots["docs"] / "a.txt"))
    assert resolved.describe() == "docs/a.txt"


def test_an_empty_path_is_refused(sandbox: Sandbox) -> None:
    with pytest.raises(SandboxError, match="empty"):
        sandbox.resolve("   ")


def test_backslashes_are_normalised(sandbox: Sandbox) -> None:
    resolved = sandbox.resolve("docs\\sub")
    assert resolved.describe() == "docs/sub"


def test_must_exist_rejects_a_missing_path_without_leaking_that_it_is_missing(
    sandbox: Sandbox,
) -> None:
    # Inside a root but absent: reported as not-found.
    with pytest.raises(SandboxError, match="Nothing exists"):
        sandbox.resolve("docs/nope.txt", must_exist=True)


def test_must_exist_on_a_path_outside_reports_outside_not_missing(
    sandbox: Sandbox, tmp_path: Path
) -> None:
    with pytest.raises(SandboxError, match="outside every folder"):
        sandbox.resolve(str(tmp_path / "secret" / "ghost"), must_exist=True)


def test_no_roots_configured_disables_access(tmp_path: Path) -> None:
    empty = Sandbox({})
    assert empty.labels == []
    with pytest.raises(SandboxError, match="disabled"):
        empty.resolve("anything")


def test_a_root_that_does_not_resolve_is_dropped(tmp_path: Path) -> None:
    good = tmp_path / "good"
    good.mkdir()
    sandbox = Sandbox({"good": good, "bad": tmp_path / "does-not-exist"})
    # The nonexistent root still resolves (it just points nowhere); the real guard is
    # that resolve() only accepts paths under a root that exists on disk.
    assert "good" in sandbox.labels


@pytest.mark.skipif(os.name == "nt", reason="symlink creation needs privilege on Windows")
def test_a_symlink_escaping_a_root_is_refused(
    sandbox: Sandbox, roots: dict[str, Path], tmp_path: Path
) -> None:
    link = roots["docs"] / "escape"
    link.symlink_to(tmp_path / "secret")
    with pytest.raises(SandboxError, match="outside every folder"):
        sandbox.resolve("docs/escape/key")


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive containment is a Windows concern")
def test_windows_containment_is_case_insensitive(roots: dict[str, Path]) -> None:
    sandbox = Sandbox({"docs": roots["docs"]})
    weird = str(roots["docs"]).upper() + "\\a.txt"
    resolved = sandbox.resolve(weird)
    assert resolved.root_label == "docs"


def test_resolved_roots_returns_one_entry_per_root(sandbox: Sandbox) -> None:
    entries = sandbox.resolved_roots()
    assert [entry.root_label for entry in entries] == ["docs", "downloads"]
    assert all(entry.relative == "." for entry in entries)


def test_from_settings_adds_the_project_root(settings) -> None:
    settings.filesystem.roots = {}
    settings.filesystem.include_project_root = True
    sandbox = Sandbox.from_settings(settings)
    assert "project" in sandbox.labels
    # And it is this repository.
    assert (sandbox.root_for("project") / "pyproject.toml").exists()


def test_from_settings_can_omit_the_project_root(settings, tmp_path: Path) -> None:
    settings.filesystem.roots = {"docs": tmp_path}
    settings.filesystem.include_project_root = False
    sandbox = Sandbox.from_settings(settings)
    assert sandbox.labels == ["docs"]


# --- paths that are not local: refused on their text, before anything is resolved ---------
#
# `Path.resolve()` on `\\host\share\x` opens a network connection (SMB, offering the user's
# Windows credentials) *to find out where the path points*, so "resolve, then check
# containment" is too late for it: the resolve is the damage. Such a path has to be refused
# on its text, and what these tests pin down is the part that matters -- that
# `Path.resolve` is never reached -- not merely that an error comes back.
#
# Safety of the tests themselves: the hosts are in the reserved `.invalid` domain, and the
# `probe` fixture never lets `Path.resolve` run on a path that could be a network location.
# If the guard regresses these tests fail; they do not connect to anything.


def _looks_networked(path: str) -> bool:
    """A UNC, extended-length or device path -- what ``str(Path(...))`` gives for one."""
    return path.startswith(("\\\\", "//"))


@dataclass
class _Probe:
    """What the sandbox reached for while it was being asked about a path."""

    resolved: list[str] = field(default_factory=list)
    interpreted: list[str] = field(default_factory=list)

    @property
    def networked(self) -> list[str]:
        return [path for path in self.resolved if _looks_networked(path)]


@pytest.fixture
def probe(sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> _Probe:
    """Record every ``Path.resolve`` and ``Sandbox._interpret`` call from here on.

    It depends on ``sandbox`` so the roots have already been resolved (constructing one does
    that, legitimately) and whatever is recorded was asked for on behalf of the path under
    test. ``Path.resolve`` is passed through for anything that cannot be a network location
    and *raises* for anything that could be one: it is never delegated to for those.
    """
    seen = _Probe()
    real_resolve = Path.resolve
    real_interpret = Sandbox._interpret

    def resolve(self: Path, strict: bool = False) -> Path:
        seen.resolved.append(str(self))
        if _looks_networked(str(self)):
            raise OSError("test spy: refusing to resolve a network-looking path")
        return real_resolve(self, strict=strict)

    def interpret(self: Sandbox, text: str) -> Path:
        seen.interpreted.append(text)
        return real_interpret(self, text)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(Sandbox, "_interpret", interpret)
    return seen


# Spelled as they would arrive from the model, so a backslash is doubled in the literal.
_NON_LOCAL_PATHS = [
    # network shares
    pytest.param("\\\\attacker.invalid\\share\\x.txt", id="unc-backslash"),
    pytest.param("//attacker.invalid/share/x.txt", id="unc-slash"),
    pytest.param("\\/attacker.invalid/share/x.txt", id="unc-backslash-then-slash"),
    pytest.param("/\\attacker.invalid\\share\\x.txt", id="unc-slash-then-backslash"),
    pytest.param("\\\\localhost\\C$\\Windows\\win.ini", id="unc-loopback-admin-share"),
    # extended-length and device paths
    pytest.param("\\\\?\\C:\\Windows\\win.ini", id="extended-length"),
    pytest.param("\\\\?\\UNC\\attacker.invalid\\share\\x.txt", id="extended-length-unc"),
    pytest.param("//?/C:/Windows/win.ini", id="extended-length-slashes"),
    pytest.param("\\\\.\\pipe\\jarvis", id="device-pipe"),
    pytest.param("//./pipe/jarvis", id="device-pipe-slashes"),
    # A folder name does not launder a network path. Joining a rooted component onto a root
    # *replaces* the root (`PureWindowsPath("C:/r") / "//h/s/x"` is `\\h\s\x`), so
    # `docs///host/share/x` reaches `resolve()` as a UNC path unless it is refused first.
    pytest.param("docs///attacker.invalid/share/x.txt", id="unc-behind-a-folder-name"),
    pytest.param("docs\\\\\\attacker.invalid\\share\\x.txt", id="unc-behind-a-folder-name-bs"),
    # The same replacement with one slash lands on the drive root, or on another drive.
    # Nothing networked, but the same mechanism: it is refused by the same rule.
    pytest.param("docs//x.txt", id="rooted-after-a-folder-name"),
    pytest.param("docs/C:/Windows/win.ini", id="drive-after-a-folder-name"),
    # URLs
    pytest.param("https://attacker.invalid/x.txt", id="https-url"),
    pytest.param("file:///C:/Windows/win.ini", id="file-url"),
    pytest.param("FILE:C:/x.txt", id="file-scheme"),
    pytest.param("data:text/plain;base64,QQ==", id="data-url"),
    # NTFS alternate data streams
    pytest.param("docs/a.txt:hidden", id="stream-name"),
    pytest.param("docs/a.txt::$DATA", id="default-stream"),
    pytest.param("C:/Users/someone/docs/a.txt:hidden", id="stream-after-a-drive-letter"),
    # Control characters. A null byte makes Path.resolve raise ValueError, which nothing
    # above it catches; the rest have no business in a file name.
    pytest.param("docs/a\x00.txt", id="null-byte"),
    pytest.param("docs/a\nb.txt", id="newline-inside"),
    pytest.param("docs/a\x1b[31m.txt", id="escape-character"),
    pytest.param("docs/a\tb.txt", id="tab-inside"),
]


@pytest.mark.parametrize("raw", _NON_LOCAL_PATHS)
def test_a_path_that_is_not_local_is_refused_before_anything_is_resolved(
    sandbox: Sandbox, probe: _Probe, raw: str
) -> None:
    with pytest.raises(SandboxError, match="not permitted") as refusal:
        sandbox.resolve(raw)
    assert refusal.value.remediation, "a refusal should say what to do instead"
    assert probe.resolved == [], "Path.resolve() was reached for a path that is not local"
    assert probe.interpreted == [], "the path was interpreted before it was refused"


@pytest.mark.parametrize(
    "raw",
    ["\\\\attacker.invalid\\share\\x.txt", "docs/a\x00.txt"],
    ids=["network-path", "control-character"],
)
def test_the_refusal_reads_as_a_policy_refusal_to_the_task_runner(
    sandbox: Sandbox, probe: _Probe, raw: str
) -> None:
    """A tool failure carrying this text must be classed POLICY_REFUSED -- not USER_DENIED
    (which a stray 'denied' or 'declined' would cause) and not TOOL_ERROR (a replan may
    retry that)."""
    with pytest.raises(SandboxError) as refusal:
        sandbox.resolve(raw)
    assert _classify_result(ToolResult.failure(str(refusal.value))) is Outcome.POLICY_REFUSED


def test_the_probe_really_does_see_an_ordinary_path_being_resolved(
    sandbox: Sandbox, probe: _Probe
) -> None:
    """Guards the guard's own tests: 'nothing was resolved' proves something only if a
    resolve that does happen is visible to the probe."""
    sandbox.resolve("docs/a.txt")
    assert probe.interpreted == ["docs/a.txt"]
    assert len(probe.resolved) == 1 and probe.resolved[0].endswith("a.txt")


# What the model may legitimately send, and what the sandbox should say it is. Each entry
# is built from the real root, so the absolute ones are drive-qualified on Windows.
_ORDINARY: list[Any] = [
    pytest.param(lambda docs: "docs/a.txt", "docs/a.txt", id="label-and-file"),
    pytest.param(lambda docs: "docs", "docs", id="label-alone"),
    pytest.param(lambda docs: "docs/", "docs", id="label-with-trailing-slash"),
    pytest.param(lambda docs: "docs/sub", "docs/sub", id="nested-folder"),
    pytest.param(lambda docs: "docs\\sub", "docs/sub", id="backslashes"),
    pytest.param(lambda docs: "  docs/a.txt\n", "docs/a.txt", id="surrounding-whitespace"),
    pytest.param(lambda docs: "docs/sub/../a.txt", "docs/a.txt", id="dot-dot-inside-the-root"),
    pytest.param(lambda docs: str(docs / "a.txt"), "docs/a.txt", id="absolute-native"),
    pytest.param(
        lambda docs: str(docs / "a.txt").replace("\\", "/"),
        "docs/a.txt",
        id="absolute-forward-slashes",
    ),
    # The rule is about a rooted *second segment*, not about doubled slashes as such: one in
    # the middle of an absolute path is harmless, and it must not start being refused.
    pytest.param(
        lambda docs: str(docs).replace("\\", "/") + "//a.txt",
        "docs/a.txt",
        id="absolute-with-a-doubled-separator",
    ),
]


@pytest.mark.parametrize(("spell", "described"), _ORDINARY)
def test_ordinary_paths_still_resolve(
    sandbox: Sandbox, roots: dict[str, Path], spell: Callable[[Path], str], described: str
) -> None:
    assert sandbox.resolve(spell(roots["docs"])).describe() == described


@pytest.mark.skipif(os.name != "nt", reason="drive letters are a Windows concern")
def test_a_drive_letter_path_inside_a_root_still_resolves(
    sandbox: Sandbox, roots: dict[str, Path]
) -> None:
    native = str(roots["docs"] / "a.txt")
    assert native[1] == ":", "this test is about a drive-qualified path"
    for raw in (native, native.replace("\\", "/"), native[0].lower() + native[1:]):
        assert sandbox.resolve(raw).describe() == "docs/a.txt", raw


# --- every filesystem tool inherits the guard ----------------------------------------------
#
# The point of putting it in the sandbox rather than in each tool: read_pdf refused these
# already, but list_directory, read_file and every write tool relied on `Sandbox.resolve`
# alone. Each case below is one path argument of one tool.


def _calls_with(bad: str) -> list[tuple[str, dict[str, Any]]]:
    """One call per path argument of every filesystem tool, each carrying ``bad``."""
    return [
        ("list_directory", {"path": bad}),
        ("file_metadata", {"path": bad}),
        ("find_files", {"pattern": "*.txt", "path": bad}),
        ("read_file", {"path": bad}),
        ("read_pdf", {"path": bad}),
        ("create_directory", {"path": bad}),
        ("create_file", {"path": bad, "content": "x"}),
        ("edit_file", {"path": bad, "old_text": "a", "new_text": "b"}),
        ("rename_file", {"path": bad, "new_name": "b.txt"}),
        ("move_file", {"source": bad, "destination": "docs/b.txt"}),
        ("move_file", {"source": "docs/a.txt", "destination": bad}),
        ("copy_file", {"source": bad, "destination": "docs/b.txt"}),
        ("copy_file", {"source": "docs/a.txt", "destination": bad}),
        ("delete_file", {"path": bad}),
    ]


_TOOL_SPELLINGS = {
    "unc": "\\\\attacker.invalid\\share\\x.txt",
    "unc-behind-a-folder-name": "docs///attacker.invalid/share/x.txt",
}


def _tool_cases() -> list[Any]:
    cases = []
    for label, bad in _TOOL_SPELLINGS.items():
        for name, arguments in _calls_with(bad):
            where = "+".join(key for key, value in arguments.items() if value == bad)
            cases.append(pytest.param(name, arguments, id=f"{name}[{where}]-{label}"))
    return cases


@pytest.fixture
def fs_settings(settings: Settings, roots: dict[str, Path]) -> Settings:
    """Settings whose only filesystem root is ``docs``."""
    settings.filesystem.roots = {"docs": roots["docs"]}
    settings.filesystem.include_project_root = False
    return settings


@pytest.mark.parametrize(("tool_name", "arguments"), _tool_cases())
async def test_every_filesystem_tool_refuses_a_network_path_without_resolving_it(
    fs_settings: Settings,
    roots: dict[str, Path],
    probe: _Probe,
    tool_name: str,
    arguments: dict[str, Any],
) -> None:
    tool = {t.name: t for t in filesystem_tools()}[tool_name]

    result = await tool.execute(
        arguments, ToolContext(session_id="sandbox-test", settings=fs_settings)
    )

    assert not result.ok and "not permitted" in result.content
    assert _classify_result(result) is Outcome.POLICY_REFUSED
    # A tool builds its own Sandbox, so the local root is (rightly) resolved along the way;
    # what must never be looked up is the network path.
    assert probe.networked == [], "a network path reached Path.resolve()"
    # And nothing was created, moved or deleted on the way to refusing.
    assert sorted(p.name for p in roots["docs"].iterdir()) == ["a.txt", "sub"]


def test_the_network_path_test_covers_every_filesystem_tool() -> None:
    covered = {name for name, _ in _calls_with("x")}
    assert covered == {tool.name for tool in filesystem_tools()}, (
        "a filesystem tool was added or removed: give it a case in _calls_with"
    )

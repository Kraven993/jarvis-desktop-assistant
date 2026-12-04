"""The coordinator's search for a local copy of a Classroom attachment.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_local_copies.py -q

`_local_copies` is what lets an assignment task be *told* that the PDF Classroom attaches, and
JARVIS cannot open, is already sitting in the user's Documents. These pin what it may and may not
offer: exact attachment names only, inside the sandbox only, bounded, and without writing or
opening anything.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

import jarvis.core.assignments.coordinator as coordinator_module
from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import _local_copies
from jarvis.google.classroom.models import CourseWork, Material

ATTACHED = "AI Unit 5.pdf"
DECOYS = ("UNIT V CS.pdf", "CD Unit 2.pdf", "CD Unit 3.pdf", "Unit 2 - Swing.pdf")


def _work(*titles: str | None) -> CourseWork:
    return CourseWork(
        course_id="c1",
        coursework_id="w2",
        title="ASSIGNMENT 2",
        materials=tuple(
            Material(kind="drive_file", title=t, drive_file_id=f"d-{i}")
            for i, t in enumerate(titles)
        ),
    )


def _put(path: Path, data: bytes = b"%PDF-1.4\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _roots(settings: Settings, tmp_path: Path, *labels: str) -> dict[str, Path]:
    roots = {label: tmp_path / label.capitalize() for label in labels}
    for root in roots.values():
        root.mkdir(exist_ok=True)
    settings.filesystem.roots = roots
    settings.filesystem.include_project_root = False
    return roots


def _state(root: Path) -> dict[str, tuple[str, int]]:
    """Every file and folder under ``root``: content hash (files) and modification time."""
    out: dict[str, tuple[str, int]] = {}
    for p in sorted(root.rglob("*")):
        digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "dir"
        out[p.relative_to(root).as_posix()] = (digest, p.stat().st_mtime_ns)
    return out


def test_only_the_exactly_named_file_is_offered_among_its_near_namesakes(
    settings: Settings, tmp_path: Path
) -> None:
    roots = _roots(settings, tmp_path, "documents")
    for name in (*DECOYS, ATTACHED):
        _put(roots["documents"] / name)

    assert _local_copies(settings, _work(ATTACHED)) == [f"documents/{ATTACHED}"]


def test_copies_in_subfolders_and_other_roots_are_found_in_a_stable_order(
    settings: Settings, tmp_path: Path
) -> None:
    roots = _roots(settings, tmp_path, "documents", "downloads")
    _put(roots["downloads"] / ATTACHED)
    _put(roots["documents"] / "College" / "Sem 5" / "ai unit 5.PDF")
    _put(roots["documents"] / ATTACHED)

    assert _local_copies(settings, _work(ATTACHED)) == [
        f"documents/{ATTACHED}",
        "documents/College/Sem 5/ai unit 5.PDF",
        f"downloads/{ATTACHED}",
    ]


def test_no_attachment_means_no_walk_at_all(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _roots(settings, tmp_path, "documents")
    _put(roots["documents"] / ATTACHED)

    def no_walk(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the sandbox was walked with nothing to look for")

    monkeypatch.setattr(os, "walk", no_walk)
    assert _local_copies(settings, _work()) == []
    assert _local_copies(settings, _work(None, "", "  ")) == []
    assert _local_copies(None, _work(ATTACHED)) == []


def test_excluded_folders_are_not_entered(settings: Settings, tmp_path: Path) -> None:
    roots = _roots(settings, tmp_path, "documents")
    for folder in ("node_modules", ".git", "$RECYCLE.BIN", ".venv"):
        _put(roots["documents"] / folder / ATTACHED)

    assert _local_copies(settings, _work(ATTACHED)) == []


def test_a_denied_folder_inside_a_root_is_never_offered(
    settings: Settings, isolated_home: Path
) -> None:
    """The Google token directory is denied whatever the roots say; a file there is not listed."""
    settings.filesystem.roots = {"home": isolated_home}
    settings.filesystem.include_project_root = False
    _put(settings.paths.google_dir / ATTACHED)
    _put(isolated_home / "College" / ATTACHED)

    assert _local_copies(settings, _work(ATTACHED)) == [f"home/College/{ATTACHED}"]


def test_a_link_is_never_offered(settings: Settings, tmp_path: Path) -> None:
    roots = _roots(settings, tmp_path, "documents")
    outside = _put(tmp_path / "Elsewhere" / "real.pdf")
    link = roots["documents"] / ATTACHED
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a symbolic link here: {exc}")

    assert _local_copies(settings, _work(ATTACHED)) == []


@pytest.mark.skipif(os.name != "nt", reason="directory junctions are a Windows feature")
def test_a_folder_junction_leading_out_of_the_sandbox_is_never_offered(
    settings: Settings, tmp_path: Path
) -> None:
    """A junction needs no privilege to create, so unlike a symbolic link this always runs."""
    import _winapi

    roots = _roots(settings, tmp_path, "documents")
    outside = tmp_path / "Elsewhere"
    _put(outside / ATTACHED)
    _winapi.CreateJunction(str(outside), str(roots["documents"] / "linked"))  # type: ignore[attr-defined]

    assert _local_copies(settings, _work(ATTACHED)) == []


def test_the_project_root_is_not_walked(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _roots(settings, tmp_path, "documents")
    settings.filesystem.include_project_root = True
    walked: list[str] = []
    real_walk = os.walk

    def recording_walk(top: Any, *a: Any, **k: Any) -> Any:
        walked.append(str(top))
        return real_walk(top, *a, **k)

    monkeypatch.setattr(os, "walk", recording_walk)
    _local_copies(settings, _work(ATTACHED))
    assert walked == [str(roots["documents"])]


def test_the_scan_is_bounded_by_files_looked_at(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _roots(settings, tmp_path, "documents")
    for i in range(5):
        _put(roots["documents"] / f"a{i}.txt")
    _put(roots["documents"] / "b" / ATTACHED)  # a subfolder: walked after the root's files

    monkeypatch.setattr(coordinator_module, "_LOCAL_SCAN_CAP", 5)
    assert _local_copies(settings, _work(ATTACHED)) == []
    monkeypatch.setattr(coordinator_module, "_LOCAL_SCAN_CAP", 6)
    assert _local_copies(settings, _work(ATTACHED)) == [f"documents/b/{ATTACHED}"]


def test_at_most_four_copies_are_offered(settings: Settings, tmp_path: Path) -> None:
    roots = _roots(settings, tmp_path, "documents")
    for i in range(6):
        _put(roots["documents"] / f"copy{i}" / ATTACHED)

    found = _local_copies(settings, _work(ATTACHED))
    assert found == [f"documents/copy{i}/{ATTACHED}" for i in range(4)]


def test_it_lists_and_never_writes_or_opens(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _roots(settings, tmp_path, "documents", "downloads")
    for name in (*DECOYS, ATTACHED):
        _put(roots["documents"] / name, name.encode())
    _put(roots["downloads"] / "College" / ATTACHED, b"second")
    before = {label: _state(root) for label, root in roots.items()}

    opened: list[str] = []
    real_open = open

    def recording_open(file: Any, *a: Any, **k: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr("builtins.open", recording_open)
    found = _local_copies(settings, _work(ATTACHED))
    monkeypatch.undo()

    assert found == [f"documents/{ATTACHED}", f"downloads/College/{ATTACHED}"]
    assert not [p for p in opened if str(tmp_path) in p], opened
    assert {label: _state(root) for label, root in roots.items()} == before


def test_an_empty_sandbox_offers_nothing(settings: Settings) -> None:
    settings.filesystem.roots = {}
    settings.filesystem.include_project_root = False
    assert _local_copies(settings, _work(ATTACHED)) == []

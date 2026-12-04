"""Archived-course resolution and a local PDF named in the request.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_archived_and_named.py -q

Two live findings. Classroom archives a course at the end of its term, and its assignments then
leave the active board -- so "assignment 2 for CS4X01" matched nothing, though the user named the
course. And the target assignment had no attachment, so nothing linked it to the PDF the user has
locally. These pin the two narrow fixes: an archived course is searched only when nothing active
matched *and* the request names that course; a PDF is used only when the user names it, by its
full file name, and it is found through the same bounded, contained sandbox walk as before.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import AssignmentCoordinator, _named_local_pdfs
from jarvis.core.assignments.materials import discover_materials
from jarvis.core.assignments.models import Requirements
from jarvis.core.assignments.resolve import named_courses
from jarvis.google.classroom.errors import ClassroomError
from jarvis.google.classroom.models import (
    Assignment,
    AssignmentStatus,
    Course,
    CourseState,
    CourseWork,
    Due,
    Material,
)
from jarvis.google.classroom.service import AssignmentBoard
from tests.test_assignments_pending_resolution import ZONE, _ContinuationRecorder, _handle

GENAI = "CS4X01 - GenAI & LLM (III CSE COMMON)"


def _course(course_id: str, name: str, state: CourseState) -> Course:
    return Course(course_id=course_id, name=name, state=state)


def _item(course: Course, coursework_id: str, title: str) -> Assignment:
    return Assignment(
        course=course,
        coursework=CourseWork(
            course_id=course.course_id, coursework_id=coursework_id, title=title, due=Due()
        ),
        submission=None,
        status=AssignmentStatus.PENDING,
        due_local=None,
        days_until_due=None,
    )


class TermClassroom:
    """The live shape: the GenAI course (two sections) archived, others active. Read-only, and
    every read is recorded so a test can say exactly which courses' coursework was read."""

    timezone = ZONE

    def __init__(self, *, archive_fails: bool = False) -> None:
        self.archive_fails = archive_fails
        self.calls: list[tuple[Any, ...]] = []
        self.genai_a = _course("g1", GENAI, CourseState.ARCHIVED)
        self.genai_b = _course("g2", f"{GENAI} section B", CourseState.ARCHIVED)
        self.cn = _course("n1", "CS4205 - Computer Networks (III CSE COMMON)", CourseState.ARCHIVED)
        self.dbms = _course("d1", "CS4203 - DBMS (CSE G)", CourseState.ACTIVE)
        self.ml = _course("m1", "CS4301 - Machine Learning (III CSE COMMON)", CourseState.ACTIVE)
        # Active, unrelated -- and its title shares words with "... plan ... AI Unit 5.pdf".
        self.web = _course("x1", "CS4X02 - Web Technology", CourseState.ACTIVE)
        self.boards = {
            "g1": [
                _item(self.genai_a, "w1", "Assignment 1"),
                _item(self.genai_a, "w2", "ASSIGNMENT 2"),
            ],
            "g2": [_item(self.genai_b, "w9", "Quiz notes")],
            "n1": [_item(self.cn, "w5", "Assignment 2")],
            "d1": [_item(self.dbms, "w3", "Assignment 2")],
            "m1": [_item(self.ml, "w4", "Regression lab")],
            "x1": [_item(self.web, "w7", "Unit 5 AI lab plan")],
        }

    def _active(self) -> list[Course]:
        return [self.dbms, self.ml, self.web]

    def empty_active_boards(self) -> None:
        for course in self._active():
            self.boards[course.course_id] = []

    async def list_courses(self, *, active_only: bool = True) -> Any:
        self.calls.append(("list_courses", active_only))
        if self.archive_fails and not active_only:
            raise ClassroomError("Classroom is unavailable")
        every = [self.genai_a, self.genai_b, self.cn, *self._active()]
        return SimpleNamespace(courses=self._active() if active_only else every, truncated=False)

    async def assignment_board(self, *, course_id: str | None = None) -> AssignmentBoard:
        self.calls.append(("assignment_board", course_id))
        if course_id is None:
            items = [a for c in self._active() for a in self.boards[c.course_id]]
        else:
            items = list(self.boards[course_id])
        return AssignmentBoard(assignments=items, courses_checked=1)

    @property
    def archived_boards_read(self) -> list[str]:
        return [c[1] for c in self.calls if c[0] == "assignment_board" and c[1] is not None]


def _coordinator(classroom: TermClassroom) -> tuple[AssignmentCoordinator, _ContinuationRecorder]:
    coordinator = AssignmentCoordinator(classroom, llm=object())  # type: ignore[arg-type]
    recorder = _ContinuationRecorder()
    coordinator._continue_from_match = recorder  # type: ignore[method-assign]
    return coordinator, recorder


# --- which courses a request names ----------------------------------------------------------


LABELS = {
    "g1": GENAI,
    "g2": f"{GENAI} section B",
    "n1": "CS4205 - Computer Networks (III CSE COMMON)",
}


def test_a_request_naming_the_course_names_it_and_its_other_section() -> None:
    assert named_courses("work on assignment 2 for GenAI and LLM", LABELS) == ["g1", "g2"]
    assert named_courses("prepare the CS4X01 genai assignment", LABELS) == ["g1", "g2"]


@pytest.mark.parametrize(
    "reference",
    [
        "work on assignment 2",  # names no course at all
        "prepare my CSE assignment",  # one generic word every course shares
        "finish the GenAI one",  # one word of the name is not naming the course
        "",
    ],
)
def test_a_request_that_does_not_name_a_course_names_none(reference: str) -> None:
    assert named_courses(reference, LABELS) == []


def test_a_much_better_named_course_crowds_out_a_weaker_one() -> None:
    labels = {"g1": GENAI, "x": "CS4X01 lab archive"}
    assert named_courses("CS4X01 GenAI LLM assignment 2", labels) == ["g1"]


# --- the coordinator: archived courses only when named, only when nothing active matched ----


async def test_an_assignment_in_a_named_archived_course_is_found_via_the_usual_follow_up() -> None:
    classroom = TermClassroom()
    coordinator, recorder = _coordinator(classroom)

    first = await _handle(coordinator, "execute the plan for my GenAI and LLM assignment")
    # Every assignment in the two named sections ties on the course name, as live.
    assert "Which did you mean?" in first.message
    pending = coordinator._pending_resolution
    assert pending is not None
    assert {c.ref.source_id for c in pending.candidates} == {"w1", "w2", "w9"}
    assert pending.request == "execute the plan for my GenAI and LLM assignment"

    await _handle(coordinator, "assignment 2")
    ((match, wants_plan),) = recorder.calls
    assert (match.ref.course_id, match.ref.source_id, wants_plan) == ("g1", "w2", True)
    # Only the two GenAI sections' coursework was read -- not the other archived course.
    assert sorted(classroom.archived_boards_read) == ["g1", "g2"]


async def test_a_request_naming_no_course_reads_no_archived_coursework_and_says_so() -> None:
    classroom = TermClassroom()
    coordinator, recorder = _coordinator(classroom)

    outcome = await _handle(coordinator, "work on my transformer explanation assignment")
    assert "could not work out which assignment you meant" in outcome.message
    assert recorder.calls == [] and classroom.archived_boards_read == []


async def test_an_active_match_never_looks_at_archived_courses_at_all() -> None:
    classroom = TermClassroom()
    coordinator, recorder = _coordinator(classroom)

    await _handle(coordinator, "work on my machine learning regression lab")
    ((match, _),) = recorder.calls
    assert match.ref.course_id == "m1"
    assert ("list_courses", False) not in classroom.calls
    assert classroom.archived_boards_read == []


async def test_an_active_ambiguity_is_asked_as_before_without_looking_further() -> None:
    classroom = TermClassroom()
    classroom.boards["m1"].append(_item(classroom.ml, "w6", "Regression notes"))
    coordinator, _ = _coordinator(classroom)

    outcome = await _handle(coordinator, "work on my machine learning regression assignment")
    assert "Which did you mean?" in outcome.message
    assert ("list_courses", False) not in classroom.calls


async def test_a_named_archived_course_never_outranks_an_active_course_with_a_match() -> None:
    """The DBMS "Assignment 2" is active; asking for it never reaches the archived networks one."""
    classroom = TermClassroom()
    coordinator, recorder = _coordinator(classroom)

    await _handle(coordinator, "work on assignment 2 for CS4203 DBMS")
    ((match, _),) = recorder.calls
    assert match.ref.course_id == "d1" and classroom.archived_boards_read == []


async def test_a_failed_archived_look_up_falls_back_to_the_old_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    coordinator, recorder = _coordinator(TermClassroom(archive_fails=True))

    outcome = await _handle(coordinator, "execute the plan for my GenAI and LLM assignment 2")
    assert "could not work out which assignment you meant" in outcome.message
    assert recorder.calls == []


async def test_an_empty_active_board_still_finds_a_named_archived_course() -> None:
    classroom = TermClassroom()
    classroom.empty_active_boards()
    coordinator, recorder = _coordinator(classroom)

    await _handle(coordinator, "execute the plan for my GenAI and LLM assignment 2")
    ((match, _),) = recorder.calls  # found in the archived course, settled by its number
    assert (match.ref.course_id, match.ref.source_id) == ("g1", "w2")


async def test_an_empty_active_board_and_no_named_course_keeps_the_old_message() -> None:
    classroom = TermClassroom()
    classroom.empty_active_boards()
    coordinator, _ = _coordinator(classroom)

    outcome = await _handle(coordinator, "work on my assignment")
    assert "could not see any assignments in your active classes" in outcome.message
    assert classroom.archived_boards_read == []


# --- a local PDF the user named ------------------------------------------------------------


NEAR = ("UNIT V CS.pdf", "CD Unit 2.pdf", "Unit 2 - Swing.pdf", "Unit 5.pdf")


def _sandbox(settings: Settings, tmp_path: Path) -> Path:
    documents = tmp_path / "Documents"
    (documents / "College").mkdir(parents=True)
    settings.filesystem.roots = {"documents": documents}
    settings.filesystem.include_project_root = False
    (documents / "College" / "AI Unit 5.pdf").write_bytes(b"%PDF-1.4\n")
    for name in NEAR:
        (documents / name).write_bytes(b"%PDF-1.4\n")
    (documents / "notes.docx").write_bytes(b"x")
    return documents


@pytest.mark.parametrize(
    "request_text",
    [
        "execute the plan for assignment 2 using AI Unit 5.pdf",
        "use 'ai unit 5.PDF' for my GenAI assignment",
        "work on assignment 2, the notes are in AI  Unit   5.pdf.",
    ],
    ids=["plain", "quoted-and-cased", "spacing-and-full-stop"],
)
def test_the_pdf_named_in_the_request_is_found_and_only_that_one(
    settings: Settings, tmp_path: Path, request_text: str
) -> None:
    _sandbox(settings, tmp_path)
    assert _named_local_pdfs(settings, request_text) == ["documents/College/AI Unit 5.pdf"]


@pytest.mark.parametrize(
    "request_text",
    [
        "execute the plan for assignment 2 using AI Unit 5",  # no extension: not a file name
        "execute the plan for assignment 2 using the unit 5 notes",
        "use AI Unit 5.pdfs",  # runs on after the extension
        "use notes.docx",  # named, but not a PDF
        "use Missing File.pdf",  # not in the sandbox
    ],
)
def test_anything_short_of_a_full_pdf_name_selects_nothing(
    settings: Settings, tmp_path: Path, request_text: str
) -> None:
    _sandbox(settings, tmp_path)
    assert _named_local_pdfs(settings, request_text) == []


def test_a_name_inside_a_longer_named_name_is_not_meant(settings: Settings, tmp_path: Path) -> None:
    """ "Unit 5.pdf" sits inside "AI Unit 5.pdf"; naming the longer never selects the shorter --
    but naming the shorter on its own, with a different word before it, does."""
    _sandbox(settings, tmp_path)
    assert _named_local_pdfs(settings, "use AI Unit 5.pdf") == ["documents/College/AI Unit 5.pdf"]
    assert _named_local_pdfs(settings, "use XAI Unit 5.pdf") == ["documents/Unit 5.pdf"]


def test_two_named_pdfs_are_both_used(settings: Settings, tmp_path: Path) -> None:
    _sandbox(settings, tmp_path)
    found = _named_local_pdfs(settings, "use AI Unit 5.pdf and CD Unit 2.pdf")
    assert sorted(found) == ["documents/CD Unit 2.pdf", "documents/College/AI Unit 5.pdf"]


def test_a_request_without_a_pdf_name_walks_nothing(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sandbox(settings, tmp_path)

    def no_walk(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the sandbox was walked for a request that names no PDF")

    monkeypatch.setattr(os, "walk", no_walk)
    assert _named_local_pdfs(settings, "execute the plan for my GenAI assignment") == []
    assert _named_local_pdfs(None, "use AI Unit 5.pdf") == []


def test_a_named_pdf_in_a_denied_folder_is_never_offered(
    settings: Settings, isolated_home: Path
) -> None:
    settings.filesystem.roots = {"home": isolated_home}
    settings.filesystem.include_project_root = False
    settings.paths.google_dir.mkdir(parents=True, exist_ok=True)
    (settings.paths.google_dir / "AI Unit 5.pdf").write_bytes(b"%PDF-1.4\n")
    assert _named_local_pdfs(settings, "use AI Unit 5.pdf") == []


def test_a_named_file_is_readable_and_listed_once(settings: Settings) -> None:
    work = CourseWork(
        course_id="g1",
        coursework_id="w2",
        title="ASSIGNMENT 2",
        materials=(Material(kind="drive_file", title="AI Unit 5.pdf", drive_file_id="d"),),
    )
    path = "documents/College/AI Unit 5.pdf"
    found = discover_materials(
        work,
        course_name=GENAI,
        requirements=Requirements(objective="Explain transformers"),
        local_paths=[path],
        named_paths=[path, "documents/CD Unit 2.pdf"],
    )
    local = [(m.location, m.note) for m in found if m.kind == "local_file"]
    assert local == [
        (path, "same name as a Classroom attachment"),
        ("documents/CD Unit 2.pdf", "named in your request"),
    ]
    assert all(m.accessible for m in found if m.kind == "local_file")


# --- the live request: a file name in it must not decide the assignment ----------------------
#
# Live finding (2026-11-08): this exact request matched five *active* assignments -- the words of
# the file name and of "execute the plan ... using" overlap ordinary assignment titles -- so the
# archived course it names was never looked at, and the follow-up reply could not settle it.

EXACT = "execute the plan for my CS4X01 GenAI and LLM assignment 2 using AI Unit 5.pdf"


class _RequestRecorder:
    """Stands in for `_continue_from_match`, keeping the match and the request passed on."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, bool, str]] = []

    async def __call__(self, match: Any, wants_plan: bool, *_a: Any, request: str = "") -> Any:
        self.calls.append((match, wants_plan, request))
        return SimpleNamespace(message="continuing", task=None)


def _in_sandbox(settings: Settings, tmp_path: Path) -> tuple[AssignmentCoordinator, Any, Any]:
    _sandbox(settings, tmp_path)
    classroom = TermClassroom()
    coordinator = AssignmentCoordinator(classroom, llm=object())  # type: ignore[arg-type]
    recorder = _RequestRecorder()
    coordinator._continue_from_match = recorder  # type: ignore[method-assign]
    return coordinator, classroom, recorder


async def _say(coordinator: AssignmentCoordinator, settings: Settings, text: str) -> Any:
    from jarvis.tools.base import ToolContext

    context = ToolContext(session_id="s1", settings=settings)
    return await coordinator.handle(text, "s1", context, None, task_service=object())


async def test_the_exact_live_request_resolves_the_archived_assignment_not_an_active_one(
    settings: Settings, tmp_path: Path
) -> None:
    coordinator, classroom, recorder = _in_sandbox(settings, tmp_path)

    # One turn: the archived GenAI sections are the only contenders -- the active "Unit 5 AI lab
    # plan" never is, however many of the request's words it shares -- and the request's own
    # "assignment 2" settles which of them, so nobody is asked.
    first = await _say(coordinator, settings, EXACT)
    assert coordinator._pending_resolution is None, first.message
    ((match, wants_plan, request),) = recorder.calls
    assert (match.ref.course_id, match.ref.source_id, wants_plan) == ("g1", "w2", True)
    assert sorted(classroom.archived_boards_read) == ["g1", "g2"]
    # The original words, file name included, are what is passed on, and the PDF is found.
    assert request == EXACT
    assert _named_local_pdfs(settings, request) == ["documents/College/AI Unit 5.pdf"]


async def test_a_reply_that_names_the_file_before_the_number_still_settles_it(
    settings: Settings, tmp_path: Path
) -> None:
    coordinator, _, recorder = _in_sandbox(settings, tmp_path)

    await _say(coordinator, settings, "execute the plan for my CS4X01 GenAI and LLM assignment")
    await _say(coordinator, settings, "use AI Unit 5.pdf for assignment 2")
    ((match, _, request),) = recorder.calls
    assert (match.ref.course_id, match.ref.source_id) == ("g1", "w2")
    assert _named_local_pdfs(settings, request) == ["documents/College/AI Unit 5.pdf"]


async def test_another_named_archived_course_is_the_only_one_read(
    settings: Settings, tmp_path: Path
) -> None:
    coordinator, classroom, recorder = _in_sandbox(settings, tmp_path)

    await _say(
        coordinator, settings, "execute the plan for my CS4205 Computer Networks assignment 2"
    )
    ((match, _, _),) = recorder.calls
    assert (match.ref.course_id, match.ref.source_id) == ("n1", "w5")
    assert classroom.archived_boards_read == ["n1"]


async def test_a_request_naming_an_active_course_never_reads_the_archived_list(
    settings: Settings, tmp_path: Path
) -> None:
    coordinator, classroom, recorder = _in_sandbox(settings, tmp_path)

    await _say(
        coordinator, settings, "work on my CS4X02 web technology lab plan using AI Unit 5.pdf"
    )
    ((match, _, request),) = recorder.calls
    assert (match.ref.course_id, match.ref.source_id) == ("x1", "w7")
    assert ("list_courses", False) not in classroom.calls
    assert "AI Unit 5.pdf" in request


async def test_a_course_less_request_reads_archived_names_but_no_archived_coursework(
    settings: Settings, tmp_path: Path
) -> None:
    coordinator, classroom, recorder = _in_sandbox(settings, tmp_path)

    await _say(coordinator, settings, "work on the unit 5 ai lab plan")
    ((match, _, _),) = recorder.calls
    assert (match.ref.course_id, match.ref.source_id) == ("x1", "w7")
    assert ("list_courses", False) in classroom.calls  # names only
    assert classroom.archived_boards_read == []


def test_only_a_selected_file_name_is_cut_from_the_matching_text(
    settings: Settings, tmp_path: Path
) -> None:
    from jarvis.core.assignments.coordinator import _without_named_files

    _sandbox(settings, tmp_path)
    assert _without_named_files(settings, EXACT) == (
        "execute the plan for my cs4x01 genai and llm assignment 2 using"
    )
    # Course code and assignment number survive; text with no selected file is untouched.
    for text in ("assignment 2 for CS4X01", "use Missing Notes.pdf for assignment 2"):
        assert _without_named_files(settings, text) == text
    assert _without_named_files(None, EXACT) == EXACT

"""Exactly which Google Classroom access JARVIS asks for.

Three scopes, all read-only, all confirmed against Google's current Classroom
authorization guide:

======================================================  ==========================
``classroom.courses.readonly``                          ``courses.list``
``classroom.coursework.me.readonly``                    ``courseWork.list`` / ``.get``
``classroom.student-submissions.me.readonly``           ``studentSubmissions.list``
======================================================  ==========================

Every one is the ``.me`` or ``.readonly`` variant. There is no teacher scope, no
admin scope, no write scope, and nothing from Gmail, Calendar or Drive. That is not a
convention to be polite about -- :func:`assert_read_only` enforces it at import time,
so a future edit that pastes in a write scope fails the test suite rather than quietly
asking a user to consent to more than they meant to.

These are handed to :class:`~jarvis.google.service.GoogleAuthService`, which is
scope-agnostic by design. Phase 3A holds identity scopes only; adding Classroom is an
*upgrade* the user consents to explicitly, not a broadening that happens behind them.
"""

from __future__ import annotations

_PREFIX = "https://www.googleapis.com/auth/"

#: Read the list of courses the signed-in user is enrolled in.
COURSES_READONLY = f"{_PREFIX}classroom.courses.readonly"

#: Read the coursework assigned to the signed-in user.
COURSEWORK_ME_READONLY = f"{_PREFIX}classroom.coursework.me.readonly"

#: Read the signed-in user's *own* submissions. The narrowest submission scope there
#: is; the teacher equivalent (``classroom.coursework.students.readonly``) would let
#: JARVIS read other students' work and is deliberately not requested.
SUBMISSIONS_ME_READONLY = f"{_PREFIX}classroom.student-submissions.me.readonly"

#: The complete set. Passed to ``credentials_for`` / ``authenticate``.
CLASSROOM_READONLY_SCOPES: tuple[str, ...] = (
    COURSES_READONLY,
    COURSEWORK_ME_READONLY,
    SUBMISSIONS_ME_READONLY,
)

#: Substrings that mark a scope as more than read-only, or as another product. A
#: Classroom scope that is not ``.readonly`` is a write scope: Google names the
#: mutating variants by dropping the suffix (``classroom.courses`` grants writes).
_FORBIDDEN_MARKERS = (
    "gmail",
    "calendar",
    "drive",
    "contacts",
    "spreadsheets",
    "documents",
    "classroom.rosters",
    "classroom.profile",
    "coursework.students",
    "student-submissions.students",
    "classroom.guardianlinks",
)


def assert_read_only(scopes: tuple[str, ...] = CLASSROOM_READONLY_SCOPES) -> None:
    """Raise unless every scope is a read-only Classroom scope.

    Called at import and asserted by the test suite. The point is that adding a write
    scope has to be a deliberate act against a failing test, not a one-line edit
    somebody makes on the way to fixing something else.
    """
    for scope in scopes:
        if not scope.startswith(f"{_PREFIX}classroom."):
            raise ValueError(f"{scope!r} is not a Google Classroom scope")
        if not scope.endswith(".readonly"):
            raise ValueError(
                f"{scope!r} is not read-only. Phase 3B may not request write access."
            )
        lowered = scope.lower()
        for marker in _FORBIDDEN_MARKERS:
            if marker in lowered:
                raise ValueError(
                    f"{scope!r} reaches beyond the signed-in student's own read-only "
                    f"Classroom data ({marker!r})."
                )


assert_read_only()

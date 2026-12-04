"""Google Classroom, read-only.

Phase 3B. JARVIS can answer "what classes do I have?", "what's due this week?" and
"have I turned in the physics assignment?" -- and can do nothing else. There is no
method here that creates, edits, deletes, grades, returns, turns in or reclaims
anything, no write scope is requested, and :mod:`.api` declares a five-method
read-only protocol so adding one would be a deliberate act against a failing test.

Layering:

    GoogleAuthService (Phase 3A)   credentials, scopes, refresh
            |
            v
    ClassroomApi                   the only place googleapiclient exists
            |
            v
    ClassroomService               typed operations + deterministic correlation
            |
            v
    classroom_* tools              what the model can call
"""

from __future__ import annotations

from jarvis.google.classroom.errors import (
    ClassroomApiDisabled,
    ClassroomAuthorizationRequired,
    ClassroomError,
    ClassroomPermissionDenied,
    ClassroomRateLimited,
    ClassroomTransientError,
    ClassroomUnavailable,
)
from jarvis.google.classroom.models import (
    Assignment,
    AssignmentStatus,
    Course,
    CourseWork,
    Due,
    DueKind,
    Material,
    Submission,
    SubmissionState,
)
from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES, assert_read_only
from jarvis.google.classroom.service import (
    AssignmentBoard,
    ClassroomService,
    build_classroom_service,
    classroom_client_available,
)

__all__ = [
    "CLASSROOM_READONLY_SCOPES",
    "Assignment",
    "AssignmentBoard",
    "AssignmentStatus",
    "ClassroomApiDisabled",
    "ClassroomAuthorizationRequired",
    "ClassroomError",
    "ClassroomPermissionDenied",
    "ClassroomRateLimited",
    "ClassroomService",
    "ClassroomTransientError",
    "ClassroomUnavailable",
    "Course",
    "CourseWork",
    "Due",
    "DueKind",
    "Material",
    "Submission",
    "SubmissionState",
    "assert_read_only",
    "build_classroom_service",
    "classroom_client_available",
]

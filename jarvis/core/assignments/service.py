"""Composing the assignment layer over the services JARVIS already has.

There is no new agent here. :class:`AssignmentService` is a thin set of operations that
stitch together the Classroom service (retrieval, deterministic status), a single model
call for understanding, deterministic material discovery, and -- for "work on it" -- the
existing Phase 6B/6C :class:`~jarvis.core.tasks.service.TaskService`.

Every method that does I/O takes the fetched data as an argument, so the whole class is
testable with synthetic assignments and no network. The tool layer does the actual
Classroom/Drive/sandbox calls, exactly as the existing thin tools do.
"""

from __future__ import annotations

import logging
from datetime import datetime, tzinfo

from jarvis.core.assignments.context import AssignmentContext
from jarvis.core.assignments.materials import discover_materials, missing_materials
from jarvis.core.assignments.models import (
    AssignmentRef,
    AssignmentSummary,
    Requirements,
    WorkStatus,
)
from jarvis.core.assignments.resolve import Resolution, resolve
from jarvis.core.assignments.understand import understand
from jarvis.google.classroom.models import Course, CourseWork
from jarvis.google.classroom.service import AssignmentBoard
from jarvis.google.drive.models import DriveFile
from jarvis.memory.types import RememberedContext
from jarvis.providers.llm.protocol import LLMProvider

log = logging.getLogger("jarvis.assignments.service")


class AssignmentService:
    """Assignment-domain operations over the existing JARVIS services."""

    def summaries(self, board: AssignmentBoard) -> list[AssignmentSummary]:
        """A whole board as domain summaries, in the order Classroom already sorted it."""
        return [AssignmentSummary.from_classroom(a) for a in board.assignments]

    def pending(self, board: AssignmentBoard) -> list[AssignmentSummary]:
        """Just the outstanding ones. Classroom already decided which those are."""
        return [
            AssignmentSummary.from_classroom(a)
            for a in board.assignments
            if WorkStatus.from_classroom(a.status).is_outstanding
        ]

    def resolve(
        self,
        reference: str,
        summaries: list[AssignmentSummary],
        *,
        now: datetime,
        zone: tzinfo,
    ) -> Resolution:
        """Match a natural reference to one assignment. Deterministic; no model call."""
        return resolve(reference, summaries, now=now, zone=zone)

    async def understand(
        self, coursework: CourseWork, llm: LLMProvider, *, timeout_s: float = 60.0
    ) -> Requirements:
        """One model call: the brief -> structured requirements. The brief is untrusted."""
        return await understand(
            coursework.title, coursework.description, llm, timeout_s=timeout_s
        )

    def build_context(
        self,
        course: Course,
        coursework: CourseWork,
        requirements: Requirements,
        *,
        zone: tzinfo,
        drive_files: list[DriveFile] | None = None,
        local_paths: list[str] | None = None,
        named_paths: list[str] | None = None,
        preferences: list[RememberedContext] | None = None,
        work_dir: str = "",
    ) -> AssignmentContext:
        """Assemble the provider-independent context. Pure."""
        materials = discover_materials(
            coursework,
            course_name=course.label(),
            requirements=requirements,
            drive_files=drive_files,
            local_paths=local_paths,
            named_paths=named_paths,
        )
        gaps = missing_materials(requirements, materials)
        return AssignmentContext(
            ref=AssignmentRef(
                source="classroom",
                source_id=coursework.coursework_id,
                course_id=course.course_id,
                title=coursework.title,
                course_name=course.label(),
                url=coursework.alternate_link,
            ),
            requirements=requirements,
            materials=materials,
            material_gaps=gaps,
            deadline=coursework.due.describe(zone),
            local_files=[m.location for m in materials if m.accessible and m.kind == "local_file"],
            work_dir=work_dir,
            preferences=list(preferences or []),
        )

    # There was a `prepare()` here once. It started a task from an assignment context
    # without passing the context's contract, so anything that had called it would have
    # got a read-only task in place of the scoped one -- a quieter answer than a
    # refusal, and the sort of divergence that only stays harmless while nothing calls
    # it. Nothing did. `AssignmentWorkbench.prepare` is the live path and it passes
    # `context.contract(settings)`; that is the only way an assignment starts a task.


__all__ = ["AssignmentService"]

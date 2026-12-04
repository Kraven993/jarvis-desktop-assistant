"""Assignment intelligence: read, analyze, prepare -- never submit.

A domain capability layered on the JARVIS agent runtime, not a separate agent. It
composes the existing pieces:

* **Classroom service** answers "what is pending?" and "which assignment is this?"
  deterministically -- correlation, status, timezone-correct deadlines were all done in
  Phase 3B and are not repeated here.
* **One model call** (:func:`~jarvis.core.assignments.understand.understand`) turns an
  assignment brief into a structured :class:`~jarvis.core.assignments.models.Requirements`.
  The brief is untrusted content: the call carries no tools, has no loop, and the output
  type has no field that can name an action.
* **Deterministic material discovery** matches Classroom attachments, Drive metadata and
  local sandbox files by name -- honest about which JARVIS can actually read (Drive is
  metadata-only, per Phase 3D).
* **The Phase 6B/6C task machinery** does the actual work: a normal ``Task`` seeded with
  the assignment context, planned and run through the same executor, recovery and
  verification as any other multi-step request.

The workflow ends at human review. There is no submission, no Gmail send, no Drive
write, and no capability to add one.
"""

from __future__ import annotations

from jarvis.core.assignments.context import ASSIGNMENT_CONSTRAINTS, AssignmentContext
from jarvis.core.assignments.coordinator import (
    AssignmentCoordinator,
    CoordinatorOutcome,
    ReviewReply,
    SubmitReply,
    classify_review_reply,
    classify_submit_reply,
    wants_preparation,
)
from jarvis.core.assignments.materials import discover_materials, missing_materials
from jarvis.core.assignments.models import (
    AssignmentRef,
    AssignmentSummary,
    MaterialRef,
    PreparationOutcome,
    RequirementCheck,
    Requirements,
    RequirementStatus,
    WorkProduct,
    WorkStatus,
)
from jarvis.core.assignments.resolve import Resolution, resolve
from jarvis.core.assignments.review import (
    Review,
    ReviewDecision,
    ReviewInvalid,
    ReviewSnapshot,
    ReviewStale,
    ReviewStatus,
    render_review,
)
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.assignments.service import AssignmentService
from jarvis.core.assignments.submission import (
    StagingState,
    SubmissionArtifact,
    SubmissionConfirmation,
    SubmissionDestination,
    SubmissionIntent,
    SubmissionInvalid,
    SubmissionPreflight,
    SubmissionResult,
    SubmissionStale,
    SubmissionState,
    SubmissionVerification,
)
from jarvis.core.assignments.submission_service import SubmissionService
from jarvis.core.assignments.submission_store import SubmissionStore
from jarvis.core.assignments.understand import understand
from jarvis.core.assignments.verify import check_requirement, overall_outcome, verify_all
from jarvis.core.assignments.workbench import (
    AssignmentWorkbench,
    PreparationState,
    RequirementWork,
    WorkSession,
)

__all__ = [
    "ASSIGNMENT_CONSTRAINTS",
    "AssignmentContext",
    "AssignmentCoordinator",
    "AssignmentRef",
    "AssignmentService",
    "AssignmentSummary",
    "AssignmentWorkbench",
    "CoordinatorOutcome",
    "MaterialRef",
    "PreparationOutcome",
    "PreparationState",
    "RequirementCheck",
    "RequirementStatus",
    "RequirementWork",
    "Requirements",
    "Resolution",
    "Review",
    "ReviewDecision",
    "ReviewInvalid",
    "ReviewReply",
    "ReviewService",
    "ReviewSnapshot",
    "ReviewStale",
    "ReviewStatus",
    "ReviewStore",
    "StagingState",
    "SubmissionArtifact",
    "SubmissionConfirmation",
    "SubmissionDestination",
    "SubmissionIntent",
    "SubmissionInvalid",
    "SubmissionPreflight",
    "SubmissionResult",
    "SubmissionService",
    "SubmissionStale",
    "SubmissionState",
    "SubmissionStore",
    "SubmissionVerification",
    "SubmitReply",
    "WorkProduct",
    "WorkSession",
    "WorkStatus",
    "check_requirement",
    "classify_review_reply",
    "classify_submit_reply",
    "discover_materials",
    "missing_materials",
    "overall_outcome",
    "render_review",
    "resolve",
    "understand",
    "verify_all",
    "wants_preparation",
]

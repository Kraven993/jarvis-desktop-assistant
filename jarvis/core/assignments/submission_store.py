"""Persisting submission intents and the confirmations bound to them.

A confirmation has to survive a restart for the same reason a review does: the CLI
command that confirms runs in one process and the command that submits may run in
another, and an approval that cannot be reconstructed and re-checked is not an approval
you should honour.

Metadata and digests only. Artifacts are stored as
``{path, filename, kind, size_bytes, sha256, drive_file_id}`` -- never the bytes, never
a credential, never an OAuth token.

Without a database an in-process dict stands in, so a single-process flow still works.
A cross-process confirm-then-submit then finds nothing and refuses, which is the correct
outcome: a confirmation that cannot be verified must not authorise anything.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from jarvis.core.assignments.submission import (
    StagingState,
    SubmissionArtifact,
    SubmissionConfirmation,
    SubmissionDestination,
    SubmissionIntent,
    SubmissionOperation,
    SubmissionState,
)
from jarvis.memory.store import MemoryStore

log = logging.getLogger("jarvis.assignments.submission_store")


class SubmissionStore:
    """Reads and writes submission intents, confirmations and outcomes."""

    def __init__(self, store: MemoryStore | None) -> None:
        self._store = store
        self._intents: dict[str, tuple[SubmissionIntent, str, str, str, str]] = {}
        self._confirmations: dict[str, SubmissionConfirmation] = {}

    @property
    def persistent(self) -> bool:
        return self._store is not None

    # --- intents -------------------------------------------------------

    def save_intent(
        self,
        intent: SubmissionIntent,
        *,
        session_id: str = "",
        state: SubmissionState = SubmissionState.INTENT_BUILT,
        outcome: str = "",
        outcome_detail: str = "",
        resolved_at: float | None = None,
    ) -> None:
        if self._store is None:
            self._intents[intent.intent_id] = (
                intent, session_id, state.value, outcome, outcome_detail
            )
            return
        dest = intent.destination
        self._store.execute(
            """
            INSERT INTO submission_intents (
                intent_id, session_id, assignment_key, review_id, review_fingerprint,
                fingerprint, submission_provider, account_role, account_key, course_id,
                coursework_id, destination_id, course_name, coursework_title, operation,
                observed_state, due_local, would_be_late, artifacts, state, created_at,
                outcome, outcome_detail, resolved_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(intent_id) DO UPDATE SET
                state = excluded.state,
                outcome = excluded.outcome,
                outcome_detail = excluded.outcome_detail,
                resolved_at = excluded.resolved_at,
                artifacts = excluded.artifacts,
                fingerprint = excluded.fingerprint
            """,
            (
                intent.intent_id, session_id, intent.assignment_key, intent.review_id,
                intent.review_fingerprint, intent.fingerprint(), dest.provider,
                dest.account_role, dest.account_key, dest.course_id, dest.coursework_id,
                dest.destination_id, dest.course_name, dest.coursework_title,
                intent.operation.value, intent.observed_submission_state,
                intent.due_local, 1 if intent.would_be_late else 0,
                json.dumps([_artifact_to_dict(a) for a in intent.artifacts]),
                state.value, intent.created_at, outcome or None,
                outcome_detail or None, resolved_at,
            ),
        )

    def get_intent(self, intent_id: str) -> SubmissionIntent | None:
        if self._store is None:
            found = self._intents.get(intent_id)
            return found[0] if found else None
        rows = self._store.query(
            "SELECT * FROM submission_intents WHERE intent_id = ?", (intent_id,)
        )
        return _row_to_intent(rows[0]) if rows else None

    def intent_state(self, intent_id: str) -> SubmissionState | None:
        if self._store is None:
            found = self._intents.get(intent_id)
            return SubmissionState(found[2]) if found else None
        rows = self._store.query(
            "SELECT state FROM submission_intents WHERE intent_id = ?", (intent_id,)
        )
        return SubmissionState(rows[0]["state"]) if rows else None

    def latest_intent_for(self, assignment_key: str) -> SubmissionIntent | None:
        if self._store is None:
            matching = [
                stored for stored in self._intents.values()
                if stored[0].assignment_key == assignment_key
            ]
            if not matching:
                return None
            return max(matching, key=lambda s: s[0].created_at)[0]
        rows = self._store.query(
            "SELECT * FROM submission_intents WHERE assignment_key = ? "
            "ORDER BY created_at DESC LIMIT 1",
            (assignment_key,),
        )
        return _row_to_intent(rows[0]) if rows else None

    # --- confirmations -------------------------------------------------

    def save_confirmation(self, confirmation: SubmissionConfirmation) -> None:
        if self._store is None:
            self._confirmations[confirmation.confirmation_id] = confirmation
            return
        self._store.execute(
            """
            INSERT INTO submission_confirmations (
                confirmation_id, intent_id, intent_fingerprint, actor, created_at,
                expires_at, consumed, consumed_at
            ) VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(confirmation_id) DO UPDATE SET
                consumed = excluded.consumed,
                consumed_at = excluded.consumed_at
            """,
            (
                confirmation.confirmation_id, confirmation.intent_id,
                confirmation.intent_fingerprint, confirmation.actor,
                confirmation.created_at, confirmation.expires_at,
                1 if confirmation.consumed else 0, confirmation.consumed_at,
            ),
        )

    def get_confirmation(self, confirmation_id: str) -> SubmissionConfirmation | None:
        if self._store is None:
            return self._confirmations.get(confirmation_id)
        rows = self._store.query(
            "SELECT * FROM submission_confirmations WHERE confirmation_id = ?",
            (confirmation_id,),
        )
        return _row_to_confirmation(rows[0]) if rows else None

    def latest_confirmation_for(self, intent_id: str) -> SubmissionConfirmation | None:
        """The newest confirmation for an intent, spent or not.

        Spent ones are returned deliberately: "that confirmation has already been used"
        is a more useful refusal than "there is no confirmation", and hiding a consumed
        record would make a replay look like a first attempt.
        """
        if self._store is None:
            matching = [
                c for c in self._confirmations.values() if c.intent_id == intent_id
            ]
            return max(matching, key=lambda c: c.created_at, default=None)
        rows = self._store.query(
            "SELECT * FROM submission_confirmations WHERE intent_id = ? "
            "ORDER BY created_at DESC LIMIT 1",
            (intent_id,),
        )
        return _row_to_confirmation(rows[0]) if rows else None


# --- (de)serialisation ---------------------------------------------------


def _artifact_to_dict(artifact: SubmissionArtifact) -> dict[str, Any]:
    return {
        "path": artifact.path,
        "filename": artifact.filename,
        "kind": artifact.kind,
        "size_bytes": artifact.size_bytes,
        "sha256": artifact.sha256,
        "mime_type": artifact.mime_type,
        "drive_file_id": artifact.drive_file_id,
        "staging": artifact.staging.value,
    }


def _artifact_from_dict(data: dict[str, Any]) -> SubmissionArtifact:
    return SubmissionArtifact(
        path=str(data["path"]),
        filename=str(data.get("filename", "")),
        kind=str(data.get("kind", "other")),
        size_bytes=int(data.get("size_bytes", 0)),
        sha256=str(data.get("sha256", "")),
        mime_type=str(data.get("mime_type", "")),
        drive_file_id=str(data.get("drive_file_id", "")),
        staging=StagingState(data.get("staging", StagingState.NOT_STAGED.value)),
    )


def _row_to_intent(row: Any) -> SubmissionIntent:
    return SubmissionIntent(
        intent_id=row["intent_id"],
        assignment_key=row["assignment_key"],
        review_id=row["review_id"],
        review_fingerprint=row["review_fingerprint"],
        destination=SubmissionDestination(
            provider=row["submission_provider"],
            account_role=row["account_role"],
            account_key=row["account_key"],
            course_id=row["course_id"],
            coursework_id=row["coursework_id"],
            destination_id=row["destination_id"],
            course_name=row["course_name"] or "",
            coursework_title=row["coursework_title"] or "",
        ),
        artifacts=tuple(
            _artifact_from_dict(item) for item in json.loads(row["artifacts"])
        ),
        operation=SubmissionOperation(row["operation"]),
        observed_submission_state=row["observed_state"],
        due_local=row["due_local"] or "",
        would_be_late=bool(row["would_be_late"]),
        created_at=float(row["created_at"]),
    )


def _row_to_confirmation(row: Any) -> SubmissionConfirmation:
    return SubmissionConfirmation(
        confirmation_id=row["confirmation_id"],
        intent_id=row["intent_id"],
        intent_fingerprint=row["intent_fingerprint"],
        actor=row["actor"],
        created_at=float(row["created_at"]),
        expires_at=float(row["expires_at"]),
        consumed=bool(row["consumed"]),
        consumed_at=None if row["consumed_at"] is None else float(row["consumed_at"]),
    )


__all__ = ["SubmissionStore"]

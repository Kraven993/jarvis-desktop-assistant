"""Making a planned task durable, so a restart knows where it was.

A :class:`~jarvis.core.tasks.state.Task` is execution state -- what JARVIS is doing right
now. Phase 6B kept it in memory and threw it away at the end of the request; that was
right while a task was a single uninterruptible burst, and wrong the moment a task can
run for three minutes across four CONFIRM prompts. If the process ends halfway, "what had
already happened?" needs an answer that is not "nothing".

This store is the answer. It writes the task and its steps to the same SQLite file as
everything else, at each lifecycle boundary, in one transaction so a reader never sees a
task whose steps disagree with it. On a fresh process the task can be reconstructed and
handed back to the *same* :class:`~jarvis.core.tasks.runner.TaskRunner`, which resumes
from the durable state rather than re-planning or re-running finished work.

**What is persisted is resumption state, not a forensic log.** The audit trail already
records the per-step history with its own redaction. So this holds:

* the objective (the user's words), the constraints (JARVIS-authored) and the
  capability contract -- the remit the task ran under, so a resume keeps exactly it;
* each step's identity, dependencies, status, outcome, attempts and timings;
* the budget counters -- so a restart is not a free retry;
* each step's *conclusion* (bounded, like the audit preview) and its verification
  verdict and the safe derived evidence signals ("returned 3 items", "state changed").

**What is not persisted:** the task's facts (raw tool output -- page content, file names,
email subjects), and which model answered a step (task state is provider-neutral, and a
resume picks models afresh anyway). A resumed step re-derives what it needs from tools;
if it cannot, the task says so rather than guessing.

Without a database an in-process dict stands in, so single-process flows and tests work
unchanged -- there is simply nothing to resume in a later process.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from jarvis.core.tasks.contract import TaskContract
from jarvis.core.tasks.criteria import CriterionKind, SuccessCriterion
from jarvis.core.tasks.evidence import EvidenceGrade, StateFact
from jarvis.core.tasks.state import (
    ApprovalState,
    EvidenceItem,
    EvidenceKind,
    Outcome,
    PlanRevision,
    RecoveryRecord,
    RevisionReason,
    Step,
    StepStatus,
    Task,
    TaskStatus,
    Verification,
    VerificationState,
)
from jarvis.memory.store import MemoryStore

log = logging.getLogger("jarvis.tasks.store")

#: A step's conclusion is its own short summary of what it found -- bounded on the way in
#: at the same size the audit log keeps a tool-result preview.
_RESULT_MAX = 500
_ERROR_MAX = 300
_RECOVERY_OBJECTIVE_MAX = 200
#: A revision trigger is JARVIS's own sentence about step ids, so it is short by
#: construction. Bounded anyway: a row read back by a later process should have a
#: size nobody has to reason about.
_REVISION_TRIGGER_MAX = 300
#: Criterion text is JARVIS's own description and a rendered fact, both short by
#: construction. Bounded anyway, like every other persisted string.
_CRITERION_TEXT_MAX = 300


class TaskStore:
    """Reads and writes planned tasks and their steps."""

    def __init__(self, store: MemoryStore | None) -> None:
        self._store = store
        #: In-memory fallback: task_id -> (Task, updated_at). Holds the live object, so
        #: a single process still has a "task history" without a database.
        self._tasks: dict[str, Task] = {}

    @property
    def persistent(self) -> bool:
        return self._store is not None

    # --- writing -----------------------------------------------------------

    def save(self, task: Task) -> None:
        """Persist a task and all its steps as one unit.

        Called at every lifecycle boundary -- task created, step started, tool outcome,
        step finished, verification, recovery, task finished. Cheap (a handful of
        upserts), and atomic: a crash between the task row and its steps is impossible,
        so a reload never finds them inconsistent.
        """
        if self._store is None:
            self._tasks[task.task_id] = task
            return
        now = time.time()
        try:
            with self._store.transaction() as conn:
                conn.execute(_TASK_UPSERT, _task_params(task, now))
                # Replace the step set wholesale: recovery inserts steps mid-list, so
                # ordinals shift, and a diff would be more code than it saves.
                conn.execute(
                    "DELETE FROM task_steps WHERE task_id = ?", (task.task_id,)
                )
                for ordinal, step in enumerate(task.steps):
                    conn.execute(_STEP_INSERT, _step_params(task.task_id, ordinal, step))
        except Exception:
            log.warning("could not persist task %s", task.task_id, exc_info=True)

    # --- reading ---------------------------------------------------------

    def get_task(self, task_id: str) -> Task | None:
        if self._store is None:
            return self._tasks.get(task_id)
        rows = self._store.query("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
        if not rows:
            return None
        steps = self._store.query(
            "SELECT * FROM task_steps WHERE task_id = ? ORDER BY ordinal", (task_id,)
        )
        return _row_to_task(rows[0], steps)

    def active_task(self) -> Task | None:
        """The one unfinished task, if any -- newest wins.

        There is only ever meant to be one (the service enforces it while running), so
        on a fresh process this is "the task that was in flight when we stopped".
        """
        if self._store is None:
            unfinished = [t for t in self._tasks.values() if not t.status.finished]
            return max(unfinished, key=lambda t: t.created_at, default=None)
        rows = self._store.query(
            "SELECT task_id FROM tasks WHERE status NOT IN "
            "('complete','failed','blocked','inconclusive','cancelled') "
            "ORDER BY updated_at DESC LIMIT 1"
        )
        return self.get_task(rows[0]["task_id"]) if rows else None

    def recent_tasks(self, *, limit: int = 20, status: str | None = None) -> list[Task]:
        """Recent tasks, newest first. For ``jarvis task status``."""
        if self._store is None:
            tasks = sorted(
                self._tasks.values(), key=lambda t: t.created_at, reverse=True
            )
            if status is not None:
                tasks = [t for t in tasks if t.status.value == status]
            return tasks[:limit]
        if status is not None:
            rows = self._store.query(
                "SELECT task_id FROM tasks WHERE status = ? "
                "ORDER BY updated_at DESC LIMIT ?",
                (status, limit),
            )
        else:
            rows = self._store.query(
                "SELECT task_id FROM tasks ORDER BY updated_at DESC LIMIT ?", (limit,)
            )
        out = [self.get_task(r["task_id"]) for r in rows]
        return [t for t in out if t is not None]

    def delete_task(self, task_id: str) -> None:
        """Remove a task and its steps. For cleanup and tests; not used in normal flow."""
        if self._store is None:
            self._tasks.pop(task_id, None)
            return
        self._store.execute("DELETE FROM tasks WHERE task_id = ?", (task_id,))


# --- SQL -------------------------------------------------------------------

_TASK_COLUMNS = (
    "task_id, session_id, origin, route_kind, objective, status, constraints, "
    "contract, replans, plan_version, revisions, criteria, stop_when_met, "
    "recovery_attempts, model_calls, repair_calls, recoveries, final_answer, "
    "failure_reason, created_at, updated_at, finished_at"
)

_TASK_UPSERT = f"""
INSERT INTO tasks ({_TASK_COLUMNS})
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(task_id) DO UPDATE SET
    session_id = excluded.session_id,
    origin = excluded.origin,
    route_kind = excluded.route_kind,
    objective = excluded.objective,
    status = excluded.status,
    constraints = excluded.constraints,
    contract = excluded.contract,
    replans = excluded.replans,
    plan_version = excluded.plan_version,
    revisions = excluded.revisions,
    criteria = excluded.criteria,
    stop_when_met = excluded.stop_when_met,
    recovery_attempts = excluded.recovery_attempts,
    model_calls = excluded.model_calls,
    repair_calls = excluded.repair_calls,
    recoveries = excluded.recoveries,
    final_answer = excluded.final_answer,
    failure_reason = excluded.failure_reason,
    updated_at = excluded.updated_at,
    finished_at = excluded.finished_at
"""

_STEP_COLUMNS = (
    "task_id, step_id, ordinal, objective, expected_tools, depends_on, status, "
    "outcome, result, tools_called, verification, verification_detail, "
    "verify_required, expected_target, evidence, recovers, approval, error, attempts, "
    "started_at, finished_at, pending_call"
)

_STEP_INSERT = f"INSERT INTO task_steps ({_STEP_COLUMNS}) VALUES ({','.join('?' * 22)})"


# --- (de)serialisation ---------------------------------------------------


def _task_params(task: Task, now: float) -> tuple[Any, ...]:
    return (
        task.task_id,
        task.session_id or None,
        task.origin,
        task.route_kind,
        task.objective,
        task.status.value,
        json.dumps(list(task.constraints)),
        task.contract.to_json(),
        task.replans,
        task.plan_version,
        json.dumps([_revision_to_dict(r) for r in task.revisions]),
        json.dumps([_criterion_to_dict(c) for c in task.criteria]),
        1 if task.stop_when_met else 0,
        task.recovery_attempts,
        task.model_calls,
        task.repair_calls,
        json.dumps([_recovery_to_dict(r) for r in task.recoveries]),
        task.final_answer,
        task.failure_reason,
        task.created_at,
        now,
        task.finished_at or None,
    )


def _step_params(task_id: str, ordinal: int, step: Step) -> tuple[Any, ...]:
    return (
        task_id,
        step.step_id,
        ordinal,
        step.objective,
        json.dumps(list(step.expected_tools)),
        json.dumps(list(step.depends_on)),
        step.status.value,
        step.outcome.value,
        step.result[:_RESULT_MAX],
        json.dumps(list(step.tools_called)),
        step.verification.value,
        _verification_to_json(step.verification_detail),
        1 if step.verify_required else 0,
        step.expected_target[:300],
        json.dumps([_evidence_to_dict(e) for e in step.evidence]),
        step.recovers,
        step.approval.value,
        step.error[:_ERROR_MAX],
        step.attempts,
        step.started_at,
        step.finished_at,
        step.pending_call,
    )


def _criterion_to_dict(criterion: SuccessCriterion) -> dict[str, Any]:
    """Compact structured state. `evidence` is a rendered fact, never tool output."""
    return {
        "criterion_id": criterion.criterion_id,
        "description": criterion.description[:_CRITERION_TEXT_MAX],
        "kind": str(criterion.kind),
        "target": criterion.target[:_CRITERION_TEXT_MAX],
        "status": criterion.status.value,
        "evidence": criterion.evidence[:_CRITERION_TEXT_MAX],
        "required": criterion.required,
    }


def _criterion_from_dict(raw: Any) -> SuccessCriterion:
    """Unknown kinds and statuses fail closed: an unreadable criterion is one that has
    not been met, never one that has."""
    if not isinstance(raw, dict):
        return SuccessCriterion(
            criterion_id="", description="", kind=CriterionKind.FILE_EXISTS
        )
    try:
        kind = CriterionKind(str(raw.get("kind")))
    except ValueError:
        kind = CriterionKind.FILE_EXISTS
    try:
        status = VerificationState(str(raw.get("status")))
    except ValueError:
        status = VerificationState.PENDING
    return SuccessCriterion(
        criterion_id=str(raw.get("criterion_id") or ""),
        description=str(raw.get("description") or ""),
        kind=kind,
        target=str(raw.get("target") or ""),
        status=status,
        evidence=str(raw.get("evidence") or ""),
        required=bool(raw.get("required", True)),
    )


def _revision_to_dict(record: PlanRevision) -> dict[str, Any]:
    """Metadata only. Every field here is a step id, a count or JARVIS's own sentence."""
    return {
        "step_id": record.step_id,
        "trigger": record.trigger[:_REVISION_TRIGGER_MAX],
        "from_version": record.from_version,
        "to_version": record.to_version,
        "invalidated": list(record.invalidated),
        "introduced": list(record.introduced),
        "accepted": record.accepted,
        "rejection": record.rejection[:_REVISION_TRIGGER_MAX],
        "reason": str(record.reason),
        "digest": record.digest[:_REVISION_TRIGGER_MAX],
    }


def _revision_from_dict(raw: Any) -> PlanRevision:
    if not isinstance(raw, dict):
        return PlanRevision(step_id="", trigger="")
    return PlanRevision(
        step_id=str(raw.get("step_id") or ""),
        trigger=str(raw.get("trigger") or ""),
        from_version=int(raw.get("from_version") or 0),
        to_version=int(raw.get("to_version") or 0),
        invalidated=tuple(str(x) for x in raw.get("invalidated") or []),
        introduced=tuple(str(x) for x in raw.get("introduced") or []),
        accepted=bool(raw.get("accepted")),
        rejection=str(raw.get("rejection") or ""),
        # A row written before Phase 9D carries no reason; it was a dependency
        # revision, which is the default.
        reason=_revision_reason(raw.get("reason")),
        digest=str(raw.get("digest") or ""),
    )


def _revision_reason(raw: Any) -> RevisionReason:
    """Unknown values fail to the older meaning rather than raising."""
    try:
        return RevisionReason(str(raw))
    except ValueError:
        return RevisionReason.DEPENDENCY_FAILURE


def _recovery_to_dict(record: RecoveryRecord) -> dict[str, Any]:
    return {
        "step_id": record.step_id,
        "reason": record.reason,
        "proposed_objective": record.proposed_objective[:_RECOVERY_OBJECTIVE_MAX],
        "proposed_tools": list(record.proposed_tools),
        "accepted": record.accepted,
        "rejection": record.rejection,
        "recovery_step_id": record.recovery_step_id,
        "outcome": record.outcome,
    }


def _recovery_from_dict(data: dict[str, Any]) -> RecoveryRecord:
    return RecoveryRecord(
        step_id=str(data.get("step_id", "")),
        reason=str(data.get("reason", "")),
        proposed_objective=str(data.get("proposed_objective", "")),
        proposed_tools=tuple(str(t) for t in data.get("proposed_tools", [])),
        accepted=bool(data.get("accepted", False)),
        rejection=str(data.get("rejection", "")),
        recovery_step_id=str(data.get("recovery_step_id", "")),
        outcome=str(data.get("outcome", "")),
    )


def _evidence_to_dict(item: EvidenceItem) -> dict[str, Any]:
    """Bounded, structural evidence only -- no tool output, no page text, no secrets.

    The declared facts are scalars a tool computed (a resolved path, an existence flag,
    a hash, a resource id) and `evidence.py` has already length-bounded and rejected
    anything that is not a scalar, so what lands in the row is the same shape whether it
    came from a filesystem write or a browser action.
    """
    return {
        "tool": item.tool,
        "ok": item.ok,
        "signal": item.signal,
        "facts": [fact.to_dict() for fact in item.facts],
        "grade": item.grade.value,
        "target": item.target,
        "changes_state": item.changes_state,
        "reads_state": item.reads_state,
    }


def _evidence_from_dict(data: dict[str, Any]) -> EvidenceItem:
    """Rebuild one evidence item from a stored row.

    A row written before Phase 8E carries no facts and no grade, so it reloads as
    ungraded evidence with nothing to confirm anything -- a resumed step that relied on
    a pre-8E "confirmed" signal verifies inconclusive now rather than inheriting a
    verdict this build would not have reached. Restarting is not a way to keep an
    assertion that was never grounded.
    """
    raw_facts = data.get("facts")
    facts = tuple(
        StateFact.from_dict(entry)
        for entry in (raw_facts if isinstance(raw_facts, list) else [])
        if isinstance(entry, dict)
    )
    try:
        grade = EvidenceGrade(str(data.get("grade", EvidenceGrade.NONE.value)))
    except ValueError:
        grade = EvidenceGrade.NONE
    return EvidenceItem(
        tool=str(data.get("tool", "")),
        ok=bool(data.get("ok", False)),
        signal=str(data.get("signal", "")),
        facts=facts,
        grade=grade,
        target=str(data.get("target", ""))[:300],
        changes_state=bool(data.get("changes_state", False)),
        reads_state=bool(data.get("reads_state", False)),
    )


def _verification_to_json(verification: Verification | None) -> str | None:
    if verification is None:
        return None
    return json.dumps(
        {
            "status": verification.status,
            "evidence_kind": verification.evidence_kind.value,
            "evidence": verification.evidence,
            "confidence": verification.confidence,
        }
    )


def _verification_from_json(raw: str | None) -> Verification | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return Verification(
        status=str(data.get("status", "inconclusive")),
        evidence_kind=EvidenceKind(data.get("evidence_kind", EvidenceKind.NONE.value)),
        evidence=str(data.get("evidence", "")),
        confidence=float(data.get("confidence", 0.0)),
    )


def _row_to_task(row: Any, step_rows: list[Any]) -> Task:
    task = Task(
        objective=row["objective"],
        task_id=row["task_id"],
        session_id=row["session_id"] or "",
        origin=row["origin"] or "planner",
        route_kind=row["route_kind"] or "",
        constraints=tuple(json.loads(row["constraints"] or "[]")),
        # An unreadable or unknown-version contract narrows to read-only. A restart is
        # never a permission reset, and never a grant.
        contract=TaskContract.from_json(_column(row, "contract")),
        status=TaskStatus(row["status"]),
        replans=int(row["replans"]),
        plan_version=int(_column(row, "plan_version") or 0),
        revisions=[
            _revision_from_dict(r)
            for r in json.loads(str(_column(row, "revisions") or "[]"))
        ],
        criteria=[
            _criterion_from_dict(c)
            for c in json.loads(str(_column(row, "criteria") or "[]"))
        ],
        stop_when_met=bool(_column(row, "stop_when_met") or 0),
        recovery_attempts=int(row["recovery_attempts"]),
        model_calls=int(row["model_calls"]),
        repair_calls=int(_column(row, "repair_calls") or 0),
        recoveries=[
            _recovery_from_dict(r) for r in json.loads(row["recoveries"] or "[]")
        ],
        created_at=float(row["created_at"]),
        finished_at=float(row["finished_at"]) if row["finished_at"] is not None else 0.0,
        final_answer=row["final_answer"] or "",
        failure_reason=row["failure_reason"] or "",
    )
    task.steps = [_row_to_step(r) for r in step_rows]
    return task


def _row_to_step(row: Any) -> Step:
    raw_status = StepStatus(row["status"])
    # A step recorded as RUNNING means the process ended while it was in flight. Surface
    # that honestly; the runner decides what is safe to do about it.
    status = StepStatus.INTERRUPTED if raw_status is StepStatus.RUNNING else raw_status
    return Step(
        step_id=row["step_id"],
        objective=row["objective"],
        expected_tools=tuple(json.loads(row["expected_tools"] or "[]")),
        depends_on=tuple(json.loads(row["depends_on"] or "[]")),
        status=status,
        outcome=Outcome(row["outcome"]),
        result=row["result"] or "",
        tools_called=list(json.loads(row["tools_called"] or "[]")),
        verification=VerificationState(row["verification"]),
        verification_detail=_verification_from_json(row["verification_detail"]),
        verify_required=bool(row["verify_required"]),
        expected_target=str(_column(row, "expected_target") or ""),
        evidence=[
            _evidence_from_dict(e) for e in json.loads(row["evidence"] or "[]")
        ],
        recovers=row["recovers"] or "",
        approval=ApprovalState(row["approval"]),
        error=row["error"] or "",
        attempts=int(row["attempts"]),
        started_at=float(row["started_at"]),
        finished_at=float(row["finished_at"]),
        pending_call=str(_column(row, "pending_call") or ""),
    )


__all__ = ["TaskStore"]


def _column(row: Any, name: str) -> Any:
    """A column that may not exist on a row written by an older schema.

    ``sqlite3.Row`` raises rather than returning None for an unknown key, and a task
    stored before migration 9 has no contract column. Absent means the default, which is
    read-only -- the same fail-closed answer as an unreadable one.
    """
    try:
        return row[name]
    except (IndexError, KeyError):
        return None

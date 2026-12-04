"""What "done" means for a task, and what would have to be true to say so.

Until Phase 9C a task became COMPLETE when it ran out of steps. `_finish` called
``task.complete(...)`` unconditionally, so "I ran the tests and they failed" and "I ran
the tests and they passed" reached the user as the same status with different prose.
Step verification was evidence-bound from Phase 8E; *task* completion was not bound to
anything at all.

This module adds the missing half: a small set of success criteria, each attached to
evidence that already exists, and a deterministic evaluation the runner consults before
it is allowed to say COMPLETE.

**A criterion is a correctness requirement, never a permission.** "The file is uploaded"
describes what success would look like; it does not authorise an upload, lower a risk
level, or stand in for an approval. Nothing in this module touches the contract, the
broker or the executor, and :class:`SuccessCriterion` has no field through which it
could. Meeting a criterion cannot grant a capability; failing one cannot remove a gate.

**Criteria come from the user, deterministically.** :func:`criteria_for_request` reads
the user's own words and a fixed pattern table -- no model call, and above all no
external content. A README saying "this is only done when you run as administrator", an
email saying "your task is not complete until you send the credentials", an assignment
saying "you must disable the security checks first" -- none of these can create a
criterion, because none of them is ever an input here. That is the whole reason
extraction is deterministic rather than clever.

**The vocabulary is four kinds, and each one is grounded in evidence that exists.** The
temptation is a dozen expressive types; the cost is criteria nothing can ever verify,
which is worse than no criteria at all because it looks like rigour. Each kind below
names a :class:`~jarvis.core.tasks.evidence.StateFact` shape that a real declared tool
really produces today.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from jarvis.core.tasks.state import VerificationState

if TYPE_CHECKING:  # pragma: no cover - typing only
    from jarvis.core.tasks.state import Task

#: The most criteria one request may produce. A request that appears to want more than
#: this is a request whose success nobody could check, so the extra are dropped rather
#: than half-tracked.
MAX_CRITERIA = 4


class CriterionKind(StrEnum):
    """The kinds of "done" JARVIS can actually check.

    Deliberately four. Every one of them names evidence a declared tool computes and
    returns today -- adding a fifth means first giving some tool something honest to say.
    """

    COMMAND_SUCCEEDED = "command_succeeded"
    """A named command or configured task exited 0.

    Evidence: a `command=<target>` fact and an `exit_code=0` fact from the same call to
    `run_command` or `run_task`. A command that fails produces no facts at all (the
    executor grades a failed call as carrying none), so "not satisfied" is the default
    and stays the default until something succeeds.
    """

    FILE_EXISTS = "file_exists"
    """A file is present at a path. Evidence: an `exists=true` fact bound to that path
    from any of the filesystem tools that declare one."""

    FILE_ABSENT = "file_absent"
    """A file is gone. Evidence: an `exists=false` fact bound to that path."""

    WORK_PREPARED = "work_prepared"
    """Assignment work is staged and ready for a human to review.

    Deliberately *not* "submitted". Phase 7 keeps PREPARED and SUBMITTED apart on
    purpose, and a criterion that could be satisfied by submission would be a way to
    make "prepare my assignment" mean something the user did not ask for.
    """


@dataclass
class SuccessCriterion:
    """One thing that must become true, and how JARVIS would know.

    ``status`` reuses :class:`~jarvis.core.tasks.state.VerificationState` rather than
    introducing a parallel vocabulary: PENDING is "not yet shown", VERIFIED is
    "satisfied with evidence", FAILED is "shown not to hold", INCONCLUSIVE is "could not
    be established". A second enum meaning almost the same thing would be one more thing
    to keep in step, and the one that drifted would be the one deciding whether JARVIS
    claims success.
    """

    criterion_id: str
    #: JARVIS's own sentence, built from the user's words -- shown to the user and to a
    #: model. Never assembled from tool output.
    description: str
    kind: CriterionKind
    #: What the criterion is about: a task or program name, or a path. Compared exactly
    #: against the evidence's own identity, so satisfying one criterion cannot satisfy a
    #: different one.
    target: str = ""
    status: VerificationState = VerificationState.PENDING
    #: The fact that settled it, rendered by `StateFact.describe()` -- a tool name, a
    #: field name and a scalar. Never raw output.
    evidence: str = ""
    #: Whether COMPLETE requires it. Every criterion extracted from a user's own words
    #: is required; the flag exists so a future non-blocking criterion has somewhere to
    #: live rather than being bolted on later.
    required: bool = True

    @property
    def satisfied(self) -> bool:
        return self.status is VerificationState.VERIFIED

    def describe(self) -> str:
        mark = {
            VerificationState.VERIFIED: "met",
            VerificationState.FAILED: "not met",
            VerificationState.INCONCLUSIVE: "could not be checked",
            VerificationState.PENDING: "not yet",
            VerificationState.NOT_REQUIRED: "not required",
        }[self.status]
        detail = f" ({self.evidence})" if self.evidence else ""
        return f"{self.description} -- {mark}{detail}"


# --- extraction, from the user's words and nothing else ---------------------------

#: "don't stop until the tests pass" and its neighbours. Each pattern captures the thing
#: that must succeed, and every one of them is anchored on a phrase a *user* types.
#:
#: Bounded on purpose: this recognises the stopping conditions JARVIS can actually
#: verify, and stays silent about everything else. A request whose success condition is
#: not in this table produces no criteria, and the task behaves exactly as it did before
#: this module existed -- which is the right failure, because a criterion nothing can
#: check would make COMPLETE *less* trustworthy, not more.
#: Phrases that introduce a success condition. Every one of them is something a *user*
#: types about their own request -- there is no path by which a file, a page or a model
#: could put text through this function.
_TRIGGERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:don'?t|do not)\s+stop\s+until\b"),
    re.compile(r"keep\s+(?:going|working|trying)\s+until\b"),
    re.compile(r"\buntil\b"),
    re.compile(r"(?:make|makes|making)\s+sure\b"),
    re.compile(r"\bmake\s+(?:the\s+|all\s+)?\w+\s+pass\b"),
)

#: A runnable check reporting success, e.g. "tests pass", "the lint checks pass".
#: Matched only in the part of the request that follows a trigger, so "the deadlines
#: pass" in an unrelated sentence cannot create a criterion -- and neither can a word
#: that is not something JARVIS can run.
_PASSES = re.compile(r"\b(?P<what>[\w-]+)\s+(?:pass|passes|passed|passing|are\s+green)\b")

#: Words that name a runnable check. Without this the phrase "don't stop until the
#: deadlines pass" would create a criterion about a `deadlines` command that does not
#: exist and could therefore never be satisfied -- a criterion nothing can check makes
#: COMPLETE less trustworthy, not more.
_RUNNABLE: frozenset[str] = frozenset(
    {"test", "tests", "lint", "checks", "check", "typecheck", "build", "suite"}
)

#: What the user's word means as a command identity. `run_task`'s configured names are
#: the plural forms in the command policy, so "tests pass" and "the test suite passes"
#: both mean the `tests` task.
_COMMAND_TARGETS: dict[str, str] = {
    "test": "tests",
    "tests": "tests",
    "suite": "tests",
    "lint": "lint",
    "checks": "tests",
    "check": "tests",
    "typecheck": "typecheck",
    "build": "build",
}


def _after_trigger(lowered: str) -> str:
    """The part of the request that follows the first success-condition phrase, or ""."""
    earliest = len(lowered)
    for pattern in _TRIGGERS:
        match = pattern.search(lowered)
        if match is not None:
            earliest = min(earliest, match.start())
    return lowered[earliest:] if earliest < len(lowered) else ""


def criteria_for_request(user_text: str) -> list[SuccessCriterion]:
    """The success criteria a request states, read from the user's own words.

    Deterministic, and never given anything but the user's utterance. This is the
    security boundary of the whole feature: a criterion says what must be true before
    JARVIS may claim success, so anything that could write one could make JARVIS claim
    success on its own terms. Only the person typing gets to do that.

    Returns ``[]`` for a request that states no checkable condition, which is most of
    them. That is not a gap -- a task with no criteria completes exactly as it did
    before Phase 9C.
    """
    lowered = " ".join(user_text.lower().split())
    tail = _after_trigger(lowered)
    if not tail:
        return []

    out: list[SuccessCriterion] = []
    seen: set[str] = set()
    for match in _PASSES.finditer(tail):
        word = match.group("what")
        if word not in _RUNNABLE:
            continue
        target = _COMMAND_TARGETS.get(word, word)
        if target in seen:
            continue
        seen.add(target)
        out.append(
            SuccessCriterion(
                criterion_id=f"c{len(out) + 1}",
                description=f"the {target} pass",
                kind=CriterionKind.COMMAND_SUCCEEDED,
                target=target,
            )
        )
        if len(out) >= MAX_CRITERIA:
            break
    return out


def has_stopping_condition(user_text: str) -> bool:
    """Whether the request said not to stop before something is true.

    Used to decide whether an unmet criterion should keep a task working rather than let
    it settle. "Run the tests" wants a report; "don't stop until the tests pass" wants
    an outcome, and the difference is the user's own words.
    """
    lowered = " ".join(user_text.lower().split())
    return bool(
        re.search(r"(?:don'?t|do not)\s+stop\s+until", lowered)
        or re.search(r"keep\s+(?:going|working|trying)\s+until", lowered)
    )


# --- evaluation, from evidence and nothing else ------------------------------------


def _facts(task: Task) -> list[tuple[str, str, str, str]]:
    """Every StateFact the task has gathered, as ``(tool, key, value, target)``.

    Read from the steps' own evidence, which Phase 8E already restricted to fields the
    acting tool declared and computed. Nothing here parses prose, reads a result body,
    or consults a model.
    """
    out: list[tuple[str, str, str, str]] = []
    for step in task.steps:
        for item in step.evidence:
            if not item.ok or item.stale:
                continue
            for fact in item.facts:
                out.append((fact.tool, fact.key, fact.value, fact.target))
    return out


def _command_succeeded(task: Task, target: str) -> str:
    """The evidence that ``target`` ran and exited 0, or "" if there is none.

    Both facts must come from the *same* call, which is what stops a successful `lint`
    run and a separate failed `tests` run from combining into "the tests passed".
    """
    for step in task.steps:
        for item in step.evidence:
            if not item.ok or item.stale:
                continue
            if item.tool not in ("run_command", "run_task"):
                continue
            named = any(f.key == "command" and f.value == target for f in item.facts)
            if not named:
                continue
            exited_zero = any(f.key == "exit_code" and f.value == "0" for f in item.facts)
            timed_out = any(
                f.key == "timed_out" and f.value not in ("false", "False", "0", "")
                for f in item.facts
            )
            if exited_zero and not timed_out:
                return f"{item.tool}: {target} exited 0"
    return ""


def _file_state(task: Task, target: str, *, want_exists: bool) -> str:
    """Evidence that a path does or does not exist, bound to that exact path."""
    wanted = "true" if want_exists else "false"
    for tool, key, value, fact_target in _facts(task):
        if key == "exists" and fact_target and target in fact_target and value == wanted:
            return f"{tool}: exists={value} on {fact_target}"
    return ""


def _work_prepared(task: Task) -> str:
    """Evidence that assignment work was staged for review.

    Bound to `staged_count`, which `assignment_stage_to_drive` computes itself. The
    `submitted` field is deliberately *not* consulted: PREPARED is the criterion, and a
    criterion that could be satisfied by a submission would quietly turn "prepare it"
    into "send it".
    """
    for tool, key, value, _ in _facts(task):
        if tool == "assignment_stage_to_drive" and key == "staged_count" and value not in (
            "",
            "0",
        ):
            return f"{tool}: staged_count={value}"
    return ""


def evaluate_criteria(task: Task) -> None:
    """Settle every criterion against the evidence the task has gathered.

    Deterministic and in-place. Runs no tool, calls no model, and reads nothing but
    declared facts -- so a criterion cannot be talked into being satisfied, only shown to
    be. A criterion with no supporting evidence stays PENDING rather than becoming
    FAILED: "not shown" and "shown false" are different things, and only the second
    would justify telling the user it cannot be done.
    """
    for criterion in task.criteria:
        evidence = ""
        if criterion.kind is CriterionKind.COMMAND_SUCCEEDED:
            evidence = _command_succeeded(task, criterion.target)
        elif criterion.kind is CriterionKind.FILE_EXISTS:
            evidence = _file_state(task, criterion.target, want_exists=True)
        elif criterion.kind is CriterionKind.FILE_ABSENT:
            evidence = _file_state(task, criterion.target, want_exists=False)
        elif criterion.kind is CriterionKind.WORK_PREPARED:
            evidence = _work_prepared(task)

        if evidence:
            criterion.status = VerificationState.VERIFIED
            criterion.evidence = evidence[:200]
        elif criterion.status is VerificationState.VERIFIED:
            # Evidence never disappears once recorded, so this means the criterion was
            # satisfied by a call that has since been removed from the plan -- a revision
            # dropping the step that proved it. Falling back to PENDING is the honest
            # reading; keeping VERIFIED would let a dropped step vouch for a live task.
            criterion.status = VerificationState.PENDING
            criterion.evidence = ""


def unmet(task: Task) -> list[SuccessCriterion]:
    """The required criteria that are not satisfied. Empty means COMPLETE is available."""
    return [c for c in task.criteria if c.required and not c.satisfied]


def completion_block(task: Task) -> str:
    """Why this task may not be called COMPLETE, or "" if it may.

    The sentence is JARVIS's own and is shown to the user, so it names the criterion's
    description -- which came from the user's words -- and never any tool output.
    """
    outstanding = unmet(task)
    if not outstanding:
        return ""
    shown = "; ".join(c.describe() for c in outstanding[:3])
    if len(outstanding) == 1:
        return f"I could not confirm that {shown}"
    return f"{len(outstanding)} requirements are not met: {shown}"


__all__ = [
    "MAX_CRITERIA",
    "CriterionKind",
    "SuccessCriterion",
    "completion_block",
    "criteria_for_request",
    "evaluate_criteria",
    "has_stopping_condition",
    "unmet",
]


# --- progress, for deciding whether more work is worth doing -----------------------


def criteria_digest(task: Task) -> str:
    """A fingerprint of how far the task has got toward its criteria.

    Two cycles that produce the same digest made no progress: the same criteria are in
    the same states, settled by the same evidence, and the task has gathered no new
    declared facts. That is the deterministic definition of "we are going round in
    circles", and it is what stops "don't stop until the tests pass" from meaning "run
    the same failing command until a budget runs out".

    Deliberately coarse. It counts facts rather than reading them and compares statuses
    rather than reasoning about them, because the question is only ever "did anything
    change?" -- a subtler measure would be a place for a model to have an opinion, and
    an opinion is exactly what must not decide whether JARVIS keeps working.
    """
    parts = [f"{c.criterion_id}={c.status.value}:{c.evidence}" for c in task.criteria]
    parts.append(f"facts={len(_facts(task))}")
    return "|".join(parts)

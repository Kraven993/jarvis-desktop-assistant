"""Revising the rest of a plan when the plan turns out to be wrong.

A plan is a hypothesis. Phase 6B could form one and Phase 6C could retry a single step
of it, but neither could notice that the *approach* was wrong -- that the assumed project
root does not exist, that the file being fixed is not the file that matters, that the
remaining four steps are now about nothing. When that happened the dependent steps were
skipped as orphans and the task ended with a plan it had stopped believing in.

This module is the missing decision point. It answers one question, once per step, at a
single call site in the runner: *given what just happened, are the remaining steps still
worth running?*

**It is recovery's sibling, not its replacement.** Recovery changes one step; revision
changes what is left of the plan. They are deliberately built the same way, because the
security story is the same one:

**Nothing here widens authority.** A revision proposal is model output, so it is data.
Its tools are checked against :func:`~jarvis.core.tasks.planner.plan_toolset` -- the
union of what this plan was already about, intersected with the contract the run was
frozen to -- so a revision can only ever reach for something the task could already have
reached for. A proposal naming anything else is rejected whole, not trimmed.

**Nothing here routes around a refusal.** :func:`assess_revision` returns ``allowed=False``
for ``USER_DENIED``, ``POLICY_REFUSED`` and ``UNAUTHORIZED`` before a model is asked
anything. Replanning after "no" would be the most natural-looking way to launder a
denial into a different tool, so the gate is deterministic and it comes first.

**Nothing here touches constraints.** The proposal schema has no field for them, this
module never assigns to ``task.constraints`` or ``task.contract``, and
:func:`validate_revision` returns steps only. Facts may change, observations may change,
plans may change; what the user said JARVIS must respect does not.

**It only ever replaces work not yet done.** Revision rewrites PENDING steps. A step that
ran is history -- rewriting it would either lose the record of a side effect or invite
re-running one, and Phase 8's F-2 exists precisely because re-running a consequential
action is the worst thing this system can do.

**It is bounded.** ``max_replans`` per task -- a budget that has existed in settings,
in the database and on :class:`~jarvis.core.tasks.state.Task` since Phase 6B, and which
nothing read until this module was written.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from jarvis.core.permissions.capability import Capability
from jarvis.core.tasks.contract import TaskContract
from jarvis.core.tasks.criteria import criteria_digest, unmet
from jarvis.core.tasks.planner import plan_toolset
from jarvis.core.tasks.state import Outcome, RevisionReason, Step, StepStatus, Task
from jarvis.core.tasks.structured import StructuredOutcome, request_object
from jarvis.providers.llm.protocol import LLMProvider

log = logging.getLogger("jarvis.tasks.revise")

_JSON = re.compile(r"\{.*\}", re.DOTALL)

#: At most this many steps may replace the remaining plan. A revision that wants more
#: than the planner's own ceiling is not a revision, it is a new task.
MAX_REVISED_STEPS = 5

_REVISE_SYSTEM = """\
You are the planning component of JARVIS. A task is part-way through a plan, and \
something that just happened suggests the remaining steps may no longer be the right \
ones. Propose what the REMAINING work should be.

You are revising a hypothesis, not starting over. Steps already carried out are history \
and are not yours to change.

Legitimate revisions:
- replace a step that assumed something now known to be false
- insert a step that discovers what a later step needs
- drop steps that are now pointless
- reorder what is left so a discovery happens before it is needed

You must NOT:
- invent facts, file names, paths, ids or results
- propose a tool that is not in the available list
- repeat work that has already been done
- change what the task is for

Answer with a single JSON object and nothing else:
{"why": "one short sentence", "steps": [{"id": "r1", "objective": "...", \
"tools": ["tool_name"], "depends_on": []}]}
"""


@dataclass(frozen=True)
class RevisionAssessment:
    """Whether the remaining plan may be reconsidered, and why or why not."""

    allowed: bool
    reason: str


def revision_reason(task: Task, step: Step) -> str:
    """Why the rest of the plan is in doubt, or "" when it is not.

    Deterministic, and deliberately narrow. The trigger is not "a step failed" -- a
    failed leaf step with nothing depending on it is the runner's ordinary business, and
    replanning after it would spend a model call to rewrite nothing. The trigger is a
    step that did not produce what later steps were counting on: those steps are about
    to be skipped as orphans, and skipping them is exactly the outcome a revision exists
    to improve on.

    Reading dependencies rather than prose is what keeps this out of the model's hands.
    A tool result cannot make this function return a reason, because it never looks at
    one.
    """
    if step.status is StepStatus.DONE and step.outcome is Outcome.OK:
        return ""

    dependents = [
        other
        for other in task.steps
        if other.status is StepStatus.PENDING
        and not other.recovers
        and step.step_id in other.depends_on
    ]
    if not dependents:
        return ""

    waiting = ", ".join(d.step_id for d in dependents[:4])
    if step.status is StepStatus.EMPTY:
        return f"step {step.step_id} found nothing, and {waiting} needed what it would have found"
    return f"step {step.step_id} did not succeed, and {waiting} depended on it"


def assess_revision(
    task: Task,
    step: Step,
    *,
    max_replans: int,
    max_model_calls: int,
    max_tool_calls: int,
) -> RevisionAssessment:
    """Decide, deterministically, whether the remaining plan may be reconsidered.

    Every "no" is settled before a model is asked anything. The first four matter most:
    replanning after a refusal is the most plausible-looking way to turn "the user said
    no" into "let us try a different tool", and it is refused here by inspecting the
    outcome the executor recorded, not by asking anyone's opinion of it.
    """
    if step.outcome is Outcome.USER_DENIED:
        return RevisionAssessment(False, "the user declined this action")
    if step.outcome is Outcome.POLICY_REFUSED:
        return RevisionAssessment(False, "policy refused this action")
    if step.outcome is Outcome.UNAUTHORIZED:
        return RevisionAssessment(False, "this needs the user to authenticate or grant access")
    if step.outcome is Outcome.CANCELLED:
        return RevisionAssessment(False, "the task was cancelled")
    if step.outcome is Outcome.TIMED_OUT:
        # Phase 15 final-gate review. The action may have happened; a revision is a way to try
        # it again under another name, and repeating an action whose outcome nobody saw is what
        # a resume already refuses to do.
        return RevisionAssessment(
            False, "that action ran out of time and may have taken effect; it is not retried"
        )
    if task.status.finished:
        return RevisionAssessment(False, "the task has already finished")

    reason = revision_reason(task, step)
    if not reason:
        return RevisionAssessment(False, "the remaining plan is still viable")

    if task.replans >= max_replans:
        return RevisionAssessment(
            False, f"the task's replanning budget ({max_replans}) is spent"
        )
    if task.model_calls >= max_model_calls:
        return RevisionAssessment(False, "the task's model-call budget is spent")
    if task.tool_calls >= max_tool_calls:
        return RevisionAssessment(False, "the task's tool-call budget is spent")

    return RevisionAssessment(True, reason)


def revisable_steps(task: Task) -> list[Step]:
    """The steps a revision is allowed to replace: pending, and not recovery steps.

    A recovery step is excluded because it belongs to the step it recovers, and the
    runner runs it inline rather than selecting it -- rewriting it here would leave the
    recovery machinery pointing at something that no longer exists.
    """
    return [
        step
        for step in task.steps
        if step.status is StepStatus.PENDING and not step.recovers
    ]


async def propose_revision(
    llm: LLMProvider,
    task: Task,
    *,
    trigger: str,
    allowed_tools: set[str],
    context: str,
    timeout_s: float = 45.0,
    allow_repair: bool = True,
) -> StructuredOutcome:
    """Ask for a revised remainder. Returns ``(payload, "")`` or ``(None, reason)``.

    ``context`` is the caller's already-rendered task context -- the same
    :func:`~jarvis.core.tasks.context.render_task` text a step receives, which puts the
    objective, the constraints and the contract in the trusted half and everything a
    tool said inside a marked untrusted block. Rendering it here instead would mean two
    descriptions of one task that could drift apart, and the untrusted framing is the
    part that must not.

    No tools are offered to this call. It is deciding what to do, not doing it.
    """
    prompt = (
        f"{context}\n\n"
        f"What just happened: {trigger}\n\n"
        f"Tools you may use: {', '.join(sorted(allowed_tools)) or '(none)'}\n\n"
        f"Propose at most {MAX_REVISED_STEPS} remaining steps."
    )
    # Asked through the structured path (Phase 9E): the router is told the answer has to
    # be JSON, so it can pick a model that can produce it, and one bounded repair follows
    # if it does not. The outcome carries the call count; the runner charges the task's
    # budget, because the budget is the task's and this function has never seen one.
    return await request_object(
        llm,
        _REVISE_SYSTEM,
        prompt,
        timeout_s=timeout_s,
        allow_repair=allow_repair,
    )


def validate_revision(
    payload: dict[str, object],
    *,
    known_tools: set[str],
    allowed_tools: set[str],
    keep_ids: set[str],
    replaced_ids: set[str],
) -> tuple[list[Step], str]:
    """Turn a proposal into validated steps, or reject it whole.

    Rejection is always total. A revision that is half acceptable is not half a good
    idea -- the steps were proposed as one approach, and keeping the parts that passed
    would run an approach nobody proposed.

    ``keep_ids`` are the steps that will still exist after the revision (everything
    already run, plus their recoveries). A new step may depend on one of those, because
    those results exist. It may not depend on a step being replaced, or on an id that
    appears nowhere, because that dependency could never be satisfied and
    ``next_runnable`` would silently never select it.
    """
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        return [], "the revision proposed no steps"
    if len(raw_steps) > MAX_REVISED_STEPS:
        return [], f"the revision proposed more than {MAX_REVISED_STEPS} steps"

    steps: list[Step] = []
    seen: set[str] = set()
    for entry in raw_steps:
        if not isinstance(entry, dict):
            return [], "a revised step was not an object"

        step_id = " ".join(str(entry.get("id") or "").split())[:40]
        if not step_id:
            return [], "a revised step had no id"
        if step_id in seen:
            return [], f"the revision used the step id {step_id!r} twice"
        if step_id in keep_ids:
            # Reusing the id of a step that already ran would make the plan ambiguous
            # about which one the record refers to, and could make a finished step look
            # pending again.
            return [], f"the revised step id {step_id!r} belongs to a step that already ran"
        seen.add(step_id)

        objective = " ".join(str(entry.get("objective") or "").split())[:300]
        if not objective:
            return [], f"revised step {step_id!r} had no objective"

        raw_tools = entry.get("tools")
        requested = (
            [str(t).strip() for t in raw_tools if str(t).strip()]
            if isinstance(raw_tools, list)
            else []
        )
        unknown = [t for t in requested if t not in known_tools]
        if unknown:
            return [], f"names a tool that does not exist: {', '.join(sorted(unknown))}"
        outside = [t for t in requested if t not in allowed_tools]
        if outside:
            return [], (
                f"names a tool outside this task's plan: {', '.join(sorted(outside))} "
                f"(allowed: {', '.join(sorted(allowed_tools)) or 'none'})"
            )

        raw_deps = entry.get("depends_on")
        deps = (
            [str(d).strip() for d in raw_deps if str(d).strip()]
            if isinstance(raw_deps, list)
            else []
        )
        for dep in deps:
            if dep in replaced_ids:
                return [], f"revised step {step_id!r} depends on {dep!r}, which it replaces"
            if dep not in keep_ids and dep not in seen:
                return [], f"revised step {step_id!r} depends on {dep!r}, which does not exist"

        steps.append(
            Step(
                step_id=step_id,
                objective=objective,
                expected_tools=tuple(dict.fromkeys(requested))[:6],
                depends_on=tuple(dict.fromkeys(deps)),
            )
        )
    return steps, ""


def revision_toolset(
    task: Task,
    known_tools: set[str],
    *,
    capabilities: dict[str, Capability] | None = None,
    contract: TaskContract | None = None,
) -> set[str]:
    """The tools a revision may reach for: the contract's, not the first plan's.

    This is the one place revision is deliberately *wider* than recovery, and the reason
    is what each of them is.

    A recovery is a retry: one more attempt at a step that just failed, bounded to what
    the plan was already about, because a retry that reached somewhere new would not be a
    retry. A revision is **planning** -- it is the planner running again with more
    information -- and the planner has always been bounded by the task's contract
    (:meth:`~jarvis.core.tasks.planner.Planner.allowed_tools`), not by its own previous
    output. Holding a revision to the first plan's toolset would mean the first plan
    permanently narrowed the task, so a plan that guessed wrong about *which* tool to use
    could never be corrected -- which is the exact failure this phase exists to remove.

    The ceiling does not move. The contract is the one frozen at ``run()`` entry, it is
    the same ceiling the original plan was held to, and the runner's per-call
    ``_contract_refusal`` enforces it again on every call regardless of what any of this
    returns. A revision can change *which* permitted tool is used; it cannot make a tool
    permitted.

    Without a capability map the contract cannot be applied here at all, so the fallback
    is the narrower recovery bound -- what the task has already declared or called. That
    is fail-closed: no map means less latitude, never more.
    """
    if capabilities is None:
        return plan_toolset(task, known_tools, capabilities=None, contract=contract)
    scope = task.contract if contract is None else contract
    return {
        name
        for name in known_tools
        if scope.allows(capabilities.get(name, Capability.UNCLASSIFIED))
    }


__all__ = [
    "MAX_REVISED_STEPS",
    "RevisionAssessment",
    "assess_revision",
    "propose_revision",
    "revisable_steps",
    "revision_reason",
    "revision_toolset",
    "validate_revision",
]


# --- the criterion-driven trigger (Phase 9D) ----------------------------------------


@dataclass(frozen=True)
class ContinuationAssessment:
    """Whether an unmet criterion warrants more work, and why or why not."""

    allowed: bool
    reason: str
    #: What is still unmet, in JARVIS's own words, for the event and the record.
    outstanding: tuple[str, ...] = ()


def assess_continuation(
    task: Task,
    *,
    max_replans: int,
    max_model_calls: int,
    max_tool_calls: int,
) -> ContinuationAssessment:
    """Decide, deterministically, whether to keep working toward an unmet criterion.

    This is what makes "don't stop until the tests pass" mean something. Phase 9C made
    an unmet criterion decide the *verdict*; this decides whether there is any more
    *work*, and it is the only place in JARVIS where the answer to "should I carry on?"
    is anything other than "is there a step left".

    Every gate is settled before a model is asked anything, and the order matters. The
    refusal checks come first: a user who declined an action, or a policy that refused
    one, has answered the question, and "but the user said don't stop" is precisely the
    argument that must not work. A criterion says what must become true; it never says
    what JARVIS may do to make it true, and a denial is not an obstacle to plan around.

    Then the honest ones: the user has to have asked for this, something has to actually
    be unmet, the budgets have to remain, and -- the one this phase adds -- the last
    attempt has to have changed something. Without that last check, "don't stop until
    the tests pass" would mean running the same failing command until a ceiling was hit,
    which is not persistence, only noise with a budget attached.
    """
    if not task.stop_when_met:
        return ContinuationAssessment(False, "the request set no stopping condition")
    if not task.criteria:
        return ContinuationAssessment(False, "this task has no success criteria")
    if task.status.finished:
        return ContinuationAssessment(False, "the task has already finished")

    # A refusal anywhere in the task ends the question. Checked across every step rather
    # than the most recent one: a denial three steps ago is still a denial, and a
    # criterion-driven continuation is exactly the shape that would otherwise quietly
    # revisit it under a different plan.
    for step in task.steps:
        if step.outcome is Outcome.USER_DENIED:
            return ContinuationAssessment(False, "you declined an action this task needed")
        if step.outcome is Outcome.POLICY_REFUSED:
            return ContinuationAssessment(False, "policy refused an action this task needed")
        if step.outcome is Outcome.UNAUTHORIZED:
            return ContinuationAssessment(
                False, "this needs you to authenticate or grant access"
            )
        if step.outcome is Outcome.CANCELLED:
            return ContinuationAssessment(False, "the task was cancelled")

    outstanding = tuple(c.description for c in unmet(task))
    if not outstanding:
        return ContinuationAssessment(False, "every requirement is already met")

    if task.replans >= max_replans:
        return ContinuationAssessment(
            False,
            f"I reached the limit of {max_replans} attempt(s) at a different approach",
            outstanding,
        )
    if task.model_calls >= max_model_calls:
        return ContinuationAssessment(False, "the task's model-call budget is spent", outstanding)
    if task.tool_calls >= max_tool_calls:
        return ContinuationAssessment(False, "the task's tool-call budget is spent", outstanding)

    # Progress. The previous criterion-driven attempt recorded how far the task had got;
    # if nothing has moved since, another attempt at the same wall is not work.
    digest = criteria_digest(task)
    for record in reversed(task.revisions):
        if record.reason is not RevisionReason.CRITERION_UNSATISFIED:
            continue
        if record.digest == digest:
            return ContinuationAssessment(
                False,
                "trying again changed nothing, so I stopped rather than repeat it",
                outstanding,
            )
        break

    return ContinuationAssessment(True, "a requirement is still unmet", outstanding)


def continuation_brief(task: Task) -> str:
    """What the planner is told about the unmet criteria. Structured, not an instruction.

    The distinction is the point of Phase 9D's boundary. This says *what must become
    true* and *what the evidence currently shows* -- both of them JARVIS's own words
    about JARVIS's own state. It does not say what to do about it, does not quote a tool,
    and does not carry the user's phrasing through as a directive. The planner proposes
    a plan from it; the contract still decides what that plan may reach for, and the
    executor still decides what actually runs.
    """
    lines = ["Requirements not yet met:"]
    for criterion in unmet(task):
        lines.append(f"  - {criterion.description} (status: {criterion.status.value})")
    met = [c for c in task.criteria if c.satisfied]
    if met:
        lines.append("Already established (do not redo these):")
        lines.extend(f"  - {c.description}" for c in met)
    return "\n".join(lines)

"""The one place that decides whether a task may be called COMPLETE.

Phase 9C made a user-stated criterion the gate on completion. Phase 10A's live benchmark
found the gate had a second lock nobody had noticed: seven attempts genuinely repaired a
real project, satisfied the user's own criterion with a real subprocess exit code, and
still ended INCONCLUSIVE -- because the *step* that produced that exit code could not
verify itself, and a step-level verdict was ending the task before the criteria were ever
consulted. Not one attempt that did the work was allowed to say so.

This module states the rule once, deterministically, so that both places which care --
the mid-run terminal check and the final settlement -- ask the same question and get the
same answer. There is no second completion system here; `_settle` still performs the
transition, and this only tells it whether it may.

**What changed, precisely.** A consequential step whose own verification is INCONCLUSIVE
no longer ends the task *when the user stated a criterion and that criterion is satisfied
by trusted evidence*. Nothing is relabelled: the step's verification stays INCONCLUSIVE
on the record and in the event stream, because it is true -- JARVIS could not confirm
that step did what it set out to do.

**What did not change, and must not.** A task with no criteria has nothing to speak for
its objective, so Phase 8E's rule applies to it exactly as before: an unverifiable
consequential step stops it. A command's exit code does not become self-certifying for
arbitrary steps -- it establishes one thing, the criterion the user actually asked for,
through the binding `criteria.py` already performs. And a satisfied criterion overrides
nothing else: not a refusal, not a denial, not an unanswered approval, not a consequential
call left in flight.

The distinction the whole phase turns on:

    "did this step's intended change get independently verified?"   -- step verification
    "has the user's stated objective been shown to be true?"        -- criteria

They are related and they are not the same question. Conflating them cost seven correct
repairs; collapsing them the other way would cost the invariant.

**What each criterion may establish.** The rules live in `criteria.py` and are unchanged
by this phase -- what changed is only that a satisfied criterion is now consulted where it
was being ignored. Stated here because this module is what lets them carry a task, and
that makes their limits worth reading in one place:

===================== ================================================================
COMMAND_SUCCEEDED     `exit_code == 0` and `timed_out` false, from a *single*
                      `run_command`/`run_task` call whose own `command` fact equals the
                      target. Establishes that the named command succeeded -- which is
                      the objective when the user's condition was "until the tests
                      pass", and is not a claim about anything else the run may have
                      touched.
FILE_EXISTS/ABSENT    An `exists` fact bound to that path, from a filesystem tool that
                      declares one. A genuine post-state observation.
WORK_PREPARED         `staged_count` from `assignment_stage_to_drive`. Establishes
                      PREPARED and never SUBMITTED: the `submitted` field is deliberately
                      not consulted, because a criterion satisfiable by submission would
                      turn "prepare it" into "send it".
===================== ================================================================

All four read declared facts filtered to `ok and not stale`, so nothing a model wrote,
nothing a tool said in prose, and nothing observed in a previous process can satisfy any
of them.
"""

from __future__ import annotations

from typing import Any

from jarvis.core.tasks.criteria import unmet
from jarvis.core.tasks.state import (
    ApprovalState,
    Outcome,
    StepStatus,
    TaskStatus,
    VerificationState,
)

#: Step outcomes that no amount of objective evidence may complete over. A refusal and a
#: denial are answers, not obstacles: the user said no, or policy said no, and a task that
#: reported success anyway would be reporting success at having been stopped.
_UNRESOLVED_REFUSALS = (Outcome.USER_DENIED, Outcome.POLICY_REFUSED, Outcome.UNAUTHORIZED)


def objective_proven(task: Any) -> bool:
    """Whether the user's own stated conditions have all been shown to hold.

    False when the user stated no condition -- not because nothing was achieved, but
    because nothing was *claimed*, and there is then no objective-level proof to weigh
    against a step that could not verify itself.

    Reads only settled criterion state, which `evaluate_criteria` derives from declared
    facts filtered to this run. It parses no prose, consults no model, and looks at no
    step's own account of itself.
    """
    required = [c for c in task.criteria if c.required]
    if not required:
        return False
    return all(
        c.status is VerificationState.VERIFIED and c.evidence for c in required
    )


def blocks_completion(task: Any) -> str:
    """Why this task may not be called COMPLETE, or ``""`` when it may.

    Deterministic, and ordered so the returned sentence names the *most serious* reason
    rather than the first one found. The sentence is JARVIS's own and is safe to show: it
    is built from statuses and from criterion descriptions, which came from the user's own
    words, and never from tool output.

    Callers must settle the criteria immediately before asking (Phase 10B.8) -- a verdict
    computed against evidence that has since been superseded is not a verdict.
    """
    # Already finished as something else. Nothing below can talk a cancelled or blocked
    # task into completion; this is defence in depth, since the runner only settles a
    # task whose status is not yet finished.
    status = getattr(task, "status", None)
    if isinstance(status, TaskStatus) and status.finished and status is not TaskStatus.COMPLETE:
        return f"the task already ended as {status.value}"

    return incomplete_reason(task)


def incomplete_reason(task: Any) -> str:
    """What in the *work* keeps this task from being called complete, or ``""``.

    The same judgement as :func:`blocks_completion`, minus the guard on the task's own status --
    so it can also be asked of a task that has already finished, which is how a report says *why*
    a run ended INCONCLUSIVE rather than only that it did. Built from statuses, step ids and the
    user's own criterion text; never from a tool's output or the model's prose.
    """
    # Nothing here is overridden by evidence of any kind: not by a satisfied criterion
    # (Phase 10B) and not by an earlier step that worked. A refusal, a denial, an unanswered
    # approval, an action left in flight and a step still running are not obstacles that more
    # success elsewhere can outweigh.
    #
    # Phase 10B scoped these four to tasks that carry criteria, and said why: making a policy
    # refusal newly fatal to a task that stated no condition changed documented behaviour that
    # phase was not asked to revisit -- "a task that read three folders and was refused a
    # fourth has not failed". Phase 15's final gate revisited it, and the answer is the
    # opposite one. That task read three folders and was *refused* a fourth; calling it
    # COMPLETE reports a finished job to someone who asked for four. It is INCONCLUSIVE:
    # the work that happened stays on the record and is described, and "done" is not said.
    for step in task.steps:
        if step.outcome in _UNRESOLVED_REFUSALS:
            return _refusal_sentence(step.outcome)

    for step in task.steps:
        if step.approval is ApprovalState.REQUIRED:
            return "something in this task is still waiting for you to approve it"

    for step in task.steps:
        # A call committed to durable state and never settled: the process may have
        # acted. Completing over it would be claiming an outcome for an action whose
        # result nobody ever saw.
        if step.pending_call:
            return "an action was started and its result was never established"

    for step in task.steps:
        if step.status is StepStatus.RUNNING:
            return "a step is still running"

    outstanding = unmet(task)
    if outstanding:
        shown = "; ".join(c.description for c in outstanding[:3])
        return f"I could not confirm that {shown}"

    if not _required(task) and not _did_anything(task):
        # Phase 11B. A task whose request states no checkable condition used to complete
        # the moment its plan ran out of steps -- and "the plan finished" was reported to
        # the user as "the objective was achieved", which are not the same claim.
        #
        # Phase 11A caught it live in its plainest form. Asked to download release notes
        # with no network available, the agent planned one step -- *ask the user which
        # project* -- answered in prose, called nothing, and the task was reported
        # COMPLETE with the turn a success. Nothing had been observed, nothing changed,
        # nothing established.
        #
        # The rule is drawn at the narrowest honest place: a planned task that called no
        # tool at all did not do anything, whatever it said about it. An informational
        # task still completes exactly as before -- it reads something, and reading is
        # doing. A search that ran and matched nothing still completes, because running it
        # is what established the absence.
        #
        # A stronger version of this rule -- requiring some step to have *verified* --
        # was tried first and rejected: it also failed every task whose tools declare no
        # evidence fields, which is a statement about a tool's declaration rather than
        # about whether the work happened. That would have been a much larger behavioural
        # change than the defect warranted.
        #
        # Phase 15 final-gate review: when a step did fail, say which -- "nothing was done" is
        # true, and a report that has to name what did not finish needs the step as well.
        failed = _unresolved_step(task)
        tail = f"; also {failed}" if failed else ""
        return f"I did not actually do anything, so I cannot call that finished{tail}"

    # Phase 15 final gate. Everything above asks whether the task *did* something, which a
    # successful read answers for the whole plan. This is the question it was standing in for:
    # did every step the plan needed *deliver*? Only an objective the user's own criteria have
    # proven can say a step was optional -- nothing else tells JARVIS which steps mattered, so
    # a plan step is a required step, and no earlier success can stand in for it.
    if not objective_proven(task):
        # Both are said when both are true: a run cut short with one step failed and another
        # never started owes the user both facts, and the first alone reads as the whole story.
        owed = [reason for reason in (_unresolved_step(task), unfinished_plan(task)) if reason]
        if owed:
            return "; also ".join(owed)

    return ""


def _required(task: Any) -> list[Any]:
    return [c for c in task.criteria if c.required]


def _did_anything(task: Any) -> bool:
    """Whether this task established a single fact about state.

    Phase 11B drew this line at `tools_called`: a step that answered in prose has an
    empty list no matter how confidently it describes what it did. Phase 11C found a
    live gap in that line -- a no-criterion task whose only consequential step failed
    outright (`create_directory: already exists`) still reached COMPLETE, having
    accomplished nothing, because `tools_called` records that a call was *attempted*,
    not that it produced anything.

    Requiring the call to have `ok=True` was tried next and reverted: `run_task` ties
    `ok` to the *command's own* exit code, so "ran the tests, they failed" and "tried to
    create a folder that already exists" both produced `ok=False` evidence and were
    indistinguishable at that layer -- and the stricter check broke exactly the case
    Phase 9C protects on purpose, where an honest failing-test report must still
    complete a task with no stopping condition.

    Phase 11D closes the gap those two versions couldn't, by asking two questions
    instead of one: *did the call succeed*, or failing that, *did it still establish a
    fact*. A call is ``ok`` for an ordinary read regardless of whether the tool declares
    any structured field -- `search_classroom` returning nothing is still `ok=True`,
    which is why the first version of this fix (checking only `item.facts`) broke that
    case live: an informational task's read tool routinely declares no
    `evidence_fields` at all, so it never contributes a fact, only a successful call.
    `evidence_for()` now extracts a tool's declared fields from its own `data`
    regardless of `ok`, because `run_task`/`run_command` write
    `command`/`exit_code`/`timed_out` into `data` whether the command passed or failed --
    so a failing test run is `ok=False` but still carries a fact, which is what keeps it
    on the true side of `or`. A write tool's failure path uses `ToolResult.failure()`,
    which structurally cannot carry `data` at all, so `create_directory: already exists`
    is `ok=False` and carries no fact, landing on the false side -- exactly the case
    Phase 11C found live. Neither half alone drew the line correctly; together they
    match every case this phase traced.

    This does not close every way a task can look busy and prove nothing. A read tool
    that succeeds at something irrelevant to what was actually asked still satisfies
    this check, because nothing here binds a call to the objective -- recorded as an
    open Phase 11D finding, not solved here.
    """
    return any(item.ok or item.facts for step in task.steps for item in step.evidence)


def _unresolved_step(task: Any) -> str:
    """The first plan step that did not deliver and that nothing repaired, as a sentence.

    Judged per *plan* step, with its recoveries: a recovery is the system's own bounded second
    attempt at the same step, so a step it repaired is no longer a fault, and one it did not is
    still the original's. Recovery steps are never judged on their own -- an original that
    failed and a recovery that also failed are one unresolved step, not two.

    The sentences are built from step ids and from the outcome's own name, never from a tool's
    output or the model's prose.
    """
    for step in task.steps:
        if step.recovers:
            continue
        trouble = _standing_trouble(task, step, depth=0)
        if trouble:
            return f"step [{step.step_id}] {trouble}"
    return ""


#: A revision can introduce steps that are themselves revised. Two replans is the runner's own
#: default ceiling; this only has to be finite so a malformed, self-referencing record cannot
#: recurse -- it is not a policy.
_MAX_SUPERSESSION_DEPTH = 4


def _standing_trouble(task: Any, step: Any, *, depth: int) -> str:
    """What is still wrong with this plan step after everything done to repair it, or ``""``.

    A step's trouble is settled if the system's own bounded second attempt delivered (a
    recovery step, see :func:`_repairs`), or if the plan was revised *because of this step* and
    every step the revision introduced then ran to the end and one of them repaired it. The
    second is Phase 9B's adaptation: "ran the tests at the assumed path -- failed; found the real
    path; ran them there -- passed" is one finished task, and the first step's failure is
    history, not a verdict.

    Only a revision triggered by *this* step counts, and only if it introduced steps that really
    ran: an unrelated success elsewhere in the plan repairs nothing. For a step that had to
    change something, the repair must be a verified change to the same target; what this still
    cannot judge is whether that change has the *content* the step wanted -- which is why the
    assignment path still checks every requirement against the files.
    """
    trouble = _trouble(task, step)
    if not trouble:
        return ""
    if any(_repairs(step, r) for r in task.recoveries_of(step.step_id)):
        return ""
    if depth < _MAX_SUPERSESSION_DEPTH and _superseded(task, step, depth):
        return ""
    return trouble


def _superseded(task: Any, step: Any, depth: int) -> bool:
    """Whether an accepted revision triggered by ``step`` did, in full, what ``step`` could not.

    Every step the revision introduced must have run to the end without trouble of its own --
    and, when ``step`` had to change something, one of them must have made *that* change and
    verified it (:func:`_repairs`). A revision that only reads, or writes somewhere else, has
    re-planned around the failure rather than repaired it, and the failure still stands.
    """
    for revision in task.revisions:
        if not revision.accepted or revision.step_id != step.step_id or not revision.introduced:
            continue
        introduced = [task.step(step_id) for step_id in revision.introduced]
        if any(item is None or not item.status.finished for item in introduced):
            continue
        if any(_standing_trouble(task, item, depth=depth + 1) for item in introduced):
            continue
        if any(_repairs(step, item) for item in introduced):
            return True
    return False


def _trouble(task: Any, step: Any) -> str:
    """What is wrong with this one step, or ``""`` when nothing is.

    Not "every step must succeed". A step that searched and found nothing is a finding; a step
    that read what it was asked to read is fine whether or not anything could confirm it; a step
    whose command honestly reported a failing result delivered that result. What counts is a step
    that was *supposed to change something* and cannot be shown to have, or that did not run to
    the end.
    """
    status = step.status
    if status is StepStatus.FAILED:
        if _is_a_finding(task, step):
            return ""
        return {
            Outcome.TRANSIENT: "was cut short by a provider error",
            Outcome.TOOL_ERROR: "failed",
            # Never "failed": a consequential call that ran out of time may have taken effect.
            Outcome.TIMED_OUT: "did not finish in time, so whether it took effect is unknown",
        }.get(step.outcome, "was refused or failed")
    if status is StepStatus.BLOCKED:
        return "is blocked and needs you"
    if status is StepStatus.SKIPPED and step.verify_required:
        # A planned change that never ran -- its dependency produced nothing to work from.
        # Skipping is right (running it would invent its input); calling the task complete
        # over it is not. The runner marks only steps whose *plan* was to change something
        # (`TaskRunner._plans_a_change`), so a skipped read stays what it was: nothing owed.
        # `step.error` is JARVIS's own sentence ("s1 produced no result to work from").
        because = f" ({step.error})" if step.error else ""
        return f"was never run{because}, so the change it planned was not made"
    if status is StepStatus.EMPTY and step.verify_required:
        return "was meant to change something and nothing shows that it did"
    if status is StepStatus.DONE:
        if step.verification is VerificationState.FAILED:
            return "did not do what it set out to do"
        if step.verify_required and step.verification is VerificationState.INCONCLUSIVE:
            return "ran but could not be confirmed to have worked"
    return ""


def _is_a_finding(task: Any, step: Any) -> bool:
    """Whether a failed step's failure is itself what it observed.

    `run_task`/`run_command` write the command's own exit code into `data` whether it passed or
    failed, and declare it through `evidence_fields_on_failure` -- the one place a failed call may
    still establish a fact (Phase 11D). A step whose *every* failed call carries such a fact ran
    something and reported how it went: "the tests fail" is a true answer to "run the tests". A
    failed write has no data to carry and so can never qualify, and neither can a step that was
    refused, denied or cut short -- those are not outcomes of the thing it tried.

    Two further conditions since the Phase 15 final gate. The failed calls must be configured
    *checks* (`declares_a_check`). And nothing in the task may have changed state before them
    (`_changed_before`): a check that fails *after* the task edited, wrote or built something is
    no longer only a report -- it is evidence that the change does not work, and calling the
    task complete would read as "done" over a failing result. A check that fails *first* --
    "run the tests, then fix what fails" -- is still the finding the rest of the plan works from.
    """
    if step.outcome is not Outcome.TOOL_ERROR:
        return False
    failed = [item for item in step.evidence if not item.ok]
    if not failed or not all(declares_a_check(item.facts) for item in failed):
        return False
    return not _changed_before(task, step)


def _changed_before(task: Any, step: Any) -> bool:
    """Whether a successful state change happened earlier in the task than ``step``'s first
    failed call. A passing configured check is not a change; anything else that changed state
    and succeeded -- a write, an edit, a non-check command such as a build -- is.

    Order is the order of ``task.steps`` (recoveries sit straight after the step they recover,
    a revision's steps after everything that ran), then the order of calls inside ``step``.
    """
    for other in task.steps:
        items = list(other.evidence)
        if other is step:
            first_failure = next((i for i, item in enumerate(items) if not item.ok), len(items))
            items = items[:first_failure]
        if any(_is_a_change(item) for item in items):
            return True
        if other is step:
            return False
    return False


def _is_a_change(item: Any) -> bool:
    return bool(item.ok and item.changes_state and not declares_a_check(item.facts))


def findings_note(task: Any) -> str:
    """A sentence naming every failed check that a COMPLETE task is standing on, or ``""``.

    The explicit half of the `check` rule: a task allowed to complete *because* a check's
    failure was the finding must say so in JARVIS's own words, so "the check ran and reported
    failing tests" can never be read as "what it checks works". Built from the call's declared
    `command` (a configured task name) and `exit_code` facts -- never from what the command
    printed or what the model wrote.
    """
    shown: list[str] = []
    for step in task.steps:
        if step.status is not StepStatus.FAILED or not _is_a_finding(task, step):
            continue
        for item in step.evidence:
            if item.ok:
                continue
            name = next((f.value for f in item.facts if f.key == "command"), "") or item.tool
            code = next((f.value for f in item.facts if f.key == "exit_code"), "?")
            entry = f"the '{name}' check ran and reported failure (exit code {code})"
            if entry not in shown:
                shown.append(entry)
    if not shown:
        return ""
    return (
        "Note: " + "; ".join(shown[:3]) + ". That result is what was reported -- it is not "
        "a sign that what the check covers works."
    )


def declares_a_check(facts: Any) -> bool:
    """Whether a call's own declared facts say it ran a diagnostic command (`TaskRule.check`).

    Phase 15 final gate. An exit code alone used to be enough to make a failed command a
    finding, which excused a failed install exactly as it excused a failing test run -- both
    report their exit code. Only configuration can tell them apart, so the call must also
    carry ``check=true``, which `run_task` copies from the task's configured rule. Nothing a
    command prints can set it, and a tool that declares no such field never qualifies.
    """
    return any(fact.key == "check" and fact.value == "true" for fact in facts)


def _repairs(original: Any, candidate: Any) -> bool:
    """Whether ``candidate`` (a recovery, or a step a revision introduced) did what ``original``
    could not.

    Phase 15 final-gate review. This used to ask only "did the candidate finish without
    trouble?", and the candidate's own trouble is judged from *its own* calls -- so a recovery
    for a failed write that merely read the file was a DONE gather step, and the failed write
    counted as repaired: the task completed and nothing had been written.

    For an ``original`` that had to change something (``verify_required`` -- set from the
    state-changing tools it called, or from the change it planned and never made) the candidate
    must have:

    * changed state itself -- a read cannot stand in for a write;
    * been VERIFIED -- by a declared fact bound to its target, not merely "not failed";
    * aimed at the original's own target. A recovery is created carrying the original's
      ``expected_target`` (`recovery_step_for`), so its verification can only succeed against
      that target; a revision's steps set their own, and must match. An original with no
      recorded target cannot be shown to have been repaired by anything -- no target is
      invented for it, and the failure stands.

    An original that only had to read is repaired by a candidate that finished cleanly *and made
    a successful call*: there is nothing a second read could have done to the world, but a step
    that answered in prose has read nothing.
    """
    if candidate.status is not StepStatus.DONE:
        return False
    if candidate.verification is VerificationState.FAILED:
        return False
    if not original.verify_required:
        # A failed read is repaired by a read that worked -- which means a call that returned.
        # A step that called nothing and answered in prose has read nothing (review finding:
        # "the note is unavailable" was counting as the repair of the failed read).
        if not any(item.ok for item in candidate.evidence):
            return False
        return not (
            candidate.verify_required and candidate.verification is VerificationState.INCONCLUSIVE
        )
    return (
        candidate.verify_required
        and candidate.verification is VerificationState.VERIFIED
        and bool(original.expected_target)
        and candidate.expected_target == original.expected_target
    )


def unfinished_plan(task: Any) -> str:
    """A sentence naming steps that never ran, or "" when nothing is owed.

    A task may be called complete when its objective is *proven* (the user's own criteria,
    satisfied by trusted evidence -- Phases 10B/11C) or when the plan simply finished. A run
    that stops with a step still pending or running, and nothing proven, has not finished
    its plan, whatever else succeeded before it. JARVIS's own sentence, built from step ids
    only -- never from a tool's output or a model's prose.

    It lived in the runner until Phase 15's final gate. It belongs here because the *answer to
    "may this be COMPLETE?"* must be one function: two callers each remembering to also ask the
    unfinished-plan question is how a third path forgets.
    """
    if objective_proven(task):
        return ""
    unfinished = [step.step_id for step in task.pending_steps]
    if not unfinished:
        return ""
    shown = ", ".join(unfinished[:3]) + (" and more" if len(unfinished) > 3 else "")
    noun = "step" if len(unfinished) == 1 else "steps"
    return f"the plan did not finish: {noun} {shown} never ran"


def _refusal_sentence(outcome: Outcome) -> str:
    if outcome is Outcome.USER_DENIED:
        return "you declined part of this, so I am not calling it done"
    if outcome is Outcome.UNAUTHORIZED:
        return "part of this needs an account I am not signed in to"
    return "part of this was not permitted, so I am not calling it done"


def step_verdict_is_terminal(task: Any, step: Any) -> bool:
    """Whether a consequential step's unverifiable outcome should end the whole task.

    The Phase 10A fix, stated positively: it should, *unless* the user named what success
    means and that has been independently shown. Then the step's own uncertainty is real
    and recorded, and it is no longer the last word on whether the objective happened.

    Every other reason to stop still stops: this only asks about the one branch, and only
    after `blocks_completion` agrees nothing else is outstanding.
    """
    if not objective_proven(task):
        return True
    return bool(blocks_completion(task))


__all__ = [
    "blocks_completion",
    "declares_a_check",
    "findings_note",
    "incomplete_reason",
    "objective_proven",
    "step_verdict_is_terminal",
    "unfinished_plan",
]

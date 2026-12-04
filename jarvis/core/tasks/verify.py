"""Deciding whether a step actually did what it claims.

Verification answers one question: *do we have sufficient evidence that this step's
outcome happened?* -- not "does the model think it looks fine", and not "did something
JARVIS read happen to contain the word confirmed".

**The Phase 8E invariant: untrusted content is not verification evidence.**

Phase 6C graded evidence by reading text. A regex over `ToolResult.content` looked for
"confirmed", "was submitted", "has been", "was created"; any tool whose output contained
one produced a confirming signal. Since `content` is routinely a web page, an email
body, a Classroom brief, a file's contents or the model's own sentence, a hostile
document could assert that JARVIS had done something and be believed. It also trusted
any `data` key called `id` or `state` as proof of a change, and decided which tools were
independent read-backs by substring-matching their names.

All three are gone. Evidence now comes only from
:mod:`jarvis.core.tasks.evidence`, which reads *declared* fields a tool computed itself
and binds each one to the identity the call named. The hierarchy, strongest first:

1. **structured** -- the acting tool declared and returned a field about the thing it
   changed, and that field is bound to the target the step intended
2. **readback** -- a separate tool that independently observes state declared a field
   confirming the same target
3. **observation** -- a call succeeded and returned something, but declared nothing.
   Never sufficient for a state change; enough only for a read-only gather step
4. **vision** -- reserved for the Phase 5 inconclusive branch, and it cannot overturn a
   conclusive deterministic verdict
5. **model assertion** -- never evidence. A model saying "I submitted it" is a claim
   about the world made by the thing whose claim is in question

A consequential step whose postcondition cannot be established is INCONCLUSIVE, never
SUCCESS, and the runner does not retry it -- an action whose outcome is unknown must not
be repeated.

Nothing here calls a model, nothing here reads raw tool output, and nothing here can
grant a capability, approve an action or alter a task's contract.
"""

from __future__ import annotations

from jarvis.core.tasks.evidence import EvidenceGrade
from jarvis.core.tasks.state import (
    EvidenceItem,
    EvidenceKind,
    Outcome,
    Step,
    StepStatus,
    Task,
    Verification,
)

#: Grades that can establish that something happened. `OBSERVATION` is deliberately
#: absent: "a call succeeded and returned bytes" is not a fact about the postcondition.
CONFIRMING_GRADES = frozenset({EvidenceGrade.STRUCTURED, EvidenceGrade.READBACK})


def verify_step(step: Step, task: Task) -> Verification:
    """Weigh a completed step's evidence into a verdict. Deterministic.

    A step that ended EMPTY is not "failed to verify" -- an empty search is a true
    result. A step that ended FAILED verifies ``failed``. The interesting case is DONE,
    and it splits on whether the step did anything consequential: a gather step is
    satisfied by having gathered, a state change has to be shown.
    """
    if step.status is StepStatus.FAILED:
        return Verification(
            status="failed",
            evidence_kind=EvidenceKind.TOOL_NATIVE,
            evidence=step.error[:120] or "a tool call failed",
            confidence=0.95,
        )
    if step.status is StepStatus.BLOCKED:
        return Verification(
            status="blocked",
            evidence_kind=EvidenceKind.TOOL_NATIVE,
            evidence=step.error[:120] or "needs a person to act",
            confidence=0.9,
        )
    if step.status is StepStatus.EMPTY:
        if not step.tools_called:
            # Phase 15 finding. "The search ran and returned nothing" is a true statement
            # about an empty search and a false one about a step in which no tool ran at
            # all. The runner settles a step that *planned a state change* and called no
            # tool as EMPTY -- narration is not action (Phase 10A) -- and marks it
            # `verify_required`; a read step that merely *says* it found nothing lands
            # here too (live trace 2). Either was recorded, published and printed as
            # verified. Text is not evidence: with no tool having run, the honest verdict
            # is that it cannot be confirmed.
            meant = "change something" if step.verify_required else "find something"
            return Verification(
                status="inconclusive",
                evidence=(
                    f"this step was meant to {meant} but no tool call was made, "
                    "so nothing confirms that it happened"
                ),
            )
        return Verification(
            status="success",
            evidence_kind=EvidenceKind.TOOL_NATIVE,
            evidence="the search ran and returned nothing",
            confidence=0.9,
        )
    if step.status is not StepStatus.DONE:
        return Verification(status="inconclusive", evidence="the step did not complete")

    ok_calls = [e for e in step.evidence if e.ok]
    expected = step.expected_target

    # 1. Structured: the acting tool's own declared field about the thing it changed.
    #    `_binds` is what stops a change to a different file or resource from counting.
    native = _first(
        ok_calls,
        lambda e: e.grade is EvidenceGrade.STRUCTURED and _binds(e, expected),
    )
    if native is not None:
        return Verification(
            status="success",
            evidence_kind=EvidenceKind.TOOL_NATIVE,
            evidence=_describe(native),
            confidence=0.95,
        )

    # 2. Read-back: a tool that independently observes state declared a field about the
    #    same target. Weaker than the acting tool's own fact, still deterministic.
    readback = _first(
        ok_calls,
        lambda e: e.grade is EvidenceGrade.READBACK and _binds(e, expected),
    )
    if readback is not None:
        return Verification(
            status="success",
            evidence_kind=EvidenceKind.STATE_READBACK,
            evidence=_describe(readback),
            confidence=0.85,
        )

    # 3. Nothing structured. What happens next depends entirely on whether this step
    #    changed anything -- and that is the whole of the Phase 8E decision.
    if step.verify_required:
        # A consequential step. There is no weaker tier for it: no phrase in a page, no
        # sentence from the model, and no unrelated successful read can stand in for a
        # fact about the change. The runner treats this as terminal and does not retry.
        return Verification(
            status="inconclusive",
            evidence=(
                "this step changed state but nothing structured confirms it: "
                + (
                    f"no declared evidence matched {expected}"
                    if expected
                    else "the tools it called declare no verifiable post-state"
                )
            ),
        )

    if any(not e.ok for e in step.evidence):
        return Verification(
            status="inconclusive",
            evidence="a tool call failed and no other evidence confirms the outcome",
        )

    # 4. A read-only gather step. It is satisfied by having gathered: a declared reader
    #    succeeded and the step produced an answer from it. This asserts nothing about
    #    state having changed -- it cannot, because `verify_required` is false -- so the
    #    weaker basis is sound here in a way it never was for a consequential step.
    gathered = _first(ok_calls, lambda e: e.reads_state and _returned_data(e.signal))
    if gathered is not None and step.result:
        return Verification(
            status="success",
            evidence_kind=EvidenceKind.TOOL_NATIVE,
            evidence=f"{gathered.tool} returned data the step used",
            confidence=0.7,
        )

    return Verification(
        status="inconclusive",
        evidence="the step ran but nothing confirms the outcome happened",
    )


def _first(items: list[EvidenceItem], predicate) -> EvidenceItem | None:  # type: ignore[no-untyped-def]
    return next((item for item in items if predicate(item)), None)


def _binds(item: EvidenceItem, expected: str) -> bool:
    """Whether this evidence is about the thing the step meant to act on.

    With no expected target the step never named one, so nothing can be bound to it and
    the evidence does not count -- an unaddressed change is exactly the case where "it
    worked" and "something worked" are indistinguishable.
    """
    if not expected:
        return False
    return any(fact.target == expected for fact in item.facts)


def _describe(item: EvidenceItem) -> str:
    facts = ", ".join(fact.describe() for fact in item.facts[:3])
    return f"{item.tool}: {facts}" if facts else item.tool


def _returned_data(signal: str) -> bool:
    return signal.startswith("returned ") and "nothing" not in signal


def maps_to(status: str) -> str:
    """VerificationStatus value -> VerificationState value, for `Step.verification`."""
    return {
        "success": "verified",
        "failed": "failed",
        "blocked": "failed",
        "inconclusive": "inconclusive",
    }.get(status, "inconclusive")


def step_is_consequential(step: Step, *, risky_tools: frozenset[str]) -> bool:
    """Whether this step changed state, so its verification has to show that it did.

    Two independent reasons, either of which is enough. A tool the executor treats as
    CONFIRM-or-above is consequential because a human was asked about it; a tool that
    declared ``changes_state`` is consequential because it said so. Keeping both means
    neither a missing declaration nor a low risk level alone can quietly downgrade a
    state change into a gather step.
    """
    if any(name in risky_tools for name in step.tools_called):
        return True
    return any(item.changes_state for item in step.evidence)


def recovery_reason(step: Step) -> str:
    """Why a completed step warrants a bounded recovery attempt, or "" if it does not."""
    if step.status is StepStatus.EMPTY:
        return "empty result"
    if step.status is StepStatus.FAILED and step.outcome is Outcome.TRANSIENT:
        return "transient failure"
    if step.status is StepStatus.FAILED and step.outcome is Outcome.TOOL_ERROR:
        return "tool error"
    if (
        step.status is StepStatus.DONE
        and step.verification_detail is not None
        and step.verification_detail.inconclusive
        and step.verify_required
    ):
        return "verification inconclusive"
    return ""


__all__ = [
    "CONFIRMING_GRADES",
    "maps_to",
    "recovery_reason",
    "step_is_consequential",
    "verify_step",
]

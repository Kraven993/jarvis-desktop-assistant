"""How a turn ended, in the five words a user actually needs.

JARVIS already knew the difference internally. :class:`~jarvis.core.tasks.state.TaskStatus`
has carried COMPLETE, FAILED, BLOCKED, INCONCLUSIVE and CANCELLED since Phase 6C, and
`verify_step` works hard to be willing to say INCONCLUSIVE rather than claim success. But
that distinction stopped at the task: `AgentResult` carried only ``error: str | None``, so
by the time a turn reached the console or the desktop the five had collapsed into two, and
a surface had no way to tell "I could not confirm it worked" from "it failed".

This module is the missing half-inch of wiring, not a new taxonomy. It maps the statuses
that already exist onto the turn, so every surface can say the same true thing.

**Why this is not cosmetic.** The three non-success outcomes mean genuinely different
things to the person reading them:

* FAILED -- it did not happen, and JARVIS knows that. Try again, or try differently.
* BLOCKED -- something needs a human: a sign-in, a CAPTCHA, a policy, an approval that
  was declined. Retrying changes nothing until the person acts.
* INCONCLUSIVE -- it may have happened. **Do not retry a consequential action on this
  outcome**; that is the whole reason the state exists, and the reason a resumed task
  refuses to repeat an in-flight consequential call (Phase 8, F-2).

Collapsing those into "something went wrong" is how an assistant ends up sending an email
twice.

Nothing here decides anything. The outcome is read from state the task system already
settled; it is a label on a finished turn, never an input to one.
"""

from __future__ import annotations

from enum import StrEnum


class TurnOutcome(StrEnum):
    """How a turn ended. One of exactly five, for every route."""

    SUCCESS = "success"
    """It happened, and JARVIS has grounds to say so."""

    FAILED = "failed"
    """It did not happen. A tool refused, a provider broke, a file was missing."""

    BLOCKED = "blocked"
    """Stopped by something only a person can clear -- a sign-in, a CAPTCHA, a policy,
    a declined approval. Retrying without the person changes nothing."""

    INCONCLUSIVE = "inconclusive"
    """It may have happened and could not be confirmed. Never retried automatically."""

    CANCELLED = "cancelled"
    """The user stopped it. Not a fault, and not reported as one."""

    @property
    def ok(self) -> bool:
        """Whether the turn did what was asked. Only SUCCESS qualifies.

        INCONCLUSIVE is deliberately not ok: a turn that cannot establish what it did
        has not established success, and a caller that treats "probably" as "yes" is the
        failure this distinction exists to prevent.
        """
        return self is TurnOutcome.SUCCESS

    @property
    def needs_the_user(self) -> bool:
        """Whether the next move is the person's rather than JARVIS's."""
        return self in (TurnOutcome.BLOCKED, TurnOutcome.INCONCLUSIVE)


#: Task status value -> how the turn that ran it ended. Keyed by the string rather than
#: the enum so this module does not import the task system: a turn can end without a task
#: ever existing, and the dependency would be backwards.
_FROM_TASK_STATUS: dict[str, TurnOutcome] = {
    "complete": TurnOutcome.SUCCESS,
    "failed": TurnOutcome.FAILED,
    "blocked": TurnOutcome.BLOCKED,
    "inconclusive": TurnOutcome.INCONCLUSIVE,
    "cancelled": TurnOutcome.CANCELLED,
}


def outcome_for_task(status: str, *, has_answer: bool) -> TurnOutcome:
    """How a turn ended, given the status its task settled on.

    An unfinished status -- a task still EXECUTING or VERIFYING when the runner returned
    -- means the run stopped without settling, which is a budget exhaustion or an
    unhandled stop. That is reported as INCONCLUSIVE rather than FAILED when there is an
    answer to show, because steps did run and some of them may have changed something;
    claiming failure would be as unfounded as claiming success.
    """
    settled = _FROM_TASK_STATUS.get(status)
    if settled is not None:
        return settled
    return TurnOutcome.INCONCLUSIVE if has_answer else TurnOutcome.FAILED


#: What a surface says about a non-success turn, in front of the answer JARVIS gives.
#: Fixed strings: a label about the *shape* of the outcome is JARVIS's own words, and
#: must not be assembled from a task's prose or a tool's output.
_LABELS: dict[TurnOutcome, str] = {
    TurnOutcome.FAILED: "Couldn't do that",
    TurnOutcome.BLOCKED: "Needs you",
    TurnOutcome.INCONCLUSIVE: "Not confirmed",
    TurnOutcome.CANCELLED: "Stopped",
}


def label_for(outcome: TurnOutcome) -> str:
    """A short human label, or "" for SUCCESS.

    SUCCESS is deliberately unlabelled. An assistant that announces "Success:" before
    every answer is an assistant nobody reads; the label earns its place only when the
    answer would otherwise be mistaken for one.
    """
    return _LABELS.get(outcome, "")


__all__ = ["TurnOutcome", "label_for", "outcome_for_task"]

"""One bounded alternative when a step fails, empties, or cannot be verified.

Recovery is a narrow privilege, and this module is where the narrowness lives.

**It never widens authority.** A recovery proposal is model output, so it is *data*: the
objective and tool list it suggests pass exactly the checks a plan step passes, plus a
stricter one -- the tools must be within what this task's plan was already about
(:func:`~jarvis.core.tasks.planner.plan_toolset`). A proposal naming a new tool, an
unknown tool, or a tool outside that set is rejected, audited, and does not run.

**It never routes around a refusal.** :func:`assess` returns ``allowed=False`` for
``USER_DENIED``, ``POLICY_REFUSED`` and ``UNAUTHORIZED`` before any model is asked. A
human's "no" is an answer, not an obstacle, and a policy refusal is the executor's
decision, not a puzzle to solve.

**It is bounded three ways at once.** Per task (``max_recovery_attempts``), per step
(``max_step_attempts``), and by the hard model-call and tool-call ceilings. Any one
reached stops recovery cleanly.

The executed alternative runs through the runner's ordinary ``_run_step`` -- the same
``ToolExecutor``, the same confirmation broker, the same audit. Recovery changes *what
JARVIS tries*, never *what it is allowed to do*.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from jarvis.core.permissions.capability import Capability
from jarvis.core.tasks.contract import TaskContract
from jarvis.core.tasks.planner import plan_toolset, validate_recovery_step
from jarvis.core.tasks.state import Outcome, Step, StepStatus, Task
from jarvis.core.tasks.structured import ask_structured
from jarvis.core.tasks.verify import recovery_reason
from jarvis.providers.llm.protocol import LLMProvider, Message

log = logging.getLogger("jarvis.tasks.recovery")

_JSON = re.compile(r"\{.*\}", re.DOTALL)

_PROPOSE_SYSTEM = """\
You are the recovery component of JARVIS. A step of a task did not succeed. Propose ONE \
alternative step that might work, using only the tools listed as available.

Legitimate alternatives:
- broaden or rephrase a search
- search a different field with information already gathered
- read back a state to confirm whether a change happened
- use a course, id or name already known from an earlier step

You must NOT:
- invent facts, assignments, file names or results
- propose a step that writes, sends, submits, deletes or modifies anything
- propose a tool that is not in the available list
- propose more than one step

Answer with a single JSON object and nothing else:
{"objective": "...", "tools": ["tool_name"]}

If no legitimate alternative exists, answer: {"objective": "", "tools": []}
"""


@dataclass(frozen=True)
class RecoveryAssessment:
    """Whether a step's failure is worth -- and safe -- to recover from."""

    allowed: bool
    reason: str


def assess(
    step: Step,
    task: Task,
    *,
    max_recovery_attempts: int,
    max_step_attempts: int,
    max_tool_calls: int,
    max_model_calls: int,
) -> RecoveryAssessment:
    """Decide, deterministically, whether recovery may be attempted for this step.

    Every "no" here is checked before a model is asked anything, so a refused or denied
    action never reaches the point of proposing a way around it.
    """
    if step.outcome is Outcome.USER_DENIED:
        return RecoveryAssessment(False, "the user declined this action")
    if step.outcome is Outcome.POLICY_REFUSED:
        return RecoveryAssessment(False, "policy refused this action")
    if step.outcome is Outcome.UNAUTHORIZED:
        return RecoveryAssessment(False, "this needs the user to authenticate or grant access")
    if step.outcome is Outcome.CANCELLED:
        return RecoveryAssessment(False, "the task was cancelled")
    if step.outcome is Outcome.TIMED_OUT:
        return RecoveryAssessment(
            False, "that action ran out of time and may have taken effect; it is not retried"
        )

    reason = recovery_reason(step)
    if not reason:
        return RecoveryAssessment(False, "the step did not fail in a recoverable way")

    if task.recovery_attempts >= max_recovery_attempts:
        return RecoveryAssessment(
            False, f"the task's recovery budget ({max_recovery_attempts}) is spent"
        )
    if _step_recovery_count(task, step) >= max_step_attempts - 1:
        return RecoveryAssessment(
            False, f"this step has used its {max_step_attempts} attempts"
        )
    if task.tool_calls >= max_tool_calls:
        return RecoveryAssessment(False, "the task's tool-call budget is spent")
    if task.model_calls >= max_model_calls:
        return RecoveryAssessment(False, "the task's model-call budget is spent")

    return RecoveryAssessment(True, reason)


async def propose(
    llm: LLMProvider,
    task: Task,
    step: Step,
    *,
    known_tools: set[str],
    new_id: str,
    context: str,
    timeout_s: float = 45.0,
    capabilities: dict[str, Capability] | None = None,
    contract: TaskContract | None = None,
) -> tuple[Step | None, str]:
    """Ask a model for one alternative, then validate it strictly.

    Returns ``(step, "")`` if a usable, in-bounds alternative was proposed, or
    ``(None, reason)`` if the model declined or the proposal failed validation. The
    caller audits ``reason`` and stops.

    ``context`` is the canonical task context -- provider-neutral, untrusted-framed --
    so this call survives a model switch exactly as a step execution does.

    ``capabilities`` lets :func:`plan_toolset` intersect the pool with the task's
    contract, so a recovery cannot reach for a capability the task never had. A
    proposal outside it is *rejected*, not trimmed -- recovery fails closed. The runner
    passes the contract it froze at the start of the run, so a recovery cannot reach
    past the authority the task began with.
    """

    allowed_tools = plan_toolset(
        task, known_tools, capabilities=capabilities, contract=contract
    )
    prompt = (
        f"{context}\n\n"
        f"The step [{step.step_id}] \"{step.objective}\" did not succeed "
        f"({recovery_reason(step) or step.outcome.value}).\n"
        f"Available tools: {', '.join(sorted(allowed_tools)) or '(none)'}\n"
        "Propose one alternative step, or decline."
    )
    messages = [
        Message(role="system", content=_PROPOSE_SYSTEM),
        Message(role="user", content=prompt),
    ]

    # Structured routing (Phase 9E), and deliberately no repair retry: a recovery is
    # already the narrow second attempt at one step, and "no legitimate alternative was
    # proposed" is a perfectly good answer for it to give.
    text, failure = await ask_structured(llm, messages, timeout_s=timeout_s)
    if failure:
        return None, f"the recovery model call failed ({failure})"

    objective, tools = _parse_proposal(text)
    if not objective:
        return None, "no legitimate alternative was proposed"

    existing_ids = {s.step_id for s in task.steps}
    return validate_recovery_step(
        objective,
        tools,
        known_tools=known_tools,
        allowed_tools=allowed_tools,
        existing_ids=existing_ids,
        new_id=new_id,
    )


def _parse_proposal(text: str) -> tuple[str, list[str]]:
    match = _JSON.search(text or "")
    if match is None:
        return "", []
    try:
        payload = json.loads(match.group(0))
    except (ValueError, RecursionError):
        return "", []
    if not isinstance(payload, dict):
        return "", []
    objective = str(payload.get("objective") or "").strip()
    raw_tools = payload.get("tools")
    tools = [str(t) for t in raw_tools] if isinstance(raw_tools, list) else []
    return objective, tools


def _step_recovery_count(task: Task, step: Step) -> int:
    """How many recoveries have already been attempted for this step (accepted or not)."""
    root = step.recovers or step.step_id
    return sum(1 for r in task.recoveries if r.step_id in {root, step.step_id})


def next_recovery_id(task: Task, step: Step) -> str:
    root = step.recovers or step.step_id
    n = 1 + sum(1 for s in task.steps if s.recovers == root)
    return f"{root}r{n}"


def recovery_step_for(step: Step, proposal: Step, task: Task) -> Step:
    """Attach a validated proposal to the step it recovers.

    The recovery step inherits the *dependencies* of the step it recovers -- those
    already produced results -- and is marked ``recovers`` so dependants of the
    original step accept it as standing in.

    It also inherits the original's ``expected_target`` (Phase 15 final-gate review). The
    runner fixes a step's target from its first state-changing call and never overwrites it,
    so a recovery that starts with the original's target can only *verify* against that
    target: a write to some other file finds no fact bound to it and stays unconfirmed, and so
    cannot count as repairing the original (`completion._repairs`). An original with no target
    passes none on -- nothing is invented.
    """
    root = task.step(step.recovers) if step.recovers else step
    proposal.recovers = step.recovers or step.step_id
    proposal.depends_on = step.depends_on
    proposal.verify_required = step.verify_required
    proposal.expected_target = (root or step).expected_target
    proposal.status = StepStatus.PENDING
    return proposal


__all__ = [
    "RecoveryAssessment",
    "assess",
    "next_recovery_id",
    "propose",
    "recovery_step_for",
]

"""Deciding whether a request needs a plan, and producing a bounded one.

Two jobs, and the first matters more than the second.

**Whether to plan is decided by JARVIS, deterministically.** "What's up?" must not travel
through a planner, and a model must not be able to declare that it requires several steps
and a wider remit. The trigger reuses
:func:`jarvis.models.tasks.classify` -- the same deterministic classifier the router
already uses -- so a request is planned when it is *structurally* multi-step, not when
something says it is.

**The plan is bounded before the model ever sees it.** ``max_steps`` comes from settings,
dependencies are validated, and a step that depends on one that does not exist is dropped.
A model returning fifteen steps gets the first few; a model returning a step that depends
on step 9 from step 2 gets that dependency removed. The planner is not a place where a
model can negotiate scope.

There is a deliberate fallback: if the model cannot produce a usable plan, the task
becomes a **single-step** plan carrying the original objective. That degrades to exactly
the behaviour JARVIS had before this phase, which is a working assistant rather than an
error.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from jarvis.core.permissions.capability import Capability
from jarvis.core.tasks.contract import Enforcement, TaskContract
from jarvis.core.tasks.state import Outcome, Step, StepStatus, Task
from jarvis.core.tasks.structured import ask_structured
from jarvis.models.tasks import TaskKind, classify
from jarvis.providers.llm.protocol import LLMProvider, Message

log = logging.getLogger("jarvis.tasks.planner")

#: Task families that are worth planning. Everything else -- casual talk, a single tool
#: lookup, a coding question -- runs the ordinary agent loop, which is faster and was
#: already good at it.
PLANNABLE = frozenset({TaskKind.MULTI_TOOL})

#: Requests below this length are never planned however they are phrased. A four-word
#: question is not a project, and the planner's own call would cost more than the answer.
MIN_PLANNABLE_CHARS = 25

_PLAN_SYSTEM_BASE = """\
You are the planning component of JARVIS. Given an objective and the tools available, \
produce a SHORT plan of concrete steps.

Rules:
- Use as FEW steps as possible. One step is correct when one step is enough.
- Each step must be achievable with the available tools, or be pure reasoning over what \
earlier steps found.
- A step that needs information from an earlier step must list that step in "depends_on".
- Do not plan to ask the user unless the objective is genuinely ambiguous.
{authority}
Answer with a single JSON object and nothing else:
{{"steps": [{{"id": "s1", "objective": "...", "tools": ["tool_name"], "depends_on": []}}]}}
"""

#: What the planner is told when a task may only gather. Until Phase 8C this sentence was
#: hard-coded, which meant no task could ever be planned to produce anything -- the
#: assignment workbench was being told to plan writes and to plan no writes at the same
#: time. It is now a property of the task's contract.
_GATHER_ONLY = (
    "- Never plan a step that writes, sends, submits, deletes, or modifies anything. "
    "This plan is for gathering and reasoning only.\n"
)


def _plan_system(contract: TaskContract) -> str:
    """The planner's instructions, derived from what this task may actually propose.

    The contract is JARVIS's own words in the trusted half of the prompt. It is a
    description of a boundary that is separately enforced, not a request the model can
    negotiate with: a plan naming something outside it is rejected by
    :func:`_parse_plan`, and a *call* outside it is refused by the runner before the
    executor sees it.
    """
    if not contract.valid:
        authority = (
            "- This task's remit could not be established. Produce a single step that "
            "explains that and does nothing else.\n"
        )
    elif not contract.acts:
        authority = _GATHER_ONLY
    else:
        allowed = "\n".join(f"    - {c.value}" for c in sorted(contract.capabilities,
                                                               key=lambda c: c.value))
        authority = (
            "- This task's authority, set by JARVIS, is exactly:\n"
            f"{allowed}\n"
            "  You may plan steps that act, but ONLY within that list. Anything outside "
            "it is unavailable and a step needing it will be refused.\n"
        )
        if contract.workspace:
            authority += (
                "- Every file you create or change, and every directory you run a "
                f"command in, must be under {contract.workspace}/. A step that names a "
                "path outside it will be refused.\n"
            )
        authority += (
            "- Acting is not the same as being allowed to act unattended: a "
            "consequential step will still stop and ask the user before it runs.\n"
        )
    return _PLAN_SYSTEM_BASE.format(authority=authority)

_JSON = re.compile(r"\{.*\}", re.DOTALL)


class PlanDecision:
    """Why a request was, or was not, planned. Returned so the decision is inspectable."""

    def __init__(self, plan_it: bool, reason: str, kind: TaskKind) -> None:
        self.plan_it = plan_it
        self.reason = reason
        self.kind = kind

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PlanDecision(plan_it={self.plan_it}, reason={self.reason!r})"


def should_plan(
    user_text: str,
    tools: list[dict[str, Any]] | None,
    *,
    enabled: bool = True,
) -> PlanDecision:
    """Whether this request warrants a plan. Deterministic, and never asks a model."""
    profile = classify([Message(role="user", content=user_text)], tools)

    if not enabled:
        return PlanDecision(False, "planning is switched off", profile.kind)
    if not tools:
        return PlanDecision(False, "no tools are available to plan with", profile.kind)
    if len(user_text.strip()) < MIN_PLANNABLE_CHARS:
        return PlanDecision(False, "the request is too short to be multi-step", profile.kind)
    if profile.kind not in PLANNABLE:
        return PlanDecision(False, f"classified as {profile.kind.value}", profile.kind)
    return PlanDecision(True, profile.why, profile.kind)


class Planner:
    """Turns an objective into a bounded, dependency-checked plan."""

    def __init__(
        self,
        llm: LLMProvider,
        *,
        max_steps: int = 5,
        timeout_s: float = 60.0,
        contract_enforcement: Enforcement = Enforcement.REQUIRED,
        tool_capabilities: dict[str, Capability] | None = None,
    ) -> None:
        self._llm = llm
        self._max_steps = max(1, max_steps)
        self._timeout_s = timeout_s
        #: Whether this planner narrows a plan to its contract. Asked for, not derived
        #: from whether a capability map happened to arrive -- see :class:`Enforcement`.
        self._enforcement = Enforcement(contract_enforcement)
        #: tool name -> declared capability, read once from the registry at wiring time.
        self._capabilities = dict(tool_capabilities or {})
        if self._enforcement is Enforcement.REQUIRED and not self._capabilities:
            log.error(
                "plan narrowing is REQUIRED but no tool capability map was supplied -- "
                "this planner will offer no tools at all"
            )

    @property
    def enforces_contract(self) -> bool:
        """Whether this planner narrows a plan to the task's contract."""
        return self._enforcement is Enforcement.REQUIRED

    def allowed_tools(self, contract: TaskContract, names: list[str]) -> list[str]:
        """The subset of ``names`` this contract permits. Deterministic; no model call.

        Under REQUIRED enforcement a missing capability map yields nothing: a planner
        that cannot tell a read from a write is not entitled to guess, and a plan with
        no tools is the narrow answer. This is prompt shaping, not the boundary -- the
        runner refuses the call itself -- but it fails in the same direction.
        """
        if self._enforcement is not Enforcement.REQUIRED:
            return list(names)
        return [
            name
            for name in names
            if contract.allows(self._capabilities.get(name, Capability.UNCLASSIFIED))
        ]

    async def plan(
        self,
        task: Task,
        tools: list[dict[str, Any]] | None,
        *,
        history: list[Message] | None = None,
    ) -> Task:
        """Fill ``task.steps``. Never raises: an unusable plan becomes a single step.

        The task's contract shapes this twice. The model is only *shown* the tools the
        contract permits, so it is not invited to plan something that cannot run; and
        the plan it returns is checked again, so a step naming a forbidden tool anyway
        is marked BLOCKED rather than quietly trimmed into something else.
        """

        contract = task.contract
        every_name = [t["name"] for t in tools or []]
        tool_names = self.allowed_tools(contract, every_name)
        prompt = (
            f"Objective: {task.objective}\n\n"
            f"Available tools: {', '.join(tool_names) or '(none)'}\n\n"
            f"Produce at most {self._max_steps} steps."
        )
        messages = [
            Message(role="system", content=_plan_system(contract)),
            *(history or []),
            Message(role="user", content=prompt),
        ]

        # No tools offered to the planner. It is deciding *what to do*, not doing it --
        # and a planner that could call a tool would be executing without having produced
        # a plan anyone could look at first.
        #
        # Asked through the structured path (Phase 9E), so the router knows the answer
        # has to be JSON and can choose a model that produces it. No repair retry here:
        # this call is not charged to the task's model budget, and an uncounted retry
        # would be a model call nobody is accounting for. The fallback below is already
        # safe -- one step doing what the user actually asked.
        text, failure = await ask_structured(self._llm, messages, timeout_s=self._timeout_s)
        if failure:
            log.warning("planning failed (%s); falling back to a single step", failure)
            task.steps = [_single_step(task.objective, tool_names)]
            return task

        steps = _parse_plan(
            text,
            self._max_steps,
            set(every_name),
            allowed_tools=set(tool_names) if self.enforces_contract else None,
        )
        task.steps = steps or [_single_step(task.objective, tool_names)]
        return task


def _single_step(objective: str, tool_names: list[str]) -> Step:
    """The fallback. Exactly what JARVIS did before this phase existed."""
    return Step(
        step_id="s1",
        objective=objective,
        expected_tools=tuple(tool_names[:6]),
    )


def _parse_plan(
    text: str,
    max_steps: int,
    known_tools: set[str],
    *,
    allowed_tools: set[str] | None = None,
) -> list[Step]:
    """Read a plan, discarding anything that does not hold together.

    Every branch here fails toward *fewer* steps. A malformed plan yields none, which the
    caller turns into a single step; it never yields a longer or less constrained plan
    than the model asked for.

    ``allowed_tools`` is the contract's permitted subset. A step naming a tool that
    exists but is outside the contract is kept and marked BLOCKED with
    ``POLICY_REFUSED`` -- so it is visible in the plan, never runnable, and its
    dependants are skipped by the ordinary cascade. Silently deleting it would hide
    what the model tried to do; silently trimming the tool would leave a step whose
    stated purpose no longer matches what it may attempt.
    """
    permitted = known_tools if allowed_tools is None else allowed_tools
    match = _JSON.search(text or "")
    if match is None:
        return []
    try:
        payload = json.loads(match.group(0))
    except (ValueError, RecursionError):
        return []
    if not isinstance(payload, dict):
        return []

    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list):
        return []

    steps: list[Step] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(raw_steps[:max_steps]):
        if not isinstance(entry, dict):
            continue
        objective = " ".join(str(entry.get("objective") or "").split())[:300]
        if not objective:
            continue
        step_id = str(entry.get("id") or f"s{index + 1}").strip()[:12] or f"s{index + 1}"
        if step_id in seen_ids:
            step_id = f"s{index + 1}"
        seen_ids.add(step_id)

        # Only tools that exist. A plan naming a tool JARVIS does not have is a plan
        # whose step cannot succeed, and the model would discover that mid-execution.
        named = [str(t) for t in (entry.get("tools") or [])]
        tools = tuple(t for t in named if t in known_tools)[:6]
        refused = sorted({t for t in tools if t not in permitted})

        # Only dependencies on steps already defined. A forward reference cannot be
        # satisfied, and a self-reference deadlocks the runner.
        depends = tuple(
            str(d) for d in (entry.get("depends_on") or [])
            if str(d) in seen_ids and str(d) != step_id
        )[:4]

        step = Step(
            step_id=step_id, objective=objective, expected_tools=tools, depends_on=depends
        )
        if refused:
            step.status = StepStatus.BLOCKED
            step.outcome = Outcome.POLICY_REFUSED
            step.error = (
                "outside this task's authority: " + ", ".join(refused)
            )
        steps.append(step)
    return steps


def validate_recovery_step(
    objective: str,
    tools: list[str] | tuple[str, ...],
    *,
    known_tools: set[str],
    allowed_tools: set[str],
    existing_ids: set[str],
    new_id: str,
) -> tuple[Step | None, str]:
    """Turn a model's recovery proposal into a validated :class:`Step`, or reject it.

    The same checks a plan step passes, but **strict**: a recovery that names a tool
    JARVIS does not have, or a tool outside what this task's plan was about, or that
    somehow references itself, is *rejected* -- not quietly trimmed. Recovery is a
    narrower privilege than planning, so it fails closed.

    Returns ``(step, "")`` on success or ``(None, reason)`` on rejection.
    """
    objective = " ".join(str(objective).split())[:300]
    if not objective:
        return None, "the recovery proposal had no objective"

    requested = [str(t).strip() for t in tools if str(t).strip()]
    unknown = [t for t in requested if t not in known_tools]
    if unknown:
        return None, f"names a tool that does not exist: {', '.join(unknown)}"

    outside = [t for t in requested if t not in allowed_tools]
    if outside:
        return None, (
            f"names a tool outside this task's plan: {', '.join(outside)} "
            f"(allowed: {', '.join(sorted(allowed_tools)) or 'none'})"
        )

    if new_id in existing_ids:
        return None, f"the recovery step id {new_id!r} is already in use"

    return (
        Step(
            step_id=new_id,
            objective=objective,
            expected_tools=tuple(dict.fromkeys(requested))[:6],
        ),
        "",
    )


def plan_toolset(
    task: Task,
    known_tools: set[str],
    *,
    capabilities: dict[str, Capability] | None = None,
    contract: TaskContract | None = None,
) -> set[str]:
    """The tools a recovery for this task is allowed to use.

    The union of every step's ``expected_tools`` plus every tool actually called so
    far -- "what this task is about". If the plan declared no tools anywhere (a
    single-step fallback), the pool starts as everything the registry has, since there
    is nothing narrower to hold it to.

    That pool is then **intersected with the task's contract** (Phase 8C), which is what
    stops the single-step fallback from being a way for a recovery to reach a capability
    the task never had. Recovery narrows; it never widens. ``capabilities`` is the
    registry's tool-name-to-capability map; without it the contract cannot be applied
    here, and the runner's per-call refusal remains the boundary that always applies.

    ``contract`` is the one the run was frozen to. It defaults to ``task.contract`` for
    callers outside a run, but the runner always passes its captured value, so a
    recovery is bounded by the authority the task began with rather than by whatever the
    task object says at the moment the recovery is proposed.
    """
    scope = task.contract if contract is None else contract
    declared: set[str] = set()
    for step in task.steps:
        declared.update(step.expected_tools)
        declared.update(step.tools_called)
    pool = declared or set(known_tools)
    if capabilities is None:
        return pool
    return {
        name
        for name in pool
        if scope.allows(capabilities.get(name, Capability.UNCLASSIFIED))
    }


__all__ = [
    "MIN_PLANNABLE_CHARS",
    "PLANNABLE",
    "PlanDecision",
    "Planner",
    "plan_toolset",
    "should_plan",
    "validate_recovery_step",
]

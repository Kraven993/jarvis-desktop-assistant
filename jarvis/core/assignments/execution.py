"""Bridging a validated Assignment WorkPlan into the existing Task/TaskRunner.

Phase 14. Phase 13 (:mod:`.planning`) already produces an ordered, dependency-validated
:class:`~jarvis.core.assignments.planning.WorkPlan` -- but it is a planning artifact with
no executor anywhere near it: nothing in that module can run a tool. This module is the
smallest bridge from that artifact to something that *can* run, deliberately not by
becoming a second executor, but by handing the same shape the ordinary planner already
produces (:class:`~jarvis.core.tasks.state.Step`, chained by ``depends_on``) to the same
:class:`~jarvis.core.tasks.runner.TaskRunner` every other task already runs through.

**What this module does not do.** It does not call a model, does not touch a tool, does
not decide a capability, and does not create or check an approval. It reads a
``WorkPlan`` and an :class:`~jarvis.core.assignments.context.AssignmentContext` -- both
already fully decided by earlier phases -- and returns a :class:`~jarvis.core.tasks.state.Task`
ready for :meth:`~jarvis.core.tasks.service.TaskService.run_plan`. Everything downstream
of that call (the executor, the broker, risk levels, evidence, verification, completion,
recovery) is exactly the machinery every other task already runs under, untouched.
"""

from __future__ import annotations

from typing import Any

from jarvis.core.assignments.context import AssignmentContext
from jarvis.core.assignments.models import MAX_ITEM_CHARS
from jarvis.core.assignments.planning import GROUNDED, SOURCE_STEP, PlanStep, WorkPlan
from jarvis.core.tasks.criteria import criteria_for_request, has_stopping_condition
from jarvis.core.tasks.state import Step, Task

#: The write/action-capable tools this module's fixed assignment contract
#: (`AssignmentContext.contract`) ever grants. Used only to populate a step's
#: `expected_tools` for an action-shaped `PlanStep`, so the runner's existing "an action
#: step that called nothing did not act" check
#: (`TaskRunner._plans_a_change`, the Phase 10A lesson) recognises these steps as ones
#: that were supposed to change something. This never constrains which tool the model
#: actually calls, and never grants anything -- the contract and the executor gate
#: execution exactly as they would for any other task, regardless of this list. If the
#: fixed contract's capabilities ever change, this list is the one place to update it;
#: getting it wrong only weakens a diagnostic, never a security boundary.
_ACTION_CAPABLE_TOOLS: tuple[str, ...] = ("create_file", "edit_file", "run_task")

#: What the source-reading step of a source-backed plan is expected to use. Read-only tools the
#: fixed contract already grants (READ_FILES); advisory, like the list above -- it schedules the
#: retrieval visibly in the plan and grants nothing.
_SOURCE_READING_TOOLS: tuple[str, ...] = ("search_document", "read_document")


#: The tools that make a step a *drafting* step for :func:`lead_with_sources`.
_WRITING_TOOLS = frozenset({"create_file", "edit_file"})


def lead_with_sources(steps: list[Step], sources: tuple[str, ...]) -> list[Step]:
    """The ordinary preparation path's twin of ``planning.with_source_steps``.

    ``prepare my assignment`` lets the general :class:`~jarvis.core.tasks.planner.Planner`
    choose the steps; this runs on what it chose, deterministically, so that path reads the
    sources first exactly as ``execute the plan`` does: a JARVIS-authored step that searches
    and reads them goes first, and every step that writes a file depends on it and carries the
    same cite-or-disclose instruction. The wording is the same text the other path uses.
    Steps are only added to and annotated -- never removed, never given new tools -- and a step
    the planner already marked as refused stays refused.
    """
    if not sources or not steps:
        return steps
    ids = {s.step_id for s in steps}
    lead_id = next(i for i in ("s0", "src", "source") if i not in ids)
    lead = Step(
        step_id=lead_id,
        objective=SOURCE_STEP.format(sources=", ".join(sources)[:MAX_ITEM_CHARS]),
        expected_tools=_SOURCE_READING_TOOLS,
    )
    for step in steps:
        if _WRITING_TOOLS & set(step.expected_tools):
            step.objective += GROUNDED
            if lead_id not in step.depends_on:
                step.depends_on = (lead_id, *step.depends_on)
    return [lead, *steps]


def _bridge_step(step: PlanStep) -> Step:
    """One `PlanStep` -> one `Step`. A pure data mapping; nothing here executes anything.

    `depends_on` carries over unchanged: both use the same meaning ("must have produced
    results first") and the same id shape (`PlanStep` assigns "s1", "s2", ... in the
    same style `Step.step_id` already uses elsewhere), so the runner's existing
    `Task.next_runnable`/`Task.skip_orphans` dependency scheduling applies with no
    changes at all.
    """
    objective = step.objective
    if step.expected_output:
        objective = f"{objective} (expected result: {step.expected_output})"
    if step.reads_sources:
        tools: tuple[str, ...] = _SOURCE_READING_TOOLS
    else:
        tools = _ACTION_CAPABLE_TOOLS if step.is_action else ()
    return Step(
        step_id=step.step_id,
        objective=objective,
        expected_tools=tools,
        depends_on=step.depends_on,
    )


def build_execution_task(
    plan: WorkPlan,
    context: AssignmentContext,
    *,
    session_id: str,
    settings: Any = None,
) -> Task:
    """Build a `Task` ready to run, from an already-validated plan and context.

    The objective, constraints, contract and criteria are built exactly the way
    :class:`~jarvis.core.assignments.workbench.AssignmentWorkbench` already builds them
    for the ordinary (re-planned) preparation path -- this changes only where the
    *steps* come from, not what the task is allowed to do or how "done" is decided.

    Raises ``ValueError`` if the plan has nothing to execute -- callers are expected to
    check `plan.generated` and `plan.steps` themselves and explain that to the user
    rather than attempting to run an empty plan; this function refuses rather than
    silently building a task that could only ever complete by doing nothing.
    """
    if not plan.generated or not plan.steps:
        raise ValueError("this plan has no steps to execute")

    objective = context.objective()
    task = Task(
        objective=objective,
        session_id=session_id,
        origin="assignment",
        constraints=context.constraints(),
        contract=context.contract(settings),
        criteria=criteria_for_request(objective),
        stop_when_met=has_stopping_condition(objective),
    )
    for key, value, source in context.seed_facts():
        task.learn(key, value, source)
    task.learn(
        "planned steps",
        plan.render(),
        "assignment plan (from untrusted instructions)",
    )
    task.steps = [_bridge_step(step) for step in plan.steps]
    return task


__all__ = ["build_execution_task", "lead_with_sources"]

"""The conductor: which existing path handles this utterance.

JARVIS has four ways to answer, built over four phases, and until now the choice between
them was spread across three modules and hinged on a classifier that had quietly stopped
discriminating. This is the one place that decision is made, deterministically, from the
user's words.

    CASUAL        -> the direct loop, a fast model, no tools reached for
    DIRECT_TOOL   -> the direct loop, a tool-capable model (Phase 1-5)
    PLANNED_TASK  -> the planner and TaskRunner (Phase 6B/6C)
    ASSIGNMENT    -> the AssignmentCoordinator and Workbench (Phase 7A-7D)

Three rules shape it.

**Tool availability is not intent.** Whether sixty-six tool schemas are loaded says what
JARVIS *can* do, not what was *asked*. "How's it going?" is casual with every tool
present. Capability lives in :class:`~jarvis.models.capabilities.Requirements`, carried on
the profile; it never decides the route.

**The route is advisory for control flow, never for permission.** It picks which
reasoning path runs. Every tool that path calls still goes through
:mod:`jarvis.tools.executor` and the permission broker unchanged. A route decision cannot
lower a risk level, approve anything, or execute a tool.

**Malformed or surprising input fails toward the simpler path.** An utterance that
matches nothing is CASUAL, not a task. Over-planning a greeting costs a wasted model
call; under-planning is a worse answer, but a working one -- the direct loop still has
every tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from jarvis.core.agent.toolset import domains_for
from jarvis.models.tasks import (
    TaskKind,
    TaskProfile,
    classify,
    is_structurally_multistep,
)
from jarvis.providers.llm.protocol import Message


class RouteKind(StrEnum):
    """Which of JARVIS's four answering paths a request takes."""

    CASUAL = "casual"
    """Conversation, greetings, general knowledge. The direct loop, a fast model."""

    DIRECT_TOOL = "direct_tool"
    """A bounded request about the user's world: one or a few deterministic tool calls."""

    PLANNED_TASK = "planned_task"
    """A goal with dependent steps. The Phase 6B planner and verified runner."""

    ASSIGNMENT = "assignment"
    """Assignment *work* -- preparation, not a question about one. Phase 7 coordinator."""


#: Short fixed categories for the ``reason`` field. Never free text, never the request.
_DIRECT_REASON = {
    TaskKind.TOOL_USE: "single_operation",
    TaskKind.CODING: "code_task",
    TaskKind.PLANNING: "reasoning_task",
    TaskKind.MEMORY: "memory_recall",
    TaskKind.STRUCTURED: "structured_output",
    TaskKind.BROWSER: "browser_reasoning",
    TaskKind.VISION: "visual_task",
    TaskKind.LONG_CONTEXT: "large_input",
    TaskKind.SECURITY: "untrusted_content",
}


@dataclass(frozen=True)
class RouteDecision:
    """Which path was chosen, why, and the profile the model router should use.

    ``reason`` is a short deterministic slug -- ``casual_conversation``,
    ``single_operation``, ``multi_step_dependency``, ``assignment_workflow`` -- suitable
    for a log line or an audit detail. It is never chain-of-thought and never echoes the
    user's words.
    """

    kind: RouteKind
    reason: str
    profile: TaskProfile

    @property
    def plans(self) -> bool:
        return self.kind is RouteKind.PLANNED_TASK

    @property
    def is_assignment(self) -> bool:
        return self.kind is RouteKind.ASSIGNMENT

    @property
    def task_kind(self) -> TaskKind:
        """The family handed to the model router."""
        return self.profile.kind

    def describe(self) -> str:
        return f"{self.kind.value} [{self.reason}] -> model family {self.profile.kind.value}"


# --- the assignment-work trigger (moved here from the coordinator) ----------
#
# "Work on my compiler assignment" is a route, not an assignment-module internal, so the
# test that decides it lives with the other route tests. The coordinator imports it back.

#: A work verb. "tell me about" / "show" / "when is" are deliberately absent -- those are
#: questions, and the read-only tools answer them.
_WORK_VERB = re.compile(
    r"\b(work on|do|prepare|draft|write up|start|begin|tackle|finish|"
    r"complete|help (?:me )?(?:with|on)|get (?:started|going) on)\b",
    re.IGNORECASE,
)

#: An assignment noun. Kept broad -- "lab", "pset", "project" all count.
_WORK_NOUN = re.compile(
    r"\b(assignment|homework|coursework|lab|pset|problem set|project|"
    r"exercise|task for|essay for|report for)\b",
    re.IGNORECASE,
)

#: Question shapes that should never trigger preparation even with a work verb present.
_QUESTION = re.compile(
    r"^\s*(what|which|when|where|who|how many|do i|have i|is there|are there|list|show)\b",
    re.IGNORECASE,
)


def wants_preparation(text: str) -> bool:
    """Whether this request is 'do my assignment' rather than a question about one."""
    stripped = text.strip()
    if _QUESTION.match(stripped):
        return False
    return bool(_WORK_VERB.search(stripped) and _WORK_NOUN.search(stripped))


_PLAN_VERB = re.compile(
    r"\b(execute|run|carry out|start executing|begin executing|proceed with)\b",
    re.IGNORECASE,
)
_PLAN_NOUN = re.compile(r"\bplan\b", re.IGNORECASE)


def wants_plan_execution(text: str) -> bool:
    """Whether this request explicitly asks to execute an already-proposed plan
    (Phase 14) -- distinct from :func:`wants_preparation`, deliberately.

    "Start my DBMS assignment" already matches `wants_preparation` today (``start`` is
    one of its verbs) and already has an answer: the coordinator prepares it as an
    ordinary re-planned task, exactly as it has since Phase 7A, over an extensive and
    already-passing test suite that scripts that planner's own output shape. Reusing
    that trigger for a *different* execution mechanism -- running an already-proposed
    ``WorkPlan`` instead of asking the planner to invent one -- would have meant
    silently changing what an existing, working phrase does, which is exactly the
    "do not rebuild" this phase was told to avoid. This is additive instead: naming
    "the plan" is how a request reaches the new path, after `assignment_plan` has
    already shown one.
    """
    stripped = text.strip()
    if _QUESTION.match(stripped):
        return False
    return bool(_PLAN_VERB.search(stripped) and _PLAN_NOUN.search(stripped))


def without_work_phrase(text: str) -> str:
    """``text`` without the words that only made it a work request, for matching it to an
    assignment. "Execute the plan for my GenAI assignment" asks for the GenAI assignment;
    "execute" and "plan" say what to do with it, and left in they match any assignment
    titled "... plan". Only the first verb (and, for plan execution, the first "plan") is
    cut, so the same word inside a title the user named is kept.
    """
    if wants_plan_execution(text):
        text = _PLAN_NOUN.sub(" ", _PLAN_VERB.sub(" ", text, count=1), count=1)
    elif wants_preparation(text):
        text = _WORK_VERB.sub(" ", text, count=1)
    return " ".join(text.split())


# --- the decision ----------------------------------------------------------


def decide_route(
    user_text: str,
    *,
    tools: list[dict] | None = None,
    planning_enabled: bool = True,
) -> RouteDecision:
    """Choose the path for one utterance. Deterministic; never calls a model.

    ``tools`` is threaded only into :func:`~jarvis.models.tasks.classify` for the
    profile's requirements. It does not affect ``kind``: the same utterance routes the
    same way with every tool loaded or none, which is the property that was lost.

    ``planning_enabled`` reflects whether the planner subsystem is switched on. When it
    is off, a structurally multi-step request falls back to DIRECT_TOOL -- the direct
    loop will still attempt it, one tool call at a time.
    """
    profile = classify([Message(role="user", content=user_text)], tools)

    multistep, category = is_structurally_multistep(user_text)
    # An explicit decomposition the user is driving -- "find X, do Y, check Z", or a
    # spelled-out sequence -- goes to the planner even when it is about an assignment.
    # A plain directive ("prepare my database assignment") does not: that is the
    # coordinator's whole job, and it plans internally.
    explicit = category in ("explicit_sequencing", "multiple_operations")

    if explicit and planning_enabled:
        return RouteDecision(RouteKind.PLANNED_TASK, category, profile)

    if wants_preparation(user_text) or wants_plan_execution(user_text):
        return RouteDecision(RouteKind.ASSIGNMENT, "assignment_workflow", profile)

    if multistep and planning_enabled:
        return RouteDecision(RouteKind.PLANNED_TASK, category or "multi_step_dependency", profile)

    if profile.kind is TaskKind.CASUAL:
        # One more question before calling it conversation: does the request name a
        # domain of the user's *own* data?
        #
        # The model-family classifier reads "what do I need to get done today?" as
        # chatter, because nothing in it looks like an instruction. But it is a question
        # about this person's Classroom and Calendar, and answering it from a casual
        # model's general knowledge is the specific failure this phase exists to remove:
        # a confident answer assembled from nothing.
        #
        # `domains_for` is the same word-derived signal the tool selector uses, which is
        # the point -- two deterministic classifiers reaching opposite conclusions about
        # one sentence is a coherence bug, and this is where they are reconciled. It
        # reads the user's words and a fixed table, never the registry, so "tool
        # availability is not intent" holds exactly as before: the decision is identical
        # with every tool loaded or none.
        if domains_for(user_text, ambient=False):
            return RouteDecision(RouteKind.DIRECT_TOOL, "about_your_own_data", profile)
        return RouteDecision(RouteKind.CASUAL, "casual_conversation", profile)

    return RouteDecision(
        RouteKind.DIRECT_TOOL,
        _DIRECT_REASON.get(profile.kind, "single_operation"),
        profile,
    )


__all__ = [
    "RouteDecision",
    "RouteKind",
    "decide_route",
    "wants_preparation",
    "without_work_phrase",
]

"""Multi-step tasks: structured state, bounded planning, verified execution.

JARVIS owns the task. The model proposes reasoning and tool calls; the executor decides
whether anything happens. Nothing in this package can change that -- every tool call goes
through :class:`~jarvis.tools.executor.ToolExecutor`, so risk levels, the confirmation
broker, the filesystem sandbox, command and browser policy, Google account roles and the
audit trail all apply exactly as they did before.

Three separations hold the design together:

* **Conversation, memory and task state are different things.** Conversation is what was
  said, memory is what JARVIS durably knows, and a :class:`~jarvis.core.tasks.state.Task`
  is what it is trying to do right now. The task is ephemeral and duplicates neither.
* **Task state is provider-neutral.** No model, provider or vendor session id appears on
  it. The router may answer step 1 on one model and step 3 on another; continuity is the
  task object and the transcript, so a switch changes nothing.
* **Tool output is data.** Facts reach later steps inside an untrusted-content frame.
  There is no path by which text in a tool result becomes a step, a tool choice, or a
  change to what the task may do.

Planning is **triggered deterministically** by the same classifier the router uses, so a
model cannot declare that it needs a plan and a wider remit -- and simple conversation
never goes near a planner.
"""

from __future__ import annotations

from jarvis.core.tasks.context import render_summary, render_task
from jarvis.core.tasks.planner import PlanDecision, Planner, should_plan
from jarvis.core.tasks.recovery import RecoveryAssessment, assess
from jarvis.core.tasks.runner import TaskRunner
from jarvis.core.tasks.service import TaskService, build_task_service
from jarvis.core.tasks.state import (
    ApprovalState,
    EvidenceItem,
    EvidenceKind,
    Fact,
    Outcome,
    RecoveryRecord,
    Step,
    StepStatus,
    Task,
    TaskStatus,
    Verification,
    VerificationState,
)
from jarvis.core.tasks.store import TaskStore
from jarvis.core.tasks.verify import verify_step

__all__ = [
    "ApprovalState",
    "EvidenceItem",
    "EvidenceKind",
    "Fact",
    "Outcome",
    "PlanDecision",
    "Planner",
    "RecoveryAssessment",
    "RecoveryRecord",
    "Step",
    "StepStatus",
    "Task",
    "TaskRunner",
    "TaskService",
    "TaskStatus",
    "TaskStore",
    "Verification",
    "VerificationState",
    "assess",
    "build_task_service",
    "render_summary",
    "render_task",
    "should_plan",
    "verify_step",
]

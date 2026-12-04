r"""Shared production-graph harness for the Phase 15 autonomous validation suite.

Not a test module (no ``test_`` prefix, so pytest does not collect it). It exists so every
scenario runs through *the same wiring JARVIS starts with*, rather than a look-alike:

* :func:`jarvis.app.build_application` -- the composition root. Real ``builtin_tools``,
  real ``PermissionPolicy`` / ``PermissionBroker`` / ``ToolExecutor``, real
  ``build_task_service`` (so ``Enforcement.REQUIRED`` task contracts, registry-derived
  capabilities and write paths, and step verification switched on), real ``AgentLoop``
  with its deterministic router.
* the real :class:`~jarvis.core.permissions.approvers.ConsoleApprover`, reading a fake
  keyboard through the real :class:`~jarvis.runtime.console_input.ConsoleInput`. A "yes"
  is a "y" typed at that keyboard -- which is exactly what a person does, and the only way
  anything in this suite is ever approved.
* the real ``AssignmentCoordinator`` and ``ReviewService`` (the app's own database, which
  the autouse ``isolated_home`` fixture points at a throwaway directory).

Only two things are substituted: **the model** (a role-dispatching scripted double) and
**Classroom** (an in-memory fake that can only be read -- it has no mutating method at
all). The coordinator is attached by replacing ``jarvis.app._build_assignment_coordinator``,
the one function that would otherwise build a real Google client, and the rest of
``build_application`` then wires it exactly as it does in production.

Every earlier assignment e2e test built ``TaskService(unscoped_planner, unscoped_runner(
verify_steps=False))`` -- no task contract enforcement, no verification. That is the gap
this harness closes.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

import jarvis.app as app_module
from jarvis.app import Application, build_application
from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import AssignmentCoordinator
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.permissions.approvers import ConsoleApprover
from jarvis.models.registry import ModelCard, ModelRegistry
from jarvis.models.router import ModelRouter
from jarvis.models.service import RoutedLLM
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.runtime.bus import EventBus
from jarvis.tools.base import ToolCall
from jarvis.ui.console import ConsoleRenderer
from tests.test_assignments_pending_resolution import FakeClassroom
from tests.test_console_stdin import Keyboard, TypedStdin
from tests.test_model_router import make_card

#: The live folder name for "ASSIGNMENT 2" in "CS4X01 - GenAI & LLM (III CSE COMMON)".
WORK_FOLDER = "cs4x01-genai-llm-iii-cse-common-assignment-2"

#: Verbs that would mean a Classroom *write*. None of them exists on the fake, and any
#: attempt to reach one is recorded rather than silently absorbed.
_WRITE_VERBS = (
    "turn", "submit", "create", "update", "patch", "delete", "reclaim", "modify",
    "post", "upload", "insert", "grade", "return", "attach", "add", "remove", "send",
)


class RecordingClassroom(FakeClassroom):
    """The read-only Classroom fake, plus a record of exactly what was asked of it.

    ``calls`` is every read that was made, in order, with its arguments -- so a test can
    assert that the *resolved* assignment (course ``c1``, coursework ``w2``) was the one
    fetched and not its same-titled namesake in another course. ``touched`` is every
    attribute reached for that the fake does not have; ``writes`` is the subset of those
    that read as a mutation. A correct run leaves both empty: the coordinator has no
    reason to name a Classroom write, and the fake has nothing to receive one.
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[Any, ...]] = []
        self.touched: list[str] = []

    async def assignment_board(self) -> Any:
        self.calls.append(("assignment_board",))
        return await super().assignment_board()

    async def get_coursework(self, course_id: str, coursework_id: str) -> Any:
        self.calls.append(("get_coursework", course_id, coursework_id))
        return await super().get_coursework(course_id, coursework_id)

    async def get_course(self, course_id: str) -> Any:
        self.calls.append(("get_course", course_id))
        return await super().get_course(course_id)

    async def get_my_submission(self, course_id: str, coursework_id: str) -> Any:
        self.calls.append(("get_my_submission", course_id, coursework_id))
        return await super().get_my_submission(course_id, coursework_id)

    def __getattr__(self, name: str) -> Any:
        # Only reached for an attribute the class does not have.
        self.touched.append(name)
        raise AttributeError(name)

    @property
    def writes(self) -> list[str]:
        return [n for n in self.touched if any(v in n.lower() for v in _WRITE_VERBS)]

UNDERSTOOD = json.dumps(
    {
        "objective": "Explain the Transformer architecture and related LLM concepts",
        "deliverables": ["a written explanation"],
        "explicit_requirements": ["explain the Transformer architecture"],
        "constraints": [],
        "rubric": [],
        "required_format": "",
        "language": "",
        "questions": [],
        "resources": [],
        "ambiguities": [],
        "missing_info": [],
    }
)


def plan_of(*steps: tuple[str, bool, list[int]]) -> str:
    """A ``propose_plan`` response. Each step is ``(objective, is_action, depends_on)``.

    ``depends_on`` holds 1-based numbers of *earlier* steps, exactly what the planning
    prompt asks the model for; the planner discards the model's ids and assigns its own.
    """
    return json.dumps(
        {
            "steps": [
                {
                    "objective": objective,
                    "expected_output": "",
                    "is_action": is_action,
                    "requirement": "explain the Transformer architecture",
                    "depends_on": depends,
                }
                for objective, is_action, depends in steps
            ],
            "notes": "",
        }
    )


def create(name: str, content: str) -> tuple[str, dict[str, Any]]:
    """A ``create_file`` call aimed at this assignment's real work directory."""
    return (
        "create_file",
        {"path": f"documents/jarvis-assignments/{WORK_FOLDER}/{name}", "content": content},
    )


def read(name: str) -> tuple[str, dict[str, Any]]:
    return (
        "read_file",
        {"path": f"documents/jarvis-assignments/{WORK_FOLDER}/{name}"},
    )


class RoleLLM:
    """A scripted model that answers by *role*, not by position.

    The pipeline makes several kinds of model call -- understand the brief, propose a
    plan, run a step, re-verify a step, propose recovery, revise the plan, summarise --
    and the runner adds its own calls on top. A positional script silently mis-feeds the
    wrong call the moment one of those is added or skipped. Dispatching on the system
    prompt keeps each script attached to the role it was written for, and every call is
    recorded so a test can assert on *how many* of each the pipeline actually made.
    """

    supports_tools = True
    supports_vision = False
    name = model = "scripted"

    def __init__(
        self,
        *,
        plan: str,
        steps: list[Any] | None = None,
        verify: list[Any] | None = None,
        recovery: list[Any] | None = None,
        understood: str = UNDERSTOOD,
        delay_s: float = 0.0,
        task_plan: str | None = None,
        sections: list[Any] | None = None,
        section_writer: Any = None,
    ) -> None:
        #: How the fixed workflow's section calls are answered once ``sections`` runs out: a
        #: callable given the messages, returning text or an ``LLMResponse``.
        self._section_writer = section_writer
        #: Seconds every call takes -- a slow model, for wall-clock budget scenarios.
        self._delay_s = delay_s
        #: The general task planner's answer, for the ``prepare my assignment`` path. Opt-in:
        #: without it that call is answered from the step queue, exactly as before.
        self._task_plan = task_plan
        self._understood = understood
        self._plan = plan
        self._queues: dict[str, list[Any]] = {
            "step": list(steps or []),
            "verify": list(verify or []),
            "recovery": list(recovery or []),
            "section": list(sections or []),
        }
        self.kinds: list[str] = []
        #: Every message body ever sent to the model, for "the model never saw X" checks.
        self.seen: list[str] = []
        #: The same messages with the role each was sent under, for "X only ever reached the
        #: model inside an untrusted frame, never as the system's or the user's words" checks.
        self.roles: list[tuple[str, str]] = []
        #: The tool names offered on each call, by kind -- so a test can assert that a
        #: verification pass was never even shown a consequential tool.
        self.offered: dict[str, list[frozenset[str]]] = {}

    def count(self, kind: str) -> int:
        return self.kinds.count(kind)

    def remaining(self, kind: str) -> int:
        """Scripted answers for ``kind`` that were never asked for."""
        return len(self._queues.get(kind, []))

    @staticmethod
    def kind_of(system: str) -> str:
        if "assignment-analysis component" in system:
            return "understand"
        if "assignment-section writer" in system:
            return "section"
        if "assignment-planning component" in system:
            return "plan"
        if "Summarise what the task" in system:
            return "summary"
        if "recovery component" in system:
            return "recovery"
        if "REMAINING" in system:
            return "revise"
        if "checking whether a step" in system:
            return "verify"
        return "step"

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        system = messages[0].content if messages else ""
        kind = self.kind_of(system)
        if (
            kind == "step"
            and self._task_plan is not None
            and "You are the planning component of JARVIS" in system
        ):
            kind = "task_plan"
        self.kinds.append(kind)
        self.seen.extend(str(m.content) for m in messages)
        self.roles.extend((m.role, str(m.content)) for m in messages)
        self.offered.setdefault(kind, []).append(
            frozenset(t["name"] for t in (tools or []))
        )
        if kind == "understand":
            return LLMResponse(text=self._understood)
        if kind == "plan":
            return LLMResponse(text=self._plan)
        if kind == "task_plan":
            return LLMResponse(text=self._task_plan or "")
        if kind == "summary":
            return LLMResponse(text="Summary.")
        if kind == "revise":
            return LLMResponse(text="No alternative.")
        queue = self._queues.get(kind)
        if queue:
            entry = queue.pop(0)
        elif kind == "section" and self._section_writer is not None:
            entry = self._section_writer
        else:
            entry = "No alternative." if kind == "recovery" else (
                "cannot confirm" if kind == "verify" else "done"
            )
        index = self.kinds.count(kind)
        if callable(entry):
            # A model that *reads what it was shown*: given the conversation so far, it
            # answers from that. For scenarios where the reply must depend on what a tool
            # actually returned, so a wrong or empty tool result cannot go unnoticed.
            entry = entry(messages)
        if isinstance(entry, BaseException):
            raise entry  # a provider failure, delivered exactly where the script put it
        if isinstance(entry, LLMResponse):
            return entry  # e.g. a reply the provider cut off (finish_reason="MAX_TOKENS")
        if isinstance(entry, str):
            return LLMResponse(text=entry)
        return LLMResponse(
            text="",
            tool_calls=tuple(
                ToolCall(id=f"{kind}{index}_{j}", name=n, arguments=a)
                for j, (n, a) in enumerate(entry)
            ),
        )


class _Provider:
    """One provider behind the real router: answers from the shared script, or fails.

    ``error`` is raised on every call once the shared brain has answered ``after`` times
    (0 = from the very first call), so "healthy, then exhausted" is one setting away.
    """

    supports_tools = True
    supports_vision = False

    def __init__(
        self, key: str, brain: RoleLLM, error: Exception | None = None, *, after: int = 0
    ) -> None:
        self.name = self.model = key
        self._brain = brain
        self._error = error
        self._after = after
        self.calls = 0
        self.last_rate_limit: dict[str, str] = {}

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.calls += 1
        if self._error is not None and len(self._brain.kinds) >= self._after:
            raise self._error
        return await self._brain.complete(messages, tools)


def routed(
    brain: RoleLLM, failing: dict[str, tuple[Exception, int]], *, keys: tuple[str, ...]
) -> tuple[RoutedLLM, dict[str, _Provider]]:
    """The real ``ModelRouter`` / ``RoutedLLM`` over scripted providers.

    ``keys`` are the provider cards, in registration order; equal cards are ranked by key
    (``ModelRouter._rank``'s final tie-break), so the key that sorts first is the one tried
    first. ``failing`` maps a key to ``(error, after)``. Nothing about ranking, scoring or
    health is altered -- the ScoreBook is left empty and the health tracker is the default.
    """
    cards: list[ModelCard] = [make_card(k) for k in keys]
    providers: dict[str, _Provider] = {}

    def build(card: ModelCard) -> Any:
        if card.key not in providers:
            error, after = failing.get(card.key, (None, 0))
            providers[card.key] = _Provider(card.key, brain, error, after=after)
        return providers[card.key]

    router = ModelRouter(
        registry=ModelRegistry(cards),
        build_provider=build,
        enabled_providers=[c.provider for c in cards],
        free_only=True,
        max_attempts=3,
    )
    return RoutedLLM(router), providers


@dataclass
class Stack:
    """One production-wired JARVIS, its keyboard, and the independent ways to look at it."""

    app: Application
    coordinator: AssignmentCoordinator
    reviews: ReviewService
    classroom: RecordingClassroom
    keys: Keyboard
    documents: Path
    llm: Any
    settings: Settings
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def work_dir(self) -> Path:
        return self.documents / "jarvis-assignments" / WORK_FOLDER

    async def say(self, text: str, session: str = "sess") -> Any:
        return await self.app.agent.run(text, session)

    @property
    def task(self) -> Any:
        return self.app.tasks.current if self.app.tasks is not None else None

    def audit_rows(self, action: str | None = None) -> list[dict[str, Any]]:
        """The audit trail as written to disk, optionally filtered to one action."""
        path = self.settings.paths.audit_path
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
        return [r for r in rows if action is None or r.get("action") == action]

    def decisions(self, tool: str) -> list[dict[str, Any]]:
        """Every permission decision recorded for ``tool``."""
        return [r for r in self.audit_rows("permission_decision") if r.get("target") == tool]

    def describe(self, result: Any = None) -> str:
        """The whole run in one string -- for assertion messages, so a failure explains itself."""
        task = self.task
        out = ["", "--- run state ---"]
        if result is not None:
            out.append(
                f"turn: route={result.route} outcome={result.outcome} tools={result.tool_calls}"
            )
        if task is None:
            out.append("task: (none)")
        else:
            out.append(
                f"task: {task.status.value} reason={task.failure_reason!r} "
                f"revisions={len(task.revisions)}"
            )
            for s in task.steps:
                out.append(
                    f"  {s.step_id}: {s.status.value}/{s.outcome.value} "
                    f"approval={s.approval.value} "
                    f"verify={s.verification.value} tools={s.tools_called} attempts={s.attempts} "
                    f"recovers={s.recovers!r} err={s.error!r}"
                )
        brain = self.extras.get("brain", self.llm)
        out.append(f"model calls: {getattr(brain, 'kinds', '?')}")
        out.append(f"files: {sorted(fs_oracle(self.documents))}")
        out.append(f"prompts shown: {len(self.keys.prompts)}")
        if result is not None:
            out.append("final text:\n" + result.text)
        return "\n".join(out)

    def attach_console(self) -> io.StringIO:
        """Attach the real ``ConsoleRenderer`` to the app's bus; return what it prints.

        This is the text the user actually watches scroll by -- the step lines
        (``✓ step 3/4 empty (verified)``) and the task line -- so a test can assert on
        what was *shown*, not just on what was stored.
        """
        buf = io.StringIO()
        ConsoleRenderer(console=Console(file=buf, force_terminal=False, width=200)).attach(
            self.app.bus
        )
        return buf

    def close(self) -> None:
        self.app.close()


def sha_of(text: str) -> str:
    """The digest ``fs_oracle`` reports for a file whose text is ``text``."""
    return hashlib.sha256(text.encode()).hexdigest()


def fs_oracle(root: Path) -> dict[str, str]:
    """Every file under ``root`` -> the SHA-256 of its text, read straight off the disk.

    The independent oracle: it uses nothing from JARVIS -- not the tool's result, not the
    task's status, not any model prose. If a test says a file exists or holds particular
    content, this is what said so.

    Line endings are normalised to ``\\n`` before hashing. ``create_file`` writes text in
    the platform's convention (CRLF on Windows), which is correct behaviour and not what
    any test is about; comparing raw bytes would make every content assertion a claim
    about the operating system.
    """
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def text_of(path: Path) -> str:
    """A file's text with line endings normalised, straight off the disk."""
    return path.read_bytes().decode().replace("\r\n", "\n")


async def answer_prompts(
    keys: Keyboard, answers: list[str], *, delay_s: float = 0.0, patience_s: float = 10.0
) -> None:
    """Type each answer in turn, once the approver has actually put its prompt on screen.

    Gives up quietly if a prompt never appears; the calling test's own assertions then
    say what was missing, which is a clearer failure than a hang.
    """
    loop = asyncio.get_running_loop()
    for line in answers:
        give_up = loop.time() + patience_s
        while keys.waiting == 0:
            if loop.time() > give_up:
                return
            await asyncio.sleep(0.005)
        if delay_s:
            await asyncio.sleep(delay_s)
        keys.types(line)


def build_stack(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    llm: Any,
    *,
    approval_timeout_s: float = 5.0,
    classroom: RecordingClassroom | None = None,
    max_seconds: float | None = None,
    approver: Any = None,
    workflow: str = "model",
) -> Stack:
    documents = tmp_path / "Documents"
    documents.mkdir(exist_ok=True)
    settings.filesystem.roots = {"documents": documents}
    settings.filesystem.include_project_root = False
    settings.google.enabled = False  # the coordinator is attached below, not built
    settings.planner.enabled = True
    # Most suites built on this harness test the task runner's multi-step semantics through
    # an assignment, scripting the plan and every approval -- the "model" workflow. The
    # production default, one fixed workflow with new files pre-approved in the assignment
    # folder, is what `workflow="fixed"` runs (tests/test_assignment_workflow.py).
    settings.assignments.workflow = workflow  # type: ignore[assignment]
    settings.assignments.preapprove_new_files = workflow == "fixed"
    if max_seconds is not None:
        settings.planner.max_seconds = max_seconds

    fake = classroom or RecordingClassroom()
    built: dict[str, Any] = {}

    def fake_builder(
        _settings: Settings, brain: Any, memory: Any, audit: Any = None
    ) -> AssignmentCoordinator:
        reviews = ReviewService(
            ReviewStore(memory.store if memory is not None else None), audit=audit
        )
        coordinator = AssignmentCoordinator(
            fake,  # type: ignore[arg-type]
            brain,
            review_service=reviews,
            account_label="college",
            memory=memory,
        )
        reviews.set_change_hook(lambda _kind, review: coordinator.note_external_decision(review))
        built["coordinator"], built["reviews"] = coordinator, reviews
        return coordinator

    monkeypatch.setattr(app_module, "_build_assignment_coordinator", fake_builder)
    app = build_application(
        settings,
        llm=llm,
        approver=approver or ConsoleApprover(approval_timeout_s, stdin=TypedStdin(keys)),
        bus=EventBus(),
    )
    return Stack(
        app=app,
        coordinator=built["coordinator"],
        reviews=built["reviews"],
        classroom=fake,
        keys=keys,
        documents=documents,
        llm=llm,
        settings=settings,
    )

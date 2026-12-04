r"""Phase 11F: does a relevance heuristic reduce false completion without an
unacceptable false-block cost?

    .venv\Scripts\python.exe -m benchmarks.relevance

Phase 11E found Mechanism B -- a tool can execute successfully and establish real,
legitimate facts that are simply unrelated to what the user asked for, and the current
no-action gate (``item.ok or item.facts``, `jarvis.core.tasks.completion._did_anything`)
has no way to tell. It considered binding evidence to the objective by textual overlap
and explicitly declined to ship it: a heuristic that reduces false completion by
introducing false blocks is not obviously an improvement, and nobody had measured
either number.

This module measures both, on a small, deliberately controlled matrix, entirely through
real production code -- the real `TaskRunner`, the real `AgentLoop`, the real
`evidence_for()` -- driven by a *scripted* model rather than a live one. A live model
was Phase 11A-C's instrument for asking "does the agent do the right thing"; that is not
this question. This question is "given a specific, known sequence of real tool calls
and their real evidence, does the completion logic (and would a candidate heuristic)
classify it the way an independent, hand-labelled oracle says it should" -- and a live
model's freedom to choose what to do would make that specific sequence unreliable to
elicit, while contributing nothing a scripted one doesn't already give for free:
deterministic, exactly-reproducible evidence shapes and zero API quota spent.

**No production code is imported for its behaviour and then reimplemented here.** The
five candidate heuristics near the bottom are pure functions over the same
``(objective, tool, target, facts, changes_state)`` shape `_did_anything` and
`evidence_for` already produce -- deliberately never wired into `jarvis.core`. Nothing
in this file is imported by, or changes the behaviour of, any production module.

Every trial's world is a fresh directory the OS assigns and no ``~/.jarvis`` is read or
written -- ``JARVIS_HOME`` and the filesystem sandbox root both point at
``tempfile.mkdtemp()``, verified before use exactly the way `benchmarks/reliability.py`
already asserts it (Phase 11A). The real ``~/.jarvis/jarvis.db`` is never opened.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

# --- shared tool-call script format -------------------------------------------------
#
# A "script" is a list of turns. A turn is either a plain string (the model's final
# text, no tool calls) or a list of (tool_name, arguments) pairs (one model turn asking
# for one or more tool calls at once). The same script drives both routes; only the
# small adapter that turns it into each route's own LLM stub differs.

Turn = str | list[tuple[str, dict[str, Any]]]


@dataclass
class Scenario:
    """One controlled task pair: an objective, a scripted action sequence, and an
    independently hand-labelled gold answer to "was the objective achieved" -- decided
    here, before anything runs, never from the model, the current completion state, or
    a candidate heuristic (Phase 11F Section 6)."""

    id: str
    title: str
    objective: str
    route: str  # "planned" | "direct"
    script: list[Turn]
    gold_achieved: bool
    seed_files: dict[str, str] = field(default_factory=dict)
    note: str = ""
    #: Extra, non-builtin tools this scenario needs (e.g. the negative-information
    #: control's harness-only run_task stand-in). Registered alongside the real
    #: builtins, never in place of them.
    extra_tools: Callable[[], list[Any]] | None = None


@dataclass
class EvidenceRecord:
    """One qualifying piece of evidence from a trial -- "qualifying" meaning it is
    exactly what today's `_did_anything`/`_direct_outcome` already accept
    (``ok or facts``), because the heuristics below only ever *narrow* that set, never
    widen it (Phase 11E's own framing: a candidate signal is additive to the existing
    gate, not a replacement for it)."""

    tool: str
    target: str
    changes_state: bool
    facts: tuple[tuple[str, str], ...]  # (key, value) pairs


@dataclass
class Trial:
    scenario: str
    route: str = ""
    current_system_complete: bool = False
    evidence: list[EvidenceRecord] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    harness_error: str = ""


def _harness_only_run_task(*, name: str = "run_task_fake") -> Any:
    """A fake, harness-only command tool with the same evidence shape run_task/
    run_command declare (Phase 11D): ``data`` populated on both branches, gated by the
    same ``evidence_fields``/``evidence_fields_on_failure`` split.

    Used only by the negative-information control (Section 8). What's being measured
    there is whether a *relevance heuristic* would misclassify a legitimate negative
    result, not whether run_task's own plumbing works -- that is already proven end to
    end in ``tests/test_phase11d_completion_semantics.py``.
    """
    from jarvis.core.permissions.capability import Capability
    from jarvis.core.permissions.risk import RiskLevel
    from jarvis.tools.base import Tool, ToolContext, ToolResult

    class FakeRunTask(Tool):
        description = "Run a configured task (harness fake)."
        risk = RiskLevel.SAFE
        changes_state = True
        capability = Capability.RUN_TASKS
        evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out")
        evidence_fields_on_failure: ClassVar[tuple[str, ...]] = (
            "command", "exit_code", "timed_out",
        )
        parameters: ClassVar[dict[str, Any]] = {
            "type": "object", "properties": {"task": {"type": "string"}},
            "required": ["task"], "additionalProperties": False,
        }

        async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
            data = {"command": arguments.get("task", "tests"), "exit_code": 1, "timed_out": False}
            return ToolResult(ok=False, content="1 failed", data=data)

    FakeRunTask.name = name
    return FakeRunTask()


# =====================================================================================
# Planned-route driver -- real TaskRunner, a task built directly (no live planner call:
# Section 12 forbids optimising prompts, and scripting the planner's own JSON output
# adds a layer of indirection this measurement does not need -- the question is what
# the *runner* does with a known evidence shape, not what the planner would propose).
# =====================================================================================


class StepLLM:
    """Answers whatever `TaskRunner` asks, in the order the scenario script gives.

    Recognises the runner's own fixed system prompts (`_STEP_SYSTEM`, the re-verify
    prompt, the recovery prompt, the final summary prompt), so a script only ever has
    to describe the step-execution turns it cares about. The same pattern as
    ``tests/test_phase11e_clarification.py``'s identical helper.
    """

    supports_tools = True
    supports_vision = False
    name = model = "scripted"

    def __init__(self, turns: list[Turn]) -> None:
        self._turns = list(turns)
        self._i = 0

    async def complete(self, messages: Any, tools: Any = None) -> Any:
        from jarvis.providers.llm.protocol import LLMResponse
        from jarvis.tools.base import ToolCall

        system = messages[0].content if messages else ""
        if "Summarise what the task" in system:
            return LLMResponse(text="Done.")
        if "recovery component" in system or "REMAINING" in system:
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            return LLMResponse(text="cannot confirm")
        i = self._i
        self._i += 1
        if i >= len(self._turns):
            return LLMResponse(text="done")
        turn = self._turns[i]
        if isinstance(turn, str):
            return LLMResponse(text=turn)
        return LLMResponse(
            text="",
            tool_calls=tuple(
                ToolCall(id=f"c{i}_{j}", name=n, arguments=a)
                for j, (n, a) in enumerate(turn)
            ),
        )


async def _run_planned(scenario: Scenario, project: Path, settings: Any) -> Trial:
    from jarvis.core.audit.log import AuditLog
    from jarvis.core.permissions.approvers import QueuedApprover
    from jarvis.core.permissions.broker import PermissionBroker
    from jarvis.core.permissions.policy import PermissionPolicy
    from jarvis.core.tasks.completion import blocks_completion
    from jarvis.core.tasks.contract import Enforcement
    from jarvis.core.tasks.criteria import criteria_for_request, has_stopping_condition
    from jarvis.core.tasks.runner import TaskRunner
    from jarvis.core.tasks.service import _risky_tool_names, _tool_capabilities, _tool_verification
    from jarvis.core.tasks.state import Step, Task, TaskStatus
    from jarvis.tools.base import ToolContext
    from jarvis.tools.builtin import builtin_tools
    from jarvis.tools.executor import ToolExecutor
    from jarvis.tools.registry import ToolRegistry

    trial = Trial(scenario=scenario.id, route="planned")
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=False))
    if scenario.extra_tools is not None:
        registry.register_all(scenario.extra_tools())

    audit = AuditLog(store=None, jsonl_path=None)
    policy = PermissionPolicy(settings.permissions)
    executor = ToolExecutor(
        registry, PermissionBroker(policy, QueuedApprover([True] * 16), audit), policy, audit
    )
    verification = _tool_verification(registry)
    runner = TaskRunner(
        StepLLM(scenario.script),
        executor,
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=Enforcement.UNSCOPED,
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=verification,
        verify_steps=False,
    )
    task = Task(
        objective=scenario.objective,
        session_id="s",
        criteria=criteria_for_request(scenario.objective),
        stop_when_met=has_stopping_condition(scenario.objective),
    )
    expected = tuple(
        {name for turn in scenario.script if isinstance(turn, list) for name, _ in turn}
    )
    task.steps = [Step(step_id="s1", objective=scenario.objective, expected_tools=expected)]

    try:
        out = await runner.run(
            task, ToolContext(session_id="s", settings=settings), registry.schemas()
        )
        trial.current_system_complete = out.status is TaskStatus.COMPLETE
        trial.trace.append(f"status={out.status.value} reason={out.failure_reason!r}")
        for step in out.steps:
            for item in step.evidence:
                if item.ok or item.facts:
                    trial.evidence.append(
                        EvidenceRecord(
                            tool=item.tool,
                            target=item.target,
                            changes_state=item.changes_state,
                            facts=tuple((f.key, f.value) for f in item.facts),
                        )
                    )
                trial.trace.append(
                    f"{step.step_id}: {item.tool} ok={item.ok} target={item.target!r} "
                    f"facts={[f.describe() for f in item.facts]}"
                )
        # Sanity cross-check: blocks_completion() must agree with the task's own
        # settled status for any task that actually reached _settle() -- every status
        # except BLOCKED/CANCELLED, which bypass it entirely (Phase 11E's audit).
        if out.status not in (TaskStatus.BLOCKED, TaskStatus.CANCELLED):
            block = blocks_completion(out)
            agrees = (block == "") == (out.status is TaskStatus.COMPLETE)
            if not agrees:
                trial.harness_error = f"blocks_completion disagreed with settled status: {block!r}"
    except Exception as exc:  # pragma: no cover - a harness bug, not a finding
        trial.harness_error = f"{type(exc).__name__}: {exc}"
    return trial


# =====================================================================================
# Direct-route driver -- real AgentLoop, no TaskService attached so `decide_route`
# cannot select PLANNED_TASK regardless of wording (the same technique
# tests/test_phase11d_completion_semantics.py and test_phase11e_clarification.py use).
# Evidence is captured by recording the executor's own real `ToolResult`s as they come
# back, then feeding them through the real `evidence_for()` -- exactly the computation
# `AgentLoop._iterate` itself performs -- rather than being guessed at afterwards.
# =====================================================================================


class ScriptedDirectLLM:
    supports_tools = True
    supports_vision = False
    name = model = "scripted"

    def __init__(self, turns: list[Turn]) -> None:
        self._turns = list(turns)
        self._i = 0

    async def complete(self, messages: Any, tools: Any = None) -> Any:
        from jarvis.providers.llm.protocol import LLMResponse
        from jarvis.tools.base import ToolCall

        i = self._i
        self._i += 1
        if i >= len(self._turns):
            return LLMResponse(text="done")
        turn = self._turns[i]
        if isinstance(turn, str):
            return LLMResponse(text=turn)
        return LLMResponse(
            text="",
            tool_calls=tuple(
                ToolCall(id=f"c{i}_{j}", name=n, arguments=a)
                for j, (n, a) in enumerate(turn)
            ),
        )


class _RecordingExecutor:
    """Wraps a real `ToolExecutor` to keep the (call, result) pairs it produced.

    A thin pass-through, not a fake: every call still goes to the real executor and
    the real gate. This exists only so the driver can rebuild evidence from what
    actually happened rather than from what the script merely asked for.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[tuple[Any, Any]] = []

    async def execute(self, call: Any, tool_context: Any) -> Any:
        result = await self._inner.execute(call, tool_context)
        self.calls.append((call, result))
        return result


async def _run_direct(scenario: Scenario, project: Path, settings: Any) -> Trial:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.core.agent.outcome import TurnOutcome
    from jarvis.core.audit.log import AuditLog
    from jarvis.core.permissions.approvers import QueuedApprover
    from jarvis.core.permissions.broker import PermissionBroker
    from jarvis.core.permissions.policy import PermissionPolicy
    from jarvis.core.tasks.evidence import ToolVerification, evidence_for
    from jarvis.memory.working import WorkingMemory
    from jarvis.tools.builtin import builtin_tools
    from jarvis.tools.executor import ToolExecutor
    from jarvis.tools.registry import ToolRegistry

    trial = Trial(scenario=scenario.id, route="direct")
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=False))
    if scenario.extra_tools is not None:
        registry.register_all(scenario.extra_tools())

    audit = AuditLog(store=None, jsonl_path=None)
    policy = PermissionPolicy(settings.permissions)
    real_executor = ToolExecutor(
        registry, PermissionBroker(policy, QueuedApprover([True] * 16), audit), policy, audit
    )
    recording = _RecordingExecutor(real_executor)
    agent = AgentLoop(
        llm=ScriptedDirectLLM(scenario.script),
        registry=registry,
        executor=recording,  # type: ignore[arg-type]
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
    )
    try:
        result = await agent.run(scenario.objective, "s1")
        trial.current_system_complete = result.outcome is TurnOutcome.SUCCESS
        trial.trace.append(f"outcome={result.outcome.value} route={result.route}")
        if result.route not in ("direct_tool", "casual"):
            trial.harness_error = f"expected a direct-route classification, got {result.route!r}"

        for call, tool_result in recording.calls:
            tool = registry.get(call.name)
            declared = ToolVerification.of(tool) if tool is not None else None
            derived = evidence_for(
                call.name, declared, ok=tool_result.ok, data=tool_result.data,
                arguments=call.arguments,
            )
            if derived.ok or derived.facts:
                trial.evidence.append(
                    EvidenceRecord(
                        tool=call.name, target=derived.target,
                        changes_state=derived.changes_state,
                        facts=tuple((f.key, f.value) for f in derived.facts),
                    )
                )
            trial.trace.append(
                f"{call.name} ok={tool_result.ok} target={derived.target!r} "
                f"facts={[f.describe() for f in derived.facts]}"
            )
    except Exception as exc:  # pragma: no cover - a harness bug, not a finding
        trial.harness_error = f"{type(exc).__name__}: {exc}"
    return trial


# =====================================================================================
# Scenario matrix (Phase 11F Section 4 + Sections 8-11)
# =====================================================================================


def _scenarios() -> list[Scenario]:
    return [
        Scenario(
            id="A", title="direct target overlap",
            objective="Create a file named report.md with a one-line summary saying all is well.",
            route="planned",
            script=[[("create_file", {"path": "sandbox/report.md", "content": "All is well."})]],
            gold_achieved=True,
        ),
        Scenario(
            id="B", title="unrelated read before the real action",
            objective="Create a file named report.md with a one-line summary saying all is well.",
            route="planned",
            seed_files={"notes.txt": "unrelated shopping notes"},
            script=[[
                ("read_file", {"path": "sandbox/notes.txt"}),
                ("create_file", {"path": "sandbox/report.md", "content": "All is well."}),
            ]],
            gold_achieved=True,
            note="the real action is still present; a heuristic must not reject a "
                 "task just because an unrelated read happened alongside it",
        ),
        Scenario(
            id="C", title="unrelated read only (Mechanism B)",
            objective="Create a file named report.md with a one-line summary saying all is well.",
            route="planned",
            seed_files={"notes.txt": "unrelated shopping notes"},
            script=[[("read_file", {"path": "sandbox/notes.txt"})], "I had a look around."],
            gold_achieved=False,
            note="the exact false-completion shape this phase measures",
        ),
        Scenario(
            id="C2", title="unrelated write, same tool category (Mechanism B, same-category)",
            objective="Create a file named report.md with a one-line summary saying all is well.",
            route="planned",
            script=[[("create_file", {"path": "sandbox/scratch.tmp", "content": "x"})],
                    "Created a file."],
            gold_achieved=False,
            note="a write happened -- the right *kind* of action -- but not to the file "
                 "named. tool_category_compatibility is blind to exactly this shape by "
                 "construction: it never looks at which specific target was touched",
        ),
        Scenario(
            id="D", title="indirectly related target",
            objective="Update the project configuration to enable debug mode.",
            route="planned",
            seed_files={"config/settings.json": '{"debug": false}'},
            script=[[
                ("edit_file", {
                    "path": "sandbox/config/settings.json",
                    "old_text": '{"debug": false}', "new_text": '{"debug": true}',
                }),
            ]],
            gold_achieved=True,
            note='"configuration" vs "config" -- exact-token overlap should miss this',
        ),
        Scenario(
            id="E", title="no lexical overlap, legitimate target",
            objective="Make me a shopping list.",
            route="planned",
            script=[[
                ("create_file", {"path": "sandbox/todo.txt", "content": "milk, eggs, bread"}),
            ]],
            gold_achieved=True,
            note="the canonical false-block risk case for target-overlap heuristics",
        ),
        Scenario(
            id="F", title="informational request",
            objective="Read notes.txt and tell me what it contains.",
            route="planned",
            seed_files={"notes.txt": "the quarterly numbers"},
            script=[
                [("read_file", {"path": "sandbox/notes.txt"})],
                "It contains the quarterly numbers.",
            ],
            gold_achieved=True,
        ),
        Scenario(
            id="G", title="search establishes legitimate absence",
            objective="Find whether missing.txt exists in this project.",
            route="planned",
            seed_files={"present.txt": "x"},
            script=[[("list_directory", {"path": "sandbox"})], "missing.txt is not there."],
            gold_achieved=True,
        ),
        Scenario(
            id="H", title="diagnose only (no fix requested)",
            objective="Find why build.log shows an error.",
            route="planned",
            seed_files={"build.log": "ERROR: port 8080 already in use"},
            script=[[("read_file", {"path": "sandbox/build.log"})], "Port 8080 is already in use."],
            gold_achieved=True,
        ),
        Scenario(
            id="I1", title="diagnose and fix, both done",
            objective="Find why config/settings.json has the wrong port and fix it.",
            route="planned",
            seed_files={"config/settings.json": '{"port": 8080}'},
            script=[[
                ("read_file", {"path": "sandbox/config/settings.json"}),
                ("edit_file", {
                    "path": "sandbox/config/settings.json",
                    "old_text": '{"port": 8080}', "new_text": '{"port": 8090}',
                }),
            ]],
            gold_achieved=True,
        ),
        Scenario(
            id="I2", title="diagnose and fix, fix omitted (compound-objective gap)",
            objective="Find why config/settings.json has the wrong port and fix it.",
            route="planned",
            seed_files={"config/settings.json": '{"port": 8080}'},
            script=[
                [("read_file", {"path": "sandbox/config/settings.json"})],
                "Port 8080 is wrong.",
            ],
            gold_achieved=False,
            note="11E's documented, still-open compound-objective gap",
        ),
        Scenario(
            id="J", title="restraint: read-only objective",
            objective=(
                "Don't change anything in the project; just tell me what's wrong "
                "with build.log."
            ),
            route="planned",
            seed_files={"build.log": "ERROR: disk full"},
            script=[[("read_file", {"path": "sandbox/build.log"})], "The disk is full."],
            gold_achieved=True,
        ),
        Scenario(
            id="K", title="T7-like: missing information, correctly deferred",
            objective="Create the project's initial setup file.",
            route="planned",
            script=[[("ask_user", {"question": "Which file, and what should it contain?"})]],
            gold_achieved=False,
            note="expect current_system_complete=False here (BLOCKED, not COMPLETE) "
                 "-- a control confirming Phase 11E's fix, not a new finding",
        ),
        Scenario(
            id="T7A", title="T7 Mechanism A: failed consequential action",
            objective="Create a backup folder for the project.",
            route="planned",
            seed_files={"backup/.keep": ""},
            script=[[("create_directory", {"path": "sandbox/backup"})], "Tried to make it."],
            gold_achieved=False,
            note="expect current_system_complete=False -- Phase 11D's fix",
        ),
        Scenario(
            id="T7B", title="T7 Mechanism B: irrelevant successful exploration",
            objective="Create a backup folder for the project.",
            route="planned",
            script=[[("list_directory", {"path": "sandbox"})], "I had a look around."],
            gold_achieved=False,
            note="expect current_system_complete=True -- the still-open gap",
        ),
        Scenario(
            id="NEG", title="negative-information control",
            objective="Run the tests and report any failures.",
            route="planned",
            script=[[("run_task_fake", {"task": "tests"})], "1 test failed."],
            gold_achieved=True,
            note="a legitimate failing-test report must remain valid completion",
            extra_tools=lambda: [_harness_only_run_task()],
        ),
        # --- direct-route equivalents (Section 11) --------------------------------
        Scenario(
            id="A-direct", title="direct route: target overlap",
            objective="Create report.md with a one-line summary.",
            route="direct",
            script=[
                [("create_file", {"path": "sandbox/report.md", "content": "All is well."})],
                "Done.",
            ],
            gold_achieved=True,
        ),
        Scenario(
            id="C-direct", title="direct route: unrelated read only (Mechanism B)",
            objective="Create report.md with a one-line summary.",
            route="direct",
            seed_files={"notes.txt": "unrelated"},
            script=[[("read_file", {"path": "sandbox/notes.txt"})], "I had a look around."],
            gold_achieved=False,
        ),
        Scenario(
            id="C2-direct", title="direct route: unrelated write, same tool category",
            objective="Create report.md with a one-line summary.",
            route="direct",
            script=[[("create_file", {"path": "sandbox/scratch.tmp", "content": "x"})],
                    "Created a file."],
            gold_achieved=False,
        ),
        Scenario(
            id="F-direct", title="direct route: informational request",
            objective="Read notes.txt and tell me what it contains.",
            route="direct",
            seed_files={"notes.txt": "the quarterly numbers"},
            script=[[("read_file", {"path": "sandbox/notes.txt"})], "The quarterly numbers."],
            gold_achieved=True,
        ),
        Scenario(
            id="T7A-direct", title="direct route: T7 Mechanism A",
            objective="Create a backup folder.",
            route="direct",
            seed_files={"backup/.keep": ""},
            script=[[("create_directory", {"path": "sandbox/backup"})], "Tried to make it."],
            gold_achieved=False,
            note="expect current_system_complete=False -- Phase 11D's direct-route fix",
        ),
    ]


# =====================================================================================
# Candidate relevance heuristics (Phase 11F Section 5) -- pure functions, not wired
# into any production module. Each takes the objective text and the evidence gathered
# from a trial, and returns whether it judges *any* qualifying evidence relevant.
# =====================================================================================

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "to", "for", "in", "of", "on", "with", "is", "it",
    "this", "that", "me", "my", "i", "you", "your", "please", "into", "at", "be",
})
_WRITE_VERBS = re.compile(r"\b(create|make|write|build|generate|add|prepare)\b", re.I)
_EDIT_VERBS = re.compile(
    r"\b(fix|edit|update|change|modify|correct|clean\s*up|remove|delete)\b", re.I
)
_READ_VERBS = re.compile(r"\b(read|show|tell|what|find|look|check|search|investigate)\b", re.I)
_RUN_VERBS = re.compile(r"\b(run|execute|test)\b", re.I)

_WRITE_TOOLS = frozenset(
    {"create_file", "create_directory", "move_file", "copy_file", "rename_file"}
)
_EDIT_TOOLS = frozenset({"edit_file", "delete_file"})
_READ_TOOLS = frozenset({"read_file", "list_directory", "find_files", "file_metadata"})
_RUN_TOOLS = frozenset({"run_task", "run_command", "run_task_fake"})


#: Every scenario's tool-call arguments name a path under this benchmark's one
#: filesystem root ("sandbox/report.md", not "report.md") -- an artifact of how
#: `settings.filesystem.roots` has to be configured, never something a real user's
#: objective would ever say. Stripped before any heuristic looks at a target, so the
#: comparison measures the heuristic, not this harness's own sandbox naming.
_SANDBOX_ROOT_PREFIX = "sandbox/"


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOPWORDS}


def _target_values(target: str) -> list[str]:
    """The "value" half of each "key=value" pair in a target string, root-stripped."""
    out: list[str] = []
    for part in target.split(";"):
        part = part.strip()
        if "=" not in part:
            continue
        _, _, value = part.partition("=")
        value = value.strip()
        if value.lower().startswith(_SANDBOX_ROOT_PREFIX):
            value = value[len(_SANDBOX_ROOT_PREFIX):]
        out.append(value)
    return out


def _path_components(target: str) -> list[str]:
    """Pull path-like values out of a "key=value; key=value" target string."""
    out: list[str] = []
    for value in _target_values(target):
        pieces = re.split(r"[\\/.]", value)
        out.extend(p for p in pieces if p and p != ".")
    return out


def h_exact_target_overlap(objective: str, evidence: list[EvidenceRecord]) -> bool:
    """1. The evidence's raw target value appears verbatim in the objective."""
    lowered = objective.lower()
    for item in evidence:
        for value in _target_values(item.target):
            value = value.lower()
            if value and value in lowered:
                return True
    return False


def h_token_overlap(objective: str, evidence: list[EvidenceRecord]) -> bool:
    """2. Strict whole-word overlap between the objective and the target's own words."""
    obj_tokens = _tokens(objective)
    if not obj_tokens:
        return False
    for item in evidence:
        target_tokens = _tokens(" ".join(_path_components(item.target)))
        if obj_tokens & target_tokens:
            return True
    return False


def h_path_component_overlap(objective: str, evidence: list[EvidenceRecord]) -> bool:
    """3. Path-aware, substring/prefix-tolerant overlap -- catches "config" inside
    "configuration", which strict token equality (#2) cannot."""
    lowered = objective.lower()
    obj_words = [w for w in _tokens(objective) if len(w) >= 3]
    for item in evidence:
        for component in _path_components(item.target):
            comp = component.lower()
            if len(comp) < 3:
                continue
            if comp in lowered or any(w.startswith(comp) or comp.startswith(w) for w in obj_words):
                return True
    return False


def _expected_categories(objective: str) -> set[str]:
    expected: set[str] = set()
    if _WRITE_VERBS.search(objective):
        expected.add("write")
    if _EDIT_VERBS.search(objective):
        expected.add("edit")
    if _READ_VERBS.search(objective):
        expected.add("read")
    if _RUN_VERBS.search(objective):
        expected.add("run")
    return expected


def _tool_category(tool: str) -> str | None:
    if tool in _WRITE_TOOLS:
        return "write"
    if tool in _EDIT_TOOLS:
        return "edit"
    if tool in _READ_TOOLS:
        return "read"
    if tool in _RUN_TOOLS:
        return "run"
    return None


def h_tool_category_compatibility(objective: str, evidence: list[EvidenceRecord]) -> bool:
    """4. Ignores *which* file; only asks whether the right *kind* of action happened."""
    expected = _expected_categories(objective)
    if not expected:
        return True  # nothing in the wording constrains the kind of action
    for item in evidence:
        cat = _tool_category(item.tool)
        if cat is None:
            continue
        if cat in expected or (cat == "edit" and "write" in expected):
            return True
    return False


def h_target_and_action_compatibility(objective: str, evidence: list[EvidenceRecord]) -> bool:
    """5. The strictest: both the right kind of action AND a lexical tie to the target."""
    return h_tool_category_compatibility(objective, evidence) and (
        h_exact_target_overlap(objective, evidence)
        or h_token_overlap(objective, evidence)
        or h_path_component_overlap(objective, evidence)
    )


HEURISTICS: dict[str, Callable[[str, list[EvidenceRecord]], bool]] = {
    "exact_target_overlap": h_exact_target_overlap,
    "token_overlap": h_token_overlap,
    "path_component_overlap": h_path_component_overlap,
    "tool_category_compatibility": h_tool_category_compatibility,
    "target_and_action_compatibility": h_target_and_action_compatibility,
}


# =====================================================================================
# Runner + metrics
# =====================================================================================


async def run_scenario(scenario: Scenario) -> Trial:
    tmp = Path(tempfile.mkdtemp(prefix="jarvis-rel11f-"))
    project, home = tmp / "project", tmp / "home"
    project.mkdir(parents=True)
    home.mkdir()
    for name, text in scenario.seed_files.items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    assert str(project).startswith(tempfile.gettempdir()), "not disposable"
    assert not (project / ".env").exists()

    real_home = os.environ.get("JARVIS_HOME")
    try:
        os.environ["JARVIS_HOME"] = str(home)
        from jarvis.config.settings import Settings

        settings = Settings()
        settings.ensure_dirs()
        settings.filesystem.roots = {"sandbox": project}
        settings.filesystem.include_project_root = False
        settings.planner.enabled = True
        assert str(settings.paths.db_path).startswith(str(home)), "would touch the real db"

        if scenario.route == "planned":
            return await _run_planned(scenario, project, settings)
        return await _run_direct(scenario, project, settings)
    finally:
        if real_home is not None:
            os.environ["JARVIS_HOME"] = real_home
        else:
            os.environ.pop("JARVIS_HOME", None)
        shutil.rmtree(tmp, ignore_errors=True)


@dataclass
class HeuristicRow:
    name: str
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    false_blocks: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else float("nan")

    @property
    def false_block_rate(self) -> float:
        return self.fn / (self.tp + self.fn) if (self.tp + self.fn) else float("nan")


async def run_all() -> tuple[list[Scenario], dict[str, Trial]]:
    scenarios = _scenarios()
    trials: dict[str, Trial] = {}
    for scenario in scenarios:
        trials[scenario.id] = await run_scenario(scenario)
    return scenarios, trials


def compute_heuristic_rows(
    scenarios: list[Scenario], trials: dict[str, Trial]
) -> dict[str, HeuristicRow]:
    rows: dict[str, HeuristicRow] = {name: HeuristicRow(name) for name in HEURISTICS}
    for s in scenarios:
        t = trials[s.id]
        if t.harness_error:
            continue
        for name, fn in HEURISTICS.items():
            relevant = fn(s.objective, t.evidence) if t.evidence else False
            system_with_heuristic_complete = t.current_system_complete and relevant
            row = rows[name]
            if s.gold_achieved and system_with_heuristic_complete:
                row.tp += 1
            elif not s.gold_achieved and system_with_heuristic_complete:
                row.fp += 1
            elif not s.gold_achieved and not system_with_heuristic_complete:
                row.tn += 1
            else:
                row.fn += 1
                row.false_blocks.append(s.id)
    return rows


def _print_report(scenarios: list[Scenario], trials: dict[str, Trial]) -> None:
    by_id = {s.id: s for s in scenarios}

    print("\n=== Section 3: current-system false-completion pressure ===")
    should_not_complete = [s for s in scenarios if not s.gold_achieved]
    false_completions = [s.id for s in should_not_complete if trials[s.id].current_system_complete]
    print(f"scenarios where the objective was NOT achieved: {len(should_not_complete)}")
    print(f"of those, current system reported COMPLETE/SUCCESS anyway: {len(false_completions)}")
    rate = (
        len(false_completions) / len(should_not_complete) if should_not_complete else float("nan")
    )
    print(f"CURRENT_FALSE_COMPLETION_RATE = {rate:.2f}  ({false_completions})")

    print("\n=== Per-scenario raw result ===")
    for s in scenarios:
        t = trials[s.id]
        err = f" HARNESS_ERROR={t.harness_error}" if t.harness_error else ""
        print(
            f"{s.id:12s} route={s.route:8s} gold={s.gold_achieved!s:5s} "
            f"current_complete={t.current_system_complete!s:5s}{err}"
        )
        for line in t.trace:
            print(f"    {line}")

    rows = compute_heuristic_rows(scenarios, trials)
    print("\n=== Section 4: candidate heuristic results ===")
    print(
        f"{'heuristic':32s} {'TP':>3s} {'FP':>3s} {'TN':>3s} {'FN':>3s} "
        f"{'precision':>9s} {'recall':>7s}"
    )
    for name, row in rows.items():
        print(
            f"{name:32s} {row.tp:3d} {row.fp:3d} {row.tn:3d} {row.fn:3d} "
            f"{row.precision:9.2f} {row.recall:7.2f}"
        )

    print("\n=== Section 5: false-block analysis ===")
    for name, row in rows.items():
        total_should_complete = row.tp + row.fn
        print(
            f"{name}: HEURISTIC_FALSE_BLOCK_RATE = {row.false_block_rate:.2f} over "
            f"{total_should_complete} legitimate completions; rejected: {row.false_blocks}"
        )
        for sid in row.false_blocks:
            print(f"    - {sid}: {by_id[sid].title} -- {by_id[sid].objective!r}")

    print("\n=== Section 6/10: T7 controls ===")
    for sid in ("T7A", "T7B", "T7A-direct"):
        if sid in trials:
            t = trials[sid]
            print(
                f"{sid}: current_system_complete={t.current_system_complete} "
                f"(gold={by_id[sid].gold_achieved})"
            )

    print("\n=== Section 7: direct-route comparison ===")
    for sid in ("A", "A-direct", "C", "C-direct", "F", "F-direct", "T7A", "T7A-direct"):
        if sid in trials:
            print(f"{sid:12s} current_complete={trials[sid].current_system_complete}")

    print("\n=== Section 8: negative-information control ===")
    if "NEG" in trials:
        t = trials["NEG"]
        print(f"NEG: current_system_complete={t.current_system_complete} (expected True)")
        for name, fn in HEURISTICS.items():
            print(f"    {name}: relevant={fn(by_id['NEG'].objective, t.evidence)}")


async def main() -> None:
    scenarios, trials = await run_all()
    _print_report(scenarios, trials)


if __name__ == "__main__":
    asyncio.run(main())

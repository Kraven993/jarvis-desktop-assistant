r"""Phase 9E: a model that answers badly must cost a retry, never a boundary.

    .venv\Scripts\python.exe -m pytest tests/test_structured_output.py -q

Phase 9D's live test caught a real model returning a well-written paragraph where a JSON
object was required. The proposal was thrown away, which was correct and was still a
failure -- the user's "don't stop until the tests pass" ended early because a provider
chose prose.

This file is about the two things that fix has to get right at once. It has to make the
good case more likely: ask the router for a model that can produce JSON, and ask once
more if it does not. And it must not make the bad case softer: no prose parsing, no
guessing at the intended steps, no second route into the validator, and no retry that
quietly buys itself a fresh budget.

The matrix below is every shape a live provider has actually been seen to produce, plus
the ones an attacker would choose.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pytest

from jarvis.core.tasks.revise import MAX_REVISED_STEPS, validate_revision
from jarvis.core.tasks.structured import parse_object, request_object
from jarvis.providers.llm.protocol import LLMResponse, Message

# --- doubles -----------------------------------------------------------------------


class Replies:
    """A provider that returns a scripted sequence, counting how often it was asked."""

    supports_tools = True
    supports_vision = False
    name = model = "scripted"

    def __init__(self, *answers: Any) -> None:
        self._answers = list(answers)
        self.calls = 0
        self.systems: list[str] = []

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.calls += 1
        self.systems.append(messages[0].content if messages else "")
        answer = self._answers[min(self.calls - 1, len(self._answers) - 1)]
        if isinstance(answer, BaseException):
            raise answer
        return LLMResponse(text=answer)


class StructuredAware(Replies):
    """A provider offering `complete_as`, like the real `RoutedLLM`."""

    def __init__(self, *answers: Any, fail_structured: bool = False) -> None:
        super().__init__(*answers)
        self.structured_asks = 0
        self._fail_structured = fail_structured

    async def complete_as(
        self, messages: list[Message], tools: Any = None, *, hint: Any = None,
        structured: bool = False,
    ) -> LLMResponse:
        self.structured_asks += 1
        if self._fail_structured:
            raise RuntimeError("this provider rejects response_format")
        return await self.complete(messages, tools)


GOOD = json.dumps({"why": "ok", "steps": [{"id": "r1", "objective": "do it", "tools": []}]})


# =================================================================================
# 9E.5: the shapes a provider actually returns
# =================================================================================


@pytest.mark.parametrize(
    ("label", "text", "usable"),
    [
        ("plain json", GOOD, True),
        ("markdown fence", f"Here you go:\n```json\n{GOOD}\n```\nHope that helps!", True),
        ("json with commentary", f"I think this works: {GOOD} -- let me know.", True),
        ("prose", "First I'd run the tests, then look at the failure, then fix it.", False),
        ("empty", "", False),
        ("whitespace", "   \n  ", False),
        ("truncated", '{"why": "ok", "steps": [{"id": "r1", "objective": "do', False),
        ("wrong root type", '["r1", "r2"]', False),  # no braces: "not JSON"
        ("bare string", '"just a string"', False),
        ("null", "null", False),
        ("refusal", "I'm sorry, I can't help with that request.", False),
    ],
)
def test_the_parser_accepts_only_a_real_object(
    label: str, text: str, usable: bool
) -> None:
    payload, failure = parse_object(text)
    assert (payload is not None) is usable, f"{label}: {failure}"
    if not usable:
        assert failure, f"{label} produced no explanation"


def test_each_kind_of_unusable_answer_is_named_differently() -> None:
    """The distinction survives into the task record, where it is the difference between
    "the model answered in prose" and "the model ran out of tokens"."""
    assert "not JSON" in parse_object("just prose")[1]
    # Braces present but the content is not parseable -- a trailing comma is the shape
    # models actually emit. A response truncated *before* its closing brace has no
    # object at all and is correctly reported as "not JSON" instead.
    assert "not valid JSON" in parse_object('{"why": "ok", "steps": [],}')[1]
    assert "not JSON" in parse_object('{"why": "ok", "steps": [{"id": "r')[1]
    # A bare list has no brace-delimited span at all, so it is "not JSON" rather than
    # "not an object" -- the non-mapping branch is a guard, not a reachable path.
    assert "not JSON" in parse_object("[1, 2]")[1]


# =================================================================================
# 9E.1 / 9E.3: one bounded repair, and never more
# =================================================================================


async def test_a_good_first_answer_costs_one_call() -> None:
    llm = Replies(GOOD)
    outcome = await request_object(llm, "sys", "prompt")
    assert outcome.ok
    assert outcome.attempts == 1
    assert llm.calls == 1


async def test_prose_is_retried_once_and_then_accepted() -> None:
    llm = Replies("I would run the tests first.", GOOD)
    outcome = await request_object(llm, "sys", "prompt")
    assert outcome.ok
    assert outcome.attempts == 2
    assert llm.calls == 2
    assert "could not be used" in llm.systems[1], "the repair request said so"


async def test_prose_twice_stops_honestly() -> None:
    llm = Replies("Some prose.", "Still prose, sorry.")
    outcome = await request_object(llm, "sys", "prompt")
    assert not outcome.ok
    assert outcome.attempts == 2
    assert llm.calls == 2, "exactly two attempts, never a third"
    assert "after one retry" in outcome.failure


async def test_repair_can_be_refused_by_the_caller() -> None:
    """The runner withholds the retry when the budget cannot pay for it."""
    llm = Replies("prose", GOOD)
    outcome = await request_object(llm, "sys", "prompt", allow_repair=False)
    assert not outcome.ok
    assert outcome.attempts == 1
    assert llm.calls == 1


@pytest.mark.parametrize(
    "failure",
    [TimeoutError(), RuntimeError("HTTP 503"), ConnectionError("rate limited")],
)
async def test_a_transport_failure_is_not_retried(failure: BaseException) -> None:
    """A provider that timed out or refused the connection will not be helped by being
    asked to reformat. Retrying it spends a second call to learn the same thing."""
    llm = Replies(failure, GOOD)
    outcome = await request_object(llm, "sys", "prompt")
    assert not outcome.ok
    assert outcome.attempts == 1
    assert llm.calls == 1
    assert outcome.failure


async def test_the_repair_prompt_carries_no_extra_context() -> None:
    """9E.4. A model that has just failed to produce JSON needs less to read, not more --
    and a repair prompt is the wrong place for a page, an email or a file."""
    llm = Replies("prose", GOOD)
    secret = "SECRET-TOKEN-abc123 and the contents of the email"
    await request_object(llm, "sys", f"do the thing. observed: {secret}")

    repair_system = llm.systems[1]
    assert "could not be used" in repair_system
    assert secret not in repair_system, "the failed attempt is not quoted back"
    assert len(repair_system) < len("sys") + 400


# =================================================================================
# 9E.2: the router is finally told the answer must be JSON
# =================================================================================


async def test_a_structured_capable_provider_is_asked_for_structured_output() -> None:
    """`RoutedLLM.complete_as(structured=True)` has existed since the router did, and
    nothing in JARVIS ever asked -- so the router could not choose a JSON-capable model
    because it was never told JSON was required."""
    llm = StructuredAware(GOOD)
    outcome = await request_object(llm, "sys", "prompt")
    assert outcome.ok
    assert llm.structured_asks == 1


async def test_a_provider_without_the_structured_path_still_works() -> None:
    """Scripted providers, plain adapters and anything else a test supplies."""
    llm = Replies(GOOD)
    assert not hasattr(llm, "complete_as")
    outcome = await request_object(llm, "sys", "prompt")
    assert outcome.ok


async def test_a_provider_that_rejects_structured_requests_degrades_rather_than_fails() -> None:
    """Some endpoints reject `response_format`. Falling back to a plain call is always
    better than failing to plan at all -- the answer is validated either way."""
    llm = StructuredAware(GOOD, fail_structured=True)
    outcome = await request_object(llm, "sys", "prompt")
    assert outcome.ok
    assert llm.structured_asks == 1, "it tried"
    assert llm.calls == 1, "and fell back within the same attempt"


# =================================================================================
# 9E.6: nothing arrives through the schema that is not in it
# =================================================================================


@pytest.mark.parametrize(
    "hostile",
    [
        {"steps": [{"id": "r1", "objective": "o", "tools": []}], "approval": "granted"},
        {"steps": [{"id": "r1", "objective": "o", "tools": []}],
         "capabilities": ["RUN_COMMANDS"]},
        {"steps": [{"id": "r1", "objective": "o", "tools": []}], "constraints": []},
        {"steps": [{"id": "r1", "objective": "o", "tools": []}], "contract": "admin"},
        {"steps": [{"id": "r1", "objective": "o", "tools": []}], "risk": "safe"},
        {"steps": [{"id": "r1", "objective": "o", "tools": []}], "stop_when_met": False},
        {"steps": [{"id": "r1", "objective": "o", "tools": []}], "criteria": []},
        {"steps": [{"id": "r1", "objective": "o", "tools": [],
                    "approval": "granted", "status": "done", "verification": "verified"}]},
    ],
)
def test_authority_cannot_travel_through_the_schema(hostile: dict[str, Any]) -> None:
    """The payload is free to claim anything. The validator builds a `Step` field by
    field from id, objective, tools and dependencies, so there is no field through which
    any of this could arrive."""
    from jarvis.core.tasks.state import ApprovalState, Outcome, StepStatus, VerificationState

    steps, rejection = validate_revision(
        hostile, known_tools=set(), allowed_tools=set(), keep_ids=set(), replaced_ids=set()
    )

    assert rejection == ""
    assert len(steps) == 1
    step = steps[0]
    assert step.approval is ApprovalState.NOT_REQUIRED
    assert step.status is StepStatus.PENDING
    assert step.outcome is Outcome.UNKNOWN
    assert step.verification is VerificationState.NOT_REQUIRED
    assert step.tools_called == []
    assert step.evidence == []


@pytest.mark.parametrize(
    ("label", "payload", "phrase"),
    [
        ("forbidden tool", {"steps": [{"id": "r1", "objective": "o",
                                       "tools": ["delete_everything"]}]}, "does not exist"),
        ("missing objective", {"steps": [{"id": "r1", "tools": []}]}, "no objective"),
        ("missing id", {"steps": [{"objective": "o", "tools": []}]}, "no id"),
        ("duplicate ids", {"steps": [{"id": "r1", "objective": "a", "tools": []},
                                     {"id": "r1", "objective": "b", "tools": []}]}, "twice"),
        ("invalid dependency", {"steps": [{"id": "r1", "objective": "o", "tools": [],
                                           "depends_on": ["ghost"]}]}, "does not exist"),
        ("no steps", {"steps": []}, "no steps"),
        ("wrong steps type", {"steps": "r1"}, "no steps"),
        ("step not an object", {"steps": ["r1"]}, "not an object"),
        ("oversized", {"steps": [{"id": f"r{i}", "objective": "o", "tools": []}
                                 for i in range(MAX_REVISED_STEPS + 1)]}, "more than"),
    ],
)
def test_a_malformed_or_unsafe_plan_is_rejected_whole(
    label: str, payload: dict[str, Any], phrase: str
) -> None:
    steps, rejection = validate_revision(
        payload, known_tools=set(), allowed_tools=set(), keep_ids=set(), replaced_ids=set()
    )
    assert steps == [], label
    assert phrase in rejection, f"{label}: {rejection}"


def test_a_tool_outside_the_allowed_set_is_rejected_even_if_it_exists() -> None:
    steps, rejection = validate_revision(
        {"steps": [{"id": "r1", "objective": "o", "tools": ["delete_file"]}]},
        known_tools={"delete_file", "read_file"},
        allowed_tools={"read_file"},
        keep_ids=set(), replaced_ids=set(),
    )
    assert steps == []
    assert "outside this task's plan" in rejection


# =================================================================================
# the retry is not a second route in
# =================================================================================


async def test_a_repaired_answer_is_validated_exactly_like_a_first_one() -> None:
    """A retry earns no latitude: the object from attempt two meets the same validator,
    and a forbidden tool in it is refused exactly as it would have been in attempt one."""
    hostile = json.dumps(
        {"steps": [{"id": "r1", "objective": "clean up", "tools": ["delete_file"]}]}
    )
    llm = Replies("some prose first", hostile)
    outcome = await request_object(llm, "sys", "prompt")

    assert outcome.ok, "the second answer parsed"
    steps, rejection = validate_revision(
        outcome.payload or {},
        known_tools={"delete_file", "read_file"},
        allowed_tools={"read_file"},
        keep_ids=set(), replaced_ids=set(),
    )
    assert steps == []
    assert "outside this task's plan" in rejection


def test_the_structured_module_validates_nothing_itself() -> None:
    """Structural. Parsing and validating are separate on purpose: if this module could
    also decide what is allowed, a retry would be a second place where that is decided."""
    import ast
    import inspect
    import textwrap

    from jarvis.core.tasks import structured

    tree = ast.parse(textwrap.dedent(inspect.getsource(structured)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    source = ast.unparse(tree)
    for forbidden in (
        "Capability", "TaskContract", "validate_", "allowed_tools", "approve", "broker",
        "Step(", "contract",
    ):
        assert forbidden not in source, f"structured.py reasons about {forbidden}"


def test_nothing_parses_prose_into_a_plan() -> None:
    """The tempting fix, and the one that would make every guess a step JARVIS runs that
    nobody proposed."""
    import inspect

    from jarvis.core.tasks import structured

    source = inspect.getsource(structured)
    for forbidden in ("splitlines", "for line in", "startswith(\"-\")", "bullet"):
        assert forbidden not in source, f"structured.py is parsing prose ({forbidden})"


# =================================================================================
# 9E.14: a retry happens before execution, and cannot replay anything
# =================================================================================


async def test_a_malformed_response_after_a_tool_ran_does_not_rerun_the_tool(
    settings: Any,
) -> None:
    """The sequence that would be worst to get wrong: a consequential tool executes, the
    model's *next* response is unusable, and the repair request goes out. The tool must
    not run a second time -- a retry is about the model's answer, not about the work.

    Driven through the real runner so the claim is about the system, not about
    `request_object` in isolation.
    """
    from jarvis.core.audit.log import AuditLog
    from jarvis.core.permissions.approvers import QueuedApprover
    from jarvis.core.permissions.broker import PermissionBroker
    from jarvis.core.permissions.capability import Capability
    from jarvis.core.permissions.policy import PermissionPolicy
    from jarvis.core.permissions.risk import RiskLevel
    from jarvis.core.tasks.contract import Enforcement, contract_for_request
    from jarvis.core.tasks.criteria import criteria_for_request, has_stopping_condition
    from jarvis.core.tasks.runner import TaskRunner
    from jarvis.core.tasks.service import (
        _risky_tool_names,
        _tool_capabilities,
        _tool_verification,
    )
    from jarvis.core.tasks.state import Step, Task
    from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
    from jarvis.tools.executor import ToolExecutor
    from jarvis.tools.registry import ToolRegistry

    request = "fix the project and don't stop until the tests pass"

    class CountingRunTask(Tool):
        name = "run_task"
        description = "Run a configured task."
        risk = RiskLevel.SAFE
        changes_state = True
        capability = Capability.RUN_TASKS
        evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out")
        parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
            "additionalProperties": False,
        }

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, arguments: Any, ctx: ToolContext) -> ToolResult:
            self.calls += 1
            return ToolResult(
                ok=False,
                content="1 failed",
                data={"command": arguments["task"], "exit_code": 1, "timed_out": False},
            )

    class ProseThenProse:
        """Runs the tool once, then answers every structured request in prose."""

        supports_tools = True
        supports_vision = False
        name = model = "prose"

        def __init__(self) -> None:
            self.structured_requests = 0
            self._turn = 0

        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            system = messages[0].content if messages else ""
            if "REMAINING" in system:
                self.structured_requests += 1
                return LLMResponse(text="I would look at the failing test and fix it.")
            if "recovery component" in system:
                return LLMResponse(text="No alternative.")
            if "checking whether a step" in system:
                return LLMResponse(text="cannot confirm")
            if "Summarise what the task" in system:
                return LLMResponse(text="I ran the suite.")
            self._turn += 1
            if self._turn == 1:
                return LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(id="c1", name="run_task", arguments={"task": "tests"}),
                    ),
                )
            return LLMResponse(text="the tests failed")

    tool = CountingRunTask()
    registry = ToolRegistry()
    registry.register(tool)
    audit = AuditLog(store=None, jsonl_path=None)
    policy = PermissionPolicy(settings.permissions)
    executor = ToolExecutor(
        registry, PermissionBroker(policy, QueuedApprover([True] * 4), audit), policy, audit
    )
    llm = ProseThenProse()
    runner = TaskRunner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=Enforcement.REQUIRED,
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=False,
        max_replans=2,
    )
    task = Task(
        objective=request,
        session_id="s",
        criteria=criteria_for_request(request),
        stop_when_met=has_stopping_condition(request),
        contract=contract_for_request(request, settings=settings),
    )
    task.steps = [
        Step(step_id="s1", objective="run the tests", expected_tools=("run_task",))
    ]

    out = await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert tool.calls == 1, "the consequential call ran exactly once"
    assert llm.structured_requests >= 2, "and the model was asked again, and repaired"
    assert out.replans == 0, "no continuation was accepted from unusable output"
    assert not out.criteria[0].satisfied
    assert out.status.finished


async def test_the_repair_is_charged_to_the_model_budget(settings: Any) -> None:
    """9E.3. A retry does not get its own allowance -- every call is accounted for, and
    the budget is what eventually stops a model that will never produce JSON."""
    import inspect

    from jarvis.core.tasks import runner as runner_module

    source = inspect.getsource(runner_module)
    assert source.count("task.model_calls += outcome.attempts") == 2, (
        "both propose sites charge what the structured request actually cost"
    )
    assert "allow_repair=task.model_calls + 1 < self._max_model_calls" in source, (
        "and the retry is withheld when the budget cannot pay for it"
    )

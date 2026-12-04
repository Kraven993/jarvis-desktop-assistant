r"""The executor's `approval` stamp: empty exactly when a call never got past the gate.

    .venv\Scripts\python.exe -m pytest tests/test_executor_approval_contract.py -q

Both the planned route (`TaskRunner._run_step`) and the direct route (`AgentLoop._iterate`) now
read ``not result.ok and not result.approval`` as "this call was stopped before it ran", and
excuse such a call when the same tool is then called successfully. That is only safe if the
contract holds on *every* return path of the one production executor -- a call that ran and
failed must never come back with an empty stamp, or a genuine failed write could be excused.
Each path is exercised here against the real `ToolExecutor`, broker and policy.
"""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import QueuedApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry

_ARGS: dict[str, Any] = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}


class Behaving(Tool):
    """Does whatever `mode` says, after passing the gate."""

    name = "act"
    description = "Act."
    changes_state = True
    risk = RiskLevel.SAFE
    parameters: ClassVar[dict[str, Any]] = _ARGS
    mode: ClassVar[str] = "ok"

    def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
        return "that path is not allowed" if arguments.get("path") == "forbidden" else None

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        mode = type(self).mode
        if mode == "raise":
            raise RuntimeError("the tool crashed")
        if mode == "hang":
            await asyncio.sleep(5)
        if mode == "fail":
            return ToolResult.failure("the disk is full")
        return ToolResult.success("done")


class Guarded(Behaving):
    name = "guarded"
    risk = RiskLevel.CONFIRM


@pytest.fixture(autouse=True)
def _reset() -> Any:
    Behaving.mode = "ok"
    yield
    Behaving.mode = "ok"


def _executor(settings: Settings, *, answers: list[bool] | None = None) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_all([Behaving(), Guarded()])
    audit = AuditLog(store=None, jsonl_path=None)
    policy = PermissionPolicy(settings.permissions)
    broker = PermissionBroker(policy, QueuedApprover(answers or []), audit, None)
    return ToolExecutor(registry, broker, policy, audit, None, timeout_s=0.3)


async def _call(settings: Settings, name: str, args: dict[str, Any], **kw: Any) -> ToolResult:
    return await _executor(settings, **kw).execute(
        ToolCall(id="1", name=name, arguments=args), ToolContext(session_id="t", settings=settings)
    )


# --- stopped before the gate: empty ------------------------------------------------------------


async def test_an_unknown_tool_is_stopped_before_the_gate(settings: Settings) -> None:
    result = await _call(settings, "no_such_tool", {"path": "a"})
    assert not result.ok and result.approval == ""


async def test_arguments_that_fail_the_schema_are_stopped_before_the_gate(
    settings: Settings,
) -> None:
    result = await _call(settings, "act", {"path": 5})
    assert not result.ok and result.approval == ""


async def test_a_failed_precheck_is_stopped_before_the_gate(settings: Settings) -> None:
    result = await _call(settings, "act", {"path": "forbidden"})
    assert not result.ok and result.approval == ""


# --- past the gate: always stamped, whatever happened ------------------------------------------


@pytest.mark.parametrize("mode", ["ok", "fail", "raise", "hang"])
async def test_every_call_that_ran_is_stamped_however_it_ended(
    settings: Settings, mode: str
) -> None:
    Behaving.mode = mode

    result = await _call(settings, "act", {"path": "a"})

    assert result.ok is (mode == "ok")
    assert result.approval, f"a call that ran ({mode}) came back unstamped"


async def test_a_denied_call_is_stamped_denied(settings: Settings) -> None:
    result = await _call(settings, "guarded", {"path": "a"}, answers=[False])
    assert not result.ok and result.approval == "denied"


@pytest.mark.parametrize("mode", ["ok", "fail"])
async def test_an_approved_call_is_stamped_granted_whether_or_not_it_worked(
    settings: Settings, mode: str
) -> None:
    Behaving.mode = mode
    result = await _call(settings, "guarded", {"path": "a"}, answers=[True])
    assert result.approval == "granted"

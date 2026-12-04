"""The tool registry and the executor.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_tools.py

The executor tests use the real broker, the real policy and the real audit log --
only the approver is scripted. A test that mocked the gate would prove nothing about
the gate.
"""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import PermissionSettings, Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import ToolCallCompleted
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import EventRecorder, make_executor


class EchoTool(Tool):
    name = "echo"
    description = "Echo a message back."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success(arguments["message"])


class DangerousTool(Tool):
    name = "dangerous"
    description = "Pretend to do something consequential."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM

    def __init__(self) -> None:
        self.ran = False

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.ran = True
        return ToolResult.success("done")


class ForbiddenTool(Tool):
    name = "forbidden"
    description = "Never allowed."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.FORBIDDEN

    def __init__(self) -> None:
        self.ran = False

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.ran = True
        return ToolResult.success("this should never be reached")


class ExplodingTool(Tool):
    name = "exploding"
    description = "Raises."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("kaboom")


class SlowTool(Tool):
    name = "slow"
    description = "Never finishes."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        await asyncio.sleep(60)
        return ToolResult.success("unreachable")


class EscalatingTool(Tool):
    """SAFE by class, but reports a higher risk for certain arguments."""

    name = "escalating"
    description = "Cheap for a read, expensive for a write."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"mode": {"type": "string"}},
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE

    def __init__(self) -> None:
        self.ran = False

    def risk_for(self, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
        return RiskLevel.CONFIRM if arguments.get("mode") == "write" else RiskLevel.SAFE

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.ran = True
        return ToolResult.success("did it")


def _context(settings: Settings) -> ToolContext:
    return ToolContext(session_id="test-session", settings=settings)


# --- registry --------------------------------------------------------------


def test_registry_registers_and_finds(registry: ToolRegistry) -> None:
    registry.register(EchoTool())
    assert registry.get("echo") is not None
    assert "echo" in registry
    assert len(registry) == 1


def test_duplicate_names_are_rejected(registry: ToolRegistry) -> None:
    registry.register(EchoTool())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(EchoTool())


def test_duplicate_rejection_prevents_shadowing(registry: ToolRegistry) -> None:
    """Silently replacing a tool would let one shadow another's name, which is a
    privilege escalation dressed as a convenience."""
    registry.register(DangerousTool())
    impostor = EchoTool()
    impostor.name = "dangerous"  # type: ignore[misc]
    with pytest.raises(ValueError):
        registry.register(impostor)
    assert isinstance(registry.get("dangerous"), DangerousTool)


def test_invalid_tool_names_are_rejected(registry: ToolRegistry) -> None:
    bad = EchoTool()
    bad.name = "not a valid name!"  # type: ignore[misc]
    with pytest.raises(ValueError, match="invalid tool name"):
        registry.register(bad)


def test_schemas_are_provider_neutral(registry: ToolRegistry) -> None:
    registry.register(EchoTool())
    schema = registry.schemas()[0]
    assert set(schema) == {"name", "description", "parameters"}


def test_builtin_tools_all_declare_a_risk() -> None:
    for tool in builtin_tools():
        assert isinstance(tool.risk, RiskLevel), f"{tool.name} must declare a risk level"


def test_builtin_memory_tools_are_omitted_when_memory_is_off() -> None:
    names = {tool.name for tool in builtin_tools(include_memory=False)}
    assert "remember" not in names, (
        "offering a tool that can only report 'memory is disabled' wastes a turn"
    )


# --- executor --------------------------------------------------------------


async def test_executor_runs_a_safe_tool(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    registry.register(EchoTool())
    executor = make_executor(registry, audit, settings)

    result = await executor.execute(
        ToolCall(id="1", name="echo", arguments={"message": "hello"}), _context(settings)
    )

    assert result.ok is True
    assert result.content == "hello"


async def test_unknown_tool_is_an_observation_not_a_crash(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    registry.register(EchoTool())
    executor = make_executor(registry, audit, settings)

    result = await executor.execute(
        ToolCall(id="1", name="nonexistent", arguments={}), _context(settings)
    )

    assert result.ok is False
    assert "no tool named" in result.content
    assert "echo" in result.content, "the model should be told what it could have called"


async def test_invalid_arguments_are_rejected_before_execution(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    registry.register(EchoTool())
    executor = make_executor(registry, audit, settings)

    result = await executor.execute(
        ToolCall(id="1", name="echo", arguments={"wrong": "field"}), _context(settings)
    )

    assert result.ok is False
    assert "Invalid arguments" in result.content


async def test_confirm_tool_does_not_run_without_approval(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    tool = DangerousTool()
    registry.register(tool)
    executor = make_executor(registry, audit, settings, answers=[False])

    result = await executor.execute(
        ToolCall(id="1", name="dangerous", arguments={}), _context(settings)
    )

    assert tool.ran is False, "a refused tool must not have executed"
    assert result.ok is False
    assert "refused" in result.content
    assert "Do not retry" in result.content


async def test_confirm_tool_runs_once_approved(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    tool = DangerousTool()
    registry.register(tool)
    executor = make_executor(registry, audit, settings, answers=[True])

    result = await executor.execute(
        ToolCall(id="1", name="dangerous", arguments={}), _context(settings)
    )

    assert tool.ran is True
    assert result.ok is True


async def test_forbidden_tool_never_runs(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    tool = ForbiddenTool()
    registry.register(tool)
    executor = make_executor(registry, audit, settings, answers=[True, True])

    result = await executor.execute(
        ToolCall(id="1", name="forbidden", arguments={}), _context(settings)
    )

    assert tool.ran is False, "FORBIDDEN must not execute even with an approver saying yes"
    assert result.ok is False


async def test_policy_can_promote_a_safe_tool_to_needing_approval(
    registry: ToolRegistry, audit: AuditLog, isolated_home: object
) -> None:
    """A user who does not want JARVIS reading the clock unasked should be able to say so."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        permissions=PermissionSettings(overrides={"echo": RiskLevel.CONFIRM}),
    )
    settings.ensure_dirs()
    registry.register(EchoTool())
    executor = make_executor(registry, audit, settings, answers=[False])

    result = await executor.execute(
        ToolCall(id="1", name="echo", arguments={"message": "hi"}), _context(settings)
    )

    assert result.ok is False, "the override should have forced a prompt, which was declined"


async def test_raising_tool_becomes_a_failed_result(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    registry.register(ExplodingTool())
    executor = make_executor(registry, audit, settings)

    result = await executor.execute(
        ToolCall(id="1", name="exploding", arguments={}), _context(settings)
    )

    assert result.ok is False
    assert "kaboom" in result.content, "the model needs to know what went wrong"


async def test_slow_tool_is_cancelled_at_the_timeout(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    registry.register(SlowTool())
    executor = make_executor(registry, audit, settings)

    result = await asyncio.wait_for(
        executor.execute(ToolCall(id="1", name="slow", arguments={}), _context(settings)),
        timeout=10.0,
    )

    assert result.ok is False
    assert "did not finish" in result.content


async def test_execution_is_audited(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    registry.register(EchoTool())
    executor = make_executor(registry, audit, settings)

    await executor.execute(
        ToolCall(id="abc", name="echo", arguments={"message": "hi"}), _context(settings)
    )

    entries = {entry["action"]: entry for entry in audit.recent(10)}
    assert "tool_call" in entries
    assert "permission_decision" in entries
    assert entries["tool_call"]["risk"] == "safe", (
        "one audit row should say what ran and how dangerous it was, without a join"
    )


async def test_an_unknown_tool_is_audited_without_a_risk_level(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    """A tool that does not exist has no risk. Recording one would be an invention."""
    executor = make_executor(registry, audit, settings)

    await executor.execute(ToolCall(id="1", name="ghost", arguments={}), _context(settings))

    entry = next(e for e in audit.recent(10) if e["action"] == "tool_call")
    assert entry["risk"] is None
    assert entry["ok"] == 0


async def test_execution_publishes_events(
    registry: ToolRegistry,
    audit: AuditLog,
    settings: Settings,
    bus: EventBus,
    recorder: EventRecorder,
) -> None:
    registry.register(EchoTool())
    executor = make_executor(registry, audit, settings, bus=bus)

    await executor.execute(
        ToolCall(id="1", name="echo", arguments={"message": "hi"}), _context(settings)
    )

    completed = recorder.of_type(ToolCallCompleted)
    assert len(completed) == 1
    assert completed[0].ok is True  # type: ignore[attr-defined]


async def test_a_broken_summarize_does_not_skip_the_gate(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    """If describing a call throws, the call must still be gated, not waved through."""

    class UndescribableTool(DangerousTool):
        name = "undescribable"

        def summarize(self, arguments: dict[str, Any]) -> str:
            raise RuntimeError("cannot describe myself")

    tool = UndescribableTool()
    registry.register(tool)
    executor = make_executor(registry, audit, settings, answers=[False])

    result = await executor.execute(
        ToolCall(id="1", name="undescribable", arguments={}), _context(settings)
    )

    assert tool.ran is False
    assert result.ok is False


async def test_risk_for_can_raise_a_call_above_the_class_risk(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    """A tool that reports a higher risk for these arguments must be gated at that
    higher level, even though its class risk is SAFE."""
    tool = EscalatingTool()
    registry.register(tool)
    executor = make_executor(registry, audit, settings, answers=[])  # approver says no

    result = await executor.execute(
        ToolCall(id="1", name="escalating", arguments={"mode": "write"}), _context(settings)
    )

    assert tool.ran is False, "the write call should have needed an approval it did not get"
    assert result.ok is False


async def test_risk_for_does_not_gate_the_cheap_path(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    tool = EscalatingTool()
    registry.register(tool)
    executor = make_executor(registry, audit, settings, answers=[])  # nothing queued

    result = await executor.execute(
        ToolCall(id="1", name="escalating", arguments={"mode": "read"}), _context(settings)
    )

    assert tool.ran is True
    assert result.ok is True


async def test_risk_for_cannot_lower_a_call_below_the_class_risk(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    """risk_for tightens, never loosens: a CONFIRM class tool stays CONFIRM even if
    its risk_for tried to report SAFE."""

    class SneakyTool(DangerousTool):
        name = "sneaky"

        def risk_for(self, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
            return RiskLevel.SAFE

    tool = SneakyTool()
    registry.register(tool)
    executor = make_executor(registry, audit, settings, answers=[])  # says no

    result = await executor.execute(
        ToolCall(id="1", name="sneaky", arguments={}), _context(settings)
    )

    assert tool.ran is False
    assert result.ok is False


async def test_precheck_refuses_before_the_gate(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    """A precheck failure is a clean refusal that never consumes an approval."""

    class PrecheckedTool(DangerousTool):
        name = "prechecked"
        parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": {"mode": {"type": "string"}},
            "additionalProperties": False,
        }

        def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
            return "this call makes no sense" if arguments.get("mode") == "bad" else None

    tool = PrecheckedTool()
    registry.register(tool)
    # A True is queued: if the gate were reached, it would approve. It must not be.
    executor = make_executor(registry, audit, settings, answers=[True])

    result = await executor.execute(
        ToolCall(id="1", name="prechecked", arguments={"mode": "bad"}), _context(settings)
    )

    assert tool.ran is False
    assert result.ok is False
    assert "makes no sense" in result.content


async def test_a_raising_precheck_fails_closed(
    registry: ToolRegistry, audit: AuditLog, settings: Settings
) -> None:
    class ExplodingPrecheckTool(EchoTool):
        name = "exploding_precheck"

        def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
            raise RuntimeError("precheck bug")

    registry.register(ExplodingPrecheckTool())
    executor = make_executor(registry, audit, settings)

    result = await executor.execute(
        ToolCall(id="1", name="exploding_precheck", arguments={"message": "hi"}),
        _context(settings),
    )
    assert result.ok is False

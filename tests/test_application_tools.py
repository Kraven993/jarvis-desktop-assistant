"""open_application: the allowlist is the whole security model.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_application_tools.py

No test here actually starts a process -- ``_spawn_detached`` is patched to record the
argv it was handed. What matters is *what* would be launched, and that nothing outside
the configured allowlist ever gets that far.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.applications import (
    OpenApplicationTool,
    _match_name,
    _resolve_command,
    application_tools,
)
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Capture argv instead of launching anything."""
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "jarvis.tools.builtin.applications._spawn_detached",
        lambda argv: calls.append(argv),
    )
    return calls


def _ctx(settings: Settings) -> ToolContext:
    return ToolContext(session_id="app-test", settings=settings)


def test_risk_is_confirm() -> None:
    assert application_tools()[0].risk is RiskLevel.CONFIRM


def test_schema_forbids_unknown_arguments() -> None:
    assert OpenApplicationTool().parameters["additionalProperties"] is False


async def test_empty_allowlist_means_nothing_launches(
    settings: Settings, spawned: list[list[str]]
) -> None:
    settings.applications.allowed = {}
    result = await OpenApplicationTool().execute({"application": "chrome"}, _ctx(settings))
    assert not result.ok
    assert "No applications are configured" in result.content
    assert spawned == []


async def test_an_app_not_in_the_allowlist_is_refused(
    settings: Settings, spawned: list[list[str]]
) -> None:
    settings.applications.allowed = {"notepad": "notepad"}
    result = await OpenApplicationTool().execute(
        {"application": "powershell"}, _ctx(settings)
    )
    assert not result.ok
    assert "not a configured application" in result.content
    assert "notepad" in result.content  # tells the model what IS available
    assert spawned == []


async def test_an_allowlisted_app_launches(
    settings: Settings, spawned: list[list[str]]
) -> None:
    settings.applications.allowed = {"python": sys.executable}
    result = await OpenApplicationTool().execute({"application": "python"}, _ctx(settings))
    assert result.ok
    assert spawned == [[sys.executable]]


async def test_name_matching_is_case_and_space_insensitive(
    settings: Settings, spawned: list[list[str]]
) -> None:
    settings.applications.allowed = {"VS Code": sys.executable}
    result = await OpenApplicationTool().execute({"application": "vscode"}, _ctx(settings))
    assert result.ok
    assert spawned == [[sys.executable]]


async def test_fixed_arguments_from_config_are_passed(
    settings: Settings, spawned: list[list[str]]
) -> None:
    settings.applications.allowed = {"py": [sys.executable, "-c", "pass"]}
    result = await OpenApplicationTool().execute({"application": "py"}, _ctx(settings))
    assert result.ok
    assert spawned == [[sys.executable, "-c", "pass"]]


async def test_an_unresolvable_command_fails_without_launching(
    settings: Settings, spawned: list[list[str]]
) -> None:
    settings.applications.allowed = {"ghost": "this-binary-does-not-exist-anywhere"}
    result = await OpenApplicationTool().execute({"application": "ghost"}, _ctx(settings))
    assert not result.ok
    assert "not found" in result.content
    assert spawned == []


async def test_a_relative_path_command_is_refused(
    settings: Settings, spawned: list[list[str]]
) -> None:
    settings.applications.allowed = {"sneaky": "./scripts/evil.sh"}
    result = await OpenApplicationTool().execute({"application": "sneaky"}, _ctx(settings))
    assert not result.ok
    assert spawned == []


# --- helpers -------------------------------------------------------------


def test_resolve_command_finds_a_path_binary() -> None:
    assert _resolve_command(sys.executable) == sys.executable


def test_resolve_command_rejects_a_missing_absolute_path() -> None:
    missing = str(Path(sys.prefix) / "nope" / "nothere")
    assert _resolve_command(missing) is None


def test_resolve_command_rejects_a_relative_path() -> None:
    assert _resolve_command("scripts/thing.exe") is None


def test_match_name_normalises() -> None:
    allowed = {"VS Code": "code", "Google Chrome": "chrome"}
    assert _match_name("vs code", allowed) == "VS Code"
    assert _match_name("GOOGLECHROME", allowed) == "Google Chrome"
    assert _match_name("firefox", allowed) is None


# --- enforcement through the executor ---------------------------------


async def test_launch_requires_approval(
    settings: Settings, spawned: list[list[str]], audit: AuditLog
) -> None:
    settings.applications.allowed = {"python": sys.executable}
    registry = ToolRegistry()
    registry.register(OpenApplicationTool())
    executor = make_executor(registry, audit, settings, answers=[])  # approver says no

    result = await executor.execute(
        ToolCall(id="1", name="open_application", arguments={"application": "python"}),
        _ctx(settings),
    )
    assert not result.ok
    assert spawned == []


async def test_launch_proceeds_once_approved(
    settings: Settings, spawned: list[list[str]], audit: AuditLog
) -> None:
    settings.applications.allowed = {"python": sys.executable}
    registry = ToolRegistry()
    registry.register(OpenApplicationTool())
    executor = make_executor(registry, audit, settings, answers=[True])

    result = await executor.execute(
        ToolCall(id="1", name="open_application", arguments={"application": "python"}),
        _ctx(settings),
    )
    assert result.ok
    assert spawned == [[sys.executable]]


async def test_malformed_arguments_are_rejected(
    settings: Settings, spawned: list[list[str]], audit: AuditLog
) -> None:
    settings.applications.allowed = {"python": sys.executable}
    registry = ToolRegistry()
    registry.register(OpenApplicationTool())
    executor = make_executor(registry, audit, settings, answers=[True])

    result = await executor.execute(
        ToolCall(id="1", name="open_application", arguments={"app": "python"}),
        _ctx(settings),
    )
    assert not result.ok
    assert spawned == []

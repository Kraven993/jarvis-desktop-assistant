"""Shared fixtures.

Run:  .venv\\Scripts\\python.exe -m pytest

Every fixture here is offline. No test in the default run touches the network, a
microphone, a model file, or the user's real ``~/.jarvis`` directory -- ``JARVIS_HOME``
is redirected to a temporary directory before settings are built.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import QueuedApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.tasks.contract import Enforcement
from jarvis.core.tasks.planner import Planner
from jarvis.core.tasks.runner import TaskRunner
from jarvis.memory.service import MemoryService
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import Event
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point JARVIS_HOME at a throwaway directory for every test.

    Autouse and unconditional: a test that accidentally wrote to the real database
    would be both a broken test and a small betrayal.
    """
    home = tmp_path / "jarvis-home"
    home.mkdir()
    monkeypatch.setenv("JARVIS_HOME", str(home))
    # Stop a developer's real .env from leaking into test settings -- and, for the
    # Google pair, stop a test from accidentally exercising a real OAuth client.
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_OAUTH_CLIENT_ID",
        "GOOGLE_OAUTH_CLIENT_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in list(os.environ):
        if name.startswith("JARVIS_") and name != "JARVIS_HOME":
            monkeypatch.delenv(name, raising=False)
    yield home


@pytest.fixture
def settings(isolated_home: Path) -> Settings:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    settings.ensure_dirs()
    return settings


@pytest.fixture
def memory() -> Iterator[MemoryService]:
    service = MemoryService.open(":memory:")
    yield service
    service.close()


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def audit(memory: MemoryService) -> AuditLog:
    return AuditLog(store=memory.store, jsonl_path=None)


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


class EventRecorder:
    """Collects everything published, so tests can assert on the event stream."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def attach(self, bus: EventBus) -> EventRecorder:
        bus.subscribe(Event, self.events.append)
        return self

    def of_type(self, event_type: type) -> list[Event]:
        return [event for event in self.events if isinstance(event, event_type)]


@pytest.fixture
def recorder(bus: EventBus) -> EventRecorder:
    return EventRecorder().attach(bus)


def make_executor(
    registry: ToolRegistry,
    audit: AuditLog,
    settings: Settings,
    *,
    answers: list[bool] | None = None,
    bus: EventBus | None = None,
) -> ToolExecutor:
    """Build a real executor with a scripted approver.

    Everything except the approver is production wiring, so a test that passes here is
    evidence about the real gate rather than about a mock of it.
    """
    policy = PermissionPolicy(settings.permissions)
    broker = PermissionBroker(policy, QueuedApprover(answers or []), audit, bus)
    return ToolExecutor(registry, broker, policy, audit, bus, timeout_s=5.0)


def unscoped_planner(llm: object, **kw: object) -> Planner:
    """A planner that does not narrow a plan to the task's contract.

    Phase 8C's remediation made contract enforcement an argument rather than something
    inferred from whether a capability map turned up, and made the strict mode the
    default. These two constructors are how the tests that predate contracts -- and are
    about the execution lifecycle, not about authority -- ask for the old behaviour, out
    loud, at the call site. A test that is about the contract builds the real thing with
    the real registry's metadata instead.
    """
    return Planner(llm, contract_enforcement=Enforcement.UNSCOPED, **kw)  # type: ignore[arg-type]


def unscoped_runner(llm: object, executor: object, **kw: object) -> TaskRunner:
    """A runner that does not hold a task to its contract. See `unscoped_planner`."""
    kw.setdefault("contract_enforcement", Enforcement.UNSCOPED)
    return TaskRunner(llm, executor, **kw)  # type: ignore[arg-type]

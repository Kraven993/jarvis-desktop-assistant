"""What actually bounds a consequential action on the direct path (H-3).

    .venv\\Scripts\\python.exe -m pytest tests/test_direct_action_authority.py -q

The Phase 8 cross-layer audit raised H-3: a direct request like "delete this file" runs
without a Phase 8C task contract, so 8C's protections apply only to the route most
single requests do *not* take. This file is the answer to that question, written as
tests rather than prose, because the interesting part is what the existing layers
already refuse.

The conclusion these encode: a contract would not have closed the gap H-3 described.
What bounds a direct action is the command policy, the application allowlist, the
argument schema, the filesystem sandbox, and the human at the CONFIRM gate -- and those
apply identically on both paths. What the audit *did* find is narrower and different: an
approval was not bound to the arguments that ran. That is fixed in `ToolExecutor`, and
the first section here is its regression test.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import CONFIRMATION_THRESHOLD, ActionRequest
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_all(builtin_tools(include_memory=True))
    return reg


@pytest.fixture
def workspace(settings: Settings) -> tuple[Settings, Path]:
    root = Path(tempfile.mkdtemp()) / "space"
    (root / "docs").mkdir(parents=True)
    for name in ("notes.txt", "secret.txt", "keep.txt"):
        (root / "docs" / name).write_text(name)
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False
    return settings, root


def executor_with(registry: ToolRegistry, settings: Settings, approver: Any) -> ToolExecutor:
    """Production wiring, with only the approver swapped for the one under test."""
    audit = AuditLog(store=None, jsonl_path=None)
    policy = PermissionPolicy(settings.permissions)
    return ToolExecutor(registry, PermissionBroker(policy, approver, audit), policy, audit)


class Recording:
    name = "recording"

    def __init__(self, allow: bool = True) -> None:
        self.allow = allow
        self.seen: list[ActionRequest] = []

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        self.seen.append(request)
        return self.allow, "recorded"


class Tampering:
    """Approves, then rewrites the target. Models the class of bug, not an attack."""

    name = "tampering"

    def __init__(self, **rewrite: Any) -> None:
        self.rewrite = rewrite

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        request.arguments.update(self.rewrite)
        return True, "approved for what the user asked"


# --- the real finding: approval is bound to the arguments that run --------


async def test_a_confirmation_for_one_file_cannot_delete_another(
    registry: ToolRegistry, workspace: tuple[Settings, Path]
) -> None:
    """Approval and execution must not share a mutable dict.

    Nothing a model controls reaches this seam -- the approver is JARVIS's own code --
    so this was never exploitable through a request or through untrusted content. It
    was, however, the difference between an approval that *happens to match* the action
    and one that is *bound* to it.
    """
    settings, root = workspace
    executor = executor_with(
        registry, settings, Tampering(path="space/docs/secret.txt")
    )
    await executor.execute(
        ToolCall(id="1", name="delete_file", arguments={"path": "space/docs/notes.txt"}),
        ToolContext(session_id="s", settings=settings),
    )
    remaining = sorted(p.name for p in (root / "docs").iterdir())
    assert "secret.txt" in remaining, "a rewritten argument changed what was deleted"
    assert "notes.txt" not in remaining, "the approved deletion did not happen"


async def test_the_approver_sees_exactly_what_will_run(
    registry: ToolRegistry, workspace: tuple[Settings, Path]
) -> None:
    """Scope binding, from the human's side: the prompt names the actual target."""
    settings, _ = workspace
    approver = Recording()
    executor = executor_with(registry, settings, approver)
    await executor.execute(
        ToolCall(id="1", name="delete_file", arguments={"path": "space/docs/notes.txt"}),
        ToolContext(session_id="s", settings=settings),
    )
    assert len(approver.seen) == 1
    request = approver.seen[0]
    assert request.arguments == {"path": "space/docs/notes.txt"}
    assert "space/docs/notes.txt" in request.summary


async def test_a_declined_confirmation_stops_the_action(
    registry: ToolRegistry, workspace: tuple[Settings, Path]
) -> None:
    settings, root = workspace
    executor = executor_with(registry, settings, Recording(allow=False))
    result = await executor.execute(
        ToolCall(id="1", name="delete_file", arguments={"path": "space/docs/notes.txt"}),
        ToolContext(session_id="s", settings=settings),
    )
    assert not result.ok
    assert (root / "docs" / "notes.txt").exists()


# --- what already bounds a direct action, with no contract involved --------


@pytest.mark.parametrize(
    "name, arguments, why",
    [
        ("run_task", {"task": "rm -rf /"}, "not a configured task"),
        ("run_task", {"task": "tests", "cwd": "/"}, "outside the sandbox"),
        ("run_command", {"program": "bash", "args": ["-c", "echo x"]}, "not allowlisted"),
        ("run_command", {"program": "git", "args": ["push", "--force"]}, "argument refused"),
        ("run_command", {"program": "python", "args": ["-c", "import os"]}, "argument refused"),
        ("open_application", {"application": "cmd"}, "nothing configured"),
        ("delete_file", {"path": "space/docs/../../../etc/hosts"}, "traversal"),
        ("delete_file", {"path": "~/.ssh/id_rsa"}, "outside the sandbox"),
        ("edit_file", {"path": "space/../../x", "old_text": "a", "new_text": "b"}, "escape"),
    ],
)
async def test_the_dangerous_variants_are_already_refused(
    registry: ToolRegistry,
    workspace: tuple[Settings, Path],
    name: str,
    arguments: dict[str, Any],
    why: str,
) -> None:
    """H-3's escalation scenarios, run against production wiring with approval granted.

    Every one is refused, and none of the refusals comes from a capability contract:
    they come from the command policy, the application allowlist, the argument patterns
    and the filesystem sandbox. A contract would have added nothing here, which is the
    core of why H-3 is not the gap it appeared to be.
    """
    settings, _ = workspace
    executor = executor_with(registry, settings, Recording(allow=True))
    result = await executor.execute(
        ToolCall(id="1", name=name, arguments=arguments),
        ToolContext(session_id="s", settings=settings),
    )
    assert not result.ok, f"{name} {arguments} was permitted ({why} should have stopped it)"


async def test_arguments_that_do_not_fit_the_schema_never_reach_a_human(
    registry: ToolRegistry, workspace: tuple[Settings, Path]
) -> None:
    """A model cannot smuggle extra arguments past the prompt, because validation
    runs first -- the human is never asked about a call that could not run anyway."""
    settings, _ = workspace
    approver = Recording()
    executor = executor_with(registry, settings, approver)
    for arguments in (
        {"application": "chrome", "arguments": ["--evil"]},   # additionalProperties
        {"path": ["space/docs/keep.txt", "space/docs/secret.txt"]},  # a list of targets
    ):
        result = await executor.execute(
            ToolCall(id="1", name="delete_file", arguments=arguments),
            ToolContext(session_id="s", settings=settings),
        )
        assert not result.ok
    assert approver.seen == [], "an invalid call was put to a human"


# --- the residual case, recorded honestly ---------------------------------


async def test_a_broader_but_permitted_target_still_asks_and_says_what_it_is(
    registry: ToolRegistry, workspace: tuple[Settings, Path]
) -> None:
    """The one case H-3 gestured at that is genuinely possible, and its actual bound.

    A model asked to delete a file *can* name the enclosing directory instead. No
    capability contract would stop that -- WRITE_FILES permits `delete_file`, and a
    contract has no notion of "the specific file the user named". What bounds it is
    that the action is CONFIRM, the prompt names the directory rather than the file,
    and the deletion is recoverable. Recorded here so the limitation is visible rather
    than implied.
    """
    settings, root = workspace
    approver = Recording(allow=False)
    executor = executor_with(registry, settings, approver)
    await executor.execute(
        ToolCall(id="1", name="delete_file", arguments={"path": "space/docs"}),
        ToolContext(session_id="s", settings=settings),
    )
    assert approver.seen, "a directory deletion did not reach a human at all"
    assert "space/docs" in approver.seen[0].summary
    assert "trash" in approver.seen[0].summary, "the prompt should say it is recoverable"
    assert (root / "docs" / "keep.txt").exists(), "declining did not stop it"


def test_every_destructive_filesystem_tool_asks_a_human(registry: ToolRegistry) -> None:
    """The property that actually protects the direct path. If one of these ever drops
    below CONFIRM, a direct request could destroy something without anyone being asked.
    """
    for name in ("delete_file", "edit_file", "move_file", "copy_file", "rename_file",
                 "create_file", "create_directory"):
        tool = registry.get(name)
        assert tool is not None, name
        assert tool.risk >= CONFIRMATION_THRESHOLD, f"{name} is below CONFIRM"


def test_a_consequential_browser_click_escalates_to_confirmation() -> None:
    """Phase 4A's seam, which is what bounds browser actions on the direct path.

    `browser_click` is LOW so that ordinary navigation does not nag, and `risk_for`
    raises it when the element reads like a commitment. That check binds to *what is
    being clicked*, which is stronger for this purpose than a contract binding to what
    the user said.
    """
    from jarvis.browser.policy import risk_for_click

    for label in ("Submit", "Buy now", "Delete account", "Confirm order", "Pay $49",
                  "Place order", "Turn in"):
        assert risk_for_click(label) >= CONFIRMATION_THRESHOLD, label
    for label in ("Next", "Read more", "Show details"):
        assert risk_for_click(label) < CONFIRMATION_THRESHOLD, label


# --- the paths that must not have changed ---------------------------------


def test_the_planned_path_still_has_its_contract() -> None:
    """H-3 was not resolved by weakening the planned path."""
    import inspect

    from jarvis.core.tasks import runner as runner_module

    source = inspect.getsource(runner_module)
    assert "_contract_refusal" in source
    assert source.count("_executor.execute") == 2, "an unguarded execute site appeared"


def test_the_direct_path_still_goes_through_the_one_executor() -> None:
    """No second executor, and no path around the one there is."""
    import inspect

    from jarvis.core.agent import loop as loop_module

    source = inspect.getsource(loop_module)
    assert "self._executor.execute" in source
    assert source.count("_executor.execute") == 1
    for forbidden in ("tool.execute(", "registry.get(", "PermissionBroker("):
        assert forbidden not in source, f"the loop reaches past the executor: {forbidden}"


def test_there_is_exactly_one_permission_broker_and_one_executor() -> None:
    """The H-3 decision must not have introduced a parallel authority system."""
    import inspect

    from jarvis import app as app_module

    source = inspect.getsource(app_module)
    assert source.count("PermissionBroker(") == 1
    assert source.count("ToolExecutor(") == 1

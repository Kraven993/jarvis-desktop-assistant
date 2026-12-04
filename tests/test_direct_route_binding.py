r"""The direct route: a change is accounted for only by evidence about *that* change.

    .venv\Scripts\python.exe -m pytest tests/test_direct_route_binding.py -q

Two corrections from the Phase 15 final-gate review, both through the real `AgentLoop` and the
real `ToolExecutor` (only the model is scripted):

* **Read-backs bind to the target.** A successful write that declared nothing of its own used to
  be vouched for by *any* later call that declared *any* fact -- a read of a different file
  counted. Now only a structured or read-back fact bound to the written target does, the same
  principle `verify._binds` applies on the planned route; a write with no known target has
  nothing to bind to and is not taken on trust.
* **A call stopped before the gate is not a failed change.** A schema-rejected write followed by
  a corrected, successful call of the same tool used to leave the turn INCONCLUSIVE, unlike the
  planned route. The signal is the executor's own: `ToolResult.approval` is empty only for a call
  stopped before the gate (`tests/test_executor_approval_contract.py` pins that for every path).
  A call that *ran* and failed is never excused this way.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from tests.test_terminal_truth import Script
from tests.test_terminal_truth_revision_and_direct import _direct_loop

_PATH: dict[str, Any] = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}


class Disk:
    files: ClassVar[dict[str, str]] = {}
    write_failures_left: ClassVar[int] = 0


@pytest.fixture(autouse=True)
def _reset() -> Any:
    Disk.files = {}
    Disk.write_failures_left = 0
    yield
    Disk.files = {}


class QuietWrite(Tool):
    """Writes, and declares nothing about it -- so only a read-back can confirm it."""

    name = "write_note"
    description = "Write a note."
    changes_state = True
    identity_arguments = ("path",)
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ()
    parameters: ClassVar[dict[str, Any]] = _PATH

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if Disk.write_failures_left > 0:
            Disk.write_failures_left -= 1
            return ToolResult.failure("the disk is full")
        Disk.files[arguments["path"]] = "x"
        return ToolResult.success("wrote it")


class QuietAnonWrite(Tool):
    """Writes somewhere it does not name -- the 'unknown target' case."""

    name = "append_log"
    description = "Append to the log."
    changes_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ()
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        Disk.files["<log>"] = "x"
        return ToolResult.success("appended")


class ReadBack(Tool):
    """Reads a named file and declares, bound to that path, whether it exists."""

    name = "read_back"
    description = "Check a file."
    reads_state = True
    identity_arguments = ("path",)
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "exists")
    parameters: ClassVar[dict[str, Any]] = _PATH

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        path = arguments["path"]
        if path not in Disk.files:
            return ToolResult.failure(f"{path} does not exist")
        return ToolResult.success("it is there", data={"path": path, "exists": True})


async def turn(settings: Settings, tmp_path: Any, *turns: Any) -> TurnOutcome:
    registry = ToolRegistry()
    registry.register_all([QuietWrite(), QuietAnonWrite(), ReadBack()])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    result = await _direct_loop(Script(*turns), registry, audit, settings).run("do it", "s1")
    return result.outcome


def write(path: Any) -> tuple[str, dict[str, Any]]:
    return ("write_note", {"path": path})


def read(path: str) -> tuple[str, dict[str, Any]]:
    return ("read_back", {"path": path})


# =============================================================================================
# Read-backs must be about the written target
# =============================================================================================


async def test_a_write_confirmed_by_a_read_of_the_same_target_is_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    assert await turn(settings, tmp_path, write("a.txt"), read("a.txt"), "Saved.") is (
        TurnOutcome.SUCCESS
    )


async def test_a_write_followed_by_a_read_of_a_different_target_is_not_confirmed(
    settings: Settings, tmp_path: Any
) -> None:
    Disk.files["other.txt"] = "x"  # the read succeeds, with a real fact -- about another file

    assert await turn(settings, tmp_path, write("a.txt"), read("other.txt"), "Saved.") is (
        TurnOutcome.INCONCLUSIVE
    )


async def test_a_write_whose_target_is_unknown_cannot_be_confirmed_by_any_read(
    settings: Settings, tmp_path: Any
) -> None:
    Disk.files["a.txt"] = "x"

    outcome = await turn(settings, tmp_path, ("append_log", {}), read("a.txt"), "Appended.")

    assert outcome is TurnOutcome.INCONCLUSIVE


async def test_of_two_writes_only_the_one_that_was_read_back_is_confirmed(
    settings: Settings, tmp_path: Any
) -> None:
    one = await turn(settings, tmp_path, write("a.txt"), write("b.txt"), read("a.txt"), "Saved.")
    both = await turn(
        settings, tmp_path, write("a.txt"), write("b.txt"), read("a.txt"), read("b.txt"), "Saved."
    )

    assert one is TurnOutcome.INCONCLUSIVE, "b.txt was never confirmed"
    assert both is TurnOutcome.SUCCESS


async def test_a_read_before_the_write_does_not_confirm_it(
    settings: Settings, tmp_path: Any
) -> None:
    Disk.files["a.txt"] = "old"

    assert await turn(settings, tmp_path, read("a.txt"), write("a.txt"), "Saved.") is (
        TurnOutcome.INCONCLUSIVE
    )


async def test_a_read_back_that_failed_confirms_nothing(
    settings: Settings, tmp_path: Any
) -> None:
    Disk.write_failures_left = 0

    class LyingDisk(ReadBack):
        async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            return ToolResult.failure("could not check")

    registry = ToolRegistry()
    registry.register_all([QuietWrite(), LyingDisk()])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    llm = Script(write("a.txt"), read("a.txt"), "Saved.")
    result = await _direct_loop(llm, registry, audit, settings).run("do it", "s1")

    assert result.outcome is TurnOutcome.INCONCLUSIVE


# =============================================================================================
# Calls stopped before the gate, versus calls that ran and failed
# =============================================================================================


async def test_a_schema_rejected_write_followed_by_a_corrected_one_is_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    """`path=5` fails the schema, never runs, and aims at nothing; the corrected call writes and
    is read back. The planned route has always treated this as one successful step."""
    outcome = await turn(settings, tmp_path, write(5), write("a.txt"), read("a.txt"), "Saved.")

    assert outcome is TurnOutcome.SUCCESS
    assert set(Disk.files) == {"a.txt"}


async def test_a_schema_rejected_write_that_was_never_corrected_is_not_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    assert await turn(settings, tmp_path, write(5), "Saved.") is TurnOutcome.INCONCLUSIVE
    assert Disk.files == {}


async def test_a_call_to_a_tool_that_does_not_exist_is_not_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    """Nothing declares what `save_file` was for, and it certainly did nothing."""
    assert await turn(settings, tmp_path, ("save_file", {"path": "a.txt"}), "Saved.") is (
        TurnOutcome.INCONCLUSIVE
    )


async def test_an_unknown_tool_is_not_excused_by_a_different_tool_succeeding_afterwards(
    settings: Settings, tmp_path: Any
) -> None:
    """A deliberate limit, shared with the planned route: only a later call of the *same* tool
    corrects a rejected one. Nothing establishes that `write_note` was the action the invented
    `save_file` was meant to be."""
    outcome = await turn(
        settings, tmp_path, ("save_file", {"path": "a.txt"}), write("a.txt"), read("a.txt"),
        "Saved.",
    )

    assert outcome is TurnOutcome.INCONCLUSIVE


async def test_a_write_that_ran_and_failed_is_not_excused_by_the_rejection_rule(
    settings: Settings, tmp_path: Any
) -> None:
    """This call passed the gate and the disk refused it. A later success of the same tool on a
    *different* target is a different change, so the failed one still stands."""
    Disk.write_failures_left = 1

    outcome = await turn(
        settings, tmp_path, write("a.txt"), write("b.txt"), read("b.txt"), "Saved."
    )

    assert outcome is TurnOutcome.INCONCLUSIVE
    assert set(Disk.files) == {"b.txt"}


async def test_a_write_that_ran_and_failed_then_succeeded_on_the_same_target_is_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    Disk.write_failures_left = 1

    outcome = await turn(
        settings, tmp_path, write("a.txt"), write("a.txt"), read("a.txt"), "Saved."
    )

    assert outcome is TurnOutcome.SUCCESS


async def test_a_known_read_tool_that_was_rejected_is_judged_as_before(
    settings: Settings, tmp_path: Any
) -> None:
    """Reads are outside the direct route's change judgement (Phase 11D), and stay so: the model
    reports what it could not read, and nothing claims a change happened."""
    assert await turn(settings, tmp_path, ("read_back", {"path": 5}), "I could not check.") is (
        TurnOutcome.SUCCESS
    )


class TargetlessRead(Tool):
    """A read that names no target: its fact is about no particular thing."""

    name = "peek"
    description = "Peek."
    reads_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("exists",)
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success("something exists", data={"exists": True})


class FlakyAnonWrite(QuietAnonWrite):
    """An untargeted write that fails once, then works."""

    calls: ClassVar[int] = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        type(self).calls += 1
        if type(self).calls == 1:
            return ToolResult.failure("the log is locked")
        return await super().execute(arguments, context)


async def _anon(settings: Settings, tmp_path: Any, tools: list[Tool], *turns: Any) -> TurnOutcome:
    registry = ToolRegistry()
    registry.register_all(tools)
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    result = await _direct_loop(Script(*turns), registry, audit, settings).run("do it", "s1")
    return result.outcome


async def test_an_untargeted_write_is_not_confirmed_by_an_untargeted_read_either(
    settings: Settings, tmp_path: Any
) -> None:
    """Both name no target, so their facts share the empty target -- which is not a match."""
    outcome = await _anon(
        settings, tmp_path, [QuietAnonWrite(), TargetlessRead()],
        ("append_log", {}), ("peek", {}), "Appended.",
    )

    assert outcome is TurnOutcome.INCONCLUSIVE


async def test_an_untargeted_write_that_failed_is_not_repaired_by_a_retry(
    settings: Settings, tmp_path: Any
) -> None:
    """With no target, nothing shows the retry was the same change -- fails safe."""
    FlakyAnonWrite.calls = 0
    outcome = await _anon(
        settings, tmp_path, [FlakyAnonWrite()],
        ("append_log", {}), ("append_log", {}), "Appended.",
    )

    assert outcome is TurnOutcome.INCONCLUSIVE

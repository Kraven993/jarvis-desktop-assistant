r"""Six rules a mutation run showed were unpinned, each because another rule fired first.

    .venv\Scripts\python.exe -m pytest tests/test_terminal_truth_mutation_gaps.py -q

Mutation testing after the Phase 15 final-gate review fixes left eleven mutants alive. Five are
equivalent (recorded in the review report). These six were real: in each, the test that should
have noticed was decided by a different, earlier rule, so the rule under test never mattered.
Each test below removes that mask -- usually by making the competing call *legitimately*
accounted for, so that only the rule in question can decide.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.completion import blocks_completion
from jarvis.core.tasks.evidence import EvidenceGrade, StateFact
from jarvis.core.tasks.state import EvidenceItem, Outcome, StepStatus, VerificationState
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from tests.test_terminal_truth import GOOD, Script, _recovery, _step, _task
from tests.test_terminal_truth_revision_and_direct import _direct_loop

_CHECK = StateFact(tool="run_task", key="check", value="true")
_EXIT1 = StateFact(tool="run_task", key="exit_code", value="1")


def _honest_check_failure() -> EvidenceItem:
    """A diagnostic command's failed call, carrying everything a finding needs."""
    return EvidenceItem(tool="run_task", ok=False, signal="1 failed", facts=(_EXIT1, _CHECK),
                        grade=EvidenceGrade.OBSERVATION)


# =============================================================================================
# Planned route
# =============================================================================================


def test_a_provider_failure_is_not_a_finding_even_when_its_call_was_a_check() -> None:
    """Masked before: the old test's call had no `check` fact, so it failed for that reason."""
    cut = _step("s2", StepStatus.FAILED, Outcome.TRANSIENT, ok=False,
                verification=VerificationState.FAILED)
    cut.evidence = [_honest_check_failure()]

    assert "provider error" in blocks_completion(_task(GOOD("s1", StepStatus.DONE), cut))


def test_an_honest_check_beside_a_failed_write_does_not_excuse_the_write() -> None:
    """Every failed call must be a finding, not merely one of them. Masked before: the check
    call itself carried no `check` fact, so 'any' and 'all' gave the same answer."""
    mixed = _step("s2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                  verification=VerificationState.FAILED)
    mixed.evidence = [
        _honest_check_failure(),
        EvidenceItem(tool="write_note", ok=False, signal="error", changes_state=True),
    ]
    only_check = _step("s2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                       verification=VerificationState.FAILED)
    only_check.evidence = [_honest_check_failure()]

    assert blocks_completion(_task(GOOD("s1", StepStatus.DONE), mixed))
    assert blocks_completion(_task(GOOD("s1", StepStatus.DONE), only_check)) == ""


def test_a_failed_read_is_not_repaired_by_a_recovery_that_made_an_unconfirmed_change() -> None:
    """For an original that only read, a recovery need not change anything -- but if it *did*
    change something, that change must be confirmed, or the recovery is in doubt itself."""
    failed_read = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                        verification=VerificationState.FAILED)
    assert not failed_read.verify_required
    unconfirmed = _recovery("s1-r1", "s1", StepStatus.DONE, verify_required=True,
                            verification=VerificationState.INCONCLUSIVE)
    confirmed = _recovery("s1-r1", "s1", StepStatus.DONE, verify_required=True,
                          verification=VerificationState.VERIFIED)

    assert "step [s1]" in blocks_completion(_task(GOOD("s0", StepStatus.DONE), failed_read,
                                                  unconfirmed))
    assert blocks_completion(_task(GOOD("s0", StepStatus.DONE), failed_read, confirmed)) == ""


# =============================================================================================
# Direct route
# =============================================================================================


class Tests(Tool):
    """Like `run_task` on the diagnostic `tests` task: reports failure honestly, with `check`."""

    name = "run_task"
    description = "Run the tests."
    changes_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "check")
    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = ("command", "exit_code", "check")
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "required": ["task"],
        "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        data = {"command": "tests", "exit_code": 1, "check": True}
        return ToolResult(ok=False, content="1 failed", data=data)


class SelfConfirmingAnonWrite(Tool):
    """An untargeted write that fails once, then succeeds *with its own declared fact* -- so the
    retry is accounted for on its own, and only the failed first call is in question."""

    name = "append_log"
    description = "Append to the log."
    changes_state = True
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("exists",)
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }
    calls: ClassVar[int] = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        type(self).calls += 1
        if type(self).calls == 1:
            return ToolResult.failure("the log is locked")
        return ToolResult.success("appended", data={"exists": True})


class Peek(Tool):
    name = "peek"
    description = "Peek."
    reads_state = True
    risk = RiskLevel.SAFE
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success("all quiet")


@pytest.fixture(autouse=True)
def _reset() -> Any:
    SelfConfirmingAnonWrite.calls = 0
    yield


async def _turn(settings: Settings, tmp_path: Any, tools: list[Tool], *turns: Any,
                declarations: dict[str, Any] | None = None) -> TurnOutcome:
    registry = ToolRegistry()
    registry.register_all(tools)
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    loop = _direct_loop(Script(*turns), registry, audit, settings)
    if declarations is not None:
        loop._verification = declarations  # what a registry that could not be read leaves
    return (await loop.run("do it", "s1")).outcome


async def test_g_a_rejected_call_is_corrected_only_by_a_retry_that_succeeded(
    settings: Settings, tmp_path: Any
) -> None:
    """A deliberate, conservative choice shared with the planned route: the retry here ran and
    honestly reported failing tests -- itself a finding -- but it did not *succeed*, so the
    rejected call before it is not corrected. Masked before: every retry tested either
    succeeded or failed in a way that sank the turn by itself."""
    rejected_then_honest = await _turn(
        settings, tmp_path, [Tests()],
        ("run_task", {"task": 5}), ("run_task", {"task": "tests"}), "One test fails.",
    )
    honest_alone = await _turn(
        settings, tmp_path, [Tests()], ("run_task", {"task": "tests"}), "One test fails."
    )

    assert honest_alone is TurnOutcome.SUCCESS
    assert rejected_then_honest is TurnOutcome.INCONCLUSIVE


async def test_g_an_untargeted_failed_write_is_not_repaired_even_by_a_self_confirming_retry(
    settings: Settings, tmp_path: Any
) -> None:
    """With no target, nothing shows the retry was the same change. Masked before: the retry
    declared nothing, so it sank the turn on its own and the rule never decided."""
    outcome = await _turn(
        settings, tmp_path, [SelfConfirmingAnonWrite()],
        ("append_log", {}), ("append_log", {}), "Appended.",
    )

    assert outcome is TurnOutcome.INCONCLUSIVE


async def test_g_an_unreadable_declarations_map_does_not_make_an_ordinary_read_inconclusive(
    settings: Settings, tmp_path: Any
) -> None:
    """Phase 11D: a map that could not be read downgrades nothing. A tool missing from it is
    only treated as nonexistent when its call also never ran."""
    ran = await _turn(settings, tmp_path, [Peek()], ("peek", {}), "Quiet.", declarations={})
    invented = await _turn(settings, tmp_path, [Peek()], ("nope", {}), "Done.", declarations={})

    assert ran is TurnOutcome.SUCCESS
    assert invented is TurnOutcome.INCONCLUSIVE


def test_a_failed_read_is_not_repaired_by_a_recovery_search_that_found_nothing() -> None:
    """A recovery that ran a search and came back EMPTY made a successful call -- and still did
    not get what the failed read was for. Only a DONE recovery repairs; EMPTY is a finding."""
    failed_read = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                        verification=VerificationState.FAILED)
    found_nothing = _recovery("s1-r1", "s1", StepStatus.EMPTY,
                              verification=VerificationState.VERIFIED)
    assert any(item.ok for item in found_nothing.evidence), "the search itself succeeded"

    assert "step [s1]" in blocks_completion(_task(GOOD("s0", StepStatus.DONE), failed_read,
                                                  found_nothing))

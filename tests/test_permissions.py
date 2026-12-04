"""The permission gate.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_permissions.py

These are the most important tests in Phase 1. Everything else can be wrong in ways
that annoy you; this being wrong is how an assistant deletes something it should not
have. The properties asserted here are the ones later phases will rely on when they
add tools that can genuinely do damage.
"""

from __future__ import annotations

import pytest

from jarvis.config.settings import PermissionSettings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import DenyAllApprover, QueuedApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import ActionRequest, RiskLevel


def _request(risk: RiskLevel, tool: str = "some_tool") -> ActionRequest:
    return ActionRequest(tool=tool, arguments={}, risk=risk, summary="do a thing")


def _broker(
    settings: PermissionSettings, answers: list[bool] | None = None
) -> tuple[PermissionBroker, AuditLog]:
    audit = AuditLog(store=None, jsonl_path=None)
    approver = QueuedApprover(answers) if answers is not None else DenyAllApprover()
    return PermissionBroker(PermissionPolicy(settings), approver, audit), audit


# --- risk levels -----------------------------------------------------------


def test_risk_levels_are_ordered() -> None:
    assert RiskLevel.SAFE < RiskLevel.LOW < RiskLevel.CONFIRM < RiskLevel.FORBIDDEN, (
        "risk comparison is used to decide whether to prompt, so the ordering must hold"
    )


@pytest.mark.parametrize("text", ["confirm", "CONFIRM", " Confirm "])
def test_risk_level_parses_its_own_names(text: str) -> None:
    assert RiskLevel(text) is RiskLevel.CONFIRM, (
        "config files are written by humans, so string risk names must parse"
    )


def test_unknown_risk_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        RiskLevel("mostly_harmless")


# --- policy ----------------------------------------------------------------


def test_policy_can_raise_risk() -> None:
    policy = PermissionPolicy(PermissionSettings(overrides={"get_time": RiskLevel.CONFIRM}))
    assert policy.resolve("get_time", RiskLevel.SAFE) is RiskLevel.CONFIRM, (
        "a user must be able to make a tool stricter than its author declared"
    )


def test_policy_cannot_lower_risk() -> None:
    policy = PermissionPolicy(PermissionSettings(overrides={"delete_all": RiskLevel.SAFE}))
    assert policy.resolve("delete_all", RiskLevel.CONFIRM) is RiskLevel.CONFIRM, (
        "configuration must never be able to disarm a tool's declared risk"
    )


def test_policy_cannot_lower_forbidden() -> None:
    policy = PermissionPolicy(PermissionSettings(overrides={"nuke": RiskLevel.SAFE}))
    assert policy.resolve("nuke", RiskLevel.FORBIDDEN) is RiskLevel.FORBIDDEN, (
        "FORBIDDEN cannot be lowered by policy"
    )


def test_auto_approve_never_applies_to_forbidden() -> None:
    policy = PermissionPolicy(PermissionSettings(auto_approve=["nuke"]))
    assert policy.is_auto_approved("nuke", RiskLevel.FORBIDDEN) is False, (
        "auto_approve is a convenience for things you accept, and nothing FORBIDDEN is accepted"
    )
    assert policy.is_auto_approved("nuke", RiskLevel.CONFIRM) is True


# --- broker ----------------------------------------------------------------


async def test_safe_actions_run_without_asking() -> None:
    broker, _ = _broker(PermissionSettings())
    outcome = await broker.evaluate(_request(RiskLevel.SAFE))
    assert outcome.allowed is True
    assert outcome.approver == "policy:below_threshold"


async def test_low_risk_actions_run_without_asking() -> None:
    broker, _ = _broker(PermissionSettings())
    outcome = await broker.evaluate(_request(RiskLevel.LOW))
    assert outcome.allowed is True, "LOW is observable but reversible, so it does not prompt"


async def test_confirm_actions_require_a_human_yes() -> None:
    broker, _ = _broker(PermissionSettings(), answers=[True])
    outcome = await broker.evaluate(_request(RiskLevel.CONFIRM))
    assert outcome.allowed is True
    assert outcome.approver == "test:queued"


async def test_confirm_actions_are_refused_on_no() -> None:
    broker, _ = _broker(PermissionSettings(), answers=[False])
    outcome = await broker.evaluate(_request(RiskLevel.CONFIRM))
    assert outcome.allowed is False


async def test_forbidden_is_refused_without_asking_anyone() -> None:
    approver = QueuedApprover([True, True, True])
    audit = AuditLog(store=None, jsonl_path=None)
    broker = PermissionBroker(PermissionPolicy(PermissionSettings()), approver, audit)

    outcome = await broker.evaluate(_request(RiskLevel.FORBIDDEN))

    assert outcome.allowed is False, "FORBIDDEN is refused even when the approver says yes"
    assert outcome.approver == "policy:forbidden"
    assert approver._answers == [True, True, True], (
        "the approver must not even be consulted for a FORBIDDEN action"
    )


async def test_non_interactive_runs_refuse_rather_than_assume_yes() -> None:
    broker, _ = _broker(PermissionSettings())  # DenyAllApprover
    outcome = await broker.evaluate(_request(RiskLevel.CONFIRM))
    assert outcome.allowed is False, "an agent that cannot ask must not assume consent"


async def test_auto_approved_tool_skips_the_prompt_but_is_recorded() -> None:
    approver = QueuedApprover([])  # would deny if consulted
    audit = AuditLog(store=None, jsonl_path=None)
    settings = PermissionSettings(auto_approve=["tidy_up"])
    broker = PermissionBroker(PermissionPolicy(settings), approver, audit)

    outcome = await broker.evaluate(_request(RiskLevel.CONFIRM, tool="tidy_up"))

    assert outcome.allowed is True
    assert outcome.approver == "policy:auto_approve", (
        "pre-approval must be attributable in the audit log, not indistinguishable from a human yes"
    )


async def test_a_raising_approver_denies_rather_than_propagates() -> None:
    class BrokenApprover:
        name = "test:broken"

        async def approve(self, request: ActionRequest) -> tuple[bool, str]:
            raise RuntimeError("the dialog exploded")

    audit = AuditLog(store=None, jsonl_path=None)
    broker = PermissionBroker(PermissionPolicy(PermissionSettings()), BrokenApprover(), audit)

    outcome = await broker.evaluate(_request(RiskLevel.CONFIRM))

    assert outcome.allowed is False, "a failure to obtain consent is not consent"


async def test_every_decision_is_audited() -> None:
    from jarvis.memory.service import MemoryService

    service = MemoryService.open(":memory:")
    audit = AuditLog(store=service.store, jsonl_path=None)
    broker = PermissionBroker(
        PermissionPolicy(PermissionSettings()), QueuedApprover([False]), audit
    )

    await broker.evaluate(_request(RiskLevel.SAFE, tool="quiet_one"))
    await broker.evaluate(_request(RiskLevel.CONFIRM, tool="loud_one"))

    entries = audit.recent(10)
    service.close()

    assert len(entries) == 2, "boring decisions are audited too; they give the others context"
    assert {entry["target"] for entry in entries} == {"quiet_one", "loud_one"}
    assert {entry["allowed"] for entry in entries} == {1, 0}

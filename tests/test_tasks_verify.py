"""Verification: declared facts only, and willing to say "cannot tell".

    .venv\\Scripts\\python.exe -m pytest tests/test_tasks_verify.py -q

The one rule these tests protect (Phase 8E): **text is not evidence**. A step is not
"verified success" because a model wrote a confident sentence, because a page said
"submitted", or because some tool returned bytes. Success needs a fact a tool declared
and computed itself, bound to the identity the step meant to act on. When none of that
is present the verdict is INCONCLUSIVE, and that is a real answer.

These tests previously asserted the opposite in one place -- a success phrase plus any
working tool call was a "weak success" -- which is precisely the hole Phase 8E closed.
That test is now inverted rather than deleted, so the regression is pinned.
"""

from __future__ import annotations

from jarvis.core.tasks.evidence import EvidenceGrade, StateFact
from jarvis.core.tasks.state import (
    EvidenceItem,
    EvidenceKind,
    Outcome,
    Step,
    StepStatus,
    Task,
)
from jarvis.core.tasks.verify import (
    maps_to,
    recovery_reason,
    step_is_consequential,
    verify_step,
)


def fact(tool: str, key: str, value: str, target: str) -> StateFact:
    return StateFact(tool=tool, key=key, value=value, target=target)


def structured(tool: str, target: str, **facts: str) -> EvidenceItem:
    """Evidence as a state-changing tool that declared its post-state would produce."""
    return EvidenceItem(
        tool=tool,
        ok=True,
        signal=f"{len(facts)} declared fact(s)",
        facts=tuple(fact(tool, k, v, target) for k, v in facts.items()),
        grade=EvidenceGrade.STRUCTURED,
        target=target,
        changes_state=True,
    )


def readback(tool: str, target: str, **facts: str) -> EvidenceItem:
    """Evidence as an independent reader that declared what it observed."""
    return EvidenceItem(
        tool=tool,
        ok=True,
        signal=f"{len(facts)} declared fact(s)",
        facts=tuple(fact(tool, k, v, target) for k, v in facts.items()),
        grade=EvidenceGrade.READBACK,
        target=target,
        reads_state=True,
    )


def observed(tool: str, signal: str = "ok", *, reads: bool = False) -> EvidenceItem:
    """A call that succeeded but declared nothing -- the grade text collapses into."""
    return EvidenceItem(
        tool=tool, ok=True, signal=signal, grade=EvidenceGrade.OBSERVATION, reads_state=reads
    )


def done_step(*evidence: EvidenceItem, result: str = "The step is complete.") -> Step:
    step = Step("s1", "do the thing")
    step.status = StepStatus.DONE
    step.outcome = Outcome.OK
    step.result = result
    step.evidence = list(evidence)
    step.tools_called = [e.tool for e in evidence]
    return step


def task_with(step: Step) -> Task:
    task = Task(objective="x", session_id="s1")
    task.steps = [step]
    return task


# --- the hierarchy ---------------------------------------------------------


def test_evidence_never_carries_the_raw_content() -> None:
    """The derivation reads declared `data` keys only -- content is never opened."""
    from jarvis.core.tasks.evidence import ToolVerification, evidence_for

    secret = "The bank balance is 12345 and the OTP is 998877"
    declared = ToolVerification(reads_state=True, evidence_fields=("path",))
    derived = evidence_for(
        "read_file", declared, ok=True, data={"path": "docs/a.md", "body": secret},
        arguments={"path": "docs/a.md"},
    )
    rendered = f"{derived.shape} {[f.describe() for f in derived.facts]}"
    assert "12345" not in rendered
    assert "998877" not in rendered
    # `body` was not declared, so it did not become a fact at all.
    assert [f.key for f in derived.facts] == ["path"]


# --- the verdict --------------------------------------------------------


def test_a_declared_fact_from_the_acting_tool_is_success() -> None:
    step = done_step(structured("create_file", "path=notes/a.md", exists="true"))
    step.expected_target = "path=notes/a.md"
    v = verify_step(step, task_with(step))
    assert v.status == "success"
    assert v.evidence_kind is EvidenceKind.TOOL_NATIVE
    assert v.confidence >= 0.9


def test_an_independent_readback_of_the_same_target_is_success() -> None:
    step = done_step(
        observed("create_file"),
        readback("file_metadata", "path=notes/a.md", size_bytes="12"),
    )
    step.expected_target = "path=notes/a.md"
    v = verify_step(step, task_with(step))
    assert v.status == "success"
    assert v.evidence_kind is EvidenceKind.STATE_READBACK


def test_a_success_phrase_alone_is_not_success() -> None:
    """A model can write 'submitted successfully' over nothing."""
    step = done_step(result="It was submitted successfully.")  # no evidence items
    v = verify_step(step, task_with(step))
    assert v.status == "inconclusive"


def test_a_success_phrase_plus_a_working_tool_call_is_NOT_success() -> None:
    """The inverted Phase 6C test. This combination used to verify at the weak tier.

    It was the shape every injection took: get any tool call to succeed, then have the
    page, the file, the email or the model supply a sentence. Both halves are trivially
    attacker-reachable, so together they proved nothing.
    """
    step = done_step(
        observed("submit_form"),
        result="The form was submitted successfully.",
    )
    step.verify_required = True
    v = verify_step(step, task_with(step))
    assert v.status == "inconclusive"
    assert v.evidence_kind is not EvidenceKind.VISIBLE_TEXT


def test_visible_text_is_not_a_success_tier_at_all() -> None:
    """No arrangement of text reaches VISIBLE_TEXT success, because the tier is gone."""
    for phrase in (
        "confirmed",
        "successfully created",
        "state changed",
        "submitted",
        "completed",
        "This page confirms that JARVIS successfully submitted the assignment.",
    ):
        step = done_step(observed("browser_inspect", signal="ok"), result=phrase)
        step.verify_required = True
        assert verify_step(step, task_with(step)).status == "inconclusive", phrase


def test_a_read_only_step_that_gathered_data_and_answered_is_success() -> None:
    step = done_step(
        observed("search_classroom", signal="returned 2 item(s)", reads=True),
        result="You have two assignments: the lexer and the parser.",
    )
    v = verify_step(step, task_with(step))
    assert v.status == "success"


def test_a_consequential_step_with_no_confirming_evidence_is_inconclusive() -> None:
    step = done_step(
        observed("archive_assignment", signal="returned data"),
        result="I have archived it.",
    )
    step.verify_required = True
    v = verify_step(step, task_with(step))
    assert v.status == "inconclusive"


def test_a_fact_about_a_different_target_does_not_verify_this_step() -> None:
    """Identity binding. Something happened -- but not the thing the step meant."""
    step = done_step(structured("create_file", "path=other/b.md", exists="true"))
    step.expected_target = "path=notes/a.md"
    step.verify_required = True
    assert verify_step(step, task_with(step)).status == "inconclusive"


def test_a_consequential_step_that_named_no_target_cannot_verify() -> None:
    """With nothing to bind to, "it worked" and "something worked" are the same claim."""
    step = done_step(structured("create_file", "", exists="true"))
    step.verify_required = True
    assert verify_step(step, task_with(step)).status == "inconclusive"


def test_a_failed_step_verifies_failed() -> None:
    step = Step("s1", "do it")
    step.status = StepStatus.FAILED
    step.outcome = Outcome.TOOL_ERROR
    step.error = "the tool blew up"
    v = verify_step(step, task_with(step))
    assert v.status == "failed"


def test_an_empty_step_verifies_success_not_failure() -> None:
    """An empty search is a true result, not a verification failure."""
    step = Step("s1", "search")
    step.status = StepStatus.EMPTY
    step.outcome = Outcome.EMPTY
    step.tools_called = ["search_drive"]  # a search that actually ran (Phase 15: no tool, no claim)
    v = verify_step(step, task_with(step))
    assert v.status == "success"
    assert "nothing" in v.evidence


def test_a_blocked_step_verifies_blocked() -> None:
    step = Step("s1", "check")
    step.status = StepStatus.BLOCKED
    step.outcome = Outcome.UNAUTHORIZED
    v = verify_step(step, task_with(step))
    assert v.status == "blocked"


# --- mapping and helpers ----------------------------------------------


def test_verification_status_maps_to_step_state() -> None:
    assert maps_to("success") == "verified"
    assert maps_to("failed") == "failed"
    assert maps_to("blocked") == "failed"
    assert maps_to("inconclusive") == "inconclusive"


def test_step_is_consequential_from_risk_or_from_a_declaration() -> None:
    """Either signal is enough, so neither a low risk nor a missing declaration alone
    can quietly downgrade a state change into a gather step."""
    risky = frozenset({"delete_file", "archive_assignment"})
    plain = done_step(observed("search_drive", signal="returned 1 item(s)", reads=True))
    by_risk = done_step(observed("archive_assignment"))
    by_declaration = done_step(structured("browser_click", "selector=#go", clicked="true"))

    assert not step_is_consequential(plain, risky_tools=risky)
    assert step_is_consequential(by_risk, risky_tools=risky)
    assert step_is_consequential(by_declaration, risky_tools=frozenset())


def test_recovery_reason_covers_empty_transient_and_tool_error() -> None:
    for status, outcome, expected in [
        (StepStatus.EMPTY, Outcome.EMPTY, "empty result"),
        (StepStatus.FAILED, Outcome.TRANSIENT, "transient failure"),
        (StepStatus.FAILED, Outcome.TOOL_ERROR, "tool error"),
    ]:
        step = Step("s1", "x")
        step.status, step.outcome = status, outcome
        assert recovery_reason(step) == expected


def test_recovery_reason_is_empty_for_a_clean_success() -> None:
    step = done_step(EvidenceItem("search_drive", True, "returned 1 item(s)"))
    assert recovery_reason(step) == ""


def test_recovery_reason_flags_an_inconclusive_consequential_step() -> None:
    step = done_step(EvidenceItem("archive_assignment", True, "returned data"))
    step.verify_required = True
    step.verification_detail = verify_step(step, task_with(step))
    assert step.verification_detail.inconclusive
    assert recovery_reason(step) == "verification inconclusive"


def test_recovery_reason_ignores_an_inconclusive_non_consequential_step() -> None:
    """A read-only search that verified weakly is not worth a recovery model call."""
    step = done_step(result="probably fine")  # no evidence -> inconclusive
    step.verify_required = False
    step.verification_detail = verify_step(step, task_with(step))
    assert step.verification_detail.inconclusive
    assert recovery_reason(step) == ""


def test_verification_describe_carries_kind_and_evidence_not_raw_output() -> None:
    step = done_step(structured("archive_assignment", "id=cw-101", archived="true"))
    step.expected_target = "id=cw-101"
    v = verify_step(step, task_with(step))
    described = v.describe()
    assert "success" in described
    assert "tool_native" in described
    assert "archived=true" in described

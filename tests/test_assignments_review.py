"""The review snapshot and its fingerprint: deterministic, and sensitive to real change.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_review.py -q

§14 / §26: equivalent unchanged state produces the same fingerprint; any material
change -- a byte, a rename, a deletion, a requirement, a verdict -- produces a different
one; and a change to a file *outside* the reviewed set does not.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.models import (
    AssignmentRef,
    PreparationOutcome,
    RequirementCheck,
    Requirements,
    RequirementStatus,
    WorkProduct,
)
from jarvis.core.assignments.review import (
    Review,
    ReviewStatus,
    build_snapshot,
    current_fingerprint,
    render_review,
)
from jarvis.core.assignments.workbench import RequirementWork, WorkSession

_V = RequirementStatus.VERIFIED


@pytest.fixture
def space(settings: Settings, tmp_path: Path) -> Path:
    root = tmp_path / "space"
    (root / "wd").mkdir(parents=True)
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False
    return root


def _ref() -> AssignmentRef:
    return AssignmentRef(
        source="classroom", source_id="w1", course_id="c1",
        title="Lexer", course_name="CS302 Compilers",
    )


def _session(
    *,
    products: list[WorkProduct],
    reqs: list[RequirementWork],
    outcome: PreparationOutcome = PreparationOutcome.PREPARED,
    work_dir: str = "space/wd",
    gaps: list[str] | None = None,
) -> WorkSession:
    return WorkSession(
        ref=_ref(),
        objective="prepare the lexer",
        requirements=Requirements(),
        work_dir=work_dir,
        task_id="t-abc",
        products=products,
        requirement_work=reqs,
        outcome=outcome,
        outcome_reason="a draft exists and 2/2 requirement(s) were verified",
        material_gaps=gaps or [],
    )


def _rw(name: str, status: RequirementStatus = _V, evidence: str = "ok") -> RequirementWork:
    return RequirementWork(
        requirement=name,
        check=RequirementCheck(name, status, evidence),
    )


def _write(space: Path, rel: str, text: str) -> WorkProduct:
    p = space / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return WorkProduct(path=f"space/{rel}", kind="code", line_count=text.count("\n") + 1)


def _fp(space: Path, settings: Settings, *, session: WorkSession) -> str:
    return build_snapshot(session, account_label="college", settings=settings).fingerprint()


# --- §26: stability and sensitivity ---------------------------------


def test_same_state_same_fingerprint(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/lexer.py", "def tok(): pass\n")
    session = _session(products=[p], reqs=[_rw("implement"), _rw("test")])
    assert _fp(space, settings, session=session) == _fp(space, settings, session=session)


def test_one_byte_changed_changes_the_fingerprint(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/lexer.py", "def tok(): pass\n")
    session = _session(products=[p], reqs=[_rw("implement")])
    before = _fp(space, settings, session=session)
    (space / "wd" / "lexer.py").write_text("def tok(): pass \n")  # one extra space
    after = _fp(space, settings, session=session)
    assert before != after


def test_rename_changes_the_fingerprint(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/lexer.py", "x\n")
    s1 = _session(products=[p], reqs=[_rw("implement")])
    p2 = WorkProduct(path="space/wd/lexer2.py", kind="code")
    (space / "wd" / "lexer2.py").write_text("x\n")
    s2 = _session(products=[p2], reqs=[_rw("implement")])
    assert _fp(space, settings, session=s1) != _fp(space, settings, session=s2)


def test_deleted_required_file_changes_the_fingerprint(space: Path, settings: Settings) -> None:
    a = _write(space, "wd/a.py", "a\n")
    b = _write(space, "wd/b.py", "b\n")
    with_both = _fp(space, settings, session=_session(products=[a, b], reqs=[_rw("x")]))
    (space / "wd" / "b.py").unlink()
    snap = build_snapshot(
        _session(products=[a, b], reqs=[_rw("x")]),
        account_label="college", settings=settings,
    )
    live_fp, notes = current_fingerprint(snap, settings)
    assert live_fp != with_both
    assert any("missing" in n for n in notes)


def test_requirement_set_change_changes_the_fingerprint(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/a.py", "a\n")
    r3 = [_rw("a"), _rw("b"), _rw("c")]
    three = _fp(space, settings, session=_session(products=[p], reqs=r3))
    four = _fp(space, settings, session=_session(products=[p], reqs=[*r3, _rw("d")]))
    assert three != four


def test_verdict_change_changes_the_fingerprint(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/a.py", "a\n")
    verified = _fp(space, settings, session=_session(products=[p], reqs=[_rw("a", _V)]))
    missing = _fp(
        space, settings,
        session=_session(products=[p], reqs=[_rw("a", RequirementStatus.MISSING)]),
    )
    assert verified != missing


def test_unrelated_file_outside_the_set_does_not_change_it(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/a.py", "a\n")
    session = _session(products=[p], reqs=[_rw("a")])
    before = _fp(space, settings, session=session)
    (space / "wd" / "scratch.txt").write_text("not part of the review")
    (space / "elsewhere.py").write_text("also not")
    after = _fp(space, settings, session=session)
    assert before == after


def test_product_order_does_not_matter(space: Path, settings: Settings) -> None:
    a = _write(space, "wd/a.py", "a\n")
    b = _write(space, "wd/b.py", "b\n")
    one = _fp(space, settings, session=_session(products=[a, b], reqs=[_rw("x")]))
    two = _fp(space, settings, session=_session(products=[b, a], reqs=[_rw("x")]))
    assert one == two


def test_task_identity_is_bound(space: Path, settings: Settings) -> None:
    """§25.H: a review from task A cannot pass as one from task B."""
    p = _write(space, "wd/a.py", "a\n")
    s1 = _session(products=[p], reqs=[_rw("x")])
    s1.task_id = "t-one"
    s2 = _session(products=[p], reqs=[_rw("x")])
    s2.task_id = "t-two"
    assert _fp(space, settings, session=s1) != _fp(space, settings, session=s2)


def test_assignment_identity_is_bound(space: Path, settings: Settings) -> None:
    """§25.G: the assignment key is in the digest, so a review is per-assignment."""
    p = _write(space, "wd/a.py", "a\n")
    s1 = _session(products=[p], reqs=[_rw("x")])
    s2 = _session(products=[p], reqs=[_rw("x")])
    s2.ref = AssignmentRef(
        source="classroom", source_id="OTHER", course_id="c1",
        title="Lexer", course_name="CS302 Compilers",
    )
    assert _fp(space, settings, session=s1) != _fp(space, settings, session=s2)


# --- current_fingerprint drift detection --------------------------


def test_current_fingerprint_matches_when_nothing_changed(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/a.py", "a\n")
    snap = build_snapshot(
        _session(products=[p], reqs=[_rw("x")]), account_label="college", settings=settings,
    )
    live, notes = current_fingerprint(snap, settings)
    assert live == snap.fingerprint()
    assert notes == []


def test_current_fingerprint_flags_an_edit(space: Path, settings: Settings) -> None:
    p = _write(space, "wd/a.py", "a\n")
    snap = build_snapshot(
        _session(products=[p], reqs=[_rw("x")]), account_label="college", settings=settings,
    )
    (space / "wd" / "a.py").write_text("a changed\n")
    live, notes = current_fingerprint(snap, settings)
    assert live != snap.fingerprint()
    assert any("has changed" in n for n in notes)


# --- Review state machine -----------------------------------------


def test_review_expiry_is_bounded_and_defaults() -> None:
    from jarvis.core.assignments.review import DEFAULT_REVIEW_TTL_S, ReviewSnapshot

    snap = ReviewSnapshot("classroom:w:c", "college", "t", "wd", "prepared", "", (), (), (), ())
    r = Review(
        review_id="rev-1", session_id="s", assignment_source="classroom",
        assignment_source_id="w", assignment_course_id="c", title="T", course_name="C",
        snapshot=snap, fingerprint=snap.fingerprint(), created_at=1000.0,
    )
    assert r.expires_at == 1000.0 + DEFAULT_REVIEW_TTL_S
    assert not r.is_expired(1000.0)
    assert r.is_expired(r.expires_at)


def test_render_review_names_the_boundary_and_never_says_submit() -> None:
    from jarvis.core.assignments.review import ReviewSnapshot

    snap = ReviewSnapshot(
        "classroom:w1:c1", "college", "t-abc", "space/wd", "prepared",
        "2/2 verified",
        (), (), (), (),
    )
    r = Review(
        review_id="rev-x", session_id="s", assignment_source="classroom",
        assignment_source_id="w1", assignment_course_id="c1", title="Lexer",
        course_name="CS302", snapshot=snap, fingerprint=snap.fingerprint(),
    )
    text = render_review(r).lower()
    assert "approving prepared local work" in text
    assert "does not submit" in text
    assert "turn in" in text  # explicitly disclaimed
    assert "submit this" not in text


def test_status_helpers() -> None:
    assert ReviewStatus.READY_FOR_REVIEW.is_open
    assert not ReviewStatus.APPROVED.is_open
    assert ReviewStatus.STALE.is_final
    assert ReviewStatus.REJECTED.is_final
    assert not ReviewStatus.APPROVED.is_final  # it can still go stale

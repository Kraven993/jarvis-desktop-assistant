"""Verification: precise verdicts, never "completed", and it never runs code.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_verify.py -q
"""

from __future__ import annotations

from jarvis.core.assignments.models import (
    PreparationOutcome,
    Requirements,
    RequirementStatus,
    WorkProduct,
)
from jarvis.core.assignments.verify import check_requirement, overall_outcome, verify_all


def _code(path: str = "documents/lexer.py", lines: int = 40) -> WorkProduct:
    return WorkProduct(path=path, kind="code", line_count=lines)


def test_implementation_requirement_verified_when_code_present() -> None:
    check = check_requirement(
        "Provide an implementation of the tokenizer",
        products=[_code()],
        file_texts={"lexer.py": "def tokenize(source):\n    return []"},
    )
    assert check.status is RequirementStatus.VERIFIED


def test_implementation_requirement_missing_when_no_code() -> None:
    check = check_requirement(
        "Implement the function",
        products=[WorkProduct(path="notes.md", kind="notes")],
        file_texts={"notes.md": "I will do this later."},
    )
    assert check.status is RequirementStatus.MISSING


def test_tests_written_but_not_run_is_inconclusive() -> None:
    check = check_requirement(
        "Include unit tests",
        products=[_code("documents/test_lexer.py")],
        file_texts={"test_lexer.py": "def test_basic():\n    assert tokenize('') == []"},
    )
    assert check.status is RequirementStatus.INCONCLUSIVE


def test_tests_verified_only_with_a_passing_run() -> None:
    check = check_requirement(
        "Include unit tests",
        products=[_code("documents/test_lexer.py")],
        file_texts={"test_lexer.py": "def test_basic(): assert True"},
        test_output="collected 3 items ... 3 passed in 0.02s",
    )
    assert check.status is RequirementStatus.VERIFIED


def test_failing_run_is_missing() -> None:
    check = check_requirement(
        "Include unit tests",
        products=[_code("documents/test_lexer.py")],
        file_texts={"test_lexer.py": "x"},
        test_output="1 failed, 2 passed",
    )
    assert check.status is RequirementStatus.MISSING


def test_word_count_requirement() -> None:
    short = check_requirement(
        "Write at least 1000 words",
        products=[WorkProduct(path="essay.md", kind="report", word_count=300)],
        file_texts={"essay.md": "..."},
    )
    assert short.status is RequirementStatus.MISSING
    ok = check_requirement(
        "Write at least 1000 words",
        products=[WorkProduct(path="essay.md", kind="report", word_count=1050)],
        file_texts={"essay.md": "..."},
    )
    assert ok.status is RequirementStatus.VERIFIED


def test_complexity_requirement_reads_the_text() -> None:
    check = check_requirement(
        "Document the time complexity",
        products=[_code()],
        file_texts={"lexer.py": "# Runs in O(n) over the input length."},
    )
    assert check.status is RequirementStatus.VERIFIED


def test_overall_outcome_is_never_completed() -> None:
    assert PreparationOutcome.__members__.get("COMPLETED") is None
    outcome, _ = overall_outcome([], [])
    assert outcome is PreparationOutcome.NOT_STARTED


def test_overall_partial_when_a_requirement_is_missing() -> None:
    reqs = Requirements(
        deliverables=("Provide an implementation", "Include unit tests"),
    )
    checks = verify_all(
        reqs,
        products=[_code()],
        file_texts={"lexer.py": "def tokenize(s): return []"},
    )
    outcome, reason = overall_outcome([_code()], checks)
    assert outcome is PreparationOutcome.PARTIALLY_PREPARED
    assert "not met" in reason


def test_blocked_reason_wins() -> None:
    outcome, reason = overall_outcome(
        [_code()], [], blocked_reason="the dataset is only in Drive"
    )
    assert outcome is PreparationOutcome.BLOCKED
    assert "dataset" in reason

"""Automatic extraction: durable facts in, chatter out.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory_extraction.py
"""

from __future__ import annotations

import pytest

from jarvis.memory.extraction import CandidateExtractor
from jarvis.memory.types import Confidence, MemoryType


@pytest.fixture
def extract() -> CandidateExtractor:
    return CandidateExtractor()


@pytest.mark.parametrize(
    ("text", "expected_type"),
    [
        ("I prefer Python for scripting", MemoryType.PREFERENCE),
        ("my favourite editor is VS Code", MemoryType.PREFERENCE),
        ("I usually work on assignments in the evening", MemoryType.ROUTINE),
        ("I am a physics student", MemoryType.PERSONAL_FACT),
        ("I live in Chennai", MemoryType.PERSONAL_FACT),
        ("my physics teacher wants SI units", MemoryType.RELATIONSHIP),
        ("I want you to always answer concisely", MemoryType.INSTRUCTION),
    ],
)
def test_durable_statements_are_captured(
    extract: CandidateExtractor, text: str, expected_type: MemoryType
) -> None:
    got = extract.extract(text)
    assert got, f"expected a candidate for {text!r}"
    assert got[0].type is expected_type
    assert got[0].content.startswith("The user")


@pytest.mark.parametrize(
    "text",
    [
        "what time is it?",
        "yeah sure",
        "ok thanks",
        "I was tired yesterday",
        "I just finished the assignment",
        "hmm",
        "can you open my downloads folder?",
        "I think it might rain later",
    ],
)
def test_chatter_is_ignored(extract: CandidateExtractor, text: str) -> None:
    assert extract.extract(text) == []


def test_auto_extraction_is_never_high_confidence(extract: CandidateExtractor) -> None:
    for text in ("I prefer dark mode", "I always use tabs", "my name is Alex"):
        for candidate in extract.extract(text):
            assert candidate.confidence is not Confidence.HIGH


def test_a_hedged_statement_is_low_confidence(extract: CandidateExtractor) -> None:
    got = extract.extract("I think I prefer Rust these days")
    assert got and got[0].confidence is Confidence.LOW


def test_a_confident_statement_is_medium(extract: CandidateExtractor) -> None:
    got = extract.extract("I prefer Celsius")
    assert got and got[0].confidence is Confidence.MEDIUM


def test_a_statement_with_a_secret_is_not_extracted(extract: CandidateExtractor) -> None:
    assert extract.extract("I always use the password hunter2-abcdef for that site") == []


def test_content_is_rewritten_to_third_person(extract: CandidateExtractor) -> None:
    got = extract.extract("I prefer concise answers")
    assert got[0].content == "The user prefers concise answers."

"""Privacy: credentials and secrets never reach the store.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory_privacy.py
"""

from __future__ import annotations

import pytest

from jarvis.memory.privacy import is_safe_to_store, scan


@pytest.mark.parametrize(
    "unsafe",
    [
        "my password is hunter2xyz",
        "My PIN is 4821",
        "the api key is sk-1234567890abcdefghijklmn",
        "token: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "AIzaSyA1234567890abcdefghijklmnopqrstuvw",
        "AKIAIOSFODNN7EXAMPLE",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "my card number is 4111 1111 1111 1111",
        "SSN 123-45-6789",
        "client_secret = aVeryLongSecretValueThatIsClearlyACredential123",
        "here is the bearer eyJhbGciOiToken.eyJzdWIiPayload.SflKxwSignature",
    ],
)
def test_credentials_are_flagged(unsafe: str) -> None:
    reasons = scan(unsafe)
    assert reasons, f"{unsafe!r} should have been flagged"
    assert not is_safe_to_store(unsafe)


@pytest.mark.parametrize(
    "safe",
    [
        "The user prefers Python for personal projects.",
        "The user's physics teacher wants answers in SI units.",
        "The user lives in Chennai and studies physics.",
        "The user's project is at C:/Users/kath/Jarvis.",
        "The user usually works in the evening.",
        "The user's dog is named Biscuit.",
    ],
)
def test_ordinary_facts_are_allowed(safe: str) -> None:
    assert scan(safe) == []
    assert is_safe_to_store(safe)


def test_the_reason_is_human_readable() -> None:
    (reason,) = scan("my password is abc123xyz")
    assert reason.startswith("it ")

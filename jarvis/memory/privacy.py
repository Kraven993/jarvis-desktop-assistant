"""Keeping secrets out of the memory store.

A memory database is a plaintext file that gets read back into an LLM prompt every
session. Passwords, API keys, tokens and private keys must never land in it -- not
even when the user explicitly says "remember my password is ...". An explicit request
is authority to store a *fact*, not a licence to persist a credential in the clear.

:func:`scan` returns a list of human-readable reasons a piece of text is unsafe to
store. An empty list means it is fine. The memory layer calls this before every
persist, explicit or automatic, and refuses (explaining why) when it is non-empty.

This is pattern matching, not comprehension: it will miss a cleverly worded secret and
may occasionally flag something innocuous. Both failure modes are acceptable -- the
cost of a false positive is "JARVIS asks you to rephrase", the cost of a false negative
is a leaked key.
"""

from __future__ import annotations

import re

# Each entry: (compiled pattern, reason shown to the user).
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "it contains a private key",
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        "it looks like an API secret key",
    ),
    (
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b"),
        "it looks like a GitHub token",
    ),
    (
        re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
        "it looks like a Google API key",
    ),
    (
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
        "it looks like a Slack token",
    ),
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "it looks like an AWS access key id",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "it looks like a JSON web token",
    ),
    (
        re.compile(
            r"\b(?:my\s+)?(?:password|passphrase|passcode|pin|secret|api[\s_-]?key|"
            r"access[\s_-]?token|auth[\s_-]?token|client[\s_-]?secret)\s+(?:is|=|:)\s*\S+",
            re.IGNORECASE,
        ),
        "it appears to state a password or secret",
    ),
    (
        # "the password hunter2x", "passphrase = ...": a secret word followed closely
        # by a token that looks like a value (has a digit, or is long).
        re.compile(
            r"\b(password|passphrase|passcode|secret\s+key)\b\W+(?=\S*\d|\S{8,})[\w.\-]{4,}",
            re.IGNORECASE,
        ),
        "it appears to include a password",
    ),
    (
        re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b"),
        "it looks like a payment card number",
    ),
    (
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "it looks like a social security number",
    ),
    (
        re.compile(
            r"\b(?:token|secret|key|credential)s?\b[^.\n]{0,20}?[:=]\s*[A-Za-z0-9+/=_-]{20,}"
        ),
        "it embeds what looks like a credential",
    ),
]

#: A long unbroken high-entropy blob, flagged only when a secret-ish word is nearby.
_BLOB = re.compile(r"[A-Za-z0-9+/=_-]{28,}")
_SECRET_WORD = re.compile(
    r"\b(token|secret|key|credential|password|api|bearer|auth)\b", re.IGNORECASE
)


def scan(text: str) -> list[str]:
    """Reasons ``text`` is unsafe to persist. Empty list == safe."""
    reasons: list[str] = []
    for pattern, reason in _PATTERNS:
        if pattern.search(text) and reason not in reasons:
            reasons.append(reason)

    if not reasons and _SECRET_WORD.search(text):
        for blob in _BLOB.findall(text):
            # A real word has vowels and is not 30 characters long; a key does not.
            if not re.search(r"[aeiou]", blob, re.IGNORECASE) or len(blob) >= 40:
                reasons.append("it contains a high-entropy string next to a security term")
                break

    return reasons


def is_safe_to_store(text: str) -> bool:
    return not scan(text)

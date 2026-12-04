"""Noticing, conservatively, when something said in passing is worth keeping.

The test for a memory candidate: *if JARVIS forgot this, would it be meaningfully less
useful next week?* "I prefer Celsius" passes. "I'm tired" does not. "What time is it?"
certainly does not.

This is deliberately **rule-based, not model-based**. An LLM extractor would be more
flexible and also non-deterministic, slower, another API call per turn, and another
place for a prompt injection to land. A tight set of first-person "durable statement"
patterns covers the cases that matter and never fires on a question, a filler, or a
past-tense aside. Explicit "remember this" does not come through here at all -- it goes
straight to the store at HIGH confidence.

Everything this produces is at most MEDIUM confidence. The model's guesses about the
user do not get to become established facts on their own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis.memory.privacy import scan
from jarvis.memory.types import Confidence, MemoryType

_MIN_LEN = 8
_MAX_LEN = 240

# Things that are never a memory, whatever else they contain.
_FILLER = re.compile(
    r"^\s*(yeah|yep|yes|no|nope|ok(ay)?|sure|thanks?|thank you|got it|nice|cool|"
    r"hmm+|hi|hey|hello|please|nvm|never ?mind)\b[\s.!]*$",
    re.IGNORECASE,
)
_EPHEMERAL = re.compile(
    r"\bI\s+(was|went|did|saw|had|have been|watched|ate|met|forgot|finished|"
    r"just|already|currently|right now|today|am tired|am hungry|am bored|feel)\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(maybe|perhaps|i think|i guess|probably|possibly|might|not sure|i suppose)\b",
    re.IGNORECASE,
)
# Leading hedge that we strip before pattern-matching, but that still marks the
# candidate LOW confidence: "I think I prefer Rust" -> match "I prefer Rust", low.
_LEADING_HEDGE = re.compile(
    r"^\s*(i think|i guess|i suppose|maybe|perhaps|probably|honestly|actually)[,\s]+",
    re.IGNORECASE,
)
# "remember: always use SI units" is the same standing request as "always use SI
# units", and a user phrasing it the natural way should not lose the meaning. Stripped
# before the rules run so the *directive* patterns below still see the directive.
#
# This is load-bearing for Phase 8D: the extractor is the only writer that may claim
# USER provenance, so if it did not recognise the commonest phrasing of a standing
# instruction, the honest route to one would be closed and only the unsafe route --
# the model calling `remember(type="instruction")` -- would appear to work.
_LEADING_REMEMBER = re.compile(
    r"^\s*(please\s+)?(remember|note|keep in mind|bear in mind)"
    r"(\s+(that|this|to))?\s*[:,]?\s+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MemoryCandidate:
    content: str
    type: MemoryType
    confidence: Confidence
    importance: int
    reason: str


# (pattern, memory type, importance, rewrite). The rewrite turns "I prefer X" into
# "User prefers X"; where a clean rewrite is not obvious it prefixes "User: ".
_RULES: list[tuple[re.Pattern[str], MemoryType, int]] = [
    (re.compile(r"^\s*i\s+(prefer|like|love|enjoy|favou?r)\b.+", re.I), MemoryType.PREFERENCE, 3),
    (re.compile(r"^\s*i\s+(use|write|code|work)\s+(in\s+)?\w.+", re.I), MemoryType.PREFERENCE, 3),
    (re.compile(r"^\s*my\s+(favou?rite|preferred)\s+\w.+\bis\b.+", re.I), MemoryType.PREFERENCE, 3),
    (re.compile(r"^\s*i\s+(always|usually|normally|generally|tend to|often)\b.+", re.I),
     MemoryType.ROUTINE, 2),
    (re.compile(r"^\s*i\s+(am|'m)\s+(a|an)\s+\w.+", re.I), MemoryType.PERSONAL_FACT, 3),
    (re.compile(r"^\s*i\s+(study|studying|major(ing)? in|learn(ing)?)\s+\w.+", re.I),
     MemoryType.PERSONAL_FACT, 3),
    (re.compile(r"^\s*i\s+(live|am based|reside)\s+in\s+\w.+", re.I), MemoryType.PERSONAL_FACT, 3),
    (re.compile(r"^\s*(call me|my name is|i('m| am))\s+[A-Z]\w+\s*$", re.I),
     MemoryType.PERSONAL_FACT, 4),
    (re.compile(
        r"^\s*my\s+(\w+\s+)?(teacher|professor|lecturer|tutor|instructor|manager|boss|"
        r"colleague|supervisor|mentor|advisor)\b.+", re.I), MemoryType.RELATIONSHIP, 3),
    (re.compile(r"^\s*my\s+\w+\s+(project|assignment|dissertation|thesis)\b.+", re.I),
     MemoryType.PROJECT, 4),
    (re.compile(r"^\s*i\s+(want|need|'d like)\s+you\s+to\s+(always\s+)?\w.+", re.I),
     MemoryType.INSTRUCTION, 4),
    (re.compile(r"^\s*(always|never)\s+\w.+", re.I), MemoryType.INSTRUCTION, 4),
    (re.compile(r"^\s*i\s+(am\s+)?(switching|moving|changing)\s+to\s+\w.+", re.I),
     MemoryType.PREFERENCE, 3),
]

_REWRITES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^\s*i\s+am\b", re.I), "The user is"),
    (re.compile(r"^\s*i'?m\b", re.I), "The user is"),
    (re.compile(r"^\s*i\s+prefer\b", re.I), "The user prefers"),
    (re.compile(r"^\s*i\s+like\b", re.I), "The user likes"),
    (re.compile(r"^\s*i\s+love\b", re.I), "The user likes"),
    (re.compile(r"^\s*i\s+enjoy\b", re.I), "The user enjoys"),
    (re.compile(r"^\s*i\s+use\b", re.I), "The user uses"),
    (re.compile(r"^\s*i\s+work\b", re.I), "The user works"),
    (re.compile(r"^\s*i\s+write\b", re.I), "The user writes"),
    (re.compile(r"^\s*i\s+studying\b", re.I), "The user is studying"),
    (re.compile(r"^\s*i\s+study\b", re.I), "The user studies"),
    (re.compile(r"^\s*i\s+live\b", re.I), "The user lives"),
    (re.compile(r"^\s*i\s+want\s+you\s+to\b", re.I), "The user wants JARVIS to"),
    (re.compile(r"^\s*i\s+need\s+you\s+to\b", re.I), "The user wants JARVIS to"),
    (re.compile(r"^\s*call me\b", re.I), "The user prefers to be called"),
    (re.compile(r"^\s*my name is\b", re.I), "The user's name is"),
    (re.compile(r"^\s*my\b", re.I), "The user's"),
]


class CandidateExtractor:
    """Pulls durable-fact candidates out of a single user utterance."""

    def extract(self, user_text: str) -> list[MemoryCandidate]:
        raw = " ".join(user_text.split())
        if not (_MIN_LEN <= len(raw) <= _MAX_LEN):
            return []
        if raw.rstrip().endswith("?") or _FILLER.match(raw) or _EPHEMERAL.search(raw):
            return []
        if scan(raw):
            return []  # never auto-store something with a secret in it

        hedged = bool(_HEDGE.search(raw))
        text = _LEADING_REMEMBER.sub("", raw).strip()
        text = _LEADING_HEDGE.sub("", text).strip()
        text = text[0].upper() + text[1:] if text else text

        for pattern, mtype, importance in _RULES:
            if not pattern.match(text):
                continue
            confidence = Confidence.LOW if hedged else Confidence.MEDIUM
            return [
                MemoryCandidate(
                    content=_rewrite(text),
                    type=mtype,
                    confidence=confidence,
                    importance=importance,
                    reason=f"matched the '{pattern.pattern[:32]}...' durable-statement rule",
                )
            ]
        return []


def _rewrite(text: str) -> str:
    body = text[0].upper() + text[1:]
    for pattern, replacement in _REWRITES:
        new, n = pattern.subn(replacement, body, count=1)
        if n:
            body = new
            break
    else:
        body = f"The user mentioned: {body}"
    if not body.endswith((".", "!", "…")):
        body += "."
    return body

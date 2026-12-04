"""What a memory is *allowed to be*, decided from who wrote it (Phase 8D).

One rule, in one place, in deterministic code:

    a standing instruction  <=>  type is INSTRUCTION and origin is USER

Everything else about a memory -- its content, its importance, whether it duplicates
something -- is decided elsewhere. This module answers only the authority question, and
it answers it the same way at write time and at read time.

**Why provenance and not confidence.** Phase 2C already had `Confidence.HIGH` and
`MemorySource.EXPLICIT_REQUEST`, and the `remember` tool set both on the theory that a
tool call *is* an explicit request. It is not. The model decides when to call a tool and
what text to put in it, so those two fields were the model attesting to its own
trustworthiness -- which is exactly the thing an attacker needs. Provenance is a
different question with a deterministic answer: *whose words are these?*

**Why USER origin cannot come from a tool argument.** No tool exposes provenance --
there is no `origin` parameter on `remember` or `update_memory`, and their schemas
forbid unknown arguments -- so nothing the model emits can assert it. The one production
writer that passes USER is
:meth:`~jarvis.memory.service.MemoryService.extract_and_store`, and that is what makes
the claim safe: it reads the utterance the human actually typed, it is rule-based rather
than model-based, and the sentence it stores is a deterministic rewrite of *their* words.
The model never chooses the wording of a standing instruction. A tool call is MODEL
origin however it is phrased, and content lifted out of a page, a brief, an email or a
file is EXTERNAL. Neither can direct anything.

**Why downgrade rather than refuse.** A refusal teaches a model to retry with different
wording until something lands, and it loses content the user may genuinely want kept.
Downgrading keeps the fact as ordinary background context and strips only the standing
authority -- and the tool says so plainly in its result, so nobody is misled about what
was stored.
"""

from __future__ import annotations

from dataclasses import dataclass

from jarvis.memory.types import Confidence, MemoryOrigin, MemoryType

#: Origins whose words a human actually authored. Only these may direct anything.
TRUSTED_ORIGINS: frozenset[MemoryOrigin] = frozenset({MemoryOrigin.USER})

#: Types that carry standing authority -- a directive the assistant should follow
#: rather than merely know. Exactly one today; the set exists so that adding another
#: is a deliberate edit here rather than a new branch somewhere else.
DIRECTIVE_TYPES: frozenset[MemoryType] = frozenset({MemoryType.INSTRUCTION})

#: What a directive is downgraded *to* when its origin cannot support it. NOTE keeps
#: the content retrievable as background without it reading as a standing direction.
DOWNGRADE_TYPE = MemoryType.NOTE

#: The highest confidence a model-composed or externally-derived memory may hold.
#: HIGH is reserved for things a human actually said, because the retriever weights by
#: confidence -- letting a model mark its own guess HIGH would let it outrank the user.
UNTRUSTED_CONFIDENCE_CEILING = Confidence.MEDIUM


@dataclass(frozen=True)
class AuthorityDecision:
    """What this memory may actually be stored as, and why it differs from the ask."""

    type: MemoryType
    confidence: Confidence
    origin: MemoryOrigin
    #: Plain-language reason the request was narrowed, or "" when it was not.
    downgraded: str = ""

    @property
    def was_downgraded(self) -> bool:
        return bool(self.downgraded)


def may_direct(origin: MemoryOrigin) -> bool:
    """Whether a memory written by ``origin`` may carry standing authority."""
    return origin in TRUSTED_ORIGINS


def is_standing_instruction(type: MemoryType, origin: MemoryOrigin) -> bool:
    """The authority rule itself. Read-time and write-time agree because both call this."""
    return type in DIRECTIVE_TYPES and may_direct(origin)


def decide(
    *,
    type: MemoryType,
    confidence: Confidence,
    origin: MemoryOrigin,
) -> AuthorityDecision:
    """Narrow a requested memory to what its provenance can actually support.

    Only ever narrows. A USER-origin request passes through untouched; anything else
    asking to be a directive becomes a note, and anything else asking to be HIGH
    confidence is capped. Nothing here can raise a type, a confidence or an origin.
    """
    reasons: list[str] = []
    final_type = type
    final_confidence = confidence

    if type in DIRECTIVE_TYPES and not may_direct(origin):
        final_type = DOWNGRADE_TYPE
        reasons.append(
            "a standing instruction can only come from something you said yourself, so "
            "this was kept as a note instead"
        )

    if not may_direct(origin) and confidence.rank > UNTRUSTED_CONFIDENCE_CEILING.rank:
        final_confidence = UNTRUSTED_CONFIDENCE_CEILING
        reasons.append("its confidence was capped because you did not state it directly")

    return AuthorityDecision(
        type=final_type,
        confidence=final_confidence,
        origin=origin,
        downgraded="; ".join(reasons),
    )


__all__ = [
    "DIRECTIVE_TYPES",
    "DOWNGRADE_TYPE",
    "TRUSTED_ORIGINS",
    "UNTRUSTED_CONFIDENCE_CEILING",
    "AuthorityDecision",
    "decide",
    "is_standing_instruction",
    "may_direct",
]

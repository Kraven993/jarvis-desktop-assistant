"""What a visual observation is, and what it explicitly is not.

The whole phase turns on one sentence, so it is worth stating where the types live:
**vision is an observer, not an actor.** These dataclasses are the only thing the vision
subsystem can produce. There is no field here that names an element to click, a value to
type, or an action to take -- not because the model is asked not to emit one, but because
there is nowhere for one to go.

``confidence`` is evidence, not permission. It never gates anything on its own: a high
confidence cannot approve an action, and a low one cannot block a deterministic result.
The one thing it does is decide whether an *inconclusive* deterministic verification
becomes conclusive, which is the narrowest possible use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

#: How much text a single observation may carry back. A model asked to describe a page
#: can produce an essay; this is verification evidence, not prose.
MAX_SUMMARY_CHARS = 600
MAX_EVIDENCE_ITEMS = 6
MAX_EVIDENCE_CHARS = 160


class VisualTask(StrEnum):
    """The questions vision may be asked. A closed set, deliberately.

    Free-form prompting would make this a general-purpose vision endpoint with a
    browser attached. Each task below has a fixed instruction, a fixed output shape, and
    a reason to exist in a verification pipeline; anything else is a capability nobody
    asked for.
    """

    DESCRIBE = "describe"
    """What is visibly on the page. For a human to read, not for a decision."""

    VERIFY_SUCCESS = "verify_success"
    """Does the page visibly show that an action succeeded?"""

    DETECT_ERROR = "detect_error"
    """Is there a visible error, validation failure or rejection?"""

    DETECT_CHALLENGE = "detect_challenge"
    """Is a CAPTCHA, bot check or MFA prompt visible? Detection only -- never solving."""

    DETECT_LOGIN = "detect_login"
    """Does this look like a sign-in page? Used to say "you need to log in yourself"."""

    DETECT_MODAL = "detect_modal"
    """Is a dialog or overlay covering the page? Explains a click that did nothing."""


class VisualState(StrEnum):
    """What the model concluded. Validated against this set on the way in.

    A response naming anything else becomes :attr:`UNKNOWN` rather than being trusted:
    the model's output is derived from a page, and a page is untrusted input.
    """

    SUCCESS = "success"
    FAILURE = "failure"
    CHALLENGE = "challenge"
    """A human-verification or MFA challenge is visible. Never solved, only reported."""

    LOGIN_REQUIRED = "login_required"
    MODAL = "modal"
    NEUTRAL = "neutral"
    """Nothing decisive either way. The honest answer most of the time."""

    UNKNOWN = "unknown"
    """The model did not answer in a usable shape."""

    @classmethod
    def coerce(cls, value: object) -> VisualState:
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return cls.UNKNOWN

    @property
    def is_blocking(self) -> bool:
        """Whether this means a person has to take over."""
        return self in (VisualState.CHALLENGE, VisualState.LOGIN_REQUIRED)


@dataclass(frozen=True)
class VisualObservation:
    """One bounded look at one image.

    Everything textual on it came, ultimately, from a web page: the model was shown a
    picture of somebody's screen and asked a narrow question. So ``summary`` and
    ``evidence`` are **untrusted data** exactly as page text is, and reach the model
    through the agent's existing untrusted-content frame.
    """

    task: VisualTask
    state: VisualState
    #: 0.0-1.0, the model's own stated confidence. Advisory. See the module docstring.
    confidence: float = 0.0
    summary: str = ""
    evidence: tuple[str, ...] = ()
    #: Set when the observation could not be made at all -- no model, refused image,
    #: timeout, unparseable answer. Distinct from a low-confidence NEUTRAL, which is a
    #: real answer meaning "I looked and could not tell".
    error: str = ""
    model: str = ""
    duration_s: float = 0.0
    image_summary: str = ""
    observed_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def ok(self) -> bool:
        """Whether an observation was actually made. Not whether it says 'success'."""
        return not self.error and self.state is not VisualState.UNKNOWN

    @property
    def is_confident(self) -> bool:
        """Whether this is strong enough to settle an otherwise inconclusive result.

        The threshold is deliberately high. Vision is the weakest evidence source in the
        system and is consulted only when everything deterministic has already failed to
        decide; letting a hesitant guess resolve that would be worse than admitting the
        answer is unknown.
        """
        return self.ok and self.confidence >= 0.75

    def describe(self) -> str:
        if self.error:
            return f"Visual check could not be made: {self.error}"
        lines = [
            f"Visual observation ({self.task.value}): {self.state.value} "
            f"(confidence {self.confidence:.2f})"
        ]
        if self.summary:
            lines.append(f"  {self.summary}")
        if self.evidence:
            lines.append("  Seen on the page:")
            lines.extend(f"    - {item}" for item in self.evidence)
        if self.state.is_blocking:
            lines.append(
                "  This needs you: JARVIS does not complete security challenges or "
                "sign-in prompts."
            )
        return "\n".join(lines)

    def audit_detail(self) -> dict[str, object]:
        """Safe metadata only.

        No image, no summary, no evidence text. A screenshot can contain anything that
        was on screen -- a message, an address, a code someone had just been sent -- and
        the audit question is "was a visual check made and what did it conclude", which
        the shape answers without keeping any of it.
        """
        return {
            "task": self.task.value,
            "state": self.state.value,
            "confidence": round(self.confidence, 2),
            "evidence_count": len(self.evidence),
            "model": self.model,
            "duration_s": round(self.duration_s, 3),
            "error": bool(self.error),
        }


def clean_evidence(raw: object) -> tuple[str, ...]:
    """Bound a list of evidence strings from a model response."""
    if not isinstance(raw, list):
        return ()
    out: list[str] = []
    for item in raw[:MAX_EVIDENCE_ITEMS]:
        text = " ".join(str(item).split())[:MAX_EVIDENCE_CHARS]
        if text:
            out.append(text)
    return tuple(out)


def clean_confidence(raw: object) -> float:
    """Clamp a model-supplied confidence into 0.0-1.0, or 0.0 if it is not a number."""
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if value != value:  # NaN
        return 0.0
    return max(0.0, min(1.0, value))

"""What a model can do, and what a task needs. The vocabulary the router thinks in.

Two types and one relation. :class:`Capabilities` describes a model; :class:`Requirements`
describes a task; ``Requirements.satisfied_by(Capabilities)`` decides eligibility. Nothing
in the router ranks a model it has not first established is *able* to do the work.

**Capabilities are read from provider metadata, never inferred from a model's name.**
OpenRouter publishes `architecture.input_modalities` and `supported_parameters`; Groq and
Cloudflare publish their own. Guessing that "vision" in a slug means it can see -- or that
its absence means it cannot -- is how a text-only model ends up being handed a screenshot.
Where a provider genuinely publishes nothing, the capability is recorded as *unknown*
rather than assumed, and an unknown capability does not satisfy a requirement.

That last rule is the load-bearing one. `UNKNOWN` failing closed means a metadata gap
costs a model some eligibility, and never costs the user a task silently done wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Support(StrEnum):
    """Whether a model supports something. Three states, deliberately, not two.

    ``UNKNOWN`` is the reason this is not a bool. A provider that publishes no tool
    metadata is not the same as one that publishes "no tools", and collapsing them means
    either trusting a silence or discarding a whole provider. Keeping them apart lets an
    unknown be *reported* as unknown, benchmarked into certainty, and meanwhile treated
    as a no by anything that has to decide.
    """

    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"

    @property
    def ok(self) -> bool:
        """Whether this counts as support. ``UNKNOWN`` does not -- it fails closed."""
        return self is Support.YES

    @classmethod
    def of(cls, value: object) -> Support:
        """Coerce provider metadata into a state. ``None`` means the provider was silent."""
        if value is None:
            return cls.UNKNOWN
        if isinstance(value, Support):
            return value
        if isinstance(value, bool):
            return cls.YES if value else cls.NO
        text = str(value).strip().lower()
        if text in {"yes", "true", "1", "supported"}:
            return cls.YES
        if text in {"no", "false", "0", "unsupported"}:
            return cls.NO
        return cls.UNKNOWN


class Modality(StrEnum):
    """What a model can be given or can produce."""

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


@dataclass(frozen=True)
class Capabilities:
    """What one model can do.

    Defaults are deliberately pessimistic: a card built with no metadata claims text and
    nothing else. A provider adapter fills in what its API actually publishes.
    """

    #: Text in, text out. Effectively always true for a chat model; present so a
    #: non-chat model (an embedder, a speech model) can say no and be filtered out.
    text: Support = Support.YES
    vision: Support = Support.UNKNOWN
    tool_calling: Support = Support.UNKNOWN
    #: Whether the model will reliably honour a supplied JSON schema. Distinct from
    #: `tool_calling`: a model can emit a tool call and still not obey `response_format`.
    structured_output: Support = Support.UNKNOWN
    #: Whether the model does explicit chain-of-thought / reasoning-token work. A
    #: preference signal for hard tasks, never a requirement gate on its own.
    reasoning: Support = Support.UNKNOWN
    streaming: Support = Support.UNKNOWN

    context_length: int = 0
    max_output_tokens: int = 0

    input_modalities: frozenset[Modality] = field(
        default_factory=lambda: frozenset({Modality.TEXT})
    )
    output_modalities: frozenset[Modality] = field(
        default_factory=lambda: frozenset({Modality.TEXT})
    )

    @property
    def is_chat_model(self) -> bool:
        """Whether this is a thing JARVIS can hold a conversation with.

        Guards against a provider's model list including embedders, speech models and
        image generators -- all of which accept a POST and none of which can answer a
        question. Text *out* is the discriminator; text in is not, since a
        vision-to-text model still qualifies.
        """
        return self.text.ok and Modality.TEXT in self.output_modalities

    def describe(self) -> str:
        flags = [
            name
            for name, state in (
                ("vision", self.vision),
                ("tools", self.tool_calling),
                ("json", self.structured_output),
                ("reasoning", self.reasoning),
            )
            if state.ok
        ]
        window = f"{self.context_length // 1000}k" if self.context_length else "?"
        return f"{', '.join(flags) or 'text only'} · {window} ctx"


@dataclass(frozen=True)
class Requirements:
    """What a task needs before a model may be considered for it.

    Every field is a *hard* gate. Preferences -- "this would go better on a reasoning
    model" -- are not expressed here; they belong to scoring, because a preference that
    silently excludes a model is a requirement wearing a disguise.
    """

    vision: bool = False
    tool_calling: bool = False
    structured_output: bool = False
    #: Rough size of the prompt this task will send. A model whose window is smaller
    #: than this is not merely worse, it will truncate or fail.
    min_context: int = 0
    min_output_tokens: int = 0

    def satisfied_by(self, capabilities: Capabilities) -> bool:
        return not self.unmet_by(capabilities)

    def unmet_by(self, capabilities: Capabilities) -> tuple[str, ...]:
        """Which requirements this model fails. Empty means eligible.

        Returns reasons rather than a bool so a refusal can say *why* no model was
        found, which is the difference between a bug report and a shrug.
        """
        missing: list[str] = []
        if not capabilities.is_chat_model:
            missing.append("cannot produce text")
        if self.vision and not capabilities.vision.ok:
            missing.append("cannot see images")
        if self.tool_calling and not capabilities.tool_calling.ok:
            missing.append("cannot call tools")
        if self.structured_output and not capabilities.structured_output.ok:
            missing.append("cannot follow a JSON schema")
        if self.min_context and capabilities.context_length < self.min_context:
            missing.append(
                f"context window {capabilities.context_length} < {self.min_context} needed"
            )
        if self.min_output_tokens and capabilities.max_output_tokens < self.min_output_tokens:
            missing.append(
                f"max output {capabilities.max_output_tokens} < "
                f"{self.min_output_tokens} needed"
            )
        return tuple(missing)

    def describe(self) -> str:
        parts = [
            name
            for name, needed in (
                ("vision", self.vision),
                ("tool calling", self.tool_calling),
                ("structured output", self.structured_output),
            )
            if needed
        ]
        if self.min_context:
            parts.append(f"{self.min_context // 1000}k context")
        return ", ".join(parts) or "text"


__all__ = ["Capabilities", "Modality", "Requirements", "Support"]

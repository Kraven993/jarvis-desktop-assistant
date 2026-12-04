"""What models exist, what they can do, and what they cost.

A :class:`ModelCard` is one (provider, model) pair with its capabilities, its free
status, its published limits and whatever the benchmark has learned about it. The
:class:`ModelRegistry` holds them and answers "which of these could do this job?".

**Free is a claim that needs evidence.** :class:`Availability` distinguishes genuinely
free recurring access from a trial, from promotional credit, from paid. A model list
saying `"pricing": {"prompt": "0"}` is evidence for FREE; a model merely *appearing* in
a provider's catalogue is evidence for nothing. Where the provider does not make the
distinction clear, the answer is ``UNKNOWN`` and the router treats it as not-free rather
than spending someone's money to find out.

The registry deliberately holds no "best model" opinion. Ranking lives in the router and
is driven by measurements; a registry that knew a winner would be a hard-coded choice
wearing a data structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum

from jarvis.models.capabilities import Capabilities, Requirements


class Availability(StrEnum):
    """How a model is paid for. The distinction the brief insists on.

    Collapsing these to a bool is what produces a benchmark that claims a model is free
    because it was reachable once on a trial credit.
    """

    FREE = "free"
    """Genuinely free recurring access under the provider's current published terms."""

    TRIAL = "trial"
    """Free only until a time-limited trial ends."""

    PROMOTIONAL = "promotional"
    """Free only while promotional credit lasts."""

    PAID = "paid"
    LOCAL = "local"
    """Runs on this machine. Costs nothing but electricity and patience."""

    UNKNOWN = "unknown"
    """The provider does not say. Treated as not-free."""

    @property
    def is_free(self) -> bool:
        """Whether using this costs nothing on a recurring basis.

        `TRIAL` and `PROMOTIONAL` are excluded on purpose: both are free today and
        billed later, which is precisely the surprise this enum exists to prevent.
        """
        return self in (Availability.FREE, Availability.LOCAL)


@dataclass(frozen=True)
class Limits:
    """Published rate limits. Reference information, never treated as permanent.

    Zero means "not published", which is common and is not an error -- Gemini stopped
    publishing per-model free-tier numbers in its docs entirely, and they are now
    account-specific. Runtime health tracking learns the real limits from 429s; this is
    only what the vendor said, useful for pacing a benchmark and for telling a human why
    something stopped working.
    """

    requests_per_minute: int = 0
    requests_per_day: int = 0
    tokens_per_minute: int = 0
    tokens_per_day: int = 0
    #: Provider-specific note, e.g. Cloudflare's "10,000 Neurons/day across all models".
    note: str = ""

    def describe(self) -> str:
        parts = []
        if self.requests_per_minute:
            parts.append(f"{self.requests_per_minute}/min")
        if self.requests_per_day:
            parts.append(f"{self.requests_per_day}/day")
        if self.note:
            parts.append(self.note)
        return ", ".join(parts) or "not published"


@dataclass(frozen=True)
class ModelCard:
    """One model, as JARVIS understands it."""

    provider: str
    model: str
    capabilities: Capabilities
    availability: Availability = Availability.UNKNOWN
    limits: Limits = field(default_factory=Limits)
    #: Human label from the provider's catalogue. Display only -- never parsed for
    #: capabilities, because a name is marketing and metadata is fact.
    display_name: str = ""
    #: For OpenRouter, the underlying provider a request may be routed to. Recorded
    #: because "which company actually received this text" is a privacy question, and
    #: an aggregator makes it one you cannot answer from the model id alone.
    upstream: str = ""
    #: Where this card came from: "discovered" (live provider metadata) or "seed"
    #: (this repo's fallback list, used when discovery is unavailable).
    source: str = "seed"

    @property
    def key(self) -> str:
        """The stable identifier. ``provider:model``."""
        return f"{self.provider}:{self.model}"

    def eligible_for(self, requirements: Requirements) -> bool:
        return requirements.satisfied_by(self.capabilities)

    def describe(self) -> str:
        cost = self.availability.value
        return f"{self.key} [{cost}] {self.capabilities.describe()}"


class ModelRegistry:
    """Every model JARVIS knows about, from every provider.

    Cards are keyed by ``provider:model``, so a later discovery pass replaces an earlier
    seed entry in place rather than producing two cards that disagree.
    """

    def __init__(self, cards: list[ModelCard] | None = None) -> None:
        self._cards: dict[str, ModelCard] = {}
        for card in cards or []:
            self.add(card)

    def __len__(self) -> int:
        return len(self._cards)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._cards.values())

    def add(self, card: ModelCard) -> None:
        """Add or replace a card.

        Discovered metadata always wins over a seed entry, whichever arrives first: a
        static list in this repository is a guess about a catalogue that changes weekly,
        and live metadata is the catalogue itself.
        """
        existing = self._cards.get(card.key)
        if existing is not None and existing.source == "discovered" and card.source == "seed":
            return
        self._cards[card.key] = card

    def get(self, key: str) -> ModelCard | None:
        return self._cards.get(key)

    def cards(self) -> list[ModelCard]:
        """Every card, in a deterministic order.

        Sorted rather than insertion-ordered because the router's tie-break falls
        through to this order, and a selection that depended on dict insertion would be
        reproducible only by accident.
        """
        return sorted(self._cards.values(), key=lambda card: card.key)

    def providers(self) -> list[str]:
        return sorted({card.provider for card in self._cards.values()})

    def for_provider(self, provider: str) -> list[ModelCard]:
        return [card for card in self.cards() if card.provider == provider]

    def eligible(
        self,
        requirements: Requirements,
        *,
        providers: set[str] | None = None,
        free_only: bool = True,
    ) -> list[ModelCard]:
        """Every card that could do this job. Order is deterministic, not ranked.

        Ranking is the router's business and depends on measurements this class does not
        hold. What happens here is only the hard filter: capability, then provider
        enablement, then cost.
        """
        out = []
        for card in self.cards():
            if providers is not None and card.provider not in providers:
                continue
            if free_only and not card.availability.is_free:
                continue
            if not card.eligible_for(requirements):
                continue
            out.append(card)
        return out

    def explain_ineligible(self, requirements: Requirements) -> dict[str, tuple[str, ...]]:
        """Why each known model was rejected. For `jarvis models status` and for errors."""
        return {
            card.key: requirements.unmet_by(card.capabilities)
            for card in self.cards()
            if not card.eligible_for(requirements)
        }

    def with_upstream(self, key: str, upstream: str) -> None:
        card = self._cards.get(key)
        if card is not None:
            self._cards[key] = replace(card, upstream=upstream)


__all__ = ["Availability", "Limits", "ModelCard", "ModelRegistry"]

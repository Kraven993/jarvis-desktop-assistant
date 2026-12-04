"""Choosing the model. Infrastructure, not intelligence.

The user talks to JARVIS. JARVIS decides which brain answers. That decision is made here,
by code, from measurements -- never by a model, and never by the model that would benefit
from the answer.

The pipeline, in order, because the order is the design:

    classify (deterministic)
      -> require capabilities (hard filter, fails closed)
      -> enabled providers with credentials
      -> free-only, unless configured otherwise
      -> drop unhealthy / cooling-down models
      -> rank by benchmark score, then reliability, then latency
      -> attempt, and on failure fall through to the next *eligible* model

**The capability filter runs before ranking and again inside fallback.** That repetition
is the point. A fallback that skipped the filter would be a path by which a 429 on a
vision model quietly hands a screenshot to a text-only one -- the request would "succeed"
and the answer would be invented. Every candidate at every step has passed the same gate.

**No model chooses its successor.** There is no tool through which a model can name a
provider, and :meth:`ModelRouter.select` takes no argument that a model's output reaches.
A model may influence *classification* only through the content it was already going to
produce, and classification cannot lower a requirement -- requirements are derived from
facts about the request (are there images, are there tools) rather than from the label.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from jarvis.models.health import HealthTracker
from jarvis.models.registry import ModelCard, ModelRegistry
from jarvis.models.scores import ScoreBook
from jarvis.models.tasks import TaskKind, TaskProfile
from jarvis.providers.llm.openai_compat import ProviderRateLimited
from jarvis.providers.llm.protocol import (
    JsonCapableLLM,
    LLMProvider,
    LLMResponse,
    Message,
)
from jarvis.runtime.errors import JarvisError, ProviderError, ProviderUnavailable

log = logging.getLogger("jarvis.models.router")

#: Weights for the ranking score. Quality dominates; latency breaks ties among models
#: that are all good enough. Speed-preferring tasks flip the emphasis (see `_rank`).
_QUALITY_WEIGHT = 1.0
_RELIABILITY_WEIGHT = 0.35
_LATENCY_WEIGHT = 0.20

#: Score given to a model with no measurement for this family. Deliberately mid-range:
#: below a model measured good, above one measured bad, so an unmeasured model is tried
#: without displacing a proven one. A zero here would mean nothing new is ever tried.
_UNMEASURED_SCORE = 0.5

#: Latency past which a model stops being penalised any further -- everything above this
#: is simply "slow", and Ollama on this machine should not be ranked below a broken
#: remote model purely for being a local model on a laptop with no GPU.
_LATENCY_CEILING_S = 30.0


class NoEligibleModel(JarvisError):
    """No configured model can do this job. An honest answer, not a crash.

    Carries the reasons, because "JARVIS cannot do that right now" is only actionable
    when it says whether the problem is a missing key, a spent quota, or a capability
    nothing free provides.
    """


@dataclass
class Selection:
    """One routing decision, and why."""

    card: ModelCard
    profile: TaskProfile
    score: float
    reason: str
    #: Models that were eligible but ranked lower, in order. The fallback chain.
    alternatives: list[ModelCard] = field(default_factory=list)

    @property
    def key(self) -> str:
        return self.card.key

    def describe(self) -> str:
        chain = " -> ".join(card.key for card in self.alternatives[:3])
        line = f"{self.card.key} for {self.profile.kind.value} ({self.reason})"
        return f"{line}; fallback: {chain}" if chain else line


@dataclass
class Attempted:
    """What happened on one attempt. For the caller's telemetry, and for tests."""

    key: str
    ok: bool
    latency_s: float
    error: str = ""
    rate_limited: bool = False


class ModelRouter:
    """Picks a model, runs the request, and falls back within the capability gate.

    ``build_provider`` is injected: the router decides *which* model, and something else
    knows how to construct an adapter for it. That seam is what makes the whole class
    testable with fakes and no network, and it keeps credential handling out of here --
    the router never sees an API key.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        build_provider: Callable[[ModelCard], LLMProvider],
        *,
        scores: ScoreBook | None = None,
        health: HealthTracker | None = None,
        enabled_providers: list[str] | None = None,
        fallback_order: list[str] | None = None,
        free_only: bool = True,
        min_score: float = 0.35,
        max_attempts: int = 3,
        force_model: str = "",
    ) -> None:
        self._registry = registry
        self._build = build_provider
        self._scores = scores or ScoreBook()
        self._health = health or HealthTracker()
        self._enabled = set(enabled_providers) if enabled_providers else None
        self._order = list(fallback_order or [])
        self._free_only = free_only
        self._min_score = min_score
        self._max_attempts = max(1, max_attempts)
        self._force = force_model.strip()
        #: Every attempt from the most recent `complete`, for `jarvis models status`.
        self.last_attempts: list[Attempted] = []

    @property
    def health(self) -> HealthTracker:
        return self._health

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    # --- selection --------------------------------------------------------

    def candidates(self, profile: TaskProfile, now: float | None = None) -> list[ModelCard]:
        """Every model that could do this job, best first.

        The hard filter runs first and is not negotiable. Everything after it is
        preference.
        """
        now = time.time() if now is None else now
        eligible = self._registry.eligible(
            profile.requirements, providers=self._enabled, free_only=self._free_only
        )
        usable = [card for card in eligible if self._health.usable(card.key, now)]
        return self._rank(usable, profile)

    def select(self, profile: TaskProfile, now: float | None = None) -> Selection:
        """Choose a model for this task, or explain why none can be chosen."""
        now = time.time() if now is None else now

        if self._force:
            card = self._registry.get(self._force)
            if card is None:
                raise NoEligibleModel(
                    f"router.force_model is set to {self._force!r}, which is not a known model.",
                    remediation="Run `jarvis models list` to see the known models, or "
                    "clear router.force_model.",
                )
            # A developer override still passes the capability gate. Being able to pin a
            # model for debugging must not be a way to send a screenshot to a
            # text-only one -- that would make the override a hole in the filter.
            unmet = profile.requirements.unmet_by(card.capabilities)
            if unmet:
                raise NoEligibleModel(
                    f"router.force_model {self._force!r} cannot do this task: "
                    f"{'; '.join(unmet)}.",
                    remediation="Clear router.force_model to let JARVIS choose.",
                )
            return Selection(card, profile, 1.0, "pinned by router.force_model")

        ranked = self.candidates(profile, now)
        if not ranked:
            raise self._nothing_available(profile, now)

        best = ranked[0]
        return Selection(
            card=best,
            profile=profile,
            score=self._score_of(best, profile),
            reason=self._reason(best, profile),
            alternatives=ranked[1:],
        )

    def _rank(self, cards: list[ModelCard], profile: TaskProfile) -> list[ModelCard]:
        """Order eligible models by measured quality, reliability and speed.

        Deterministic: the final tie-break is the model key, so two models with
        identical measurements always resolve the same way. A router whose choice
        depended on dict ordering would be reproducible only by luck, and untestable.
        """

        def sort_key(card: ModelCard) -> tuple[float, str]:
            health = self._health.get(card.key)
            quality = self._score_of(card, profile)
            # Runtime latency first -- it is about this machine and this hour -- then the
            # benchmark's measurement, which is the only figure available in a fresh
            # process. Without the fallback every model looks equally fast at startup and
            # the tie falls through to alphabetical order: a 29-second model was being
            # chosen over a 3-second one at identical quality, which is the opposite of
            # what routing is for.
            latency = health.mean_latency_s or self._measured_latency(card, profile)
            # Normalised so that fast is 1.0 and anything past the ceiling is 0.0.
            speed = 1.0 - min(latency, _LATENCY_CEILING_S) / _LATENCY_CEILING_S
            if latency == 0.0:
                speed = 0.6  # untimed: assume unremarkable rather than fast or slow

            quality_weight = 0.5 if profile.prefers_speed else _QUALITY_WEIGHT
            latency_weight = 0.9 if profile.prefers_speed else _LATENCY_WEIGHT

            total = (
                quality * quality_weight
                + health.success_rate * _RELIABILITY_WEIGHT
                + speed * latency_weight
            )
            if profile.prefers_reasoning and card.capabilities.reasoning.ok:
                total += 0.15
            return (-total, card.key)

        return sorted(cards, key=sort_key)

    def _score_of(self, card: ModelCard, profile: TaskProfile) -> float:
        """This model's measured quality on this family, or a neutral default."""
        direct = self._scores.score_for(card.key, profile.kind)
        if direct is not None and direct.measured:
            # A partially covered family is partly evidence and partly unknown, so it is
            # pulled toward the neutral default in proportion to what was actually
            # answered. Without this a model that scored 1.00 on one of a family's two
            # scenarios outranks one that scored 1.00 on both -- equal numbers making
            # unequal claims.
            coverage = direct.successes / direct.runs if direct.runs else 1.0
            return direct.score * coverage + _UNMEASURED_SCORE * (1.0 - coverage)
        overall = self._scores.overall(card.key)
        # A general average is weak evidence for a specific family, so it is pulled
        # toward the neutral default rather than used outright.
        if overall is not None:
            return (overall + _UNMEASURED_SCORE) / 2
        return _UNMEASURED_SCORE

    def _measured_latency(self, card: ModelCard, profile: TaskProfile) -> float:
        """What the benchmark timed for this model on this family, else overall."""
        direct = self._scores.score_for(card.key, profile.kind)
        if direct is not None and direct.measured and direct.latency_s:
            return direct.latency_s
        timed = [s.latency_s for s in self._scores.all_for(card.key) if s.measured and s.latency_s]
        return sum(timed) / len(timed) if timed else 0.0

    def _reason(self, card: ModelCard, profile: TaskProfile) -> str:
        measured = self._scores.score_for(card.key, profile.kind)
        if measured is not None and measured.measured:
            return f"scored {measured.score:.2f} on {profile.kind.value}"
        if profile.prefers_speed:
            return "fastest eligible model"
        return "highest-ranked eligible model"

    def _nothing_available(self, profile: TaskProfile, now: float) -> NoEligibleModel:
        """Build the refusal, saying which of the three reasons applies."""
        all_cards = self._registry.cards()
        capable = self._registry.eligible(
            profile.requirements, providers=self._enabled, free_only=self._free_only
        )
        if not all_cards:
            return NoEligibleModel(
                "no models are configured.",
                remediation="Set GEMINI_API_KEY (or GROQ_API_KEY / OPENROUTER_API_KEY / "
                "CLOUDFLARE_API_TOKEN) in .env, then run `jarvis models refresh`.",
            )
        if not capable:
            unmet = self._registry.explain_ineligible(profile.requirements)
            sample = "; ".join(
                f"{key}: {', '.join(reasons)}" for key, reasons in list(unmet.items())[:3]
            )
            return NoEligibleModel(
                f"no available model can handle this task ({profile.requirements.describe()}). "
                f"{sample}",
                remediation="This needs a model with those capabilities; check "
                "`jarvis models status`.",
            )
        # Capable models exist but every one is resting.
        waits = [
            f"{card.key} ({self._health.reason_unusable(card.key, now)})" for card in capable[:3]
        ]
        return NoEligibleModel(
            "every model that could do this is rate limited or unhealthy right now: "
            + "; ".join(waits),
            remediation="Wait for a cooldown to expire, or configure another provider.",
        )

    # --- execution --------------------------------------------------------

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        profile: TaskProfile | None = None,
        hint: TaskKind | None = None,
        structured: bool = False,
    ) -> tuple[LLMResponse, ModelCard]:
        """Run one request on the best eligible model, falling back on failure.

        Returns the response and the card that produced it, so the caller can record
        which model answered without the router having to narrate it to the user.

        Fallback re-checks eligibility at every step. A model that is skipped for being
        rate limited is skipped; a model that cannot meet the requirements was never a
        candidate. There is no path here that relaxes a requirement to find something
        that will answer.
        """
        from jarvis.models.tasks import classify

        profile = profile or classify(messages, tools, structured=structured, hint=hint)
        self.last_attempts = []

        selection = self.select(profile)
        chain = [selection.card, *selection.alternatives][: self._max_attempts]
        last_error: Exception | None = None

        for card in chain:
            # Re-checked rather than trusted from selection time: an earlier attempt in
            # this very loop may have just rate-limited this model.
            if not self._health.usable(card.key):
                continue
            # The requirement gate, again. Costs a dictionary comparison and closes the
            # only path by which fallback could downgrade a capability.
            if not card.eligible_for(profile.requirements):  # pragma: no cover - belt and braces
                log.error("router tried to fall back to an ineligible model %s", card.key)
                continue

            started = time.monotonic()
            try:
                provider = self._build(card)
            except (ProviderUnavailable, JarvisError) as exc:
                self._health.record_unavailable(card.key, str(exc))
                self.last_attempts.append(
                    Attempted(card.key, False, 0.0, error=type(exc).__name__)
                )
                last_error = exc
                continue

            try:
                # Ask the provider itself for JSON when the task *requires* structured
                # output and this adapter understands the request (Phase 10A).
                #
                # Read from the profile rather than from the `structured` argument, so
                # there is one answer to "does this call need JSON" rather than two: a
                # caller that says so with `hint=TaskKind.STRUCTURED` has already had it
                # resolved into the requirement, and gating on the raw flag would ask
                # natively on some structured calls and not others.
                #
                # Opt-in by class flag rather than by signature sniffing: no adapter
                # accepts unknown keyword arguments, so passing one blindly to a scripted
                # double or a future adapter would be a TypeError mid-turn.
                #
                # It changes how the answer is *asked for*, never how it is judged: the
                # response meets the same parser and the same deterministic validator,
                # because a provider claiming its output is JSON is a statement about
                # formatting and not about content.
                if profile.requirements.structured_output and getattr(
                    provider, "supports_json_mode", False
                ):
                    json_provider = cast(JsonCapableLLM, provider)
                    response = await json_provider.complete(messages, tools, json_mode=True)
                else:
                    response = await provider.complete(messages, tools)
            except ProviderRateLimited as exc:
                elapsed = time.monotonic() - started
                self._health.record_rate_limit(
                    card.key,
                    retry_after_s=exc.retry_after_s,
                    quota_headers=getattr(provider, "last_rate_limit", None),
                )
                self.last_attempts.append(
                    Attempted(card.key, False, elapsed, error="rate limited", rate_limited=True)
                )
                last_error = exc
                continue
            except ProviderUnavailable as exc:
                self._health.record_unavailable(card.key, str(exc))
                self.last_attempts.append(
                    Attempted(card.key, False, time.monotonic() - started, error=str(exc)[:80])
                )
                last_error = exc
                continue
            except ProviderError as exc:
                elapsed = time.monotonic() - started
                kind = "timeout" if "timed out" in str(exc).lower() else "error"
                self._health.record_failure(card.key, str(exc), kind=kind)
                self.last_attempts.append(
                    Attempted(card.key, False, elapsed, error=str(exc)[:80])
                )
                last_error = exc
                continue

            elapsed = time.monotonic() - started
            self._health.record_success(
                card.key, elapsed, getattr(provider, "last_rate_limit", None)
            )
            self.last_attempts.append(Attempted(card.key, True, elapsed))
            if card.key != selection.key:
                log.info("routed to %s after %s was unavailable", card.key, selection.key)
            return response, card

        raise NoEligibleModel(
            f"tried {len(self.last_attempts)} model(s) and none could answer: "
            + "; ".join(f"{a.key} ({a.error})" for a in self.last_attempts),
            remediation="Check `jarvis models status`. If everything is rate limited, "
            "wait for a cooldown, or enable another provider.",
        ) from last_error


__all__ = ["Attempted", "ModelRouter", "NoEligibleModel", "Selection"]

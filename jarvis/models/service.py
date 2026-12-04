"""Assembling the router, and the one adapter the rest of JARVIS talks to.

Two things live here.

:func:`build_model_router` wires registry, discovery, scores and health into a working
:class:`~jarvis.models.router.ModelRouter`.

:class:`RoutedLLM` wraps that router in the :class:`~jarvis.providers.llm.protocol.
LLMProvider` shape, so the agent loop, the vision service and everything else that
already takes a provider get routing without knowing routing exists. That is the whole
integration: nothing above this line learns a new interface, and JARVIS's memory,
context and session identity are untouched -- they never belonged to a provider.
"""

from __future__ import annotations

import logging
from typing import Any

from jarvis.config.settings import Settings
from jarvis.models.catalog import apply_documented_facts, build_registry
from jarvis.models.discovery import DiscoveryResult, discover
from jarvis.models.health import HealthTracker
from jarvis.models.providers import provider_builder
from jarvis.models.registry import ModelCard, ModelRegistry
from jarvis.models.router import ModelRouter
from jarvis.models.scores import ScoreBook
from jarvis.models.tasks import TaskKind
from jarvis.providers.llm.protocol import LLMResponse, Message

log = logging.getLogger("jarvis.models.service")


def scores_path(settings: Settings) -> Any:
    """Where benchmark results live. Beside the database, not in the repo."""
    configured = settings.benchmark.results_file
    if configured is not None:
        return (
            configured
            if configured.is_absolute()
            else settings.paths.home / configured
        )
    return settings.paths.home / "benchmarks.json"


def build_model_router(
    settings: Settings,
    *,
    discovered: list[ModelCard] | None = None,
    registry: ModelRegistry | None = None,
) -> ModelRouter:
    """Build a router from settings, the seed catalogue and any discovered models.

    Discovery is *not* performed here. It is a network call, and a router that reached
    out to four providers during startup would make `jarvis chat` wait on somebody
    else's API before printing a prompt. `jarvis models refresh` does discovery; this
    reads whatever it cached.
    """
    registry = registry or build_registry(discovered)

    enabled = [
        provider
        for provider in settings.router.providers
        if settings.provider_configured(provider)
    ]
    skipped = [p for p in settings.router.providers if p not in enabled]
    if skipped:
        log.debug("providers without credentials, skipped: %s", ", ".join(skipped))

    return ModelRouter(
        registry=registry,
        build_provider=provider_builder(settings),
        scores=ScoreBook.load(scores_path(settings)),
        health=HealthTracker(
            unhealthy_after=settings.router.unhealthy_after,
            cooldown_s=settings.router.cooldown_s,
        ),
        enabled_providers=enabled,
        fallback_order=settings.router.fallback_order,
        free_only=settings.router.free_only,
        min_score=settings.router.min_benchmark_score,
        max_attempts=settings.router.max_attempts,
        force_model=settings.router.force_model,
    )


async def refresh_catalogue(settings: Settings, *, force: bool = False) -> list[DiscoveryResult]:
    """Ask every configured provider what it offers. Returns one result per provider."""
    results: list[DiscoveryResult] = []
    cache_dir = settings.paths.home / "cache"
    for provider in settings.router.providers:
        if provider in ("gemini", "ollama"):
            # Neither is discovered: Gemini's catalogue is not used here (the seed names
            # the two models this project runs), and Ollama's models are whatever the
            # user has pulled locally.
            continue
        credentials = settings.provider_credentials(provider)
        results.append(
            await discover(provider, credentials, cache_dir=cache_dir, force=force)
        )
    return results


def registry_from_discovery(results: list[DiscoveryResult]) -> ModelRegistry:
    """Merge discovery results onto the seed catalogue."""
    cards: list[ModelCard] = []
    for result in results:
        cards.extend(apply_documented_facts(card) for card in result.cards)
    return build_registry(cards)


class RoutedLLM:
    """An :class:`LLMProvider` that picks a different model per request.

    Declares the *union* of its models' capabilities, because that is what it can
    actually do: given a request with images it routes to a model that can see, and the
    per-request capability filter -- not this flag -- is what guarantees that. The flag
    exists so callers that ask "can you see?" before sending a picture get a useful
    answer.
    """

    name = "router"

    def __init__(self, router: ModelRouter, *, default_model: str = "auto") -> None:
        self._router = router
        self.model = default_model
        #: The card that answered most recently. Read by `jarvis models status` and by
        #: the benchmark; never spoken to the user unless they asked.
        self.last_card: ModelCard | None = None
        # Plain attributes rather than properties: the registry does not change over a
        # router's life, and `LLMProvider` declares these as settable variables.
        cards = router.registry.cards()
        self.supports_tools = any(c.capabilities.tool_calling.ok for c in cards)
        self.supports_vision = any(c.capabilities.vision.ok for c in cards)

    @property
    def router(self) -> ModelRouter:
        return self._router

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        response, card = await self._router.complete(messages, tools)
        self.last_card = card
        self.model = card.key
        return response

    async def complete_as(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        hint: TaskKind | None = None,
        structured: bool = False,
    ) -> LLMResponse:
        """Complete with a caller-supplied task hint.

        The hint steers *ranking*. It cannot lower a requirement: requirements are
        derived from facts about the request, so hinting "casual" at a message carrying
        an image still demands a model that can see.
        """
        response, card = await self._router.complete(
            messages, tools, hint=hint, structured=structured
        )
        self.last_card = card
        self.model = card.key
        return response


__all__ = [
    "RoutedLLM",
    "build_model_router",
    "refresh_catalogue",
    "registry_from_discovery",
    "scores_path",
]

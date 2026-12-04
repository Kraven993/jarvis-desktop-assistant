"""Turning a model card into a working adapter.

The router decides *which* model; this knows how to build one. Keeping them apart is what
lets the router be tested with a fake builder and no credentials, and it means the router
never handles an API key.

Three of the five providers -- Groq, OpenRouter, Cloudflare -- speak OpenAI's
chat-completions API, so they are three :class:`Endpoint` configurations of one adapter
rather than three adapters. Gemini and Ollama keep the adapters they have had since
Phase 1; both predate this and both work.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from jarvis.config.settings import ProviderSettings, Settings
from jarvis.models.registry import ModelCard
from jarvis.providers.llm.openai_compat import Endpoint, OpenAICompatibleLLM
from jarvis.providers.llm.protocol import LLMProvider
from jarvis.runtime.errors import ProviderUnavailable

log = logging.getLogger("jarvis.models.providers")

#: Default API bases, overridable per provider in settings.
DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

#: OpenRouter asks callers to identify themselves for its public leaderboards. Sending a
#: project name and a URL is the documented convention; nothing user-specific goes in it.
_OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://github.com/kathiravan/jarvis",
    "X-Title": "JARVIS",
}


def build_provider_for(card: ModelCard, settings: Settings) -> LLMProvider:
    """Construct an adapter for one model card.

    Raises :class:`ProviderUnavailable` when the provider is not configured, which the
    router records as unavailable and routes around -- a missing key is a reason to use
    something else, not a reason to fail a turn.
    """
    provider = card.provider
    credentials = settings.provider_credentials(provider)
    if not credentials:
        raise ProviderUnavailable(
            f"{provider} is not configured.",
            remediation=_how_to_configure(provider),
        )

    if provider == "gemini":
        from jarvis.providers.llm.gemini import GeminiLLM

        return GeminiLLM(
            api_key=credentials["api_key"],
            model=card.model,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_s=settings.llm.request_timeout_s,
        )

    if provider == "ollama":
        from jarvis.providers.llm.ollama import OllamaLLM

        return OllamaLLM(
            model=card.model,
            host=credentials["host"],
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_s=settings.llm.request_timeout_s,
        )

    if provider in ("groq", "openrouter", "cloudflare"):
        return OpenAICompatibleLLM(
            endpoint=_endpoint_for(provider, credentials, settings),
            model=card.model,
            temperature=settings.llm.temperature,
            max_output_tokens=_output_cap(card, settings),
            timeout_s=_timeout_for(provider, settings),
            # Declared from the card's metadata rather than from the provider: whether
            # images can be sent is a property of the model, and Groq and OpenRouter
            # each host both kinds.
            supports_vision=card.capabilities.vision.ok,
        )

    raise ProviderUnavailable(f"no adapter for provider {provider!r}.")


def _endpoint_for(
    provider: str, credentials: dict[str, str], settings: Settings
) -> Endpoint:
    config = _provider_settings(provider, settings)

    if provider == "cloudflare":
        # Workers AI's OpenAI-compatible route is under the account, so the account id
        # is part of the URL rather than a header.
        account = credentials["account_id"]
        base = config.base_url or (
            f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"
        )
        return Endpoint(
            name="cloudflare",
            base_url=base,
            api_key=credentials["api_token"],
            # Workers AI does not document response_format on its compatible endpoint,
            # and a provider that ignores it silently is worse than one that never got
            # it -- the router can require structured output elsewhere instead.
            supports_response_format=False,
        )

    return Endpoint(
        name=provider,
        base_url=config.base_url or DEFAULT_BASE_URLS[provider],
        api_key=credentials["api_key"],
        extra_headers=dict(_OPENROUTER_HEADERS) if provider == "openrouter" else {},
    )


def _provider_settings(provider: str, settings: Settings) -> ProviderSettings:
    return getattr(settings.router, provider, ProviderSettings())


def _timeout_for(provider: str, settings: Settings) -> float:
    config = _provider_settings(provider, settings)
    return config.timeout_s or settings.llm.request_timeout_s


def _output_cap(card: ModelCard, settings: Settings) -> int:
    """Never ask for more output than the model will give.

    A `max_tokens` above the model's ceiling is a 400 on some providers and a silent
    clamp on others; asking for the smaller of the two is correct either way.
    """
    configured = settings.llm.max_output_tokens
    ceiling = card.capabilities.max_output_tokens
    return min(configured, ceiling) if ceiling else configured


def _how_to_configure(provider: str) -> str:
    return {
        "gemini": "Set GEMINI_API_KEY in .env (https://aistudio.google.com/apikey).",
        "groq": "Set GROQ_API_KEY in .env (https://console.groq.com/keys).",
        "openrouter": "Set OPENROUTER_API_KEY in .env (https://openrouter.ai/keys).",
        "cloudflare": (
            "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in .env "
            "(dash.cloudflare.com -> AI -> Workers AI)."
        ),
        "ollama": "Install Ollama from https://ollama.com and start it.",
    }.get(provider, f"Configure the {provider} provider.")


def provider_builder(settings: Settings) -> Callable[[ModelCard], LLMProvider]:
    """The callable the router takes. Closes over settings so the router sees no keys."""

    def build(card: ModelCard) -> LLMProvider:
        return build_provider_for(card, settings)

    return build


__all__ = ["DEFAULT_BASE_URLS", "build_provider_for", "provider_builder"]

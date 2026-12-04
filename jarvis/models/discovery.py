"""Asking each provider what it actually offers today.

Model catalogues change weekly. A list of model ids compiled into this repository is a
guess about the state of somebody else's product, and it goes stale silently -- the
symptom is a 404 mid-turn, months after the commit that caused it. So the registry is
populated by *asking*, and the static seed in :mod:`jarvis.models.catalog` exists only
for the case where asking is impossible.

**Capabilities come from metadata, not from names.** OpenRouter publishes
``architecture.input_modalities`` and ``supported_parameters`` per model, which is a
direct statement about vision and tool calling. Groq and Cloudflare publish less, so
those adapters read what exists and record :attr:`Support.UNKNOWN` for the rest --
which fails closed at the router, and which the benchmark can turn into certainty.

**Free status is derived from published pricing, never assumed.** A model appearing in a
catalogue says nothing about who pays for it. OpenRouter gives per-token prices, so zero
is provable. Groq publishes a free-tier list separately from its catalogue, so a
discovered Groq model is only marked free when the provider's own free-tier list names
it. Anything else is ``UNKNOWN``, and the router treats unknown as not-free.

Results are cached to disk, because a catalogue does not change between two runs of the
same benchmark and re-fetching it is a request spent on nothing.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from jarvis.models.capabilities import Capabilities, Modality, Support
from jarvis.models.registry import Availability, Limits, ModelCard

log = logging.getLogger("jarvis.models.discovery")

#: How long a cached catalogue is trusted. Long enough that a benchmark run and the
#: session after it reuse one fetch; short enough that a model retired this week is
#: noticed this week.
CACHE_TTL_S = 24 * 3600

#: Bound on how many models one provider may contribute. A catalogue of several hundred
#: (OpenRouter has ~430) is fine to read and pointless to hold in full: the router only
#: ever considers free, capable chat models.
MAX_MODELS_PER_PROVIDER = 60

#: Groq's published free-tier text models, from console.groq.com/docs/rate-limits
#: (read 2026-09-08). Groq's catalogue endpoint does not say which tier a model is on,
#: so this is the only evidence available for the "free" claim -- and being a claim
#: about someone else's pricing, it is a *filter* on discovery rather than a model list:
#: a model here that Groq has retired simply never appears.
GROQ_FREE_TIER_MODELS = frozenset(
    {
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-safeguard-20b",
        "qwen/qwen3.6-27b",
        "qwen/qwen3.8-27b",
        "groq/compound",
        "groq/compound-mini",
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
    }
)

#: Groq's documented free-tier limits for text models (same source). Reference only:
#: the health tracker learns the real numbers from response headers.
GROQ_TEXT_LIMITS = Limits(
    requests_per_minute=30,
    requests_per_day=1000,
    tokens_per_minute=8000,
    tokens_per_day=200_000,
)

#: OpenRouter's free-model limits, from openrouter.ai/docs/api-reference/limits
#: (read 2026-09-08): 20/min, and 50/day rising to 1000/day after $10 of lifetime
#: credit purchases. The lower number is assumed, because assuming the higher one
#: produces a router that plans around a quota this account may not have.
OPENROUTER_FREE_LIMITS = Limits(
    requests_per_minute=20,
    requests_per_day=50,
    note="1000/day after $10 lifetime credit",
)

#: Cloudflare's Workers AI free allocation, from
#: developers.cloudflare.com/workers-ai/platform/pricing (read 2026-09-08). Neurons are
#: a compound unit across all models rather than a request count, so there is no
#: per-model RPM to record -- which is exactly why this is a note.
CLOUDFLARE_FREE_LIMITS = Limits(note="10,000 Neurons/day shared across all models")


@dataclass
class DiscoveryResult:
    provider: str
    cards: list[ModelCard]
    error: str = ""
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        return not self.error


async def discover(
    provider: str,
    credentials: dict[str, str],
    *,
    cache_dir: Path | None = None,
    timeout_s: float = 30.0,
    force: bool = False,
) -> DiscoveryResult:
    """Ask one provider for its catalogue, using a cached answer when one is fresh."""
    if not credentials and provider != "openrouter":
        # OpenRouter's catalogue is public; the others need a key even to list.
        return DiscoveryResult(provider, [], error="not configured")

    cached = _read_cache(provider, cache_dir) if not force else None
    if cached is not None:
        return DiscoveryResult(provider, _parse(provider, cached), from_cache=True)

    try:
        raw = await _fetch(provider, credentials, timeout_s)
    except Exception as exc:
        # Never fatal. A provider whose catalogue cannot be read is a provider the
        # router does without, not a reason for JARVIS to fail to start.
        log.warning("could not read the %s catalogue: %s", provider, type(exc).__name__)
        stale = _read_cache(provider, cache_dir, ignore_age=True)
        if stale is not None:
            return DiscoveryResult(provider, _parse(provider, stale), from_cache=True)
        return DiscoveryResult(provider, [], error=f"{type(exc).__name__}")

    _write_cache(provider, raw, cache_dir)
    return DiscoveryResult(provider, _parse(provider, raw))


async def _fetch(provider: str, credentials: dict[str, str], timeout_s: float) -> Any:
    if provider == "groq":
        return await _get_json(
            "https://api.groq.com/openai/v1/models",
            {"Authorization": f"Bearer {credentials['api_key']}"},
            timeout_s,
        )
    if provider == "openrouter":
        # Public. No key is sent, so listing works before the user has configured one.
        return await _get_json("https://openrouter.ai/api/v1/models", {}, timeout_s)
    if provider == "cloudflare":
        account = credentials["account_id"]
        return await _get_json(
            f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/models/search"
            "?task=Text%20Generation&per_page=100",
            {"Authorization": f"Bearer {credentials['api_token']}"},
            timeout_s,
        )
    raise ValueError(f"no discovery for provider {provider!r}")


async def _get_json(url: str, headers: dict[str, str], timeout_s: float) -> Any:
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
        return response.json()


def _parse(provider: str, raw: Any) -> list[ModelCard]:
    if provider == "groq":
        return _parse_groq(raw)
    if provider == "openrouter":
        return _parse_openrouter(raw)
    if provider == "cloudflare":
        return _parse_cloudflare(raw)
    return []


def _parse_groq(raw: Any) -> list[ModelCard]:
    """Groq's OpenAI-style catalogue.

    Groq publishes `context_window` and `max_completion_tokens` but nothing about tools
    or vision, so both are UNKNOWN here and the seed catalogue supplies what the docs
    state. Only models on the published free-tier list are admitted.
    """
    cards: list[ModelCard] = []
    entries = ((raw or {}).get("data") or []) if isinstance(raw, dict) else []
    for entry in entries[: MAX_MODELS_PER_PROVIDER * 4]:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "")
        if not model_id or entry.get("active") is False:
            continue
        if model_id not in GROQ_FREE_TIER_MODELS:
            continue
        # Whisper and Orpheus are on the free tier and are not chat models.
        if any(word in model_id for word in ("whisper", "orpheus", "prompt-guard")):
            continue
        cards.append(
            ModelCard(
                provider="groq",
                model=model_id,
                display_name=model_id,
                capabilities=Capabilities(
                    text=Support.YES,
                    tool_calling=Support.UNKNOWN,
                    vision=Support.UNKNOWN,
                    structured_output=Support.UNKNOWN,
                    context_length=int(entry.get("context_window") or 0),
                    max_output_tokens=int(entry.get("max_completion_tokens") or 0),
                ),
                availability=Availability.FREE,
                limits=GROQ_TEXT_LIMITS,
                source="discovered",
            )
        )
    return cards[:MAX_MODELS_PER_PROVIDER]


def _parse_openrouter(raw: Any) -> list[ModelCard]:
    """OpenRouter's catalogue, which is the richest metadata of the three.

    Everything here is read from published fields: `pricing` decides free,
    `architecture.input_modalities` decides vision, `supported_parameters` decides tools
    and structured output. Nothing is inferred from the model id.
    """
    cards: list[ModelCard] = []
    entries = ((raw or {}).get("data") or []) if isinstance(raw, dict) else []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "")
        if not model_id:
            continue
        pricing = entry.get("pricing") or {}
        if not _priced_at_zero(pricing):
            continue

        architecture = entry.get("architecture") or {}
        inputs = {str(m).lower() for m in architecture.get("input_modalities") or ["text"]}
        outputs = {str(m).lower() for m in architecture.get("output_modalities") or ["text"]}
        if "text" not in outputs:
            # An image or audio generator. It is free and it cannot hold a conversation.
            continue

        parameters = {str(p) for p in entry.get("supported_parameters") or []}
        top = entry.get("top_provider") or {}

        cards.append(
            ModelCard(
                provider="openrouter",
                model=model_id,
                display_name=str(entry.get("name") or model_id),
                capabilities=Capabilities(
                    text=Support.YES,
                    vision=Support.of("image" in inputs),
                    tool_calling=Support.of("tools" in parameters),
                    structured_output=Support.of(
                        "structured_outputs" in parameters or "response_format" in parameters
                    ),
                    reasoning=Support.of(
                        bool(entry.get("reasoning")) or "reasoning" in parameters
                    ),
                    streaming=Support.YES,
                    context_length=int(entry.get("context_length") or 0),
                    max_output_tokens=int(top.get("max_completion_tokens") or 0),
                    input_modalities=frozenset(
                        Modality(m) for m in inputs if m in set(Modality)
                    )
                    or frozenset({Modality.TEXT}),
                    output_modalities=frozenset(
                        Modality(m) for m in outputs if m in set(Modality)
                    )
                    or frozenset({Modality.TEXT}),
                ),
                # Zero-priced and explicitly a free variant. A model that is zero-priced
                # *without* the marker is usually a preview being given away for now,
                # which is promotional rather than a standing free tier.
                availability=(
                    Availability.FREE
                    if model_id.endswith(":free")
                    else Availability.PROMOTIONAL
                ),
                limits=OPENROUTER_FREE_LIMITS,
                source="discovered",
            )
        )
    cards.sort(key=lambda card: -(card.capabilities.context_length or 0))
    return cards[:MAX_MODELS_PER_PROVIDER]


def _parse_cloudflare(raw: Any) -> list[ModelCard]:
    """Cloudflare's model search, which tags capabilities in a properties list."""
    cards: list[ModelCard] = []
    result = ((raw or {}).get("result") or []) if isinstance(raw, dict) else []
    for entry in result[: MAX_MODELS_PER_PROVIDER * 2]:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "")
        if not name:
            continue
        task = ((entry.get("task") or {}).get("name") or "").lower()
        if task and "text generation" not in task:
            continue

        properties = {
            str(p.get("property_id")): str(p.get("value"))
            for p in entry.get("properties") or []
            if isinstance(p, dict)
        }
        context = _first_int(
            properties.get("context_window"), properties.get("max_input_tokens")
        )

        # Cloudflare's catalogue is not a free-tier list. `require_workers_paid` marks
        # models the Free plan cannot call at all -- they answer 403 "not available on
        # the Workers Free plan". Reading it is the difference between a registry that
        # says what is *free* and one that only says what *exists*; without it the router
        # spends attempts on models this account can never use.
        paid_only = _flag(properties.get("require_workers_paid")) is True

        cards.append(
            ModelCard(
                provider="cloudflare",
                model=name,
                display_name=str(entry.get("description") or name)[:80],
                capabilities=Capabilities(
                    text=Support.YES,
                    tool_calling=Support.of(
                        _flag(properties.get("function_calling"))
                        if "function_calling" in properties
                        else None
                    ),
                    # Published as `vision`, alongside `reasoning`. Both are read rather
                    # than guessed from a model name -- an earlier version looked for
                    # `multimodal`, which Cloudflare does not publish, so every vision
                    # model here read as UNKNOWN and failed the capability gate closed.
                    vision=Support.of(
                        _flag(properties.get("vision")) if "vision" in properties else None
                    ),
                    reasoning=Support.of(
                        _flag(properties.get("reasoning"))
                        if "reasoning" in properties
                        else None
                    ),
                    structured_output=Support.UNKNOWN,
                    context_length=context,
                    max_output_tokens=_first_int(properties.get("max_output_tokens")),
                ),
                availability=Availability.PAID if paid_only else Availability.FREE,
                limits=CLOUDFLARE_FREE_LIMITS,
                source="discovered",
            )
        )
    return cards[:MAX_MODELS_PER_PROVIDER]


def _priced_at_zero(pricing: dict[str, Any]) -> bool:
    """Whether both prompt and completion cost nothing.

    Defensive about the shape: prices arrive as strings, and a missing key must read as
    "not free" rather than as zero.
    """
    for key in ("prompt", "completion"):
        raw = pricing.get(key)
        if raw is None:
            return False
        try:
            if float(raw) != 0.0:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _flag(value: str | None) -> bool | None:
    if value is None:
        return None
    return str(value).strip().lower() in {"true", "1", "yes"}


def _first_int(*values: str | None) -> int:
    for value in values:
        if value is None:
            continue
        try:
            return int(float(value))
        except (TypeError, ValueError):
            continue
    return 0


# --- cache ------------------------------------------------------------------


def _cache_path(provider: str, cache_dir: Path | None) -> Path | None:
    if cache_dir is None:
        return None
    return cache_dir / f"models-{provider}.json"


def _read_cache(provider: str, cache_dir: Path | None, *, ignore_age: bool = False) -> Any:
    path = _cache_path(provider, cache_dir)
    if path is None or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    fetched = float(payload.get("fetched_at") or 0)
    if not ignore_age and time.time() - fetched > CACHE_TTL_S:
        return None
    return payload.get("body")


def _write_cache(provider: str, body: Any, cache_dir: Path | None) -> None:
    path = _cache_path(provider, cache_dir)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"fetched_at": time.time(), "body": body}), encoding="utf-8"
        )
    except OSError as exc:  # pragma: no cover - a cache that cannot be written is fine
        log.debug("could not cache the %s catalogue: %s", provider, exc)


__all__ = [
    "CACHE_TTL_S",
    "CLOUDFLARE_FREE_LIMITS",
    "GROQ_FREE_TIER_MODELS",
    "GROQ_TEXT_LIMITS",
    "OPENROUTER_FREE_LIMITS",
    "DiscoveryResult",
    "discover",
]

"""The fallback catalogue, and the documented facts discovery cannot supply.

Two jobs, both narrow.

**A seed for when asking is impossible.** No network, no credential, a provider having a
bad morning -- the router still needs to know something exists. These cards are marked
``source="seed"`` and are replaced the moment live metadata arrives.

**Capability facts a provider's API does not publish.** Groq's catalogue endpoint gives a
context window and nothing about tools or vision; Gemini has no catalogue endpoint in use
here at all. Both *document* those capabilities, so the facts are recorded here with the
date they were read, and they are merged onto discovered cards rather than replacing them.

Every claim below is dated. That is not decoration: the point of Phase 6A is that model
availability changes, and a fact with a date on it can be recognised as stale, whereas a
bare constant looks equally true forever.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from jarvis.models.capabilities import Capabilities, Modality, Support
from jarvis.models.discovery import (
    CLOUDFLARE_FREE_LIMITS,
    GROQ_TEXT_LIMITS,
    OPENROUTER_FREE_LIMITS,
)
from jarvis.models.registry import Availability, Limits, ModelCard, ModelRegistry

#: When the documented facts below were last checked against provider documentation.
FACTS_READ_ON = "2026-09-08"

#: Capability overrides, keyed by ``provider:model``, from provider documentation.
#: Applied *on top of* discovered metadata, filling only what discovery left UNKNOWN --
#: so a provider that starts publishing real metadata immediately overrides this file.
DOCUMENTED_CAPABILITIES: dict[str, dict[str, Support]] = {
    # console.groq.com/docs/models, read 2026-09-08: the GPT-OSS models are documented
    # for tool use and structured output; none of Groq's free text models take images.
    "groq:openai/gpt-oss-120b": {
        "tool_calling": Support.YES,
        "structured_output": Support.YES,
        "reasoning": Support.YES,
        "vision": Support.NO,
    },
    "groq:openai/gpt-oss-20b": {
        "tool_calling": Support.YES,
        "structured_output": Support.YES,
        "reasoning": Support.YES,
        "vision": Support.NO,
    },
    "groq:llama-3.3-70b-versatile": {
        "tool_calling": Support.YES,
        "structured_output": Support.YES,
        "vision": Support.NO,
    },
    "groq:llama-3.1-8b-instant": {
        "tool_calling": Support.YES,
        "structured_output": Support.YES,
        "vision": Support.NO,
    },
    "groq:qwen/qwen3.8-27b": {
        "tool_calling": Support.YES,
        "reasoning": Support.YES,
    },
    "groq:qwen/qwen3.6-27b": {
        "tool_calling": Support.YES,
        "reasoning": Support.YES,
    },
}


def seed_cards() -> list[ModelCard]:
    """The minimum viable catalogue, used when discovery cannot run."""
    return [
        # --- gemini ---------------------------------------------------------
        # Already in production here since Phase 1, vision-verified in Phase 5.
        # Free-tier numbers are deliberately absent: Google stopped publishing
        # per-model free limits in its docs (they are account-specific and shown only
        # in AI Studio), and the 5 requests/minute this account actually hit during the
        # Phase 5 smoke test is an observation, not a documented constant. The health
        # tracker learns the real ceiling from 429s.
        ModelCard(
            provider="gemini",
            model="gemini-flash-latest",
            display_name="Gemini Flash (latest)",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.YES,
                tool_calling=Support.YES,
                structured_output=Support.YES,
                reasoning=Support.YES,
                streaming=Support.YES,
                context_length=1_048_576,
                max_output_tokens=65_536,
                input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
            ),
            availability=Availability.FREE,
            limits=Limits(note="free-tier limits are account-specific; see AI Studio"),
        ),
        ModelCard(
            provider="gemini",
            model="gemini-flash-lite-latest",
            display_name="Gemini Flash Lite (latest)",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.YES,
                tool_calling=Support.YES,
                structured_output=Support.YES,
                streaming=Support.YES,
                context_length=1_048_576,
                max_output_tokens=65_536,
                input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
            ),
            availability=Availability.FREE,
            limits=Limits(note="free-tier limits are account-specific; see AI Studio"),
        ),
        # --- groq -----------------------------------------------------------
        ModelCard(
            provider="groq",
            model="openai/gpt-oss-120b",
            display_name="GPT-OSS 120B",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.NO,
                tool_calling=Support.YES,
                structured_output=Support.YES,
                reasoning=Support.YES,
                streaming=Support.YES,
                context_length=131_072,
                max_output_tokens=65_536,
            ),
            availability=Availability.FREE,
            limits=GROQ_TEXT_LIMITS,
        ),
        ModelCard(
            provider="groq",
            model="openai/gpt-oss-20b",
            display_name="GPT-OSS 20B",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.NO,
                tool_calling=Support.YES,
                structured_output=Support.YES,
                reasoning=Support.YES,
                streaming=Support.YES,
                context_length=131_072,
                max_output_tokens=65_536,
            ),
            availability=Availability.FREE,
            limits=GROQ_TEXT_LIMITS,
        ),
        # --- openrouter -----------------------------------------------------
        # One seed only. OpenRouter's free catalogue turns over faster than any list in
        # a repository can track, and its `/models` endpoint is public -- so discovery
        # is the normal path and this exists only for the offline case.
        ModelCard(
            provider="openrouter",
            model="openrouter/free",
            display_name="OpenRouter auto (free)",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.YES,
                tool_calling=Support.YES,
                structured_output=Support.YES,
                streaming=Support.YES,
                context_length=200_000,
                input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
            ),
            availability=Availability.FREE,
            limits=OPENROUTER_FREE_LIMITS,
        ),
        # --- cloudflare -----------------------------------------------------
        ModelCard(
            provider="cloudflare",
            model="@cf/openai/gpt-oss-120b",
            display_name="GPT-OSS 120B (Workers AI)",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.NO,
                tool_calling=Support.YES,
                structured_output=Support.UNKNOWN,
                streaming=Support.YES,
                context_length=131_072,
            ),
            availability=Availability.FREE,
            limits=CLOUDFLARE_FREE_LIMITS,
        ),
        ModelCard(
            provider="cloudflare",
            model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            display_name="Llama 3.3 70B (Workers AI)",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.NO,
                tool_calling=Support.YES,
                structured_output=Support.UNKNOWN,
                streaming=Support.YES,
                context_length=24_000,
            ),
            availability=Availability.FREE,
            limits=CLOUDFLARE_FREE_LIMITS,
        ),
        # --- ollama ---------------------------------------------------------
        # The local backstop. Slow on this machine (no usable GPU, ~4-7 tok/s from a 7B
        # at Q4) and last in the fallback order for that reason -- but it needs no
        # network, no key and no quota, which is the whole point of keeping it.
        ModelCard(
            provider="ollama",
            model="qwen2.5:7b",
            display_name="Qwen 2.5 7B (local)",
            capabilities=Capabilities(
                text=Support.YES,
                vision=Support.NO,
                tool_calling=Support.YES,
                structured_output=Support.UNKNOWN,
                streaming=Support.YES,
                context_length=32_768,
                max_output_tokens=4_096,
            ),
            availability=Availability.LOCAL,
            limits=Limits(note="local; bounded by this machine, not by a quota"),
        ),
    ]


def apply_documented_facts(card: ModelCard) -> ModelCard:
    """Fill a card's UNKNOWN capabilities from provider documentation.

    Only ever fills gaps. A discovered YES or NO is a statement from the provider's own
    API and outranks anything written down here months ago -- this file is the weaker
    source and behaves like it.
    """
    overrides = DOCUMENTED_CAPABILITIES.get(card.key)
    if not overrides:
        return card

    capabilities = card.capabilities
    filled = capabilities
    for name, value in overrides.items():
        # Only ever fills a gap. `replace` one field at a time rather than splatting a
        # dict: the dataclass has int and frozenset fields too, and a **dict[str, Support]
        # is a shape the type checker cannot verify against them.
        if getattr(capabilities, name, None) is Support.UNKNOWN:
            change: dict[str, Any] = {name: value}
            filled = replace(filled, **change)
    if filled is capabilities:
        return card
    return replace(card, capabilities=filled)


def build_registry(cards: list[ModelCard] | None = None) -> ModelRegistry:
    """A registry seeded with the fallback catalogue, plus any discovered cards."""
    registry = ModelRegistry(seed_cards())
    for card in cards or []:
        registry.add(apply_documented_facts(card))
    return registry


__all__ = [
    "DOCUMENTED_CAPABILITIES",
    "FACTS_READ_ON",
    "apply_documented_facts",
    "build_registry",
    "seed_cards",
]

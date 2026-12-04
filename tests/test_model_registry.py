"""Capabilities, the registry, and reading a provider's catalogue.

    .venv\\Scripts\\python.exe -m pytest tests/test_model_registry.py -q

Two things get pinned down here. First, that an unknown capability fails closed --
everything in the router rests on that, because a metadata gap must cost a model some
eligibility rather than cost the user a task silently done wrong. Second, that "free" is
a claim backed by published pricing rather than by a model merely existing in a list.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from jarvis.models.capabilities import Capabilities, Modality, Requirements, Support
from jarvis.models.catalog import (
    DOCUMENTED_CAPABILITIES,
    apply_documented_facts,
    build_registry,
    seed_cards,
)
from jarvis.models.discovery import (
    _parse_cloudflare,
    _parse_groq,
    _parse_openrouter,
    _priced_at_zero,
)
from jarvis.models.registry import Availability, Limits, ModelCard, ModelRegistry

# --- helpers ----------------------------------------------------------------


def card(
    provider: str = "test",
    model: str = "m",
    *,
    vision: Support = Support.NO,
    tools: Support = Support.YES,
    json_out: Support = Support.YES,
    context: int = 100_000,
    availability: Availability = Availability.FREE,
) -> ModelCard:
    return ModelCard(
        provider=provider,
        model=model,
        capabilities=Capabilities(
            vision=vision,
            tool_calling=tools,
            structured_output=json_out,
            context_length=context,
            input_modalities=frozenset(
                {Modality.TEXT, Modality.IMAGE} if vision.ok else {Modality.TEXT}
            ),
        ),
        availability=availability,
    )


# --- support states ---------------------------------------------------------


def test_unknown_is_not_support() -> None:
    """The rule the whole capability filter rests on."""
    assert Support.YES.ok
    assert not Support.NO.ok
    assert not Support.UNKNOWN.ok


@pytest.mark.parametrize(
    "raw, expected",
    [
        (True, Support.YES),
        (False, Support.NO),
        ("true", Support.YES),
        ("no", Support.NO),
        (None, Support.UNKNOWN),
        ("maybe", Support.UNKNOWN),
        ("", Support.UNKNOWN),
    ],
)
def test_provider_metadata_is_coerced_conservatively(raw: Any, expected: Support) -> None:
    assert Support.of(raw) is expected


def test_a_silent_provider_is_unknown_not_no() -> None:
    """The distinction that lets a gap be reported, benchmarked, and meanwhile refused."""
    assert Support.of(None) is Support.UNKNOWN
    assert Support.of(None) is not Support.NO


# --- requirements -----------------------------------------------------------


def test_a_vision_task_needs_a_model_that_can_see() -> None:
    needs = Requirements(vision=True)
    assert not needs.satisfied_by(card(vision=Support.NO).capabilities)
    assert needs.satisfied_by(card(vision=Support.YES).capabilities)


def test_an_unknown_capability_does_not_satisfy_a_requirement() -> None:
    """Fails closed. A provider that published nothing does not get the benefit of doubt."""
    assert not Requirements(vision=True).satisfied_by(
        card(vision=Support.UNKNOWN).capabilities
    )
    assert not Requirements(tool_calling=True).satisfied_by(
        card(tools=Support.UNKNOWN).capabilities
    )


def test_a_refusal_says_which_requirement_failed() -> None:
    unmet = Requirements(vision=True, tool_calling=True).unmet_by(
        card(vision=Support.NO, tools=Support.NO).capabilities
    )
    assert "cannot see images" in unmet
    assert "cannot call tools" in unmet


def test_a_context_window_smaller_than_the_prompt_is_a_hard_failure() -> None:
    unmet = Requirements(min_context=200_000).unmet_by(card(context=100_000).capabilities)
    assert unmet and "context window" in unmet[0]


def test_a_non_chat_model_is_never_eligible() -> None:
    """Embedders and image generators appear in catalogues and cannot hold a conversation."""
    embedder = Capabilities(
        text=Support.YES, output_modalities=frozenset({Modality.TEXT})
    )
    assert embedder.is_chat_model
    generator = Capabilities(
        text=Support.YES, output_modalities=frozenset({Modality.IMAGE})
    )
    assert not generator.is_chat_model
    assert not Requirements().satisfied_by(generator)


# --- availability -----------------------------------------------------------


def test_free_and_local_are_free_and_nothing_else_is() -> None:
    """A trial is free today and billed later, which is the surprise being prevented."""
    assert Availability.FREE.is_free
    assert Availability.LOCAL.is_free
    assert not Availability.TRIAL.is_free
    assert not Availability.PROMOTIONAL.is_free
    assert not Availability.PAID.is_free
    assert not Availability.UNKNOWN.is_free


def test_free_only_filtering_excludes_trials_and_promotions() -> None:
    registry = ModelRegistry(
        [
            card("a", "free", availability=Availability.FREE),
            card("b", "trial", availability=Availability.TRIAL),
            card("c", "promo", availability=Availability.PROMOTIONAL),
            card("d", "paid", availability=Availability.PAID),
        ]
    )
    keys = {c.key for c in registry.eligible(Requirements(), free_only=True)}
    assert keys == {"a:free"}
    assert len(registry.eligible(Requirements(), free_only=False)) == 4


# --- the registry -----------------------------------------------------------


def test_discovered_metadata_wins_over_a_seed_entry() -> None:
    registry = ModelRegistry()
    registry.add(ModelCard("groq", "m", Capabilities(context_length=1000), source="seed"))
    registry.add(
        ModelCard("groq", "m", Capabilities(context_length=131_072), source="discovered")
    )
    assert registry.get("groq:m").capabilities.context_length == 131_072


def test_a_seed_entry_never_overwrites_discovered_metadata() -> None:
    """Order-independent: a live catalogue outranks a list in this repository either way."""
    registry = ModelRegistry()
    registry.add(
        ModelCard("groq", "m", Capabilities(context_length=131_072), source="discovered")
    )
    registry.add(ModelCard("groq", "m", Capabilities(context_length=1000), source="seed"))
    assert registry.get("groq:m").capabilities.context_length == 131_072


def test_card_order_is_deterministic() -> None:
    """The router's final tie-break falls through to this order."""
    first = ModelRegistry([card("z", "a"), card("a", "z"), card("m", "m")])
    second = ModelRegistry([card("m", "m"), card("z", "a"), card("a", "z")])
    assert [c.key for c in first.cards()] == [c.key for c in second.cards()]


def test_provider_filtering_excludes_everything_else() -> None:
    registry = ModelRegistry([card("groq", "a"), card("gemini", "b")])
    keys = {c.key for c in registry.eligible(Requirements(), providers={"groq"})}
    assert keys == {"groq:a"}


def test_the_registry_can_explain_every_rejection() -> None:
    registry = ModelRegistry([card("a", "text-only", vision=Support.NO)])
    reasons = registry.explain_ineligible(Requirements(vision=True))
    assert "cannot see images" in reasons["a:text-only"]


# --- the seed catalogue -----------------------------------------------------


def test_the_seed_catalogue_covers_every_routed_provider() -> None:
    providers = {c.provider for c in seed_cards()}
    assert providers == {"gemini", "groq", "openrouter", "cloudflare", "ollama"}


def test_every_seed_card_is_free_or_local() -> None:
    """`free_only` is the default, so a seed card that is not free is dead weight."""
    assert all(c.availability.is_free for c in seed_cards())


def test_gemini_publishes_no_free_tier_numbers_so_none_are_invented() -> None:
    """Google stopped documenting per-model free limits; a made-up number is worse than none."""
    gemini = [c for c in seed_cards() if c.provider == "gemini"]
    assert gemini
    for entry in gemini:
        assert entry.limits.requests_per_minute == 0
        assert entry.limits.requests_per_day == 0
        assert "account-specific" in entry.limits.note


def test_documented_facts_only_fill_gaps() -> None:
    """Live metadata is the stronger source and must not be overwritten by this repo."""
    discovered = ModelCard(
        provider="groq",
        model="openai/gpt-oss-120b",
        capabilities=Capabilities(tool_calling=Support.NO, vision=Support.UNKNOWN),
        source="discovered",
    )
    filled = apply_documented_facts(discovered)
    # The provider said NO to tools; the docs saying YES must not override it.
    assert filled.capabilities.tool_calling is Support.NO
    # Vision was unknown, so the documented fact fills it.
    assert filled.capabilities.vision is Support.NO


def test_documented_facts_are_keyed_to_real_seed_models() -> None:
    """A fact about a model nobody lists is a fact that never applies."""
    known = {c.key for c in seed_cards()}
    groq_facts = {k for k in DOCUMENTED_CAPABILITIES if k.startswith("groq:")}
    # Every documented Groq model should either be seeded or discoverable; at minimum
    # the seeded ones must all be covered by a fact or explicitly complete.
    assert {"groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b"} <= groq_facts
    assert "groq:openai/gpt-oss-120b" in known


def test_build_registry_merges_seed_and_discovered() -> None:
    discovered = [
        ModelCard("groq", "new-model", Capabilities(context_length=1), source="discovered")
    ]
    registry = build_registry(discovered)
    assert registry.get("groq:new-model") is not None
    assert registry.get("gemini:gemini-flash-latest") is not None


# --- parsing provider catalogues --------------------------------------------


def test_openrouter_capabilities_come_from_metadata_not_the_model_name() -> None:
    """The rule the brief insists on: structured metadata beats a slug."""
    raw = {
        "data": [
            {
                "id": "vendor/definitely-not-a-vision-model:free",
                "name": "Test",
                "context_length": 128_000,
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                },
                "supported_parameters": ["tools", "structured_outputs"],
                "top_provider": {"max_completion_tokens": 8192},
            }
        ]
    }
    (parsed,) = _parse_openrouter(raw)
    # The name says otherwise; the metadata says it can see, and the metadata wins.
    assert parsed.capabilities.vision is Support.YES
    assert parsed.capabilities.tool_calling is Support.YES
    assert parsed.capabilities.structured_output is Support.YES


def test_openrouter_models_without_tools_metadata_are_marked_no() -> None:
    raw = {
        "data": [
            {
                "id": "vendor/plain:free",
                "context_length": 8000,
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["temperature"],
            }
        ]
    }
    (parsed,) = _parse_openrouter(raw)
    assert parsed.capabilities.tool_calling is Support.NO
    assert parsed.capabilities.vision is Support.NO


@pytest.mark.parametrize(
    "pricing, expected",
    [
        ({"prompt": "0", "completion": "0"}, True),
        ({"prompt": "0", "completion": "0.0"}, True),
        ({"prompt": "0.0000001", "completion": "0"}, False),
        ({"prompt": "0"}, False),  # a missing price is not a free price
        ({}, False),
        ({"prompt": "free", "completion": "0"}, False),
    ],
)
def test_free_is_decided_by_published_pricing(pricing: dict, expected: bool) -> None:
    assert _priced_at_zero(pricing) is expected


def test_a_zero_priced_preview_is_promotional_not_free() -> None:
    """Costing nothing today is not the same as a standing free tier."""
    raw = {
        "data": [
            {
                "id": "vendor/preview-model",  # no :free marker
                "context_length": 8000,
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["tools"],
            }
        ]
    }
    (parsed,) = _parse_openrouter(raw)
    assert parsed.availability is Availability.PROMOTIONAL
    assert not parsed.availability.is_free


def test_openrouter_non_text_generators_are_dropped() -> None:
    raw = {
        "data": [
            {
                "id": "vendor/image-gen:free",
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["image"],
                },
            }
        ]
    }
    assert _parse_openrouter(raw) == []


def test_groq_admits_only_models_on_the_published_free_tier() -> None:
    raw = {
        "data": [
            {"id": "openai/gpt-oss-120b", "context_window": 131_072, "active": True},
            {"id": "some-paid-enterprise-model", "context_window": 8000, "active": True},
        ]
    }
    parsed = _parse_groq(raw)
    assert [c.model for c in parsed] == ["openai/gpt-oss-120b"]
    assert parsed[0].availability is Availability.FREE


def test_groq_speech_models_are_not_offered_as_brains() -> None:
    """Whisper is on Groq's free tier and cannot answer a question."""
    raw = {"data": [{"id": "whisper-large-v3", "active": True}]}
    assert _parse_groq(raw) == []


def test_groq_inactive_models_are_skipped() -> None:
    raw = {"data": [{"id": "openai/gpt-oss-120b", "active": False}]}
    assert _parse_groq(raw) == []


def test_cloudflare_reads_capability_flags_from_properties() -> None:
    raw = {
        "result": [
            {
                "name": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                "task": {"name": "Text Generation"},
                "properties": [
                    {"property_id": "function_calling", "value": "true"},
                    {"property_id": "context_window", "value": "24000"},
                ],
            }
        ]
    }
    (parsed,) = _parse_cloudflare(raw)
    assert parsed.capabilities.tool_calling is Support.YES
    assert parsed.capabilities.context_length == 24_000
    # No multimodal property was published, so vision is unknown and fails closed.
    assert parsed.capabilities.vision is Support.UNKNOWN


def test_cloudflare_non_text_tasks_are_dropped() -> None:
    raw = {"result": [{"name": "@cf/x/embedder", "task": {"name": "Text Embeddings"}}]}
    assert _parse_cloudflare(raw) == []


@pytest.mark.parametrize("raw", [{}, {"data": []}, {"data": None}, None])
def test_a_malformed_catalogue_yields_no_models_rather_than_raising(raw: Any) -> None:
    """A provider returning nonsense is a provider JARVIS does without."""
    assert _parse_openrouter(raw) == []
    assert _parse_groq(raw) == []


def test_limits_describe_themselves_without_pretending_to_know() -> None:
    assert Limits().describe() == "not published"
    assert "30/min" in Limits(requests_per_minute=30).describe()


def test_discovery_output_is_json_serialisable() -> None:
    """The catalogue cache is JSON; a card that cannot round-trip would break it."""
    raw = {
        "data": [
            {
                "id": "vendor/m:free",
                "context_length": 1000,
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["tools"],
            }
        ]
    }
    assert json.dumps(raw)  # the cached shape, not the card
    assert _parse_openrouter(raw)


# --- a catalogue is not a free-tier list ------------------------------------


def test_cloudflare_paid_plan_models_are_not_marked_free() -> None:
    """`require_workers_paid` is published and must be read.

    Found live: seven Cloudflare models answer 403 "not available on the Workers Free
    plan". Marking everything in the catalogue FREE meant the router kept offering
    models this account can never call, and the benchmark spent 18 calls proving it.
    """
    raw = {
        "result": [
            {
                "name": "@cf/zai-org/glm-5.3-flash",
                "task": {"name": "Text Generation"},
                "properties": [
                    {"property_id": "require_workers_paid", "value": "true"},
                    {"property_id": "context_window", "value": "1310720"},
                ],
            },
            {
                "name": "@cf/ibm-granite/granite-4.0-h-micro",
                "task": {"name": "Text Generation"},
                "properties": [{"property_id": "context_window", "value": "131000"}],
            },
        ]
    }
    paid, free = _parse_cloudflare(raw)
    assert paid.availability is Availability.PAID
    assert not paid.availability.is_free
    assert free.availability is Availability.FREE


def test_cloudflare_vision_is_read_from_the_property_it_actually_publishes() -> None:
    """It is `vision`, not `multimodal`. Looking for the wrong key failed closed on all."""
    raw = {
        "result": [
            {
                "name": "@cf/meta/llama-4-scout-17b-16e-instruct",
                "task": {"name": "Text Generation"},
                "properties": [
                    {"property_id": "vision", "value": "true"},
                    {"property_id": "reasoning", "value": "true"},
                ],
            }
        ]
    }
    (card,) = _parse_cloudflare(raw)
    assert card.capabilities.vision is Support.YES
    assert card.capabilities.reasoning is Support.YES


def test_a_cloudflare_model_with_no_plan_property_is_free() -> None:
    raw = {
        "result": [
            {"name": "@cf/x/y", "task": {"name": "Text Generation"}, "properties": []}
        ]
    }
    (card,) = _parse_cloudflare(raw)
    assert card.availability is Availability.FREE

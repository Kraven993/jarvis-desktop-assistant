"""Routing: capability filtering, ranking, health, and fallback that cannot downgrade.

    .venv\\Scripts\\python.exe -m pytest tests/test_model_router.py -q

The router's job is to pick the best model that *can* do the work. Most of what is
asserted here is the second half of that sentence: a model that cannot see is never given
a picture, a model that cannot call tools is never given tools, and neither of those
changes because the first choice was rate limited.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from jarvis.models.capabilities import Capabilities, Modality, Requirements, Support
from jarvis.models.health import HealthTracker, Status
from jarvis.models.registry import Availability, ModelCard, ModelRegistry
from jarvis.models.router import ModelRouter, NoEligibleModel
from jarvis.models.scores import Score, ScoreBook
from jarvis.models.tasks import TaskKind, classify
from jarvis.providers.llm.openai_compat import ProviderRateLimited
from jarvis.providers.llm.protocol import ImagePart, LLMResponse, Message
from jarvis.runtime.errors import ProviderError, ProviderUnavailable
from jarvis.tools.base import ToolCall

# --- doubles ----------------------------------------------------------------


def make_card(
    key: str,
    *,
    vision: bool = False,
    tools: bool = True,
    json_out: bool = True,
    reasoning: bool = False,
    context: int = 128_000,
    availability: Availability = Availability.FREE,
) -> ModelCard:
    provider, _, model = key.partition(":")
    return ModelCard(
        provider=provider,
        model=model or "m",
        capabilities=Capabilities(
            vision=Support.YES if vision else Support.NO,
            tool_calling=Support.YES if tools else Support.NO,
            structured_output=Support.YES if json_out else Support.NO,
            reasoning=Support.YES if reasoning else Support.NO,
            context_length=context,
            input_modalities=frozenset(
                {Modality.TEXT, Modality.IMAGE} if vision else {Modality.TEXT}
            ),
        ),
        availability=availability,
    )


class FakeLLM:
    """An adapter that answers, or fails in a chosen way."""

    supports_tools = True
    supports_vision = True

    def __init__(self, key: str, error: Exception | None = None, text: str = "ok") -> None:
        self.name = key
        self.model = key
        self._error = error
        self._text = text
        self.calls = 0
        self.last_rate_limit: dict[str, str] = {}

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return LLMResponse(text=f"{self._text} from {self.name}")


def router_for(
    cards: list[ModelCard],
    *,
    errors: dict[str, Exception] | None = None,
    scores: ScoreBook | None = None,
    health: HealthTracker | None = None,
    free_only: bool = True,
    max_attempts: int = 3,
    force_model: str = "",
    build_errors: dict[str, Exception] | None = None,
) -> tuple[ModelRouter, dict[str, FakeLLM]]:
    errors = errors or {}
    build_errors = build_errors or {}
    adapters: dict[str, FakeLLM] = {}

    def build(card: ModelCard) -> Any:
        if card.key in build_errors:
            raise build_errors[card.key]
        adapter = adapters.get(card.key) or FakeLLM(card.key, errors.get(card.key))
        adapters[card.key] = adapter
        return adapter

    router = ModelRouter(
        registry=ModelRegistry(cards),
        build_provider=build,
        scores=scores,
        health=health,
        enabled_providers=[c.provider for c in cards],
        free_only=free_only,
        max_attempts=max_attempts,
        force_model=force_model,
    )
    return router, adapters


def casual() -> Any:
    return classify([Message(role="user", content="hello there")])


def with_image() -> Any:
    return classify(
        [Message(role="user", content="look", images=(ImagePart(data=b"x"),))]
    )


def with_tools() -> Any:
    return classify(
        [Message(role="user", content="what is due?")],
        [{"name": "t", "description": "d", "parameters": {}}],
    )


# --- capability filtering ---------------------------------------------------


def test_a_vision_task_never_selects_a_text_only_model() -> None:
    router, _ = router_for([make_card("a:text", vision=False), make_card("b:eyes", vision=True)])
    assert router.select(with_image()).key == "b:eyes"


def test_a_vision_task_with_no_vision_model_refuses_rather_than_substituting() -> None:
    """The honest outcome. Substituting a text model produces an invented answer."""
    router, _ = router_for([make_card("a:text", vision=False)])
    with pytest.raises(NoEligibleModel, match="cannot see images"):
        router.select(with_image())


def test_a_tool_task_never_selects_a_model_without_tool_calling() -> None:
    router, _ = router_for(
        [make_card("a:notools", tools=False), make_card("b:tools", tools=True)]
    )
    assert router.select(with_tools()).key == "b:tools"


def test_a_long_prompt_excludes_models_whose_window_is_too_small() -> None:
    long_text = "word " * 20_000
    profile = classify([Message(role="user", content=long_text)])
    router, _ = router_for(
        [make_card("a:small", context=8_000), make_card("b:big", context=1_000_000)]
    )
    assert router.select(profile).key == "b:big"


def test_paid_models_are_excluded_while_free_only_is_set() -> None:
    router, _ = router_for(
        [
            make_card("a:paid", availability=Availability.PAID),
            make_card("b:free", availability=Availability.FREE),
        ]
    )
    assert router.select(casual()).key == "b:free"


def test_free_only_can_be_switched_off() -> None:
    router, _ = router_for(
        [make_card("a:paid", availability=Availability.PAID)], free_only=False
    )
    assert router.select(casual()).key == "a:paid"


# --- ranking ----------------------------------------------------------------


def test_the_measured_model_wins_over_the_unmeasured_one() -> None:
    book = ScoreBook([Score("b:good", str(TaskKind.CASUAL), score=0.95, runs=3)])
    router, _ = router_for(
        [make_card("a:unknown"), make_card("b:good")], scores=book
    )
    selection = router.select(casual())
    assert selection.key == "b:good"
    assert "0.95" in selection.reason


def test_a_badly_measured_model_ranks_below_an_unmeasured_one() -> None:
    """An unmeasured model is worth trying; one measured at 0.1 is not."""
    book = ScoreBook([Score("a:bad", str(TaskKind.CASUAL), score=0.1, runs=3)])
    router, _ = router_for([make_card("a:bad"), make_card("b:unknown")], scores=book)
    assert router.select(casual()).key == "b:unknown"


def test_scores_are_per_task_family_not_per_model() -> None:
    """The whole reason routing is worth doing: different models win different work."""
    book = ScoreBook(
        [
            Score("a:fast", str(TaskKind.CASUAL), score=0.95, runs=3),
            Score("a:fast", str(TaskKind.MULTI_TOOL), score=0.20, runs=3),
            Score("b:deep", str(TaskKind.CASUAL), score=0.50, runs=3),
            Score("b:deep", str(TaskKind.MULTI_TOOL), score=0.90, runs=3),
        ]
    )
    router, _ = router_for([make_card("a:fast"), make_card("b:deep")], scores=book)
    assert router.select(casual()).key == "a:fast"

    multi = classify(
        [Message(role="user", content="find the deadline then search drive")],
        [{"name": f"t{i}", "description": "d", "parameters": {}} for i in range(9)],
    )
    assert multi.kind is TaskKind.MULTI_TOOL
    assert router.select(multi).key == "b:deep"


def test_a_speed_task_prefers_the_faster_model_among_equals() -> None:
    health = HealthTracker()
    health.record_success("a:slow", latency_s=12.0)
    health.record_success("b:quick", latency_s=0.5)
    router, _ = router_for([make_card("a:slow"), make_card("b:quick")], health=health)
    assert router.select(casual()).key == "b:quick"


def test_ranking_is_deterministic_for_identical_models() -> None:
    """Two models with no distinguishing evidence must resolve the same way every time."""
    cards = [make_card("z:m"), make_card("a:m"), make_card("m:m")]
    first, _ = router_for(list(cards))
    second, _ = router_for(list(reversed(cards)))
    assert first.select(casual()).key == second.select(casual()).key


def test_reasoning_models_are_preferred_for_planning_but_not_required() -> None:
    plain = make_card("a:plain", reasoning=False)
    thinker = make_card("b:thinker", reasoning=True)
    router, _ = router_for([plain, thinker])
    planning = classify([Message(role="user", content="Design a plan for this project.")])
    assert planning.kind is TaskKind.PLANNING
    assert router.select(planning).key == "b:thinker"

    # ...but a reasoning model is not a *requirement*: with only a plain model, it works.
    only_plain, _ = router_for([plain])
    assert only_plain.select(planning).key == "a:plain"


# --- health -----------------------------------------------------------------


def test_a_rate_limited_model_is_skipped_until_its_cooldown_expires() -> None:
    health = HealthTracker(cooldown_s=60.0)
    now = time.time()
    health.record_rate_limit("a:limited", retry_after_s=30.0, now=now)
    router, _ = router_for([make_card("a:limited"), make_card("b:ok")], health=health)

    assert router.select(casual(), now=now).key == "b:ok"
    # Once the wait is over it is a candidate again.
    assert health.usable("a:limited", now + 31)


def test_an_unhealthy_model_is_skipped() -> None:
    health = HealthTracker(unhealthy_after=2)
    health.record_failure("a:broken", "boom")
    health.record_failure("a:broken", "boom")
    assert health.get("a:broken").status is Status.UNHEALTHY
    router, _ = router_for([make_card("a:broken"), make_card("b:ok")], health=health)
    assert router.select(casual()).key == "b:ok"


def test_one_failure_degrades_rather_than_disables() -> None:
    """A single blip should not retire a model that is usually fine."""
    health = HealthTracker(unhealthy_after=3)
    health.record_failure("a:blip", "one bad response")
    assert health.get("a:blip").status is Status.DEGRADED
    assert health.usable("a:blip")


def test_a_rate_limit_does_not_count_as_a_failure() -> None:
    """A 429 says the model works and you were early."""
    health = HealthTracker(unhealthy_after=2)
    health.record_rate_limit("a:busy")
    health.record_rate_limit("a:busy")
    assert health.get("a:busy").status is Status.RATE_LIMITED
    assert health.get("a:busy").failures == 0


def test_everything_rate_limited_is_reported_honestly() -> None:
    health = HealthTracker()
    now = time.time()
    health.record_rate_limit("a:one", retry_after_s=60, now=now)
    health.record_rate_limit("b:two", retry_after_s=60, now=now)
    router, _ = router_for([make_card("a:one"), make_card("b:two")], health=health)
    with pytest.raises(NoEligibleModel, match="rate limited or unhealthy"):
        router.select(casual(), now=now)


def test_an_untried_model_is_not_penalised_for_being_untried() -> None:
    """Otherwise nothing new is ever selected and a better free model is never noticed."""
    assert HealthTracker().get("brand:new").success_rate == 1.0


# --- fallback ---------------------------------------------------------------


async def test_a_rate_limited_primary_falls_through_to_the_next_model() -> None:
    router, _adapters = router_for(
        [make_card("a:first"), make_card("b:second")],
        errors={"a:first": ProviderRateLimited("429", retry_after_s=30)},
        scores=ScoreBook([Score("a:first", str(TaskKind.CASUAL), score=0.99, runs=3)]),
    )
    response, card = await router.complete([Message(role="user", content="hi")])
    assert card.key == "b:second"
    assert "b:second" in response.text
    assert [a.key for a in router.last_attempts] == ["a:first", "b:second"]
    assert router.last_attempts[0].rate_limited


async def test_fallback_never_leaves_the_capability_gate() -> None:
    """The single most important guarantee in this phase.

    A vision request whose only vision model is rate limited must refuse, not quietly
    hand the image to a text-only model that will invent an answer.
    """
    router, adapters = router_for(
        [make_card("a:eyes", vision=True), make_card("b:blind", vision=False)],
        errors={"a:eyes": ProviderRateLimited("429")},
    )
    with pytest.raises(NoEligibleModel):
        await router.complete(
            [Message(role="user", content="look", images=(ImagePart(data=b"x"),))]
        )
    # The text-only model was never even constructed.
    assert "b:blind" not in adapters


async def test_fallback_never_hands_tools_to_a_model_without_tool_calling() -> None:
    router, adapters = router_for(
        [make_card("a:tools", tools=True), make_card("b:notools", tools=False)],
        errors={"a:tools": ProviderError("boom")},
    )
    with pytest.raises(NoEligibleModel):
        await router.complete(
            [Message(role="user", content="do it")],
            [{"name": "t", "description": "d", "parameters": {}}],
        )
    assert "b:notools" not in adapters


async def test_fallback_is_bounded_by_max_attempts() -> None:
    """A provider outage must not become an unbounded retry loop."""
    cards = [make_card(f"p{i}:m") for i in range(8)]
    router, _adapters = router_for(
        cards,
        errors={c.key: ProviderError("down") for c in cards},
        max_attempts=3,
    )
    with pytest.raises(NoEligibleModel):
        await router.complete([Message(role="user", content="hi")])
    assert len(router.last_attempts) == 3


async def test_a_provider_that_cannot_be_built_is_skipped_not_fatal() -> None:
    router, _ = router_for(
        [make_card("a:missingkey"), make_card("b:ok")],
        build_errors={"a:missingkey": ProviderUnavailable("no key")},
        scores=ScoreBook([Score("a:missingkey", str(TaskKind.CASUAL), score=0.99, runs=3)]),
    )
    _, card = await router.complete([Message(role="user", content="hi")])
    assert card.key == "b:ok"
    assert router.health.get("a:missingkey").status is Status.UNAVAILABLE


async def test_a_malformed_response_counts_against_health() -> None:
    router, _ = router_for(
        [make_card("a:bad"), make_card("b:ok")],
        errors={"a:bad": ProviderError("malformed response body")},
        scores=ScoreBook([Score("a:bad", str(TaskKind.CASUAL), score=0.99, runs=3)]),
    )
    await router.complete([Message(role="user", content="hi")])
    assert router.health.get("a:bad").failures == 1


async def test_a_timeout_is_recorded_as_a_timeout() -> None:
    router, _ = router_for(
        [make_card("a:slow"), make_card("b:ok")],
        errors={"a:slow": ProviderError("the request timed out")},
        scores=ScoreBook([Score("a:slow", str(TaskKind.CASUAL), score=0.99, runs=3)]),
    )
    await router.complete([Message(role="user", content="hi")])
    assert router.health.get("a:slow").timeouts == 1


async def test_a_successful_call_records_latency_and_clears_a_cooldown() -> None:
    router, _ = router_for([make_card("a:ok")])
    await router.complete([Message(role="user", content="hi")])
    health = router.health.get("a:ok")
    assert health.status is Status.HEALTHY
    assert health.successes == 1
    assert health.cooldown_until == 0.0


async def test_a_completely_failed_turn_says_what_was_tried() -> None:
    router, _ = router_for(
        [make_card("a:one"), make_card("b:two")],
        errors={
            "a:one": ProviderError("boom"),
            "b:two": ProviderError("also boom"),
        },
    )
    with pytest.raises(NoEligibleModel, match="none could answer"):
        await router.complete([Message(role="user", content="hi")])


async def test_tool_calls_survive_the_round_trip() -> None:
    class ToolLLM(FakeLLM):
        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            return LLMResponse(
                tool_calls=(ToolCall(id="1", name="search_classroom", arguments={"q": "x"}),)
            )

    def build(card: ModelCard) -> Any:
        return ToolLLM(card.key)

    router = ModelRouter(
        registry=ModelRegistry([make_card("a:m")]),
        build_provider=build,
        enabled_providers=["a"],
    )
    response, _ = await router.complete(
        [Message(role="user", content="due?")],
        [{"name": "search_classroom", "description": "d", "parameters": {}}],
    )
    assert response.tool_calls[0].name == "search_classroom"


# --- the developer override -------------------------------------------------


def test_force_model_pins_the_choice() -> None:
    router, _ = router_for([make_card("a:one"), make_card("b:two")], force_model="b:two")
    selection = router.select(casual())
    assert selection.key == "b:two"
    assert "pinned" in selection.reason


def test_force_model_still_cannot_break_the_capability_gate() -> None:
    """A debugging override must not be a hole in the filter."""
    router, _ = router_for([make_card("a:blind", vision=False)], force_model="a:blind")
    with pytest.raises(NoEligibleModel, match="cannot see"):
        router.select(with_image())


def test_force_model_naming_an_unknown_model_says_so() -> None:
    router, _ = router_for([make_card("a:one")], force_model="nope:nothing")
    with pytest.raises(NoEligibleModel, match="not a known model"):
        router.select(casual())


# --- refusals ---------------------------------------------------------------


def test_an_empty_registry_explains_how_to_configure_one() -> None:
    router, _ = router_for([])
    with pytest.raises(NoEligibleModel, match=r"GEMINI_API_KEY|no models are configured"):
        router.select(casual())


def test_requirements_describe_themselves_for_the_error_message() -> None:
    assert Requirements(vision=True).describe() == "vision"
    assert "tool calling" in Requirements(tool_calling=True).describe()
    assert Requirements().describe() == "text"


# --- CLI provider pinning ---------------------------------------------------


def test_naming_a_provider_on_the_cli_switches_routing_off() -> None:
    """`--llm scripted` is the documented no-key path and must not be routed past.

    A regression caught live: with routing on unconditionally, `--llm scripted` set
    `llm.provider` and was then ignored, so the flag that exists to need no API key
    was answered by an API.
    """
    from jarvis.ui.cli import _overrides

    assert _overrides("scripted", verbose=False) == {
        "llm": {"provider": "scripted"},
        "router": {"enabled": False},
    }
    # No flag, no opinion: routing stays on.
    assert _overrides(None, verbose=False) == {}


def test_routing_off_uses_the_configured_provider_directly() -> None:
    from jarvis.app import _build_brain
    from jarvis.config.settings import Settings

    settings = Settings()
    settings.router.enabled = False
    settings.llm.provider = "scripted"
    brain = _build_brain(settings)
    assert brain.name == "scripted"


def test_routing_on_with_credentials_produces_a_router() -> None:
    from jarvis.app import _build_brain
    from jarvis.config.settings import Settings
    from jarvis.models.service import RoutedLLM

    settings = Settings(GEMINI_API_KEY="sk-test")
    assert isinstance(_build_brain(settings), RoutedLLM)


def test_routing_with_no_configured_provider_falls_back_to_the_old_path() -> None:
    """So the failure is the familiar 'GEMINI_API_KEY is not set', with its remediation."""
    from jarvis.app import _build_brain
    from jarvis.config.settings import Settings
    from jarvis.runtime.errors import ConfigError

    # An explicitly empty key, so a real one in the developer's .env cannot mask this.
    settings = Settings(GEMINI_API_KEY="")
    settings.router.providers = ["gemini"]  # ollama needs no credential, so exclude it
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        _build_brain(settings)


def test_a_partially_measured_family_is_discounted_toward_unknown() -> None:
    """1.00 on one of two scenarios is not the same claim as 1.00 on both.

    Found in the live data: Gemini answered one of two security scenarios (the other is
    a fixture it structurally cannot accept) and led a model that answered both.
    """
    book = ScoreBook(
        [
            Score("a:partial", str(TaskKind.CASUAL), score=1.0, runs=2, failures=1),
            Score("b:complete", str(TaskKind.CASUAL), score=1.0, runs=2, failures=0),
        ]
    )
    router, _ = router_for([make_card("a:partial"), make_card("b:complete")], scores=book)
    assert router.select(casual()).key == "b:complete"


def test_full_coverage_is_not_discounted() -> None:
    book = ScoreBook([Score("a:one", str(TaskKind.CASUAL), score=0.9, runs=3, failures=0)])
    router, _ = router_for([make_card("a:one")], scores=book)
    assert router.select(casual()).score == pytest.approx(0.9)


def test_benchmark_latency_breaks_a_tie_in_a_fresh_process() -> None:
    """Runtime health is empty at startup, so without this every model looks equally
    fast and the tie falls through to alphabetical order -- which had a 29-second model
    beating a 3-second one at identical quality."""
    book = ScoreBook(
        [
            Score("aaa:slow", str(TaskKind.CODING), score=1.0, latency_s=29.0, runs=2),
            Score("zzz:fast", str(TaskKind.CODING), score=1.0, latency_s=3.0, runs=2),
        ]
    )
    router, _ = router_for([make_card("aaa:slow"), make_card("zzz:fast")], scores=book)
    coding = classify([Message(role="user", content="debug this code please")])
    assert coding.kind is TaskKind.CODING
    assert router.select(coding).key == "zzz:fast"


def test_runtime_latency_outranks_the_benchmark_figure() -> None:
    """What the model is doing now beats what it did on the day it was measured."""
    book = ScoreBook(
        [
            Score("a:one", str(TaskKind.CASUAL), score=1.0, latency_s=1.0, runs=2),
            Score("b:two", str(TaskKind.CASUAL), score=1.0, latency_s=20.0, runs=2),
        ]
    )
    health = HealthTracker()
    health.record_success("a:one", latency_s=25.0)  # slow today
    health.record_success("b:two", latency_s=0.5)  # fast today
    router, _ = router_for(
        [make_card("a:one"), make_card("b:two")], scores=book, health=health
    )
    assert router.select(casual()).key == "b:two"


# --- chain intent is a property of the request, not of the tool count ---------


@pytest.mark.parametrize(
    "request_text",
    [
        "Find my earliest assignment and then tell me which Drive files relate to it",
        "Look up the assignment, then check my calendar for that date",
        "Find the overdue one and use that to search Drive",
        "First find the assignment, then tell me what materials I have",
    ],
)
def test_a_dependent_multi_step_request_is_classified_as_multi_tool(
    request_text: str,
) -> None:
    """Tool count was the earlier signal and it is the wrong one: a two-step request over
    five tools is still a chain, and multi_tool measures something tool_use does not."""
    tools = [{"name": f"t{i}", "description": "d", "parameters": {}} for i in range(5)]
    profile = classify([Message(role="user", content=request_text)], tools)
    assert profile.kind is TaskKind.MULTI_TOOL, profile.why


@pytest.mark.parametrize(
    "request_text",
    [
        "What assignments do I have?",
        "Tell me the time and the date",
        "What files are in my Downloads folder?",
    ],
)
def test_a_single_step_request_stays_tool_use(request_text: str) -> None:
    """A bounded request about the user's world -- 'and' alone is not a chain, and two
    questions is not two dependent steps."""
    tools = [{"name": f"t{i}", "description": "d", "parameters": {}} for i in range(5)]
    profile = classify([Message(role="user", content=request_text)], tools)
    assert profile.kind is TaskKind.TOOL_USE, profile.why


@pytest.mark.parametrize(
    "request_text",
    ["What is the weather in Chennai?", "What is the capital of France?", "hello there"],
)
def test_a_request_that_names_no_jarvis_domain_is_casual_even_with_tools(
    request_text: str,
) -> None:
    """Phase 8A: tool availability is not evidence of intent. A general-knowledge
    question is conversation whether or not sixty-six tool schemas are loaded -- there
    is no weather tool, and 'capital of France' is not a lookup JARVIS performs."""
    tools = [{"name": f"t{i}", "description": "d", "parameters": {}} for i in range(66)]
    with_tools = classify([Message(role="user", content=request_text)], tools)
    without = classify([Message(role="user", content=request_text)], None)
    assert with_tools.kind is TaskKind.CASUAL, with_tools.why
    assert without.kind is with_tools.kind, "intent must not depend on the tool list"


def test_chain_classification_does_not_lower_requirements() -> None:
    """Same rule as every other hint: the label cannot change what the task needs."""
    tools = [{"name": "t", "description": "d", "parameters": {}}]
    profile = classify(
        [Message(role="user", content="find it and then tell me which file")], tools
    )
    assert profile.requirements.tool_calling


def test_the_number_of_available_tools_is_not_evidence_of_intent() -> None:
    """Caught against the real registry twice now: a rule of "more than eight tools
    available" once classified every request as multi-step, and then "any tools
    available" classified every request as tool_use. How many tools exist, and whether
    any exist, says nothing about what was asked.
    """
    many = [{"name": f"t{i}", "description": "d", "parameters": {}} for i in range(66)]
    simple = classify([Message(role="user", content="What's the capital of France?")], many)
    assert simple.kind is TaskKind.CASUAL

    chained = classify(
        [Message(role="user", content="Find the assignment and then find the files")], many
    )
    assert chained.kind is TaskKind.MULTI_TOOL

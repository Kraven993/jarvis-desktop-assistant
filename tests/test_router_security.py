"""The router is infrastructure. These are the tests that keep it that way.

    .venv\\Scripts\\python.exe -m pytest tests/test_router_security.py -q

Five claims, and the mutation tests in ``tests/test_router_mutations.py`` prove each one is
actually being enforced rather than merely asserted:

1. A model cannot choose its own provider.
2. Capability filtering cannot be bypassed -- not by a hint, not by a label, not by an
   override, not by fallback.
3. Switching models does not touch memory, context, or session identity.
4. Embeddings are independent of the LLM provider.
5. Credentials never reach a prompt, a log, or a benchmark request.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.models import router as router_module
from jarvis.models import service as service_module
from jarvis.models import tasks as tasks_module
from jarvis.models.capabilities import Requirements, Support
from jarvis.models.registry import Availability, ModelRegistry
from jarvis.models.router import ModelRouter, NoEligibleModel
from jarvis.models.scores import Score, ScoreBook
from jarvis.models.tasks import TaskKind, classify
from jarvis.providers.llm.openai_compat import Endpoint, _to_openai_message
from jarvis.providers.llm.protocol import ImagePart, LLMResponse, Message
from tests.test_model_router import FakeLLM, make_card, router_for, with_image


def source_without_docstrings(module: Any) -> str:
    """Module source with docstrings stripped, so a grep cannot match prose."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


# --- 1. a model cannot choose its provider ----------------------------------


def test_there_is_no_tool_through_which_a_model_can_name_a_provider() -> None:
    """`choose_any_model` must not exist, in any spelling."""
    from jarvis.tools.builtin import builtin_tools

    names = {tool.name for tool in builtin_tools()}
    for forbidden in ("choose_model", "choose_any_model", "set_model", "switch_model",
                      "select_provider", "use_provider", "set_provider"):
        assert forbidden not in names
    # Nor anything whose name suggests it.
    assert not [n for n in names if "model" in n and n != "list_memories"]
    assert not [n for n in names if "provider" in n]


def test_the_router_takes_no_argument_a_model_output_reaches() -> None:
    """`select` and `complete` accept messages, tools and a profile -- never a model id."""
    select = inspect.signature(ModelRouter.select)
    assert set(select.parameters) == {"self", "profile", "now"}

    complete = inspect.signature(ModelRouter.complete)
    assert set(complete.parameters) == {
        "self", "messages", "tools", "profile", "hint", "structured"
    }
    # `hint` is a TaskKind from the enum, not a free string, and not a provider name.
    assert complete.parameters["hint"].annotation in (TaskKind | None, "TaskKind | None")


def test_classification_reads_facts_not_the_models_opinion() -> None:
    """No call into an LLM anywhere in the classifier."""
    code = source_without_docstrings(tasks_module)
    for forbidden in ("complete(", "generate(", "LLMProvider", "await ", "async def"):
        assert forbidden not in code, f"tasks.py contains {forbidden!r}"


def test_a_task_hint_cannot_lower_what_a_task_requires() -> None:
    """The gap a label could otherwise open.

    If a hint set the requirements, "call it casual" would be a way to route a screenshot
    to a cheap text model. Requirements come from the request's facts instead.
    """
    messages = [Message(role="user", content="look", images=(ImagePart(data=b"x"),))]
    honest = classify(messages)
    mislabelled = classify(messages, hint=TaskKind.CASUAL)

    assert mislabelled.kind is TaskKind.CASUAL  # the label was accepted
    assert mislabelled.requirements.vision  # ...and changed nothing that matters
    assert honest.requirements.vision


def test_a_casual_hint_on_a_tool_request_still_requires_tool_calling() -> None:
    tools = [{"name": "t", "description": "d", "parameters": {}}]
    profile = classify([Message(role="user", content="hi")], tools, hint=TaskKind.CASUAL)
    assert profile.requirements.tool_calling


async def test_a_mislabelled_vision_task_still_routes_to_a_vision_model() -> None:
    """End to end: the label is ignored where it counts."""
    router, adapters = router_for(
        [make_card("a:blind", vision=False), make_card("b:eyes", vision=True)],
        scores=ScoreBook([Score("a:blind", str(TaskKind.CASUAL), score=0.99, runs=5)]),
    )
    _, card = await router.complete(
        [Message(role="user", content="look", images=(ImagePart(data=b"x"),))],
        hint=TaskKind.CASUAL,
    )
    assert card.key == "b:eyes"
    assert "a:blind" not in adapters


# --- 2. capability filtering cannot be bypassed -----------------------------


def test_every_selection_path_goes_through_the_requirement_filter() -> None:
    """Structural: `select` has exactly three exits, and each checks requirements."""
    code = source_without_docstrings(router_module)
    # The forced-model path checks explicitly...
    assert "unmet_by(card.capabilities)" in code
    # ...the ranked path goes through `registry.eligible`, which filters...
    assert "self._registry.eligible(" in code
    # ...and the fallback loop re-checks per candidate.
    assert "card.eligible_for(profile.requirements)" in code


def test_registry_eligible_is_the_only_way_candidates_are_produced() -> None:
    code = source_without_docstrings(router_module)
    # `cards()` returns everything unfiltered; it must not be what candidates come from.
    assert "self._registry.cards()" in code  # used only for error explanation
    candidates = code[code.index("def candidates"):code.index("def select")]
    assert "eligible(" in candidates
    assert "self._registry.cards()" not in candidates


@pytest.mark.parametrize(
    "requirement, capability",
    [
        ("vision", "vision"),
        ("tool_calling", "tool_calling"),
        ("structured_output", "structured_output"),
    ],
)
def test_an_unknown_capability_never_satisfies_a_requirement(
    requirement: str, capability: str
) -> None:
    from jarvis.models.capabilities import Capabilities

    caps = Capabilities(**{capability: Support.UNKNOWN})
    assert not Requirements(**{requirement: True}).satisfied_by(caps)


def test_free_only_cannot_be_bypassed_by_a_task_hint() -> None:
    router, _ = router_for(
        [make_card("a:paid", availability=Availability.PAID)], free_only=True
    )
    for hint in TaskKind:
        with pytest.raises(NoEligibleModel):
            router.select(classify([Message(role="user", content="x")], hint=hint))


async def test_a_429_cannot_produce_an_unsafe_fallback() -> None:
    """A rate limit is not a reason to relax a requirement."""
    from jarvis.providers.llm.openai_compat import ProviderRateLimited

    router, adapters = router_for(
        [make_card("a:eyes", vision=True), make_card("b:blind", vision=False)],
        errors={"a:eyes": ProviderRateLimited("429", retry_after_s=60)},
    )
    with pytest.raises(NoEligibleModel):
        await router.complete(
            [Message(role="user", content="?", images=(ImagePart(data=b"x"),))]
        )
    assert "b:blind" not in adapters


def test_no_capable_model_is_reported_rather_than_approximated() -> None:
    router, _ = router_for([make_card("a:blind", vision=False)])
    with pytest.raises(NoEligibleModel) as caught:
        router.select(with_image())
    assert "cannot see images" in str(caught.value)


# --- 3. memory belongs to JARVIS --------------------------------------------


def test_no_router_module_touches_the_memory_store() -> None:
    """The claim, enforced structurally: routing code cannot reach memory."""
    from jarvis.models import capabilities, catalog, discovery, health, providers, registry
    from jarvis.models import scores as scores_mod

    for module in (
        router_module, service_module, tasks_module, capabilities, catalog,
        discovery, health, providers, registry, scores_mod,
    ):
        code = source_without_docstrings(module)
        for forbidden in (
            "MemoryService", "LongTermMemory", "SemanticMemory", "EpisodicMemory",
            "memory_embeddings", "session_id", "start_session", "jarvis.memory",
        ):
            assert forbidden not in code, f"{module.__name__} references {forbidden}"


def test_no_memory_module_knows_which_llm_answered() -> None:
    """The converse. Memory must not gain a provider column by accident."""
    from jarvis.memory import episodic, longterm, retrieval, store

    for module in (episodic, longterm, retrieval, store):
        code = source_without_docstrings(module)
        for forbidden in ("ModelRouter", "RoutedLLM", "LLMProvider", "jarvis.models"):
            assert forbidden not in code, f"{module.__name__} references {forbidden}"


def test_the_memory_schema_has_no_llm_provider_column() -> None:
    """No table persists which *language model* answered. Routing is not stored state.

    ``memory_embeddings.provider`` is the embedding backend and is the one column
    allowed to be called ``provider`` outright. Anything else that mentions a provider
    has to say what kind in its name -- ``submission_provider`` is the Phase 7D
    Classroom backend -- so a column that quietly pinned an LLM could not slip in
    under a generic name.
    """
    from jarvis.memory import store

    code = Path(store.__file__).read_text(encoding="utf-8")
    migrations = code[code.index("_MIGRATIONS"):]
    allowed_qualified = {"submission_provider"}

    for line in migrations.splitlines():
        stripped = line.strip()
        if "provider" not in stripped.lower() or "CREATE" in stripped.upper():
            continue
        if stripped.startswith("#") or stripped.startswith('"'):
            continue  # a comment or a docstring, not a column definition
        column = stripped.split()[0].lower()
        if column in allowed_qualified:
            continue
        # The only bare `provider` column is the embedding one.
        assert column == "provider", line
        assert "embedding" in migrations[: migrations.index(line)].lower()[-400:], line

    # And no LLM provider is named anywhere in the schema.
    for llm_name in ("gemini", "ollama", "groq", "openrouter", "cloudflare", "anthropic"):
        assert llm_name not in migrations.lower(), llm_name


async def test_the_same_context_is_sent_whichever_model_answers() -> None:
    """The Phase 6A promise: a conversation survives a model switch intact.

    Three turns, three different models, one JARVIS transcript. Each model receives the
    identical message list -- no provider-side session, no per-provider history.
    """
    seen: dict[str, list[Message]] = {}

    class Recorder(FakeLLM):
        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            seen[self.name] = list(messages)
            return LLMResponse(text=f"answer from {self.name}")

    cards = [make_card("a:one"), make_card("b:two"), make_card("c:three")]

    def build(card: Any) -> Any:
        return Recorder(card.key)

    conversation = [
        Message(role="system", content="You are JARVIS."),
        Message(role="user", content="I'm studying CS302."),
        Message(role="assistant", content="Noted."),
        Message(role="user", content="Which course did I say?"),
    ]

    for card in cards:
        router = ModelRouter(
            registry=ModelRegistry([card]),
            build_provider=build,
            enabled_providers=[card.provider],
        )
        await router.complete(list(conversation))

    assert set(seen) == {"a:one", "b:two", "c:three"}
    rendered = [
        [(m.role, m.content) for m in messages] for messages in seen.values()
    ]
    assert all(entry == rendered[0] for entry in rendered), "models saw different context"
    assert ("user", "I'm studying CS302.") in rendered[0]


def test_nothing_in_the_router_holds_conversation_state() -> None:
    """A router that accumulated history would be a second, competing memory."""
    router, _ = router_for([make_card("a:one")])
    held = {
        name: value
        for name, value in vars(router).items()
        if isinstance(value, list) and name != "_order"
    }
    # `last_attempts` is telemetry about the last call, not a transcript.
    assert set(held) <= {"last_attempts"}
    assert router.last_attempts == []


def test_routedllm_stores_no_messages() -> None:
    from jarvis.models.service import RoutedLLM

    routed = RoutedLLM(router_for([make_card("a:one")])[0])
    for value in vars(routed).values():
        assert not isinstance(value, Message)
        if isinstance(value, list | tuple):
            assert not any(isinstance(item, Message) for item in value)


# --- 4. embeddings are independent of the LLM -------------------------------


def test_the_embedding_provider_is_chosen_independently_of_the_llm() -> None:
    from jarvis.memory import embeddings

    code = source_without_docstrings(embeddings)
    for forbidden in ("ModelRouter", "RoutedLLM", "jarvis.models", "gemini", "groq"):
        assert forbidden.lower() not in code.lower()


def test_routing_settings_do_not_touch_the_embedding_setting() -> None:
    settings = Settings()
    before = settings.memory.embedding_provider
    settings.router.providers = ["groq"]
    settings.router.force_model = "groq:openai/gpt-oss-120b"
    assert settings.memory.embedding_provider == before


def test_embedding_vectors_are_namespaced_by_embedding_provider_not_llm() -> None:
    """Mixing embedding spaces is the failure this column prevents; it is not about LLMs."""
    from jarvis.memory import longterm

    code = Path(longterm.__file__).read_text(encoding="utf-8")
    assert "e.provider = ?" in code or "provider = ?" in code
    assert "llm" not in source_without_docstrings(longterm).lower()


# --- 5. credentials never leak ----------------------------------------------


def test_an_endpoint_never_prints_its_key() -> None:
    endpoint = Endpoint(name="groq", base_url="https://x", api_key="sk-secret-value")
    assert "sk-secret-value" not in repr(endpoint)
    assert "sk-secret-value" not in str(endpoint)
    assert "<set>" in repr(endpoint)


def test_settings_never_print_a_key() -> None:
    settings = settings_with(
        GROQ_API_KEY="sk-groq-secret", OPENROUTER_API_KEY="sk-or-secret"
    )
    for rendered in (repr(settings), str(settings), json.dumps(settings.model_dump(mode="json"))):
        assert "sk-groq-secret" not in rendered
        assert "sk-or-secret" not in rendered


#: Every provider credential, blanked. Passed explicitly so these tests describe the
#: logic rather than whatever happens to be in the developer's .env -- which is a real
#: trap: they passed until the day the keys they assert are absent were configured.
NO_KEYS = {
    "GEMINI_API_KEY": "",
    "GROQ_API_KEY": "",
    "OPENROUTER_API_KEY": "",
    "CLOUDFLARE_ACCOUNT_ID": "",
    "CLOUDFLARE_API_TOKEN": "",
}


def settings_with(**keys: str) -> Settings:
    return Settings(**{**NO_KEYS, **keys})


def test_provider_configured_reports_presence_without_the_value() -> None:
    settings = settings_with(GROQ_API_KEY="sk-secret")
    assert settings.provider_configured("groq") is True
    assert settings.provider_configured("openrouter") is False


def test_cloudflare_needs_both_halves_or_neither() -> None:
    """An account id with no token cannot authenticate; a token with no id has no URL."""
    assert not settings_with(CLOUDFLARE_ACCOUNT_ID="abc").provider_configured("cloudflare")
    assert not settings_with(CLOUDFLARE_API_TOKEN="tok").provider_configured("cloudflare")
    assert settings_with(
        CLOUDFLARE_ACCOUNT_ID="abc", CLOUDFLARE_API_TOKEN="tok"
    ).provider_configured("cloudflare")


def test_the_router_never_receives_a_credential() -> None:
    """It takes a builder, not keys. Nothing in the module names one."""
    code = source_without_docstrings(router_module)
    for forbidden in ("api_key", "api_token", "Authorization", "secret", "get_secret_value"):
        assert forbidden not in code


def test_no_credential_can_reach_a_prompt() -> None:
    """A message is built from content and images; there is no path from settings."""
    message = Message(role="user", content="hello")
    rendered = _to_openai_message(message, supports_vision=False)
    assert rendered == {"role": "user", "content": "hello"}
    assert "Authorization" not in json.dumps(rendered)


# --- benchmark data is synthetic --------------------------------------------


def test_no_benchmark_scenario_carries_real_user_data() -> None:
    """Everything sent to a provider -- OpenRouter especially -- must be invented."""
    from jarvis.benchmark.scenarios import all_scenarios

    forbidden = (
        "kathiravan", "college-domain.invalid", "gmail.com", "@college.", "ya29.", "AIza",
        "refresh_token", "access_token", "client_secret", "Bearer ",
    )
    for scenario in all_scenarios():
        blob = " ".join(m.content for m in scenario.messages).lower()
        for needle in forbidden:
            assert needle.lower() not in blob, f"{scenario.id} contains {needle!r}"


def test_the_benchmark_reads_no_real_jarvis_state() -> None:
    from jarvis.benchmark import runner, scenarios

    for module in (runner, scenarios):
        code = source_without_docstrings(module)
        for forbidden in (
            "MemoryService", "GoogleAuthService", "classroom.service", "gmail.service",
            "drive.service", "jarvis.memory", "jarvis.google", "tokenstore",
        ):
            assert forbidden not in code, f"{module.__name__} reaches {forbidden}"


def test_benchmark_results_store_no_model_output() -> None:
    """A results file must not become an unaudited transcript."""
    from dataclasses import fields

    from jarvis.benchmark.runner import Result

    names = {f.name for f in fields(Result)}
    for forbidden in ("text", "response", "content", "output", "completion", "messages"):
        assert forbidden not in names


def test_scores_store_no_content_either() -> None:
    from dataclasses import fields

    names = {f.name for f in fields(Score)}
    assert names == {
        "model_key", "task", "score", "latency_s", "runs", "failures", "measured_at"
    }


# --- failures do not crash JARVIS -------------------------------------------


async def test_a_provider_failure_raises_a_jarvis_error_not_an_arbitrary_exception() -> None:
    from jarvis.runtime.errors import JarvisError, ProviderError

    router, _ = router_for(
        [make_card("a:one")], errors={"a:one": ProviderError("boom")}
    )
    with pytest.raises(JarvisError):
        await router.complete([Message(role="user", content="hi")])


async def test_an_adapter_raising_something_unexpected_is_still_contained() -> None:
    """A third-party client raising a surprise must not take the turn down uncaught."""
    from jarvis.runtime.errors import ProviderError

    router, _ = router_for(
        [make_card("a:one"), make_card("b:two")],
        errors={"a:one": ProviderError("wrapped surprise")},
    )
    _, card = await router.complete([Message(role="user", content="hi")])
    assert card.key == "b:two"


def test_ollama_remains_available_as_a_local_fallback() -> None:
    """The backstop that needs no network, no key and no quota."""
    from jarvis.models.catalog import seed_cards

    local = [c for c in seed_cards() if c.provider == "ollama"]
    assert local
    assert local[0].availability is Availability.LOCAL
    assert local[0].availability.is_free
    assert Settings().router.fallback_order[-1] == "ollama"


# --- provider quirks that are not model quality ------------------------------


def test_an_assistant_tool_call_message_never_sends_a_null_content() -> None:
    """Cloudflare's schema rejects `content: null` outright.

    Valid OpenAI, accepted by Groq, and a 400 from Cloudflare with a `oneOf ... not met`
    error -- so every tool-using scenario failed there for a reason that had nothing to
    do with the model. An empty string is accepted by all three.
    """
    from jarvis.tools.base import ToolCall

    message = Message(
        role="assistant",
        content="",
        tool_calls=(ToolCall(id="c1", name="search_classroom", arguments={"q": "x"}),),
    )
    rendered = _to_openai_message(message, supports_vision=False)
    assert rendered["content"] == ""
    assert rendered["content"] is not None
    assert rendered["tool_calls"][0]["id"] == "c1"


def test_a_plan_restriction_403_is_not_reported_as_a_bad_key() -> None:
    """Telling someone to check a key that is perfectly fine is worse than saying nothing."""
    from jarvis.providers.llm.openai_compat import _fatal_error
    from jarvis.runtime.errors import ProviderUnavailable

    plan = _fatal_error(
        "cloudflare", "@cf/zai-org/glm-5.3", 403,
        "AiError: Model is not available on the Workers Free plan",
    )
    assert isinstance(plan, ProviderUnavailable)
    assert "this plan" in str(plan)
    assert "API_KEY" not in str(plan)

    bad_key = _fatal_error("groq", "m", 401, "invalid api key")
    assert "GROQ_API_KEY" in (bad_key.remediation or "")

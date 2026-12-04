"""The Gemini adapter's translation layer, without touching the network.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_gemini_adapter.py

Only the pure translation is tested here -- our message shape to Gemini's, our JSON
Schema to Gemini's subset, and Gemini's response back to ours. That is where the bugs
actually live: a schema keyword Gemini rejects produces a 400 that says very little,
and it is worth catching in a test rather than in a conversation.

Skipped when google-genai is not installed, since it is an optional extra.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from jarvis.providers.llm.gemini import (
    _from_gemini_response,
    _simplify_schema,
    _to_gemini_contents,
)
from jarvis.providers.llm.protocol import Message
from jarvis.tools.base import ToolCall
from jarvis.tools.builtin import builtin_tools

types = pytest.importorskip("google.genai.types", reason="google-genai is an optional extra")


# --- schema simplification -------------------------------------------------


def test_unsupported_keywords_are_stripped() -> None:
    """Gemini returns a 400 on additionalProperties and default, among others."""
    simplified = _simplify_schema(
        {
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1, "default": "x"}},
            "required": ["name"],
            "additionalProperties": False,
        }
    )

    assert "additionalProperties" not in simplified
    assert "default" not in simplified["properties"]["name"]
    assert "minLength" not in simplified["properties"]["name"]


def test_meaningful_keywords_survive() -> None:
    simplified = _simplify_schema(
        {
            "type": "object",
            "description": "a thing",
            "properties": {
                "mode": {"type": "string", "enum": ["a", "b"], "description": "which"},
                "tags": {"type": "array", "items": {"type": "string", "default": "x"}},
            },
            "required": ["mode"],
        }
    )

    assert simplified["description"] == "a thing"
    assert simplified["properties"]["mode"]["enum"] == ["a", "b"]
    assert simplified["required"] == ["mode"]
    assert simplified["properties"]["tags"]["items"] == {"type": "string"}, (
        "simplification must recurse into array items"
    )


@pytest.mark.parametrize("tool", builtin_tools(), ids=lambda t: t.name)
def test_every_builtin_schema_is_accepted_by_the_sdk(tool: object) -> None:
    """The real guard: each shipped tool must survive conversion to a Gemini Schema.

    Catches a tool author adding a keyword Gemini rejects, at test time rather than in
    the middle of a conversation.
    """
    declaration = types.FunctionDeclaration(
        name=tool.name,  # type: ignore[attr-defined]
        description=tool.description,  # type: ignore[attr-defined]
        parameters=types.Schema(**_simplify_schema(tool.parameters)),  # type: ignore[attr-defined]
    )
    assert declaration.name == tool.name  # type: ignore[attr-defined]


def test_local_validation_still_enforces_the_full_schema() -> None:
    """Simplification loses constraints for Gemini, but not for us.

    The executor validates against the tool's original schema, so an argument Gemini
    was never told about is still rejected before the tool runs.
    """
    from jarvis.tools.executor import _validate

    remember = next(tool for tool in builtin_tools() if tool.name == "remember")
    assert _validate({"content": "a fact", "extra": "not allowed"}, remember.parameters)


# --- message translation ---------------------------------------------------


def test_the_system_prompt_is_hoisted_out_of_the_messages() -> None:
    """Gemini takes the system instruction out of band, not as a first message."""
    system, contents = _to_gemini_contents(
        [Message(role="system", content="be brief"), Message(role="user", content="hello")],
        types,
    )

    assert system == "be brief"
    assert len(contents) == 1
    assert contents[0].role == "user"


def test_the_assistant_role_is_renamed_to_model() -> None:
    _system, contents = _to_gemini_contents(
        [Message(role="assistant", content="Good evening.")], types
    )
    assert contents[0].role == "model"


def test_a_tool_call_round_trips_through_the_translation() -> None:
    """Signed, because that is what a call Gemini itself made looks like -- and only
    those are sent back as function calls. See the thought-signature section below."""
    _system, contents = _to_gemini_contents(
        [
            Message(
                role="assistant",
                tool_calls=(
                    ToolCall(
                        id="1", name="get_time", arguments={"tz": "UTC"}, provider_token=b"sig"
                    ),
                ),
            ),
            Message(role="tool", content="21:30", tool_name="get_time"),
        ],
        types,
    )

    assert contents[0].parts[0].function_call.name == "get_time"
    assert contents[1].parts[0].function_response.name == "get_time"


# --- response parsing ------------------------------------------------------


def test_an_empty_candidate_list_is_not_a_crash() -> None:
    """A blocked or quota-limited response has no candidates. That is a normal outcome."""

    class EmptyResponse:
        candidates: ClassVar[list[object]] = []
        usage_metadata = None

    parsed = _from_gemini_response(EmptyResponse())

    assert parsed.text == ""
    assert parsed.tool_calls == ()


def test_text_and_function_calls_are_both_extracted() -> None:
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="Checking. "),
                        types.Part(
                            function_call=types.FunctionCall(name="get_time", args={})
                        ),
                    ],
                )
            )
        ]
    )

    parsed = _from_gemini_response(response)

    assert parsed.text == "Checking."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "get_time"
    assert parsed.wants_tools is True


# --- thought signatures ----------------------------------------------------
#
# Regression guard for a bug that made every tool-using Gemini turn fail on its second
# request -- the moment a tool result went back:
#
#   400 INVALID_ARGUMENT -- "Function call is missing a thought_signature in
#   functionCall parts ... function call `default_api:get_time`, position 2"
#
# Thinking models bind reasoning state to each function call and require it back
# verbatim. The adapter was rebuilding the call from name and arguments alone, so the
# signature was dropped between the response and the next request.


def test_a_thought_signature_survives_the_response() -> None:
    """It must be captured, or there is nothing to send back."""
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(name="get_time", args={}),
                            thought_signature=b"opaque-signature",
                        )
                    ],
                )
            )
        ]
    )

    parsed = _from_gemini_response(response)

    assert parsed.tool_calls[0].provider_token == b"opaque-signature"


def test_a_thought_signature_is_sent_back_on_the_next_request() -> None:
    """And it must travel on the very part it arrived on."""
    _system, contents = _to_gemini_contents(
        [
            Message(
                role="assistant",
                tool_calls=(
                    ToolCall(
                        id="1",
                        name="get_time",
                        arguments={},
                        provider_token=b"opaque-signature",
                    ),
                ),
            )
        ],
        types,
    )

    part = contents[0].parts[0]
    assert part.function_call.name == "get_time"
    assert part.thought_signature == b"opaque-signature"


def test_two_calls_keep_their_own_signatures() -> None:
    """The API complained about "position 2", so each call carries its own."""
    _system, contents = _to_gemini_contents(
        [
            Message(
                role="assistant",
                tool_calls=(
                    ToolCall(id="1", name="get_time", arguments={}, provider_token=b"sig-a"),
                    ToolCall(id="2", name="system_info", arguments={}, provider_token=b"sig-b"),
                ),
            )
        ],
        types,
    )

    parts = contents[0].parts
    assert [p.thought_signature for p in parts] == [b"sig-a", b"sig-b"]


def test_a_call_gemini_did_not_make_is_not_handed_back_as_a_function_call() -> None:
    """Phase 10A, and a correction.

    This test previously asserted the opposite -- that an unsigned call was still sent as
    a `functionCall` part, on the reasoning that Ollama and the scripted provider set no
    signature and "that must stay valid". The live convergence benchmark showed it is
    not: Gemini answers such a request with

        400 INVALID_ARGUMENT -- "Function call is missing a thought_signature in
        functionCall parts"

    and the entire turn dies. The situation only arises one way, because an unsigned call
    can only reach *this* adapter if some other adapter produced it -- i.e. the router
    fell back mid-conversation. So the case the old test called valid was precisely the
    case that was failing in the field.

    The call is rendered as text instead. Truthful about what happened, accepted by the
    API, and no invented signature.
    """
    _system, contents = _to_gemini_contents(
        [Message(role="assistant", tool_calls=(ToolCall(id="1", name="get_time", arguments={}),))],
        types,
    )

    part = contents[0].parts[0]
    assert part.function_call is None, "an unsigned call must not be sent as one"
    assert "get_time" in part.text, "and the history must still say what was called"


def test_the_result_of_an_unsigned_call_is_rendered_as_text_too() -> None:
    """A `functionResponse` with no matching `functionCall` is the same 400 from the
    other side, so both halves of the exchange have to degrade together."""
    _system, contents = _to_gemini_contents(
        [
            Message(
                role="assistant",
                tool_calls=(ToolCall(id="1", name="run_task", arguments={"task": "tests"}),),
            ),
            Message(
                role="tool",
                content="tests exited 1",
                tool_call_id="1",
                tool_name="run_task",
            ),
        ],
        types,
    )

    assert all(p.function_call is None for c in contents for p in c.parts)
    assert all(
        getattr(p, "function_response", None) is None for c in contents for p in c.parts
    )
    assert "tests exited 1" in contents[-1].parts[0].text, "the answer still reaches it"


def test_a_signed_exchange_is_untouched_by_that() -> None:
    """The ordinary case -- a conversation that stayed on Gemini -- must be unchanged:
    every call carries a signature, so nothing degrades to text."""
    _system, contents = _to_gemini_contents(
        [
            Message(
                role="assistant",
                tool_calls=(
                    ToolCall(id="1", name="run_task", arguments={}, provider_token=b"sig"),
                ),
            ),
            Message(role="tool", content="exited 0", tool_call_id="1", tool_name="run_task"),
        ],
        types,
    )

    assert contents[0].parts[0].function_call.name == "run_task"
    assert contents[0].parts[0].thought_signature == b"sig"
    assert contents[1].parts[0].function_response is not None


def test_thinking_summaries_are_not_spoken_aloud() -> None:
    """A thought part is reasoning, not an answer.

    Without this the assistant reads its own deliberation out through Piper, which is
    both wrong and slow.
    """
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="The user wants the time. Let me check.", thought=True),
                        types.Part(text="It is half past nine."),
                    ],
                )
            )
        ]
    )

    parsed = _from_gemini_response(response)

    assert parsed.text == "It is half past nine."


# --- transient-failure retry --------------------------------------------------
#
# gemini-flash-latest returns 503 under load often enough that a single unlucky
# request fails a turn -- and the identical prompt then works seconds later, which
# reads as a prompt-specific bug. complete() retries the transient cases.


class _FlakeyClient:
    """A stand-in google-genai client whose generate_content fails N times first."""

    def __init__(self, failures: list[Exception], success: object) -> None:
        self._failures = list(failures)
        self._success = success
        self.calls = 0

        client = self

        class _Models:
            async def generate_content(self, *, model, contents, config):
                client.calls += 1
                if client._failures:
                    raise client._failures.pop(0)
                return client._success

        class _Aio:
            models = _Models()

        self.aio = _Aio()


class _ApiError(Exception):
    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


def _one_part_response(text: str) -> object:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text=text)])
            )
        ]
    )


def _llm_with_client(client: object):
    from jarvis.providers.llm.gemini import GeminiLLM

    llm = GeminiLLM.__new__(GeminiLLM)
    llm.model = "gemini-flash-latest"
    llm._temperature = 0.4
    llm._max_output_tokens = 512
    llm._client = client
    return llm


async def test_a_503_is_retried_and_then_succeeds(monkeypatch) -> None:
    import jarvis.providers.llm.gemini as gem

    monkeypatch.setattr(gem.asyncio, "sleep", _instant_sleep)
    client = _FlakeyClient(
        failures=[_ApiError("503 UNAVAILABLE. model is overloaded", code=503)],
        success=_one_part_response("A Roman walks into a bar."),
    )
    llm = _llm_with_client(client)

    result = await llm.complete([Message(role="user", content="Tell me a joke.")])

    assert client.calls == 2, "should have retried once"
    assert result.text == "A Roman walks into a bar."


async def test_a_500_internal_is_retried(monkeypatch) -> None:
    import jarvis.providers.llm.gemini as gem

    monkeypatch.setattr(gem.asyncio, "sleep", _instant_sleep)
    client = _FlakeyClient(
        failures=[_ApiError("500 INTERNAL", code=500)],
        success=_one_part_response("ok"),
    )
    llm = _llm_with_client(client)
    await llm.complete([Message(role="user", content="hi")])
    assert client.calls == 2


async def test_persistent_503_gives_up_after_the_cap(monkeypatch) -> None:
    import jarvis.providers.llm.gemini as gem
    from jarvis.runtime.errors import ProviderError

    monkeypatch.setattr(gem.asyncio, "sleep", _instant_sleep)
    client = _FlakeyClient(
        failures=[_ApiError("503 UNAVAILABLE", code=503)] * 10,
        success=_one_part_response("never reached"),
    )
    llm = _llm_with_client(client)

    with pytest.raises(ProviderError):
        await llm.complete([Message(role="user", content="Tell me a joke.")])
    assert client.calls == gem._MAX_ATTEMPTS


async def test_a_400_is_not_retried(monkeypatch) -> None:
    import jarvis.providers.llm.gemini as gem
    from jarvis.runtime.errors import ProviderError

    monkeypatch.setattr(gem.asyncio, "sleep", _instant_sleep)
    client = _FlakeyClient(
        failures=[_ApiError("400 INVALID_ARGUMENT: bad schema", code=400)] * 5,
        success=_one_part_response("x"),
    )
    llm = _llm_with_client(client)

    with pytest.raises(ProviderError):
        await llm.complete([Message(role="user", content="hi")])
    assert client.calls == 1, "a 400 must fail on the first attempt"


async def test_a_daily_quota_429_is_not_retried(monkeypatch) -> None:
    import jarvis.providers.llm.gemini as gem
    from jarvis.runtime.errors import ProviderError

    monkeypatch.setattr(gem.asyncio, "sleep", _instant_sleep)
    client = _FlakeyClient(
        failures=[_ApiError("429 RESOURCE_EXHAUSTED. Please retry in 54.0s", code=429)] * 5,
        success=_one_part_response("x"),
    )
    llm = _llm_with_client(client)

    with pytest.raises(ProviderError):
        await llm.complete([Message(role="user", content="Tell me a joke.")])
    assert client.calls == 1, "a 54s quota wall is not worth sitting on"


async def test_a_burst_429_with_a_short_delay_is_retried(monkeypatch) -> None:
    import jarvis.providers.llm.gemini as gem

    monkeypatch.setattr(gem.asyncio, "sleep", _instant_sleep)
    client = _FlakeyClient(
        failures=[_ApiError("429 RESOURCE_EXHAUSTED. Please retry in 3s", code=429)],
        success=_one_part_response("ok"),
    )
    llm = _llm_with_client(client)
    await llm.complete([Message(role="user", content="hi")])
    assert client.calls == 2


async def _instant_sleep(_seconds: float) -> None:
    return None

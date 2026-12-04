"""F-8: the direct loop offers the tools a request is about, and all of them when unsure.

    .venv\\Scripts\\python.exe -m pytest tests/test_toolset_selection.py -q

Every direct-path model call carried all 66 schemas -- 44,439 characters, ~11,100 tokens
-- on every iteration of every turn, including "what time is it?". The planned path never
had this problem: a task contract already narrows what each step is shown. The narrowing
existed and had simply never been applied to the other route.

The half of this that matters is not the saving. It is that **filtering is not a
boundary**: a model that names a tool it was not offered reaches `ToolExecutor` exactly as
it would have, and is confirmed or refused on exactly the same terms. If hiding a schema
could revoke authority, then authority could be regained by asking differently, and the
whole thing would be theatre. The last section here is the one that would matter if it
ever broke.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.context import ContextBuilder
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.agent.toolset import domains_for, select_tools
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.capability import Capability
from jarvis.core.tasks.service import _tool_capabilities
from jarvis.memory.working import WorkingMemory
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import ToolCall
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_all(builtin_tools(include_memory=True))
    return reg


@pytest.fixture(scope="module")
def schemas(registry: ToolRegistry) -> list[dict[str, Any]]:
    return registry.schemas()


@pytest.fixture(scope="module")
def caps(registry: ToolRegistry) -> dict[str, Capability]:
    return _tool_capabilities(registry)


def code_only(obj: object) -> str:
    """Source with every docstring removed, so prose does not trip a keyword search
    that is really about the code. Same helper as `test_streaming_architecture`."""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))  # type: ignore[arg-type]
    for node in ast.walk(tree):
        if not isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def names(selected: list[dict[str, Any]] | None) -> set[str]:
    out = set()
    for schema in selected or []:
        name = schema.get("name") or schema.get("function", {}).get("name")
        if name:
            out.add(str(name))
    return out


# --- representative requests reach the tools they need -----------------------------


@pytest.mark.parametrize(
    ("request_text", "must_offer"),
    [
        ("read my notes.txt file", {"read_file", "list_directory", "find_files"}),
        ("delete the old draft file", {"delete_file", "read_file"}),
        ("open the website and click the login button", {"browser_navigate", "browser_click"}),
        ("any unread email from my teacher?", {"gmail_search", "gmail_get_message"}),
        ("what's on my calendar tomorrow?", {"calendar_list_events"}),
        ("which assignments are due this week?", {"classroom_get_pending_assignments"}),
        ("find the spreadsheet in my drive", {"drive_search"}),
        ("remember that I prefer Celsius", {"remember"}),
        ("launch the calculator app", {"open_application"}),
        ("run the tests", {"run_command", "run_task"}),
    ],
)
def test_a_request_is_offered_the_tools_it_is_about(
    request_text: str,
    must_offer: set[str],
    schemas: list[dict[str, Any]],
    caps: dict[str, Capability],
) -> None:
    offered = names(select_tools(request_text, schemas, caps))
    missing = must_offer - offered
    assert not missing, f"{request_text!r} was not offered {sorted(missing)}"


@pytest.mark.parametrize(
    "request_text",
    [
        "read my notes.txt file",
        "what's on my calendar tomorrow?",
        "launch the calculator app",
        "remember that I prefer Celsius",
    ],
)
def test_the_core_tools_are_always_offered(
    request_text: str, schemas: list[dict[str, Any]], caps: dict[str, Capability]
) -> None:
    """The clock, the machine's own stats, and what JARVIS already knows. Almost any
    request can turn out to depend on something the user said before."""
    offered = names(select_tools(request_text, schemas, caps))
    assert {"get_time", "system_info", "recall", "list_memories"} <= offered


def test_a_focused_request_is_meaningfully_smaller(
    schemas: list[dict[str, Any]], caps: dict[str, Capability]
) -> None:
    full = len(json.dumps(schemas))
    narrowed = len(json.dumps(select_tools("what's on my calendar tomorrow?", schemas, caps)))
    assert narrowed < full / 2, f"expected a real saving, got {narrowed} of {full}"


# --- ambiguity resolves toward capability -------------------------------------------


@pytest.mark.parametrize(
    "request_text",
    [
        "hello, how are you?",
        "do the thing with the stuff",
        "summarise the plot of Hamlet",
        "",
        "?????",
        "können Sie mir helfen",
    ],
)
def test_an_unrecognised_request_is_offered_everything(
    request_text: str, schemas: list[dict[str, Any]], caps: dict[str, Capability]
) -> None:
    """The failure direction that matters. An assistant that quietly lacks a capability
    is worse than one that spends tokens, and much harder to notice."""
    assert names(select_tools(request_text, schemas, caps)) == names(schemas)


def test_a_missing_capability_map_disables_filtering(
    schemas: list[dict[str, Any]]
) -> None:
    """Nothing here can tell a Gmail tool from a file tool without the map, so filtering
    on it would be guessing."""
    assert select_tools("read my notes file", schemas, {}) == schemas


def test_an_unclassified_tool_is_offered_rather_than_hidden(
    schemas: list[dict[str, Any]], caps: dict[str, Capability]
) -> None:
    """A metadata gap must not quietly remove a capability the user has."""
    partial = dict(caps)
    partial.pop("read_file")
    offered = names(select_tools("what's on my calendar tomorrow?", schemas, partial))
    assert "read_file" in offered


def test_a_map_that_matches_nothing_falls_back_to_everything(
    schemas: list[dict[str, Any]]
) -> None:
    """If the map and the registry disagree completely, an empty tool list would turn
    every request into a conversation. The fallback is the full list."""
    nonsense = {"not_a_real_tool": Capability.BASICS}
    assert select_tools("read my notes file", schemas, nonsense) == schemas


def test_no_schemas_is_passed_through(caps: dict[str, Capability]) -> None:
    assert select_tools("read my notes file", None, caps) is None
    assert select_tools("read my notes file", [], caps) == []


# --- the filter is deterministic and JARVIS-owned -------------------------------------


def test_the_same_request_always_selects_the_same_domains() -> None:
    text = "check my email and my calendar"
    assert domains_for(text) == domains_for(text) == {"mail", "calendar"}


def test_matching_is_on_whole_words_not_substrings() -> None:
    """"reduce" must not select files by containing "read", and "scandal" must not
    select anything by containing "scan"."""
    assert "files" not in domains_for("reduce the noise")
    assert domains_for("scandalous") == set()


def test_tool_descriptions_are_not_consulted() -> None:
    """A tool must not be able to advertise its way into a request. The selection reads
    the user's words and the capability map -- never anything a tool says about itself.

    Checked against the code with docstrings removed, since the prose explaining *why*
    descriptions are not read would otherwise trip a search for the word.
    """
    from jarvis.core.agent import toolset

    source = code_only(toolset)
    # Access patterns, not words: "registry" appears in a log line about falling back to
    # the full registry, which is the opposite of reaching into one.
    for forbidden in ("description", "registry.", "ToolRegistry", ".execute(", "tool."):
        assert forbidden not in source, f"toolset reads {forbidden}"


def test_the_selector_never_calls_a_model() -> None:
    from jarvis.core.agent import toolset

    source = code_only(toolset)
    assert "llm" not in source.lower()
    assert "await " not in source
    assert "async def" not in source


def test_the_loop_still_cannot_reach_the_registry() -> None:
    """The map is handed in by the composition root. A loop that could look a tool up is
    one step from a loop that could call one."""
    import inspect

    from jarvis.core.agent import loop as loop_module

    source = inspect.getsource(loop_module)
    assert "registry.get(" not in source


# --- filtering is not a boundary -------------------------------------------------------


async def test_a_tool_that_was_not_offered_is_still_fully_gated(settings: Settings) -> None:
    """The security property. A model that names an unshown consequential tool reaches
    exactly the gate it always would -- it is neither silently allowed nor silently
    dropped, and the human is still asked."""
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    schemas = registry.schemas()
    caps = _tool_capabilities(registry)

    # A calendar question is not offered `delete_file`.
    offered = names(select_tools("what's on my calendar tomorrow?", schemas, caps))
    assert "delete_file" not in offered

    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings, answers=[False])

    from jarvis.tools.base import ToolContext

    result = await executor.execute(
        ToolCall(id="c1", name="delete_file", arguments={"path": "x.txt"}),
        ToolContext(session_id="s", settings=settings),
    )

    assert not result.ok
    assert "refused" in result.content.lower() or "declined" in result.content.lower(), (
        "the unshown tool must reach the broker, not be silently dropped or silently run"
    )


async def test_naming_a_hidden_tool_does_not_widen_anything(settings: Settings) -> None:
    """Approving it is still the human's decision, and the risk is still the tool's own
    -- being unlisted neither raises nor lowers it."""
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings, answers=[True])

    from jarvis.tools.base import ToolContext

    result = await executor.execute(
        ToolCall(id="c1", name="delete_file", arguments={"path": "nope.txt"}),
        ToolContext(session_id="s", settings=settings),
    )

    # Approved, then refused by the sandbox -- which is the point: the layer that stops
    # this is the sandbox, not the schema list.
    assert result.approval == "granted"


def test_filtering_is_documented_as_not_a_boundary() -> None:
    """Pinned as prose because the next person to read this module needs to know it
    before they are tempted to rely on it."""
    import inspect

    from jarvis.core.agent import toolset

    doc = inspect.getdoc(toolset) or ""
    assert "not a security boundary" in doc.lower()


# --- the other routes are untouched -------------------------------------------------


def test_the_route_decision_sees_the_unfiltered_registry() -> None:
    """The route a request takes must not depend on how many tools matched its wording."""
    import inspect

    from jarvis.core.agent import loop as loop_module

    source = inspect.getsource(loop_module.AgentLoop.run)
    route_at = source.index("decide_route(")
    select_at = source.index("select_tools(")
    assert route_at < select_at, "routing must be decided before any narrowing"
    assert "select_tools" not in source[:route_at]


def test_the_planner_and_coordinator_are_given_the_full_list() -> None:
    """A planned task is bounded by its contract, which does its own narrowing; the
    assignment coordinator needs the whole list to decide what it is looking at."""
    import inspect

    from jarvis.core.agent import loop as loop_module

    source = inspect.getsource(loop_module.AgentLoop.run)
    assert "select_tools(user_text, schemas, self._tool_capabilities)" in source
    assert source.count("select_tools(") == 1, (
        "only the direct loop is narrowed"
    )


async def test_a_narrowed_turn_still_answers(settings: Settings, registry: ToolRegistry) -> None:
    """End to end through the real loop: a filtered turn is an ordinary turn."""

    class CalendarLLM:
        supports_tools = True
        supports_vision = False
        name = model = "cal"

        def __init__(self) -> None:
            self.offered: list[set[str]] = []

        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            self.offered.append(names(tools))
            return LLMResponse(text="Nothing tomorrow.")

    llm = CalendarLLM()
    audit = AuditLog(store=None, jsonl_path=None)
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, settings),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
        tool_capabilities=_tool_capabilities(registry),
    )

    result = await agent.run("what's on my calendar tomorrow?", "s1")

    assert result.ok and "Nothing tomorrow." in result.text
    assert llm.offered, "the model was called"
    assert "calendar_list_events" in llm.offered[0]
    assert "gmail_search" not in llm.offered[0], "the narrowing actually reached the model"


async def test_a_turn_with_no_capability_map_offers_everything(
    settings: Settings, registry: ToolRegistry
) -> None:
    """Every caller that predates this -- and every test -- keeps the old behaviour."""

    class Recorder:
        supports_tools = True
        supports_vision = False
        name = model = "rec"

        def __init__(self) -> None:
            self.offered: list[set[str]] = []

        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            self.offered.append(names(tools))
            return LLMResponse(text="ok")

    llm = Recorder()
    audit = AuditLog(store=None, jsonl_path=None)
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, settings),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
    )

    await agent.run("what's on my calendar tomorrow?", "s1")

    assert llm.offered[0] == names(registry.schemas())

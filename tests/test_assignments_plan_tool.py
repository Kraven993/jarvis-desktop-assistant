r"""Phase 13: the ``assignment_plan`` tool end to end, over a fake Classroom API.

    .venv\Scripts\python.exe -m pytest tests/test_assignments_plan_tool.py -q

Uses the same real ``ClassroomService`` over a fake ``ClassroomApi`` that
``tests/test_classroom_views.py`` (Phase 12) already established -- the tool's own
``_classroom()`` helper does a strict ``isinstance(x, ClassroomService)`` check, so a
loosely duck-typed fake (as ``test_assignments_e2e.py``'s ``FakeClassroom`` uses for the
coordinator, which has no such check) will not do here; this needs the real class,
genuinely backed by a fake API client underneath it.

The model is scripted for both calls the tool makes (``understand``, then
``propose_plan``), keyed off which system prompt each call actually uses.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.classroom.service import ClassroomService
from jarvis.google.service import GoogleAuthService
from jarvis.memory.store import MemoryStore
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.assignments import AssignmentPlanTool
from tests.test_classroom_service import NOW, FakeApi, _course, _sub, _work

UNDERSTOOD = json.dumps(
    {
        "objective": "Design and implement a hash table",
        "deliverables": ["hashtable.py", "test_hashtable.py"],
        "explicit_requirements": ["O(1) average lookup"],
        "constraints": [],
        "rubric": [],
        "required_format": "",
        "language": "Python",
        "questions": [],
        "resources": [],
        "ambiguities": [],
        "missing_info": [],
    }
)

PLAN = json.dumps(
    {
        "steps": [
            {"objective": "Design the bucket layout", "expected_output": "a design note",
             "is_action": False, "requirement": "", "depends_on": []},
            {"objective": "Write hashtable.py", "expected_output": "hashtable.py",
             "is_action": True, "requirement": "O(1) average lookup", "depends_on": [1]},
        ],
        "notes": "",
    }
)


class FakePlanningLLM:
    """Answers `understand`'s call, then `propose_plan`'s, by system-prompt content."""

    name = model = "fake"
    supports_tools = True
    supports_vision = False

    def __init__(self, understood: str = UNDERSTOOD, plan: str = PLAN) -> None:
        self._understood = understood
        self._plan = plan
        self.calls: list[tuple[list[Message], Any]] = []

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.calls.append((list(messages), tools))
        system = messages[0].content if messages else ""
        if "assignment-analysis component" in system:
            return LLMResponse(text=self._understood)
        if "assignment-planning component" in system:
            return LLMResponse(text=self._plan)
        return LLMResponse(text="{}")


def _with_description(work: dict[str, Any], description: str) -> dict[str, Any]:
    """`_work()` (built for `test_classroom_service.py`'s own due-date/status focus)
    never sets a description -- without one, `understand()` short-circuits on an
    empty brief before ever calling the model. Every assignment these tests actually
    analyse needs real instruction text."""
    work["description"] = description
    return work


def _sample_api() -> FakeApi:
    """Two courses, three assignments -- enough to exercise resolve, ambiguity, and
    course-scoped lookup, over the same fake API `test_classroom_service.py` uses."""
    return FakeApi(
        [_course("c1", "Data Structures"), _course("c2", "Algorithms")],
        {
            "c1": [
                _with_description(
                    _work("c1", "w1", "Hash Table Assignment"),
                    "Implement a hash table with O(1) average lookup.",
                ),
            ],
            "c2": [
                _with_description(
                    _work("c2", "w2", "Sorting Assignment"), "Implement quicksort.",
                ),
                # Same title as w1, different course -- Phase 12's duplicate-title
                # control, reused here for the tool layer.
                _with_description(
                    _work("c2", "w3", "Hash Table Assignment"),
                    "A different hash table assignment, for Algorithms.",
                ),
            ],
        },
        {
            "c1": [_sub("c1", "w1", "CREATED")],
            "c2": [_sub("c2", "w2", "CREATED"), _sub("c2", "w3", "CREATED")],
        },
    )


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-test")
    settings.google.classroom.timezone = "Asia/Kolkata"
    settings.google.classroom.cache_ttl_s = 0
    return settings


def _service(settings: Settings, api: FakeApi) -> ClassroomService:
    auth = GoogleAuthService(settings, store=MemoryStore(":memory:"))
    return ClassroomService(auth, settings, api=api, clock=lambda: NOW)


def _ctx(settings: Settings, api: FakeApi, llm: Any = None) -> ToolContext:
    extras: dict[str, Any] = {"classroom_service": _service(settings, api)}
    if llm is not None:
        extras["llm"] = llm
    return ToolContext(session_id="s", settings=settings, extras=extras)


async def test_resolves_by_reference_and_produces_a_plan(configured: Settings) -> None:
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"reference": "the sorting assignment"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is True
    assert result.data["coursework_id"] == "w2"
    assert len(result.data["steps"]) == 2
    assert result.data["steps"][1]["depends_on"] == ["s1"]
    assert "This is a proposed plan only" in result.content


async def test_accepts_exact_course_and_coursework_ids(configured: Settings) -> None:
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"course_id": "c1", "coursework_id": "w1"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["title"] == "Hash Table Assignment"
    assert result.data["course_id"] == "c1"


async def test_duplicate_titles_in_different_courses_are_kept_separate(
    configured: Settings,
) -> None:
    """w1 and w3 share a title but not a course id -- an exact-id lookup for w3 must
    not accidentally resolve to w1."""
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"course_id": "c2", "coursework_id": "w3"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["course_id"] == "c2"
    assert result.data["coursework_id"] == "w3"


async def test_ambiguous_reference_asks_rather_than_guessing(configured: Settings) -> None:
    """"hash table assignment" alone matches two different courses equally -- the tool
    must surface candidates, not silently pick one."""
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"reference": "the hash table assignment"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is False
    assert result.data.get("ambiguous") is True
    assert "which one" in result.content.lower()


async def test_a_reference_that_names_the_course_disambiguates(configured: Settings) -> None:
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"reference": "the hash table assignment in data structures"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is True
    assert result.data["course_id"] == "c1"


async def test_no_match_says_so_without_fabricating(configured: Settings) -> None:
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"reference": "the underwater basket weaving project"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is False
    assert "nothing matched" in result.content.lower()


async def test_wrong_course_id_pairing_is_not_found(configured: Settings) -> None:
    """w1 belongs to c1, not c2 -- pairing it with the wrong course must fail cleanly,
    never fall back to a different, unasked-for assignment."""
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"course_id": "c2", "coursework_id": "w1"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert not result.ok
    assert "no such assignment" in result.content.lower()


async def test_missing_reference_and_ids_is_a_clean_failure(configured: Settings) -> None:
    tool = AssignmentPlanTool()
    result = await tool.execute({}, _ctx(configured, _sample_api(), FakePlanningLLM()))
    assert not result.ok


async def test_no_llm_available_fails_cleanly(configured: Settings) -> None:
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"course_id": "c1", "coursework_id": "w1"}, _ctx(configured, _sample_api())
    )
    assert not result.ok
    assert "no language model" in result.content.lower()


async def test_disabled_classroom_says_so(configured: Settings) -> None:
    configured.google.classroom.enabled = False
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"course_id": "c1", "coursework_id": "w1"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert not result.ok
    assert "switched off" in result.content


async def test_both_model_calls_offer_no_tools(configured: Settings) -> None:
    llm = FakePlanningLLM()
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"course_id": "c1", "coursework_id": "w1"}, _ctx(configured, _sample_api(), llm)
    )
    assert result.ok
    assert len(llm.calls) == 2
    for _messages, tools in llm.calls:
        assert tools is None


async def test_the_plan_never_claims_the_work_is_done(configured: Settings) -> None:
    tool = AssignmentPlanTool()
    result = await tool.execute(
        {"course_id": "c1", "coursework_id": "w1"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert "Nothing has been written, run, submitted or turned in." in result.content

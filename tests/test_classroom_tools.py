"""The classroom_* tools, through the real executor, and the read-only guarantee.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_classroom_tools.py

The read-only tests are not decoration. They are the thing that makes "JARVIS cannot
submit your homework" a property of the code rather than a promise in a document.
"""

from __future__ import annotations

import inspect
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.core.agent.context import frame_tool_result
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.google.classroom.errors import ClassroomAuthorizationRequired, ClassroomError
from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
from jarvis.google.classroom.service import ClassroomService
from jarvis.google.service import GoogleAuthService
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.classroom import classroom_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor
from tests.test_classroom_service import NOW, FakeApi, _course, _sub, _work

#: The Classroom mutations that must not exist here, as they are actually named.
#: Precise rather than loose -- "assign" would match the noun in
#: "pending_assignments", which is a read.
WRITE_VERBS = (
    "create", "patch", "update", "delete", "turnin", "turn_in", "reclaim",
    "modifyattachments", "modify_attachments", "grade", "submit_", "announce",
)


def _ctx(settings: Settings, service: ClassroomService | None = None) -> ToolContext:
    extras = {"classroom_service": service} if service else {}
    return ToolContext(session_id="cls", settings=settings, extras=extras)


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr("GOCSPX-x")
    settings.google.classroom.timezone = "Asia/Kolkata"
    settings.google.classroom.cache_ttl_s = 0
    return settings


def _service(settings: Settings, api: FakeApi) -> ClassroomService:
    auth = GoogleAuthService(settings, store=MemoryStore(":memory:"))
    return ClassroomService(auth, settings, api=api, clock=lambda: NOW)


def _tool(name: str) -> Any:
    return next(t for t in classroom_tools() if t.name == name)


def _sample_api() -> FakeApi:
    return FakeApi(
        [_course("c1", "Physics", "ACTIVE"), _course("c2", "Maths", "ACTIVE")],
        {
            "c1": [
                _work("c1", "w1", "Kinematics", due=(2026, 9, 12), time_of_day=(18, 30)),
                _work("c1", "w2", "Old lab", due=(2026, 9, 1)),
            ],
            "c2": [_work("c2", "w3", "Algebra", due=(2026, 9, 11))],
        },
        {
            "c1": [_sub("c1", "w1", "CREATED"), _sub("c1", "w2", "CREATED")],
            "c2": [_sub("c2", "w3", "TURNED_IN")],
        },
    )


# --- read-only, structurally ---------------------------------------------


def test_no_tool_name_suggests_a_write() -> None:
    for tool in classroom_tools():
        lowered = tool.name.lower()
        for verb in WRITE_VERBS:
            assert verb not in lowered, f"{tool.name} looks like a write tool"


def test_the_api_protocol_declares_only_reads() -> None:
    """The single boundary where googleapiclient lives. Five methods, all reads."""
    from jarvis.google.classroom.api import ClassroomApi, GoogleClassroomApi

    for cls in (ClassroomApi, GoogleClassroomApi):
        public = [
            name
            for name, _ in inspect.getmembers(cls, callable)
            if not name.startswith("_")
        ]
        for name in public:
            assert name.startswith(("list_", "get_")), f"{cls.__name__}.{name} is not a read"


def test_the_api_layer_contains_no_write_call() -> None:
    """A grep-level guarantee: the source must not reference a mutating method."""
    from pathlib import Path

    source = Path(
        inspect.getfile(__import__("jarvis.google.classroom.api", fromlist=["x"]))
    ).read_text(encoding="utf-8")
    # Strip the docstring, which names the forbidden methods precisely to say they
    # are absent.
    body = source.split('"""', 2)[-1]
    for call in (".create(", ".patch(", ".delete(", ".turnIn(", ".reclaim(",
                 ".return_(", ".modifyAttachments("):
        assert call not in body, f"the API layer calls {call}"


def test_only_read_only_scopes_are_requested() -> None:
    from jarvis.google.classroom.scopes import assert_read_only

    assert_read_only()
    for scope in CLASSROOM_READONLY_SCOPES:
        assert scope.endswith(".readonly")
        assert "students" not in scope  # never the teacher variant


def test_a_write_scope_cannot_be_smuggled_in() -> None:
    from jarvis.google.classroom.scopes import assert_read_only

    for bad in (
        "https://www.googleapis.com/auth/classroom.courses",
        "https://www.googleapis.com/auth/classroom.coursework.me",
        "https://www.googleapis.com/auth/classroom.coursework.students.readonly",
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/gmail.readonly",
    ):
        with pytest.raises(ValueError):
            assert_read_only((bad,))


def test_the_only_student_identifier_is_me() -> None:
    """Another student's submissions are structurally unreachable."""
    from jarvis.google.classroom.api import ME, GoogleClassroomApi

    assert ME == "me"
    for method in (GoogleClassroomApi.list_courses, GoogleClassroomApi.list_submissions):
        params = inspect.signature(method).parameters
        assert "user_id" not in params and "student_id" not in params


# --- risk levels ----------------------------------------------------------


def test_risk_levels_follow_the_existing_conventions() -> None:
    """Reads, so LOW; listing class names is SAFE. None are CONFIRM."""
    by_name = {t.name: t.risk for t in classroom_tools()}
    assert by_name == {
        "classroom_list_courses": RiskLevel.SAFE,
        "classroom_list_coursework": RiskLevel.LOW,
        "classroom_get_coursework": RiskLevel.LOW,
        "classroom_get_my_submission": RiskLevel.LOW,
        "classroom_get_pending_assignments": RiskLevel.LOW,
        "classroom_list_assignments": RiskLevel.LOW,
    }


def test_schemas_forbid_unknown_arguments() -> None:
    for tool in classroom_tools():
        assert tool.parameters.get("additionalProperties") is False, tool.name


def test_no_tool_accepts_a_url_or_a_user_id() -> None:
    """The model supplies ids and filters, never an API address or another student."""
    for tool in classroom_tools():
        props = tool.parameters.get("properties", {})
        for name in props:
            assert "url" not in name.lower()
            assert "user" not in name.lower()
            assert "student" not in name.lower()


# --- behaviour ------------------------------------------------------------


async def test_list_courses(configured: Settings) -> None:
    result = await _tool("classroom_list_courses").execute(
        {}, _ctx(configured, _service(configured, _sample_api()))
    )
    assert result.ok
    assert "Physics" in result.content
    assert {c["course_id"] for c in result.data["courses"]} == {"c1", "c2"}


async def test_list_courses_when_there_are_none(configured: Settings) -> None:
    result = await _tool("classroom_list_courses").execute(
        {}, _ctx(configured, _service(configured, FakeApi([])))
    )
    assert result.ok
    assert result.data["courses"] == []


async def test_list_coursework_shows_status(configured: Settings) -> None:
    result = await _tool("classroom_list_coursework").execute(
        {"course_id": "c1"}, _ctx(configured, _service(configured, _sample_api()))
    )
    assert result.ok
    statuses = {a["status"] for a in result.data["assignments"]}
    assert statuses == {"pending", "missing"}


def test_list_coursework_declares_the_follow_up_identifiers() -> None:
    """`_payload()` puts these ids in `data` -- this is what actually shows them to
    the model (Phase 15)."""
    assert _tool("classroom_list_coursework").result_identifiers == (
        "course_id",
        "coursework_id",
    )


async def test_get_coursework_declares_no_result_identifiers_of_its_own(
    configured: Settings,
) -> None:
    """It already receives exact ids as arguments; it has no *list* to disambiguate
    within, so it declares nothing here -- this framing change must not touch it."""
    assert _tool("classroom_get_coursework").result_identifiers == ()


async def test_list_courses_framing_is_unaffected_by_this_change(configured: Settings) -> None:
    """A tool that declares nothing here shows only `content`, exactly as before --
    the framing change must not leak `data` for a tool that never opted in."""
    result = await _tool("classroom_list_courses").execute(
        {}, _ctx(configured, _service(configured, _sample_api()))
    )
    assert result.ok
    tool = _tool("classroom_list_courses")
    framed = frame_tool_result("classroom_list_courses", result, tool.result_identifiers)
    assert framed.count("--- BEGIN TOOL OUTPUT") == 1
    assert "Identifiers for a follow-up" not in framed


async def test_list_coursework_framed_result_lets_a_follow_up_get_coursework_succeed(
    configured: Settings,
) -> None:
    """The Phase 15 live-run failure, closed: a model reading the *framed* tool output
    -- not just its human-readable content -- has the real ids for every listed
    assignment, and a follow-up classroom_get_coursework call built from them succeeds,
    instead of falling back to the assignment's title (the exact failure observed)."""
    service = _service(configured, _sample_api())
    list_tool = _tool("classroom_list_coursework")
    listed = await list_tool.execute({"course_id": "c1"}, _ctx(configured, service))
    assert listed.ok
    assert len(listed.data["assignments"]) == 2  # w1 and w2, both in c1

    framed = frame_tool_result(
        "classroom_list_coursework", listed, list_tool.result_identifiers
    )
    # Neither id appears anywhere in the human-readable content itself...
    assert "w1" not in listed.content and "w2" not in listed.content
    # ...but both are now visible in the framed output the model actually reads.
    for item in listed.data["assignments"]:
        assert f"course_id={item['course_id']!r}" in framed
        assert f"coursework_id={item['coursework_id']!r}" in framed

    coursework_id = listed.data["assignments"][1]["coursework_id"]
    followed_up = await _tool("classroom_get_coursework").execute(
        {"course_id": "c1", "coursework_id": coursework_id},
        _ctx(configured, service),
    )
    assert followed_up.ok


async def test_get_coursework_returns_the_full_instructions(configured: Settings) -> None:
    api = _sample_api()
    api._coursework["c1"][0]["description"] = "Solve every problem, show working."
    api._coursework["c1"][0]["materials"] = [
        {"link": {"url": "https://example.com/sheet", "title": "Worksheet"}}
    ]
    result = await _tool("classroom_get_coursework").execute(
        {"course_id": "c1", "coursework_id": "w1"},
        _ctx(configured, _service(configured, api)),
    )
    assert result.ok
    assert "show working" in result.content
    assert "Worksheet" in result.content
    assert "cannot open these yet" in result.content  # honest about Drive


async def test_get_coursework_for_a_missing_id(configured: Settings) -> None:
    result = await _tool("classroom_get_coursework").execute(
        {"course_id": "c1", "coursework_id": "nope"},
        _ctx(configured, _service(configured, _sample_api())),
    )
    assert result.ok is False


async def test_get_my_submission_reports_turned_in(configured: Settings) -> None:
    result = await _tool("classroom_get_my_submission").execute(
        {"course_id": "c2", "coursework_id": "w3"},
        _ctx(configured, _service(configured, _sample_api())),
    )
    assert result.ok
    assert result.data["handed_in"] is True
    assert "turned in" in result.content


async def test_get_my_submission_when_there_is_none(configured: Settings) -> None:
    api = FakeApi([_course("c1", "P")], {"c1": [_work("c1", "w1", "T")]}, {"c1": []})
    result = await _tool("classroom_get_my_submission").execute(
        {"course_id": "c1", "coursework_id": "w1"}, _ctx(configured, _service(configured, api))
    )
    assert result.ok
    assert result.data["submission"] is None


async def test_pending_assignments_is_sorted_and_counted(configured: Settings) -> None:
    result = await _tool("classroom_get_pending_assignments").execute(
        {}, _ctx(configured, _service(configured, _sample_api()))
    )
    assert result.ok
    titles = [a["title"] for a in result.data["assignments"]]
    # Overdue first, then the one due in two days. Algebra is TURNED_IN, so it is not
    # outstanding and does not appear at all.
    assert titles == ["Old lab", "Kinematics"]
    assert result.data["overdue_count"] == 1
    assert "Algebra" not in titles


async def test_pending_assignments_within_a_window(configured: Settings) -> None:
    result = await _tool("classroom_get_pending_assignments").execute(
        {"within_days": 1}, _ctx(configured, _service(configured, _sample_api()))
    )
    titles = [a["title"] for a in result.data["assignments"]]
    assert "Kinematics" not in titles  # due in two days


async def test_pending_when_nothing_is_outstanding(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "Done", due=(2026, 9, 12))]},
        {"c1": [_sub("c1", "w1", "TURNED_IN")]},
    )
    result = await _tool("classroom_get_pending_assignments").execute(
        {}, _ctx(configured, _service(configured, api))
    )
    assert result.ok
    assert result.data["assignments"] == []
    assert "Nothing" in result.content


# --- failure paths --------------------------------------------------------


async def test_a_disabled_integration_says_so(configured: Settings) -> None:
    configured.google.classroom.enabled = False
    result = await _tool("classroom_list_courses").execute({}, _ctx(configured))
    assert result.ok is False
    assert "switched off" in result.content


async def test_google_disabled_also_disables_classroom(configured: Settings) -> None:
    configured.google.enabled = False
    result = await _tool("classroom_list_courses").execute({}, _ctx(configured))
    assert result.ok is False


async def test_missing_authorization_is_a_clean_result_with_the_fix(
    configured: Settings,
) -> None:
    class Unauthorised(ClassroomService):
        async def list_courses(self, *, active_only: bool = True) -> Any:
            raise ClassroomAuthorizationRequired(
                "Classroom access has not been granted.",
                remediation="Run `jarvis classroom login`.",
            )

    service = Unauthorised(
        GoogleAuthService(configured, store=MemoryStore(":memory:")), configured
    )
    result = await _tool("classroom_list_courses").execute({}, _ctx(configured, service))
    assert result.ok is False
    assert "classroom login" in result.content


async def test_an_api_failure_is_a_failed_result_not_an_exception(
    configured: Settings,
) -> None:
    api = FakeApi(fail_courses=ClassroomError("Google Classroom is having trouble (503)."))
    result = await _tool("classroom_list_courses").execute(
        {}, _ctx(configured, _service(configured, api))
    )
    assert result.ok is False
    assert "trouble" in result.content


# --- through the executor -------------------------------------------------


async def test_a_read_runs_without_a_prompt(configured: Settings, audit: AuditLog) -> None:
    registry = ToolRegistry()
    registry.register(_tool("classroom_get_pending_assignments"))
    executor = make_executor(registry, audit, configured, answers=[])  # would deny

    result = await executor.execute(
        ToolCall(id="1", name="classroom_get_pending_assignments", arguments={}),
        _ctx(configured, _service(configured, _sample_api())),
    )
    assert result.ok  # LOW, so it never reached the approver


async def test_malformed_arguments_are_rejected_before_execution(
    configured: Settings, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(_tool("classroom_list_coursework"))
    executor = make_executor(registry, audit, configured, answers=[])

    result = await executor.execute(
        ToolCall(id="1", name="classroom_list_coursework", arguments={"course": "c1"}),
        _ctx(configured, _service(configured, _sample_api())),
    )
    assert result.ok is False
    assert "Invalid arguments" in result.content


async def test_policy_can_still_raise_a_classroom_tool_to_confirm(
    configured: Settings, audit: AuditLog
) -> None:
    """The existing risk model applies: a user who wants a prompt can have one."""
    configured.permissions.overrides = {"classroom_list_courses": RiskLevel.CONFIRM}
    registry = ToolRegistry()
    registry.register(_tool("classroom_list_courses"))
    executor = make_executor(registry, audit, configured, answers=[])  # denies

    result = await executor.execute(
        ToolCall(id="1", name="classroom_list_courses", arguments={}),
        _ctx(configured, _service(configured, _sample_api())),
    )
    assert result.ok is False


# --- security -------------------------------------------------------------


async def test_no_tool_result_carries_a_credential(configured: Settings) -> None:
    """Nothing token-shaped may reach the model through a Classroom result."""
    service = _service(configured, _sample_api())
    for tool, args in (
        (_tool("classroom_list_courses"), {}),
        (_tool("classroom_list_coursework"), {"course_id": "c1"}),
        (_tool("classroom_get_coursework"), {"course_id": "c1", "coursework_id": "w1"}),
        (_tool("classroom_get_my_submission"), {"course_id": "c2", "coursework_id": "w3"}),
        (_tool("classroom_get_pending_assignments"), {}),
    ):
        result = await tool.execute(args, _ctx(configured, service))
        blob = f"{result.content} {result.data}"
        for marker in ("ya29.", "1//", "GOCSPX-", "Bearer ", "Authorization", "client_secret"):
            assert marker not in blob, f"{tool.name} leaked {marker!r}"


async def test_an_error_message_carries_no_credential(configured: Settings) -> None:
    from jarvis.google.classroom.api import _translate

    leaky = type(
        "E", (Exception,), {"status_code": 403, "reason": "denied for ya29.SECRETTOKEN"}
    )()
    translated = _translate(leaky, "list courses")
    assert "ya29.SECRETTOKEN" not in str(translated)


def test_classroom_tools_are_registered_with_the_others() -> None:
    from jarvis.tools.builtin import builtin_tools

    names = {t.name for t in builtin_tools()}
    assert {t.name for t in classroom_tools()} <= names


# --- integration: LLM -> tool -> executor -> service -> result -----------


async def test_the_agent_can_answer_what_is_pending(
    configured: Settings, audit: AuditLog
) -> None:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.memory.working import WorkingMemory
    from jarvis.providers.llm.protocol import LLMResponse
    from jarvis.providers.llm.scripted import ScriptedLLM

    registry = ToolRegistry()
    registry.register_all(classroom_tools())
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        id="1", name="classroom_get_pending_assignments", arguments={}
                    ),
                )
            ),
            LLMResponse(text="You have one overdue lab and two others due soon."),
        ]
    )
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, configured, answers=[]),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=configured,
        max_iterations=3,
    )
    # The loop builds its own ToolContext, so hand the service through extras by
    # patching the tool's resolver for this test.
    service = _service(configured, _sample_api())
    import jarvis.tools.builtin.classroom as tools_module

    original = tools_module._service
    tools_module._service = lambda context: service  # type: ignore[assignment]
    try:
        result = await agent.run("what assignments do I have pending?", "s1")
    finally:
        tools_module._service = original  # type: ignore[assignment]

    assert result.tool_calls == ["classroom_get_pending_assignments"]
    tool_message = llm.calls[1][-1]
    assert "Old lab" in tool_message.content
    assert "BEGIN TOOL OUTPUT" in tool_message.content
    # The model was handed a short, already-sorted list -- not raw API objects.
    assert "courseWork" not in tool_message.content
    assert "nextPageToken" not in tool_message.content


async def test_the_model_never_sees_raw_api_json(configured: Settings) -> None:
    result = await _tool("classroom_list_coursework").execute(
        {"course_id": "c1"}, _ctx(configured, _service(configured, _sample_api()))
    )
    blob = f"{result.content} {result.data}"
    for api_field in ("courseWorkType", "associatedWithDeveloper", "submissionHistory",
                      "nextPageToken", "creationTime"):
        assert api_field not in blob


def test_the_clock_used_by_tests_is_deterministic() -> None:
    assert datetime(2026, 9, 10, 4, 0, tzinfo=UTC) == NOW

r"""Phase 15 live finding: BLOCKED + zero work must never offer a false approval.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_blocked_review_semantics.py -q

The live trace: step 1 of a real assignment task called `ask_user` twice (a mid-step
provider fallback -- Groq 20B -> 120B -> Gemini, confirmed in the audit trail's own
`models` list for that one step -- let a second model answer the next iteration before
the first question was answered), the step landed BLOCKED with zero products, and
`AssignmentWorkbench` correctly reported "0 products", "0/7 requirements verified" and
"Status: BLOCKED -- review required" -- and then the console still asked "Would you
like to APPROVE this prepared work?".

Two independent, narrow production fixes, verified here:

1. `TaskRunner._run_step` now stops asking the model for more once a clarification has
   been raised for the step, instead of inviting a second (possibly different-model)
   one before the first is answered.
2. `AssignmentCoordinator._prepare_and_review` now only creates a review -- and only
   offers the approve/reject decision -- when `WorkSession.reviewable` (something was
   actually prepared). Genuine partial work (some products, still blocked or
   incomplete) is unaffected: it is exactly the case this method already existed to
   describe honestly. The report's status line reads the same property, so a run that
   prepared nothing says "nothing to review" rather than "review required".

Every scenario here registers `ask_user` for real. `_wiring` does not, and an
unregistered `ask_user` fails as an unknown tool and lands INCONCLUSIVE -- a different
flow from the BLOCKED one these tests are named for. (The first version of this module
missed that; `tests/test_phase15_confirm_boundary.py` carries the refusal / timeout
counterparts.)
"""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import AssignmentCoordinator
from jarvis.core.assignments.models import PreparationOutcome
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.assignments.workbench import PreparationState
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.state import TaskStatus
from jarvis.memory.store import MemoryStore
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.clarify import AskUserTool
from tests.test_assignments_e2e import (
    UNDERSTOOD,
    FakeClassroom,
    _wiring,
    sandbox_settings,  # noqa: F401 - fixture
)
from tests.test_phase11e_clarification import StepLLM, build, task_for
from tests.test_tasks import ScriptedLLM as CoordScriptedLLM
from tests.test_tasks import plan_json

_KEY = "classroom:w1:c1"


def _coordinator(
    llm: Any, store: MemoryStore, tmp_path: Any
) -> tuple[AssignmentCoordinator, ReviewService]:
    audit = AuditLog(store=None, jsonl_path=tmp_path / "review-audit.jsonl")
    reviews = ReviewService(ReviewStore(store), audit=audit)
    coord = AssignmentCoordinator(
        FakeClassroom(), llm, review_service=reviews, account_label="college"  # type: ignore[arg-type]
    )
    reviews.set_change_hook(lambda _k, r: coord.note_external_decision(r))
    return coord, reviews


# --- A. BLOCKED before any work product exists -------------------------------


async def test_a_blocked_with_zero_products_offers_no_false_approval(
    sandbox_settings: Settings, tmp_path: Any  # noqa: F811
) -> None:
    store = MemoryStore(":memory:")
    llm = CoordScriptedLLM(
        [
            UNDERSTOOD,
            plan_json(
                {"id": "s1", "objective": "read and understand the brief",
                 "tools": ["ask_user"]},
                {"id": "s2", "objective": "write the implementation",
                 "tools": ["create_file"], "depends_on": ["s1"]},
            ),
            [("ask_user", {"question": "What output format do you want?"})],
        ]
    )
    # `ask_user` must actually be registered: `_wiring` does not do it by default, and
    # without it the call fails as an unknown tool and the run lands INCONCLUSIVE, not
    # BLOCKED -- a different flow from the one this test is named for.
    registry, tasks = _wiring(
        sandbox_settings, tmp_path, llm, answers=[True], extra_tools=[AskUserTool()]
    )
    coord, reviews = _coordinator(llm, store, tmp_path)

    out = await coord.handle(
        "work on my Fibonacci assignment", "sess",
        ToolContext("sess", sandbox_settings), registry.schemas(), task_service=tasks,
    )

    assert out is not None and out.session is not None
    assert out.session.outcome is PreparationOutcome.NOT_STARTED
    assert out.session.products == []
    assert out.session.state is PreparationState.BLOCKED
    assert out.task is not None

    final_answer = out.task.final_answer.lower()
    assert "would you like to approve" not in final_answer
    # Nothing was prepared, so nothing is "awaiting review" -- the status line says so.
    assert "review required" not in final_answer
    assert "nothing to review" in final_answer
    assert "no work product was prepared" in final_answer
    # No review was created at all -- there is nothing for one to describe.
    assert reviews.latest_for_assignment(_KEY) is None
    assert coord._pending is None


# --- B. BLOCKED after partial work exists ------------------------------------


async def test_b_blocked_after_partial_work_still_offers_an_accurate_review(
    sandbox_settings: Settings, tmp_path: Any  # noqa: F811
) -> None:
    store = MemoryStore(":memory:")
    llm = CoordScriptedLLM(
        [
            UNDERSTOOD,
            plan_json(
                {"id": "s1", "objective": "write the implementation",
                 "tools": ["create_file"]},
                {"id": "s2", "objective": "ask about the missing requirement",
                 "tools": ["ask_user"], "depends_on": ["s1"]},
            ),
            [("create_file", {"path": "coursework/fib.py", "content": "def fib(n): return n"})],
            "wrote the implementation",
            [("ask_user", {"question": "Should this handle negative n?"})],
        ]
    )
    registry, tasks = _wiring(
        sandbox_settings, tmp_path, llm, answers=[True, True], extra_tools=[AskUserTool()]
    )
    coord, reviews = _coordinator(llm, store, tmp_path)

    out = await coord.handle(
        "work on my Fibonacci assignment", "sess",
        ToolContext("sess", sandbox_settings), registry.schemas(), task_service=tasks,
    )

    assert out is not None and out.session is not None
    assert out.session.products, "the real product from step 1 must still be recorded"
    assert out.session.outcome is not PreparationOutcome.NOT_STARTED
    # Genuinely blocked (the second step asked a question) *and* genuinely partial.
    assert out.session.state is PreparationState.BLOCKED
    assert out.session.outcome is PreparationOutcome.PARTIALLY_PREPARED
    assert out.task is not None

    final_answer = out.task.final_answer.lower()
    assert "review required" in final_answer  # there is work, so there is a review
    assert "fib.py" in final_answer  # honest about what *was* prepared
    assert "not met" in final_answer  # the unmet requirements are named, not hidden
    # Partial work is still genuinely reviewable -- the decision is legitimately offered.
    assert "would you like to approve" in final_answer
    assert reviews.latest_for_assignment(_KEY) is not None
    assert coord._pending is not None


# --- F. duplicate ask_user within one step -----------------------------------


async def test_f_a_second_ask_user_in_the_same_step_is_never_reached(
    settings: Settings,
) -> None:
    """Without the fix, the step-iteration loop kept calling the model after a
    clarification was already raised, and a differently-answering turn (a real
    provider fallback, or -- as scripted here -- simply the next queued response)
    could add a second, redundant question before the first was ever answered."""
    llm = StepLLM(
        calls=[
            [("ask_user", {"question": "Which format do you want?"})],
            [("ask_user", {"question": "Please confirm you want to proceed."})],
        ]
    )
    runner, registry = build([AskUserTool()], settings, llm)
    task = task_for("prepare the assignment", expected_tools=("ask_user",))

    out = await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert out.status is TaskStatus.BLOCKED
    assert "Which format do you want?" in out.failure_reason
    assert "confirm you want to proceed" not in out.failure_reason
    assert out.steps[0].tools_called.count("ask_user") == 1
    # The second scripted response was never consumed -- the loop stopped, it did not
    # merely choose not to call ask_user again.
    assert llm._i == 1


# --- G. provider fallback mid-step cannot cause a duplicate clarification -----


class _FallbackLLM:
    """Stands in for `RoutedLLM` falling over mid-step: each call answers as if from
    a different underlying provider, indistinguishable to the runner from a real
    Groq-20B -> Groq-120B -> Gemini fallback chain -- the runner only ever sees
    `self._llm.complete()`, never which model actually answered."""

    supports_tools = True
    supports_vision = False
    name = model = "router"

    def __init__(self) -> None:
        self.answered_by: list[str] = []

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        system = messages[0].content if messages else ""
        if "Summarise what the task" in system or "recovery component" in system:
            return LLMResponse(text="No alternative.")
        if not self.answered_by:
            self.answered_by.append("groq:openai/gpt-oss-20b (rate limited elsewhere)")
            return LLMResponse(
                tool_calls=(
                    ToolCall(id="c1", name="ask_user",
                             arguments={"question": "Which assignment did you mean?"}),
                )
            )
        # If the loop ever reached a second model call, THIS is the fallback model
        # that would ask again -- proving the fix, not just asserting it.
        self.answered_by.append("gemini:gemini-flash-lite-latest")
        return LLMResponse(
            tool_calls=(
                ToolCall(id="c2", name="ask_user",
                         arguments={"question": "Please confirm you want to proceed."}),
            )
        )


async def test_g_a_mid_step_provider_fallback_cannot_duplicate_the_clarification(
    settings: Settings,
) -> None:
    llm = _FallbackLLM()
    runner, registry = build([AskUserTool()], settings, llm)
    task = task_for("prepare the assignment", expected_tools=("ask_user",))

    out = await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert out.status is TaskStatus.BLOCKED
    assert "Which assignment did you mean?" in out.failure_reason
    assert len(llm.answered_by) == 1  # the fallback model was never asked
    assert out.steps[0].tools_called.count("ask_user") == 1


# --- E. clarification followed by continuation -------------------------------
#
# Documented finding, not a fix: `TaskService.resume()` explicitly excludes
# assignment-origin tasks ("re-run it ... so the review is rebuilt from the current
# files") -- there is no code path that takes a later answer and continues the *same*
# blocked task/step. The honest, currently-supported behaviour is a fresh request,
# which resolves cleanly (the assignment reference is no longer ambiguous) and is not
# stuck repeating the same question, even though it is a new task, not a resumed one.
# Building true mid-task resumption would be a real feature addition to the assignment
# system, which this investigation was explicitly told not to attempt.


async def test_e_a_block_leaves_no_pending_state_to_trap_the_next_request(
    sandbox_settings: Settings, tmp_path: Any  # noqa: F811
) -> None:
    """The property that actually matters for "the user is not stuck": after a block
    with nothing prepared, neither `_pending` (review) nor `_pending_resolution`
    (disambiguation) is left set, so the very next message is free to be read as a
    brand-new request rather than a reply to something already decided. This is not
    the same claim as "the same task resumes" -- it does not, by design (see above) --
    only that nothing left behind by the failed attempt can misinterpret what comes
    next.
    """
    store = MemoryStore(":memory:")
    llm = CoordScriptedLLM(
        [
            UNDERSTOOD,
            plan_json(
                {"id": "s1", "objective": "read and understand the brief",
                 "tools": ["ask_user"]},
                {"id": "s2", "objective": "write the implementation",
                 "tools": ["create_file"], "depends_on": ["s1"]},
            ),
            [("ask_user", {"question": "What output format do you want?"})],
        ]
    )
    registry, tasks = _wiring(
        sandbox_settings, tmp_path, llm, answers=[True], extra_tools=[AskUserTool()]
    )
    coord, reviews = _coordinator(llm, store, tmp_path)

    blocked = await coord.handle(
        "work on my Fibonacci assignment", "sess",
        ToolContext("sess", sandbox_settings), registry.schemas(), task_service=tasks,
    )
    assert blocked is not None and blocked.session is not None
    assert blocked.session.state is PreparationState.BLOCKED
    assert blocked.session.outcome is PreparationOutcome.NOT_STARTED
    assert coord._pending is None
    assert coord._pending_resolution is None
    assert reviews.latest_for_assignment(_KEY) is None

    # A plain, unrelated follow-up is not swallowed as a reply to anything -- there is
    # nothing pending for it to be misread as an answer to.
    unrelated = await coord.handle(
        "what's on my calendar today?", "sess",
        ToolContext("sess", sandbox_settings), registry.schemas(), task_service=tasks,
    )
    assert unrelated is None


@pytest.fixture(autouse=True)
def _model_proposed_plans(settings: Settings) -> None:
    """These tests script a model-proposed plan and every approval, so they run the "model"
    workflow (see `AssignmentSettings`); the default fixed workflow is
    tests/test_assignment_workflow.py."""
    settings.assignments.workflow = "model"
    settings.assignments.preapprove_new_files = False

"""The reason/act loop.

This is the "agent first, chatbot second" part. A turn is not one call to a model; it
is a conversation with one:

    build context -> ask the model -> it either answers or asks for tools
                          ^                                    |
                          |                                    v
                          +----- append results ------ run them through the gate

It ends when the model produces text without asking for more tools, or when the
iteration cap is hit.

Two design points worth stating.

**The cap has a graceful ending.** When a model gets stuck calling tools in circles,
stopping at the cap with "I gave up" is a bad answer. Instead the loop makes one final
call with tools withheld, which forces a text response summarising what it found. The
user gets a real answer, possibly a hedged one, rather than an error.

**Tool failures are observations, not exceptions.** The executor never raises, so a
missing tool, an invalid argument or a refused permission all come back as text the
model reads and reacts to. That is what lets JARVIS say "I could not do that because
you declined" instead of dying.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from jarvis.config.settings import Settings
from jarvis.core.agent import progress
from jarvis.core.agent.context import ContextBuilder, frame_tool_result
from jarvis.core.agent.outcome import TurnOutcome, outcome_for_task
from jarvis.core.agent.route import RouteDecision, RouteKind, decide_route
from jarvis.core.agent.toolset import select_tools
from jarvis.core.permissions.capability import Capability
from jarvis.core.tasks.completion import declares_a_check
from jarvis.core.tasks.contract import contract_for_request
from jarvis.core.tasks.evidence import ToolEvidence, ToolVerification, evidence_for
from jarvis.memory.protocol import Turn
from jarvis.memory.service import MemoryService
from jarvis.memory.types import MemoryRecord
from jarvis.providers.llm.protocol import LLMProvider, Message
from jarvis.runtime.bus import EventBus
from jarvis.runtime.errors import ProviderError
from jarvis.runtime.events import AgentReplyReady, AgentThinking, TurnAcknowledged, TurnFailed
from jarvis.tools.base import ToolContext, ToolResult
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry

log = logging.getLogger("jarvis.agent.loop")

#: Matched by name, the same way `criteria.py` matches `run_command`/`run_task` and
#: `TaskRunner` matches it too (Phase 11E) -- never imported, so this module does not
#: depend on `tools.builtin`.
_ASK_USER_TOOL = "ask_user"

_CAP_INSTRUCTION = (
    "You have used all the tool calls available for this request. Answer the user now, "
    "using what you have already found. If it is not enough, say so plainly."
)


@dataclass
class AgentResult:
    """What one turn produced, and what it cost."""

    text: str
    iterations: int
    tool_calls: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    error: str | None = None
    #: Which path handled the turn -- "casual" / "direct_tool" / "planned_task" /
    #: "assignment". Set from the deterministic route decision, for logs and tests.
    route: str = ""
    #: How the turn ended, in the five words a user needs (Phase 9A). `error` says
    #: whether something went wrong; this says *what kind*, which is the difference
    #: between "it failed", "it needs you" and "it may have happened and I could not
    #: confirm it". Read from the task status the task system already settled.
    outcome: TurnOutcome = TurnOutcome.SUCCESS

    @property
    def ok(self) -> bool:
        return self.error is None


class AgentLoop:
    """Drives one user utterance to one spoken answer."""

    def __init__(
        self,
        llm: LLMProvider,
        registry: ToolRegistry,
        executor: ToolExecutor,
        context_builder: ContextBuilder,
        settings: Settings,
        memory: MemoryService | None = None,
        bus: EventBus | None = None,
        max_iterations: int = 6,
        extras: dict[str, Any] | None = None,
        tasks: Any = None,
        assignments: Any = None,
        tool_capabilities: dict[str, Capability] | None = None,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._executor = executor
        self._context = context_builder
        self._settings = settings
        self._memory = memory
        self._bus = bus
        self._max_iterations = max_iterations
        #: Long-lived capabilities shared by every turn, handed to each ToolContext.
        #:
        #: A fresh dict per turn would be simpler and wrong: a tool that owns something
        #: expensive and stateful -- the browser, which holds a running Chromium and the
        #: origins approved this session -- would rebuild it every time the user spoke,
        #: and the old one would leak. The application owns this dict so it can shut
        #: those things down at exit.
        self._extras: dict[str, Any] = extras if extras is not None else {}
        #: tool name -> declared capability, used only to group tools for
        #: `select_tools`. Handed in by the composition root rather than read from the
        #: registry here: this module is structurally forbidden from looking a tool up
        #: (see `test_direct_action_authority`), because a component that can find a
        #: tool is one step from a component that can call one, and the executor is
        #: meant to be the only way through.
        #:
        #: Never consulted to decide whether a tool may *run*. A tool left out of a
        #: request's schema list is not thereby forbidden -- it reaches exactly the same
        #: gate it always would if the model names it anyway.
        self._tool_capabilities: dict[str, Capability] = dict(tool_capabilities or {})
        #: The multi-step planner, or None. Optional on purpose: every test and every
        #: caller that predates Phase 6B keeps the single-turn behaviour unchanged, and
        #: a simple request never touches it even when it is present.
        self._tasks = tasks
        #: The assignment coordinator, or None. Consulted before planning so a 'work on
        #: my X assignment' request goes down the bound prepare-only path rather than
        #: the generic planner. Read-only analysis plus one seeded Task; no new runtime.
        self._assignments = assignments
        #: What each tool declared about the state it can establish (Phase 11D).
        #: Read once, the same way `_tool_verification()` reads it for the task side in
        #: `core.tasks.service`, so the direct route can ask the identical question --
        #: "did a consequential attempt establish a fact?" -- rather than defaulting
        #: every turn to success regardless of what happened.
        self._verification = self._read_verification(registry)
        #: tool name -> keys of its `ToolResult.data` safe to show the model verbatim
        #: (`Tool.result_identifiers`), read once the same way `_verification` is. Used
        #: only to frame a tool's own result; never a way to look a tool up or call one.
        self._result_identifiers = self._read_result_identifiers(registry)

    @staticmethod
    def _read_result_identifiers(registry: ToolRegistry) -> dict[str, tuple[str, ...]]:
        """Read declared result-identifier metadata, failing open rather than raising.

        Mirrors :meth:`_read_verification`: this loop has no hard dependency on it, so a
        registry that cannot be inspected simply yields an empty map, which changes no
        framing at all -- the loop's behaviour before this existed.
        """
        try:
            return {
                tool.name: tuple(getattr(tool, "result_identifiers", ()) or ())
                for tool in registry.all()
                if getattr(tool, "result_identifiers", ())
            }
        except Exception:
            log.warning(
                "could not read tool result-identifier metadata; tool output framing "
                "falls back to content only for this session",
                exc_info=True,
            )
            return {}

    @staticmethod
    def _read_verification(registry: ToolRegistry) -> dict[str, ToolVerification]:
        """Read declared verification metadata, failing open rather than raising.

        `core.tasks.service._tool_verification` raises on a broken registry, because a
        task cannot safely run without it. This loop has no such dependency -- the map
        only feeds an outcome label -- so a registry that cannot be inspected simply
        yields an empty map, which never downgrades anything: the loop's behaviour
        before this phase existed.
        """
        try:
            return {tool.name: ToolVerification.of(tool) for tool in registry.all()}
        except Exception:
            log.warning(
                "could not read tool verification metadata; the no-fact outcome "
                "check is disabled for this session",
                exc_info=True,
            )
            return {}

    async def run(self, user_text: str, session_id: str) -> AgentResult:
        """Handle one utterance. Never raises; failures come back on ``AgentResult``."""
        started = time.monotonic()
        called_tools: list[str] = []

        history = self._recent_turns(session_id)
        # Retrieval can involve an embedding-model inference; keep it off the loop so a
        # slow provider never stalls the UI. Cheap for the default hashing embedder.
        memories = await asyncio.to_thread(self._recall, user_text)
        messages = self._context.build(user_text, history, memories=memories)

        self._remember_turn(session_id, "user", user_text)

        tool_context = ToolContext(
            session_id=session_id,
            settings=self._settings,
            memory=self._memory,
            bus=self._bus,
            extras=self._extras,
        )
        schemas = self._registry.schemas() if self._llm.supports_tools else None

        # The conductor. One deterministic decision, from the user's words, about which
        # of JARVIS's four answering paths this turn takes. It never reads the tool list
        # for intent and it cannot approve or execute anything -- see
        # :mod:`jarvis.core.agent.route`.
        route = decide_route(
            user_text,
            tools=schemas,
            planning_enabled=self._tasks is not None and self._tasks.enabled,
        )
        log.info("route: %s", route.describe())
        await self._acknowledge(route)

        prepared = await self._maybe_assignment(
            user_text, session_id, tool_context, schemas, history
        )
        if prepared is not None:
            if prepared.task is not None:
                return await self._from_task(prepared.task, started, route)
            return await self._direct_answer(session_id, prepared.message, started, route)

        if route.kind is RouteKind.PLANNED_TASK:
            planned = await self._maybe_plan(
                user_text, session_id, tool_context, schemas, history, route
            )
            if planned is not None:
                return await self._from_task(planned, started, route)

        try:
            # The direct loop's own view of the registry (F-8). Only this path is
            # narrowed: a planned task is already bounded by its contract, which filters
            # what each step is shown, and the assignment coordinator above needs the
            # whole list to decide what it is looking at.
            #
            # `decide_route` above was given the *unfiltered* list on purpose -- it is
            # the routing decision, and the route a request takes must not depend on how
            # many tools happened to match its wording.
            text, iterations, outcome = await self._iterate(
                messages,
                select_tools(user_text, schemas, self._tool_capabilities),
                tool_context,
                called_tools,
            )
        except ProviderError as exc:
            elapsed = time.monotonic() - started
            log.error("agent turn failed: %s", exc)
            if self._bus is not None:
                await self._bus.publish(TurnFailed(stage="agent", error=str(exc)))
            return AgentResult(
                text="I am afraid I could not reach my language model just now.",
                iterations=0,
                tool_calls=called_tools,
                latency_s=elapsed,
                error=str(exc),
                route=route.kind.value,
                outcome=TurnOutcome.FAILED,
            )

        elapsed = time.monotonic() - started
        if text:
            self._remember_turn(
                session_id,
                "assistant",
                text,
                meta={"tools": called_tools, "iterations": iterations},
            )
            await asyncio.to_thread(self._extract_memories, session_id, user_text)
        await self._publish_reply(text, elapsed, iterations, outcome=outcome)
        return AgentResult(
            text=text,
            iterations=iterations,
            tool_calls=called_tools,
            latency_s=elapsed,
            route=route.kind.value,
            outcome=outcome,
        )

    async def _publish_reply(
        self,
        text: str,
        elapsed: float,
        iterations: int,
        outcome: TurnOutcome = TurnOutcome.SUCCESS,
    ) -> None:
        """Announce the turn's final answer. The single publication site for it.

        ``AgentReplyReady`` means one thing: *JARVIS has an answer for the user*. It
        is published exactly once per turn, from whichever of the three terminal
        paths handled it -- the tool loop, a finished task, or the assignment
        coordinator's question -- because the text surfaces subscribe to this event
        and to nothing else. `jarvis chat` renders it through
        :class:`~jarvis.ui.console.ConsoleRenderer`; the desktop transcript appends
        it in `view_model`. Before Phase 8's final pass only the tool loop published
        it, so a planned task's answer was spoken but never written down.

        Deliberately *not* the same thing as `AgentResult.ok`. A task that ends
        INCONCLUSIVE carries a `failure_reason` that is the honest answer -- "I ran
        it but could not confirm it worked" -- and the user needs to read that, so it
        is published here and the result still reports the failure to its caller. A
        system fault is different: it never reaches this method, because the
        `ProviderError` branch in :meth:`run` returns after publishing ``TurnFailed``,
        which both surfaces render as a fault rather than as something JARVIS said.

        Empty text publishes nothing: a turn with no answer has no reply to announce,
        and both surfaces would render an empty row.

        Nothing here speaks. The voice pipeline says `result.text` itself and the
        narrator treats this event only as a signal to stop narrating, so publishing
        it cannot produce a second utterance.
        """
        if self._bus is None or not text:
            return
        await self._bus.publish(
            AgentReplyReady(
                text=text,
                latency_s=elapsed,
                iterations=iterations,
                outcome=outcome.value,
            )
        )

    async def _maybe_assignment(
        self,
        user_text: str,
        session_id: str,
        tool_context: ToolContext,
        schemas: list[dict[str, Any]] | None,
        history: list[Turn],
    ) -> Any:
        """Route 'work on my X assignment' through the bound prepare-only path.

        Returns a ``CoordinatorOutcome`` (a finished task, or a message asking the user
        which assignment) when this was an assignment-preparation request, else
        ``None``. The trigger is deterministic; a question about an assignment is left
        to the ordinary loop and the read-only ``assignment_*`` tools.
        """
        if self._assignments is None:
            return None
        try:
            return await self._assignments.handle(
                user_text,
                session_id,
                tool_context,
                schemas,
                task_service=self._tasks,
                history=self._replayable(history),
            )
        except Exception:
            # Assignment preparation failing must not take the turn with it -- fall
            # through to the ordinary loop, where the assignment tools still exist.
            log.exception("the assignment coordinator failed; falling back to the loop")
            return None

    async def _acknowledge(self, route: RouteDecision) -> None:
        """Say something immediately, for the routes already known to take a while.

        Phase 8F. Published before any model call and before the planner or the
        assignment coordinator run at all, so "time to acknowledgement" is close to
        zero -- the text comes from a fixed table
        (:func:`jarvis.core.agent.progress.acknowledgement_for`), never from the model,
        so there is nothing to wait for and nothing it could get wrong.

        Only for :data:`~jarvis.core.agent.route.RouteKind.PLANNED_TASK` and
        :data:`~jarvis.core.agent.route.RouteKind.ASSIGNMENT`: those are the two routes
        the route decision itself already establishes will run a multi-step process.
        A casual reply or a single direct tool call is typically fast enough that an
        extra "on it" would be noise arriving just before the real answer, and for
        those routes the first real progress signal is the tool call itself
        (``ToolCallRequested``), which needs no separate acknowledgement.
        """
        if self._bus is None:
            return
        if route.kind not in (RouteKind.PLANNED_TASK, RouteKind.ASSIGNMENT):
            return
        text = progress.acknowledgement_for(route.kind.value)
        await self._bus.publish(TurnAcknowledged(text=text, route=route.kind.value))

    async def _direct_answer(
        self, session_id: str, text: str, started: float, route: RouteDecision
    ) -> AgentResult:
        """A reply produced without the tool loop -- the coordinator asking a question."""
        elapsed = time.monotonic() - started
        self._remember_turn(session_id, "assistant", text, meta={"source": "assignments"})
        await self._publish_reply(text, elapsed, iterations=0)
        return AgentResult(
            text=text, iterations=0, tool_calls=[], latency_s=elapsed, route=route.kind.value
        )

    async def _maybe_plan(
        self,
        user_text: str,
        session_id: str,
        tool_context: ToolContext,
        schemas: list[dict[str, Any]] | None,
        history: list[Turn],
        route: RouteDecision,
    ) -> Any:
        """Run this as a planned task, or return ``None`` to use the ordinary loop.

        The decision is deterministic and made by JARVIS -- see
        :func:`jarvis.core.tasks.planner.should_plan`. "What's up?" never gets here past
        the first check, which is the point: planning costs an extra model call and a
        greeting does not need one.
        """
        if self._tasks is None:
            return None
        decision = self._tasks.decide(user_text, schemas)
        if not decision.plan_it:
            log.debug("not planning: %s", decision.reason)
            return None

        # What this task may propose, read from the user's own words and nothing else
        # (Phase 8C). Deterministic, no model call, and read-only unless the request
        # itself asked for something to change. It is intent, not approval: a
        # consequential step still stops at the broker and asks.
        #
        # No ``workspace=`` is passed here, deliberately. There is no deterministic,
        # trustworthy source for one on this route -- the request is free text, and
        # parsing a folder out of it would mean guessing at a path from the very input
        # a contract is supposed to be independent of. So an ordinary planner-route
        # task gets a contract with an empty workspace: its capabilities are still
        # enforced, but nothing narrows *where* a write may land beyond the filesystem
        # sandbox, the command policy, and the broker -- exactly as it was before
        # workspaces existed. The one production path that does set a workspace is
        # `AssignmentContext.contract()`, whose folder is computed and sanitised by
        # JARVIS itself, never taken from a request. See
        # docs/tasks.md#what-a-workspace-confines-exactly.
        contract = contract_for_request(user_text, settings=self._settings)
        log.info(
            "planning this request: %s (authority: %s)", decision.reason, contract.describe()
        )
        # What JARVIS already knows that bears on this request (Phase 8D). A planned
        # task used to start with no memory at all, so "fix it the way I like it" lost
        # the second half. These arrive as ordinary seed facts: bounded, rendered
        # `[source]`-tagged, and `trusted=False` like everything else a step learns.
        # They are content, never authority -- the contract above is already fixed, and
        # the runner freezes it at `run()` entry, so nothing retrieved here can widen
        # what the task may attempt.
        seed_facts = self._task_memory(user_text)
        try:
            return await self._tasks.run(
                user_text,
                session_id,
                tool_context,
                schemas,
                history=self._replayable(history),
                route_kind=route.kind.value,
                contract=contract,
                seed_facts=seed_facts,
            )
        except Exception:
            # A planner that fails must not take the turn with it. Falling through to
            # the ordinary loop gives the user the answer they would have had before
            # this phase existed, which is a working assistant.
            #
            # But only while nothing has happened yet. Phase 10A measured what this
            # branch did once a task was under way: provider exhaustion unwound the run,
            # this caught it, the direct loop answered conversationally, and the turn
            # reached the user as SUCCESS -- nine times in thirty, four of them on tasks
            # that had already repaired the project. A task that has run steps, touched
            # files and holds an unmet criterion has a verdict of its own, and replacing
            # it with a chat reply is the one thing this system must never do.
            #
            # `TaskRunner.run` now lands a terminal state rather than raising, so this is
            # the second line of defence: anything that gets past it is still not allowed
            # to become a conversational success.
            log.exception("the planner failed; falling back to the direct loop")
            in_flight = self._tasks.current if self._tasks is not None else None
            if in_flight is not None and in_flight.steps_began:
                log.warning(
                    "task %s had already begun; reporting its own outcome rather than "
                    "answering conversationally",
                    in_flight.task_id,
                )
                # Returned, not rendered here: the caller turns a task into an
                # `AgentResult` through `_from_task`, which reads the outcome from the
                # task's own status. An unfinished status maps to INCONCLUSIVE or FAILED
                # there -- never SUCCESS -- so even a task that somehow escaped without a
                # terminal state cannot be reported as having worked.
                return in_flight
            return None

    async def _from_task(
        self, task: Any, started: float, route: RouteDecision
    ) -> AgentResult:
        """Turn a finished task into the same shape a direct turn produces."""
        elapsed = time.monotonic() - started
        if task.final_answer:
            text = task.final_answer
        elif task.failure_reason:
            # INCONCLUSIVE and BLOCKED carry a reason that is the honest answer, not an
            # error to hide -- "it ran but I could not confirm it worked" is useful.
            text = task.failure_reason
        else:
            text = "I was not able to finish that."
        called = [name for step in task.steps for name in step.tools_called]
        # Read, not inferred. The task system already settled this -- `verify_step` does
        # real work to be willing to say INCONCLUSIVE -- and re-deriving it here from the
        # presence of a `failure_reason` would collapse BLOCKED, CANCELLED and
        # INCONCLUSIVE back into a single "something went wrong" (Phase 9A, G-2).
        outcome = outcome_for_task(str(getattr(task, "status", "")), has_answer=bool(text))
        self._remember_turn(
            task.session_id,
            "assistant",
            text,
            meta={
                "tools": called,
                "task_id": task.task_id,
                "steps": len(task.steps),
                "outcome": outcome.value,
            },
        )
        await self._publish_reply(
            text, elapsed, iterations=len(task.completed_steps), outcome=outcome
        )
        return AgentResult(
            text=text,
            iterations=len(task.completed_steps),
            tool_calls=called,
            latency_s=elapsed,
            error=task.failure_reason or None,
            route=route.kind.value,
            outcome=outcome,
        )

    def _replayable(self, history: list[Turn]) -> list[Message]:
        """Recent conversation, as messages a planner or step can be shown.

        Only user and assistant turns, and only the last few: a task's own context
        carries what the task established, so replaying the whole session would spend
        budget restating it.
        """
        out: list[Message] = []
        for turn in history[-6:]:
            if turn.role in {"user", "assistant"} and turn.content.strip():
                out.append(Message(role=turn.role, content=turn.content))  # type: ignore[arg-type]
        return out

    async def _iterate(
        self,
        messages: list[Message],
        schemas: list[dict[str, Any]] | None,
        tool_context: ToolContext,
        called_tools: list[str],
    ) -> tuple[str, int, TurnOutcome]:
        """Run the loop proper, returning (final text, iterations used, turn outcome)."""
        calls: list[_Attempt] = []
        clarification = ""

        for iteration in range(1, self._max_iterations + 1):
            if self._bus is not None:
                await self._bus.publish(AgentThinking(iteration=iteration))

            response = await self._llm.complete(messages, tools=schemas)

            if not response.wants_tools:
                outcome = self._direct_outcome(calls, clarification)
                return response.text.strip(), iteration, outcome

            # Record what the model asked for, so the next request shows it its own
            # reasoning. Without this, models repeat calls they have already made.
            messages.append(
                Message(
                    role="assistant", content=response.text, tool_calls=response.tool_calls
                )
            )

            for call in response.tool_calls:
                called_tools.append(call.name)
                result = await self._executor.execute(call, tool_context)
                self._persist_tool_turn(tool_context.session_id, call.name, result)
                if call.name == _ASK_USER_TOOL and result.ok:
                    # Phase 11E. Structural, not parsed: recognised by which tool was
                    # named, the same way the runner's equivalent check is.
                    clarification = result.content[:200] or clarification
                evidence = evidence_for(
                    call.name,
                    self._verification.get(call.name),
                    ok=result.ok,
                    data=result.data,
                    arguments=call.arguments,
                )
                calls.append(
                    _Attempt(
                        evidence=evidence,
                        # The executor stamps `approval` on every path that left the gate --
                        # success, a tool's own failure, an exception, a timeout, a denial --
                        # and leaves it empty only for a call stopped before it: an unknown
                        # tool, arguments that failed the schema, a precheck. Pinned by
                        # `tests/test_executor_approval_contract.py`.
                        ran=result.ok or bool(result.approval),
                        # From the declarations map the composition root handed in, never by
                        # looking the tool up: the loop must not be able to reach the registry
                        # (`tests/test_toolset_selection.py`).
                        known=call.name in self._verification,
                    )
                )
                messages.append(
                    Message(
                        role="tool",
                        content=frame_tool_result(
                            call.name, result, self._result_identifiers.get(call.name, ())
                        ),
                        tool_call_id=call.id,
                        tool_name=call.name,
                    )
                )

        # Cap reached. One more call, tools withheld, to get a real answer out.
        log.info("iteration cap (%d) reached; requesting a final answer", self._max_iterations)
        messages.append(Message(role="user", content=_CAP_INSTRUCTION))
        final = await self._llm.complete(messages, tools=None)
        text = final.text.strip() or (
            "I made rather a meal of that and did not reach a conclusion."
        )
        outcome = self._direct_outcome(calls, clarification)
        return text, self._max_iterations, outcome

    @staticmethod
    def _direct_outcome(calls: list[_Attempt], clarification: str) -> TurnOutcome:
        """Whether a direct-route turn has grounds to call itself a success (Phase 11D/E).

        Checked first and unconditionally: a turn that called `ask_user` is BLOCKED
        regardless of anything else it also did, because a question is not a claim
        about the world either way (Phase 11E) -- this is the direct-route half of the
        same structural signal `TaskRunner._run_step` recognises, reusing the same
        `TurnOutcome.BLOCKED` label ("Needs you") the direct route already had for a
        declined approval, so a clarifying question stops looking like an unlabelled
        SUCCESS or an unexplained FAILED.

        Otherwise it asks, *of each call that tried to change something*, whether that call is
        accounted for -- the same per-step question `blocks_completion` asks on the planned-task
        side. An ordinary read, an ordinary chat reply, and a write that succeeded and produced a
        fact are left exactly as SUCCESS. A write tool whose failure path uses
        `ToolResult.failure()` -- which cannot carry `data` -- produces no fact, so an attempt
        that plainly did not happen is what this catches, the same case Phase 11C found on the
        task side (`create_directory: already exists` reported as done).

        Phase 15 final gate: this used to be one flag, "did *any* call establish a fact?", and a
        read that succeeded early in the turn answered it for a write that failed later -- the
        direct-route twin of the planned-task defect. Each change is now accounted for by its
        own evidence, see :func:`_change_is_accounted_for`.

        This is not a general "was the objective addressed" check. A read that succeeds and
        returns a real, declared fact about something irrelevant to what was actually asked
        still reports SUCCESS here -- that gap is recorded as open in Phase 11D/E, on this route
        exactly as on the planned-task one, not solved by this method.
        """
        if clarification:
            return TurnOutcome.BLOCKED
        for index, attempt in enumerate(calls):
            # Judged: every call that tried to change something, and every call to a tool that
            # does not exist -- nothing declares what that one was for, so it is not assumed
            # to have been harmless, and it certainly did nothing. "Does not exist" needs both
            # halves: it never ran, and nothing declared it. A call that ran was a real tool,
            # whatever the declarations map holds (Phase 11D: a map that could not be read
            # downgrades nothing).
            judged = attempt.evidence.changes_state or (not attempt.ran and not attempt.known)
            if judged and not _change_is_accounted_for(calls, index):
                return TurnOutcome.INCONCLUSIVE
        return TurnOutcome.SUCCESS

    def _recent_turns(self, session_id: str) -> list[Turn]:
        if self._memory is None:
            return []
        try:
            return self._memory.recent_turns(session_id, limit=40)
        except Exception:
            log.warning("could not load conversation history; continuing without it", exc_info=True)
            return []

    def _remember_turn(
        self, session_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> None:
        if self._memory is None:
            return
        try:
            self._memory.add_turn(session_id, role, content, meta)
        except Exception:
            log.warning("could not persist a turn; the conversation is unaffected", exc_info=True)

    def _recall(self, user_text: str) -> list[MemoryRecord]:
        """Relevant long-term memory for this turn. Never raises; empty on any failure.

        Called via ``asyncio.to_thread`` from :meth:`run` so an embedding inference
        cannot stall the event loop.
        """
        if self._memory is None:
            return []
        try:
            return [hit.record for hit in self._memory.recall(user_text)]
        except Exception:
            log.warning("memory recall failed; answering without it", exc_info=True)
            return []

    def _task_memory(self, user_text: str) -> list[tuple[str, str, str]]:
        """Seed facts from long-term memory for a planned task. Never raises.

        Deliberately the same retrieval an ordinary turn uses, so memory reaches a task
        for the same reasons and under the same budget -- a task about something memory
        knows nothing about simply carries none, rather than dragging every stored fact
        into a plan.
        """
        if self._memory is None:
            return []
        try:
            return self._memory.context_for_task(user_text)
        except Exception:
            log.warning("task memory lookup failed; planning without it", exc_info=True)
            return []

    def _extract_memories(self, session_id: str, user_text: str) -> None:
        if self._memory is None:
            return
        try:
            stored = self._memory.extract_and_store(session_id, user_text)
            if stored:
                log.info("remembered %d fact(s) from this turn", len(stored))
        except Exception:
            log.warning("memory extraction failed; the turn is unaffected", exc_info=True)

    def _persist_tool_turn(self, session_id: str, tool_name: str, result: ToolResult) -> None:
        """Keep tool results in history for the record, not for replay.

        They are stored so "what did it actually do?" is answerable from the database
        alongside the audit log. :class:`ContextBuilder` skips them when rebuilding a
        prompt.
        """
        self._remember_turn(
            session_id, "tool", result.content, meta={"tool": tool_name, "ok": result.ok}
        )


@dataclass(frozen=True)
class _Attempt:
    """One direct-route call, as the outcome judgement needs it. Structural only."""

    evidence: ToolEvidence
    #: Whether the call got past the gate and was executed (see where it is set).
    ran: bool
    #: Whether the tool appears in the declarations map the composition root provided.
    known: bool


def _change_is_accounted_for(calls: list[_Attempt], index: int) -> bool:
    """Whether the judged call at ``index`` is established by evidence about *that* call.

    * It never ran (stopped before the gate) -- it changed nothing, and is accounted for only
      if a later call to the same tool then ran and succeeded: the model corrected an argument.
      A rejected call nothing followed up is an attempt that did not happen.
    * It succeeded and declared a fact itself -- a write's own `exists` on its own target.
    * It succeeded with nothing of its own, and a *later* call confirmed it: a structured or
      read-back fact bound to the same target (Phase 15 final-gate review -- "some later call
      declared some fact" used to be enough, so a read of an unrelated file vouched for a
      write). A change with no known target has nothing a read-back could be bound to, and is
      not taken on trust.
    * It ran and failed. A diagnostic command's honest result is a finding only when the call
      carries the configuration's ``check=true`` (`completion.declares_a_check`); otherwise only
      a later successful call of the same tool on the same known target accounts for it.

    A fact from an *earlier* call never accounts for a later change.
    """
    attempt = calls[index]
    call = attempt.evidence
    later = calls[index + 1 :]
    if not attempt.ran:
        return any(
            item.ran and item.evidence.ok and item.evidence.tool == call.tool for item in later
        )
    if call.ok:
        if call.facts:
            return True
        return bool(call.target) and any(
            _confirms(item.evidence, call.target) for item in later
        )
    if call.facts and declares_a_check(call.facts):
        return True
    return bool(call.target) and any(
        item.evidence.ok
        and item.evidence.changes_state
        and item.evidence.tool == call.tool
        and item.evidence.target == call.target
        for item in later
    )


def _confirms(evidence: ToolEvidence, target: str) -> bool:
    """A successful call's declared fact about exactly ``target`` -- the planned route's
    `verify._binds`, applied here. A fact about anything else confirms nothing."""
    return (
        evidence.ok
        and evidence.confirming
        and any(fact.target == target for fact in evidence.facts)
    )


def new_session_id() -> str:
    """A short, sortable-enough identifier for one conversation."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

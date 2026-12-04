"""Composition root: the one place that knows how the pieces fit together.

Every other module takes its collaborators through its constructor and never reaches
for a global. That discipline is what makes the parts testable in isolation, but it
has to end somewhere -- something must actually build the object graph. This is that
somewhere, and keeping it to a single file means the wiring can be read start to finish.

Voice is built separately (:func:`build_voice_pipeline`) because ``jarvis chat`` must
work on a machine with no microphone, no models and no audio libraries at all.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from jarvis.config.settings import Settings, load_settings
from jarvis.core.agent.context import ContextBuilder
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import Approver, ConsoleApprover, DenyAllApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.tasks.service import _tool_capabilities, build_task_service
from jarvis.documents.store import DocumentStore
from jarvis.memory.service import MemoryService
from jarvis.memory.working import WorkingMemory
from jarvis.models.service import RoutedLLM, build_model_router
from jarvis.providers import factory
from jarvis.providers.llm.protocol import LLMProvider
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import SessionEnded, SessionStarted
from jarvis.runtime.logging import configure_logging
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry
from jarvis.vision.service import build_vision_service

log = logging.getLogger("jarvis.app")


@dataclass
class Application:
    """The assembled system."""

    settings: Settings
    bus: EventBus
    registry: ToolRegistry
    executor: ToolExecutor
    broker: PermissionBroker
    audit: AuditLog
    agent: AgentLoop
    llm: LLMProvider
    memory: MemoryService | None
    #: The Phase 7C review service, when Classroom (and so the assignment coordinator)
    #: is configured. A surface -- the desktop UI -- can present a review and record the
    #: user's decision through it. It has no model-facing path.
    reviews: Any = None
    #: Long-lived capabilities shared by every turn's ToolContext -- currently the
    #: browser. Held here so `close()` can shut them down; a tool that owns a process
    #: needs somewhere to be told the application is going away.
    tool_extras: dict[str, Any] = field(default_factory=dict)
    #: The Phase 6B/8B task service, when planning is wired. Deliberately *not* in
    #: `tool_extras`: that dict is handed to every tool as `ToolContext.extras`, and the
    #: task service owns the running task -- and so the contract that bounds it. Putting
    #: it there gave any tool a reference to the object whose authority it was executing
    #: under. Nothing read it, but the reachability was the problem, so it lives here.
    tasks: Any = None
    #: Holds the in-flight browser shutdown when close() runs inside a live loop.
    _closing: Any = None

    @contextlib.asynccontextmanager
    async def session(self, session_id: str, *, label: str) -> AsyncIterator[str]:
        """Open one conversational session, and close it however the block ends.

        Every entrypoint -- `jarvis chat`, `jarvis listen`, the desktop window, the
        assignment commands -- already bracketed its work with
        `memory.start_session` / `end_session`. The two lifecycle events describing that
        bracket existed and were consumed (the desktop logs "System online" on
        `SessionStarted`) but nothing ever published them, so the boundary was real and
        invisible at the same time (F-7).

        Putting the bracket here rather than repeating it at each call site is what makes
        "exactly once per session" a property of the code instead of a convention: there
        is one place that starts a session and one that ends it, the `finally` fires on
        an exception or a Ctrl-C as surely as on a clean exit, and a caller cannot
        publish the start without eventually publishing the end.

        Nothing subscribes to these to make a decision, and nothing here waits on a
        subscriber's answer -- they are observations about a boundary, published after
        memory has recorded it, exactly like every other lifecycle event on this bus.
        """
        if self.memory is not None:
            self.memory.start_session(session_id, label=label)
        await self.bus.publish(SessionStarted(session_id=session_id))
        try:
            yield session_id
        finally:
            # The count is read before the session is closed, and only from what memory
            # actually recorded -- not from anything a turn reported about itself.
            turns = 0
            if self.memory is not None:
                with contextlib.suppress(Exception):
                    turns = self.memory.episodic.session_turn_count(session_id)
                self.memory.end_session(session_id)
            # Whatever a direct tool call (outside any task) put in the document store for this
            # session goes with it.
            documents = self.tool_extras.get("documents")
            if documents is not None:
                documents.release_session(session_id)
            with contextlib.suppress(Exception):
                await self.bus.publish(
                    SessionEnded(session_id=session_id, turns=turns)
                )

    def resumable_task(self) -> Any:
        """A task from a previous process that did not finish, or ``None``.

        A surface calls this after its subscribers are attached, to tell the user a
        task is waiting. Nothing is resumed until they ask.
        """
        tasks = self.tasks
        if tasks is None:
            return None
        try:
            return tasks.resumable()
        except Exception:  # pragma: no cover - a store hiccup is not fatal here
            log.warning("could not check for a resumable task", exc_info=True)
            return None

    def close(self) -> None:
        # The browser first: a Chromium that outlives the process that launched it is
        # the orphan this phase is most likely to produce and least likely to notice.
        # Best-effort and never raising, so a wedged browser cannot stop the database
        # being closed behind it.
        browser = self.tool_extras.get("browser_service")
        if browser is not None:
            try:
                import asyncio

                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    asyncio.run(browser.close())
                else:
                    # Already inside a loop (the GUI): schedule it rather than
                    # blocking the caller, which would deadlock the very loop doing the
                    # closing. The reference is kept so the task is not garbage
                    # collected mid-flight, which would leave the browser running.
                    self._closing = asyncio.ensure_future(browser.close())
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("the browser did not close cleanly: %s", exc)
        documents = self.tool_extras.get("documents")
        if documents is not None:
            documents.clear()
        if self.memory is not None:
            self.memory.close()


def _release_task_documents(documents: DocumentStore, task_id: str) -> None:
    """Forget the documents a task held for its own run. Never raises."""
    documents.release_task(task_id)


def _build_brain(settings: Settings) -> LLMProvider:
    """The model JARVIS thinks with.

    With routing on -- the default -- this is a :class:`RoutedLLM`, which picks a model
    per request from whatever is configured and falls back when one is unavailable. It
    satisfies the same `LLMProvider` protocol as a single adapter, so nothing above this
    line knows the difference, and JARVIS's memory, session and context are untouched:
    they never belonged to a provider in the first place.

    Routing is skipped when it is switched off, or when the user has pinned a provider
    with `--llm`, which reaches here as an already-built adapter and never gets this far.
    A router with exactly one configured provider is not wasteful -- it is that provider,
    plus an honest error when its quota runs out.
    """
    if not settings.router.enabled:
        return factory.build_llm(settings)

    configured = [p for p in settings.router.providers if settings.provider_configured(p)]
    if not configured:
        # Nothing to route between. Fall through to the old path so the failure is the
        # familiar "GEMINI_API_KEY is not set" with its remediation, rather than a
        # router complaining about an empty registry.
        return factory.build_llm(settings)

    router = build_model_router(settings)
    log.debug(
        "routing across %d model(s) from %s", len(router.registry), ", ".join(configured)
    )
    return RoutedLLM(router)


def _build_assignment_coordinator(
    settings: Settings,
    llm: LLMProvider,
    memory: MemoryService | None,
    audit: Any = None,
) -> Any:
    """The Phase 7A/7B/7C coordinator, or None when Classroom is not configured.

    Kept out of the main wiring body because it is optional and self-contained: no
    Classroom means no assignment preparation, and the read-only ``assignment_*`` tools
    already report that state for themselves.

    Phase 7C: the coordinator also owns a :class:`ReviewService` over the existing
    database, so a prepared assignment can be reviewed and explicitly approved -- and so
    ``jarvis assignments approve`` in a fresh process can find and re-verify the review.
    """
    if not (settings.google.enabled and settings.google.classroom.enabled):
        return None
    from jarvis.core.assignments.coordinator import AssignmentCoordinator
    from jarvis.core.assignments.review_service import ReviewService
    from jarvis.core.assignments.review_store import ReviewStore
    from jarvis.core.assignments.submission_service import SubmissionService
    from jarvis.core.assignments.submission_store import SubmissionStore
    from jarvis.google.classroom.mock_submission import MockClassroomSubmissionProvider
    from jarvis.google.classroom.service import build_classroom_service
    from jarvis.google.classroom.submission_provider import SubmissionProviderRegistry
    from jarvis.google.drive.staging import build_staging_service
    from jarvis.google.service import GoogleAuthService

    store = memory.store if memory is not None else None
    auth = GoogleAuthService(settings, store=store)
    classroom = build_classroom_service(settings, auth)

    account_label = "unknown"
    try:
        identity = auth.status().identity
        if identity is not None:
            account_label = identity.label()
    except Exception:  # pragma: no cover - an unconfigured account is not an error here
        pass

    reviews = ReviewService(ReviewStore(store), audit=audit)

    # Phase 7D. The submission machine is assembled here so the safety boundary is
    # visible in the composition root: the *only* provider registered is the simulated
    # Classroom backend, and `SubmissionProviderRegistry.register` refuses anything that
    # does not declare itself simulated. There is no live Classroom write adapter in
    # this build, so there is nothing else it could be given.
    staging = build_staging_service(settings, auth)
    provider_registry = SubmissionProviderRegistry()
    provider_registry.register(MockClassroomSubmissionProvider())
    submissions = SubmissionService(
        SubmissionStore(store), provider_registry, reviews=reviews, audit=audit
    )

    coordinator = AssignmentCoordinator(
        classroom, llm, review_service=reviews, account_label=account_label,
        submission_service=submissions, staging_service=staging, memory=memory,
    )
    # A decision made outside the conversation (the CLI, or the desktop panel) clears
    # any pending review the coordinator is still holding, so the next spoken turn does
    # not think a decision is owed.
    reviews.set_change_hook(lambda _kind, review: coordinator.note_external_decision(review))
    return coordinator


def build_application(
    settings: Settings | None = None,
    *,
    llm: LLMProvider | None = None,
    approver: Approver | None = None,
    bus: EventBus | None = None,
) -> Application:
    """Wire everything up.

    The keyword arguments are seams for tests and for the CLI: pass a scripted LLM or a
    queued approver and the rest of the graph is identical to production. There is no
    separate "test mode" to drift out of sync with the real thing.
    """
    settings = settings or load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)

    bus = bus or EventBus()

    memory: MemoryService | None = None
    if settings.memory.enabled:
        memory = MemoryService.open(settings.paths.db_path, settings=settings)

    audit = AuditLog(
        store=memory.store if memory is not None else None,
        jsonl_path=settings.paths.audit_path,
    )

    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=memory is not None))

    policy = PermissionPolicy(settings.permissions)
    if approver is None:
        # No interactive terminal means nobody can be asked, and an agent that cannot
        # ask must not assume yes.
        approver = (
            ConsoleApprover(settings.permissions.approval_timeout_s)
            if settings.permissions.interactive
            else DenyAllApprover()
        )
    broker = PermissionBroker(policy, approver, audit, bus)

    executor = ToolExecutor(
        registry=registry,
        broker=broker,
        policy=policy,
        audit=audit,
        bus=bus,
        # The executor's cancel is a backstop for a hung tool. A command tool manages
        # and kills its own subprocess at commands.max_timeout_s, so the backstop has
        # to sit above that or it would cancel a legitimate long `pytest` run first.
        timeout_s=max(
            settings.agent.tool_timeout_s, settings.commands.max_timeout_s + 30.0
        ),
    )

    llm = llm or _build_brain(settings)
    context_builder = ContextBuilder(
        working=WorkingMemory(settings.agent.history_token_budget),
        max_facts=settings.agent.max_facts_in_context,
    )
    # One dict for the whole process, so the browser started in one turn is the
    # browser used by the next and the one closed at exit.
    tool_extras: dict[str, Any] = {}
    # The task-scoped store the document tools read a long PDF into (never persisted). Built
    # here, once, so it is the same object for every turn and the task service can release a
    # task's documents the moment its run returns.
    documents = DocumentStore(
        ttl_s=settings.documents.ttl_s,
        max_scopes=settings.documents.max_scopes,
        max_documents_per_scope=settings.documents.max_documents_per_scope,
        max_chars_per_scope=settings.documents.max_chars_per_scope,
    )
    tool_extras["documents"] = documents
    # Vision borrows the language model rather than building a second client, so it is
    # assembled here where the provider exists. It reports itself unavailable when the
    # configured model cannot see, which is the normal case for Ollama on this machine.
    tool_extras["vision_service"] = build_vision_service(settings, llm)

    # The planner reuses this exact executor, so every gate Phases 1-5 established
    # applies to a planned step without this file arranging anything. The store makes
    # a planned task durable (Phase 8B): an interrupted one can be resumed in a later
    # process without re-running finished work.
    tasks = build_task_service(
        settings,
        llm,
        executor,
        registry,
        audit=audit,
        bus=bus,
        store=memory.store if memory is not None else None,
        on_task_end=lambda task: _release_task_documents(documents, task.task_id),
    )
    # The routed model, so the assignment-understanding step goes through Phase 6A
    # routing like everything else. Read-only analysis; no second client.
    tool_extras["llm"] = llm
    # The assignment workflow holds a scoped grant open on this broker while a preparation the
    # user asked for runs (new files in its own folder only). Reaching it through the tool
    # context keeps the grant in JARVIS's own code -- a model has no way to create one.
    tool_extras["permission_broker"] = broker
    # The fixed assignment workflow writes its assembled draft through this same executor, so the
    # write is gated, audited and evidenced exactly like a tool call a model made.
    tool_extras["tool_executor"] = executor

    # Assignment intelligence (Phase 7A): read/analyse/prepare, never submit. The
    # coordinator resolves an assignment reference, reads the brief, and hands the work
    # to the same Phase 6B task machinery bound by prepare-only constraints. It needs a
    # Classroom service; sharing that instance into the tool context lets the read-only
    # assignment_* tools reuse its authenticated client and cache.
    assignment_coordinator = _build_assignment_coordinator(settings, llm, memory, audit)
    if assignment_coordinator is not None:
        tool_extras["classroom_service"] = assignment_coordinator.classroom
        # Phase 7D: the two CONFIRM tools reach these through the tool context. Neither
        # can create a confirmation -- they can only act on one a human already gave.
        tool_extras["submission_service"] = assignment_coordinator.submission_service
        tool_extras["drive_staging_service"] = assignment_coordinator.staging_service
        tool_extras["assignment_coordinator"] = assignment_coordinator

    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=executor,
        context_builder=context_builder,
        settings=settings,
        memory=memory,
        bus=bus,
        max_iterations=settings.agent.max_iterations,
        extras=tool_extras,
        tasks=tasks,
        assignments=assignment_coordinator,
        # Read here rather than inside the loop: `AgentLoop` is structurally barred from
        # looking a tool up in the registry, and this is the same map the task service
        # reads for contract enforcement, so the two cannot describe the registry
        # differently (F-8).
        tool_capabilities=_tool_capabilities(registry),
    )

    log.debug(
        "application ready: llm=%s tools=%d memory=%s",
        getattr(llm, "name", "?"),
        len(registry),
        memory is not None,
    )
    return Application(
        settings=settings,
        bus=bus,
        registry=registry,
        executor=executor,
        broker=broker,
        audit=audit,
        agent=agent,
        llm=llm,
        memory=memory,
        tasks=tasks,
        reviews=(
            assignment_coordinator.review_service
            if assignment_coordinator is not None
            else None
        ),
        tool_extras=tool_extras,
    )


@dataclass
class Capabilities:
    """Just the tools and memory, with no language model attached.

    ``jarvis tools`` and ``jarvis memory`` inspect what JARVIS can do and what he
    knows. Neither needs a brain, and neither should fail because an API key is
    missing -- being able to see the tool list while you are still setting the thing up
    is precisely when you want it.
    """

    settings: Settings
    registry: ToolRegistry
    memory: MemoryService | None

    def close(self) -> None:
        if self.memory is not None:
            self.memory.close()


def build_capabilities(settings: Settings | None = None) -> Capabilities:
    """Assemble only the parts that answer "what can it do?" and "what does it know?"."""
    settings = settings or load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)

    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=memory is not None))
    return Capabilities(settings=settings, registry=registry, memory=memory)


def build_voice_pipeline(app: Application, trigger: Any | None = None) -> Any:
    """Add the audio stack to an assembled application.

    Separate from :func:`build_application` because importing it pulls in sounddevice,
    numpy, faster-whisper and openwakeword. Text-only use should not pay for any of
    that, nor fail when it is absent.

    ``trigger`` overrides how a turn begins. The CLI leaves it alone and gets the
    configured wake word; the desktop UI passes one backed by its microphone button.
    That single seam is why the graphical front end needed no changes to the pipeline.

    Falls back to a working voice if the configured one is not usable, so a missing
    Piper download produces a slightly worse assistant rather than a crash.
    """
    from jarvis.voice.audio_io import AudioCapture
    from jarvis.voice.pipeline import VoicePipeline

    settings = app.settings

    tts = factory.build_tts(settings)
    if not tts.is_available():
        fallback = factory.build_fallback_tts(settings)
        log.warning(
            "the %s voice is not usable; falling back to %s. "
            "Run `python scripts/fetch_models.py --piper` to fix this.",
            tts.name,
            fallback.name,
        )
        tts = fallback

    return VoicePipeline(
        capture=AudioCapture(
            sample_rate=settings.audio.sample_rate,
            frame_size=settings.audio.frame_size,
            device=settings.audio.input_device,
        ),
        trigger=trigger if trigger is not None else factory.build_trigger(settings),
        stt=factory.build_stt(settings),
        tts=tts,
        agent=app.agent,
        settings=settings,
        bus=app.bus,
    )

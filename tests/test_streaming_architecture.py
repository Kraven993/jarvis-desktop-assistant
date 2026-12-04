"""Phase 8F: structural guarantees, checked against the source rather than a scenario.

    .venv\\Scripts\\python.exe -m pytest tests/test_streaming_architecture.py -q

A behavioural test proves a given scenario is safe. These prove there is no *other*
way to reach an unsafe one -- that streaming/progress code cannot call a tool, cannot
reach the permission or contract machinery, and that production wiring actually
connects a real narrator rather than a decorative one nobody constructs. Written in
the style of the Phase 8C/8E architectural tests.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

from jarvis.core.agent import loop as loop_module
from jarvis.core.agent import progress
from jarvis.providers.llm import protocol as llm_protocol
from jarvis.runtime import bus as bus_module
from jarvis.voice import pipeline as pipeline_module
from jarvis.voice import progress_narrator as narrator_module


def code_only(obj: object) -> str:
    """Source (of a module, class, or function) with every docstring removed, so prose
    does not trip a keyword search that is really about the code."""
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


# --- there is one event bus, and streaming did not add a second -------------


def test_there_is_exactly_one_event_bus_class() -> None:
    """Phase 8F reuses the Phase 1 bus. No parallel pub/sub mechanism exists."""
    assert hasattr(bus_module, "EventBus")
    for module in (narrator_module, loop_module):
        source = code_only(module)
        assert "class EventBus" not in source
        assert "class ProgressBus" not in source
        assert "class NarratorBus" not in source


def test_the_narrator_only_ever_uses_the_bus_it_was_given() -> None:
    """No global bus, no singleton, no import-time wiring."""
    source = code_only(narrator_module)
    assert "import jarvis.app" not in source
    assert "get_bus(" not in source and "_default_bus" not in source


# --- the narrator cannot execute a tool or reach authority -------------------


def test_the_narrator_subscribes_to_a_known_closed_set_of_events() -> None:
    """Section 23.6/23.20: the narrator must not listen to anything that could carry
    external/tool-derived content -- in particular not `ToolCallCompleted`, whose
    `preview` field is a slice of the tool's own result (a web page, an email body, a
    file's contents). It only ever sees `ToolCallRequested`, whose `tool` field is a
    lookup key into a fixed table (see `progress.tool_progress_phrase`), never a
    content field."""
    import inspect

    source = inspect.getsource(narrator_module.ProgressNarrator._subscribe)
    assert "ToolCallCompleted" not in source
    assert "ToolCallRequested" in source


def test_the_narrator_never_imports_executor_broker_or_contract() -> None:
    source = code_only(narrator_module)
    for forbidden in (
        "ToolExecutor",
        "PermissionBroker",
        "TaskContract",
        "ToolRegistry",
        "registry.get",
        ".execute(",
    ):
        assert forbidden not in source, f"the narrator can reach {forbidden}"


def test_the_narrator_has_no_way_to_call_a_tool() -> None:
    """Structurally: no attribute access resembling a tool call, no `Tool` import."""
    tree = ast.parse(inspect.getsource(narrator_module))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "Tool" not in names
    assert "ToolCall" not in names


def test_progress_phrase_module_is_pure_and_untrusted_input_free() -> None:
    """No I/O, no model call, no filesystem, no network -- just string lookups."""
    source = code_only(progress)
    for forbidden in ("open(", "requests.", "httpx.", "socket.", "subprocess.", "await "):
        assert forbidden not in source


def test_no_streaming_module_can_widen_a_task_contract_or_approve_anything() -> None:
    for module in (narrator_module, progress, loop_module):
        source = code_only(module)
        for forbidden in (
            "GRANTABLE_CAPABILITIES",
            ".approve(",
            "PermissionOutcome",
            "contract.capabilities =",
            "task.contract =",
        ):
            assert forbidden not in source, f"{module.__name__} touches {forbidden}"


# --- the acknowledgement is deterministic, never a model call ---------------


def test_acknowledge_never_calls_the_model() -> None:
    """`AgentLoop._acknowledge` must not be a coroutine that could consult `self._llm`."""
    source = textwrap.dedent(inspect.getsource(loop_module.AgentLoop._acknowledge))
    assert "self._llm" not in source
    assert "await self._llm" not in source


def test_the_acknowledgement_text_always_comes_from_the_fixed_table() -> None:
    source = textwrap.dedent(inspect.getsource(loop_module.AgentLoop._acknowledge))
    assert "progress.acknowledgement_for(" in source


# --- model streaming was deliberately not added ------------------------------


def test_the_llm_protocol_declares_no_streaming_method() -> None:
    """A documented decision (Phase 8F), not an oversight: see the protocol's own
    module docstring. Pinned here so a future change to this is a conscious edit to
    this test, not a silent drift."""
    members = {name for name, _ in inspect.getmembers(llm_protocol.LLMProvider)}
    assert "stream" not in members


def test_the_agent_loop_never_calls_a_stream_method() -> None:
    source = code_only(loop_module)
    assert ".stream(" not in source
    assert "async for" not in source or "async for" not in _model_call_context(source)


def _model_call_context(source: str) -> str:
    """Just the lines mentioning `self._llm`, for a narrower streaming check."""
    return "\n".join(line for line in source.splitlines() if "self._llm" in line)


# --- production wiring actually connects a real narrator --------------------


def test_voice_pipeline_constructs_a_real_narrator_from_settings() -> None:
    """Not a decorative field: the constructor must build a working ProgressNarrator,
    wired to the same bus and TTS provider the pipeline itself uses."""
    source = inspect.getsource(pipeline_module.VoicePipeline.__init__)
    assert "ProgressNarrator(" in source
    assert "settings.progress.enabled" in source
    assert "settings.progress.min_interval_s" in source


def test_voice_pipeline_speaks_only_through_the_narrator() -> None:
    """`_speak` must not call `self._tts.speak` directly -- every authoritative
    utterance goes through `say_now`, which is what keeps it from overlapping
    narration."""
    source = code_only(pipeline_module.VoicePipeline._speak)
    assert "self._tts.speak(" not in source
    assert "self._narrator.say_now(" in source


def test_cancel_turn_goes_through_the_narrators_interrupt() -> None:
    source = code_only(pipeline_module.VoicePipeline.cancel_turn)
    assert "self._narrator.interrupt()" in source
    assert "self._tts.stop()" not in source, "must not bypass the narrator's own lock state"


def test_progress_settings_exist_and_default_to_enabled() -> None:
    from jarvis.config.settings import ProgressSettings

    defaults = ProgressSettings()
    assert defaults.enabled is True
    assert defaults.min_interval_s > 0


# --- the runner's step-completed emission is singular and post-verification --


def test_task_step_completed_is_emitted_from_exactly_one_helper() -> None:
    from jarvis.core.tasks import runner as runner_module

    source = code_only(runner_module)
    assert source.count("TaskStepCompleted(") == 1, (
        "more than one construction site would risk reintroducing the staleness bug"
    )
    assert "async def _emit_step_completed" in source


def test_the_step_completed_helper_is_called_after_verify_at_both_sites() -> None:
    from jarvis.core.tasks import runner as runner_module

    source = code_only(runner_module)
    call_sites = "await self._emit_step_completed("
    assert source.count(call_sites) == 2, "one call from the main loop, one from recovery"
    # Every call site must be textually preceded by a `_verify(` call closer than any
    # `_run_step(` call, i.e. verify always runs immediately before the emission.
    lines = source.splitlines()
    emit_lines = [i for i, line in enumerate(lines) if call_sites in line]
    assert len(emit_lines) == 2
    for i in emit_lines:
        preceding = "\n".join(lines[max(0, i - 6) : i])
        assert "_verify(" in preceding


def test_assignment_preparation_reuses_the_narrated_task_path() -> None:
    """Section 10/24: assignment progress needs no bespoke narration code.

    The workbench calls the same `TaskService.run()` -> `TaskRunner.run()` path that
    ordinary planned tasks use -- proven to emit `TaskStarted`/`TaskStepStarted`/
    `TaskStepCompleted` elsewhere in this suite -- and constructs no runner or executor
    of its own. So the generic tool/step narration the narrator already subscribes to
    covers assignment preparation for free, and there is no second place a "completed"
    or "submitted" claim could originate from.
    """
    from jarvis.core.assignments import workbench as workbench_module

    source = code_only(workbench_module)
    assert "task_service.run(" in source
    for forbidden in ("TaskRunner(", "TaskService(", "ToolExecutor("):
        assert forbidden not in source, f"assignment prep constructs its own {forbidden}"


def test_recovery_started_and_step_verifying_fire_before_their_model_call() -> None:
    from jarvis.core.tasks import runner as runner_module

    source = code_only(runner_module)
    recovery_idx = source.index("TaskRecoveryStarted(")
    propose_idx = source.index("await propose(")
    assert recovery_idx < propose_idx

    verifying_idx = source.index("TaskStepVerifying(")
    reverify_idx = source.index("await self._reverify(")
    assert verifying_idx < reverify_idx

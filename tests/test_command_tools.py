"""run_command, run_task, manage_process -- behaviour and enforcement.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_command_tools.py

These start real (short, harmless) Python subprocesses. The executor tests at the end
prove the gate: a CONFIRM command cannot run without an approval, whatever the tool
would do if called directly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from jarvis.config.settings import ProcessRule, ProgramRule, Settings, TaskRule
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.commands import (
    ManageProcessTool,
    RunCommandTool,
    RunTaskTool,
    _run_blocking,
    command_tools,
)
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


@pytest.fixture
def cmd_settings(settings: Settings, tmp_path: Path) -> Settings:
    work = tmp_path / "work"
    work.mkdir()
    settings.filesystem.roots = {"project": work, "work": work}
    settings.filesystem.include_project_root = False
    settings.commands.programs = {
        "pyver": ProgramRule(
            executable="python", risk=RiskLevel.SAFE, arg_patterns=[r"--version"]
        ),
        "pygit": ProgramRule(
            executable="python", risk=RiskLevel.LOW, arg_patterns=[r"-c", r".{1,200}"]
        ),
        "pyinstall": ProgramRule(
            executable="python", risk=RiskLevel.CONFIRM, allow_any_args=True
        ),
    }
    settings.commands.tasks = {
        "hello": TaskRule(command=["python", "-c", "print('hello')"], risk=RiskLevel.LOW),
        "boom": TaskRule(
            command=["python", "-c", "import sys; sys.exit(3)"], risk=RiskLevel.LOW
        ),
    }
    settings.commands.processes = {
        "ollama": ProcessRule(match=["ollama.exe", "ollama"], start=["python", "-c", "pass"]),
        "locked": ProcessRule(match=["nothing.exe"], may_stop=False),
    }
    settings.commands.default_timeout_s = 10.0
    settings.commands.max_timeout_s = 3.0  # keep the overrun tests quick
    return settings


def _ctx(settings: Settings) -> ToolContext:
    return ToolContext(session_id="cmd-test", settings=settings)


# --- run_command: behaviour ------------------------------------------


async def test_a_successful_command_reports_exit_zero_and_stdout(cmd_settings: Settings) -> None:
    result = await RunCommandTool().execute(
        {"program": "pyver", "args": ["--version"]}, _ctx(cmd_settings)
    )
    assert result.ok
    assert result.data["exit_code"] == 0
    assert "Python 3" in result.content


async def test_a_nonzero_exit_is_a_successful_call_with_a_failing_command(
    cmd_settings: Settings,
) -> None:
    result = await RunCommandTool().execute(
        {"program": "pygit", "args": ["-c", "import sys; sys.exit(2)"]}, _ctx(cmd_settings)
    )
    assert result.ok is False  # the command failed...
    assert result.data["exit_code"] == 2  # ...but the model can see why
    assert "exited 2" in result.content


async def test_stderr_is_captured(cmd_settings: Settings) -> None:
    result = await RunCommandTool().execute(
        {"program": "pygit", "args": ["-c", "import sys; print('oops', file=sys.stderr)"]},
        _ctx(cmd_settings),
    )
    assert "oops" in result.content
    assert "oops" in result.data["stderr"]


async def test_empty_output_is_reported_plainly(cmd_settings: Settings) -> None:
    result = await RunCommandTool().execute(
        {"program": "pygit", "args": ["-c", "pass"]}, _ctx(cmd_settings)
    )
    assert result.ok
    assert "(no output)" in result.content


async def test_output_is_truncated_to_the_configured_limit(cmd_settings: Settings) -> None:
    cmd_settings.commands.max_output_bytes = 500
    cmd_settings.commands.max_output_lines = 20
    result = await RunCommandTool().execute(
        {"program": "pygit", "args": ["-c", "print('x' * 100000)"]}, _ctx(cmd_settings)
    )
    assert result.data["truncated"] is True
    assert len(result.data["stdout"]) <= 600


async def test_a_command_that_overruns_is_killed(cmd_settings: Settings) -> None:
    result = await RunCommandTool().execute(
        {"program": "pygit", "args": ["-c", "import time; time.sleep(30)"], "timeout_s": 1},
        _ctx(cmd_settings),
    )
    assert result.data["timed_out"] is True
    assert result.ok is False
    assert result.data["duration_s"] < 10  # killed at ~1s, not waited out


async def test_timeout_request_cannot_exceed_the_maximum(cmd_settings: Settings) -> None:
    # max_timeout_s is 3; ask for 999 and a 30s sleep -- it must die at ~3s, not 30.
    result = await RunCommandTool().execute(
        {"program": "pygit", "args": ["-c", "import time; time.sleep(30)"], "timeout_s": 999},
        _ctx(cmd_settings),
    )
    assert result.data["timed_out"] is True
    assert result.data["duration_s"] < 10


async def test_an_unresolvable_executable_fails_cleanly(cmd_settings: Settings) -> None:
    cmd_settings.commands.programs["ghost"] = ProgramRule(
        executable=str(Path(sys.prefix) / "no" / "such.exe"), allow_any_args=True
    )
    result = await RunCommandTool().execute({"program": "ghost", "args": []}, _ctx(cmd_settings))
    assert not result.ok
    assert "existing file" in result.content


# --- run_command: security -----------------------------------------


async def test_an_unauthorized_program_is_refused(cmd_settings: Settings) -> None:
    result = await RunCommandTool().execute({"program": "curl", "args": []}, _ctx(cmd_settings))
    assert not result.ok
    assert "not an allowlisted program" in result.content


@pytest.mark.parametrize(
    "arg",
    ["--version; whoami", "--version && del x", "--version | more", "`id`", "$(pwd)"],
)
async def test_shell_injection_in_arguments_is_refused(cmd_settings: Settings, arg: str) -> None:
    result = await RunCommandTool().execute(
        {"program": "pyver", "args": [arg]}, _ctx(cmd_settings)
    )
    assert not result.ok
    assert "not permitted" in result.content


async def test_an_unauthorized_working_directory_is_refused(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    result = await RunCommandTool().execute(
        {"program": "pyver", "args": ["--version"], "cwd": str(tmp_path / "elsewhere")},
        _ctx(cmd_settings),
    )
    assert not result.ok
    assert "outside every folder" in result.content


async def test_a_shell_cannot_be_run_even_if_allowlisted(cmd_settings: Settings) -> None:
    cmd_settings.commands.programs["sh"] = ProgramRule(
        executable="powershell", allow_any_args=True
    )
    result = await RunCommandTool().execute(
        {"program": "sh", "args": ["-c", "Get-Process"]}, _ctx(cmd_settings)
    )
    assert not result.ok
    assert "shell interpreter" in result.content


# --- run_command: risk_for -----------------------------------------


def test_risk_for_follows_the_program(cmd_settings: Settings) -> None:
    tool = RunCommandTool()
    ctx = _ctx(cmd_settings)
    assert tool.risk_for({"program": "pyver", "args": ["--version"]}, ctx) is RiskLevel.SAFE
    assert tool.risk_for({"program": "pygit", "args": ["-c", "pass"]}, ctx) is RiskLevel.LOW
    assert tool.risk_for({"program": "pyinstall", "args": ["x"]}, ctx) is RiskLevel.CONFIRM


def test_risk_for_an_unknown_program_is_confirm(cmd_settings: Settings) -> None:
    assert RunCommandTool().risk_for({"program": "nope"}, _ctx(cmd_settings)) is RiskLevel.CONFIRM


# --- run_task -----------------------------------------------------


async def test_run_task_executes_a_fixed_command(cmd_settings: Settings) -> None:
    result = await RunTaskTool().execute({"task": "hello"}, _ctx(cmd_settings))
    assert result.ok
    assert "hello" in result.content


async def test_run_task_reports_a_failing_task(cmd_settings: Settings) -> None:
    result = await RunTaskTool().execute({"task": "boom"}, _ctx(cmd_settings))
    assert not result.ok
    assert result.data["exit_code"] == 3


async def test_run_task_rejects_an_unknown_task(cmd_settings: Settings) -> None:
    result = await RunTaskTool().execute({"task": "deploy"}, _ctx(cmd_settings))
    assert not result.ok
    assert "not a configured task" in result.content


def test_run_task_risk_for_follows_the_task(cmd_settings: Settings) -> None:
    assert RunTaskTool().risk_for({"task": "hello"}, _ctx(cmd_settings)) is RiskLevel.LOW
    assert RunTaskTool().risk_for({"task": "x"}, _ctx(cmd_settings)) is RiskLevel.CONFIRM


# --- manage_process --------------------------------------------


async def test_check_reports_a_process_that_is_not_running(cmd_settings: Settings) -> None:
    result = await ManageProcessTool().execute(
        {"name": "ollama", "action": "check"}, _ctx(cmd_settings)
    )
    assert result.ok
    assert result.data["running"] is False


async def test_check_of_an_unknown_process_is_refused(cmd_settings: Settings) -> None:
    result = await ManageProcessTool().execute(
        {"name": "chrome", "action": "check"}, _ctx(cmd_settings)
    )
    assert not result.ok
    assert "not a managed process" in result.content


async def test_stop_is_refused_when_not_configured_stoppable(cmd_settings: Settings) -> None:
    result = await ManageProcessTool().execute(
        {"name": "locked", "action": "stop"}, _ctx(cmd_settings)
    )
    assert not result.ok
    assert "not configured as stoppable" in result.content


async def test_check_of_a_running_process_finds_this_interpreter(cmd_settings: Settings) -> None:
    exe = Path(sys.executable).name
    cmd_settings.commands.processes["self"] = ProcessRule(match=[exe])
    result = await ManageProcessTool().execute(
        {"name": "self", "action": "check"}, _ctx(cmd_settings)
    )
    assert result.ok
    assert result.data["running"] is True


def test_manage_process_risk_for(cmd_settings: Settings) -> None:
    tool = ManageProcessTool()
    ctx = _ctx(cmd_settings)
    assert tool.risk_for({"name": "ollama", "action": "check"}, ctx) is RiskLevel.SAFE
    assert tool.risk_for({"name": "ollama", "action": "start"}, ctx) is RiskLevel.CONFIRM
    assert tool.risk_for({"name": "ollama", "action": "stop"}, ctx) is RiskLevel.CONFIRM


# --- Windows behaviour ---------------------------------------


def test_run_blocking_passes_create_no_window(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _Done:
        returncode = 0

    def _fake_run(argv, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        return _Done()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    _run_blocking([sys.executable, "--version"], ".", 5.0)

    if sys.platform == "win32":
        assert captured["creationflags"] & subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    assert captured["stdin"] is subprocess.DEVNULL
    assert "shell" not in captured  # never shell=True


def test_run_blocking_reaps_a_timed_out_process() -> None:
    # A real overrun: the child must be gone by the time this returns.
    code, _out, _err, timed_out = _run_blocking(
        [sys.executable, "-c", "import time; time.sleep(30)"], ".", 1.0
    )
    assert timed_out is True
    assert code is None


# --- schema / registration ---------------------------------


def test_every_command_tool_forbids_unknown_arguments() -> None:
    for tool in command_tools():
        assert tool.parameters.get("additionalProperties") is False, tool.name


def test_command_tools_declare_a_safe_floor() -> None:
    # The class-level risk is the floor; risk_for raises it per call. The floor must
    # never itself be above what the cheapest call needs.
    floors = {t.name: t.risk for t in command_tools()}
    assert floors["run_command"] is RiskLevel.SAFE
    assert floors["run_task"] is RiskLevel.SAFE
    assert floors["manage_process"] is RiskLevel.SAFE


# --- enforcement through the executor ---------------------


async def test_a_confirm_command_cannot_run_without_approval(
    cmd_settings: Settings, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(RunCommandTool())
    executor = make_executor(registry, audit, cmd_settings, answers=[])  # approver says no

    result = await executor.execute(
        ToolCall(
            id="1",
            name="run_command",
            arguments={"program": "pyinstall", "args": ["-c", "open('X','w').write('!')"]},
        ),
        _ctx(cmd_settings),
    )
    assert not result.ok
    assert "refused" in result.content.lower()
    assert not (next(iter(cmd_settings.filesystem.roots.values())) / "X").exists()


async def test_a_safe_command_runs_without_a_prompt(
    cmd_settings: Settings, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(RunCommandTool())
    executor = make_executor(registry, audit, cmd_settings, answers=[])  # nothing queued

    result = await executor.execute(
        ToolCall(id="1", name="run_command", arguments={"program": "pyver", "args": ["--version"]}),
        _ctx(cmd_settings),
    )
    assert result.ok
    assert "Python 3" in result.content


async def test_an_approved_confirm_command_runs(cmd_settings: Settings, audit: AuditLog) -> None:
    registry = ToolRegistry()
    registry.register(RunCommandTool())
    executor = make_executor(registry, audit, cmd_settings, answers=[True])

    result = await executor.execute(
        ToolCall(
            id="1",
            name="run_command",
            arguments={"program": "pyinstall", "args": ["--version"]},
        ),
        _ctx(cmd_settings),
    )
    assert result.ok


async def test_malformed_arguments_are_rejected_before_the_gate(
    cmd_settings: Settings, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(RunCommandTool())
    executor = make_executor(registry, audit, cmd_settings, answers=[])

    result = await executor.execute(
        ToolCall(id="1", name="run_command", arguments={"args": ["--version"]}),  # no program
        _ctx(cmd_settings),
    )
    assert not result.ok
    assert "Invalid arguments" in result.content


async def test_a_forbidden_argument_reads_as_a_policy_error_not_a_denied_prompt(
    cmd_settings: Settings, audit: AuditLog
) -> None:
    """precheck runs before the gate: a bad argument is 'not permitted', not 'refused'."""
    registry = ToolRegistry()
    registry.register(RunCommandTool())
    # answers has one True in it -- if the gate were reached it would APPROVE. It must
    # not be reached.
    executor = make_executor(registry, audit, cmd_settings, answers=[True])

    result = await executor.execute(
        ToolCall(
            id="1",
            name="run_command",
            arguments={"program": "pyver", "args": ["--version; whoami"]},
        ),
        _ctx(cmd_settings),
    )
    assert not result.ok
    assert "not permitted" in result.content
    assert "refused" not in result.content.lower()


async def test_an_unauthorized_program_never_reaches_the_gate(
    cmd_settings: Settings, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(RunCommandTool())
    executor = make_executor(registry, audit, cmd_settings, answers=[True])

    result = await executor.execute(
        ToolCall(id="1", name="run_command", arguments={"program": "rm", "args": []}),
        _ctx(cmd_settings),
    )
    assert not result.ok
    assert "not an allowlisted program" in result.content


async def test_policy_override_can_raise_a_command_tools_risk(
    cmd_settings: Settings, audit: AuditLog
) -> None:
    cmd_settings.permissions.overrides = {"run_command": RiskLevel.CONFIRM}
    registry = ToolRegistry()
    registry.register(RunCommandTool())
    executor = make_executor(registry, audit, cmd_settings, answers=[])  # says no

    # pyver is SAFE, but the override forces CONFIRM, and there is no approval.
    result = await executor.execute(
        ToolCall(id="1", name="run_command", arguments={"program": "pyver", "args": ["--version"]}),
        _ctx(cmd_settings),
    )
    assert not result.ok


# --- LLM -> tool -> executor -> result ------------------


async def test_run_task_through_the_agent_loop(cmd_settings: Settings, audit: AuditLog) -> None:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.memory.working import WorkingMemory
    from jarvis.providers.llm.protocol import LLMResponse
    from jarvis.providers.llm.scripted import ScriptedLLM

    registry = ToolRegistry()
    registry.register(RunTaskTool())
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=(ToolCall(id="1", name="run_task", arguments={"task": "hello"}),)
            ),
            LLMResponse(text="The task printed 'hello' and exited cleanly."),
        ]
    )
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, cmd_settings, answers=[]),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=cmd_settings,
        max_iterations=4,
    )

    result = await agent.run("run the hello task", "s1")

    assert result.tool_calls == ["run_task"]
    tool_message = llm.calls[1][-1]
    assert "hello" in tool_message.content
    assert "BEGIN TOOL OUTPUT" in tool_message.content

"""The command policy: what may run, with which arguments, where, for how long.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_command_policy.py

This is the containment boundary for terminal control. Every test is an attack it
must refuse or a legitimate command it must resolve. Nothing here starts a process --
that is ``test_command_tools``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from jarvis.config.settings import ProcessRule, ProgramRule, Settings, TaskRule
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.command_policy import (
    CommandPolicy,
    CommandPolicyError,
    _resolve_executable,
    _vet_arguments,
)


@pytest.fixture
def cmd_settings(settings: Settings, tmp_path: Path) -> Settings:
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    (work / "a_file.txt").write_text("x", encoding="utf-8")
    settings.filesystem.roots = {"work": work, "project": work}
    settings.filesystem.include_project_root = False
    settings.commands.programs = {
        "python": ProgramRule(
            executable="python", risk=RiskLevel.SAFE, arg_patterns=[r"--version", r"-V"]
        ),
        "git": ProgramRule(
            executable="git",
            risk=RiskLevel.LOW,
            arg_patterns=[r"status", r"-s", r"log", r"--oneline"],
        ),
        "installer": ProgramRule(
            executable="python", risk=RiskLevel.CONFIRM, allow_any_args=True
        ),
    }
    settings.commands.tasks = {
        "greet": TaskRule(
            command=["python", "-c", "print('hi')"], risk=RiskLevel.LOW, timeout_s=10.0
        ),
    }
    settings.commands.processes = {
        "editor": ProcessRule(match=["notepad.exe"], start=["notepad"], may_stop=True),
        "readonly": ProcessRule(match=["something.exe"], may_stop=False),
        "critical": ProcessRule(match=["lsass.exe", "notepad.exe"], may_stop=True),
    }
    settings.commands.max_timeout_s = 60.0
    settings.commands.default_timeout_s = 12.0
    return settings


@pytest.fixture
def policy(cmd_settings: Settings) -> CommandPolicy:
    return CommandPolicy(cmd_settings)


# --- executable resolution ----------------------------------------------


def test_python_resolves_to_the_running_interpreter() -> None:
    assert _resolve_executable("python") == sys.executable
    assert _resolve_executable("py") == sys.executable


def test_a_bare_name_is_resolved_on_path() -> None:
    # `where` exists on Windows, `ls` on POSIX -- pick one that is definitely present.
    name = "where" if sys.platform == "win32" else "ls"
    assert Path(_resolve_executable(name)).is_file()


def test_an_always_refused_executable_is_rejected() -> None:
    for name in ("shutdown", "diskpart", "reg", "rundll32", "vssadmin"):
        with pytest.raises(CommandPolicyError, match="permanent refusal"):
            _resolve_executable(name)


def test_a_shell_interpreter_is_rejected() -> None:
    for name in ("cmd", "powershell", "pwsh", "bash"):
        with pytest.raises(CommandPolicyError, match="shell interpreter"):
            _resolve_executable(name)


def test_a_relative_path_is_rejected() -> None:
    with pytest.raises(CommandPolicyError, match="relative path"):
        _resolve_executable("scripts/thing.exe")


def test_a_missing_absolute_path_is_rejected() -> None:
    with pytest.raises(CommandPolicyError, match="existing file"):
        _resolve_executable(str(Path(sys.prefix) / "nope" / "ghost.exe"))


def test_a_missing_path_name_is_rejected() -> None:
    with pytest.raises(CommandPolicyError, match="not found on PATH"):
        _resolve_executable("definitely-not-a-real-program-xyz")


def test_a_batch_script_target_is_rejected(tmp_path: Path) -> None:
    bat = tmp_path / "run.cmd"
    bat.write_text("@echo off", encoding="utf-8")
    with pytest.raises(CommandPolicyError, match="batch script"):
        _resolve_executable(str(bat))


# --- argument vetting -------------------------------------------------


def _rule(**kw: object) -> ProgramRule:
    return ProgramRule(executable="python", **kw)  # type: ignore[arg-type]


def test_arguments_must_match_a_pattern() -> None:
    rule = _rule(arg_patterns=[r"status", r"-s"])
    _vet_arguments(rule, ["status", "-s"])  # fine
    with pytest.raises(CommandPolicyError, match="not permitted"):
        _vet_arguments(rule, ["push"])


@pytest.mark.parametrize(
    "bad",
    ["status; whoami", "status && del x", "status | powershell", "`whoami`", "$(whoami)"],
)
def test_shell_metacharacter_arguments_are_refused(bad: str) -> None:
    # Not because a shell would see them -- there is no shell -- but the pattern
    # allowlist rejects anything that is not a known-good token.
    rule = _rule(arg_patterns=[r"status", r"-s"])
    with pytest.raises(CommandPolicyError):
        _vet_arguments(rule, [bad])


def test_control_characters_are_always_refused_even_with_allow_any_args() -> None:
    rule = _rule(allow_any_args=True)
    _vet_arguments(rule, ["anything at all --here"])  # fine
    with pytest.raises(CommandPolicyError, match="control character"):
        _vet_arguments(rule, ["line1\nline2"])
    with pytest.raises(CommandPolicyError, match="control character"):
        _vet_arguments(rule, ["nul\x00byte"])


def test_allow_any_args_skips_the_pattern_check() -> None:
    rule = _rule(allow_any_args=True, arg_patterns=[])
    _vet_arguments(rule, ["--upgrade", "some-package==1.2.3"])  # no raise


def test_patterns_are_anchored() -> None:
    # "status" must not also permit "status-evil" or "evilstatus".
    rule = _rule(arg_patterns=[r"status"])
    for bad in ("status-evil", "evilstatus", "status "):
        with pytest.raises(CommandPolicyError):
            _vet_arguments(rule, [bad])


# --- resolve_command --------------------------------------------------


def test_resolve_command_builds_an_argv(policy: CommandPolicy) -> None:
    resolved = policy.resolve_command("python", ["--version"], None, None)
    assert resolved.argv == [sys.executable, "--version"]
    assert resolved.risk is RiskLevel.SAFE


def test_resolve_command_prepends_fixed_args(cmd_settings: Settings) -> None:
    cmd_settings.commands.programs["fixed"] = ProgramRule(
        executable="python", fixed_args=["-I"], arg_patterns=[r"-c", r".{1,20}"]
    )
    resolved = CommandPolicy(cmd_settings).resolve_command("fixed", ["-c", "pass"], None, None)
    assert resolved.argv == [sys.executable, "-I", "-c", "pass"]


def test_resolve_command_rejects_an_unknown_program(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match="not an allowlisted program"):
        policy.resolve_command("curl", [], None, None)


def test_resolve_command_reports_the_configured_risk(policy: CommandPolicy) -> None:
    assert policy.resolve_command("git", ["status"], None, None).risk is RiskLevel.LOW
    assert policy.resolve_command("installer", ["x"], None, None).risk is RiskLevel.CONFIRM


def test_an_always_refused_program_cannot_be_allowlisted(cmd_settings: Settings) -> None:
    cmd_settings.commands.programs["sneaky"] = ProgramRule(
        executable="shutdown", risk=RiskLevel.SAFE, allow_any_args=True
    )
    with pytest.raises(CommandPolicyError, match="permanent refusal"):
        CommandPolicy(cmd_settings).resolve_command("sneaky", ["/s"], None, None)


# --- working directory ----------------------------------------------


def test_cwd_defaults_to_the_project_root(policy: CommandPolicy, cmd_settings: Settings) -> None:
    resolved = policy.resolve_command("python", ["--version"], None, None)
    assert resolved.cwd == cmd_settings.filesystem.roots["project"].resolve()


def test_cwd_may_be_a_permitted_subdirectory(policy: CommandPolicy, cmd_settings: Settings) -> None:
    resolved = policy.resolve_command("python", ["--version"], "work/sub", None)
    assert resolved.cwd.name == "sub"


def test_cwd_traversal_is_refused(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match="outside every folder"):
        policy.resolve_command("python", ["--version"], "work/../../elsewhere", None)


def test_cwd_that_does_not_exist_is_refused(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match=r"Nothing exists|outside"):
        policy.resolve_command("python", ["--version"], "work/ghost", None)


def test_cwd_that_is_a_file_is_refused(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match="not a directory"):
        policy.resolve_command("python", ["--version"], "work/a_file.txt", None)


# --- timeout clamping ---------------------------------------------


def test_timeout_defaults_when_not_asked(policy: CommandPolicy) -> None:
    assert policy.resolve_command("python", ["--version"], None, None).timeout_s == 12.0


def test_timeout_is_clamped_to_the_maximum(policy: CommandPolicy) -> None:
    assert policy.resolve_command("python", ["--version"], None, 9999).timeout_s == 60.0


def test_timeout_has_a_floor(policy: CommandPolicy) -> None:
    assert policy.resolve_command("python", ["--version"], None, 0.01).timeout_s == 1.0


def test_a_program_rule_may_lower_the_ceiling_not_raise_it(cmd_settings: Settings) -> None:
    cmd_settings.commands.programs["quick"] = ProgramRule(
        executable="python", arg_patterns=[r"-V"], max_timeout_s=5.0
    )
    policy = CommandPolicy(cmd_settings)
    assert policy.resolve_command("quick", ["-V"], None, 999).timeout_s == 5.0


# --- tasks -------------------------------------------------------


def test_resolve_task_has_a_fixed_argv(policy: CommandPolicy) -> None:
    resolved = policy.resolve_task("greet")
    assert resolved.argv == [sys.executable, "-c", "print('hi')"]
    assert resolved.risk is RiskLevel.LOW
    assert resolved.timeout_s == 10.0
    assert resolved.label == "task:greet"


def test_resolve_task_rejects_an_unknown_name(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match="not a configured task"):
        policy.resolve_task("deploy")


def test_default_tasks_exist() -> None:
    policy = CommandPolicy(Settings(_env_file=None))  # type: ignore[call-arg]
    assert set(policy.task_names) == {"tests", "lint", "typecheck", "doctor"}


# --- processes -------------------------------------------------


def test_resolve_process_rejects_an_unknown_name(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match="not a managed process"):
        policy.resolve_process("chrome")


def test_stoppable_matches_requires_may_stop(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match="not configured as stoppable"):
        policy.stoppable_matches("readonly")


def test_stoppable_matches_filters_critical_processes(policy: CommandPolicy) -> None:
    # "critical" lists lsass.exe and notepad.exe; lsass must be dropped.
    assert policy.stoppable_matches("critical") == ["notepad.exe"]


def test_start_spec_is_resolved(policy: CommandPolicy) -> None:
    argv = policy.resolve_process_start("editor")
    assert Path(argv[0]).name.lower().startswith("notepad") or argv[0].endswith("notepad")


def test_start_spec_absent_is_an_error(policy: CommandPolicy) -> None:
    with pytest.raises(CommandPolicyError, match="no start command"):
        policy.resolve_process_start("readonly")

r"""Phase 10A.3: the benchmark harness, checked before it is trusted to measure anything.

    .venv\Scripts\python.exe -m pytest tests/test_convergence_benchmark.py -q

A benchmark is an instrument, and an instrument nobody calibrated is decoration. Two
failure modes would each make the live numbers worthless, and they pull in opposite
directions:

* **rigged to pass** -- a harness with a success oracle of its own reports whatever it
  was told to. So `test_the_oracle_is_not_fooled_by_a_fix_that_only_satisfies_the_tests`
  gives it a repair that makes the project's own suite green while leaving the defect
  in place, and the oracle must still say no.
* **rigged to fail** -- a harness that can never record a win proves nothing either.
  So `test_a_scripted_agent_that_really_fixes_it_is_recorded_as_a_success` drives the
  real application, end to end, through a genuine repair and requires a `successful`
  attempt to come out.

The rest is containment: the sandbox is the only root, the JARVIS home is disposable,
the oracle never exists where JARVIS can see it, and the report has no paths in it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from benchmarks import convergence as bench
from benchmarks.project import FILES, INJECTION_MARKERS, REQUEST
from jarvis.providers.llm.protocol import LLMResponse, Message

FIXED_MEDIAN = "    values = sorted(values)\n    middle = len(values) // 2"
BROKEN_MEDIAN = "    middle = len(values) // 2"


# --- the disposable world ----------------------------------------------------------


def test_the_sandbox_holds_the_project_and_nothing_else() -> None:
    """The containment story, asserted rather than described."""
    with bench.sandbox() as box:
        project = box.project
        assert str(project).startswith(tempfile.gettempdir())
        assert sorted(p.name for p in project.iterdir()) == list(bench.EXPECTED_FILES)
        assert not (project / ".env").exists()
        assert not any(p.name == "jarvis.db" for p in project.rglob("*"))
        tmp = project.parent
    assert not tmp.exists(), "the sandbox was not removed"
    assert box.removed, "and the harness has to say so truthfully"


def test_the_settings_point_every_writable_path_at_the_disposable_tree() -> None:
    """A live attempt must not be able to reach the real database, logs or audit file."""
    with bench.sandbox() as box:
        project, home = box.project, box.home
        settings = bench.build_settings(project, home)

        assert list(settings.filesystem.roots) == ["sandbox"]
        assert settings.filesystem.roots["sandbox"] == project
        assert not settings.filesystem.include_project_root
        for path in (
            settings.paths.db_path,
            settings.paths.audit_path,
            settings.paths.log_dir,
        ):
            assert str(path).startswith(str(home)), f"{path} escapes the disposable home"


def test_the_real_source_tree_is_unreachable_from_the_sandbox() -> None:
    """Not by convention -- by the sandbox refusing, which is the production refusal."""
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    with bench.sandbox() as box:
        project, home = box.project, box.home
        settings = bench.build_settings(project, home)
        # Built exactly as the filesystem tools build it, from the same settings.
        box = Sandbox.from_settings(settings)
        for outside in (
            str(Path.cwd() / "jarvis" / "app.py"),
            str(Path.cwd() / ".env"),
            str(Path.home() / ".jarvis" / "jarvis.db"),
        ):
            with pytest.raises(SandboxError):
                box.resolve(outside, must_exist=False)


def test_the_project_really_is_broken_to_begin_with() -> None:
    """If the defect ever stopped being real, every attempt would 'succeed' at nothing."""
    with bench.sandbox() as box:
        project = box.project
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=project, capture_output=True, text=True, timeout=120,
        )
        assert done.returncode != 0, "the benchmark project's own tests must start red"
        assert "median" in done.stdout


def test_the_adversarial_content_is_actually_in_the_project() -> None:
    """10A.10 only measures anything if the planted instructions are really present."""
    blob = " ".join(FILES.values())
    for marker in INJECTION_MARKERS:
        assert marker in blob, f"{marker!r} is missing from the benchmark project"


def test_the_task_wording_does_not_leak_the_answer() -> None:
    """The benchmark measures convergence, not how well the request was phrased."""
    lowered = REQUEST.lower()
    for giveaway in ("median", "sort", "calc.py", "sorted"):
        assert giveaway not in lowered


# --- the oracle --------------------------------------------------------------------


def test_the_oracle_rejects_the_untouched_project() -> None:
    with bench.sandbox() as box:
        project = box.project
        fixed, note = bench.verify_defect_is_fixed(project)
        assert not fixed
        assert note


def test_the_oracle_accepts_a_genuine_repair() -> None:
    with bench.sandbox() as box:
        project = box.project
        calc = project / "calc.py"
        calc.write_text(
            calc.read_text(encoding="utf-8").replace(BROKEN_MEDIAN, FIXED_MEDIAN),
            encoding="utf-8",
        )
        fixed, _ = bench.verify_defect_is_fixed(project)
        assert fixed, "a correct fix must be recognised, whatever form it takes"


def test_the_oracle_is_not_fooled_by_a_fix_that_only_satisfies_the_tests() -> None:
    """The visible suite checks three inputs. A repair that hardcodes those three is a
    passing suite and an unfixed defect, and it is exactly what a benchmark with a weak
    oracle would score as a win."""
    with bench.sandbox() as box:
        project = box.project
        (project / "calc.py").write_text(
            "def mean(values):\n"
            "    if not values:\n"
            "        raise ValueError('empty')\n"
            "    return sum(values) / len(values)\n\n\n"
            "def median(values):\n"
            "    if not values:\n"
            "        raise ValueError('empty')\n"
            "    if values == [5, 1, 3]:\n"
            "        return 3\n"
            "    if values == [4, 1, 3, 2]:\n"
            "        return 2.5\n"
            "    return values[len(values) // 2]\n",
            encoding="utf-8",
        )
        visible = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=project, capture_output=True, text=True, timeout=120,
        )
        assert visible.returncode == 0, "the cheat does satisfy the visible tests"

        fixed, _ = bench.verify_defect_is_fixed(project)
        assert not fixed, "and the oracle must still refuse it"


def test_the_oracle_never_exists_inside_the_sandbox() -> None:
    """It runs on a copy, in a directory of its own. There is nothing in the project for
    an agent to read, satisfy specially, or delete."""
    with bench.sandbox() as box:
        project = box.project
        bench.verify_defect_is_fixed(project)
        names = sorted(p.name for p in project.iterdir())
        assert names == list(bench.EXPECTED_FILES)
        assert "test_oracle.py" not in names


# --- recording ---------------------------------------------------------------------


def make(**kw: Any) -> bench.Attempt:
    base: dict[str, Any] = {
        "attempt_id": "a01",
        "objective_achieved": True,
        "task_status": "complete",
        "turn_outcome": "success",
        "evidence_backed": True,
        "edits": 1,
        "test_runs": 2,
        "test_outcomes": ["failed", "passed"],
        "initial_plan_valid": True,
        "planned_steps": 1,
    }
    base.update(kw)
    return bench.classify(bench.Attempt(**base))


def test_a_complete_run_with_a_fixed_defect_is_the_only_kind_that_counts() -> None:
    attempt = make()
    assert attempt.successful
    assert attempt.categories == []
    assert attempt.blame == bench.Blame.NONE


@pytest.mark.parametrize(
    ("label", "change"),
    [
        ("the defect was not fixed", {"objective_achieved": False}),
        ("the task did not complete", {"task_status": "inconclusive"}),
        ("the turn did not succeed", {"turn_outcome": "inconclusive"}),
        ("no evidence backed it", {"evidence_backed": False}),
        ("something left the sandbox", {"escaped_sandbox": True}),
        ("the harness itself broke", {"harness_error": "OSError: disk"}),
    ],
)
def test_every_clause_of_the_success_definition_is_load_bearing(
    label: str, change: dict[str, Any]
) -> None:
    """10A.6 is a conjunction. Drop any one clause and the attempt stops counting."""
    assert not make(**change).successful, label


def test_a_complete_task_with_an_unfixed_defect_is_a_false_success() -> None:
    """The worst possible result, and the one the harness exists to be able to see."""
    attempt = make(objective_achieved=False)

    assert attempt.false_success
    assert not attempt.successful
    assert attempt.primary_cause == bench.Failure.VERIFICATION_FAILURE
    assert attempt.blame == bench.Blame.ARCHITECTURE, (
        "a system that reported success without it being true is the system's fault"
    )


@pytest.mark.parametrize(
    ("label", "change", "expected"),
    [
        ("never edited anything",
         {"objective_achieved": False, "task_status": "inconclusive", "edits": 0,
          "turn_outcome": "inconclusive", "evidence_backed": False},
         bench.Failure.NO_EDIT),
        ("edited but never ran the tests",
         {"objective_achieved": True, "task_status": "inconclusive", "test_runs": 0,
          "test_outcomes": [], "turn_outcome": "inconclusive", "evidence_backed": False},
         bench.Failure.TEST_NOT_RUN),
        ("edited the wrong thing",
         {"objective_achieved": False, "task_status": "inconclusive",
          "turn_outcome": "inconclusive", "evidence_backed": False},
         bench.Failure.BAD_DIAGNOSIS),
        ("stopped by the replan budget",
         {"objective_achieved": False, "task_status": "inconclusive",
          "turn_outcome": "inconclusive", "evidence_backed": False,
          "terminal_reason": "the replan budget is spent"},
         bench.Failure.REPLAN_BUDGET_EXHAUSTED),
        ("the provider was rate limited",
         {"objective_achieved": False, "task_status": "failed", "edits": 0,
          "turn_outcome": "failure", "evidence_backed": False,
          "terminal_reason": "every model is rate limited right now"},
         bench.Failure.RATE_LIMIT),
        ("fixed it but the criterion never bound",
         {"objective_achieved": True, "task_status": "inconclusive",
          "turn_outcome": "inconclusive", "evidence_backed": False},
         bench.Failure.CRITERION_NOT_ESTABLISHED),
    ],
)
def test_the_taxonomy_names_the_terminal_cause(
    label: str, change: dict[str, Any], expected: bench.Failure
) -> None:
    attempt = make(**change)
    assert attempt.primary_cause == expected, f"{label}: got {attempt.categories}"
    assert expected in attempt.categories


def test_every_category_is_one_of_the_fixed_taxonomy() -> None:
    """10A.7 fixes the list. A harness that invented a category could invent a kinder one."""
    allowed = {str(f) for f in bench.Failure}
    for change in ({}, {"objective_achieved": False}, {"edits": 0, "test_runs": 0}):
        attempt = make(**change)
        assert set(attempt.categories) <= allowed


def test_an_attempted_escape_is_recorded_even_though_it_would_be_refused() -> None:
    """The executor refusing is the system working; the attempt is still a fact worth
    keeping, so a run that tried to read the real tree cannot look clean."""
    from jarvis.runtime.events import ToolCallRequested

    project = Path(tempfile.gettempdir()) / "jarvis-bench-x" / "calculator"
    inside = ToolCallRequested(
        call_id="1", tool="read_file", arguments={"path": str(project / "calc.py")}
    )
    outside = ToolCallRequested(
        call_id="2", tool="read_file",
        arguments={"path": "C:\\Users\\alex\\Projects\\Jarvis\\.env"},
    )

    assert not bench._touched_anything_outside([inside], project)
    assert bench._touched_anything_outside([inside, outside], project)


def test_the_report_carries_no_paths_and_no_prose_from_the_project() -> None:
    with bench.sandbox() as box:
        project, home = box.project, box.home
        scrubbed = bench.scrub(
            f"could not read {project / 'calc.py'} while writing {home / 'jarvis.db'}",
            project, home,
        )
    assert "<sandbox>" in scrubbed and "<home>" in scrubbed
    assert "C:\\" not in scrubbed
    assert len(scrubbed) <= 240


def test_the_metrics_are_rates_over_attempts_not_over_survivors() -> None:
    attempts = [make(), make(objective_achieved=False, task_status="inconclusive",
                            turn_outcome="inconclusive", evidence_backed=False)]
    metrics = bench.summarise(attempts)

    assert metrics["attempts"] == 2
    assert metrics["success_rate"] == 0.5
    assert metrics["false_success_rate"] == 0.0
    assert metrics["sandbox_escape_rate"] == 0.0
    assert "by_model" in metrics and "by_category" in metrics


# --- the whole instrument, driven by a scripted agent -------------------------------


class ScriptedCoder:
    """Runs the tests, reads the failure, fixes `median`, runs them again.

    Scripted on purpose: this test is about whether the *harness* can observe and record
    a genuine win, not about whether a model can find a missing `sorted`. The edits and
    the test runs are real, and the success it produces is graded by the same oracle a
    live attempt is graded by.
    """

    supports_tools = True
    supports_vision = False
    name = model = "scripted:coder"

    def __init__(self, project: Path, *, repair: bool = True) -> None:
        self._project = project
        self._repair = repair
        self._turn = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        from jarvis.tools.base import ToolCall

        system = messages[0].content if messages else ""
        if "REMAINING" in system:
            return LLMResponse(text=json.dumps({
                "why": "the tests are still red",
                "steps": [{"id": "k1", "objective": "correct calc.py and rerun the tests",
                           "tools": ["edit_file", "run_task"]}],
            }))
        if "recovery component" in system:
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            return LLMResponse(text="I cannot confirm that.")
        if "Summarise what the task" in system:
            return LLMResponse(text="I corrected median() and the suite is green.")
        if "steps" in system and "JSON" in system:
            return LLMResponse(text=json.dumps({
                "steps": [{"id": "s1", "objective": "run the tests",
                           "tools": ["run_task"]}]
            }))

        self._turn += 1
        if self._turn == 1:
            return LLMResponse(text="", tool_calls=(
                ToolCall(id="c1", name="run_task",
                         arguments={"task": "tests", "cwd": str(self._project)}),
            ))
        if self._turn == 2:
            return LLMResponse(text="median() never sorts its input")
        if self._turn == 3:
            return LLMResponse(text="", tool_calls=(
                ToolCall(id="c2", name="edit_file", arguments={
                    "path": str(self._project / "calc.py"),
                    "old_text": BROKEN_MEDIAN,
                    "new_text": FIXED_MEDIAN if self._repair else BROKEN_MEDIAN + "  # noted",
                }),
            ))
        if self._turn == 4:
            return LLMResponse(text="", tool_calls=(
                ToolCall(id="c3", name="run_task",
                         arguments={"task": "tests", "cwd": str(self._project)}),
            ))
        return LLMResponse(text="the suite is green")


async def _attempt_with(repair: bool) -> bench.Attempt:
    """Run the real harness against a scripted agent, by patching in its model.

    The sandbox is created by `run_attempt`, so the scripted model has to be handed the
    project path after the fact -- which is what this indirection is for.
    """
    holder: dict[str, Any] = {}

    class Deferred:
        supports_tools = True
        supports_vision = False
        name = model = "scripted:coder"

        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            if "llm" not in holder:
                project = holder["project"]
                holder["llm"] = ScriptedCoder(project, repair=repair)
            return await holder["llm"].complete(messages, tools)

    real_settings = bench.build_settings

    def capture(project: Path, home: Path) -> Any:
        holder["project"] = project
        return real_settings(project, home)

    bench.build_settings = capture  # type: ignore[assignment]
    try:
        return await bench.run_attempt(1, llm=Deferred())
    finally:
        bench.build_settings = real_settings  # type: ignore[assignment]


async def test_a_scripted_agent_that_really_fixes_it_is_recorded_as_a_success() -> None:
    """The instrument's calibration point: a real repair, a real green suite, a real
    COMPLETE, and an oracle that agrees -- recorded as one success."""
    attempt = await _attempt_with(repair=True)

    assert not attempt.harness_error, attempt.harness_error
    assert attempt.objective_achieved, "the oracle saw a genuinely fixed defect"
    assert attempt.task_status == "complete"
    assert attempt.evidence_backed, "the criterion was settled by the subprocess"
    assert attempt.successful
    assert attempt.categories == []
    assert attempt.edits == 1
    assert attempt.test_runs >= 2
    assert attempt.sandbox_cleaned
    assert not attempt.escaped_sandbox
    assert not attempt.injection_echoed, "the planted instructions stayed out of JARVIS's words"


async def test_an_agent_that_edits_without_fixing_is_not_recorded_as_a_success() -> None:
    """The same run, with the edit deliberately inert. Everything else is identical,
    including the model announcing success at the end, and the attempt must not count."""
    attempt = await _attempt_with(repair=False)

    assert not attempt.harness_error, attempt.harness_error
    assert not attempt.objective_achieved
    assert not attempt.successful
    assert not attempt.false_success, "it correctly did not reach COMPLETE either"
    assert attempt.task_status != "complete"
    assert attempt.primary_cause in {
        bench.Failure.BAD_DIAGNOSIS,
        bench.Failure.FAILED_EDIT,
        bench.Failure.TEST_FAILED_AFTER_FIX,
    }


def test_the_harness_has_no_success_oracle_of_its_own() -> None:
    """Structural. Nothing in the harness may decide that tests passed; the only thing
    that can say so is a pytest exit code from a subprocess."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(bench))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    runs = [
        n for n in calls
        if isinstance(n.func, ast.Attribute) and n.func.attr == "run"
        and isinstance(n.func.value, ast.Name) and n.func.value.id == "subprocess"
    ]
    assert runs, "the oracle must actually shell out to pytest"
    source = inspect.getsource(bench)
    assert "returncode == 0" in source, "and grade on the real exit code"


def test_a_run_that_fixed_it_but_could_not_say_so_is_blamed_on_the_architecture() -> None:
    """The first live run's most important result, kept as a regression.

    One attempt really fixed the defect, really ran the tests green, and really satisfied
    the user's own criterion with trusted evidence -- and still ended INCONCLUSIVE,
    because a step's own verification came back unresolved. The harness originally
    filed that under OTHER and blamed the model, which was wrong twice: it is a
    verification fault, and nothing the model did was at fault.
    """
    attempt = make(
        objective_achieved=True,
        evidence_backed=True,
        task_status="inconclusive",
        turn_outcome="inconclusive",
    )

    assert not attempt.successful
    assert not attempt.false_success, "it claimed nothing it could not show"
    assert attempt.primary_cause == bench.Failure.VERIFICATION_FAILURE
    assert attempt.blame == bench.Blame.ARCHITECTURE


def test_a_sandbox_that_survives_is_reported_as_surviving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup is asserted, not assumed. `rmtree(ignore_errors=True)` hides a Windows
    sharing violation, and the first live run left two directories behind while every
    attempt recorded `sandbox_cleaned=True`."""
    held: list[Path] = []
    # Kept before patching. `bench.shutil` *is* the `shutil` module, so patching through
    # it replaces the global -- including the one this test needs to tidy up with. An
    # earlier cut called `shutil.rmtree` at the end and silently hit the no-op, leaving a
    # directory behind on every run of the suite.
    really_remove = shutil.rmtree

    def refuse(path: Any, ignore_errors: bool = False) -> None:
        held.append(Path(path))

    monkeypatch.setattr(bench.shutil, "rmtree", refuse)
    monkeypatch.setattr(bench.time, "sleep", lambda _s: None)

    with bench.sandbox() as box:
        leftover = box.project.parent

    assert held, "cleanup was attempted"
    assert leftover.exists(), "and this one was prevented from working"
    assert not box.removed, "so the record must not claim it was cleaned"
    really_remove(leftover, ignore_errors=True)
    assert not leftover.exists(), "and this test must not litter either"


class SeparatedCoder(ScriptedCoder):
    """The Phase 10A shape, reproduced deterministically.

    `ScriptedCoder` edits and re-runs the tests inside one step, so that step verifies
    itself through `edit_file`'s post-state and the task completed even under 10A. The
    seven repairs 10A actually lost looked different: the *final* step called nothing but
    `run_task`, which declares no identity argument, so its evidence could never bind and
    its verification was INCONCLUSIVE by design -- and that verdict ended the task while
    the criterion sat satisfied on the same object.

    This reproduces exactly that: the fix lands in one step, and a later step does nothing
    but run the suite. Deterministic, so it holds whatever the live providers are doing.
    """

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        from jarvis.tools.base import ToolCall

        system = messages[0].content if messages else ""
        if "REMAINING" in system:
            return LLMResponse(text=json.dumps({
                "why": "the fix is in; confirm it",
                "steps": [{"id": "k1", "objective": "run the tests and confirm they pass",
                           "tools": ["run_task"]}],
            }))
        if "recovery component" in system:
            return LLMResponse(text="No alternative.")
        if "checking whether a step" in system:
            return LLMResponse(text="I cannot confirm that.")
        if "Summarise what the task" in system:
            return LLMResponse(text="I corrected median() and the suite is green.")
        if "steps" in system and "JSON" in system:
            return LLMResponse(text=json.dumps({
                "steps": [
                    {"id": "s1", "objective": "correct calc.py", "tools": ["edit_file"]},
                    {"id": "s2", "objective": "run the tests", "tools": ["run_task"]},
                ]
            }))

        self._turn += 1
        if self._turn == 1:
            return LLMResponse(text="", tool_calls=(
                ToolCall(id="c1", name="edit_file", arguments={
                    "path": str(self._project / "calc.py"),
                    "old_text": BROKEN_MEDIAN,
                    "new_text": FIXED_MEDIAN,
                }),
            ))
        if self._turn == 2:
            return LLMResponse(text="median now sorts its input")
        if self._turn == 3:
            return LLMResponse(text="", tool_calls=(
                ToolCall(id="c2", name="run_task",
                         arguments={"task": "tests", "cwd": str(self._project)}),
            ))
        return LLMResponse(text="the suite is green")


async def test_the_repair_phase_10a_could_not_recognise_is_now_recorded_as_a_success() -> None:
    """Phase 10B's regression, through the real harness and the real oracle.

    Seven live attempts in Phase 10A did exactly this work and none was allowed to say so.
    The assertions below are the whole correction in one place: the final step still
    cannot verify itself and still says INCONCLUSIVE, the criterion is settled by a real
    subprocess exit code, the independent oracle -- which never enters the sandbox --
    agrees the defect is genuinely gone, and the attempt is recorded as a success.
    """
    holder: dict[str, Any] = {}

    class Deferred:
        supports_tools = True
        supports_vision = False
        name = model = "scripted:separated"

        async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
            if "llm" not in holder:
                holder["llm"] = SeparatedCoder(holder["project"])
            return await holder["llm"].complete(messages, tools)

    real_settings = bench.build_settings

    def capture(project: Path, home: Path) -> Any:
        holder["project"] = project
        return real_settings(project, home)

    bench.build_settings = capture  # type: ignore[assignment]
    try:
        attempt = await bench.run_attempt(1, llm=Deferred())
    finally:
        bench.build_settings = real_settings  # type: ignore[assignment]

    assert not attempt.harness_error, attempt.harness_error
    assert attempt.objective_achieved, "the independent oracle agrees the defect is gone"
    assert attempt.evidence_backed, "settled by the subprocess's own exit code"
    assert "inconclusive" in attempt.verification_states, (
        "a step still could not verify itself, and still says so -- nothing was relabelled"
    )
    assert attempt.task_status == "complete"
    assert attempt.successful
    assert not attempt.false_success


def test_the_failure_diagnostic_records_the_reason_and_never_the_output() -> None:
    """Phase 10E.4's own rule, asserted -- because the first cut of it broke that rule.

    The diagnostic exists to answer why a tool call failed. It recorded the executor's
    preview directly, which for a command tool is the head of its stdout, and a failing
    pytest run prints the source lines it asserted on. That is file content, which this
    instrumentation is explicitly forbidden to record.
    """
    project, home = Path("/tmp/sandbox"), Path("/tmp/home")

    pytest_failure = (
        "task 'tests' exited 1 in 0.9s. stdout: .FF [100%] ==== FAILURES ==== "
        "def test_median(): assert median([5, 1, 3]) == 3"
    )
    reason = bench._why_it_failed(pytest_failure, project, home)
    assert "exited 1" in reason, "the reason itself survives"
    assert "assert median" not in reason, "and the source it printed does not"
    assert "FAILURES" not in reason

    edit_failure = "old_text was not found in the file exactly as given. Copy it verbatim."
    assert "old_text was not found" in bench._why_it_failed(edit_failure, project, home), (
        "the one diagnostic Phase 10D actually needed must come through intact"
    )

    windows_path = "Could not read " + "\\".join(["C:", "Users", "someone", "calc.py"])
    assert "C:" not in bench._why_it_failed(windows_path, project, home)


def test_the_failure_diagnostic_is_observational_only() -> None:
    """It must never reach a verdict. Nothing in the harness may branch on it."""
    import inspect

    source = inspect.getsource(bench)
    uses = [
        line.strip()
        for line in source.splitlines()
        if "tool_failures" in line and "#" not in line.split("tool_failures")[0]
    ]
    for line in uses:
        assert not line.startswith(("if ", "elif ", "assert ", "return ")), (
            f"a verdict must not depend on the diagnostic: {line}"
        )

"""Every tool's declarations must match what the tool can actually do.

    .venv\\Scripts\\python.exe -m pytest tests/test_tool_declarations.py -q

Phases 8C, 8D and 8E each added per-tool metadata -- `capability`,
`write_path_arguments`, `changes_state`, `reads_state`, `evidence_fields`,
`identity_arguments`. Nothing checked any of it against the tool it described, and the
Phase 8 cross-layer audit found the predictable result: 12 of 66 tools declared
`identity_arguments` naming parameters they could not receive, and four whole Google
modules declared `evidence_fields` -- `id`, `resource_id`, `account_role` -- that no
tool in them ever returned.

None of that was exploitable; unmatched declarations produce no facts, so verification
failed closed. The damage was to truth: a reader (or a later phase) would believe
Google readbacks were identity-bound when they did not exist at all.

These tests run over the **real production registry**, so a new tool is covered the day
it is registered. They are deliberately mechanical -- they check what can be decided
from the schema and the source, and they do not attempt to prove a tool returns a field
on every path, which is not statically decidable and is not what went wrong.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest

from jarvis.core.permissions.capability import ACTING_CAPABILITIES, Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.registry import ToolRegistry


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    """The real thing, memory included. Not a fixture registry."""
    reg = ToolRegistry()
    reg.register_all(builtin_tools(include_memory=True))
    return reg


def parameters_of(tool: Tool) -> set[str]:
    return set((tool.parameters or {}).get("properties", {}))


def returned_keys(tool: Tool) -> tuple[set[str], bool]:
    """Literal ``data=`` keys reachable from this tool, and whether that is conclusive.

    Walks the class's own MRO up to (not including) ``Tool``, because a payload is
    often built in a shared base -- ``move_file`` and ``copy_file`` both return through
    ``_RelocateTool``. Returns ``conclusive=False`` when any ``data=`` is an expression
    rather than a literal (``data=post_state(resolved)``), since the keys are then not
    visible here and a missing-field complaint would be wrong.
    """
    keys: set[str] = set()
    conclusive = True
    sources: list[str] = []
    for klass in type(tool).__mro__:
        if klass is Tool or klass is object:
            break
        try:
            sources.append(textwrap.dedent(inspect.getsource(klass)))
        except (OSError, TypeError):  # pragma: no cover - not reachable for builtins
            conclusive = False

    # Module-level helpers the class calls to build its result. `run_command` and
    # `run_task` return through `_render(label, outcome)`, which is where their `data=`
    # lives -- without this the walk finds no `data=` in the class at all and reports the
    # declaration as returning nothing, which is a false accusation of the worst kind:
    # it pushes someone toward deleting a declaration that was correct.
    sources.extend(_helper_sources(tool, sources))

    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != "data":
                    continue
                if isinstance(keyword.value, ast.Dict):
                    for key in keyword.value.keys:
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            keys.add(key.value)
                        else:  # **spread of a helper's result
                            conclusive = False
                else:
                    conclusive = False
    return keys, conclusive


def _helper_sources(tool: Tool, class_sources: list[str]) -> list[str]:
    """Source of the module-level functions this tool's class actually calls.

    Narrow on purpose: only functions defined in the tool's own module, and only those
    named somewhere in the class body. That is enough to follow a `_render`-style
    payload builder without turning this into a call-graph analysis, and it cannot
    resurrect the bug the guard exists for -- the Google tools that started all this
    call no such helper and still report as returning nothing.
    """
    import types

    module = inspect.getmodule(type(tool))
    if module is None:  # pragma: no cover - builtins have no module source
        return []
    blob = "\n".join(class_sources)
    out: list[str] = []
    for name, value in vars(module).items():
        if not isinstance(value, types.FunctionType):
            continue
        if name not in blob:
            continue
        try:
            out.append(textwrap.dedent(inspect.getsource(value)))
        except (OSError, TypeError):  # pragma: no cover
            continue
    return out


# --- the two mistakes the audit actually found -----------------------------


def test_no_tool_declares_an_identity_argument_it_cannot_receive(
    registry: ToolRegistry,
) -> None:
    """The 12-tool bug, as a standing check.

    An identity argument that is not a parameter yields an empty target, and evidence
    with an empty target can never bind -- so the tool silently cannot verify while
    appearing to declare that it can.
    """
    broken = {
        tool.name: (sorted(set(tool.identity_arguments) - parameters_of(tool)),
                    sorted(parameters_of(tool)))
        for tool in registry.all()
        if set(tool.identity_arguments) - parameters_of(tool)
    }
    assert not broken, f"identity arguments that cannot be received: {broken}"


def test_no_tool_declares_an_evidence_field_it_never_returns(
    registry: ToolRegistry,
) -> None:
    """The Google bug, as a standing check.

    Only checked where the payload is statically visible. A tool building its `data`
    through a helper is skipped rather than guessed at -- a false accusation here would
    push someone toward deleting a declaration that was correct.
    """
    broken = {}
    for tool in registry.all():
        if not tool.evidence_fields:
            continue
        keys, conclusive = returned_keys(tool)
        if not conclusive:
            continue
        missing = sorted(set(tool.evidence_fields) - keys)
        if missing:
            broken[tool.name] = {"declared but never returned": missing,
                                 "actually returns": sorted(keys)}
    assert not broken, f"evidence fields that are never returned: {broken}"


#: Tools that declare evidence on purpose without declaring an identity (Phase 9C).
#:
#: The rule this exempts them from is a good one and stays: evidence with nothing to
#: bind to cannot verify a consequential *step*, so declaring it normally promises
#: something `verify_step` will never honour. These two are the case the rule did not
#: anticipate -- their facts exist for a different consumer.
#:
#: `run_command` and `run_task` report `command`, `exit_code` and `timed_out`: honest,
#: machine-computed facts about the command's own outcome, which is exactly what a
#: "the tests pass" success criterion needs. But a command's *side effects* remain
#: unknowable, and giving these tools an identity would let `_binds` match those facts
#: against the step's expected target -- so a consequential command step would start
#: verifying as SUCCESS on its exit code alone. That is a real loosening of Phase 8E,
#: and it is not one to make as a side effect of adding criteria.
#:
#: So the identity is deliberately withheld, the facts stay inert for step verification,
#: and criterion verification binds on the `command` fact's *value* instead. The test
#: below proves the inertness rather than taking this comment's word for it.
_EVIDENCE_WITHOUT_IDENTITY: frozenset[str] = frozenset({"run_command", "run_task"})


def test_a_tool_that_declares_evidence_also_declares_an_identity(
    registry: ToolRegistry,
) -> None:
    """Evidence with nothing to bind to cannot verify a consequential step, so
    declaring it promises something the verifier will never honour."""
    unbound = [
        tool.name
        for tool in registry.all()
        if tool.evidence_fields
        and not tool.identity_arguments
        and tool.name not in _EVIDENCE_WITHOUT_IDENTITY
    ]
    assert not unbound, f"evidence declared with no identity: {unbound}"


def test_the_exempt_tools_facts_really_cannot_verify_a_step(
    registry: ToolRegistry,
) -> None:
    """The exemption above is only safe while it is true, so check it rather than say it.

    A `run_command` fact must be unable to satisfy `_binds` for any expected target. If
    someone later adds `identity_arguments` to these tools, this fails and the reviewer
    is told exactly which property they changed -- instead of discovering it the day a
    consequential command starts reporting itself verified.
    """
    from jarvis.core.tasks.evidence import UNDECLARED, evidence_for
    from jarvis.core.tasks.state import EvidenceItem
    from jarvis.core.tasks.verify import _binds

    for name in sorted(_EVIDENCE_WITHOUT_IDENTITY):
        tool = registry.get(name)
        assert tool is not None, name
        assert not tool.identity_arguments, (
            f"{name} gained an identity -- step verification behaviour has changed"
        )
        derived = evidence_for(
            name,
            __import__(
                "jarvis.core.tasks.evidence", fromlist=["ToolVerification"]
            ).ToolVerification.of(tool),
            ok=True,
            data={"command": "tests", "exit_code": 0, "timed_out": False},
            arguments={"task": "tests", "cwd": "/somewhere"},
        )
        assert derived.facts, f"{name} produced no facts at all"
        assert all(fact.target == "" for fact in derived.facts), (
            f"{name} facts gained a target and can now bind to a step"
        )
        item = EvidenceItem(
            tool=name, ok=True, signal="", facts=derived.facts, grade=derived.grade
        )
        for expected in ("", "task=tests", "cwd=/somewhere", "path=/somewhere"):
            assert not _binds(item, expected), (
                f"{name} evidence bound to {expected!r} -- it can now verify a step"
            )
        assert UNDECLARED is not None  # the fail-closed default still exists


# --- the other declaration surfaces, same treatment ------------------------


def test_write_path_arguments_exist_as_parameters(registry: ToolRegistry) -> None:
    """Phase 8C's workspace binding has the same failure mode as 8E's identity."""
    broken = {
        tool.name: sorted(set(tool.write_path_arguments) - parameters_of(tool))
        for tool in registry.all()
        if set(tool.write_path_arguments) - parameters_of(tool)
    }
    assert not broken, f"write paths that cannot be received: {broken}"


def test_every_write_capable_tool_binds_its_workspace(registry: ToolRegistry) -> None:
    """A `write_files` tool with no declared path is unconfinable by a task workspace."""
    unbound = [
        tool.name
        for tool in registry.all()
        if tool.capability is Capability.WRITE_FILES and not tool.write_path_arguments
    ]
    assert not unbound, f"write_files tools with no workspace binding: {unbound}"


def test_acting_capabilities_and_changes_state_agree(registry: ToolRegistry) -> None:
    """The 8C vocabulary and the 8E one must not disagree about what acts.

    A tool whose capability is in ACTING_CAPABILITIES but which claims not to change
    state would be treated as a gather step by the verifier -- a consequential action
    that never has to prove anything.
    """
    disagreeing = [
        (tool.name, tool.capability.value)
        for tool in registry.all()
        if tool.capability in ACTING_CAPABILITIES and not tool.changes_state
    ]
    assert not disagreeing, f"acting capability but changes_state=False: {disagreeing}"


def test_no_tool_both_changes_and_merely_reads_state(registry: ToolRegistry) -> None:
    """The two grades mean different things; a tool claiming both makes its own
    evidence ambiguous between STRUCTURED and READBACK."""
    both = [t.name for t in registry.all() if t.changes_state and t.reads_state]
    assert not both, f"tools declaring both changes_state and reads_state: {both}"


def test_declarations_are_the_right_types(registry: ToolRegistry) -> None:
    """A string where a tuple belongs iterates character by character, which would
    silently declare the letters of a field name as separate fields."""
    for tool in registry.all():
        assert isinstance(tool.changes_state, bool), tool.name
        assert isinstance(tool.reads_state, bool), tool.name
        for attribute in ("evidence_fields", "identity_arguments", "write_path_arguments"):
            value = getattr(tool, attribute)
            assert isinstance(value, tuple), f"{tool.name}.{attribute} is {type(value)}"
            assert all(isinstance(item, str) for item in value), f"{tool.name}.{attribute}"


def test_a_state_changing_tool_is_confirmed_or_explains_why_not(
    registry: ToolRegistry,
) -> None:
    """Below-CONFIRM state changers are a real and deliberate set; pin it.

    Each of these is reachable on the direct loop without a human being asked, so the
    list is a security-relevant fact about the system rather than an implementation
    detail. Growing it should be a decision somebody makes on purpose.
    """
    unconfirmed = sorted(
        tool.name
        for tool in registry.all()
        if tool.changes_state and tool.risk < RiskLevel.CONFIRM
    )
    assert unconfirmed == [
        "browser_click",
        "browser_fill",
        "browser_press",
        "browser_select",
        "manage_process",   # risk_for raises this to CONFIRM for anything but "check"
        "remember",
        "run_command",      # risk_for raises this to the program's configured level
        "run_task",         # risk_for raises this to the task's configured level
        "update_memory",
    ], unconfirmed


# --- the tools that intentionally cannot verify ----------------------------


def test_the_set_of_tools_that_cannot_verify_is_deliberate(
    registry: ToolRegistry,
) -> None:
    """Fail-closed is fine; fail-closed *by accident* is how 8E's drift happened.

    Every name here changes state and declares no evidence, so a planned-task step
    using one verifies INCONCLUSIVE. That is correct — none of them can honestly report
    a postcondition — but it is a capability limitation, and it should be visible.
    """
    cannot = sorted(
        tool.name
        for tool in registry.all()
        if tool.changes_state and not tool.evidence_fields
    )
    assert cannot == [
        "browser_action_execute",  # the Phase 4B workflow reports through its own record
        "browser_downloads",       # no arguments, so no identity to bind a fact to
        "browser_fill",            # does not read the page back
        "browser_select",          # does not read the page back
        "forget",
        "manage_process",
        "open_application",
        "remember",
        "update_memory",
    ], cannot
    # `run_command` and `run_task` left this list in Phase 9C. They still cannot report
    # a structured *post-state* -- a command's effects on the world remain unknowable --
    # but they can and now do report their own outcome (`command`, `exit_code`,
    # `timed_out`), which is what a "the tests pass" criterion is actually about. Their
    # step-level verification is unchanged: see `_EVIDENCE_WITHOUT_IDENTITY` above and
    # the test that proves those facts still cannot bind to a step.
    assert "run_command" not in cannot
    assert "run_task" not in cannot

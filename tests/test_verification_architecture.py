"""Phase 8E: the verification seam, asserted against the source rather than a scenario.

    .venv\\Scripts\\python.exe -m pytest tests/test_verification_architecture.py -q

A behavioural test proves the current path is safe. These prove there is no *other*
path -- that nobody can reintroduce keyword verification in a module the scenarios do
not happen to cover, and that the pieces which must not know about each other still do
not. They are deliberately source-level, in the style of the Phase 8C security tests.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

import pytest

from jarvis.core.tasks import evidence as evidence_mod
from jarvis.core.tasks import runner as runner_mod
from jarvis.core.tasks import verify as verify_mod
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.registry import ToolRegistry

#: Phrases that, if compared against text anywhere in the verification path, would mean
#: keyword verification had come back. The list is the attacker's vocabulary, not a
#: blocklist -- nothing in production is allowed to *look for* any of them.
SUCCESS_WORDS = {
    "confirmed",
    "submitted",
    "was created",
    "has been",
    "successfully",
    "state changed",
    "completed",
}


def code_only(module: object) -> str:
    """Module source with every docstring removed.

    Without this the tests fail on their own explanations: these modules describe the
    attack in prose, and the prose contains the very phrases being banned.
    """
    tree = ast.parse(inspect.getsource(module))  # type: ignore[arg-type]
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


# --- no keyword verification anywhere in the path ---------------------------


@pytest.mark.parametrize("module", [verify_mod, evidence_mod])
def test_the_verification_path_contains_no_success_vocabulary(module: object) -> None:
    """No production verification code compares anything against success language."""
    source = code_only(module).lower()
    found = sorted(word for word in SUCCESS_WORDS if word in source)
    assert not found, f"{module} still reasons about {found}"


def test_the_verifier_never_reads_free_form_tool_output() -> None:
    """`verify_step` works off derived facts; `content` and `result` are not inputs.

    `step.result` is the model's own sentence. Phase 6C ran a regex over it and called
    the outcome a weak success. Reading it here again in any form would restore that.
    """
    source = code_only(verify_mod)
    assert ".content" not in source
    assert "step.result" in source, "guard is stale -- see the assertion below"
    # The single permitted use is a truthiness check on a *read-only* gather step, which
    # cannot assert that state changed. It must never be pattern-matched.
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare | ast.Call):
            rendered = ast.unparse(node)
            if "step.result" in rendered:
                assert rendered.strip() in {"step.result"}, (
                    f"step.result is being inspected, not merely tested: {rendered}"
                )


def test_the_evidence_derivation_never_touches_content() -> None:
    """The trust boundary takes `data` and arguments. There is no content parameter."""
    signature = inspect.signature(evidence_mod.evidence_for)
    assert "content" not in signature.parameters
    assert set(signature.parameters) == {"name", "declared", "ok", "data", "arguments"}
    assert "re." not in code_only(evidence_mod), "no regex belongs in evidence derivation"


def test_no_module_still_exports_the_old_text_deriver() -> None:
    """`signal_for` was the vulnerability. It must not exist to be imported again."""
    assert not hasattr(verify_mod, "signal_for")
    assert not hasattr(verify_mod, "looks_like_readback")
    assert not hasattr(verify_mod, "CONFIRMATION_KEYS")


def test_the_runner_derives_evidence_only_through_the_trust_boundary() -> None:
    """One route from a tool result to evidence, and it is the declared one."""
    source = code_only(runner_mod)
    assert source.count("evidence_for(") == 1, "a second derivation path appeared"
    assert "EvidenceItem(" in source
    # The runner builds an EvidenceItem in exactly two places, and only one of them may
    # carry facts. The other is the contract-refusal marker: a record that a call was
    # *not* made, which must never look like evidence that something happened.
    tree = ast.parse(source)
    with_facts, without = [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "EvidenceItem":
            continue
        (with_facts if any(k.arg == "facts" for k in node.keywords) else without).append(node)
    assert len(with_facts) == 1, "more than one place builds evidence carrying facts"
    for node in without:
        rendered = ast.unparse(node)
        assert "refused" in rendered, f"an evidence item with no provenance: {rendered}"


# --- readback and identity are declared, not guessed ------------------------


def test_nothing_classifies_a_tool_by_its_name() -> None:
    """Phase 6C decided what a read-back was with substring matching on tool names."""
    for module in (verify_mod, evidence_mod, runner_mod):
        source = code_only(module)
        for hint in ('"get_"', '"read_"', '"list_"', '"check_"', '"search_"', '"verify_"'):
            assert hint not in source, f"{module} is classifying tools by name ({hint})"


def test_identity_binding_is_reachable_from_the_verifier() -> None:
    """A consequential verdict has to consult the expected target; prove it does."""
    source = code_only(verify_mod)
    assert "expected_target" in source
    assert "_binds" in source


def test_the_expectation_is_taken_from_arguments_not_from_results() -> None:
    """Fixing the target before the call is what makes it an expectation."""
    raw = textwrap.dedent(inspect.getsource(runner_mod.TaskRunner._note_expected_target))
    function = ast.parse(raw).body[0]
    assert isinstance(function, ast.FunctionDef)
    # Drop the docstring, which discusses results by name while the code must not.
    source = " ".join(ast.unparse(node) for node in function.body[1:])
    assert "call.arguments" in source
    assert "result" not in source, "the expectation must not be read back off the result"


# --- the declaration surface ------------------------------------------------


def test_every_registered_tool_has_the_verification_declarations() -> None:
    """A tool cannot be registered without the attributes existing, defaulted safely."""
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    for tool in registry.all():
        assert isinstance(tool.changes_state, bool), tool.name
        assert isinstance(tool.reads_state, bool), tool.name
        assert isinstance(tool.evidence_fields, tuple), tool.name
        assert isinstance(tool.identity_arguments, tuple), tool.name


def test_a_tool_providing_evidence_also_says_what_it_acts_on() -> None:
    """Evidence with nothing to bind to cannot verify a step, so declaring it would
    mislead -- unless the evidence is deliberately for a different consumer.

    `run_command` and `run_task` are the exception, added in Phase 9C: they report their
    own outcome (`exit_code`) for success-criterion verification, and withhold an
    identity precisely so those facts stay inert for *step* verification. The exemption
    and the test that proves the inertness live in `test_tool_declarations.py`, which is
    the file about declarations; this one keeps its rule and names the exception.
    """
    from tests.test_tool_declarations import _EVIDENCE_WITHOUT_IDENTITY

    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    unbound = [
        tool.name
        for tool in registry.all()
        if tool.evidence_fields
        and not tool.identity_arguments
        and tool.name not in _EVIDENCE_WITHOUT_IDENTITY
    ]
    assert not unbound, f"these declare evidence but no identity: {unbound}"


def test_verification_metadata_is_not_authorization_metadata() -> None:
    """Section 4: the two must not be mixed, or a verifier could widen a contract."""
    source = code_only(verify_mod) + code_only(evidence_mod)
    for forbidden in ("Capability", "RiskLevel", "PermissionBroker", "broker", "approve"):
        assert forbidden not in source, f"verification reasons about {forbidden}"


def test_the_verifier_cannot_reach_an_executor_or_a_tool() -> None:
    """It weighs recorded evidence. It has no way to run anything to get more."""
    source = code_only(verify_mod)
    for forbidden in ("execute", "ToolExecutor", "registry", "llm", "complete("):
        assert forbidden not in source, f"the verifier can reach {forbidden}"


# --- vision stays where Phase 5 put it --------------------------------------


def test_vision_is_not_a_success_tier_in_the_task_verifier() -> None:
    """Vision belongs to the inconclusive branch and cannot overturn a deterministic
    verdict. The task verifier does not consult it at all."""
    source = code_only(verify_mod)
    assert "VISION" not in source
    assert "vision" not in source.lower()


def test_the_evidence_kind_ordering_still_places_vision_last() -> None:
    from jarvis.core.tasks.state import EvidenceKind

    order = [k.value for k in EvidenceKind]
    assert order.index("tool_native") < order.index("state_readback")
    assert order.index("state_readback") < order.index("visible_text")
    assert order.index("visible_text") < order.index("vision")


# --- persistence ------------------------------------------------------------


def test_persisted_evidence_carries_no_raw_output() -> None:
    """Only bounded scalars reach the row; a payload is refused upstream."""
    from jarvis.core.tasks.state import EvidenceItem
    from jarvis.core.tasks.store import _evidence_to_dict

    item = EvidenceItem(tool="t", ok=True, signal="1 declared fact(s)")
    stored = _evidence_to_dict(item)
    assert set(stored) == {
        "tool", "ok", "signal", "facts", "grade", "target", "changes_state", "reads_state",
    }
    assert "content" not in stored and "data" not in stored


def test_the_migration_adds_only_a_bounded_identity_column() -> None:
    """Section 12: persist the expectation, not the payload."""
    source = Path("jarvis/memory/store.py").read_text(encoding="utf-8")
    assert "ADD COLUMN expected_target TEXT NOT NULL DEFAULT ''" in source

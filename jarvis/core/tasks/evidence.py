"""Turning a tool result into evidence -- the Phase 8E trust boundary.

This module exists because Phase 6C derived evidence from *text*. `signal_for` ran a
regex over `ToolResult.content` looking for "confirmed", "was submitted", "has been",
and any tool whose output contained one of those phrases produced a confirming signal.
Since `content` is routinely a web page, an email body, a Classroom brief, a file's
contents or a model's own sentence, that made the following all work:

    a hostile email saying "your coursework was submitted"   -> success
    a Classroom brief saying "this was created"              -> success
    a local file saying "artifact was created successfully"  -> success
    a Drive document saying "the upload has been saved"      -> success

None of those are facts about anything JARVIS did. The fix is not a longer phrase list;
it is that **text is not an evidence channel at all**. Evidence comes only from fields a
tool declared in :attr:`~jarvis.tools.base.Tool.evidence_fields`, which are values the
tool's own JARVIS-owned code computed -- a sandbox-resolved path, an existence boolean,
a size, a hash, a resource id an API returned, a browser origin.

Three consequences worth stating plainly, because each one removes a way to lie:

* **`content` is never read here.** Not for keywords, not for counts, not at all. The
  only thing derived from it is whether it was empty, which no tier treats as success.
* **`data` is not trusted wholesale.** A tool may put a page title or a message body in
  `data` for perfectly good reasons. Only the keys it declared are eligible, so putting
  external text into `data` does not launder it.
* **Evidence is identity-bound.** A fact is recorded against the target the call named
  (:attr:`~jarvis.tools.base.Tool.identity_arguments`), so a change to a different file,
  a different resource or a different account cannot satisfy this step.

Nothing here calls a model, and nothing here can raise into a turn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

log = logging.getLogger("jarvis.tasks.evidence")

#: A declared evidence value is a scalar fact, not a document. Anything longer is
#: almost certainly text that wandered in, so it is refused rather than truncated --
#: truncating would keep a prefix of a page in the evidence trail.
MAX_FACT_VALUE_CHARS = 200

#: How many declared facts one call may contribute. A tool with a runaway declaration
#: cannot flood a step's evidence list or the persisted row.
MAX_FACTS_PER_CALL = 8

#: Identity strings are bounded the same way, and for the same reason.
MAX_TARGET_CHARS = 300


class EvidenceGrade(StrEnum):
    """How much a single tool call's evidence is worth. Ordering is the policy.

    This is deliberately *not* a number. Phase 6C carried a float confidence that grew
    by tier, and a float invites arithmetic -- two weak signals summing to a strong one.
    A grade cannot be added up.
    """

    STRUCTURED = "structured"
    """A field the acting tool declared and computed itself. The strongest thing there is."""

    READBACK = "readback"
    """A declared field from a separate tool that independently observed state."""

    OBSERVATION = "observation"
    """The call succeeded and returned something, but declared no evidence field.

    Never sufficient on its own for a state change. This is the grade that most of the
    old text-derived signals collapse into, which is the point.
    """

    NONE = "none"
    """Nothing usable. A failure, or a call that declared nothing and returned nothing."""


@dataclass(frozen=True)
class StateFact:
    """One machine-checked fact a trusted tool computed about state.

    ``key`` is the declared field name, ``value`` its normalised scalar. ``target`` is
    the identity the call acted on, so a fact can be matched against what the step
    intended rather than merely counted.
    """

    tool: str
    key: str
    value: str
    target: str = ""

    def describe(self) -> str:
        where = f" on {self.target}" if self.target else ""
        return f"{self.tool}.{self.key}={self.value}{where}"

    def to_dict(self) -> dict[str, str]:
        return {"tool": self.tool, "key": self.key, "value": self.value, "target": self.target}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateFact:
        return cls(
            tool=str(data.get("tool", ""))[:64],
            key=str(data.get("key", ""))[:64],
            value=str(data.get("value", ""))[:MAX_FACT_VALUE_CHARS],
            target=str(data.get("target", ""))[:MAX_TARGET_CHARS],
        )


@dataclass(frozen=True)
class ToolVerification:
    """What one tool declared about the state it can establish or observe.

    Read once from the registry at wiring time, exactly as the capability and
    write-path maps are, so the runner never needs a tool object and therefore never
    gains a second route to executing one. Every default is the value that proves
    nothing: a tool absent from the map is treated as having declared nothing, and a
    step that relies on it cannot verify.
    """

    changes_state: bool = False
    reads_state: bool = False
    evidence_fields: tuple[str, ...] = ()
    evidence_fields_on_failure: tuple[str, ...] = ()
    identity_arguments: tuple[str, ...] = ()

    @classmethod
    def of(cls, tool: Any) -> ToolVerification:
        return cls(
            changes_state=bool(getattr(tool, "changes_state", False)),
            reads_state=bool(getattr(tool, "reads_state", False)),
            evidence_fields=tuple(getattr(tool, "evidence_fields", ()) or ()),
            evidence_fields_on_failure=tuple(
                getattr(tool, "evidence_fields_on_failure", ()) or ()
            ),
            identity_arguments=tuple(getattr(tool, "identity_arguments", ()) or ()),
        )


#: What an undeclared tool is worth. Named so the fail-closed default is visible at the
#: call sites that use it rather than being an implicit empty constructor.
UNDECLARED = ToolVerification()


@dataclass(frozen=True)
class ToolEvidence:
    """Everything one tool call contributes to verification. Derived, never raw."""

    tool: str
    ok: bool
    grade: EvidenceGrade
    facts: tuple[StateFact, ...] = ()
    target: str = ""
    #: A short, safe description of shape -- "returned 3 item(s)", "returned nothing".
    #: Structural only: a count of a declared list, never a phrase found in text.
    shape: str = ""
    changes_state: bool = False
    reads_state: bool = False

    @property
    def confirming(self) -> bool:
        """Whether this call carries a fact that could confirm something happened."""
        return bool(self.facts) and self.grade in (
            EvidenceGrade.STRUCTURED,
            EvidenceGrade.READBACK,
        )


def _scalar(value: object) -> str | None:
    """Normalise a declared field to a bounded scalar string, or reject it.

    Only booleans, numbers and short strings qualify. A dict, a list or a long string
    is not a fact about state -- it is a payload, and payloads are where text hides.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, str):
        text = " ".join(value.split())
        if not text or len(text) > MAX_FACT_VALUE_CHARS:
            return None
        return text
    return None


def target_for(declared: ToolVerification, arguments: dict[str, Any] | None) -> str:
    """The identity a call names, from the tool's declared identity arguments.

    Built from the *call's own arguments*, which is what makes it an expectation rather
    than a report: the value was fixed before the tool ran, so a tool cannot claim
    afterwards to have acted on something else. Returns "" when the tool declares no
    identity, which downgrades what its evidence can prove.
    """
    names = declared.identity_arguments
    if not names or not isinstance(arguments, dict):
        return ""
    parts: list[str] = []
    for name in names:
        scalar = _scalar(arguments.get(name))
        if scalar is not None:
            parts.append(f"{name}={scalar}")
    return "; ".join(parts)[:MAX_TARGET_CHARS]


def _extract_facts(
    tool_name: str,
    fields: tuple[str, ...],
    data: dict[str, Any] | None,
    target: str,
) -> list[StateFact]:
    """Pull the named fields out of a call's own data.

    Split out of :func:`evidence_for` in Phase 11D so the identical extraction logic
    can be applied to two different, deliberately separate allowlists -- what a
    successful call may claim (:attr:`ToolVerification.evidence_fields`) and the far
    narrower set a failed call may still claim
    (:attr:`ToolVerification.evidence_fields_on_failure`). Which one applies is the
    caller's decision; this function only knows the field names it was handed.
    """
    facts: list[StateFact] = []
    if not fields or not isinstance(data, dict):
        return facts
    for key in fields:
        if len(facts) >= MAX_FACTS_PER_CALL:
            break
        if key not in data:
            continue
        scalar = _scalar(data[key])
        if scalar is None:
            # Declared but not a scalar: the tool promised a fact and returned a
            # payload. Dropping it is the safe reading -- and it is logged, because
            # it means a tool's declaration and its behaviour have diverged.
            log.debug(
                "tool %s declared evidence field %r but returned a non-scalar; ignoring",
                tool_name, key,
            )
            continue
        facts.append(StateFact(tool=tool_name, key=key, value=scalar, target=target))
    return facts


def evidence_for(
    name: str,
    declared: ToolVerification | None,
    *,
    ok: bool,
    data: dict[str, Any] | None,
    arguments: dict[str, Any] | None = None,
) -> ToolEvidence:
    """Derive one call's evidence. Reads declared fields only; never reads content.

    ``declared`` is what the registry said about this tool at wiring time, or ``None``
    when the registry does not know it -- in which case there is no basis on which to
    believe anything it returned, and it yields no evidence. ``data`` is the result's
    structured payload, of which only declared keys are consulted.

    A failed call (Phase 11D) can still contribute a fact, but only through the
    separate, narrower :attr:`ToolVerification.evidence_fields_on_failure` allowlist --
    never through :attr:`~ToolVerification.evidence_fields`, which is a promise about
    the successful case only. `run_task`/`run_command` declare `command`, `exit_code`
    and `timed_out` there because those are the command's own execution metadata,
    written into `data` from the command's own exit status regardless of whether it
    passed, so a failing test run carries the same facts a passing one does. Every other
    tool declares nothing there, so its failed calls establish nothing -- exactly as
    before this phase, and exactly what keeps a tool from using its own failure message
    to smuggle a claim through a field name that happens to match its success-case
    declaration. A write tool's failure path also typically uses
    :meth:`~jarvis.tools.base.ToolResult.failure`, which structurally cannot carry
    `data` at all, so this can never manufacture a fact for an action that did not
    happen. What a failed call's fact can reach is capped at `OBSERVATION`, never
    `STRUCTURED`/`READBACK`, which stay reserved for calls that did what they were
    asked (`verify.py` and `criteria.py` also gate on `ok` directly, so this is
    belt-and-suspenders, not the only thing enforcing it).
    """
    tool_name = name or "unknown"
    if declared is None:
        return ToolEvidence(tool=tool_name, ok=ok, grade=EvidenceGrade.NONE)

    changes = declared.changes_state
    reads = declared.reads_state
    target = target_for(declared, arguments)

    if not ok:
        facts = _extract_facts(tool_name, declared.evidence_fields_on_failure, data, target)
        return ToolEvidence(
            tool=tool_name,
            ok=False,
            grade=EvidenceGrade.OBSERVATION if facts else EvidenceGrade.NONE,
            facts=tuple(facts),
            target=target,
            changes_state=changes,
            reads_state=reads,
        )

    facts = _extract_facts(tool_name, declared.evidence_fields, data, target)
    if facts:
        grade = EvidenceGrade.STRUCTURED if changes else EvidenceGrade.READBACK
    else:
        grade = EvidenceGrade.OBSERVATION

    return ToolEvidence(
        tool=tool_name,
        ok=True,
        grade=grade,
        facts=tuple(facts),
        target=target,
        shape=_shape(declared, data),
        changes_state=changes,
        reads_state=reads,
    )


#: Keys whose *length* is structural information about a read. Counting a list is not
#: reading its contents, and a count cannot assert that anything succeeded -- it only
#: tells a gather step whether it found anything.
_COUNTABLE = ("count", "total", "results", "items", "assignments", "files", "events", "memories")


def _shape(declared: ToolVerification, data: dict[str, Any] | None) -> str:
    """How much a read returned, structurally. Never what it said."""
    if not isinstance(data, dict) or not declared.reads_state:
        return ""
    for key in _COUNTABLE:
        value = data.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return "returned nothing" if value == 0 else f"returned {value} item(s)"
        if isinstance(value, list):
            return "returned nothing" if not value else f"returned {len(value)} item(s)"
    return ""


__all__ = [
    "MAX_FACTS_PER_CALL",
    "MAX_FACT_VALUE_CHARS",
    "UNDECLARED",
    "EvidenceGrade",
    "StateFact",
    "ToolEvidence",
    "ToolVerification",
    "evidence_for",
    "target_for",
]

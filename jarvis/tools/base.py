"""What a tool is.

A tool declares four things as class attributes -- name, description, JSON-Schema
parameters, and a risk level -- and implements one coroutine. The risk level is a
property of the *code*, not of the call: it is what the tool could do at worst, so it
can be reasoned about before any arguments exist and cannot be argued down by a model
that wants something.

Tools do not raise to signal a normal failure. A file that does not exist, an argument
that makes no sense, a service that is down -- all of those come back as a failed
:class:`ToolResult` so the agent can read the message and try something else. Raising
is reserved for bugs, and the executor turns those into failed results too.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel

if TYPE_CHECKING:  # avoids a runtime import cycle: memory does not depend on tools
    from jarvis.config.settings import Settings
    from jarvis.memory.service import MemoryService
    from jarvis.runtime.bus import EventBus


@dataclass(frozen=True)
class ToolCall:
    """A request from the model to run a tool.

    Lives here rather than beside the LLM protocol because it is a tool concept that
    LLM adapters translate *into*, not the other way round.
    """

    id: str
    name: str
    arguments: dict[str, Any]
    #: Opaque state the provider attached to this call and requires back verbatim.
    #:
    #: Set and read *only* by the adapter that produced it; nothing else may inspect or
    #: interpret it. It exists because thinking models bind hidden reasoning state to a
    #: tool call and reject the follow-up request if it does not come back -- Gemini's
    #: ``thought_signature`` is the case that forced this, and Anthropic's thinking
    #: signatures behave the same way. Adapters that need nothing simply leave it None.
    provider_token: Any = None


@dataclass(frozen=True)
class ToolResult:
    """The outcome of a tool call.

    ``content`` is what the model reads, so it should be prose or compact structured
    text, not a Python repr. ``data`` is for code that wants the values back.
    """

    ok: bool
    content: str
    data: dict[str, Any] | None = None
    error: str | None = None
    approval: str = ""
    """What the confirmation gate did: ``"not_required"``, ``"granted"`` or
    ``"denied"`` (see :func:`jarvis.core.permissions.risk.verdict_for`). Empty when the
    call never reached the gate at all -- an unknown tool, a schema failure.

    **Set by the executor, never by a tool.** A tool cannot report on its own
    authorisation, and nothing reads this to make a decision -- it exists so a task can
    *record* what happened at the gate instead of guessing. Before F-5 a step a human
    had explicitly approved was persisted as ``approval=not_required``, identical on
    disk to one that never needed asking, so a task record could not answer "what did
    the user agree to?". The audit log always could; this makes the two agree.

    A verdict rather than an approver: the task layer gets the three words it needs to
    write down and no way to reason about provenance. Which *kind* of yes it was stays
    on the ``permission_decision`` audit row.
    """

    @classmethod
    def success(cls, content: str, data: dict[str, Any] | None = None) -> ToolResult:
        return cls(ok=True, content=content, data=data)

    @classmethod
    def failure(cls, error: str) -> ToolResult:
        # The model sees the error text as the content, because to the model a failed
        # call is just an observation it has to act on.
        return cls(ok=False, content=error, error=error)


@dataclass
class ToolContext:
    """Everything a tool is allowed to reach.

    Constructor-injected rather than imported, so a tool cannot quietly acquire a
    capability that was not handed to it, and so tests can pass fakes.
    """

    session_id: str
    settings: Settings
    memory: MemoryService | None = None
    bus: EventBus | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    #: The task this call is running inside, if any. Set by the task service, never by a tool or
    #: a model: it is what scopes per-task state (the document store) so it can be released the
    #: moment the task's run returns. ``extras`` is shared by the whole process, so it cannot
    #: carry this.
    task_id: str | None = None


class Tool(ABC):
    """Base class for everything the agent can do."""

    name: ClassVar[str]
    description: ClassVar[str]
    #: JSON Schema for the arguments object. Validated before execution.
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    risk: ClassVar[RiskLevel] = RiskLevel.CONFIRM
    """Defaults to CONFIRM on purpose: a tool author who forgets to think about risk
    gets a prompt, not a silent action."""

    capability: ClassVar[Capability] = Capability.UNCLASSIFIED
    """What *area* this tool operates in -- the vocabulary a task contract is written in.

    Orthogonal to :attr:`risk`, which says how much damage it could do. Defaults to
    ``UNCLASSIFIED``, which no contract grants: a tool added later without a declaration
    is unavailable inside a scoped task rather than inheriting someone else's authority.
    It stays fully available on the ordinary single-turn path, which has no contract.
    """

    write_path_arguments: ClassVar[tuple[str, ...]] = ()
    """Argument names carrying a path this tool would *write to*, if any.

    Declared rather than guessed, and only used to check a call against a task's
    workspace, which can only narrow. The filesystem sandbox is still what resolves and
    contains the path; this says which argument to hand it.
    """

    # --- verification metadata (Phase 8E) ---------------------------------
    #
    # These answer "what kind of state can this tool legitimately establish or read?"
    # They say nothing about whether the tool is *permitted* -- that is `capability`
    # (Phase 8C) and `risk`, and mixing the two would let a verification concern widen
    # an authorization one. Every default is the value that provides no evidence, so a
    # tool added later without declaring anything cannot confirm that anything happened.

    changes_state: ClassVar[bool] = False
    """Whether running this tool can alter state outside JARVIS.

    A tool that changes state is the *acting* tool of a step, and only an acting tool's
    own structured output can be tool-native evidence that the change occurred.
    """

    private_arguments: ClassVar[tuple[str, ...]] = ()
    """Argument names whose *values* must never be written down.

    The executor records every call's arguments in the audit log and publishes them on
    the event bus, which is right for a path, a query or a resource id -- those are what
    make an audit trail answer "what did it do?". It is wrong for the text typed into a
    web form: the model supplies that, and although `BrowserService` refuses to write it
    into a field the page marks as a credential, nothing stops the *attempt*, and the
    attempt is audited before it is refused. Without this, a password the model tried to
    type would be sitting in `~/.jarvis/audit.jsonl` in plain text (F-3).

    Redaction happens at the boundary, not in the tool: `execute` still receives the real
    value, so behaviour is unchanged -- only the record of it differs.
    """

    reads_state: ClassVar[bool] = False
    """Whether this tool independently observes state it did not itself create.

    A read-back. Phase 6C inferred this from the tool's *name* (`get_`, `read_`,
    `list_`...), which meant 48 of 66 tools escaped the check and a tool could be
    reclassified by renaming it. It is declared now.
    """

    evidence_fields: ClassVar[tuple[str, ...]] = ()
    """Keys in this tool's ``ToolResult.data`` that JARVIS's own code computed.

    This is the trust boundary for verification, and it is an allowlist because `data`
    is not trustworthy as a whole: a tool may perfectly reasonably put a page title, a
    file's contents or a message body into `data`, and none of that is a fact about
    whether an action succeeded. Only keys named here may become evidence, so a tool
    opts in per key.

    A declared field must be a scalar the tool *derived itself* -- a sandbox-resolved
    path, an existence boolean, a size, a content hash, a resource id returned by an
    API, a browser origin. It must never be free text copied from a page, a file, a
    message, or a model.
    """

    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = ()
    """Keys in ``ToolResult.data`` that stay trustworthy even when ``ok`` is False.

    A separate, narrower allowlist from :attr:`evidence_fields` (Phase 11D), because
    "computed by JARVIS's own code" is not the same guarantee on a failed call as on a
    successful one. A failure path built with :meth:`ToolResult.failure` cannot carry
    `data` at all, so this only matters for a tool whose result carries `data` on both
    branches -- and for such a tool, the fields that are safe to trust on failure are
    specifically its own *execution metadata* (an exit code, a duration, a timed-out
    flag): values about whether and how the call ran, never a claim about the outside
    state the call was trying to change. `RunCommandTool`/`RunTaskTool` declare this
    because a command's own non-zero exit code is exactly the case Phase 9C protects --
    "ran the tests and they failed" must still register as something having happened.

    Left empty, the default, a tool's failed calls establish nothing, exactly as before
    this attribute existed. A tool must opt in per field, the same discipline
    :attr:`evidence_fields` already applies to the success case -- and the two lists are
    deliberately independent, so declaring a field for the success case never implies it
    is safe on failure too.
    """

    identity_arguments: ClassVar[tuple[str, ...]] = ()
    """Argument names that identify *which* thing this call acts on or observes.

    Verification is bound to these, so a state change on a different resource cannot
    satisfy a step that intended this one. Empty means the tool acts on nothing
    addressable, in which case its evidence cannot be identity-bound and is therefore
    not accepted as proof of a consequential change.
    """

    result_identifiers: ClassVar[tuple[str, ...]] = ()
    """Keys in ``ToolResult.data`` that are safe to show the model verbatim, so it can
    name the same thing precisely in a legitimate follow-up call.

    A separate, narrower allowlist from :attr:`evidence_fields` -- that one governs what
    JARVIS's own code may treat as a fact; this one governs what the model is shown at
    all. `frame_tool_result` renders only these fields, never the rest of `data`, so a
    tool that returns something sensitive or verbose in `data` is unaffected unless it
    opts a field in here by name. Declare only stable identifiers the tool itself
    computed (a record id, a resource id) -- never free text, and never anything a
    downstream call would need to keep private.

    Nothing here changes what a call is allowed to do: the argument schema and the
    executor's validation are unchanged, so a model still cannot invent an identifier
    that was not actually returned -- it can only quote one back.
    """

    def summarize(self, arguments: dict[str, Any]) -> str:
        """One plain-language line describing this specific call.

        This is what a human reads in the approval prompt, so subclasses that can do
        anything consequential should override it. "run terminal command: rm -rf build"
        is a decision someone can make; a dict of arguments is not.
        """
        if not arguments:
            return self.name
        rendered = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
        return f"{self.name}({rendered})"

    def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
        """A last coherence check before the permission gate. Return an error string to
        refuse the call cleanly (no approval prompt), or ``None`` to proceed.

        Schema validation already ran. Use this for a tool's own rules that a human
        should never be asked to approve past -- a command whose program is not in the
        allowlist, an argument its policy forbids. Must have no side effects.
        """
        return None

    def risk_for(self, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
        """The risk of *this specific* call.

        Defaults to the class-level :attr:`risk`. Override only when a single tool
        genuinely spans risk levels depending on its arguments -- a command runner that
        is SAFE for ``--version`` and CONFIRM for ``pip install``. The executor takes
        the higher of this and :attr:`risk`, so an override can raise a call's risk but
        never drop it below what the class declared, and policy can still raise it
        further. It is not a way to make a tool cheaper to run.

        ``context`` is passed so the decision can consult settings (a per-program risk
        from the command policy, say). It must not have side effects.
        """
        return self.risk

    def schema(self) -> dict[str, Any]:
        """Provider-neutral declaration. Each LLM adapter translates this to its own shape."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    @abstractmethod
    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        """Do the thing. Arguments have already been schema-validated."""
        raise NotImplementedError

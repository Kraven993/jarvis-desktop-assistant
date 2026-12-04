"""The assignment workbench: turning a finished task into a reviewed preparation.

Phase 7A got JARVIS as far as *running* an assignment as an ordinary Phase 6B task.
This is the layer that makes the result useful and honest:

* it names a **work directory** so drafts land in one predictable place;
* after the task finishes it **discovers the work products** deterministically -- from
  the write-tool results the task recorded and from the work directory on disk;
* it **reads them back** through the sandbox (read-only) and runs the Phase 7A
  deterministic :mod:`~jarvis.core.assignments.verify` checks against them;
* it builds an explicit **requirement -> work** map, so the final report can say which
  steps addressed which requirement and what the verdict was;
* it produces the **preparation report** and a single honest **state**.

What it is not: an agent, a planner, an executor, or a second verification engine. It
holds no ``ToolExecutor`` and no ``PermissionBroker``; it never calls a tool. The task
did the work, through the existing gate. The workbench only reads what happened and
describes it. It cannot submit, upload, send or turn in anything -- there is no such
call anywhere below it.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from jarvis.core.assignments.context import AssignmentContext
from jarvis.core.assignments.models import (
    PreparationOutcome,
    RequirementCheck,
    Requirements,
    RequirementStatus,
    WorkProduct,
)
from jarvis.core.assignments.planning import WorkPlan
from jarvis.core.assignments.verify import check_grounding, overall_outcome, verify_all
from jarvis.core.tasks.completion import incomplete_reason
from jarvis.tools.fs_sandbox import Sandbox, SandboxError

log = logging.getLogger("jarvis.assignments.workbench")

#: Tools whose result means "a file was written". Parsed for paths after the task.
_WRITE_TOOLS = frozenset({"create_file", "edit_file"})

#: Tools whose result is test/command output -- evidence for a "tests pass" requirement.
_CHECK_TOOLS = frozenset({"run_task", "run_command", "run_project_tests", "run_tests"})

#: How much captured test output to hand the deterministic checker. It is untrusted
#: text scanned for "N passed" / "failed" only -- never executed, never instructions.
_MAX_TEST_OUTPUT = 6000

#: `create_file` says "Created <path> (N characters)."; `edit_file` "Edited <path> (...".
_WROTE_RE = re.compile(r"^(?:Created|Edited) (\S.*?) \(", re.MULTILINE)

_EXT_KIND = {
    ".py": "code", ".c": "code", ".cpp": "code", ".h": "code", ".hpp": "code",
    ".java": "code", ".js": "code", ".ts": "code", ".go": "code", ".rs": "code",
    ".rb": "code", ".sql": "code", ".sh": "code",
    ".md": "report", ".txt": "report", ".rst": "report", ".tex": "report",
    ".csv": "data", ".json": "data", ".yaml": "data", ".yml": "data",
}

_STOP = frozenset(
    {"the", "a", "an", "and", "or", "of", "to", "for", "with", "in", "on", "that",
     "this", "your", "each", "must", "should", "provide", "include", "implement",
     "write", "create", "add", "using", "use", "it", "its", "as", "be", "is", "are"}
)


class PreparationState(StrEnum):
    """Where a work session stands. Mirrors the workflow stages, then the outcome.

    The terminal states are deliberately more than "done / not done": PARTIAL and
    INCONCLUSIVE are real answers, and CANCELLED (a denied write) and BLOCKED (missing
    material) are distinct from a failure.
    """

    RESOLVING = "resolving"
    UNDERSTANDING = "understanding"
    GATHERING = "gathering"
    PLANNING = "planning"
    PREPARING = "preparing"
    VERIFYING = "verifying"
    PRESENTING = "presenting"
    PREPARED = "prepared"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    INCONCLUSIVE = "inconclusive"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (
            PreparationState.PREPARED,
            PreparationState.PARTIAL,
            PreparationState.BLOCKED,
            PreparationState.INCONCLUSIVE,
            PreparationState.CANCELLED,
        )


@dataclass
class RequirementWork:
    """One assignment requirement, the work aimed at it, and the verdict.

    This is the mapping §5 insists on: a requirement is never just declared "done" --
    it points at the steps that addressed it and carries the deterministic check.
    """

    requirement: str
    steps: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    check: RequirementCheck | None = None

    @property
    def status(self) -> RequirementStatus:
        return self.check.status if self.check else RequirementStatus.INCONCLUSIVE

    def describe(self) -> str:
        mark = {
            RequirementStatus.VERIFIED: "verified",
            RequirementStatus.MISSING: "missing",
            RequirementStatus.INCONCLUSIVE: "inconclusive",
            RequirementStatus.BLOCKED: "blocked",
        }[self.status]
        evidence = f" -- {self.check.evidence}" if self.check else ""
        return f"[{mark}] {self.requirement}{evidence}"


@dataclass
class WorkSession:
    """Everything known about one assignment-preparation run. Not persisted."""

    ref: Any  # AssignmentRef
    objective: str
    requirements: Requirements
    materials: list[Any] = field(default_factory=list)  # list[MaterialRef]
    material_gaps: list[str] = field(default_factory=list)
    work_dir: str = ""
    deadline: str | None = None
    state: PreparationState = PreparationState.PLANNING
    task_id: str = ""
    #: The finished task. Held for the coordinator; the report uses only the fields below.
    task: Any = None
    products: list[WorkProduct] = field(default_factory=list)
    requirement_work: list[RequirementWork] = field(default_factory=list)
    checks: list[RequirementCheck] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    outcome: PreparationOutcome | None = None
    outcome_reason: str = ""
    #: Why the run itself did not complete, when it did not -- from the task's own statuses
    #: (`incomplete_reason`), never from what a tool or the model said. Empty for a COMPLETE run.
    run_note: str = ""
    #: What the sources hold for this assignment, when the workflow read them (a
    #: :class:`~jarvis.core.assignments.sources.SourceReport`), for the report's coverage block.
    source_report: Any = None
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

    @property
    def reviewable(self) -> bool:
        """Whether anything was prepared that a person could review, and so approve.

        Keyed on the products themselves rather than on ``outcome``: a run that wrote
        nothing has nothing for a review to describe, whatever state it ended in --
        blocked on a question, cancelled by a refusal, or inconclusive. This is the one
        place that fact is decided; the report's status line, the coordinator's decision
        to create a review, and the approval prompt all read it from here.
        """
        return bool(self.products)

    # --- the report -----------------------------------------------------

    def render_report(self) -> str:
        """The human-review report (§20). Deterministic -- built from the fields above."""
        title = getattr(self.ref, "title", "the assignment")
        course = getattr(self.ref, "course_name", "")
        head = f"Here's what I prepared for {title}"
        head += f" ({course})." if course else "."
        lines = [head, ""]

        if self.deadline:
            lines += [f"Due: {self.deadline}", ""]

        lines.append("Prepared:")
        if self.products:
            lines += [f"  - {p.describe()}" for p in self.products]
        else:
            lines.append("  - nothing was written")
        lines.append("")

        lines.append("Requirements:")
        if self.requirement_work:
            glyphs = {
                RequirementStatus.VERIFIED: "[verified]  ",
                RequirementStatus.MISSING: "[missing]   ",
                RequirementStatus.INCONCLUSIVE: "[unchecked] ",
                RequirementStatus.BLOCKED: "[blocked]   ",
            }
            for rw in self.requirement_work:
                lines.append(f"  {glyphs[rw.status]}{rw.requirement}")
                if rw.check and rw.check.evidence:
                    lines.append(f"       {rw.check.evidence}")
                if rw.steps:
                    lines.append(f"       work: {'; '.join(rw.steps)}")
        else:
            lines.append("  (no checkable requirements were extracted from the brief)")
        lines.append("")

        report = self.source_report
        if report is not None and (report.judgements or report.coverage):
            lines.append("Source coverage:")
            for judgement in report.judgements:
                reading = judgement.describe_reading()
                how = f" ({reading})" if reading else ""
                lines.append(f"  - {judgement.source}: {judgement.verdict}{how}")
            covered = [c for c in report.coverage if c.covered]
            lines.append(
                f"  - {len(covered)} of {len(report.coverage)} requirement(s) supported by the "
                "sources"
            )
            where = (
                "not found in the pages read -- some source pages are unread"
                if report.partial
                else "not in the sources"
            )
            for requirement in report.uncovered:
                lines.append(f"  - {where} (answered from external knowledge): {requirement}")
            lines.append("")

        if self.materials:
            lines.append("Materials used:")
            lines += [
                f"  - {getattr(m, 'title', '?')}"
                + ("" if getattr(m, "accessible", False) else " (metadata only -- not read)")
                for m in self.materials
            ]
            lines.append("")
        if self.material_gaps:
            lines.append("Materials I could not access (you will need to provide these):")
            lines += [f"  - {g}" for g in self.material_gaps]
            lines.append("")
        if self.unresolved:
            lines.append("Open questions:")
            lines += [f"  - {q}" for q in self.unresolved]
            lines.append("")

        # Phase 15 live finding: "review required" and "the work is on your machine"
        # were unconditional, so a run that wrote nothing -- and whose own report said
        # "nothing was written" a few lines up -- still ended by asking for a review of
        # work that did not exist. Both now follow `reviewable`.
        submitted = "Nothing was submitted, sent, uploaded, emailed or turned in."
        if self.reviewable:
            lines.append(f"{submitted} The work is on your machine for you to review.")
        else:
            lines.append(submitted)
        lines.append("")
        if self.run_note:
            # Phase 15 final gate. The status line below describes the *files*; a run whose last
            # step failed can leave files that look fine and a status that says nothing about it.
            lines.append(f"The run did not finish: {self.run_note}.")
            lines.append("")
        needs = "review required" if self.reviewable else "nothing to review"
        lines.append(f"Status: {self.state.value.upper()} -- {needs}")
        if self.outcome_reason:
            lines.append(f"({self.outcome_reason})")
        return "\n".join(lines)


class AssignmentWorkbench:
    """Coordinates preparation on top of the existing task machinery. Holds no executor."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.time

    async def prepare(
        self,
        context: AssignmentContext,
        *,
        task_service: Any,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        session_id: str,
        history: list[Any] | None = None,
        plan: WorkPlan | None = None,
    ) -> WorkSession:
        """Run the assignment as a task, then verify and describe what it produced.

        (The fixed assignment workflow does not come through here: it writes its draft section
        by section and calls :meth:`verify_written`. This is the model-planned path.)

        The task -- planner, runner, executor, recovery, verification -- is the Phase
        6B/6C machinery, unchanged. Everything this method adds is read-only.

        ``plan`` is Phase 14's addition, and it is optional for a reason: every
        existing caller omits it and gets exactly the behaviour this method always
        had -- ``task_service.run()`` seeds the task with the requirements and lets
        the ordinary :class:`~jarvis.core.tasks.planner.Planner` decide the steps
        fresh. When a caller *does* pass a plan (an already-proposed, already-validated
        :class:`~jarvis.core.assignments.planning.WorkPlan`, from Phase 13's
        ``propose_plan``), :func:`~jarvis.core.assignments.execution.build_execution_task`
        turns it into the task's own steps and ``task_service.run_plan`` runs it
        without asking the planner to invent a different one. Everything after this
        point -- verification, requirement mapping, the report -- reads the finished
        task exactly the same way regardless of which path built it.
        """
        session = self._new_session(context)

        settings = getattr(tool_context, "settings", None)
        task: Any = None
        if plan is not None:
            from jarvis.core.assignments.execution import build_execution_task

            built = build_execution_task(plan, context, session_id=session_id, settings=settings)
            task = await task_service.run_plan(built, tool_context, schemas, history=history)
        else:
            # The same rule as the plan path: with readable sources, the planner's steps get a
            # source-reading step in front and every drafting step is tied to it.
            # Passed only when there are sources, so a call without them is exactly as before.
            sources = context.readable_sources()
            extra: dict[str, Any] = {}
            if sources:
                from jarvis.core.assignments.execution import lead_with_sources

                def adjust(steps: list[Any]) -> list[Any]:
                    return lead_with_sources(steps, sources)

                extra["adjust_steps"] = adjust
            task = await task_service.run(
                context.objective(),
                session_id,
                tool_context,
                schemas,
                history=history,
                constraints=context.constraints(),
                seed_facts=context.seed_facts(),
                origin="assignment",
                contract=context.contract(settings),
                **extra,
            )
        session.task = task
        session.task_id = getattr(task, "task_id", "")
        session.unresolved = list(getattr(task, "unresolved", []) or [])
        products = _discover_products(task, context.work_dir, settings)
        status = str(getattr(getattr(task, "status", None), "value", "")).lower()
        self._verify(session, context, task, products, settings, status=status)
        session.run_note = _why_the_run_did_not_finish(task)
        return session

    async def verify_written(
        self,
        context: AssignmentContext,
        *,
        written: list[str],
        settings: Any,
        source_report: Any = None,
        complete: bool,
        run_note: str = "",
        task_id: str = "",
    ) -> WorkSession:
        """Verify exactly the files the fixed workflow wrote, without running anything.

        ``written`` is the sandbox paths JARVIS itself just created (normally the one
        ``assignment.md``); nothing else in the folder -- an earlier draft, the user's own notes
        -- is counted as this run's product. ``complete`` is the workflow's own verdict that
        every section passed its checks and the file was written; without it, passing file
        checks still never read as PREPARED. Read-only.
        """
        session = self._new_session(context)
        session.source_report = source_report
        session.task_id = task_id
        products = [
            WorkProduct(path=path, kind=kind, word_count=words, line_count=lines)
            for path in written
            for kind, words, lines in [_classify_file(path, settings)]
        ]
        self._verify(
            session, context, None, products, settings,
            status="complete" if complete else "failed",
        )
        session.run_note = run_note
        return session

    def _new_session(self, context: AssignmentContext) -> WorkSession:
        return WorkSession(
            ref=context.ref,
            objective=context.objective(),
            requirements=context.requirements,
            materials=list(context.materials),
            material_gaps=list(context.material_gaps),
            work_dir=context.work_dir,
            deadline=context.deadline,
            state=PreparationState.PREPARING,
            started_at=self._clock(),
        )

    def _verify(
        self,
        session: WorkSession,
        context: AssignmentContext,
        task: Any,
        products: list[WorkProduct],
        settings: Any,
        *,
        status: str,
    ) -> None:
        """Deterministic checks over ``products``; sets the session's outcome and state.
        ``status`` is how the run that wrote them ended ("complete" or not)."""
        session.state = PreparationState.VERIFYING
        source_report = session.source_report
        file_texts = _read_products(products, settings)
        test_output = _test_evidence(task)

        checks = verify_all(
            context.requirements,
            products=products,
            file_texts=file_texts,
            test_output=test_output,
        )
        checks = _apply_material_gaps(checks, context.material_gaps)
        # With readable sources, the draft must cite pages the task actually read or say what
        # the sources do not cover; general knowledge passed off as the source fails here.
        seen = _pages_seen(task)
        if source_report is not None:
            seen |= source_report.pages_seen  # excerpts the drafting step was handed
        grounding = check_grounding(
            list(context.readable_sources()),
            products=products,
            file_texts=file_texts,
            pages_seen=seen,
        )
        if grounding is not None:
            checks.append(grounding)

        session.products = products
        session.checks = checks
        session.requirement_work = _map_requirements(context.requirements, task, checks)
        if grounding is not None:
            session.requirement_work.append(
                RequirementWork(requirement=grounding.requirement, check=grounding)
            )

        outcome, reason = overall_outcome(products, checks)
        outcome, reason = _outcome_the_run_earned(status, outcome, reason)
        session.outcome = outcome
        session.outcome_reason = reason
        session.state = _state_for(status, outcome)
        session.finished_at = self._clock()

        log.info(
            "assignment %s prepared: %s (%d product(s), %d check(s))",
            session.task_id, session.state.value, len(products), len(checks),
        )


# --- work-product discovery (deterministic) ---------------------------------


def _discover_products(
    task: Any, work_dir: str, settings: Any
) -> list[WorkProduct]:
    """What files the task actually created or edited.

    Two independent sources, merged: the write-tool results the runner recorded as
    facts, and a walk of the designated work directory. Neither runs anything.
    """
    paths: dict[str, None] = {}

    for fact in getattr(task, "facts", []) or []:
        if getattr(fact, "source", "") not in _WRITE_TOOLS:
            continue
        for match in _WROTE_RE.finditer(str(getattr(fact, "value", ""))):
            candidate = match.group(1).strip()
            # A fact is untrusted text: only keep a parsed path that actually resolves
            # to a real file inside the sandbox. A fabricated "Created /etc/passwd ..."
            # in some tool's output resolves to nothing and is dropped here.
            if settings is None or _in_sandbox(candidate, settings):
                paths.setdefault(candidate, None)

    if work_dir and settings is not None:
        for rel in _walk_work_dir(work_dir, settings):
            paths.setdefault(rel, None)

    products: list[WorkProduct] = []
    for path in sorted(paths):
        kind, words, lines = _classify_file(path, settings)
        products.append(
            WorkProduct(path=path, kind=kind, word_count=words, line_count=lines)
        )
    return products


def _in_sandbox(path: str, settings: Any) -> bool:
    try:
        Sandbox.from_settings(settings).resolve(path, must_exist=True)
    except SandboxError:
        return False
    return True


def _walk_work_dir(work_dir: str, settings: Any) -> list[str]:
    try:
        base = Sandbox.from_settings(settings).resolve(work_dir, must_exist=True)
    except SandboxError:
        return []  # the work dir was never created -- nothing to walk
    if not base.path.is_dir():
        return []
    out: list[str] = []
    for child in sorted(base.path.rglob("*")):
        if child.is_file() and ".jarvis-trash" not in child.parts:
            rel = child.relative_to(base.root).as_posix()
            out.append(f"{base.root_label}/{rel}")
        if len(out) >= 200:
            break
    return out


def _classify_file(path: str, settings: Any) -> tuple[str, int | None, int | None]:
    """Kind from extension; word/line counts by reading the file back, read-only."""
    ext = ("." + path.rsplit(".", 1)[-1].lower()) if "." in path else ""
    kind = _EXT_KIND.get(ext, "other")
    text = _read_one(path, settings)
    if text is None:
        return kind, None, None
    lines = text.count("\n") + 1 if text else 0
    words = len(text.split())
    return kind, words, lines


# --- reading products back (read-only, in-sandbox) -------------------------


def _read_products(products: list[WorkProduct], settings: Any) -> dict[str, str]:
    texts: dict[str, str] = {}
    for product in products:
        text = _read_one(product.path, settings)
        if text is not None:
            texts[product.path.rsplit("/", 1)[-1]] = text
    return texts


def _read_one(path: str, settings: Any) -> str | None:
    """Read one sandboxed file as text. Never escapes the sandbox; never executes."""
    if settings is None:
        return None
    try:
        sandbox = Sandbox.from_settings(settings)
        resolved = sandbox.resolve(path, must_exist=True)
    except SandboxError:
        return None
    try:
        raw = resolved.path.read_bytes()[:200_000]
    except OSError:
        return None
    if b"\x00" in raw[:8192]:
        return None
    return raw.decode("utf-8", errors="replace")


# --- test evidence (untrusted; scanned, never followed) -------------------


def _test_evidence(task: Any) -> str | None:
    """The most recent check-tool output. The last run is the one that counts -- an
    earlier failure that was then fixed and re-run must not keep the verdict red."""
    latest: str | None = None
    for fact in getattr(task, "facts", []) or []:
        if getattr(fact, "source", "") in _CHECK_TOOLS:
            latest = str(getattr(fact, "value", ""))
    return latest[:_MAX_TEST_OUTPUT] if latest is not None else None


# --- requirement -> work mapping -----------------------------------------


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{3,}", text.lower()) if t not in _STOP}


#: The document tools whose evidence says which pages a call put in front of the model.
_PAGE_EVIDENCE_TOOLS = frozenset({"search_document", "read_document"})


def _pages_seen(task: Any) -> set[int]:
    """Every page a successful search or read returned during the task, from the tools' own
    evidence (``pages_seen``) -- never from anything the model wrote."""
    seen: set[int] = set()
    for step in getattr(task, "steps", []) or []:
        for item in getattr(step, "evidence", []) or []:
            if getattr(item, "tool", "") not in _PAGE_EVIDENCE_TOOLS or not item.ok:
                continue
            for fact in getattr(item, "facts", ()) or ():
                if fact.key == "pages_seen":
                    seen.update(int(n) for n in str(fact.value).split(",") if n.strip().isdigit())
    return seen


def _map_requirements(
    requirements: Requirements, task: Any, checks: list[RequirementCheck]
) -> list[RequirementWork]:
    by_req = {c.requirement.lower().strip(): c for c in checks}
    steps = list(getattr(task, "steps", []) or [])

    out: list[RequirementWork] = []
    seen: set[str] = set()
    for req in (*requirements.deliverables, *requirements.explicit_requirements):
        key = req.lower().strip()
        if key in seen:
            continue
        seen.add(key)
        want = _tokens(req)
        rw = RequirementWork(requirement=req, check=by_req.get(key))
        for step in steps:
            if getattr(step, "recovers", ""):
                continue
            if want & _tokens(getattr(step, "objective", "")):
                rw.steps.append(getattr(step, "objective", ""))
                for tool in getattr(step, "tools_called", []) or []:
                    if tool not in rw.tools:
                        rw.tools.append(tool)
        out.append(rw)
    return out


# --- gaps and state -----------------------------------------------------


def _apply_material_gaps(
    checks: list[RequirementCheck], gaps: list[str]
) -> list[RequirementCheck]:
    """A requirement that needs material JARVIS cannot read is BLOCKED, not MISSING."""
    if not gaps:
        return checks
    gap_tokens = _tokens(" ".join(gaps))
    if not gap_tokens:
        return checks
    out: list[RequirementCheck] = []
    for check in checks:
        if check.status is RequirementStatus.VERIFIED:
            out.append(check)
            continue
        if _tokens(check.requirement) & gap_tokens:
            out.append(
                RequirementCheck(
                    requirement=check.requirement,
                    status=RequirementStatus.BLOCKED,
                    evidence="needs material JARVIS cannot access -- you must provide it",
                )
            )
        else:
            out.append(check)
    return out


def _why_the_run_did_not_finish(task: Any) -> str:
    """The task's own reason it is not COMPLETE, or ``""`` when it is (or there is no task)."""
    status = getattr(task, "status", None)
    if task is None or str(getattr(status, "value", "")).lower() == "complete":
        return ""
    return incomplete_reason(task) or f"the task ended as {getattr(status, 'value', 'unfinished')}"


def _run_status(run: Any) -> str:
    """How a run ended, lower-case: a task's status, or a status string the workflow passes."""
    if isinstance(run, str):
        return run.lower()
    return str(getattr(getattr(run, "status", None), "value", "")).lower()


def _outcome_the_run_earned(
    run: Any, outcome: PreparationOutcome, reason: str
) -> tuple[PreparationOutcome, str]:
    """Never let passing file checks say PREPARED for a run that did not itself complete.

    Phase 15 final gate. `overall_outcome` reads the files, which is the right place to learn
    whether each requirement is met -- and it knows nothing about whether the run that wrote them
    finished. A task that ended FAILED or INCONCLUSIVE (a step that never delivered, a budget cut,
    a provider that died) can still leave a draft whose requirements all pass. The review a person
    is shown quotes this outcome, and "PREPARED" there is a claim about the whole run.

    Only PREPARED is ever lowered, and only to INCONCLUSIVE: the draft is real, the checks that
    passed did pass, and the person still reviews it -- what changes is the word. PARTIAL,
    BLOCKED and NOT_STARTED are already not claims of success and are left as they were.
    ``run`` is the task, or the run's own ending as a string ("complete", "failed", ...).
    """
    status = _run_status(run)
    if outcome is not PreparationOutcome.PREPARED or status == "complete":
        return outcome, reason
    return (
        PreparationOutcome.INCONCLUSIVE,
        f"{reason}; but the run itself did not finish cleanly ({status or 'unfinished'}), so this "
        "is not reported as prepared -- the draft is there for you to review",
    )


def _state_for(run: Any, outcome: PreparationOutcome) -> PreparationState:
    """One honest terminal state from the run's status and the verification outcome."""
    status = _run_status(run)
    if status == "cancelled":
        return PreparationState.CANCELLED
    if status == "blocked":
        return PreparationState.BLOCKED

    # Phase 15 final gate. The checks above read the *files*, which is the right place to learn
    # whether each requirement is met -- and they know nothing about whether the run that wrote
    # them finished. A task that ended FAILED or INCONCLUSIVE (a step that never delivered, a
    # budget cut, a provider that died) can still leave a draft whose requirements all pass, and
    # the status line then said PREPARED over a run JARVIS itself does not call complete. The
    # draft is real and stays reviewable; "prepared" is a claim about the whole run, and the run
    # has to have earned it.
    if outcome is PreparationOutcome.PREPARED and status != "complete":
        return PreparationState.INCONCLUSIVE

    return {
        PreparationOutcome.PREPARED: PreparationState.PREPARED,
        PreparationOutcome.PARTIALLY_PREPARED: PreparationState.PARTIAL,
        PreparationOutcome.INCONCLUSIVE: PreparationState.INCONCLUSIVE,
        PreparationOutcome.BLOCKED: PreparationState.BLOCKED,
        PreparationOutcome.NOT_STARTED: (
            PreparationState.CANCELLED if status in ("failed", "cancelled")
            else PreparationState.INCONCLUSIVE
        ),
    }[outcome]


__all__ = [
    "AssignmentWorkbench",
    "PreparationState",
    "RequirementWork",
    "WorkSession",
]

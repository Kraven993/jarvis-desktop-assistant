"""The "work on my compiler assignment" path -- and where it stops.

This is the one place that turns *do my assignment* into running work, and it does so
without a new agent or a second planner. The sequence is fixed:

    RETRIEVE  -- Classroom board, deterministic status (Phase 3B)
    UNDERSTAND -- one routed model call, brief treated as untrusted (understand.py)
    PLAN      -- an ordinary Phase 6B Task, seeded with the assignment context
    PREPARE   -- the Phase 6B runner, every step through the existing gate
    VERIFY    -- Phase 6C, folded into the run
    PRESENT   -- a human-review summary
    STOP      -- there is no submission step, and no capability that could add one

The trigger is deterministic (:func:`wants_preparation`): a work verb plus an
assignment noun, and not a question. A question ("what's due this week?", "show me the
lexer brief") is left for the ordinary loop and the read-only tools. If the reference
cannot be matched to one assignment, the coordinator asks the user rather than guessing.

The agent loop consults this **before** it plans anything, so an assignment request goes
down this bound path instead of the generic planner.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from jarvis.core.agent.route import (
    wants_plan_execution,
    wants_preparation,
    without_work_phrase,
)
from jarvis.core.assignments.context import AssignmentContext
from jarvis.core.assignments.materials import attachment_names, normal_name
from jarvis.core.assignments.models import AssignmentSummary, Requirements
from jarvis.core.assignments.planning import WorkPlan, propose_plan
from jarvis.core.assignments.resolve import Resolution, match_words, named_courses, resolve
from jarvis.core.assignments.review import Review, ReviewDecision, ReviewInvalid, ReviewStale
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.service import AssignmentService
from jarvis.core.assignments.submission import (
    SubmissionIntent,
    SubmissionInvalid,
)
from jarvis.core.assignments.understand import understand
from jarvis.core.assignments.workbench import AssignmentWorkbench, WorkSession
from jarvis.google.classroom.errors import ClassroomError
from jarvis.google.classroom.models import CourseState
from jarvis.google.classroom.service import ClassroomService
from jarvis.memory.types import RememberedContext
from jarvis.providers.llm.protocol import LLMProvider

log = logging.getLogger("jarvis.assignments.coordinator")

#: Where prepared drafts go, under whichever writable root the sandbox offers.
_WORK_PARENT = "jarvis-assignments"

#: Files looked at, across every root, when searching for an attachment's local copy --
#: the same bound the ``assignment_*`` tools use, so a large root cannot make
#: preparation a crawl.
_LOCAL_SCAN_CAP = 2000
#: Same-named files reported. More than this many copies is a question for the person.
_LOCAL_COPY_LIMIT = 4

#: The actor recorded for an approval that arrived as an unambiguous spoken/typed reply
#: to JARVIS's own approval question. It is still a person deciding -- the classifier
#: below is deterministic and never a model call -- but a distinct channel from the CLI.
_CONVERSATION_ACTOR = "human:conversation"

# ``wants_preparation`` -- the deterministic "do my assignment" trigger -- now lives in
# :mod:`jarvis.core.agent.route` with the other route decisions, and is re-exported here
# so the coordinator's callers and ``jarvis.core.assignments`` see no change.


# --- classifying a reply to an open review (deterministic, no model call) ---

_REPLY_APPROVE = re.compile(r"\bapprove(d|s)?\b", re.IGNORECASE)
_REPLY_NEGATED = re.compile(
    r"\b(no|not|never|do ?n['o]?t|don't|cannot|can't|won't|hold off|wait)\b", re.IGNORECASE
)
_REPLY_REJECT = re.compile(
    r"\b(reject|discard|scrap (it|this|that)|don'?t use (it|this|that)|not ready|"
    r"throw (it|this|that) (out|away)|bin it|set (it|this) aside)\b",
    re.IGNORECASE,
)
_REPLY_CHANGES = re.compile(
    r"\b(change|fix|redo|re-?do|rewrite|revise|revamp|adjust|tweak|amend|update|"
    r"add (a|the|more|another)|remove the|drop the|use a different|instead of|"
    r"make it|shorten|expand|improve the|correct the|handle )\b",
    re.IGNORECASE,
)
_REPLY_SHOW = re.compile(
    r"\b(show me (what|the review|it)|what did you prepare|see the review|"
    r"review (it|this|that|again)|open the review|the review again|"
    r"read (it|the review) (back|again)|go over it)\b",
    re.IGNORECASE,
)
_BARE_YES = frozenset(
    {"yes", "yeah", "yep", "yup", "yes please", "go ahead", "confirm", "confirmed",
     "do it", "ok do it", "okay do it", "sounds good approve", "please approve"}
)
_BARE_NO = frozenset({"no", "nope", "no thanks", "not yet", "not now", "hold off"})
_SENTIMENT_ONLY = re.compile(
    r"^(looks good|looks fine|looks great|looks ok(ay)?|nice|cool|great|ok(ay)?|sure|"
    r"fine|that'?s (fine|good|great|ok(ay)?)|thanks|thank you|thx|perfect|awesome|"
    r"lovely|got it|alright|nice one|good (job|work)|neat|solid)[.! ]*$",
    re.IGNORECASE,
)


class ReviewReply(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    CHANGES = "changes"
    SHOW = "show"
    AMBIGUOUS = "ambiguous"
    UNRELATED = "unrelated"


def classify_review_reply(text: str, *, awaiting_yes_no: bool) -> ReviewReply:
    """What a reply to an open review means. Pure string matching -- never a model call.

    ``awaiting_yes_no`` is set only when JARVIS's *own* previous turn was the explicit
    "say approve or reject" question, and only then does a bare "yes" count. Sentiment
    ("looks good", "nice") is never an approval (§8).
    """
    low = " ".join(text.strip().lower().split())
    if not low:
        return ReviewReply.AMBIGUOUS

    if _REPLY_SHOW.search(low):
        return ReviewReply.SHOW

    approve_hit = _REPLY_APPROVE.search(low)
    if approve_hit and not _REPLY_NEGATED.search(low[: approve_hit.start()]):
        return ReviewReply.APPROVE
    if awaiting_yes_no and low in _BARE_YES:
        return ReviewReply.APPROVE

    if _REPLY_REJECT.search(low) or (awaiting_yes_no and low in _BARE_NO):
        return ReviewReply.REJECT

    if _SENTIMENT_ONLY.match(low):
        return ReviewReply.AMBIGUOUS

    if _REPLY_CHANGES.search(low):
        return ReviewReply.CHANGES

    return ReviewReply.UNRELATED


@dataclass
class _PendingReview:
    """The review JARVIS is currently waiting on the user to decide, for one session."""

    review_id: str
    session_id: str
    assignment_key: str
    context: AssignmentContext
    awaiting_yes_no: bool = False


# --- the earliest gate: disambiguating which assignment was meant -----------
#
# The pre-task counterpart to `_PendingReview`. Set only when the coordinator's own
# reference resolution comes back ambiguous, before any Classroom read beyond the board
# summary and before any task exists. Deliberately narrow: it stores just the candidates
# already fetched and the one thing the next short reply cannot itself express -- whether
# the original request wanted `wants_plan_execution`'s bridge-and-execute path -- so a
# reply like "assignment 2" or "the DBMS one" is matched against exactly what JARVIS just
# showed, never a fresh board query and never the generic `assignment_resolve` tool.


@dataclass
class _PendingResolution:
    """The assignment ambiguity JARVIS is waiting on the user to disambiguate, for one
    session. Cleared the moment a reply resolves to exactly one candidate, is judged to
    be a fresh unrelated request, or the candidate set narrows to zero."""

    session_id: str
    candidates: tuple[AssignmentSummary, ...]
    wants_plan: bool
    #: The user's words so far, kept for the same reason as ``wants_plan``: a reply like
    #: "assignment 2" does not repeat the PDF the original request named.
    request: str = ""


#: Position words for "the first one" / "second" -- recognised only as the reply's
#: *entire* content (see `_ordinal_index`), so an ordinary sentence that happens to
#: contain one of these words elsewhere is never misread as a selection.
_ORDINAL_WORDS: tuple[str, ...] = (
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
)
_ORDINAL_REPLY = re.compile(r"(?:the\s+)?(\w+)(?:\s+one)?")


def _ordinal_index(text: str, count: int) -> int | None:
    """A bare position reference into an ordered candidate list, or ``None``.

    "1", "2nd" is not supported -- only a plain number or an ordinal word, matched
    against the *whole* reply so this cannot fire on a fragment of a longer sentence
    that happens to contain a digit or the word "first".
    """
    stripped = " ".join(text.strip().lower().split())
    match = _ORDINAL_REPLY.fullmatch(stripped)
    if match is None:
        return None
    token = match.group(1)
    if token.isdigit():
        n = int(token)
        return n - 1 if 1 <= n <= count else None
    if token in _ORDINAL_WORDS[:count]:
        return _ORDINAL_WORDS.index(token)
    return None


#: A standalone number in the reply -- "assignment 2", "number 2", "the 2 one" -- as
#: opposed to one embedded in a course code ("CS4203" has no internal word boundary
#: around its digits, so `\b` never matches inside it; only a genuinely separate digit
#: token like the "2" in "assignment 2" does).
_BARE_NUMBER = re.compile(r"\b(\d+)\b")


def _numbered_title_index(reply: str, candidates: tuple[AssignmentSummary, ...]) -> int | None:
    """When the reply names a bare number and exactly one candidate's own title
    contains that same number as a distinct word, that is decisive.

    This exists because `resolve()`'s tokenizer drops both "assignment" (a stop word)
    and a bare "2" (too short to carry signal on its own, `_tokens`'s `len(t) > 1`
    rule) -- so "assignment 2" against "Assignment 1" / "ASSIGNMENT 2" tokenises to
    nothing and resolve() cannot tell them apart, no matter how the candidate list is
    scoped. Restricted to the already-narrowed pending set, never the whole board, and
    only acts when the number is unique among the candidates -- two candidates both
    containing "2" falls through to the ordinary ambiguity handling instead of guessing.
    """
    match = _BARE_NUMBER.search(reply)
    if match is None:
        return None
    number = match.group(1)
    hits = [
        i for i, c in enumerate(candidates)
        if re.search(rf"\b{re.escape(number)}\b", c.ref.title)
    ]
    return hits[0] if len(hits) == 1 else None


def _resolve_pending(
    reply: str, candidates: tuple[AssignmentSummary, ...], *, now: datetime, zone: Any
) -> Resolution:
    """Match a disambiguation reply against an already-narrowed candidate set.

    Never re-queries the board. In order: ordinal selection (the list has a stable,
    presented order even though the message does not number it); then a bare number
    matched against a candidate's own title, for exactly the "assignment 2" case
    `resolve()` cannot see; then the same deterministic `resolve()` every other
    reference goes through -- scoped to just these candidates, which is what lets
    "the DBMS one" or a course code disambiguate without searching every class again.
    """
    ordinal = _ordinal_index(reply, len(candidates))
    if ordinal is not None:
        return Resolution(candidates[ordinal], (), False, "selected by position")
    numbered = _numbered_title_index(reply, candidates)
    if numbered is not None:
        return Resolution(candidates[numbered], (), False, "matched by title number")
    return resolve(reply, list(candidates), now=now, zone=zone)


# --- the second gate: confirming a submission (deterministic, no model call) ---
#
# Deliberately stricter than the review classifier above. Approving prepared work is a
# judgement about quality and is easy to walk back; submitting is neither. So a bare
# "yes" is *not* enough here even though it is enough there: the reply has to name the
# act. "Go ahead" and "sure" are refused for the same reason -- they are how people
# agree to things in general, not how anybody decides to hand in coursework.

_SUBMIT_YES = re.compile(
    r"\b(submit (it|this|that|them)?|send it in|hand (it|this) in|turn (it|this) in|"
    r"yes,? submit|confirm the submission|go ahead and submit)\b",
    re.IGNORECASE,
)
_SUBMIT_NO = re.compile(
    r"\b(no|nope|don'?t|do not|stop|cancel|abort|not yet|not now|hold off|wait|"
    r"never ?mind|forget it|leave it)\b",
    re.IGNORECASE,
)


class SubmitReply(StrEnum):
    """What a reply to the submission question means."""

    CONFIRM = "confirm"
    DECLINE = "decline"
    AMBIGUOUS = "ambiguous"
    """Anything that is not unmistakably one or the other. JARVIS asks again."""

    UNRELATED = "unrelated"


def classify_submit_reply(text: str) -> SubmitReply:
    """What a reply to "do you want me to submit it?" means. Never a model call.

    The bar is deliberately high. A confirmation must *name the act* -- "submit it",
    "hand it in", "yes, submit". A bare "yes", "go ahead", "ok" or "looks good" is
    :attr:`SubmitReply.AMBIGUOUS` and gets the question again, because those are the
    words people use to agree to anything and this is the one decision that cannot be
    taken back.

    A negation anywhere in the reply wins outright: "don't submit it yet" contains
    "submit it" and is obviously not a confirmation.
    """
    low = " ".join(text.strip().lower().split())
    if not low:
        return SubmitReply.AMBIGUOUS
    if _SUBMIT_NO.search(low):
        return SubmitReply.DECLINE
    if _SUBMIT_YES.search(low):
        return SubmitReply.CONFIRM
    if low in _BARE_YES or _SENTIMENT_ONLY.match(low):
        # "yes" / "ok" / "looks good" -- agreement to *something*, not to submitting.
        return SubmitReply.AMBIGUOUS
    return SubmitReply.UNRELATED


@dataclass
class _PendingSubmission:
    """A submission JARVIS has described and is waiting on a separate yes/no for.

    Created only when the confirmation question has actually been asked. It carries the
    fingerprint the question was asked about, so a reply that arrives after the world
    moved confirms nothing.
    """

    intent_id: str
    session_id: str
    assignment_key: str
    fingerprint: str


@dataclass(frozen=True)
class CoordinatorOutcome:
    """What the coordinator did. Either ``task`` (with ``session``) or ``message``.

    ``task`` -- preparation ran as a Phase 6B task; ``task.final_answer`` is the
    workbench's preparation report, and ``session`` carries the structured detail.
    ``message`` -- the coordinator needs the user (an ambiguous reference, no match, a
    service that is off). The loop returns it as a direct answer.
    """

    task: Any = None
    message: str = ""
    session: WorkSession | None = None


class AssignmentCoordinator:
    """Routes an assignment-preparation request through the existing task machinery."""

    def __init__(
        self,
        classroom: ClassroomService | None,
        llm: LLMProvider | None,
        *,
        service: AssignmentService | None = None,
        workbench: AssignmentWorkbench | None = None,
        review_service: ReviewService | None = None,
        account_label: str = "unknown",
        submission_service: Any = None,
        staging_service: Any = None,
        memory: Any = None,
    ) -> None:
        self._classroom = classroom
        self._llm = llm
        self._service = service or AssignmentService()
        self._workbench = workbench or AssignmentWorkbench()
        self._reviews = review_service
        self._account_label = account_label
        self._submissions = submission_service
        self._staging = staging_service
        #: Long-term memory, read-only from here (Phase 8D). Used for one thing: to
        #: tell the workbench how this user likes their work done. It is never a source
        #: of authority -- `AssignmentContext.contract()` is a fixed literal plus a
        #: sanitised work_dir, and nothing retrieved here is an input to it.
        self._memory = memory
        #: The review this session is waiting on the user to decide. One at a time,
        #: like the single live task -- and cleared once a decision is made.
        self._pending: _PendingReview | None = None
        #: The assignment-ambiguity question this session is waiting on an answer to,
        #: if any -- the pre-task counterpart to `_pending`. Set only inside `handle`'s
        #: own ambiguous-resolution branch; cleared as soon as it resolves, is judged
        #: unrelated, or narrows to nothing.
        self._pending_resolution: _PendingResolution | None = None
        #: Phase 7D. The submission JARVIS has put in front of the user and is waiting
        #: on a *separate* yes/no for. Never set by approving the work -- approval and
        #: submission confirmation are two decisions, and this only exists after the
        #: second question has actually been asked.
        self._pending_submission: _PendingSubmission | None = None

    @property
    def classroom(self) -> ClassroomService | None:
        """The Classroom service, so the composition root can share it into tools."""
        return self._classroom

    @property
    def review_service(self) -> ReviewService | None:
        return self._reviews

    @property
    def submission_service(self) -> Any:
        return self._submissions

    @property
    def staging_service(self) -> Any:
        return self._staging

    async def handle(
        self,
        user_text: str,
        session_id: str,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        *,
        task_service: Any,
        history: list[Any] | None = None,
    ) -> CoordinatorOutcome | None:
        """Prepare the referenced assignment, or ask the user which one they mean.

        Returns ``None`` when this is not an assignment-preparation request at all, so
        the loop carries on to its normal planning path.
        """
        settings = getattr(tool_context, "settings", None)

        # A reply to the submission question JARVIS asked comes first: it is the
        # narrowest, most consequential thing the user could be answering, and letting
        # a review classifier see "yes" first would be exactly the confusion between
        # the two decisions this phase exists to prevent.
        if (
            self._pending_submission is not None
            and self._pending_submission.session_id == session_id
        ):
            answered = self._handle_submission_reply(user_text, settings)
            if answered is not None:
                return answered

        # A reply to a review JARVIS is already waiting on takes priority over anything
        # else. This is deterministic classification -- no model call -- and the only
        # place a spoken/typed approval can enter the system.
        if self._pending is not None and self._pending.session_id == session_id:
            decided = await self._handle_review_reply(
                user_text, session_id, tool_context, schemas, task_service, history, settings
            )
            if decided is not None:
                return decided

        # A reply to the coordinator's *own* "which assignment did you mean?" question
        # -- asked before any task exists -- takes the next turn before the ordinary
        # work-request gate below. Without this, a short answer like "assignment 2" or
        # "the DBMS one" does not itself contain a work verb, never matches
        # `wants_preparation`/`wants_plan_execution`, and falls through to the generic
        # tool loop -- which re-derives the same cross-course ambiguity from scratch,
        # because nothing there remembers what was just asked.
        if (
            self._pending_resolution is not None
            and self._pending_resolution.session_id == session_id
        ):
            answered = await self._handle_pending_resolution(
                user_text, session_id, tool_context, schemas, task_service, history, settings
            )
            if answered is not None:
                return answered

        if not (wants_preparation(user_text) or wants_plan_execution(user_text)):
            return None
        if self._classroom is None or self._llm is None:
            return CoordinatorOutcome(
                message=(
                    "I can only prepare Classroom assignments once Google Classroom is "
                    "set up. Run `jarvis classroom login` first."
                )
            )
        if task_service is None:
            return CoordinatorOutcome(
                message="The task runner is switched off, so I cannot prepare that here."
            )

        try:
            board = await self._classroom.assignment_board()
        except ClassroomError as exc:
            msg = f"{exc.message} {exc.remediation}".strip() if exc.remediation else exc.message
            return CoordinatorOutcome(message=msg)

        summaries = self._service.summaries(board)
        zone = self._classroom.timezone
        # Matched on the request *without* any file it names or the words that only made
        # it a work request: "execute the plan ... using AI Unit 5.pdf" says what to do and
        # which file to read, not which assignment, and those words ("plan", "unit") would
        # otherwise match unrelated assignments. The full request is kept for the rest.
        named_out = _without_named_files(settings, user_text)
        reference = without_work_phrase(named_out)
        if not match_words(reference):
            # Nothing but the command was said ("execute the plan for assignment 2"): keep
            # the old answer -- ask for the class or title -- rather than list five.
            reference = named_out
        resolution = (
            self._service.resolve(reference, summaries, now=datetime.now(UTC), zone=zone)
            if summaries
            else None
        )
        names_an_active_course = bool(
            named_courses(reference, {s.ref.course_id: s.ref.course_name for s in summaries})
        )
        if (
            resolution is None
            or not (resolution.resolved or resolution.ambiguous)
            or not names_an_active_course
        ):
            # Look at archived courses only for one the request itself names (see
            # `_named_archived`): when nothing active matched, or when the request names
            # no active course -- so an active assignment that merely shares a word with
            # the request cannot hide the archived course the user did name. Its
            # assignments then compete with the active ones on the usual scores.
            archived = await self._named_archived(reference)
            if archived:
                resolution = self._service.resolve(
                    reference, [*summaries, *archived], now=datetime.now(UTC), zone=zone
                )
        if resolution is None:
            return CoordinatorOutcome(
                message="I could not see any assignments in your active classes to work on."
            )
        if resolution.ambiguous and resolution.candidates:
            # The request itself may already settle it: "... assignment 2" names a number that
            # exactly one candidate's title carries. The same rule a reply to the question would
            # get -- applied now, so the user is not asked what they already said.
            numbered = _numbered_title_index(reference, resolution.candidates)
            if numbered is not None:
                resolution = Resolution(
                    resolution.candidates[numbered], (), False, "matched by title number"
                )
        if not (resolution.resolved and resolution.match is not None):
            if resolution.ambiguous:
                self._pending_resolution = _PendingResolution(
                    session_id=session_id,
                    candidates=resolution.candidates,
                    wants_plan=wants_plan_execution(user_text),
                    request=user_text,
                )
                lines = "\n".join(f"  - {c.describe()}" for c in resolution.candidates)
                return CoordinatorOutcome(
                    message=f"A few assignments could be that one:\n{lines}\n\n"
                    "Which did you mean?"
                )
            return CoordinatorOutcome(
                message="I could not work out which assignment you meant. "
                "Could you name the class or the assignment title?"
            )

        return await self._continue_from_match(
            resolution.match, wants_plan_execution(user_text), session_id, tool_context,
            schemas, task_service, history, settings, request=user_text,
        )

    async def _named_archived(self, reference: str) -> list[AssignmentSummary]:
        """Assignments in the archived courses this request names. Never raises.

        Reached only when nothing on the active board matched. Classroom archives a course
        at the end of its term, and its assignments then vanish from the active board --
        so "assignment 2 for CS4X01" finds nothing, though the user named the course
        exactly. The archived course *list* is read (names only), and a course's
        assignments are read only for a course the request names (`named_courses`): a
        request that names none reads no archived coursework at all.
        """
        if self._classroom is None:
            return []
        try:
            listing = await self._classroom.list_courses(active_only=False)
            labels = {
                c.course_id: c.label()
                for c in listing.courses
                if c.state is CourseState.ARCHIVED
            }
            named = named_courses(reference, labels)
            found: list[AssignmentSummary] = []
            for course_id in named:
                board = await self._classroom.assignment_board(course_id=course_id)
                found.extend(self._service.summaries(board))
        except ClassroomError:
            log.warning("could not look in archived courses", exc_info=True)
            return []
        if named:
            log.info(
                "no active course matched; looked in %d archived course(s) the request "
                "names and found %d assignment(s)", len(named), len(found),
            )
        return found

    async def _continue_from_match(
        self,
        match: Any,
        wants_plan: bool,
        session_id: str,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        task_service: Any,
        history: list[Any] | None,
        settings: Any,
        *,
        request: str = "",
    ) -> CoordinatorOutcome:
        """Everything after a reference has resolved to exactly one assignment.

        Shared by `handle`'s own direct resolution and by a pending-disambiguation
        reply (`_handle_pending_resolution`) so the two never diverge on what
        "continuing the workflow" means. ``wants_plan`` is passed in rather than
        re-derived from whatever text just resolved the reference, because a
        disambiguating reply ("assignment 2") does not itself say "execute the plan" --
        that intent was only expressed in the *original* request.

        ``request`` is the user's own words -- the original request, plus the reply that
        settled it -- and is read only for a local PDF the user named (`_named_local_pdfs`).
        Never the brief: a file the assignment text mentions is not a file the user chose.
        """
        if self._classroom is None or self._llm is None:
            return CoordinatorOutcome(
                message=(
                    "I can only prepare Classroom assignments once Google Classroom is "
                    "set up. Run `jarvis classroom login` first."
                )
            )
        if task_service is None:
            return CoordinatorOutcome(
                message="The task runner is switched off, so I cannot prepare that here."
            )

        try:
            coursework = await self._classroom.get_coursework(
                match.ref.course_id, match.ref.source_id
            )
            course = await self._classroom.get_course(match.ref.course_id)
        except ClassroomError as exc:
            msg = f"{exc.message} {exc.remediation}".strip() if exc.remediation else exc.message
            return CoordinatorOutcome(message=msg)
        if coursework is None or course is None:
            return CoordinatorOutcome(
                message="That assignment or its class could not be read back from Classroom."
            )

        assignments = getattr(settings, "assignments", None)
        if getattr(assignments, "workflow", "fixed") == "fixed":
            # "prepare my assignment" and "execute the plan" are the same request here:
            # one continuous workflow, no model-proposed plan.
            return await self._run_workflow(
                match, coursework, course, session_id, tool_context, schemas,
                task_service, history, settings, request=request,
            )

        requirements = await understand(coursework.title, coursework.description, self._llm)
        work_dir = _choose_work_dir(settings, match.ref)
        context = self._service.build_context(
            course, coursework, requirements, zone=self._classroom.timezone, work_dir=work_dir,
            local_paths=_local_copies(settings, coursework),
            named_paths=_named_local_pdfs(settings, request),
            preferences=self._remembered_preferences(match.ref.title, requirements),
        )

        plan: WorkPlan | None = None
        if wants_plan:
            # Phase 14. The more specific of the two triggers wins when a phrase could
            # match both ("start executing the plan for my DBMS assignment" names a
            # work verb and an assignment noun too) -- naming "the plan" is the more
            # deliberate thing to have said.
            # The readable PDFs the task was given (an attachment's local copy, or one the
            # user named) -- so the plan starts by reading them instead of guessing.
            plan = await propose_plan(
                requirements, self._llm, sources=context.readable_sources()
            )
            if not plan.generated or not plan.steps:
                return CoordinatorOutcome(
                    message=(
                        f"I could not put together an executable plan for "
                        f"{match.ref.describe()}: {plan.notes or 'nothing to work from'}. "
                        "Ask me to explain the assignment first, or tell me what you'd "
                        "like done."
                    )
                )
            log.info(
                "executing assignment %s (%s) as a task in %s, from a %d-step plan",
                match.ref.source_id, match.ref.title, work_dir or "(no work dir)",
                len(plan.steps),
            )
        else:
            log.info(
                "preparing assignment %s (%s) as a task in %s",
                match.ref.source_id, match.ref.title, work_dir or "(no work dir)",
            )
        return await self._prepare_and_review(
            context, session_id, tool_context, schemas, task_service, history, settings,
            plan=plan,
        )

    async def _run_workflow(
        self,
        match: Any,
        coursework: Any,
        course: Any,
        session_id: str,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        task_service: Any,
        history: list[Any] | None,
        settings: Any,
        *,
        request: str,
    ) -> CoordinatorOutcome:
        """The one assignment workflow (see :mod:`jarvis.core.assignments.pipeline`).

        Stages: the brief is analysed while the sources are read (they do not depend on each
        other); the sources are judged; each requirement is drafted as its own bounded, checked
        section; when -- and only when -- every section has passed, JARVIS assembles them into
        one ``assignment.md`` and writes it once, through the executor; the workbench verifies
        exactly that file and the review is created.

        Everything expensive is checkpointed as it finishes: the requirements, every page read
        (by file hash), the source report and each accepted section. Running the same command
        after a failure resumes at the first unread page or the first unfinished section.
        """
        import asyncio
        import contextlib
        import uuid

        from jarvis.core.assignments.drafting import assemble, draft_sections
        from jarvis.core.assignments.pipeline import (
            STAGE_SOURCED,
            Checkpoints,
            WorkspaceFileGrant,
            next_draft_path,
        )
        from jarvis.core.assignments.sources import SourceReport, judge, read_sources
        from jarvis.documents.store import DocumentStore, sha256_of

        # `_continue_from_match` has already refused when either is missing.
        assert self._llm is not None and self._classroom is not None
        ref = match.ref
        key = f"{ref.source}:{ref.source_id}:{ref.course_id}"
        checkpoints = Checkpoints(self._memory.store if self._memory is not None else None)
        local_paths = _local_copies(settings, coursework)
        named_paths = _named_local_pdfs(settings, request)
        sources = tuple(
            dict.fromkeys(p for p in (*local_paths, *named_paths) if p.lower().endswith(".pdf"))
        )
        fingerprints = _fingerprints(settings, sources, sha256_of)
        assignments = getattr(settings, "assignments", None)
        read_budget = float(getattr(assignments, "read_budget_s", 300.0))
        run_id = f"w-{uuid.uuid4().hex[:8]}"
        scope = f"task:{run_id}"
        extras = getattr(tool_context, "extras", {}) or {}
        store = extras.get("documents")
        if not isinstance(store, DocumentStore):
            store = DocumentStore()
            extras["documents"] = store

        try:
            saved = checkpoints.load(key)
            if (
                saved is not None
                and saved[0] == STAGE_SOURCED
                and saved[1].get("fingerprints") == fingerprints
            ):
                state = saved[1]
                requirements = Requirements(**_tupled(state["requirements"]))
                report = SourceReport.from_dict(state["report"])
                sections = {int(k): str(v) for k, v in (state.get("sections") or {}).items()}
                if report.partial:
                    # Some pages were not read last time: read only those (saved pages are
                    # restored, never re-OCRed) and judge again with the same requirements.
                    docs = await read_sources(
                        sources, settings, store, scope, pages_db=checkpoints,
                        budget_s=read_budget,
                    )
                    fresh = judge(docs, requirements, course.label())
                    sections = _sections_still_valid(sections, report, fresh)
                    report = fresh
                    state = {**state, "report": report.to_dict(), "sections": sections}
                    checkpoints.save(key, STAGE_SOURCED, state)
                log.info(
                    "assignment %s: resuming (%d of %d section(s) already written)",
                    key, len(sections), len(report.coverage),
                )
            else:
                requirements, docs = await asyncio.gather(
                    understand(coursework.title, coursework.description, self._llm),
                    read_sources(
                        sources, settings, store, scope, pages_db=checkpoints,
                        budget_s=read_budget,
                    ),
                )
                report = judge(docs, requirements, course.label())
                sections = {}
                state = {
                    "fingerprints": fingerprints,
                    "requirements": vars(requirements),
                    "report": report.to_dict(),
                    "sections": {},
                }
                checkpoints.save(key, STAGE_SOURCED, state)
        finally:
            store.release(scope)  # the pages are checkpointed; the in-memory copy is not needed

        work_dir = _choose_work_dir(settings, ref)
        context = self._service.build_context(
            course, coursework, requirements, zone=self._classroom.timezone, work_dir=work_dir,
            local_paths=local_paths, named_paths=named_paths,
            preferences=self._remembered_preferences(ref.title, requirements),
        )

        # A run that died after writing the file but before clearing its checkpoint: that file
        # is this run's product only if it is exactly what the accepted sections assemble into.
        draft_path = _existing(settings, str(state.get("draft_path") or ""))
        complete_text = (
            assemble(ref.title, course.label(), report, sections)
            if report.coverage and len(sections) == len(report.coverage)
            else ""
        )
        if draft_path and complete_text and _file_text(settings, draft_path) == complete_text:
            session = await self._workbench.verify_written(
                context, written=[draft_path], settings=settings, source_report=report,
                complete=True, task_id=run_id,
                run_note=(
                    f"resumed after writing: {draft_path} was written by the interrupted run "
                    "and matches its checked sections, so it was verified, not written again"
                ),
            )
            self._finish_checkpoint(checkpoints, key, fingerprints)
            return await self._review_and_report(
                session, context, session_id, tool_context, settings
            )

        if not report.coverage:
            session = await self._workbench.verify_written(
                context, written=[], settings=settings, source_report=report, complete=False,
                task_id=run_id,
                run_note=(
                    "no requirements could be read from the brief, so nothing was drafted -- "
                    "nothing was written"
                ),
            )
            return await self._review_and_report(
                session, context, session_id, tool_context, settings
            )

        def keep(index: int, text: str) -> None:
            sections[index] = text
            checkpoints.save(key, STAGE_SOURCED, {**state, "sections": dict(sections)})

        retries = int(getattr(assignments, "draft_retries", 1))
        outcomes = await draft_sections(
            self._llm,
            ref.title,
            course.label(),
            report,
            done=dict(sections),
            on_section=keep,
            attempts=1 + retries,
            backoff_s=float(getattr(assignments, "retry_backoff_s", 3.0)),
            concurrency=int(getattr(assignments, "section_concurrency", 2)),
        )
        state = {**state, "sections": dict(sections)}
        missing = [i for i in range(len(report.coverage)) if i not in sections]
        if missing:
            failures = {o.index: o.error for o in outcomes if o.error}
            first = missing[0]
            note = (
                f"incomplete: {len(sections)} of {len(report.coverage)} section(s) passed their "
                f"checks; section {first + 1} did not ({failures.get(first, 'not attempted')}). "
                "No file was written. Run the same command again to resume from section "
                f"{first + 1} -- the finished sections are kept"
            )
            session = await self._workbench.verify_written(
                context, written=[], settings=settings, source_report=report, complete=False,
                task_id=run_id, run_note=note,
            )
            return await self._review_and_report(
                session, context, session_id, tool_context, settings
            )

        # Every section passed: assemble, then write ONE new file, once.
        text = assemble(ref.title, course.label(), report, sections)
        draft_path = next_draft_path(settings, work_dir) if work_dir else ""
        written: list[str] = []
        note = ""
        executor = extras.get("tool_executor")
        if not draft_path:
            note = "there is no assignment folder to write into, so nothing was written"
        elif executor is None:
            note = "no tool executor is available to write the draft, so nothing was written"
        else:
            # Where the file will go, recorded first: if the run dies after writing it, the next
            # run verifies that file instead of writing a second one.
            checkpoints.save(key, STAGE_SOURCED, {**state, "draft_path": draft_path})
            grant = (
                WorkspaceFileGrant(settings, work_dir, session_id, ref.title)
                if getattr(assignments, "preapprove_new_files", False)
                else None
            )
            broker = extras.get("permission_broker")
            holding = (
                broker.granted(grant)
                if grant is not None and broker is not None
                else contextlib.nullcontext()
            )
            from jarvis.tools.base import ToolCall

            call = ToolCall(
                id=f"{run_id}-assemble",
                name="create_file",
                arguments={"path": draft_path, "content": text},
            )
            with holding:
                result = await executor.execute(call, tool_context)
            if result.ok:
                written = [draft_path]
            else:
                note = f"the assembled draft could not be written: {result.content[:200]}"
        session = await self._workbench.verify_written(
            context, written=written, settings=settings, source_report=report,
            complete=bool(written), task_id=run_id, run_note=note,
        )
        if written:
            self._finish_checkpoint(checkpoints, key, fingerprints)
        return await self._review_and_report(session, context, session_id, tool_context, settings)

    @staticmethod
    def _finish_checkpoint(checkpoints: Any, key: str, fingerprints: dict[str, str]) -> None:
        """A finished preparation keeps nothing to resume: no sections, no excerpts, no pages."""
        checkpoints.clear(key)
        checkpoints.clear_pages([digest for digest in fingerprints.values() if digest])

    async def _handle_pending_resolution(
        self,
        user_text: str,
        session_id: str,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        task_service: Any,
        history: list[Any] | None,
        settings: Any,
    ) -> CoordinatorOutcome | None:
        """Answer a reply to the coordinator's own pending disambiguation question.

        Returns ``None`` only when the reply matches nothing in the pending candidates
        *and* independently reads as a fresh, well-formed assignment request of its
        own -- so a genuine change of topic is never trapped behind stale candidates.
        There is no `UNRELATED` classifier the way there is for a review reply: a
        disambiguation answer is rarely mistaken for small talk, so anything that is
        not a fresh request and does not match is treated as a failed attempt at
        answering the question just asked, and gets asked again.
        """
        pending = self._pending_resolution
        assert pending is not None
        if self._classroom is None:
            self._pending_resolution = None
            return None

        outcome = _resolve_pending(
            _without_named_files(settings, user_text),
            pending.candidates,
            now=datetime.now(UTC),
            zone=self._classroom.timezone,
        )

        if outcome.resolved and outcome.match is not None:
            self._pending_resolution = None
            return await self._continue_from_match(
                outcome.match, pending.wants_plan, session_id, tool_context, schemas,
                task_service, history, settings,
                request=f"{pending.request}\n{user_text}".strip(),
            )

        if outcome.ambiguous:
            # Progress, not a repeat: narrow to what still matches rather than
            # re-showing the original, wider candidate list.
            self._pending_resolution = _PendingResolution(
                session_id=session_id, candidates=outcome.candidates, wants_plan=pending.wants_plan,
                request=f"{pending.request}\n{user_text}".strip(),
            )
            lines = "\n".join(f"  - {c.describe()}" for c in outcome.candidates)
            return CoordinatorOutcome(
                message=f"Still a few that could be it:\n{lines}\n\nWhich did you mean?"
            )

        if wants_preparation(user_text) or wants_plan_execution(user_text):
            # A new work request in its own right -- let it through to the ordinary
            # gate below rather than misreading it as a failed disambiguation attempt.
            self._pending_resolution = None
            return None

        return CoordinatorOutcome(
            message=(
                "I couldn't match that to one of the assignments I just listed. Could "
                "you give the course name, the course code, or the exact assignment "
                "title?"
            )
        )

    def _remembered_preferences(
        self, title: str, requirements: Any
    ) -> list[RememberedContext]:
        """How this user likes work of this kind done, from memory. Never raises.

        Assignment preparation is where continuity is worth most -- "the way I did the
        last one" is exactly what a student means -- and `AssignmentContext` already
        had a `preferences` field, rendered as untrusted context, that nothing ever
        filled. This fills it.

        **What the query is actually made of.** An earlier version of this docstring
        said the query was built "never from the brief's body". That was wrong, and the
        correction matters more than the wording: ``title`` comes from Classroom, and
        ``requirements.deliverables`` is produced by `understand()`, which is a model
        call *over the assignment description*. So both halves of the query are derived
        from text JARVIS did not author, and someone who controls a brief has a weak
        influence over which of the user's memories get looked up.

        That is a retrieval-*selection* channel, not an authority one, and it is bounded
        on every side: only the user's own existing memories can be surfaced, nothing new
        is created, what comes back is labelled by provenance
        (:class:`~jarvis.memory.types.RememberedContext`) and rendered as untrusted task
        facts, and the contract this task runs under is built without reference to any of
        it. Narrowing the query to JARVIS-authored text alone would mean retrieving on
        the course name only, which would make the feature close to useless; the honest
        trade is to say plainly what the query is made of.
        """
        if self._memory is None:
            return []
        try:
            terms = " ".join([title, *getattr(requirements, "deliverables", ())][:6])
            return self._memory.preferences_for(terms)
        except Exception:
            log.warning("could not read preferences from memory", exc_info=True)
            return []

    # --- preparation + review creation -------------------------------

    async def _prepare_and_review(
        self,
        context: AssignmentContext,
        session_id: str,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        task_service: Any,
        history: list[Any] | None,
        settings: Any,
        *,
        plan: WorkPlan | None = None,
    ) -> CoordinatorOutcome:
        session = await self._workbench.prepare(
            context,
            task_service=task_service,
            tool_context=tool_context,
            schemas=schemas,
            session_id=session_id,
            history=history,
            plan=plan,
        )
        return await self._review_and_report(session, context, session_id, tool_context, settings)

    async def _review_and_report(
        self,
        session: WorkSession,
        context: AssignmentContext,
        session_id: str,
        tool_context: Any,
        settings: Any,
    ) -> CoordinatorOutcome:
        """The prepared work's review (when there is something to review) and the report."""
        task = session.task
        report = session.render_report()

        # Phase 15 live finding: a task blocked, cancelled or inconclusive before
        # anything was written -- zero products -- has nothing for a human to approve.
        # Offering "APPROVE this prepared work" for it would assert prepared work exists
        # when the report two lines above already says it does not. The workbench owns
        # that fact (`WorkSession.reviewable`); this reads it rather than re-deriving it.
        if self._reviews is not None and session.reviewable:
            try:
                review = self._reviews.create(
                    session,
                    session_id=session_id,
                    account_label=self._account_label,
                    settings=settings,
                )
                self._reviews.present(review.review_id)
                self._pending = _PendingReview(
                    review_id=review.review_id,
                    session_id=session_id,
                    assignment_key=review.snapshot.assignment_key,
                    context=context,
                )
                report += "\n\n" + _decision_prompt(review)
                await self._announce_ready(tool_context, review)
            except Exception:  # pragma: no cover - review creation must not lose the work
                log.exception("could not create a review for the prepared work")

        if task is not None:
            # The deterministic preparation report -- plus the approval question -- is
            # the answer the user sees, not the model's own summary.
            task.final_answer = report
            return CoordinatorOutcome(task=task, session=session)
        # No task ran (a resumed workflow only verified the draft already written): the report
        # is the reply itself.
        return CoordinatorOutcome(message=report, session=session)

    # --- review decisions (deterministic; no model call) ------------

    async def _handle_review_reply(
        self,
        user_text: str,
        session_id: str,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        task_service: Any,
        history: list[Any] | None,
        settings: Any,
    ) -> CoordinatorOutcome | None:
        pending = self._pending
        assert pending is not None
        reviews = self._reviews
        if reviews is None:
            return None

        kind = classify_review_reply(user_text, awaiting_yes_no=pending.awaiting_yes_no)

        if kind is ReviewReply.UNRELATED:
            return None  # a new topic; keep the review pending, let the loop handle it

        if kind is ReviewReply.SHOW:
            review = reviews.refresh(pending.review_id, settings) or reviews.get(pending.review_id)
            if review is None:
                self._pending = None
                return CoordinatorOutcome(message="That review is no longer available.")
            body = reviews.render(review)
            if review.status.is_open:
                pending.awaiting_yes_no = False
                body += "\n\n" + _decision_prompt(review)
            return CoordinatorOutcome(message=body)

        if kind is ReviewReply.AMBIGUOUS:
            pending.awaiting_yes_no = True
            return CoordinatorOutcome(
                message=(
                    "To be clear about what you want me to do with the prepared work:\n"
                    "  - say \"approve\" to mark it approved (nothing is submitted or sent),\n"
                    "  - tell me what to change, or\n"
                    "  - say \"reject\" to set it aside.\n"
                    "It's still on your machine either way."
                )
            )

        if kind is ReviewReply.APPROVE:
            try:
                review = reviews.approve(
                    pending.review_id, actor=_CONVERSATION_ACTOR, settings=settings
                )
            except ReviewStale as exc:
                self._pending = None
                return CoordinatorOutcome(
                    message=f"{exc}\nSay \"show me the review\" to see the current version."
                )
            except ReviewInvalid as exc:
                self._pending = None
                return CoordinatorOutcome(message=str(exc))
            self._pending = None
            await self._announce_resolved(tool_context, review, "the user approved it")
            return CoordinatorOutcome(message=_approved_message(review))

        if kind is ReviewReply.REJECT:
            try:
                rejected = reviews.decide(
                    pending.review_id,
                    ReviewDecision.REJECT,
                    actor=_CONVERSATION_ACTOR,
                    settings=settings,
                    reason=user_text.strip()[:400],
                )
            except ReviewInvalid as exc:
                self._pending = None
                return CoordinatorOutcome(message=str(exc))
            self._pending = None
            await self._announce_resolved(tool_context, rejected, "the user rejected it")
            return CoordinatorOutcome(
                message=(
                    "Understood -- I've marked that prepared work as rejected. I haven't "
                    "changed or removed anything; the files are still in the work folder "
                    "if you want them. Nothing was submitted, sent or uploaded."
                )
            )

        # kind is CHANGES
        return await self._request_changes(
            user_text, session_id, tool_context, schemas, task_service, history, settings
        )

    async def _request_changes(
        self,
        user_text: str,
        session_id: str,
        tool_context: Any,
        schemas: list[dict[str, Any]] | None,
        task_service: Any,
        history: list[Any] | None,
        settings: Any,
    ) -> CoordinatorOutcome:
        pending = self._pending
        assert pending is not None and self._reviews is not None
        if task_service is None:
            return CoordinatorOutcome(
                message="I can't rework that here -- the task runner is switched off."
            )
        request = " ".join(user_text.strip().split())[:400]
        try:
            self._reviews.decide(
                pending.review_id,
                ReviewDecision.REQUEST_CHANGES,
                actor=_CONVERSATION_ACTOR,
                settings=settings,
                reason=request,
            )
        except ReviewInvalid as exc:
            self._pending = None
            return CoordinatorOutcome(message=str(exc))

        log.info("changes requested on review %s; re-running the workbench", pending.review_id)
        revised = _with_change_request(pending.context, request)
        self._pending = None  # a new one is created by _prepare_and_review
        return await self._prepare_and_review(
            revised, session_id, tool_context, schemas, task_service, history, settings
        )

    # --- surface notifications (best-effort; never break a turn) ----

    async def _announce_ready(self, tool_context: Any, review: Review) -> None:
        bus = getattr(tool_context, "bus", None)
        if bus is None:
            return
        try:
            from jarvis.runtime.events import ReviewReady

            await bus.publish(
                ReviewReady(
                    review_id=review.review_id,
                    title=review.title,
                    text=self._reviews.render(review) if self._reviews else "",
                )
            )
        except Exception:  # pragma: no cover - the bus is best-effort here
            log.debug("could not publish ReviewReady", exc_info=True)

    async def _announce_resolved(self, tool_context: Any, review: Review, detail: str) -> None:
        bus = getattr(tool_context, "bus", None)
        if bus is None:
            return
        try:
            from jarvis.runtime.events import ReviewResolved

            await bus.publish(
                ReviewResolved(
                    review_id=review.review_id, status=review.status.value, detail=detail
                )
            )
        except Exception:  # pragma: no cover
            log.debug("could not publish ReviewResolved", exc_info=True)

    def note_external_decision(self, review: Review) -> None:
        """Called when a review is decided outside the conversation (CLI or GUI).

        Clears the pending review if it is the one that was just decided, so the next
        conversational turn does not still think a decision is owed.
        """
        if self._pending is not None and self._pending.review_id == review.review_id:
            self._pending = None

    def note_submission_finished(self, intent_id: str) -> None:
        """Called when a submission attempt ends, wherever it was run from."""
        if (
            self._pending_submission is not None
            and self._pending_submission.intent_id == intent_id
        ):
            self._pending_submission = None

    # --- Phase 7D: asking for, and reading, the second confirmation ---

    def offer_submission(
        self, intent: SubmissionIntent, session_id: str
    ) -> CoordinatorOutcome:
        """Put an exact submission in front of the user and ask the binary question.

        This is the *only* place ``_pending_submission`` is set, which is what makes the
        confirmation fresh by construction: it can only be answered after JARVIS has
        described this exact submission and asked about it.
        """
        self._pending_submission = _PendingSubmission(
            intent_id=intent.intent_id,
            session_id=session_id,
            assignment_key=intent.assignment_key,
            fingerprint=intent.fingerprint(),
        )
        return CoordinatorOutcome(
            message=(
                f"{intent.describe()}\n\n"
                "Do you want me to submit it? Say \"submit it\" to go ahead, or "
                "\"don't submit\" to leave it. Approving the work earlier was a "
                "different decision -- this is the one that hands it in."
            )
        )

    def _handle_submission_reply(
        self, user_text: str, settings: Any
    ) -> CoordinatorOutcome | None:
        """Read the user's answer to the submission question. Deterministic.

        Returns ``None`` when the reply is about something else entirely, so the turn
        carries on normally and the question stays open.
        """
        pending = self._pending_submission
        assert pending is not None
        service = self._submissions
        if service is None:
            self._pending_submission = None
            return None

        reply = classify_submit_reply(user_text)
        if reply is SubmitReply.UNRELATED:
            return None

        if reply is SubmitReply.DECLINE:
            self._pending_submission = None
            return CoordinatorOutcome(
                message=(
                    "Understood -- I haven't submitted anything. The work is still "
                    "prepared and approved on your machine, and nothing was sent."
                )
            )

        if reply is SubmitReply.AMBIGUOUS:
            return CoordinatorOutcome(
                message=(
                    "I need you to be explicit about this one, because it cannot be "
                    "undone. Say \"submit it\" to hand it in, or \"don't submit\" to "
                    "leave it as prepared work."
                )
            )

        # CONFIRM. The intent is re-read and re-fingerprinted: a reply that arrives
        # after the artifacts, the destination or the Classroom state moved is a reply
        # to a question that no longer describes reality.
        intent = service.get_intent(pending.intent_id)
        if intent is None:
            self._pending_submission = None
            return CoordinatorOutcome(
                message="That submission is no longer available. Run the check again."
            )
        if intent.fingerprint() != pending.fingerprint:
            self._pending_submission = None
            return CoordinatorOutcome(
                message=(
                    "The submission changed after I described it, so I have not sent "
                    "anything. Ask me to check it again and confirm the current version."
                )
            )
        try:
            confirmation = service.confirm(intent.intent_id, actor=_CONVERSATION_ACTOR)
        except SubmissionInvalid as exc:
            self._pending_submission = None
            return CoordinatorOutcome(message=f"{exc} Nothing was submitted.")

        # The confirmation is recorded; the *submission* still has to go through the
        # CONFIRM-gated tool, so the executor and the permission broker remain the only
        # path to the consequential call. Nothing has been sent at this point.
        return CoordinatorOutcome(
            message=(
                f"Confirmed. I'll submit {intent.destination.describe()} using "
                f"confirmation {confirmation.confirmation_id}.\n\n"
                "Run it with `assignment_submit_mock` -- you'll get one final prompt "
                "showing exactly what is being sent, and this goes to the simulated "
                "Classroom backend, not a real one."
            )
        )


def _with_change_request(context: AssignmentContext, request: str) -> AssignmentContext:
    """A copy of the assignment context with the user's change request folded in.

    The request is the user's own words -- trusted input, bounded here -- appended to the
    JARVIS-authored objective. The constraints are untouched: a change request cannot
    widen what the task may do.
    """
    from dataclasses import replace

    note = f" The user reviewed the previous draft and asked for these changes: {request}"
    return replace(context, extra_objective=(context.extra_objective + note).strip())


def _decision_prompt(review: Review) -> str:
    snap = review.snapshot
    verified = snap.verified_count
    total = len(snap.requirements)
    head = (
        f"I've prepared this and verified {verified} of {total} requirement(s)."
        if total
        else "I've prepared this."
    )
    return (
        f"{head} Would you like to APPROVE this prepared work "
        f"(review {review.review_id})? Say \"approve\", tell me what to change, or "
        "\"reject\". Approving records that you accept it -- it does not submit, send "
        "or upload anything."
    )


def _approved_message(review: Review) -> str:
    return (
        f"Approved. Review {review.review_id} is marked APPROVED -- you've accepted the "
        f"prepared work for \"{review.title}\" as it stands.\n\n"
        "Nothing was submitted, sent, uploaded or turned in. The files are in "
        f"{review.snapshot.work_dir or 'the work folder'} for you to hand in yourself. "
        "If any of them change, the approval no longer applies and you'll need to review "
        "again."
    )


def _slug(text: str, *, limit: int = 40) -> str:
    """A filesystem-safe slug: lowercase alnum and hyphens only, bounded.

    Fed the course name and assignment title, both of which originate from Classroom
    (untrusted). Stripping to ``[a-z0-9-]`` defuses any path trickery before the string
    ever reaches the sandbox, which would reject it anyway.
    """
    out = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return out[:limit].strip("-") or "assignment"


def _fingerprints(settings: Any, sources: tuple[str, ...], digest: Any) -> dict[str, str]:
    """Each source's current SHA-256 (or "" when it cannot be read), so a checkpoint is reused
    only while the files it was built from are unchanged."""
    if not sources or settings is None:
        return {}
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    out: dict[str, str] = {}
    sandbox = Sandbox.from_settings(settings)
    for source in sources:
        try:
            path = sandbox.resolve(source, must_exist=True).path
            out[source] = digest(path, settings.filesystem.max_pdf_bytes) or ""
        except (SandboxError, OSError):
            out[source] = ""
    return out


def _existing(settings: Any, path: str) -> str:
    """``path`` if it names a file that exists inside the sandbox, else ``""``."""
    if not path or settings is None:
        return ""
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    try:
        Sandbox.from_settings(settings).resolve(path, must_exist=True)
    except SandboxError:
        return ""
    return path


def _file_text(settings: Any, path: str) -> str:
    """The text of a sandbox file, or ``""`` when it cannot be read."""
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    try:
        target = Sandbox.from_settings(settings).resolve(path, must_exist=True).path
        return target.read_text(encoding="utf-8")
    except (SandboxError, OSError, UnicodeDecodeError):
        return ""


def _sections_still_valid(
    sections: dict[int, str], before: Any, after: Any
) -> dict[int, str]:
    """The finished sections a re-judged report still supports: same requirement at the same
    position, handed exactly the same pages. A section whose excerpts changed (more pages were
    read since) is written again rather than kept on evidence it no longer matches."""

    def basis(report: Any, index: int) -> tuple[str, frozenset[tuple[str, int]]] | None:
        if index >= len(report.coverage):
            return None
        coverage = report.coverage[index]
        return coverage.requirement, frozenset((e.source, e.page) for e in coverage.excerpts)

    return {
        index: text
        for index, text in sections.items()
        if basis(before, index) is not None and basis(before, index) == basis(after, index)
    }


def _tupled(data: dict[str, Any]) -> dict[str, Any]:
    """A checkpointed ``Requirements`` dict with its lists turned back into tuples."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}


def _choose_work_dir(settings: Any, ref: Any) -> str:
    """Pick one predictable folder for this assignment's drafts, inside the sandbox.

    Prefers a 'documents' root; falls back to any writable root that is not the JARVIS
    project itself; returns "" if the sandbox has nothing writable, in which case the
    task's own create_file calls will fail honestly at the gate.
    """
    if settings is None:
        return ""
    try:
        from jarvis.tools.fs_sandbox import Sandbox

        labels = Sandbox.from_settings(settings).labels
    except Exception:  # pragma: no cover - defensive; a broken sandbox config
        return ""
    if not labels:
        return ""
    root = next(
        (label for label in labels if label == "documents"),
        next((label for label in labels if label != "project"), labels[0]),
    )
    folder = f"{_slug(getattr(ref, 'course_name', ''))}-{_slug(getattr(ref, 'title', ''))}"
    return f"{root}/{_WORK_PARENT}/{folder}"


def _local_copies(settings: Any, coursework: Any) -> list[str]:
    """Sandbox files named exactly like one of the coursework's attachments. Names only.

    Without this the task is told an attachment exists and that it cannot be read, and is
    never told the user already has it locally -- so it either reports the material as
    missing or goes hunting for it by guesswork, among files with nearly the same name.

    Lists, never opens: what comes back is a sandbox path for the task's own read tools,
    which make every containment check again. Each hit is also put back through
    ``Sandbox.resolve`` here, so a denied folder or a link is never offered. The JARVIS
    project root is skipped -- a user's materials are not kept inside it. No attachments,
    no walk.
    """
    wanted = attachment_names(coursework)
    if settings is None or not wanted:
        return []
    return _find_in_sandbox(settings, lambda filename: normal_name(filename) in wanted)


def _named_local_pdfs(settings: Any, request: str) -> list[str]:
    """Sandbox PDFs the user named, by their full file name, in their own request.

    "use AI Unit 5.pdf" names ``AI Unit 5.pdf``: the name, extension included, must
    appear in the request (ignoring case and spacing) as a whole -- not run on from a
    letter or digit either side. Where one named file's name sits inside another's ("Unit
    5.pdf" inside "AI Unit 5.pdf"), only the longer is meant. Lists, never opens; the same
    bounded walk and containment checks as :func:`_local_copies`.
    """
    return [path for path, _start, _end in _named_pdf_matches(settings, request)]


def _without_named_files(settings: Any, text: str) -> str:
    """``text`` with every local PDF it names cut out, for scoring an assignment match.

    A file name says which file to read, not which assignment: left in, the words of "AI
    Unit 5.pdf" match any assignment titled "Unit ..." and crowd out the course the user
    named. Only names :func:`_named_local_pdfs` would select are cut, so this never
    removes words that were not a file name. The text comes back folded to lower case and
    single spaces, which the matcher does anyway.
    """
    said = " ".join(text.split()).casefold()
    matches = _named_pdf_matches(settings, text)
    if not matches:
        return text
    kept: list[str] = []
    cursor = 0
    for _path, start, end in sorted(matches, key=lambda m: m[1]):
        if start < cursor:
            continue
        kept.append(said[cursor:start])
        cursor = end
    kept.append(said[cursor:])
    return " ".join(" ".join(kept).split())


def _named_pdf_matches(settings: Any, request: str) -> list[tuple[str, int, int]]:
    """``(sandbox path, start, end)`` for each PDF :func:`_named_local_pdfs` selects; the
    span is in the request folded to lower case and single spaces."""
    said = " ".join(request.split()).casefold()
    if settings is None or ".pdf" not in said:
        return []

    spans: dict[str, tuple[int, int]] = {}

    def named(filename: str) -> bool:
        name = " ".join(filename.split()).casefold()
        if not name.endswith(".pdf"):
            return False
        for found in re.finditer(re.escape(name), said):
            start, end = found.span()
            before = said[start - 1] if start > 0 else " "
            after = said[end] if end < len(said) else " "
            if not (before.isalnum() or after.isalnum()):
                spans[filename] = (start, end)
                return True
        return False

    hits = _find_in_sandbox(settings, named)

    def inside_a_longer_name(path: str) -> bool:
        start, end = spans[path.rsplit("/", 1)[-1]]
        return any(
            other_start <= start and end <= other_end and (other_end - other_start) > (end - start)
            for other_start, other_end in spans.values()
        )

    return [
        (path, *spans[path.rsplit("/", 1)[-1]])
        for path in hits
        if not inside_a_longer_name(path)
    ]


def _find_in_sandbox(settings: Any, wanted: Any) -> list[str]:
    """Sandbox paths of files whose name ``wanted(filename)`` accepts. Names only.

    Bounded by :data:`_LOCAL_SCAN_CAP` files looked at and :data:`_LOCAL_COPY_LIMIT`
    hits. Each hit is put back through ``Sandbox.resolve``, so a denied folder or a link
    is never offered; the project root and excluded folders are not walked.
    """
    try:
        from jarvis.tools.fs_sandbox import Sandbox, SandboxError

        sandbox = Sandbox.from_settings(settings)
        excluded = {name.lower() for name in settings.filesystem.find_exclude_dirs}
    except Exception:  # pragma: no cover - defensive; a broken sandbox config
        return []

    import os

    hits: list[str] = []
    seen = 0
    for base in sandbox.resolved_roots():
        if base.root_label == "project":
            continue
        for dirpath, dirnames, filenames in os.walk(base.path):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in excluded)
            for filename in sorted(filenames):
                seen += 1
                if seen > _LOCAL_SCAN_CAP:
                    return hits
                if not wanted(filename):
                    continue
                full = os.path.join(dirpath, filename)
                if os.path.islink(full):
                    continue
                rel = os.path.relpath(full, base.path).replace(os.sep, "/")
                label_path = f"{base.root_label}/{rel}"
                try:
                    sandbox.resolve(label_path, must_exist=True)
                except SandboxError:
                    continue
                hits.append(label_path)
                if len(hits) >= _LOCAL_COPY_LIMIT:
                    return hits
    return hits


__all__ = [
    "AssignmentCoordinator",
    "CoordinatorOutcome",
    "ReviewReply",
    "classify_review_reply",
    "wants_preparation",
]

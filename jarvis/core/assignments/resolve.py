"""Turning "my compiler assignment" into one specific piece of coursework.

**Deterministic. No model is asked anything.** The question "which of these forty
assignments did the user mean?" has a right answer that lives in the Classroom data --
course name, title, due date, recency, status -- and a scoring function over those
signals is both cheaper and more predictable than a language model's guess.

The rule that matters: **a weak match is never chosen silently.** If the best candidate
does not clearly beat the rest, :func:`resolve` returns them all with ``ambiguous=True``
and the caller asks the user. If nothing scores above the floor, it returns no match and
the caller says so. It never invents an assignment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, tzinfo

from jarvis.core.assignments.models import AssignmentSummary, WorkStatus

#: A candidate must score at least this to be considered a match at all.
MIN_SCORE = 2.0

#: The best candidate must beat the second by at least this ratio to win outright.
#: Otherwise the result is ambiguous and the user is asked.
DECISIVE_RATIO = 1.6

#: Words that carry no signal for matching -- they appear in half of all briefs.
_STOP = frozenset(
    {
        "the", "a", "an", "my", "me", "i", "assignment", "assignments", "homework",
        "task", "work", "on", "for", "of", "to", "and", "or", "in", "this", "that",
        "please", "jarvis", "help", "with", "do", "finish", "complete", "start",
        "due", "class", "course", "latest", "newest", "recent", "last",
    }
)

_DAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


@dataclass(frozen=True)
class Resolution:
    """The outcome of trying to match a natural reference to an assignment."""

    match: AssignmentSummary | None
    candidates: tuple[AssignmentSummary, ...]
    ambiguous: bool
    reason: str

    @property
    def resolved(self) -> bool:
        return self.match is not None and not self.ambiguous

    def describe(self) -> str:
        if self.resolved and self.match is not None:
            return f"resolved to: {self.match.describe()}"
        if self.ambiguous:
            lines = ["several assignments could match -- which one?"]
            lines.extend(f"  - {c.describe()}" for c in self.candidates)
            return "\n".join(lines)
        return f"no assignment matched ({self.reason})"


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in words if t not in _STOP and len(t) > 1]


def match_words(text: str) -> list[str]:
    """The words of ``text`` that matching scores on: no stop words, nothing one long."""
    return _tokens(text)


def _overlap(reference: list[str], target: str) -> float:
    """How many reference tokens appear in the target string. Partial credit for stems."""
    target_tokens = set(re.findall(r"[a-z0-9]+", target.lower()))
    score = 0.0
    for token in reference:
        if token in target_tokens:
            score += 1.0
            continue
        stems = [
            t
            for t in target_tokens
            if len(t) >= 4 and (t.startswith(token) or token.startswith(t))
        ]
        if not stems:
            continue
        # "compiler" vs "compilers" is the same word; a short stem overlap ("com"
        # against "compilers") is a coincidence. Credit the distinctive one nearly in
        # full, the vague one only a little.
        best = min(stems, key=len)
        score += 0.85 if len(token) >= 5 and len(best) >= 5 else 0.4
    return score


def score_candidate(
    reference_tokens: list[str],
    reference_raw: str,
    summary: AssignmentSummary,
    *,
    now: datetime,
    zone: tzinfo,
) -> float:
    """A single number for how well one assignment matches the reference.

    Course and title carry the weight; description is a weak signal; a "due friday"
    phrase and a "latest" phrase adjust at the margin. All deterministic.
    """
    if not reference_tokens:
        return 0.0

    course = _overlap(reference_tokens, summary.ref.course_name) * 2.5
    title = _overlap(reference_tokens, summary.ref.title) * 3.0
    desc = (
        _overlap(reference_tokens, summary.instructions_preview) * 0.5
        if summary.instructions_preview
        else 0.0
    )
    score = course + title + desc

    low = reference_raw.lower()

    # "due friday" / "due tomorrow" / "due this week"
    if "tomorrow" in low and summary.days_until_due == 1:
        score += 2.0
    if "today" in low and summary.days_until_due == 0:
        score += 2.0
    days = summary.days_until_due
    if "this week" in low and days is not None and 0 <= days <= 7:
        score += 1.0
    for day_name, weekday in _DAY_NAMES.items():
        if day_name in low and summary.days_until_due is not None:
            target = _next_weekday(now, zone, weekday)
            if summary.days_until_due == target:
                score += 2.0

    # status words in the reference act as a soft filter
    wants_late = any(w in low for w in ("overdue", "late", "missing"))
    if wants_late and summary.status is WorkStatus.MISSING:
        score += 1.5
    if "pending" in low and summary.status is WorkStatus.PENDING:
        score += 1.0

    return score


def _next_weekday(now: datetime, zone: tzinfo, weekday: int) -> int:
    """Days from today to the next occurrence of this weekday, in the user's zone."""
    today = now.astimezone(zone).weekday()
    return (weekday - today) % 7 or 7


def resolve(
    reference: str,
    summaries: list[AssignmentSummary],
    *,
    now: datetime,
    zone: tzinfo,
) -> Resolution:
    """Match a natural reference against a list of assignments.

    ``summaries`` is normally the pending board, but the caller may pass a wider list
    ("work on the assignment I submitted last week"). Returns a :class:`Resolution` --
    a clear match, an ambiguity to put to the user, or an honest miss.
    """
    ref_tokens = _tokens(reference)
    if not summaries:
        return Resolution(None, (), False, "there are no assignments to match against")
    if not ref_tokens:
        return Resolution(
            None, tuple(summaries[:5]), True,
            "the request did not say which assignment",
        )

    scored = sorted(
        (
            (score_candidate(ref_tokens, reference, s, now=now, zone=zone), s)
            for s in summaries
        ),
        key=lambda pair: pair[0],
        reverse=True,
    )

    best_score, best = scored[0]
    if best_score < MIN_SCORE:
        return Resolution(
            None, (), False,
            f"nothing matched {reference!r} well enough to be sure",
        )

    prefers_latest = any(w in reference.lower() for w in ("latest", "newest", "recent"))

    contenders = [
        (sc, s)
        for sc, s in scored
        if sc >= MIN_SCORE and sc * DECISIVE_RATIO >= best_score
    ]
    if len(contenders) == 1:
        return Resolution(best, (best,), False, f"clear match (score {best_score:.1f})")

    if prefers_latest:
        # "the latest X" -- break the tie by recency among the contenders, if the data
        # supports it. days_until_due ascending is a reasonable proxy for "most recent
        # deadline"; a real recency field would be better but is not on the summary.
        newest = min(
            (s for _, s in contenders),
            key=lambda s: (s.days_until_due if s.days_until_due is not None else 10_000),
        )
        return Resolution(newest, tuple(s for _, s in contenders), False, "chose the latest")

    return Resolution(
        None,
        tuple(s for _, s in contenders[:5]),
        True,
        f"{len(contenders)} assignments match {reference!r} about equally",
    )


#: How much of a course's own name a request must repeat to count as naming that course:
#: two of its words (a course code counts as one), never one generic word on its own.
COURSE_NAMED_SCORE = 2.0

#: Courses a single request may be taken to name. More than this is not "explicit".
MAX_NAMED_COURSES = 3


def named_courses(reference: str, course_labels: dict[str, str]) -> list[str]:
    """The ids of the courses this request explicitly names, best first.

    For looking beyond the active board, which is only done for a course the user named:
    a course is named when the request repeats at least :data:`COURSE_NAMED_SCORE` of its
    name, and only the courses that score about as well as the best one count -- the same
    decisive-ratio rule :func:`resolve` applies to assignments. A request that names no
    course names nothing, so nothing further is searched. Deterministic; no model call.
    """
    tokens = _tokens(reference)
    if not tokens or not course_labels:
        return []
    scored = sorted(
        ((_overlap(tokens, label), course_id) for course_id, label in course_labels.items()),
        key=lambda pair: pair[0],
        reverse=True,
    )
    best = scored[0][0]
    if best < COURSE_NAMED_SCORE:
        return []
    return [
        course_id
        for score, course_id in scored
        if score >= COURSE_NAMED_SCORE and score * DECISIVE_RATIO >= best
    ][:MAX_NAMED_COURSES]


__all__ = [
    "COURSE_NAMED_SCORE",
    "DECISIVE_RATIO",
    "MAX_NAMED_COURSES",
    "MIN_SCORE",
    "Resolution",
    "match_words",
    "named_courses",
    "resolve",
    "score_candidate",
]

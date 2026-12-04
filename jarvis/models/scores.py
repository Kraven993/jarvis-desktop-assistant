"""What the benchmark learned, in a form the router can rank by.

Scores are per (model, task family) rather than a single number per model, because the
measurements do not support a single number: a small fast model can be excellent at
casual conversation and useless at multi-tool sequencing, and collapsing that to one
figure throws away the part that makes routing worth doing.

Stored as JSON beside the other JARVIS state. Durable, unlike runtime health, because a
benchmark result is a fact about a model that stays true between sessions -- and because
re-running the benchmark costs real quota.

A missing score is not zero. :meth:`ScoreBook.score_for` returns ``None``, and the router
treats an unmeasured model as *usable but unranked* rather than as bad -- the alternative
is that nothing new is ever tried, and the day a provider adds a better free model JARVIS
never notices.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from jarvis.models.tasks import TaskKind

log = logging.getLogger("jarvis.models.scores")

#: Schema version, so a future change to what a score means can be detected rather than
#: silently mixing incomparable numbers.
SCHEMA_VERSION = 1


@dataclass
class Score:
    """One model's measured performance on one task family."""

    model_key: str
    task: str
    #: 0.0-1.0. The grader's mean over that family's scenarios.
    score: float = 0.0
    #: Mean seconds per call. Ranked on separately from quality.
    latency_s: float = 0.0
    runs: int = 0
    failures: int = 0
    measured_at: float = field(default_factory=time.time)

    @property
    def successes(self) -> int:
        return max(0, self.runs - self.failures)

    @property
    def measured(self) -> bool:
        """Whether `score` means anything.

        A family where every call failed produces no quality signal at all -- the model
        never answered, so there is nothing to have graded. Storing 0.0 for that would
        make "measured as bad" and "was down when we asked" the same number, and a
        provider having a bad ten minutes would permanently outrank itself.

        The row is still kept: `runs` and `failures` are real evidence about
        reliability, and discarding them would hide an outage rather than record it.
        """
        return self.successes > 0

    @property
    def reliability(self) -> float:
        return 1.0 - (self.failures / self.runs) if self.runs else 1.0


class ScoreBook:
    """Benchmark results, keyed by ``model_key`` and task family."""

    def __init__(self, scores: list[Score] | None = None) -> None:
        self._scores: dict[tuple[str, str], Score] = {}
        for score in scores or []:
            self._scores[(score.model_key, score.task)] = score

    def __len__(self) -> int:
        return len(self._scores)

    def put(self, score: Score) -> None:
        self._scores[(score.model_key, score.task)] = score

    def merge(self, other: ScoreBook) -> ScoreBook:
        """Fold another book into this one, keeping the better evidence.

        The rule, and the reason for it: **a failure never displaces a measurement.** A
        benchmark run that hits a quota wall, an outage, or a revoked credential produces
        rows that are real information about availability and no information at all about
        quality. Letting those overwrite a model's existing scores would mean one bad
        afternoon erases everything known about a provider -- which is exactly what
        happened when a truncated run replaced a full one and the Gemini results
        vanished.

        So: a new row wins when it is measured, or when the row it replaces is not.
        Between two measured rows the newer one wins, because a model's behaviour today
        is better evidence than its behaviour last week.
        """
        for key, incoming in other._scores.items():
            existing = self._scores.get(key)
            if existing is None:
                self._scores[key] = incoming
                continue
            if incoming.measured or not existing.measured:
                self._scores[key] = incoming
        return self

    def score_for(self, model_key: str, task: TaskKind | str) -> Score | None:
        """This model's score on this family, or ``None`` if never measured."""
        return self._scores.get((model_key, str(task)))

    def all_for(self, model_key: str) -> list[Score]:
        return [s for (key, _), s in self._scores.items() if key == model_key]

    def overall(self, model_key: str) -> float | None:
        """Mean across every family measured for this model.

        Used as a weak fallback when a specific family has no measurement: knowing a
        model is generally good is better evidence than nothing, and much worse evidence
        than a direct measurement, which is why the router prefers the latter.
        """
        scores = [s for s in self.all_for(model_key) if s.measured]
        if not scores:
            return None
        return sum(s.score for s in scores) / len(scores)

    def best_for(self, task: TaskKind | str) -> Score | None:
        ranked = self.ranked(task)
        return ranked[0] if ranked else None

    def ranked(self, task: TaskKind | str) -> list[Score]:
        """This family's measured scores, best first.

        Ordered by quality, then by **how many scenarios actually produced an answer**,
        then by latency. That middle term matters: a model measured on one of a family's
        two scenarios can score 1.00 and sit above a model that scored 1.00 on both,
        which is not the same claim. Partial coverage happens for real reasons -- a
        provider that cannot accept a fixture, a quota that ran out mid-family -- so the
        fix is to rank fuller evidence higher rather than to discard the partial row.
        """
        candidates = [
            s for (_, family), s in self._scores.items()
            if family == str(task) and s.measured
        ]
        return sorted(candidates, key=lambda s: (-s.score, -s.successes, s.latency_s))

    # --- persistence ------------------------------------------------------

    def save(self, path: Path) -> None:
        payload = {
            "version": SCHEMA_VERSION,
            "saved_at": time.time(),
            "scores": [asdict(score) for score in self._scores.values()],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ScoreBook:
        """Read a score file. A missing or unreadable file is an empty book, not an error.

        Benchmark results are an optimisation: without them the router falls back to
        capability and health, which still works. Refusing to start because a JSON file
        is corrupt would trade a working assistant for a tidy invariant.
        """
        if not path.exists():
            return cls()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("could not read benchmark scores from %s: %s", path, exc)
            return cls()

        if int(payload.get("version") or 0) != SCHEMA_VERSION:
            log.warning(
                "benchmark scores at %s are version %s, expected %d; ignoring them",
                path, payload.get("version"), SCHEMA_VERSION,
            )
            return cls()

        scores = []
        for entry in payload.get("scores") or []:
            try:
                scores.append(Score(**entry))
            except TypeError:
                continue  # a row from a different shape; skip it rather than fail
        return cls(scores)


__all__ = ["SCHEMA_VERSION", "Score", "ScoreBook"]

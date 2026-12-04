"""When to try again, and when trying again is just noise.

Every remote provider fails in the same three ways -- a transient 5xx, a rate limit, and
a fault no amount of retrying will fix -- so the policy for telling them apart lives here
rather than being written out once per adapter.

The rule that matters: **a rate limit is retried only when the wait is short.** A burst
limit says "retry in 3s" and is worth waiting for. A daily-quota wall says "retry in 40s"
or gives no delay at all, and sitting on it helps nobody -- the right move is to fail fast
so the router can pick a different provider, which is precisely the capability Phase 6A
adds. Blocking for a minute inside one adapter would waste the alternative.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
from dataclasses import dataclass

log = logging.getLogger("jarvis.providers.llm.retry")

#: How many times to send a request that keeps failing transiently.
MAX_ATTEMPTS = 4

#: Base seconds for exponential backoff (1, 2, 4 ... plus jitter).
BACKOFF_BASE = 1.0

#: A rate limit is only waited out when the advertised delay is at most this long.
MAX_RATE_LIMIT_WAIT_S = 15.0


@dataclass(frozen=True)
class Attempt:
    """What to do about one failure."""

    retry: bool
    delay_s: float = 0.0
    #: Whether this failure was a rate limit, which the health tracker records
    #: separately from a plain error -- a 429 says the model works and you are early,
    #: not that the model is broken.
    rate_limited: bool = False


def classify_status(status: int, retry_after: float | None, attempt: int) -> Attempt:
    """Decide what to do about an HTTP status.

    ``retry_after`` is the server's own advertised wait in seconds, where it gave one.
    """
    if status == 429:
        if retry_after is not None and 0 < retry_after <= MAX_RATE_LIMIT_WAIT_S:
            return Attempt(retry=True, delay_s=retry_after, rate_limited=True)
        # No delay given, or a long one: this is a quota wall. Hand it back so the
        # router can try somewhere else.
        return Attempt(retry=False, rate_limited=True)

    if status in (500, 502, 503, 504):
        return Attempt(retry=True, delay_s=backoff(attempt))

    # 400 (malformed), 401/403 (auth), 404 (no such model): all faults a retry repeats.
    return Attempt(retry=False)


def backoff(attempt: int) -> float:
    """Exponential backoff with jitter, so parallel clients do not resynchronise."""
    return BACKOFF_BASE * (2 ** max(0, attempt - 1)) + random.uniform(0, 0.4)


async def sleep(delay_s: float) -> None:
    await asyncio.sleep(delay_s)


def parse_retry_after(value: str | None) -> float | None:
    """Read a ``Retry-After`` header, or a delay embedded in an error body.

    Accepts the header's plain-seconds form, and the ``retry in 3.5s`` phrasing that
    several providers put in a JSON error message instead.
    """
    if not value:
        return None
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    match = re.search(r"([\d.]+)\s*s", text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def one_line(exc: BaseException | str, limit: int = 200) -> str:
    """First line of an error, bounded.

    Provider error bodies run to paragraphs of JSON with quota tables in them; a log
    line wants the first sentence. Also keeps a long body from carrying a URL with a key
    in its query string into a log file.
    """
    text = str(exc).splitlines()
    return (text[0] if text else "")[:limit]


__all__ = [
    "BACKOFF_BASE",
    "MAX_ATTEMPTS",
    "MAX_RATE_LIMIT_WAIT_S",
    "Attempt",
    "backoff",
    "classify_status",
    "one_line",
    "parse_retry_after",
    "sleep",
]

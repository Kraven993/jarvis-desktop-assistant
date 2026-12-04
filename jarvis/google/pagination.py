"""Walking Google's paged list endpoints, with a stop built in.

Every Google ``list`` method here is paged, and the first page is never guaranteed to be
the whole answer. It is also never guaranteed to be *finite*: a server that keeps
returning the same ``nextPageToken`` -- or a bug on our side that forgets to pass the
token along -- turns "what have I got on?" into an unbounded loop against somebody's API
quota. So this is the only way pages are followed, and it cannot run away:

* a hard cap on pages **and** on items, whichever is hit first;
* a repeated page token is treated as the end, not as another lap;
* an empty page with a token still advances, because Google does return those;
* whether the cap was hit is reported, so a caller can say "there are more" rather
  than presenting a truncated list as if it were complete.

Nothing above this module knows page tokens exist.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("jarvis.google.pagination")

#: Safety rails, shared by every Google service. A student has tens of courses and
#: hundreds of assignments, and a week of calendar has tens of events -- anything past
#: this is a runaway, not a big result. Per-service page sizes live with their service,
#: because Google's own caps differ (Classroom 100, calendarList 250, events 2500).
DEFAULT_MAX_PAGES = 20
DEFAULT_MAX_ITEMS = 500


@dataclass(frozen=True)
class Page:
    """One raw response from a Google list method."""

    items: list[dict[str, Any]]
    next_page_token: str | None


@dataclass(frozen=True)
class PagedResult:
    """Everything that was collected, and whether that is all of it."""

    items: list[dict[str, Any]]
    truncated: bool = False
    pages_fetched: int = 0

    def __len__(self) -> int:
        return len(self.items)


#: A function that fetches one page given a token. The API layer supplies it.
PageFetcher = Callable[[str | None], Page]


def collect(
    fetch: PageFetcher,
    *,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> PagedResult:
    """Follow page tokens until the data runs out or a limit is reached."""
    items: list[dict[str, Any]] = []
    token: str | None = None
    seen_tokens: set[str] = set()
    pages = 0

    while pages < max_pages:
        page = fetch(token)
        pages += 1

        for item in page.items:
            if isinstance(item, dict):
                items.append(item)
            if len(items) >= max_items:
                log.info("stopped paginating at the %d-item limit", max_items)
                return PagedResult(items=items[:max_items], truncated=True, pages_fetched=pages)

        token = page.next_page_token
        if not token:
            return PagedResult(items=items, truncated=False, pages_fetched=pages)
        if token in seen_tokens:
            # The server handed back a token we have already followed. Continuing
            # would loop forever; treat it as the end and say the data is complete,
            # because we did see every page it offered.
            log.warning("Google returned a repeated page token; stopping")
            return PagedResult(items=items, truncated=False, pages_fetched=pages)
        seen_tokens.add(token)

    log.info("stopped paginating at the %d-page limit", max_pages)
    return PagedResult(items=items, truncated=True, pages_fetched=pages)

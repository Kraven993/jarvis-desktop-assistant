"""Classroom's page size, over the shared Google paginator.

The walking logic -- caps on pages and items, repeated-token detection, truncation
reporting -- is in :mod:`jarvis.google.pagination` and shared with Calendar. Only the
page size is Classroom's own: Google caps these endpoints at 100 per page, where
``calendarList`` allows 250 and ``events`` allows 2500.
"""

from __future__ import annotations

from jarvis.google.pagination import (
    DEFAULT_MAX_ITEMS,
    DEFAULT_MAX_PAGES,
    Page,
    PagedResult,
    PageFetcher,
    collect,
)

#: Classroom's own page size cap for these endpoints.
DEFAULT_PAGE_SIZE = 100

__all__ = [
    "DEFAULT_MAX_ITEMS",
    "DEFAULT_MAX_PAGES",
    "DEFAULT_PAGE_SIZE",
    "Page",
    "PageFetcher",
    "PagedResult",
    "collect",
]

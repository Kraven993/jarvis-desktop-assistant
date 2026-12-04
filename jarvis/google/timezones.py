"""Which zone "tomorrow" means, resolved once for every Google service.

Both Classroom and Calendar have to answer the same question -- *whose* day is this? --
and getting it wrong is invisible rather than loud: an assignment due at 18:30 UTC is
due at midnight in Kolkata, so a wrong zone silently moves a deadline to the previous
day and nothing raises.

The order is deliberate:

1. the service's own setting (``google.calendar.timezone``), for the rare case where a
   calendar should be read in a zone other than the account's;
2. ``google.timezone``, the account-level default, so one value covers everything;
3. the machine's local zone -- the same source the agent's "current context" prompt
   already uses, so the model and the tools never disagree about what day it is;
4. UTC, with a warning, if the machine cannot say. Never silently.

An unknown IANA name falls through to the machine rather than raising: a typo in a
config file should degrade to the sensible default, not stop JARVIS from starting. On
Windows there is no system IANA database at all, which is why ``tzdata`` is a
dependency -- without it every named zone here would take that fallback.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, tzinfo

log = logging.getLogger("jarvis.google.timezones")


def local_timezone() -> tzinfo:
    """The machine's zone, or UTC if it has none to give."""
    local = datetime.now().astimezone().tzinfo
    if local is None:  # pragma: no cover - astimezone() always attaches one
        log.warning("the local timezone could not be determined; assuming UTC")
        return UTC
    return local


def resolve_timezone(*names: str | None) -> tzinfo:
    """The first usable IANA zone among ``names``, else the machine's, else UTC.

    Callers pass their preferences in order -- service setting first, account default
    second -- and blanks are skipped, so an unset service setting simply defers.
    """
    for name in names:
        cleaned = (name or "").strip()
        if not cleaned:
            continue
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo(cleaned)
        except Exception:
            # Includes ZoneInfoNotFoundError, which on Windows means the tzdata wheel
            # is missing rather than that the name is wrong.
            log.warning("unknown timezone %r in settings; using the local zone", cleaned)
    return local_timezone()

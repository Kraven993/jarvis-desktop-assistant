"""What can go wrong driving a browser, in terms a user can act on."""

from __future__ import annotations

from jarvis.runtime.errors import JarvisError


class BrowserError(JarvisError):
    """A browser operation failed."""


class BrowserUnavailable(BrowserError):
    """Playwright or its browser binary is not installed.

    Optional, like the voice extras: JARVIS runs fine without a browser and says so
    rather than failing to start.
    """


class BrowserDisabled(BrowserError):
    """The browser subsystem is switched off in settings."""


class NavigationRefused(BrowserError):
    """The navigation policy refused a destination.

    Its own class because it is a *decision*, not a fault. The message names the reason,
    and the caller is expected to tell the user rather than route around it.
    """


class PageNotFound(BrowserError):
    """No open page with that id.

    Routinely benign: a page id from earlier in the conversation whose tab has since
    been closed, by JARVIS or by the site.
    """


class ElementNotFound(BrowserError):
    """No element matched the locator, or too many did.

    Both cases are one error on purpose: "I could not act on exactly one thing" is the
    same problem for the caller, and acting on the first of several matches is how
    automation clicks the wrong button.
    """


class BrowserTimeout(BrowserError):
    """An operation did not finish inside its budget."""


class DownloadRefused(BrowserError):
    """A download was refused by policy -- too large, too many, or an unusable name."""

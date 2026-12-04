"""Controlled browser automation.

JARVIS can open a browser, go where the user asks, read a page, click, type, and take a
screenshot. It cannot run script, reach the local filesystem, compose arbitrary HTTP
requests, or open a debugging channel to the browser -- not because those are discouraged
but because :mod:`.driver` declares a protocol that has no method for them.

    LLM
      |
      v
    browser_* tools        arguments validated, risk classified
      |
      v
    ToolExecutor           the existing gate: policy, broker, audit
      |
      v
    BrowserService         navigation policy, bounds, downloads, screenshots
      |
      v
    BrowserDriver          the only place Playwright exists
      |
      v
    Chromium               JARVIS's own profile, never the user's Chrome

Two rules the layering exists to keep:

* **Page content is untrusted.** Everything a page says -- its title, its links, its
  text -- was written by a stranger and reaches the model inside the agent's existing
  untrusted-content frame. Nothing in this package acts on it.
* **The executor stays the boundary.** Nothing here approves anything. The service
  reports a decision; the executor and the permission broker act on it.
"""

from __future__ import annotations

from jarvis.browser.errors import (
    BrowserDisabled,
    BrowserError,
    BrowserTimeout,
    BrowserUnavailable,
    DownloadRefused,
    ElementNotFound,
    NavigationRefused,
    PageNotFound,
)
from jarvis.browser.models import (
    BrowserStatus,
    DownloadRef,
    Element,
    ElementKind,
    PageInfo,
    PageSnapshot,
    ScreenshotRef,
    ScreenshotScope,
)
from jarvis.browser.policy import (
    Decision,
    NavigationPolicy,
    Verdict,
    classify_action,
    looks_consequential,
    risk_for_click,
)
from jarvis.browser.service import BrowserService, browser_available, build_browser_service
from jarvis.browser.urls import (
    ALLOWED_SCHEMES,
    NAMED_FORBIDDEN_SCHEMES,
    Target,
    UrlRefused,
    parse_url,
)

__all__ = [
    "ALLOWED_SCHEMES",
    "NAMED_FORBIDDEN_SCHEMES",
    "BrowserDisabled",
    "BrowserError",
    "BrowserService",
    "BrowserStatus",
    "BrowserTimeout",
    "BrowserUnavailable",
    "Decision",
    "DownloadRef",
    "DownloadRefused",
    "Element",
    "ElementKind",
    "ElementNotFound",
    "NavigationPolicy",
    "NavigationRefused",
    "PageInfo",
    "PageNotFound",
    "PageSnapshot",
    "ScreenshotRef",
    "ScreenshotScope",
    "Target",
    "UrlRefused",
    "Verdict",
    "browser_available",
    "build_browser_service",
    "classify_action",
    "looks_consequential",
    "parse_url",
    "risk_for_click",
]

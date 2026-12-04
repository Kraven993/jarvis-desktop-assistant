"""The only place Playwright exists.

Everything above this file works in :mod:`.models` dataclasses. Everything below is
``playwright.async_api``. The seam is a Protocol (:class:`BrowserDriver`), so the
service and tool layers are testable without launching a browser, and there is exactly
one file to read when asking "can JARVIS run script in a page?".

**The answer is no, structurally.** There is no method here that takes code. No
``evaluate``, no ``evaluate_handle``, no ``add_init_script``, no ``expose_function``, no
``route``/``request`` for composing arbitrary HTTP, no CDP session. The Playwright
objects offer every one of those; nothing here calls them, and adding one would mean
adding a method to a protocol whose docstring says it must not exist.

One deliberate exception, and it is worth being explicit about because it is the only
JavaScript in the subsystem: :meth:`PlaywrightDriver.snapshot` runs **one fixed,
literal** script to walk the DOM and collect elements. It takes no parameters and no
caller can influence a character of it. The alternative -- dozens of round-trips through
individual locator calls -- is slower and no safer, since the same information comes
back either way. What matters is that the script is a constant in this file, not a
string any caller can reach.

**Why persistent context.** ``launch_persistent_context(user_data_dir=...)`` returns a
``BrowserContext`` whose cookies and local storage live in a directory JARVIS owns, so a
site the user logs into by hand stays logged in next time. ``launch()`` would be
ephemeral, and the alternative -- pointing at the user's real Chrome profile -- is
refused on principle: it would put JARVIS inside every session they have.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from pathlib import Path
from typing import Any, Protocol

from jarvis.browser.errors import (
    BrowserError,
    BrowserTimeout,
    BrowserUnavailable,
    ElementNotFound,
)
from jarvis.browser.models import MAX_ELEMENTS, MAX_LABEL_CHARS, MAX_URL_CHARS

log = logging.getLogger("jarvis.browser.driver")

#: Chromium only. Firefox and WebKit work too, but a second engine is a second set of
#: behaviours to test for no benefit the user asked for.
BROWSER_NAME = "chromium"

#: The DOM walk. A module-level constant, not a parameter: no caller can reach it, and
#: reading it is how you audit what the one piece of in-page script does.
#:
#: It collects interactive elements with their accessible names, in document order, and
#: nothing else. It reads; it never clicks, submits, or writes to the page. The cap is
#: applied inside the page so a pathological DOM cannot return a hundred thousand
#: entries for Python to then throw away.
_SNAPSHOT_SCRIPT = """
(maxElements) => {
  const out = [];
  const seen = new Set();
  const sel = 'a[href], button, input, select, textarea, [role="button"],' +
              '[role="link"], [role="checkbox"], [role="radio"], [role="combobox"],' +
              '[role="textbox"], [contenteditable="true"], h1, h2, h3';
  const nodes = document.querySelectorAll(sel);
  for (let i = 0; i < nodes.length; i++) {
    const el = nodes[i];
    if (out.length >= maxElements) break;
    if (seen.has(el)) continue;
    seen.add(el);
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    let kind = 'other';
    if (tag === 'a') kind = 'link';
    else if (tag === 'button' || type === 'submit' || type === 'button') kind = 'button';
    else if (tag === 'select') kind = 'combobox';
    else if (tag === 'textarea') kind = 'textbox';
    else if (tag === 'input') {
      if (type === 'checkbox') kind = 'checkbox';
      else if (type === 'radio') kind = 'radio';
      else if (type === 'hidden') continue;
      else kind = 'textbox';
    }
    else if (/^h[1-3]$/.test(tag)) kind = 'heading';
    const role = el.getAttribute('role') || '';
    if (role === 'button') kind = 'button';
    if (role === 'link') kind = 'link';
    const label = (
      el.getAttribute('aria-label') ||
      (el.labels && el.labels[0] && el.labels[0].innerText) ||
      el.getAttribute('placeholder') ||
      el.getAttribute('title') ||
      el.innerText ||
      el.getAttribute('name') ||
      el.getAttribute('value') ||
      ''
    );
    out.push({
      // Position in the *unfiltered* node list. Handles are derived from this rather
      // than from a running counter, because the form walk numbers against the same
      // unfiltered order -- a counter here would make `e8` mean the eighth *visible*
      // element to one script and the eighth element to the other, and a click would
      // land on whatever happened to be there.
      index: i,
      kind: kind,
      role: role,
      // The *real* input type, kept separate from `kind`. `kind` collapses every
      // text-ish input to 'textbox' so a caller has a small vocabulary to act on;
      // that collapse is exactly what used to hide a password field, so the raw
      // type travels alongside it and the service classifies from this.
      inputType: tag === 'input' ? (type || 'text') : '',
      name: el.getAttribute('name') || '',
      autocomplete: el.getAttribute('autocomplete') || '',
      placeholder: el.getAttribute('placeholder') || '',
      label: String(label).trim().slice(0, 200),
      href: tag === 'a' ? String(el.href || '').slice(0, 400) : '',
      value: (tag === 'input' || tag === 'textarea') && type !== 'password'
             ? String(el.value || '').slice(0, 200) : '',
      editable: (tag === 'input' || tag === 'textarea' ||
                 el.getAttribute('contenteditable') === 'true'),
      disabled: !!el.disabled,
    });
  }
  return {
    elements: out,
    total: nodes.length,
    text: (document.body ? document.body.innerText : '').slice(0, 200000),
  };
}
"""

#: The form walk. Like the element script above: a module constant, no parameters a
#: caller can influence, and it only reads.
#:
#: Two decisions worth pointing at. **Password values are never collected** -- the script
#: does not read `.value` for a password input at all, so there is no point downstream at
#: which they could leak, rather than a filter that could be removed. And elements are
#: numbered with the *same* document-order selector the element snapshot uses, so a
#: handle means the same thing to `browser_click` and to `browser_form_fill`; two
#: numbering schemes would be a way to act on a different element than the one described.
_FORMS_SCRIPT = """
(config) => {
  const maxForms = config.maxForms, maxFields = config.maxFields;
  const ORDER = 'a[href], button, input, select, textarea, [role="button"],' +
                '[role="link"], [role="checkbox"], [role="radio"], [role="combobox"],' +
                '[role="textbox"], [contenteditable="true"], h1, h2, h3';
  const ordered = Array.from(document.querySelectorAll(ORDER));
  const refOf = (el) => {
    const i = ordered.indexOf(el);
    return i === -1 ? '' : 'e' + (i + 1);
  };
  const labelOf = (el) => {
    let text = '';
    if (el.labels && el.labels.length) text = el.labels[0].innerText || '';
    if (!text) text = el.getAttribute('aria-label') || '';
    if (!text && el.getAttribute('aria-labelledby')) {
      const owner = document.getElementById(el.getAttribute('aria-labelledby'));
      if (owner) text = owner.innerText || '';
    }
    if (!text) text = el.getAttribute('placeholder') || '';
    if (!text) text = el.getAttribute('title') || '';
    if (!text) text = el.getAttribute('name') || '';
    return String(text).trim().slice(0, 200);
  };
  const kindOf = (el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === 'textarea') return 'textarea';
    if (tag === 'select') return 'select';
    if (tag !== 'input') return 'other';
    const t = (el.getAttribute('type') || 'text').toLowerCase();
    if (['password','checkbox','radio','file','hidden','number','email','url','date'].includes(t)) {
      return t;
    }
    return 'text';
  };

  const describeField = (el) => {
    const kind = kindOf(el);
    const out = {
      ref: refOf(el),
      kind: kind,
      label: labelOf(el),
      name: el.getAttribute('name') || '',
      placeholder: el.getAttribute('placeholder') || '',
      autocomplete: el.getAttribute('autocomplete') || '',
      required: !!el.required || el.getAttribute('aria-required') === 'true',
      disabled: !!el.disabled,
      readonly: !!el.readOnly,
      checked: (kind === 'checkbox' || kind === 'radio') ? !!el.checked : false,
      value: '',
      options: [],
    };
    // A password's contents are never read. Not masked, not truncated -- not read.
    if (kind !== 'password' && kind !== 'file' && kind !== 'checkbox' && kind !== 'radio') {
      out.value = String(el.value || '').slice(0, 200);
    }
    if (el.tagName.toLowerCase() === 'select') {
      out.options = Array.from(el.options).slice(0, 25).map((o) => ({
        value: String(o.value || '').slice(0, 200),
        label: String(o.label || o.text || '').trim().slice(0, 200),
        selected: !!o.selected,
      }));
    }
    return out;
  };

  const forms = [];
  const elements = Array.from(document.forms).slice(0, maxForms);
  elements.forEach((form, index) => {
    const fields = [];
    const submits = [];
    const controls = Array.from(form.elements).slice(0, maxFields * 2);
    for (const el of controls) {
      if (fields.length >= maxFields) break;
      const tag = el.tagName.toLowerCase();
      const type = (el.getAttribute('type') || '').toLowerCase();
      if (tag === 'button' || type === 'submit' || type === 'button' || type === 'image') {
        const label = (el.innerText || el.value || el.getAttribute('aria-label') || '');
        submits.push({
          ref: refOf(el),
          label: String(label).trim().slice(0, 200),
          kind: (tag === 'button' && (el.type || 'submit') !== 'submit') ? el.type : 'submit',
          disabled: !!el.disabled,
        });
        continue;
      }
      if (['input','select','textarea'].includes(tag)) fields.push(describeField(el));
    }
    forms.push({
      form_id: 'f' + (index + 1),
      name: String(form.getAttribute('name') || form.getAttribute('id') || '').slice(0, 120),
      action: String(form.action || '').slice(0, 300),
      method: String(form.method || 'get').toUpperCase(),
      fields: fields,
      submits: submits,
    });
  });
  return { forms: forms, total: document.forms.length };
}
"""

#: Characters a saved filename may keep. Everything else becomes an underscore, so a
#: page cannot name a download `../../.ssh/authorized_keys` or a Windows device.
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
     *(f"lpt{i}" for i in range(1, 10))}
)


class BrowserDriver(Protocol):
    """Read-and-interact access to a browser. Every method is bounded and typed.

    Notably absent, permanently: evaluate, add_init_script, expose_function, route,
    request, new_cdp_session, storage_state, cookies.
    """

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    @property
    def running(self) -> bool: ...
    async def new_page(self) -> str: ...
    async def pages(self) -> list[tuple[str, str, str]]: ...
    async def current_page_id(self) -> str | None: ...
    async def focus_page(self, page_id: str) -> None: ...
    async def close_page(self, page_id: str) -> None: ...
    async def goto(self, page_id: str, url: str) -> str: ...
    async def go_back(self, page_id: str) -> str: ...
    async def go_forward(self, page_id: str) -> str: ...
    async def reload(self, page_id: str) -> str: ...
    async def page_url(self, page_id: str) -> str: ...
    async def page_title(self, page_id: str) -> str: ...
    async def snapshot(self, page_id: str, max_elements: int) -> dict[str, Any]: ...
    async def click(self, page_id: str, ref: str) -> None: ...
    async def fill(self, page_id: str, ref: str, value: str) -> None: ...
    async def select(self, page_id: str, ref: str, value: str) -> None: ...
    async def press(self, page_id: str, ref: str, key: str) -> None: ...
    async def wait_for_load(self, page_id: str, timeout_ms: int) -> None: ...
    async def forms(
        self, page_id: str, max_forms: int, max_fields: int
    ) -> list[dict[str, Any]]: ...
    async def field_state(self, page_id: str, ref: str) -> dict[str, Any]: ...
    async def set_checked(self, page_id: str, ref: str, checked: bool) -> None: ...
    async def set_files(self, page_id: str, ref: str, paths: list[str]) -> None: ...
    async def screenshot(self, page_id: str, path: Path, full_page: bool) -> tuple[int, int]: ...
    async def screenshot_bytes(self, page_id: str, full_page: bool) -> bytes: ...


def playwright_available() -> bool:
    try:
        import playwright.async_api  # noqa: F401
    except ImportError:
        return False
    return True


def chromium_installed() -> bool:
    """Whether the browser *binary* is downloaded, without launching it.

    The package being importable says nothing about whether ``playwright install``
    has run, and launching a browser just to find out is far too heavy for a doctor
    check that runs on every invocation.
    """
    if not playwright_available():
        return False
    try:
        from playwright._impl._driver import compute_driver_executable  # noqa: F401
    except Exception:
        return False
    # Playwright keeps binaries under a versioned per-user directory. Its presence with
    # a chromium* subdirectory is the cheapest honest signal available.
    import os

    root = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    candidates = (
        [Path(root)]
        if root
        else [
            Path.home() / "AppData" / "Local" / "ms-playwright",
            Path.home() / ".cache" / "ms-playwright",
            Path.home() / "Library" / "Caches" / "ms-playwright",
        ]
    )
    for base in candidates:
        try:
            if base.is_dir() and any(p.name.startswith("chromium") for p in base.iterdir()):
                return True
        except OSError:
            continue
    return False


def safe_filename(suggested: str, *, fallback: str = "download") -> str:
    """Turn a page-chosen filename into one that cannot escape a directory.

    Everything structural is removed rather than escaped: the basename is taken first
    (so ``../../etc/passwd`` loses its path), then every character outside a small safe
    set becomes an underscore, then Windows device names are prefixed. The result can
    only ever be a plain file inside the directory the caller chose.
    """
    base = Path(str(suggested or "")).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._") or fallback
    stem, dot, suffix = cleaned.partition(".")
    if stem.lower() in _WINDOWS_RESERVED:
        # CON.txt opens the console device on Windows, not a file.
        stem = f"_{stem}"
    cleaned = f"{stem}{dot}{suffix}"
    return cleaned[:120] or fallback


class PlaywrightDriver:
    """The real driver. Owns the Playwright process and the persistent context."""

    def __init__(
        self,
        *,
        profile_dir: Path,
        downloads_dir: Path,
        headless: bool = True,
        navigation_timeout_ms: int = 20_000,
        operation_timeout_ms: int = 10_000,
        viewport: tuple[int, int] = (1280, 800),
    ) -> None:
        self._profile_dir = profile_dir
        self._downloads_dir = downloads_dir
        self._headless = headless
        self._nav_timeout = navigation_timeout_ms
        self._op_timeout = operation_timeout_ms
        self._viewport = viewport

        self._playwright: Any = None
        self._context: Any = None
        self._pages: dict[str, Any] = {}
        self._current: str | None = None
        self._counter = 0
        self._snapshots: dict[str, list[dict[str, Any]]] = {}
        self._indices: dict[str, dict[str, int]] = {}
        self._lock = asyncio.Lock()
        #: Downloads Playwright reported. Held so the service can save them under its
        #: own policy; the page never picks a destination.
        self.pending_downloads: list[Any] = []

    @property
    def running(self) -> bool:
        return self._context is not None

    # --- lifecycle --------------------------------------------------------

    async def start(self) -> None:
        """Launch the browser. Idempotent, and safe against a half-built state.

        Every failure path tears down what was already built. A Playwright process left
        running because launch raised half-way is exactly the orphan this phase must
        not produce.
        """
        async with self._lock:
            if self._context is not None:
                return
            try:
                from playwright.async_api import async_playwright
            except ImportError as exc:
                raise BrowserUnavailable(
                    "Playwright is not installed.",
                    remediation='Install it with: pip install -e ".[browser]"',
                ) from exc

            self._profile_dir.mkdir(parents=True, exist_ok=True)
            self._downloads_dir.mkdir(parents=True, exist_ok=True)
            try:
                self._playwright = await async_playwright().start()
                self._context = await self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self._profile_dir),
                    headless=self._headless,
                    accept_downloads=True,
                    downloads_path=str(self._downloads_dir),
                    viewport={"width": self._viewport[0], "height": self._viewport[1]},
                    args=[
                        # No first-run bubbles or default-browser nagging in an
                        # automated profile.
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--disable-background-networking",
                    ],
                )
            except Exception as exc:
                await self._teardown()
                message = str(exc)
                lowered = message.lower()
                if "executable doesn't exist" in lowered or "playwright install" in lowered:
                    raise BrowserUnavailable(
                        "the Chromium browser binary is not installed.",
                        remediation="Download it with: python -m playwright install chromium",
                    ) from None
                if "spawn unknown" in lowered and not self._headless:
                    # Windows refuses to start a *windowed* Chromium from a process with
                    # no interactive desktop -- a service, a scheduled task, an SSH
                    # session, or an automation harness. Headless has no window to
                    # create and works there, so the failure has an answer rather than
                    # being a mystery about a binary that is demonstrably present.
                    raise BrowserError(
                        "the browser could not open a window in this session.",
                        remediation=(
                            "This happens when JARVIS is running without an interactive "
                            "desktop (a service, a scheduled task, or a remote shell). "
                            "Run it from your own desktop session, or use headless mode: "
                            "JARVIS_BROWSER__HEADLESS=true"
                        ),
                    ) from None
                raise BrowserError(f"the browser could not start: {message[:300]}") from None

            self._context.set_default_timeout(self._op_timeout)
            self._context.set_default_navigation_timeout(self._nav_timeout)
            self._context.on("page", self._on_new_page)
            for page in self._context.pages:
                self._register(page)
            if not self._pages:
                self._register(await self._context.new_page())

    async def stop(self) -> None:
        """Close everything, in order, and never raise.

        Shutdown that can fail is shutdown that leaks a process. Each step is guarded
        separately so a wedged context cannot stop the Playwright process being killed.
        """
        async with self._lock:
            await self._teardown()

    async def _teardown(self) -> None:
        for label, closer in (
            ("context", getattr(self._context, "close", None)),
            ("playwright", getattr(self._playwright, "stop", None)),
        ):
            if closer is None:
                continue
            try:
                await closer()
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("browser %s did not close cleanly: %s", label, exc)
        self._context = None
        self._playwright = None
        self._pages.clear()
        self._snapshots.clear()
        self._indices.clear()
        self._current = None
        self.pending_downloads.clear()

    def _on_new_page(self, page: Any) -> None:
        """A page opened itself -- a popup, a target=_blank link, a window.open.

        Registered so it is *visible* rather than orphaned. It gets no special standing:
        the service applies the same navigation policy to its URL as to anything else,
        which is what stops a popup being a way around the policy.
        """
        page_id = self._register(page)
        log.info("browser opened a new page %s", page_id)

    def _register(self, page: Any) -> str:
        self._counter += 1
        page_id = f"p{self._counter}"
        self._pages[page_id] = page
        # A plain function, not `self.pending_downloads.append`: Playwright tags every
        # handler with an attribute, and a builtin method will not accept one.
        page.on("download", lambda download: self.pending_downloads.append(download))
        # A page dialog blocks everything until answered. Dismiss by default: JARVIS
        # does not accept confirmations on the user's behalf, and a blocked browser is
        # a hung tool call.
        page.on("dialog", lambda dialog: asyncio.create_task(_dismiss(dialog)))
        page.on("close", lambda _=None, pid=page_id: self._forget(pid))
        if self._current is None:
            self._current = page_id
        return page_id

    def _forget_refs(self, page_id: str) -> None:
        """Drop a page's handles. Called on every navigation and interaction.

        A ref that outlives the page it was issued for would point at whatever now sits
        at that index -- which is precisely the wrong element.
        """
        self._snapshots.pop(page_id, None)
        self._indices.pop(page_id, None)

    def _forget(self, page_id: str) -> None:
        self._pages.pop(page_id, None)
        self._forget_refs(page_id)
        if self._current == page_id:
            self._current = next(iter(self._pages), None)

    # --- pages ------------------------------------------------------------

    def _page(self, page_id: str) -> Any:
        page = self._pages.get(page_id)
        if page is None:
            from jarvis.browser.errors import PageNotFound

            raise PageNotFound(f"there is no open page {page_id!r}.")
        return page

    async def new_page(self) -> str:
        await self.start()
        assert self._context is not None
        page = await self._context.new_page()
        # `page` event already registered it; find the id it was given.
        for page_id, known in self._pages.items():
            if known is page:
                self._current = page_id
                return page_id
        return self._register(page)  # pragma: no cover - defensive

    async def pages(self) -> list[tuple[str, str, str]]:
        out = []
        for page_id, page in list(self._pages.items()):
            try:
                out.append((page_id, page.url, await page.title()))
            except Exception:  # pragma: no cover - a page can close mid-iteration
                continue
        return out

    async def current_page_id(self) -> str | None:
        return self._current

    async def focus_page(self, page_id: str) -> None:
        self._page(page_id)
        self._current = page_id

    async def close_page(self, page_id: str) -> None:
        page = self._page(page_id)
        try:
            await page.close()
        except Exception as exc:  # pragma: no cover
            log.warning("page %s did not close cleanly: %s", page_id, exc)
        self._forget(page_id)

    # --- navigation -------------------------------------------------------

    async def goto(self, page_id: str, url: str) -> str:
        page = self._page(page_id)
        await self._navigate(lambda: page.goto(url, wait_until="domcontentloaded"), "navigate")
        self._forget_refs(page_id)
        return str(page.url)

    async def go_back(self, page_id: str) -> str:
        page = self._page(page_id)
        await self._navigate(lambda: page.go_back(wait_until="domcontentloaded"), "go back")
        self._forget_refs(page_id)
        return str(page.url)

    async def go_forward(self, page_id: str) -> str:
        page = self._page(page_id)
        await self._navigate(lambda: page.go_forward(wait_until="domcontentloaded"), "go forward")
        self._forget_refs(page_id)
        return str(page.url)

    async def reload(self, page_id: str) -> str:
        page = self._page(page_id)
        await self._navigate(lambda: page.reload(wait_until="domcontentloaded"), "reload")
        self._forget_refs(page_id)
        return str(page.url)

    async def _navigate(self, action: Any, what: str) -> None:
        try:
            await action()
        except Exception as exc:
            if _is_timeout(exc):
                raise BrowserTimeout(
                    f"the page did not finish loading in time ({what})."
                ) from None
            raise BrowserError(f"could not {what}: {_short(exc)}") from None

    async def page_url(self, page_id: str) -> str:
        return str(self._page(page_id).url)

    async def page_title(self, page_id: str) -> str:
        try:
            return str(await self._page(page_id).title())
        except Exception:
            return ""

    # --- inspection -------------------------------------------------------

    async def snapshot(self, page_id: str, max_elements: int = MAX_ELEMENTS) -> dict[str, Any]:
        """Walk the DOM once and return elements plus text.

        The result is cached per page so that a click referring to ``e12`` resolves
        against the same list the caller was shown. The cache is dropped on every
        navigation, because a ref from the previous page pointing at whatever is now
        twelfth would be exactly the wrong kind of stale.
        """
        page = self._page(page_id)
        try:
            raw = await page.evaluate(_SNAPSHOT_SCRIPT, max_elements)
        except Exception as exc:
            if _is_timeout(exc):
                raise BrowserTimeout("the page did not respond in time.") from None
            raise BrowserError(f"could not read the page: {_short(exc)}") from None

        elements = raw.get("elements") or []
        self._snapshots[page_id] = elements
        # ref -> position in the unfiltered document order, which is what `nth` needs.
        self._indices[page_id] = {
            f"e{int(item['index']) + 1}": int(item["index"])
            for item in elements
            if isinstance(item, dict) and isinstance(item.get("index"), int)
        }
        return {
            "elements": elements,
            "total": int(raw.get("total") or len(elements)),
            "text": str(raw.get("text") or ""),
            "frames": len(page.frames),
        }

    def _locator(self, page_id: str, ref: str) -> Any:
        """Resolve a JARVIS ref back to a Playwright locator.

        Refs are positional into the cached snapshot, which is why the cache is
        invalidated on navigation. A ref the snapshot never issued is refused rather
        than guessed at -- that is what stops a model inventing a handle to something it
        was not shown.
        """
        indices = self._indices.get(page_id)
        if not indices:
            raise ElementNotFound(
                "the page has not been inspected yet -- inspect it before acting on it."
            )
        if not (ref.startswith("e") and ref[1:].isdigit()):
            raise ElementNotFound(f"{ref!r} is not an element reference.")

        # A ref names a position in the unfiltered document order. The map is the
        # authority: a ref the last inspection did not issue is refused rather than
        # resolved to whatever sits at that index, which is what stops a stale or
        # invented handle acting on the wrong control.
        if ref not in indices:
            known = len(indices)
            raise ElementNotFound(
                f"there is no element {ref} on this page (it offered {known}). "
                "Inspect the page again."
            )
        page = self._page(page_id)
        return page.locator(_SNAPSHOT_SELECTOR).nth(indices[ref])

    # --- interaction ------------------------------------------------------

    async def click(self, page_id: str, ref: str) -> None:
        await self._act(self._locator(page_id, ref).click(), "click that")
        self._forget_refs(page_id)

    async def fill(self, page_id: str, ref: str, value: str) -> None:
        await self._act(self._locator(page_id, ref).fill(value), "type into that")

    async def select(self, page_id: str, ref: str, value: str) -> None:
        await self._act(self._locator(page_id, ref).select_option(value), "choose that option")

    async def press(self, page_id: str, ref: str, key: str) -> None:
        await self._act(self._locator(page_id, ref).press(key), "press that key")
        self._forget_refs(page_id)

    async def _act(self, coro: Any, what: str) -> None:
        try:
            await coro
        except Exception as exc:
            if _is_timeout(exc):
                raise ElementNotFound(
                    f"could not {what}: the element was not there, or was covered by "
                    "something else."
                ) from None
            raise BrowserError(f"could not {what}: {_short(exc)}") from None

    async def wait_for_load(self, page_id: str, timeout_ms: int) -> None:
        page = self._page(page_id)
        try:
            await page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except Exception as exc:
            if _is_timeout(exc):
                raise BrowserTimeout("the page was still busy when the wait ran out.") from None
            raise BrowserError(f"could not wait: {_short(exc)}") from None

    # --- forms ------------------------------------------------------------

    async def forms(
        self, page_id: str, max_forms: int = 8, max_fields: int = 40
    ) -> list[dict[str, Any]]:
        """Every form on the page, bounded, with passwords' contents never collected."""
        page = self._page(page_id)
        try:
            raw = await page.evaluate(
                _FORMS_SCRIPT, {"maxForms": max_forms, "maxFields": max_fields}
            )
        except Exception as exc:
            if _is_timeout(exc):
                raise BrowserTimeout("the page did not respond in time.") from None
            raise BrowserError(f"could not read the forms: {_short(exc)}") from None
        forms = raw.get("forms") if isinstance(raw, dict) else None
        # The element snapshot is refreshed alongside, because form handles index into
        # the same document order. Reading forms without it would issue handles that
        # `click` and `fill` could not resolve.
        await self.snapshot(page_id, MAX_ELEMENTS)
        return list(forms) if isinstance(forms, list) else []

    async def field_state(self, page_id: str, ref: str) -> dict[str, Any]:
        """What one field actually holds now. The basis of deterministic verification.

        Read through the locator rather than the walk script, so verification asks the
        browser directly rather than re-reading a description that could have been built
        from the same stale snapshot it is meant to be checking.
        """
        locator = self._locator(page_id, ref)
        state: dict[str, Any] = {"ref": ref}
        try:
            state["value"] = await locator.input_value(timeout=self._op_timeout)
        except Exception:
            state["value"] = None
        try:
            state["checked"] = await locator.is_checked(timeout=self._op_timeout)
        except Exception:
            state["checked"] = None
        try:
            state["visible"] = await locator.is_visible()
            state["enabled"] = await locator.is_enabled()
        except Exception:
            state["visible"] = None
            state["enabled"] = None
        return state

    async def set_checked(self, page_id: str, ref: str, checked: bool) -> None:
        locator = self._locator(page_id, ref)
        await self._act(
            locator.check() if checked else locator.uncheck(),
            "tick that box" if checked else "untick that box",
        )

    async def set_files(self, page_id: str, ref: str, paths: list[str]) -> None:
        """Attach files to a file input.

        The paths are decided entirely above this layer -- the page never supplies one,
        and there is no file-chooser handler here that could let it. Playwright's
        `set_input_files` puts the files on the element without a dialog, so a site
        cannot present a picker and read wherever it is pointed.
        """
        locator = self._locator(page_id, ref)
        await self._act(locator.set_input_files(paths), "attach that file")

    # --- capture ----------------------------------------------------------

    async def screenshot_bytes(self, page_id: str, full_page: bool = False) -> bytes:
        """A screenshot as bytes, never touching the filesystem.

        The path taken for visual verification. Playwright returns the PNG directly when
        no path is given, so an image used once for a single observation leaves nothing
        behind -- which matters because it is a picture of whatever was on the user's
        screen at the time.
        """
        page = self._page(page_id)
        try:
            return bytes(await page.screenshot(full_page=full_page))
        except Exception as exc:
            if _is_timeout(exc):
                raise BrowserTimeout("the screenshot timed out.") from None
            raise BrowserError(f"could not take a screenshot: {_short(exc)}") from None

    async def screenshot(
        self, page_id: str, path: Path, full_page: bool = False
    ) -> tuple[int, int]:
        page = self._page(page_id)
        try:
            await page.screenshot(path=str(path), full_page=full_page)
            size = page.viewport_size or {"width": 0, "height": 0}
        except Exception as exc:
            if _is_timeout(exc):
                raise BrowserTimeout("the screenshot timed out.") from None
            raise BrowserError(f"could not take a screenshot: {_short(exc)}") from None
        return int(size.get("width", 0)), int(size.get("height", 0))


#: Kept beside the script so the two cannot drift: `_locator` indexes into the same
#: document order this selector produces.
_SNAPSHOT_SELECTOR = (
    'a[href], button, input, select, textarea, [role="button"], [role="link"], '
    '[role="checkbox"], [role="radio"], [role="combobox"], [role="textbox"], '
    '[contenteditable="true"], h1, h2, h3'
)


async def _dismiss(dialog: Any) -> None:
    """Dismiss a page dialog.

    JARVIS does not answer alerts, confirms or prompts on the user's behalf -- an
    automated "OK" is a decision nobody made. Dismissing also unblocks the page, which
    an unanswered dialog would otherwise freeze for the whole operation.
    """
    with contextlib.suppress(Exception):
        await dialog.dismiss()


def _is_timeout(exc: Exception) -> bool:
    return "timeout" in type(exc).__name__.lower() or "Timeout" in str(exc)[:200]


def _short(exc: Exception) -> str:
    """One line of an exception, without a Playwright stack or a page's own text."""
    return " ".join(str(exc).split())[:200]


def clip_url(url: str) -> str:
    from jarvis.browser.models import clip

    return clip(url, MAX_URL_CHARS)


def clip_label(label: str) -> str:
    from jarvis.browser.models import clip

    return clip(label, MAX_LABEL_CHARS)

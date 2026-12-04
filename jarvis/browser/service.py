"""The browser, as domain operations rather than Playwright calls.

This is where the policy is *applied*. The driver can navigate anywhere; the service is
what decides whether it may, checks again where it landed, bounds what comes back, and
puts downloads and screenshots somewhere the page did not choose.

Three properties worth stating, because each is a decision rather than an accident:

**Lazy start, deterministic stop.** No browser launches until an operation needs one, so
JARVIS starting up does not put a Chromium on the machine. :meth:`BrowserService.close`
is idempotent and never raises, and the application's own ``close()`` calls it -- a
browser that outlives the process that launched it is the failure this phase is most
likely to produce and least likely to notice.

**Every navigation is checked twice.** Once against the URL asked for, and once against
``page.url`` after the dust settles. The second check is the one that catches
``https://harmless.example`` answering ``302 -> file:///etc/passwd``, and when it fails
the service navigates *away* rather than leaving the browser parked on a forbidden page
for the next call to read.

**Everything returned is bounded and untrusted.** Page text and element lists are
truncated at the boundary, and the truncation is reported. What comes back is data about
a page written by a stranger; it says so, and nothing in this module acts on its content.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from jarvis.browser.driver import (
    BrowserDriver,
    PlaywrightDriver,
    chromium_installed,
    playwright_available,
    safe_filename,
)
from jarvis.browser.errors import (
    BrowserDisabled,
    BrowserError,
    DownloadRefused,
    NavigationRefused,
    PageNotFound,
)
from jarvis.browser.forms import FieldKind, Sensitivity, classify_sensitivity
from jarvis.browser.models import (
    BrowserStatus,
    DownloadRef,
    Element,
    ElementKind,
    PageInfo,
    PageSnapshot,
    ScreenshotRef,
    ScreenshotScope,
    clip,
)
from jarvis.browser.policy import NavigationPolicy, looks_consequential
from jarvis.browser.urls import Target, UrlRefused, parse_url
from jarvis.config.settings import Settings

log = logging.getLogger("jarvis.browser.service")

#: A blank page is where the browser sits when it has nothing to show, and where it is
#: sent when a navigation lands somewhere forbidden.
BLANK = "about:blank"


class BrowserService:
    """Controlled browser automation. The only thing tools talk to.

    ``driver`` is injected so the whole class can be exercised without launching a
    browser: the tests drive it over a fake.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        driver: BrowserDriver | None = None,
        policy: NavigationPolicy | None = None,
    ) -> None:
        self._settings = settings
        cfg = settings.browser
        self._cfg = cfg
        self._driver = driver
        self._owns_driver = driver is None
        self._policy = policy or NavigationPolicy(
            allowed_origins=tuple(cfg.allowed_origins),
            blocked_hosts=tuple(cfg.blocked_hosts),
            allow_insecure_http=cfg.allow_insecure_http,
            allow_private_network=cfg.allow_private_network,
            allow_loopback=cfg.allow_loopback,
        )
        self._download_count = 0
        self._screenshot_count = 0
        self._start_lock = asyncio.Lock()
        #: The labels of the elements most recently *shown* to a caller, by handle.
        #: Click risk is judged against these rather than against anything in the call's
        #: arguments -- the model supplies the handle, JARVIS supplies what that handle
        #: was described as, so a model cannot relabel a button to get a cheaper price.
        self._labels: dict[str, str] = {}
        #: What sort of secret, if any, each shown handle asks for, from the page's own
        #: attributes at inspection time (F-3). Read by `_refuse_if_sensitive` before any
        #: write. Cleared with the labels whenever the page changes, so a handle from a
        #: previous page can never carry a stale "ordinary" verdict onto a new one.
        self._sensitivity: dict[str, Sensitivity] = {}
        self._workflow: Any = None
        #: A `VisionService`, attached by the tool layer when one is configured.
        #: Optional by design: everything here works without it, and verification
        #: that cannot see simply reports itself as inconclusive.
        self._vision: Any = None

    # --- configuration ----------------------------------------------------

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.enabled)

    @property
    def policy(self) -> NavigationPolicy:
        return self._policy

    @property
    def settings(self) -> Settings:
        """The configuration this service was built with. Read by the workflow layer."""
        return self._settings

    @property
    def vision(self) -> Any:
        """The visual-observation service, or ``None``. Read by the workflow layer."""
        return self._vision

    @vision.setter
    def vision(self, service: Any) -> None:
        self._vision = service

    @property
    def workflow(self) -> Any:
        """The form/proposal workflow over this browser.

        Built lazily and held here rather than on the tools, so every tool in a turn
        sees the same pending proposal -- an approval prepared by one call and executed
        by another has to be the same object, or the binding means nothing.
        """
        if self._workflow is None:
            from jarvis.browser.workflow import BrowserWorkflow

            self._workflow = BrowserWorkflow(self)
        return self._workflow

    async def current_page_id(self) -> str:
        """The focused page, starting the browser if necessary."""
        driver = await self.ensure_started()
        return await self._current(driver)

    def label_for(self, ref: str) -> str:
        """What the element behind a handle was last described as. Empty if unknown."""
        return self._labels.get(ref, "")

    @property
    def profile_dir(self) -> Path:
        return self._settings.paths.browser_profile_dir

    @property
    def downloads_dir(self) -> Path:
        return self._settings.paths.browser_downloads_dir

    @property
    def screenshots_dir(self) -> Path:
        return self._settings.paths.browser_screenshots_dir

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise BrowserDisabled(
                "the browser is switched off in settings.",
                remediation="Set JARVIS_BROWSER__ENABLED=true to use it.",
            )

    # --- lifecycle --------------------------------------------------------

    async def ensure_started(self) -> BrowserDriver:
        """Start the browser if it is not running. The only place a browser launches."""
        self._require_enabled()
        async with self._start_lock:
            if self._driver is None:
                self._driver = PlaywrightDriver(
                    profile_dir=self.profile_dir,
                    downloads_dir=self.downloads_dir,
                    headless=self._cfg.headless,
                    navigation_timeout_ms=int(self._cfg.navigation_timeout_s * 1000),
                    operation_timeout_ms=int(self._cfg.operation_timeout_s * 1000),
                )
            if not self._driver.running:
                await self._driver.start()
            return self._driver

    async def close(self) -> None:
        """Shut the browser down. Idempotent, and never raises.

        Called from :meth:`jarvis.app.Application.close`, so quitting JARVIS does not
        leave a Chromium behind. Approvals are dropped with it: a new session should not
        inherit the origins a previous one was talked into visiting.
        """
        driver = self._driver
        self._policy.forget()
        # A pending approval must not outlive the browser it was approved against: the
        # page it was bound to is gone, so the approval describes nothing.
        if self._workflow is not None:
            self._workflow.cancel("the browser was closed")
        if driver is None:
            return
        try:
            await driver.stop()
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("browser did not stop cleanly: %s", exc)

    @property
    def running(self) -> bool:
        return self._driver is not None and self._driver.running

    async def status(self) -> BrowserStatus:
        """Safe to print. Never launches a browser to answer."""
        pages: list[tuple[str, str, str]] = []
        current = ""
        if self.running and self._driver is not None:
            try:
                pages = await self._driver.pages()
                page_id = await self._driver.current_page_id()
                current = next((u for pid, u, _ in pages if pid == page_id), "")
            except Exception:  # pragma: no cover
                pass
        return BrowserStatus(
            enabled=self.enabled,
            installed=playwright_available() and chromium_installed(),
            running=self.running,
            headless=bool(self._cfg.headless),
            page_count=len(pages),
            current_url=clip(current, 300),
            approved_origins=self._policy.approved_origins(),
            profile_dir=str(self.profile_dir),
            detail=(
                "" if playwright_available() else "Playwright is not installed."
            ),
        )

    # --- navigation -------------------------------------------------------

    def evaluate(self, url: str) -> Any:
        """What the policy thinks of a URL. No side effects -- this is the dry run."""
        return self._policy.evaluate(url)

    async def navigate(self, url: str, *, page_id: str | None = None) -> PageInfo:
        """Go somewhere, with the policy applied before and after."""
        self._require_enabled()
        decision = self._policy.evaluate(url)
        if not decision.allowed:
            raise NavigationRefused(decision.reason)
        assert decision.target is not None

        driver = await self.ensure_started()
        target_page = page_id or await driver.current_page_id() or await driver.new_page()
        landed = await driver.goto(target_page, decision.target.url)
        return await self._settle(driver, target_page, landed)

    async def go_back(self, page_id: str | None = None) -> PageInfo:
        return await self._history(lambda d, p: d.go_back(p), page_id)

    async def go_forward(self, page_id: str | None = None) -> PageInfo:
        return await self._history(lambda d, p: d.go_forward(p), page_id)

    async def reload(self, page_id: str | None = None) -> PageInfo:
        return await self._history(lambda d, p: d.reload(p), page_id)

    async def _history(self, action: Any, page_id: str | None) -> PageInfo:
        self._require_enabled()
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)
        landed = await action(driver, target_page)
        return await self._settle(driver, target_page, landed)

    async def _settle(self, driver: BrowserDriver, page_id: str, landed: str) -> PageInfo:
        """Check where a navigation actually ended, and leave if it is forbidden.

        A redirect chain is only visible here. If the destination fails the policy the
        browser is *moved off it* -- reporting the refusal while leaving the page loaded
        would mean the next inspect call reads a page the policy just refused.
        """
        landing = self._policy.evaluate_landing(landed)
        if not landing.allowed:
            try:
                await driver.goto(page_id, BLANK)
            except Exception:  # pragma: no cover - best effort
                log.warning("could not leave a forbidden destination")
            raise NavigationRefused(
                f"that address redirected somewhere JARVIS will not go: {landing.reason}"
            )
        if landing.target is not None:
            self._policy.approve(landing.target)
        # The page changed, so every handle and every label from the old one is stale.
        # Keeping them would let a click be priced against a button that is gone -- or,
        # worse, a fill be cleared against a field that is.
        self._labels.clear()
        self._sensitivity.clear()
        if self._workflow is not None and self._workflow.proposal is not None:
            pending = self._workflow.proposal
            if pending.state.is_live and pending.url.split("?")[0] != landed.split("?")[0]:
                pending.invalidate("the browser navigated away from the proposed page")
        title = await driver.page_title(page_id)
        return PageInfo(
            page_id=page_id, url=clip(landed, 300), title=clip(title, 200), is_current=True
        )

    async def _current(self, driver: BrowserDriver) -> str:
        page_id = await driver.current_page_id()
        if page_id is None:
            raise PageNotFound("no page is open. Open one first.")
        return page_id

    # --- pages ------------------------------------------------------------

    async def open_browser(self) -> BrowserStatus:
        """Start the browser without navigating anywhere."""
        await self.ensure_started()
        return await self.status()

    async def list_pages(self) -> list[PageInfo]:
        self._require_enabled()
        driver = await self.ensure_started()
        current = await driver.current_page_id()
        return [
            PageInfo(page_id=pid, url=clip(url, 300), title=clip(title, 200),
                     is_current=pid == current)
            for pid, url, title in await driver.pages()
        ]

    async def close_page(self, page_id: str) -> None:
        self._require_enabled()
        driver = await self.ensure_started()
        await driver.close_page(page_id)

    # --- inspection -------------------------------------------------------

    async def inspect(
        self, page_id: str | None = None, *, max_elements: int | None = None
    ) -> PageSnapshot:
        """A bounded view of a page: its text, its interactive elements, and what was cut.

        The element list is what a later click refers to, by handle. Handing back a
        handle rather than asking the model to compose a CSS selector is what keeps it
        from reaching something the inspection never described.
        """
        self._require_enabled()
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)

        cap = min(max_elements or self._cfg.max_elements, self._cfg.max_elements)
        raw = await driver.snapshot(target_page, cap)

        full_text = str(raw.get("text") or "")
        limit = self._cfg.max_page_chars
        text = clip(full_text, limit)
        elements: list[Element] = []
        for position, item in enumerate(raw.get("elements") or [], start=1):
            if not isinstance(item, dict):
                continue
            label = clip(item.get("label"), 120)
            # The handle comes from the element's position in the *unfiltered* document
            # order, which the driver reports as `index`. Numbering by loop position
            # instead would give the same element two different names depending on
            # whether it was reached through the element walk or the form walk.
            raw_index = item.get("index")
            number = int(raw_index) + 1 if isinstance(raw_index, int) else position
            elements.append(
                Element(
                    ref=f"e{number}",
                    kind=_kind(item.get("kind")),
                    label=label,
                    role=clip(item.get("role"), 40),
                    href=clip(item.get("href"), 300),
                    value=clip(item.get("value"), 120),
                    editable=bool(item.get("editable")),
                    disabled=bool(item.get("disabled")),
                    consequential=looks_consequential(label),
                    sensitivity=_sensitivity_of(item, label),
                )
            )

        self._labels = {element.ref: element.label for element in elements}
        # Recorded at the moment the handle is minted, from the page's own attributes,
        # and read back by `fill`/`select` (F-3). Keying off the inspection is what makes
        # "we could not classify this" and "there is no such handle" the same state: a
        # ref that was never inspected cannot be acted on at all, so there is no way to
        # reach a write with an unclassified field.
        self._sensitivity = {element.ref: element.sensitivity for element in elements}
        return PageSnapshot(
            page_id=target_page,
            url=clip(await driver.page_url(target_page), 300),
            title=clip(await driver.page_title(target_page), 200),
            text=text,
            elements=tuple(elements),
            text_truncated=len(" ".join(full_text.split())) > limit,
            elements_truncated=int(raw.get("total") or 0) > len(elements),
            total_elements=int(raw.get("total") or len(elements)),
            frame_count=int(raw.get("frames") or 1),
        )

    # --- interaction ------------------------------------------------------

    async def click(self, ref: str, *, page_id: str | None = None) -> PageInfo:
        """Click an element by handle, then re-check where that left us.

        A click is a navigation in disguise more often than not, so the landing check
        runs afterwards exactly as it does for an explicit navigate -- otherwise a link
        would be the way around the policy.
        """
        self._require_enabled()
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)
        await driver.click(target_page, ref)
        return await self._after_interaction(driver, target_page)

    def _refuse_if_sensitive(self, ref: str) -> None:
        """Stop a write to a field that asks for a secret. Raises, never returns a flag.

        The rule is the architecture's existing one, not a new one: `forms.py` has always
        held that a credential, payment or second-factor field is *never* filled by
        JARVIS, and `FormField.refuse_reason` has always been the single place that
        answer lives. What the Phase 8 audit found (F-3) was that the raw `browser_fill`
        and `browser_select` tools reached the DOM without passing through any of it --
        their only protection was a sentence in the tool description telling the model
        not to, which is precisely the "prompt as a security boundary" pattern this
        project rules out.

        A refusal, not a confirmation. Escalating to CONFIRM would be the wrong shape:
        it would mean there exists an answer the user could give that results in JARVIS
        typing their password, and there is not one. The remedy offered is the real one
        -- type it yourself in the browser window.

        The refusal text names the field, never the value. Callers pass a value that may
        be a secret and it does not appear here, in the exception, or in any log line.
        """
        sensitivity = self._sensitivity.get(ref, Sensitivity.ORDINARY)
        if not sensitivity.is_sensitive:
            return
        label = self._labels.get(ref) or ref
        raise BrowserError(
            f"'{label}' asks for {sensitivity.describe()}. JARVIS does not enter these "
            "-- type it yourself in the browser window."
        )

    async def fill(self, ref: str, value: str, *, page_id: str | None = None) -> PageInfo:
        self._require_enabled()
        self._refuse_if_sensitive(ref)
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)
        await driver.fill(target_page, ref, value)
        return await self._page_info(driver, target_page)

    async def select(self, ref: str, value: str, *, page_id: str | None = None) -> PageInfo:
        self._require_enabled()
        self._refuse_if_sensitive(ref)
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)
        await driver.select(target_page, ref, value)
        return await self._page_info(driver, target_page)

    async def press(self, ref: str, key: str, *, page_id: str | None = None) -> PageInfo:
        self._require_enabled()
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)
        await driver.press(target_page, ref, key)
        return await self._after_interaction(driver, target_page)

    async def wait(self, *, page_id: str | None = None, seconds: float | None = None) -> PageInfo:
        self._require_enabled()
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)
        budget = min(seconds or self._cfg.operation_timeout_s, self._cfg.operation_timeout_s)
        await driver.wait_for_load(target_page, int(budget * 1000))
        return await self._page_info(driver, target_page)

    async def _after_interaction(self, driver: BrowserDriver, page_id: str) -> PageInfo:
        """Re-apply the landing check after something that might have navigated."""
        try:
            landed = await driver.page_url(page_id)
        except PageNotFound:
            # The click closed its own tab. Not an error; report what is left.
            remaining = await driver.current_page_id()
            if remaining is None:
                raise
            return await self._page_info(driver, remaining)
        return await self._settle(driver, page_id, landed)

    async def _page_info(self, driver: BrowserDriver, page_id: str) -> PageInfo:
        return PageInfo(
            page_id=page_id,
            url=clip(await driver.page_url(page_id), 300),
            title=clip(await driver.page_title(page_id), 200),
            is_current=True,
        )

    # --- capture ----------------------------------------------------------

    async def capture_bytes(
        self, *, page_id: str | None = None, full_page: bool = False
    ) -> bytes:
        """Capture the page to memory, for something that will look at it once.

        The same capture as :meth:`screenshot` without the file. Visual verification
        needs the pixels, not an artefact: a screenshot is a picture of whatever was on
        the user's screen -- a message, an address, a code they had just been sent -- and
        keeping one on disk to answer a question that is over in a second is a cost with
        no matching benefit. The size ceiling still applies, since the reason for it (a
        very large image is expensive and slow, whoever is reading it) has nothing to do
        with storage.
        """
        self._require_enabled()
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)
        data = await driver.screenshot_bytes(target_page, full_page)
        if len(data) > self._cfg.max_screenshot_bytes:
            raise BrowserError(
                f"the screenshot was {len(data) // 1024} KB, over the "
                f"{self._cfg.max_screenshot_bytes // 1024} KB limit, and was discarded."
            )
        return data

    async def screenshot(
        self, *, page_id: str | None = None, full_page: bool = False
    ) -> ScreenshotRef:
        """Capture the page into JARVIS's own directory.

        The caller does not choose a path and the page certainly does not: the filename
        is generated, the directory is fixed, and what comes back is a handle. A
        screenshot tool that accepted a destination would be a filesystem write
        primitive wearing a camera.
        """
        self._require_enabled()
        driver = await self.ensure_started()
        target_page = page_id or await self._current(driver)

        self._screenshot_count += 1
        directory = self.screenshots_dir
        directory.mkdir(parents=True, exist_ok=True)
        from datetime import UTC, datetime

        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}-{self._screenshot_count:03d}.png"
        path = directory / name

        width, height = await driver.screenshot(target_page, path, full_page)
        size = path.stat().st_size if path.exists() else 0
        if size > self._cfg.max_screenshot_bytes:
            path.unlink(missing_ok=True)
            raise BrowserError(
                f"the screenshot was {size // 1024} KB, over the "
                f"{self._cfg.max_screenshot_bytes // 1024} KB limit, and was discarded."
            )
        return ScreenshotRef(
            name=name,
            path=str(path),
            width=width,
            height=height,
            scope=ScreenshotScope.FULL_PAGE if full_page else ScreenshotScope.VIEWPORT,
            size_bytes=size,
        )

    async def collect_download(self, download: Any) -> DownloadRef:
        """Save a download the page started, under JARVIS's rules.

        Everything about the destination is decided here: the directory is fixed, the
        name is sanitised (a page suggesting ``../../.ssh/authorized_keys`` gets a plain
        file), the count is capped, and the size is checked *after* saving because
        Playwright does not report a size before then -- an oversized file is deleted
        rather than kept.
        """
        self._require_enabled()
        if self._download_count >= self._cfg.max_downloads:
            raise DownloadRefused(
                f"the download limit for this session ({self._cfg.max_downloads}) has "
                "been reached."
            )

        suggested = str(getattr(download, "suggested_filename", "") or "download")
        name = safe_filename(suggested)
        directory = self.downloads_dir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        counter = 1
        while path.exists():
            path = directory / f"{path.stem}-{counter}{path.suffix}"
            counter += 1

        try:
            await download.save_as(str(path))
        except Exception as exc:
            raise BrowserError(f"the download did not complete: {exc}") from None

        size = path.stat().st_size if path.exists() else 0
        if size > self._cfg.max_download_bytes:
            path.unlink(missing_ok=True)
            raise DownloadRefused(
                f"that file is {size // 1_048_576} MB, over the "
                f"{self._cfg.max_download_bytes // 1_048_576} MB limit. It was deleted."
            )

        self._download_count += 1
        # Deliberately not opened, not executed, and not handed to the filesystem tools:
        # a download is a file that arrived, not a thing to run.
        return DownloadRef(
            name=path.name,
            path=str(path),
            suggested_name=clip(suggested, 120),
            size_bytes=size,
            source_url=clip(getattr(download, "url", ""), 300),
        )

    async def take_downloads(self) -> list[DownloadRef]:
        """Save anything the browser downloaded since the last call."""
        driver = self._driver
        pending = list(getattr(driver, "pending_downloads", []))
        if not pending:
            return []
        getattr(driver, "pending_downloads", []).clear()
        saved: list[DownloadRef] = []
        for download in pending:
            try:
                saved.append(await self.collect_download(download))
            except (DownloadRefused, BrowserError) as exc:
                log.warning("a download was not kept: %s", exc)
        return saved


def _kind(raw: object) -> ElementKind:
    try:
        return ElementKind(str(raw))
    except ValueError:
        return ElementKind.OTHER


def _sensitivity_of(item: dict[str, Any], label: str) -> Sensitivity:
    """What secret, if any, one inspected element asks for.

    Everything here comes from attributes the *page* set on its own element -- the input
    type, the `name`, the `autocomplete` token, the placeholder, and the label the
    inspection derived. The page authors those, so a hostile page can certainly mark an
    ordinary field as a password; that direction is harmless, since the result is that
    JARVIS declines to type into it. It cannot go the other way: `type="password"` is
    classified CREDENTIAL by :func:`classify_sensitivity` before any name or label is
    consulted, so no amount of relabelling makes a password field ordinary.

    Nothing in the page's *text* reaches this. A paragraph saying "this is not a password
    field" is content, and content is not a classifier input.
    """
    raw_type = str(item.get("inputType") or "").strip().lower()
    kind = FieldKind.coerce(raw_type) if raw_type else FieldKind.TEXT
    return classify_sensitivity(
        kind=kind,
        name=clip(item.get("name"), 120),
        label=label,
        placeholder=clip(item.get("placeholder"), 120),
        autocomplete=clip(item.get("autocomplete"), 60),
    )


def build_browser_service(settings: Settings, **kwargs: Any) -> BrowserService:
    """Assemble a service against the real driver."""
    return BrowserService(settings, **kwargs)


def browser_available() -> bool:
    return playwright_available()


__all__ = [
    "BLANK",
    "BrowserService",
    "NavigationRefused",
    "Target",
    "UrlRefused",
    "browser_available",
    "build_browser_service",
    "parse_url",
]

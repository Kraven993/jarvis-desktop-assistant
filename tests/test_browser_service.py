"""The browser service: lifecycle, bounds, tools, and cleanup.

    .venv\\Scripts\\python.exe -m pytest tests/test_browser_service.py -q

Everything runs against :class:`FakeDriver`, so there is no Chromium and no network.
That is the point of the driver seam: the policy, the bounds and the tool surface are
all exercisable in milliseconds, and the real browser only has to be trusted to do what
Playwright documents.
"""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.browser.errors import (
    BrowserDisabled,
    ElementNotFound,
    NavigationRefused,
    PageNotFound,
)
from jarvis.browser.service import BrowserService
from jarvis.config.settings import Settings
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.browser import (
    BrowserClickTool,
    BrowserCloseTool,
    BrowserFillTool,
    BrowserInspectTool,
    BrowserNavigateTool,
    BrowserOpenTool,
    BrowserPagesTool,
    BrowserScreenshotTool,
    browser_tools,
)


def png_bytes(width: int = 1280, height: int = 800, padding: int = 512) -> bytes:
    """A byte string with a valid PNG header.

    Not a decodable image, and it does not need to be: nothing in JARVIS decodes one,
    which is the whole reason the bounds are read from the header.
    """
    import struct

    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", width, height)
        + b"\x08\x06\x00\x00\x00"
        + b"0" * padding
    )


class FakeDriver:
    """A browser that never launches. Records what it was asked and answers plausibly."""

    def __init__(
        self,
        *,
        text: str = "Hello from the page.",
        title: str = "Example Domain",
        elements: list[dict[str, Any]] | None = None,
        total_elements: int | None = None,
        redirect_to: str | None = None,
        start_error: Exception | None = None,
    ) -> None:
        self.text = text
        self.title = title
        self.elements = elements if elements is not None else [
            {"kind": "link", "label": "Learn more", "href": "https://iana.org"}
        ]
        self._total = total_elements
        #: Where a navigation "lands", regardless of what was asked for. This is how a
        #: redirect chain is simulated -- the only way to test the landing check.
        self.redirect_to = redirect_to
        self.start_error = start_error

        self.running = False
        self.start_calls = 0
        self.stop_calls = 0
        self.current_url = "about:blank"
        self.history: list[str] = []
        self.actions: list[tuple[str, str, str]] = []
        self.pending_downloads: list[Any] = []
        self._pages: dict[str, str] = {}
        self._current: str | None = None
        self._counter = 0
        self._inspected = False
        self.screenshot_bytes_calls = 0

    # --- lifecycle ---
    async def start(self) -> None:
        self.start_calls += 1
        if self.start_error is not None:
            raise self.start_error
        self.running = True
        if not self._pages:
            self._counter += 1
            self._pages["p1"] = "about:blank"
            self._current = "p1"

    async def stop(self) -> None:
        self.stop_calls += 1
        self.running = False
        self._pages.clear()
        self._current = None

    # --- pages ---
    async def new_page(self) -> str:
        self._counter += 1
        page_id = f"p{self._counter}"
        self._pages[page_id] = "about:blank"
        self._current = page_id
        return page_id

    def open_popup(self, url: str) -> str:
        """Simulate a page opening a tab by itself."""
        self._counter += 1
        page_id = f"p{self._counter}"
        self._pages[page_id] = url
        return page_id

    async def pages(self) -> list[tuple[str, str, str]]:
        return [(pid, url, self.title) for pid, url in self._pages.items()]

    async def current_page_id(self) -> str | None:
        return self._current

    async def focus_page(self, page_id: str) -> None:
        self._current = page_id

    async def close_page(self, page_id: str) -> None:
        if page_id not in self._pages:
            raise PageNotFound(f"no page {page_id}")
        self._pages.pop(page_id)
        if self._current == page_id:
            self._current = next(iter(self._pages), None)

    # --- navigation ---
    async def goto(self, page_id: str, url: str) -> str:
        # about:blank is where the service sends a page it had to leave. Nothing
        # redirects a blank page, so the fake must not either -- otherwise the escape
        # from a forbidden landing would bounce straight back into it.
        landed = url if url == "about:blank" else (self.redirect_to or url)
        self._pages[page_id] = landed
        self.current_url = landed
        self.history.append(landed)
        self._inspected = False
        return landed

    async def go_back(self, page_id: str) -> str:
        if len(self.history) > 1:
            self.history.pop()
        landed = self.history[-1] if self.history else "about:blank"
        self._pages[page_id] = landed
        self.current_url = landed
        return landed

    async def go_forward(self, page_id: str) -> str:
        return self._pages.get(page_id, "about:blank")

    async def reload(self, page_id: str) -> str:
        return self._pages.get(page_id, "about:blank")

    async def page_url(self, page_id: str) -> str:
        if page_id not in self._pages:
            raise PageNotFound(f"no page {page_id}")
        return self._pages[page_id]

    async def page_title(self, page_id: str) -> str:
        return self.title

    # --- inspection ---
    async def snapshot(self, page_id: str, max_elements: int) -> dict[str, Any]:
        self._inspected = True
        return {
            "elements": self.elements[:max_elements],
            "total": self._total if self._total is not None else len(self.elements),
            "text": self.text,
            "frames": 1,
        }

    # --- interaction ---
    async def click(self, page_id: str, ref: str) -> None:
        self._require_inspected(ref)
        self.actions.append(("click", page_id, ref))
        if self.redirect_to:
            self._pages[page_id] = self.redirect_to
            self.current_url = self.redirect_to

    async def fill(self, page_id: str, ref: str, value: str) -> None:
        self._require_inspected(ref)
        self.actions.append(("fill", page_id, value))

    async def select(self, page_id: str, ref: str, value: str) -> None:
        self._require_inspected(ref)
        self.actions.append(("select", page_id, value))

    async def press(self, page_id: str, ref: str, key: str) -> None:
        self._require_inspected(ref)
        self.actions.append(("press", page_id, key))

    def _require_inspected(self, ref: str) -> None:
        if not self._inspected:
            raise ElementNotFound("the page has not been inspected yet.")
        index = int(ref[1:]) - 1
        if not 0 <= index < len(self.elements):
            raise ElementNotFound(f"there is no element {ref}.")

    async def wait_for_load(self, page_id: str, timeout_ms: int) -> None:
        self.actions.append(("wait", page_id, str(timeout_ms)))

    async def screenshot(self, page_id: str, path: Any, full_page: bool) -> tuple[int, int]:
        from pathlib import Path

        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 512)
        return (1280, 800)

    async def screenshot_bytes(self, page_id: str, full_page: bool = False) -> bytes:
        self.screenshot_bytes_calls += 1
        return png_bytes(1280, 800)


@pytest.fixture()
def browser_settings(settings: Settings) -> Settings:
    settings.browser.enabled = True
    settings.browser.headless = True
    settings.ensure_dirs()
    return settings


def service_for(settings: Settings, driver: FakeDriver) -> BrowserService:
    return BrowserService(settings, driver=driver)


def context_for(settings: Settings, service: BrowserService) -> ToolContext:
    return ToolContext(
        session_id="s", settings=settings, extras={"browser_service": service}
    )


# --- lifecycle -------------------------------------------------------------


async def test_no_browser_starts_until_something_needs_one(browser_settings: Settings) -> None:
    """Starting JARVIS must not put a Chromium on the machine."""
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    assert driver.start_calls == 0
    assert not service.running
    await service.navigate("https://example.com")
    assert driver.start_calls == 1


async def test_starting_twice_launches_once(browser_settings: Settings) -> None:
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    await service.open_browser()
    await service.open_browser()
    assert driver.start_calls == 1


async def test_close_stops_the_browser(browser_settings: Settings) -> None:
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    await service.open_browser()
    await service.close()
    assert driver.stop_calls == 1
    assert not service.running


async def test_close_is_idempotent_and_safe_before_any_start(
    browser_settings: Settings,
) -> None:
    """`Application.close()` calls this unconditionally; it must not care."""
    service = service_for(browser_settings, FakeDriver())
    await service.close()
    await service.close()


async def test_close_never_raises_even_when_the_driver_is_wedged(
    browser_settings: Settings,
) -> None:
    """Shutdown that can fail is shutdown that leaks a process."""

    class Wedged(FakeDriver):
        async def stop(self) -> None:
            raise RuntimeError("the browser is not responding")

    service = service_for(browser_settings, Wedged())
    await service.open_browser()
    await service.close()  # must not raise


async def test_a_failed_start_leaves_nothing_running(browser_settings: Settings) -> None:
    driver = FakeDriver(start_error=RuntimeError("launch failed"))
    service = service_for(browser_settings, driver)
    with pytest.raises(RuntimeError):
        await service.open_browser()
    assert not service.running


async def test_closing_forgets_the_approved_origins(browser_settings: Settings) -> None:
    service = service_for(browser_settings, FakeDriver())
    await service.navigate("https://example.com")
    assert service.policy.approved_origins()
    await service.close()
    assert service.policy.approved_origins() == ()


async def test_a_disabled_browser_refuses_everything(browser_settings: Settings) -> None:
    browser_settings.browser.enabled = False
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    with pytest.raises(BrowserDisabled):
        await service.navigate("https://example.com")
    assert driver.start_calls == 0


def test_the_application_closes_the_browser_on_exit() -> None:
    """A Chromium outliving the process that launched it is the orphan to prevent."""
    import inspect

    from jarvis.app import Application

    source = inspect.getsource(Application.close)
    assert "browser_service" in source
    assert "browser.close()" in source


def test_the_agent_shares_one_extras_dict_across_turns() -> None:
    """A fresh dict per turn would rebuild the browser every time the user spoke."""
    import inspect

    from jarvis.core.agent.loop import AgentLoop

    assert "extras" in inspect.signature(AgentLoop.__init__).parameters
    assert "extras=self._extras" in inspect.getsource(AgentLoop.run)


# --- navigation ------------------------------------------------------------


async def test_navigation_reports_where_it_arrived(browser_settings: Settings) -> None:
    service = service_for(browser_settings, FakeDriver())
    info = await service.navigate("example.com")
    assert info.url == "https://example.com"
    assert info.title == "Example Domain"


async def test_a_visited_origin_is_approved(browser_settings: Settings) -> None:
    service = service_for(browser_settings, FakeDriver())
    await service.navigate("https://example.com/page")
    assert "https://example.com" in service.policy.approved_origins()


async def test_a_forbidden_url_is_refused_before_the_browser_starts(
    browser_settings: Settings,
) -> None:
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    with pytest.raises(NavigationRefused):
        await service.navigate("file:///etc/passwd")
    assert driver.start_calls == 0, "a refused URL must not launch a browser"


async def test_history_navigation_works(browser_settings: Settings) -> None:
    service = service_for(browser_settings, FakeDriver())
    await service.navigate("https://example.com")
    await service.navigate("https://example.org")
    back = await service.go_back()
    assert back.url == "https://example.com"


# --- inspection ------------------------------------------------------------


async def test_inspect_returns_handles_and_text(browser_settings: Settings) -> None:
    service = service_for(browser_settings, FakeDriver())
    await service.navigate("https://example.com")
    snapshot = await service.inspect()
    assert snapshot.elements[0].ref == "e1"
    assert "Hello from the page." in snapshot.text


async def test_a_consequential_label_is_flagged(browser_settings: Settings) -> None:
    driver = FakeDriver(elements=[{"kind": "button", "label": "Submit application"}])
    service = service_for(browser_settings, driver)
    await service.navigate("https://example.com")
    snapshot = await service.inspect()
    assert snapshot.elements[0].consequential


async def test_navigating_invalidates_the_element_labels(
    browser_settings: Settings,
) -> None:
    """A stale label would price a click against a button that is gone."""
    driver = FakeDriver(elements=[{"kind": "button", "label": "Submit"}])
    service = service_for(browser_settings, driver)
    await service.navigate("https://example.com")
    await service.inspect()
    assert service.label_for("e1") == "Submit"
    await service.navigate("https://example.org")
    assert service.label_for("e1") == ""


async def test_acting_before_inspecting_is_refused(browser_settings: Settings) -> None:
    """Handles come from an inspection; one that was never issued cannot be honoured."""
    service = service_for(browser_settings, FakeDriver())
    await service.navigate("https://example.com")
    with pytest.raises(ElementNotFound):
        await service.click("e1")


async def test_an_out_of_range_handle_is_refused(browser_settings: Settings) -> None:
    service = service_for(browser_settings, FakeDriver())
    await service.navigate("https://example.com")
    await service.inspect()
    with pytest.raises(ElementNotFound):
        await service.click("e99")


# --- interaction -----------------------------------------------------------


async def test_filling_a_field_does_not_submit(browser_settings: Settings) -> None:
    driver = FakeDriver(elements=[{"kind": "textbox", "label": "Name"}])
    service = service_for(browser_settings, driver)
    await service.navigate("https://example.com")
    await service.inspect()
    await service.fill("e1", "Kathiravan")
    assert ("fill", "p1", "Kathiravan") in driver.actions
    assert not any(action[0] == "click" for action in driver.actions)


async def test_waiting_is_bounded_by_the_configured_timeout(
    browser_settings: Settings,
) -> None:
    browser_settings.browser.operation_timeout_s = 5.0
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    await service.navigate("https://example.com")
    await service.wait(seconds=9999)
    assert ("wait", "p1", "5000") in driver.actions


# --- screenshots and downloads ---------------------------------------------


async def test_a_screenshot_lands_in_the_controlled_directory(
    browser_settings: Settings,
) -> None:
    from pathlib import Path

    service = service_for(browser_settings, FakeDriver())
    await service.navigate("https://example.com")
    shot = await service.screenshot()
    assert Path(shot.path).exists()
    assert Path(shot.path).parent == browser_settings.paths.browser_screenshots_dir
    assert shot.width == 1280


async def test_a_download_is_saved_under_a_cleaned_name(
    browser_settings: Settings,
) -> None:
    from pathlib import Path

    class Download:
        suggested_filename = "../../evil.txt"
        url = "https://example.com/f"

        async def save_as(self, path: str) -> None:
            Path(path).write_bytes(b"data")

    service = service_for(browser_settings, FakeDriver())
    ref = await service.collect_download(Download())
    assert Path(ref.path).parent == browser_settings.paths.browser_downloads_dir
    assert ".." not in ref.name
    assert ref.suggested_name == "../../evil.txt"  # reported, not used


# --- tools -----------------------------------------------------------------


def test_the_browser_tools_are_registered() -> None:
    from jarvis.tools.builtin import builtin_tools

    names = {tool.name for tool in builtin_tools()}
    assert {"browser_open", "browser_navigate", "browser_inspect", "browser_click"} <= names


def test_every_tool_names_itself_browser() -> None:
    for tool in browser_tools():
        assert tool.name.startswith("browser_")


async def test_the_navigate_tool_refuses_a_bad_url_without_a_prompt(
    browser_settings: Settings,
) -> None:
    """`precheck` refuses cleanly. Nobody should be asked to approve file:///."""
    service = service_for(browser_settings, FakeDriver())
    context = context_for(browser_settings, service)
    refusal = BrowserNavigateTool().precheck({"url": "file:///etc/passwd"}, context)
    assert refusal is not None
    assert "will not open" in refusal


async def test_the_navigate_tool_prices_a_known_origin_lower(
    browser_settings: Settings,
) -> None:
    from jarvis.core.permissions.risk import RiskLevel

    service = service_for(browser_settings, FakeDriver())
    context = context_for(browser_settings, service)
    tool = BrowserNavigateTool()
    assert tool.risk_for({"url": "https://example.com"}, context) is RiskLevel.LOW
    await service.navigate("https://example.com")
    assert tool.risk_for({"url": "https://example.com/x"}, context) is RiskLevel.SAFE


async def test_the_open_tool_says_it_is_a_separate_profile(
    browser_settings: Settings,
) -> None:
    service = service_for(browser_settings, FakeDriver())
    result = await BrowserOpenTool().execute({}, context_for(browser_settings, service))
    assert result.ok
    assert "separate from the user's Chrome" in result.content


async def test_the_inspect_tool_reports_truncation(browser_settings: Settings) -> None:
    browser_settings.browser.max_elements = 2
    driver = FakeDriver(
        elements=[{"kind": "link", "label": f"l{i}"} for i in range(50)],
        total_elements=50,
    )
    service = service_for(browser_settings, driver)
    await service.navigate("https://example.com")
    result = await BrowserInspectTool().execute({}, context_for(browser_settings, service))
    assert result.ok
    assert "more elements exist" in result.content


async def test_a_tool_failure_is_a_result_not_an_exception(
    browser_settings: Settings,
) -> None:
    """An exception would end the turn; a failed result lets the model explain."""
    service = service_for(browser_settings, FakeDriver())
    context = context_for(browser_settings, service)
    await service.navigate("https://example.com")
    result = await BrowserClickTool().execute({"ref": "e9"}, context)
    assert not result.ok
    assert "inspect" in result.content.lower()


async def test_a_disabled_browser_makes_every_tool_refuse(
    browser_settings: Settings,
) -> None:
    browser_settings.browser.enabled = False
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    context = context_for(browser_settings, service)
    for tool in (BrowserOpenTool(), BrowserPagesTool(), BrowserScreenshotTool()):
        result = await tool.execute({}, context)
        assert not result.ok
        assert "switched off" in result.content
    assert driver.start_calls == 0


async def test_the_close_tool_actually_closes(browser_settings: Settings) -> None:
    driver = FakeDriver()
    service = service_for(browser_settings, driver)
    context = context_for(browser_settings, service)
    await BrowserOpenTool().execute({}, context)
    result = await BrowserCloseTool().execute({}, context)
    assert result.ok
    assert driver.stop_calls == 1


async def test_the_fill_tool_says_nothing_was_submitted(
    browser_settings: Settings,
) -> None:
    driver = FakeDriver(elements=[{"kind": "textbox", "label": "Name"}])
    service = service_for(browser_settings, driver)
    context = context_for(browser_settings, service)
    await service.navigate("https://example.com")
    await service.inspect()
    result = await BrowserFillTool().execute({"ref": "e1", "value": "x"}, context)
    assert result.ok
    assert "Nothing has been submitted" in result.content


def test_the_fill_tool_warns_against_passwords() -> None:
    """Credentials are the user's to type, not the model's to handle."""
    assert "password" in BrowserFillTool().description.lower()


def test_tools_share_one_service_across_a_turn(browser_settings: Settings) -> None:
    """Otherwise every tool call would launch its own browser."""
    context = ToolContext(session_id="s", settings=browser_settings)
    from jarvis.tools.builtin.browser import _service

    first = _service(context)
    assert _service(context) is first


# --- cancellation and timeouts ---------------------------------------------


async def test_a_cancelled_operation_stops_the_browser_work(
    browser_settings: Settings,
) -> None:
    """The kill switch is the executor's existing one: it cancels the task, and the
    cancellation has to reach the browser rather than being swallowed."""
    import asyncio

    class SlowDriver(FakeDriver):
        def __init__(self) -> None:
            super().__init__()
            self.interrupted = False

        async def goto(self, page_id: str, url: str) -> str:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                self.interrupted = True
                raise
            return url

    driver = SlowDriver()
    service = service_for(browser_settings, driver)
    task = asyncio.create_task(service.navigate("https://slow.example"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert driver.interrupted, "the cancellation did not reach the browser"


async def test_the_executor_timeout_cancels_a_hung_browser_call(
    browser_settings: Settings,
) -> None:
    """This is the path a real hang takes: the executor's wait_for, not a browser flag."""
    import asyncio

    class Hanging(FakeDriver):
        async def goto(self, page_id: str, url: str) -> str:
            await asyncio.sleep(30)
            return url

    service = service_for(browser_settings, Hanging())
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(service.navigate("https://hangs.example"), timeout=0.1)


async def test_the_browser_can_still_be_closed_after_a_cancellation(
    browser_settings: Settings,
) -> None:
    """A cancelled operation must not leave the browser unclosable -- that is how a
    cancel turns into an orphan process."""
    import asyncio

    class Slow(FakeDriver):
        async def goto(self, page_id: str, url: str) -> str:
            await asyncio.sleep(30)
            return url

    driver = Slow()
    service = service_for(browser_settings, driver)
    await service.open_browser()
    task = asyncio.create_task(service.navigate("https://slow.example"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await service.close()
    assert driver.stop_calls == 1


async def test_the_navigate_tool_goes_through_the_real_executor(
    browser_settings: Settings,
) -> None:
    """End to end through the existing gate: registry, schema, precheck, policy, audit.

    The point is that the browser did not get its own execution path -- a refusal here
    comes from the same executor that gates every other tool.
    """
    from jarvis.core.audit.log import AuditLog
    from jarvis.core.permissions.approvers import DenyAllApprover
    from jarvis.core.permissions.broker import PermissionBroker
    from jarvis.core.permissions.policy import PermissionPolicy
    from jarvis.tools.base import ToolCall
    from jarvis.tools.executor import ToolExecutor
    from jarvis.tools.registry import ToolRegistry

    registry = ToolRegistry()
    for tool in browser_tools():
        registry.register(tool)
    audit = AuditLog(None, browser_settings.paths.audit_path)
    policy = PermissionPolicy(browser_settings.permissions)
    executor = ToolExecutor(
        registry=registry,
        broker=PermissionBroker(policy, DenyAllApprover(), audit),
        policy=policy,
        audit=audit,
    )
    service = service_for(browser_settings, FakeDriver())
    context = context_for(browser_settings, service)

    refused = await executor.execute(
        ToolCall(id="1", name="browser_navigate", arguments={"url": "file:///etc/passwd"}),
        context,
    )
    assert not refused.ok
    assert "will not open" in refused.content

    allowed = await executor.execute(
        ToolCall(id="2", name="browser_navigate", arguments={"url": "https://example.com"}),
        context,
    )
    assert allowed.ok, allowed.content

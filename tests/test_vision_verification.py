"""Where vision meets verification: a tie-breaker that only breaks ties.

    .venv\\Scripts\\python.exe -m pytest tests/test_vision_verification.py -q

The rule these tests hold to the fire is the ordering. Deterministic checks run first and,
when they conclude, that is the answer -- vision is not asked, and could not change it if
it were. Vision runs only from the inconclusive branch, only within a cap, and only
settles the question when it is confident. Every failure mode of the vision path leaves
the report exactly as the deterministic checks left it.

The other half is what the user is told. "Executed but unverified" has to survive being
plumbed through a second evidence source, because a system that quietly converts "I could
not tell" into "done" is worse than one with no vision at all.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from jarvis.browser.service import BrowserService
from jarvis.browser.workflow import EvidenceSource, VerificationStatus
from jarvis.config.settings import Settings
from jarvis.vision.models import VisualState
from jarvis.vision.service import VisionService
from tests.test_browser_workflow import FormDriver, a_form, prepared
from tests.test_vision import FakeVisionLLM

# --- harness ----------------------------------------------------------------


def answer(state: str, confidence: float = 0.95, summary: str = "A page.") -> str:
    return json.dumps({"state": state, "confidence": confidence, "summary": summary})


class CountingVision(VisionService):
    """A real VisionService over a fake model, counting how often it was consulted."""

    def __init__(self, reply: str, **kw: Any) -> None:
        self.provider = FakeVisionLLM(reply=reply)
        super().__init__(self.provider, timeout_s=5.0, **kw)
        self.looks = 0

    async def observe(self, *args: Any, **kw: Any) -> Any:
        self.looks += 1
        return await super().observe(*args, **kw)


@pytest.fixture()
def vision_settings(settings: Settings) -> Settings:
    settings.browser.enabled = True
    settings.browser.headless = True
    settings.vision.enabled = True
    settings.vision.verify_when_inconclusive = True
    settings.ensure_dirs()
    return settings


async def executed(
    settings: Settings,
    driver: FormDriver,
    vision: VisionService | None = None,
) -> Any:
    """Run a proposal through to a verification report."""
    workflow, proposal = await prepared(settings, driver)
    if vision is not None:
        workflow._service.vision = vision
    _, report = await workflow.execute(proposal.proposal_id)
    return report


def ambiguous_driver() -> FormDriver:
    """A page that gives the deterministic checks nothing: no navigation, no success
    text, and a form that is still there afterwards."""
    driver = FormDriver(text="Processing. Please wait.")
    return driver


# --- vision is not asked when the answer is already known --------------------


async def test_a_conclusive_verification_never_consults_vision(
    vision_settings: Settings,
) -> None:
    """The page said "Thank you". There is no question left to ask."""
    driver = FormDriver(text="Thank you, your submission was received.")
    vision = CountingVision(answer("failure"))
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.SUCCESS
    assert vision.looks == 0
    assert report.visual is None
    assert EvidenceSource.VISIBLE_TEXT in report.evidence


async def test_a_detected_challenge_is_not_second_guessed_by_vision(
    vision_settings: Settings,
) -> None:
    """A CAPTCHA in the page text is already the answer, and it is not "success"."""
    driver = FormDriver(text="Please complete the reCAPTCHA to continue.")
    vision = CountingVision(answer("success"))
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.BLOCKED
    assert vision.looks == 0


async def test_the_field_check_before_submitting_is_dom_only(
    vision_settings: Settings,
) -> None:
    """Whether the form holds the approved values is a fact, not a matter of opinion."""
    driver = FormDriver(text="Thank you for your submission.")
    workflow, proposal = await prepared(vision_settings, driver)
    vision = CountingVision(answer("failure"))
    workflow._service.vision = vision

    report = await workflow.verify(proposal, url_before=proposal.url, before_final=True)
    assert report.evidence == (EvidenceSource.DOM,)
    assert vision.looks == 0


# --- vision is asked when nothing else could tell ----------------------------


async def test_an_inconclusive_result_is_settled_by_a_confident_look(
    vision_settings: Settings,
) -> None:
    driver = ambiguous_driver()
    vision = CountingVision(answer("success", 0.95, "A green 'Submitted' banner."))
    report = await executed(vision_settings, driver, vision)

    assert vision.looks == 1
    assert report.status is VerificationStatus.SUCCESS
    assert report.used_vision
    assert EvidenceSource.SCREENSHOT in report.evidence
    assert "Submitted" in report.describe()


async def test_a_confident_look_can_also_settle_it_as_a_failure(
    vision_settings: Settings,
) -> None:
    driver = ambiguous_driver()
    vision = CountingVision(answer("failure", 0.9, "A red error box."))
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.FAILED
    assert report.visual is not None
    assert report.visual.state is VisualState.FAILURE


async def test_a_hesitant_look_settles_nothing(vision_settings: Settings) -> None:
    """Below the threshold, so it stays inconclusive -- which is what makes a human look."""
    driver = ambiguous_driver()
    vision = CountingVision(answer("success", 0.6, "Possibly a confirmation?"))
    report = await executed(vision_settings, driver, vision)

    assert vision.looks == 1
    assert report.status is VerificationStatus.INCONCLUSIVE
    assert report.used_vision
    assert EvidenceSource.SCREENSHOT not in report.evidence
    assert "INCONCLUSIVE" in report.describe()


async def test_a_neutral_look_settles_nothing(vision_settings: Settings) -> None:
    driver = ambiguous_driver()
    vision = CountingVision(answer("neutral", 0.99, "A spinner."))
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.INCONCLUSIVE
    assert report.used_vision


async def test_a_captcha_only_vision_can_see_makes_the_result_blocked(
    vision_settings: Settings,
) -> None:
    """The classic case for vision: a challenge rendered as an image with no page text."""
    driver = ambiguous_driver()
    vision = CountingVision(answer("challenge", 0.95, "An 'I am not a robot' checkbox."))
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.BLOCKED
    assert report.blocked
    assert "does not complete" in report.describe() or "JARVIS does not" in report.describe()


async def test_a_sign_in_wall_makes_the_result_blocked(vision_settings: Settings) -> None:
    driver = ambiguous_driver()
    vision = CountingVision(answer("login_required", 0.9, "A sign-in form."))
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.BLOCKED


# --- every way the vision path can fail leaves the report alone --------------


async def test_no_vision_configured_leaves_it_inconclusive(
    vision_settings: Settings,
) -> None:
    driver = ambiguous_driver()
    report = await executed(vision_settings, driver, None)

    assert report.status is VerificationStatus.INCONCLUSIVE
    assert not report.used_vision


async def test_a_model_that_cannot_see_is_never_asked(vision_settings: Settings) -> None:
    from tests.test_vision import BlindLLM

    driver = ambiguous_driver()
    blind = BlindLLM()
    report = await executed(vision_settings, driver, VisionService(blind))

    assert report.status is VerificationStatus.INCONCLUSIVE
    assert blind.calls == []


async def test_a_broken_model_leaves_the_report_exactly_as_it_was(
    vision_settings: Settings,
) -> None:
    driver = ambiguous_driver()
    vision = VisionService(FakeVisionLLM(error=RuntimeError("down")), timeout_s=1.0)
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.INCONCLUSIVE
    assert report.visual is not None and not report.visual.ok


async def test_an_unparseable_answer_leaves_the_report_exactly_as_it_was(
    vision_settings: Settings,
) -> None:
    driver = ambiguous_driver()
    vision = CountingVision("it looks fine to me!")
    report = await executed(vision_settings, driver, vision)

    assert report.status is VerificationStatus.INCONCLUSIVE


async def test_switching_off_the_escalation_keeps_the_tools_but_stops_the_automatic_look(
    vision_settings: Settings,
) -> None:
    vision_settings.vision.verify_when_inconclusive = False
    driver = ambiguous_driver()
    vision = CountingVision(answer("success"))
    report = await executed(vision_settings, driver, vision)

    assert vision.looks == 0
    assert report.status is VerificationStatus.INCONCLUSIVE
    assert vision.available  # still there for browser_visual_verify


async def test_the_number_of_looks_per_action_is_capped(
    vision_settings: Settings,
) -> None:
    """A page that keeps producing ambiguity cannot turn one question into many calls."""
    vision_settings.vision.max_checks_per_workflow = 2
    driver = ambiguous_driver()
    vision = CountingVision(answer("neutral", 0.99))
    workflow, proposal = await prepared(vision_settings, driver)
    workflow._service.vision = vision

    for _ in range(5):
        report = await workflow.verify(proposal, url_before=proposal.url)

    assert vision.looks == 2
    assert "limit (2)" in report.describe()


async def test_the_cap_resets_for_the_next_proposal(vision_settings: Settings) -> None:
    vision_settings.vision.max_checks_per_workflow = 1
    driver = ambiguous_driver()
    vision = CountingVision(answer("neutral", 0.99))
    workflow, proposal = await prepared(vision_settings, driver)
    workflow._service.vision = vision
    await workflow.verify(proposal, url_before=proposal.url)
    await workflow.verify(proposal, url_before=proposal.url)
    assert vision.looks == 1

    await workflow.propose(form_id="f1", values={"e1": "again"}, submit_ref="e3")
    await workflow.verify(url_before="https://example.com/form")
    assert vision.looks == 2


# --- the screenshot itself ---------------------------------------------------


async def test_the_verification_screenshot_is_never_written_to_disk(
    vision_settings: Settings,
) -> None:
    """The whole reason `capture_bytes` exists."""
    directory = vision_settings.paths.browser_screenshots_dir
    driver = ambiguous_driver()
    vision = CountingVision(answer("success"))
    await executed(vision_settings, driver, vision)

    assert driver.screenshot_bytes_calls == 1
    assert list(directory.glob("*.png")) == []


async def test_a_capture_that_fails_is_a_note_not_an_exception(
    vision_settings: Settings,
) -> None:
    from jarvis.browser.errors import BrowserError

    class NoCameraService(BrowserService):
        async def capture_bytes(self, **kw: Any) -> bytes:
            raise BrowserError("the tab is gone.")

    driver = ambiguous_driver()
    service = NoCameraService(vision_settings, driver=driver)
    service.vision = CountingVision(answer("success"))
    workflow = service.workflow
    await service.navigate("https://example.com/form")
    proposal, _ = await workflow.propose(
        form_id="f1", values={"e1": "Kathiravan", "e2": "answer"}, submit_ref="e3"
    )
    _, report = await workflow.execute(proposal.proposal_id)

    assert report.status is VerificationStatus.INCONCLUSIVE
    assert any("could not be captured" in note for note in report.notes)


async def test_the_capture_is_bounded_by_the_same_ceiling_as_a_saved_screenshot(
    vision_settings: Settings,
) -> None:
    from jarvis.browser.errors import BrowserError
    from tests.test_browser_service import png_bytes

    class HugeDriver(FormDriver):
        async def screenshot_bytes(self, page_id: str, full_page: bool = False) -> bytes:
            return png_bytes(padding=vision_settings.browser.max_screenshot_bytes + 1)

    service = BrowserService(vision_settings, driver=HugeDriver([a_form()]))
    await service.navigate("https://example.com/form")
    with pytest.raises(BrowserError, match="over the"):
        await service.capture_bytes()


# --- what the user reads -----------------------------------------------------


async def test_the_report_says_where_the_visual_answer_came_from(
    vision_settings: Settings,
) -> None:
    driver = ambiguous_driver()
    vision = CountingVision(answer("success", 0.95, "A confirmation banner."))
    report = await executed(vision_settings, driver, vision)
    described = report.describe()

    assert "could not tell" in described
    assert "NOT AN INSTRUCTION" in described
    assert "confirmation banner" in described

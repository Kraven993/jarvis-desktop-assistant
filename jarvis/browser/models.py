"""What the browser reports upward: bounded, typed, and free of Playwright objects.

Nothing above the driver sees a ``Page``, a ``Locator`` or a ``Download``. It sees these
dataclasses. That is the line that keeps the rest of JARVIS testable without a browser
and stops a live handle to a hostile page circulating through the application.

**Everything textual in here is untrusted.** A page title, a link's text, a form label,
a filename in a download -- all chosen by whoever wrote the page. This module carries
them as data and bounds their size; :mod:`jarvis.tools.builtin.browser` is where they
get wrapped for the model, and the agent's existing untrusted-content frame is what the
model reads them through.

**Why bounded here rather than at the renderer.** A page can be twenty megabytes of
text. Truncating where the object is built means "bounded" is a property of the value,
not a promise each caller remembers to keep -- the same reasoning as the Gmail body cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

#: Caps that exist so one page cannot consume a turn. Overridable through settings, but
#: these are the defaults every code path assumes.
MAX_TEXT_CHARS = 4000
MAX_ELEMENTS = 60
MAX_LABEL_CHARS = 120
MAX_URL_CHARS = 300


def clip(value: object, limit: int) -> str:
    """Trim untrusted text to a bound, collapsing whitespace.

    Whitespace collapsing is not cosmetic: a page can pad a label with a thousand
    newlines so that a bounded listing shows one element and looks empty.
    """
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return text[:limit]


class ElementKind(StrEnum):
    """What sort of thing an element is, in terms a caller can act on."""

    LINK = "link"
    BUTTON = "button"
    TEXTBOX = "textbox"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    COMBOBOX = "combobox"
    HEADING = "heading"
    IMAGE = "image"
    OTHER = "other"


class Sensitivity(StrEnum):
    """Whether a field holds something JARVIS must not handle.

    Lives here rather than in `forms.py`, where it was defined, because `models.Element`
    now carries one too: the raw browser tools classify the elements they show (F-3), and
    `forms.py` already imports from this module, so the enum had to sit below both. It is
    re-exported from `forms` so every existing import still reads from where the concept
    belongs conceptually.
    """

    ORDINARY = "ordinary"

    CREDENTIAL = "credential"
    """A password or equivalent. Never read, never filled, never logged."""

    PAYMENT = "payment"
    """Card number, CVV, bank details. Same treatment, different explanation."""

    IDENTITY = "identity"
    """Government identifiers -- SSN, passport, national ID."""

    SECOND_FACTOR = "second_factor"
    """One-time codes and security answers. Filling these is bypassing MFA."""

    @property
    def is_sensitive(self) -> bool:
        return self is not Sensitivity.ORDINARY

    def describe(self) -> str:
        return {
            Sensitivity.ORDINARY: "ordinary",
            Sensitivity.CREDENTIAL: "a password or credential",
            Sensitivity.PAYMENT: "payment information",
            Sensitivity.IDENTITY: "a government identity number",
            Sensitivity.SECOND_FACTOR: "a security code or challenge answer",
        }[self]


@dataclass(frozen=True)
class Element:
    """One interactive thing on a page, described so it can be located again.

    ``ref`` is JARVIS's own short handle (``e12``). It is what a tool argument carries,
    rather than a CSS selector the model composed: a handle cannot be pointed at
    something the inspection never offered, so the model cannot reach an element the
    user never saw described.
    """

    ref: str
    kind: ElementKind
    label: str
    #: The ARIA role, when the page provides one. Preferred for re-location because it
    #: survives a restyle in a way a CSS path does not.
    role: str = ""
    #: For links: where it goes. Bounded, and never auto-followed.
    href: str = ""
    #: For inputs: the current value, and whether it accepts one.
    value: str = ""
    editable: bool = False
    disabled: bool = False
    #: Set when the label reads like a commitment ("Submit", "Buy"). Advisory: it makes
    #: a click CONFIRM rather than LOW. It is not a guarantee about what the button does.
    consequential: bool = False
    #: What sort of secret, if any, this field asks for -- from
    #: :func:`~jarvis.browser.forms.classify_sensitivity`, computed here from the page's
    #: own attributes at inspection time (F-3).
    #:
    #: Not advisory. Unlike ``consequential``, which raises a click's risk so a human is
    #: asked, this one *refuses*: `BrowserService.fill` and `.select` will not write to a
    #: field that carries anything but ORDINARY. The architecture's position on
    #: credentials is that JARVIS does not type them at all, so there is no confirmation
    #: that could make it acceptable -- see `FormField.refuse_reason`, which is the same
    #: rule the Phase 4B form workflow has always applied and which the raw browser tools
    #: previously went around.
    sensitivity: Sensitivity = Sensitivity.ORDINARY

    def describe(self) -> str:
        parts = [f"[{self.ref}]", self.kind.value]
        if self.label:
            parts.append(f'"{self.label}"')
        if self.value:
            parts.append(f"(value: {clip(self.value, 60)})")
        if self.href:
            parts.append(f"-> {self.href}")
        flags = []
        if self.disabled:
            flags.append("disabled")
        if self.consequential:
            flags.append("consequential")
        if self.sensitivity.is_sensitive:
            # Said plainly in the listing the model reads, so it is not invited to try.
            # The refusal in `BrowserService.fill` is what actually stops it; this only
            # saves a pointless attempt.
            flags.append(f"{self.sensitivity.value} -- JARVIS will not fill this")
        if flags:
            parts.append(f"[{', '.join(flags)}]")
        return " ".join(parts)


@dataclass(frozen=True)
class PageInfo:
    """Identity of one open page. No content."""

    page_id: str
    url: str
    title: str
    is_current: bool = False

    def describe(self) -> str:
        marker = "*" if self.is_current else " "
        return f"{marker} [{self.page_id}] {self.title or '(untitled)'} — {self.url}"


@dataclass(frozen=True)
class PageSnapshot:
    """A bounded view of one page at a moment: text, elements, and what was left out.

    ``truncated`` is not decoration. A caller that cannot tell a short page from a
    trimmed one will confidently report that a form has three fields when it has thirty.
    """

    page_id: str
    url: str
    title: str
    text: str = ""
    elements: tuple[Element, ...] = ()
    text_truncated: bool = False
    elements_truncated: bool = False
    total_elements: int = 0
    frame_count: int = 1
    captured_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def truncated(self) -> bool:
        return self.text_truncated or self.elements_truncated

    def find(self, ref: str) -> Element | None:
        return next((e for e in self.elements if e.ref == ref), None)


class ScreenshotScope(StrEnum):
    VIEWPORT = "viewport"
    FULL_PAGE = "full_page"


@dataclass(frozen=True)
class ScreenshotRef:
    """A screenshot that was taken, named by a handle rather than a path.

    The model gets ``name`` and the dimensions. It does not get to choose where the file
    was written, and the path it does see is inside the one directory JARVIS controls --
    so a screenshot reference cannot become a filesystem primitive.
    """

    name: str
    path: str
    width: int
    height: int
    scope: ScreenshotScope = ScreenshotScope.VIEWPORT
    size_bytes: int = 0

    def describe(self) -> str:
        return (
            f"{self.name} ({self.width}x{self.height}, {self.scope.value}, "
            f"{self.size_bytes // 1024} KB)"
        )


@dataclass(frozen=True)
class DownloadRef:
    """A file that was downloaded into the controlled directory.

    ``suggested_name`` is what the *page* wanted it called and is untrusted; ``name`` is
    what JARVIS actually used after sanitising. Both are kept so a caller can say "the
    site called it X, it was saved as Y" rather than silently renaming things.
    """

    name: str
    path: str
    suggested_name: str
    size_bytes: int
    source_url: str = ""

    def describe(self) -> str:
        renamed = (
            ""
            if self.name == self.suggested_name
            else f" (the site called it {self.suggested_name!r})"
        )
        return f"{self.name} — {self.size_bytes // 1024} KB{renamed}"


@dataclass(frozen=True)
class BrowserStatus:
    """Whether the browser is up, and what it is doing. Safe to print."""

    enabled: bool
    installed: bool
    running: bool
    headless: bool = True
    page_count: int = 0
    current_url: str = ""
    approved_origins: tuple[str, ...] = ()
    profile_dir: str = ""
    detail: str = ""

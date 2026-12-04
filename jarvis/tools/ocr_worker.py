"""Isolated, read-only page OCR: Windows.Data.Pdf draws the pages, Windows.Media.Ocr reads them.

Run as a **separate process** by the ``ocr_pdf`` tool (:mod:`jarvis.tools.builtin.ocr_pdf`):

    python -I -B ocr_worker.py PATH FIRST LAST DPI MAX_CHARS MAX_DOC_PAGES MAX_BYTES \\
        MAX_PIXELS MAX_TOTAL_PIXELS LANGUAGE

Why a process, and why this one. A PDF that has no text layer gets its words from pixels, so the
*renderer* is the parser that meets the hostile file -- and it is a native one. It runs here, in
a child the parent puts in a Windows job object (a limit on how many processes may exist, a
memory limit, a CPU limit, kill-on-close) and can kill at any moment. The recogniser only ever
sees bitmaps this process drew itself, so it is not the exposed part.

What the worker does:

* opens **one file, read-only**, given as an already sandbox-resolved absolute path, and reads
  it into memory once -- the renderer is handed a memory stream, never a path;
* draws **only the requested pages**, at a resolution chosen so that no page exceeds a pixel
  budget, whatever size the file *claims* the page is;
* prints **one JSON object** to stdout and nothing else; writes no file; starts no process;
  opens no socket. It has no network module to open one with, and imports only the standard
  library plus the eight ``winrt`` modules named in ``requirements/ocr-windows.txt``, and those
  only when it runs -- importing this module loads none of them.

What comes back is what was *recognised*, with signals about how far to trust it, and never a
score it could not honestly compute: Windows OCR gives no confidence, so none is invented.
The signals are measured -- how much of the recognised text is ordinary words, whether two
resolutions agree, how much of the ink on the page is *not* text (a figure), whether the page
had to be turned -- and a page that cannot be read says so instead of returning nothing quietly.

It never imports ``jarvis`` and never imports ``onnxruntime``: a process that has loaded the
Windows Runtime access-violates if onnxruntime is loaded after it, so the two never share one.
"""

from __future__ import annotations

import asyncio
import collections
import difflib
import json
import math
import os
import re
import stat
import statistics
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any, NoReturn

#: A PDF header may be preceded by up to this many bytes of junk (ISO 32000-1, 7.5.2).
_HEADER_SCAN = 1024

#: Below this resolution a page is not legible, so it is refused rather than guessed at.
MIN_DPI = 96

#: A page whose rendered ink is under this many pixels is blank, whatever the engine says.
BLANK_INK_PIXELS = 300
#: Non-text ink is only measured on a page with at least this much ink to measure.
FIGURE_MIN_INK_PIXELS = 4_000
#: The share of a page's ink that is not text, above which the page is figure-led, and above
#: which it merely contains a figure.
FIGURE_HEAVY = 0.25
FIGURE_PRESENT = 0.05
#: Fewer recognised words than this is "very little text".
LOW_TEXT_WORDS = 20
#: Recognised text whose ordinary-word share is below this (with enough words to judge) is
#: not plausible prose: code, formulas, a wrong orientation, or poor recognition.
IMPLAUSIBLE_COMMON = 0.12
IMPLAUSIBLE_MIN_TOKENS = 30
#: Two resolutions that agree less than this leave the page marked unstable.
UNSTABLE_AGREEMENT = 0.90

#: A rotation is adopted only if it clearly beats the upright reading.
ROTATION_MIN_SCORE = 0.35
ROTATION_MIN_GAIN = 0.20
#: A page is put through the turned readings only when it has this much ink to explain and either
#: reads as fewer than this many words, or leaves this share of its ink unread while what it did
#: read is mostly not ordinary words (a common-word share under ``ORIENTATION_PLAUSIBLE``).
ORIENTATION_MIN_INK_PIXELS = 20_000
ORIENTATION_MIN_WORDS = 8
ORIENTATION_MIN_TOKENS = 3
ORIENTATION_UNREAD_INK = 0.5
ORIENTATION_PLAUSIBLE = 0.30

#: Two lines share a row when their vertical centres are within this many line heights.
_ROW_TOLERANCE = 0.6

_FORMAT_KEEP = frozenset({chr(0x200C), chr(0x200D)})
_DROP_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})
_BLANK_RUN = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_TOKEN = re.compile(r"[A-Za-z]+")
_LANGUAGE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,2}$")

#: A byte table mapping dark pixels (< 128) to 1 and everything else to 0, so a page's ink is
#: counted at C speed with ``bytes.translate(...).count(1)`` -- no numpy, no Pillow.
_DARK = bytes(1 if b < 128 else 0 for b in range(256))

#: About eight hundred of the commonest English words, and the words a piece of coursework is
#: made of. Not a spell-checker: it answers one question -- is this recognised text mostly
#: ordinary words? Prose scores well above a tenth, and text read the wrong way up or through a
#: bad render scores near zero, which is all the orientation choice and the "implausible"
#: warning need. Words under three letters are ignored, so they are not listed.
_COMMON = frozenset(
    """
    the and for are but not you all any can had her was one our out day get has him his how man
    new now old see two way who its let put say she too use that with have this will your from
    they know want been good much some time very when come here just like long make many over
    such take than them well were what would about after again also back because before being
    between both came could does down each even first found give going great help high home into
    keep last life little look made most must name need never next only other part people place
    point right same seem should show since small still tell then there these thing think those
    three through under until upon used water where which while work world year years every find
    form hand large later left line might move number often once open order own page play read
    real seen sentence set side sound study together turn without word words write yet another
    away around against along among always almost already although among anything become began
    begin behind believe below best better big black body book both bring build call case cause
    certain change children city class clear close cold consider country course cut different
    doing done door draw dry early earth easy eat end enough example eye face fact fall family far
    fast father feel feet few field fine fire follow food foot four free friend full game girl
    given gone got ground group grow half happen hard head hear heard heart held hold hour house
    idea important indeed interest keep kind knew land learn leave less letter light list live
    love mean means men might mile mind miss money month more morning mother mountain near night
    nothing note object off oil once ones pair paper pass past pattern person picture piece plant
    plane power present press problem product public pull quick rain reach ready red remember rest
    result river road rock room round rule run said sea second see self send sense serve several
    ship short shown simple sing sit six size sleep slow so some something sometimes song soon
    space special speed spell spring square stand star start state stay step stop story street
    strong sun sure surface system table tall teach ten tell test thank thought took top toward
    town travel tree true try type unit use usually value various voice wait walk war watch week
    weight whether white whole whose why wide wind wish woman wood write young
    data model models learning train training trained input inputs output outputs layer layers
    network networks function functions values result results information examples process
    processes method methods problem problems question questions answer answers explain describe
    compare list following software computer program programs code algorithm algorithms language
    languages text sentences vector vectors matrix attention token tokens context window retrieval
    generation document documents chunk chunks store stored query queries search index similarity
    score scores rank evaluate evaluation accuracy error errors loss gradient parameter parameters
    weights bias task tasks validation figure section chapter marks mark short reflection risk
    risks deploy deployment assistant collection approach approaches advantage advantages
    disadvantage using uses based large higher lower second third fourth fifth number numbers
    define defined definition describe described description discuss discussion analysis analyse
    analyze summary summarise summarize conclusion introduction overview key main major minor
    general specific common typical simple complex basic advanced standard method technique
    techniques tool tools framework structure structures component components module modules
    application applications user users requirement requirements design designs implement
    implementation implemented performance memory storage server client request response
    message messages database queries table rows columns record records field fields type types
    class classes object objects instance instances variable variables constant constants string
    strings integer integers list lists array arrays loop loops condition conditions return
    returns call calls calling error handling exception exceptions test testing tests unit
    integration deployment version versions release update updates improve improved improvement
    reduce reduced increase increased compared comparison difference differences similar
    similarity relationship relationships between within across per each both either neither
    whether which whose whom whereas although though unless while during following previous
    current present future recent early late first last next previous final total average
    minimum maximum range size length width height depth level levels rate rates ratio percent
    probability random sample samples population distribution distributions mean median variance
    deviation feature features label labels class classes classification prediction predict
    predicted regression cluster clusters unsupervised supervised reinforcement neural deep
    machine artificial intelligence transformer transformers encoder decoder embedding
    embeddings sequence sequences pretrained fine tuned tuning prompt prompts instruction
    instructions generate generated generative large language natural processing
    """.split()  # noqa: SIM905 - a block of prose words is easier to read and diff
)


# --- text hygiene -----------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Make recognised text legible, and free of characters that hide or reorder it.

    The same sanitiser :func:`jarvis.tools.pdf_worker.clean_text` applies to extracted text
    (a differential test keeps the two identical): control characters, format characters
    (zero-width and bidirectional overrides), surrogates, private-use and unassigned code
    points are removed; line endings are normalised; runs of blank lines are squeezed.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    kept: list[str] = []
    for char in text:
        if char in "\n\t" or char in _FORMAT_KEEP:
            kept.append(char)
        elif unicodedata.category(char) in _DROP_CATEGORIES:
            continue
        else:
            kept.append(char)
    cleaned = _TRAILING_SPACE.sub("\n", "".join(kept))
    return _BLANK_RUN.sub("\n\n", cleaned).strip()


def words_of(text: str) -> list[str]:
    """The alphabetic words of ``text``, lower-cased."""
    return [t.lower() for t in _TOKEN.findall(text)]


def alpha_ratio(text: str) -> float:
    """The share of non-space characters that are letters: near 1 for prose, low for noise."""
    solid = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in solid) / len(solid) if solid else 0.0


def common_ratio(text: str) -> tuple[float, int]:
    """(share of words of three letters or more that are ordinary English words, how many)."""
    tokens = [t for t in words_of(text) if len(t) >= 3]
    if not tokens:
        return 0.0, 0
    return sum(1 for t in tokens if t in _COMMON) / len(tokens), len(tokens)


def agreement(a: str, b: str) -> float:
    """How alike two readings of the same page are, as a word-sequence similarity in [0, 1]."""
    wa, wb = words_of(a), words_of(b)
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


# --- layout: from the engine's lines back to reading order ---------------------------------------


@dataclass(frozen=True)
class Line:
    """One line the engine recognised, with its box in pixels and its place in engine order."""

    text: str
    x: float
    y: float
    w: float
    h: float
    index: int = 0


def build_rows(lines: list[Line]) -> list[list[Line]]:
    """Group lines that sit on the same baseline into rows, top to bottom, left to right.

    The engine reads a table one *cell* at a time, column by column, so its own order is not the
    order a person reads it in. Regrouping by where the boxes are put every row back together.
    """
    if not lines:
        return []
    heights = sorted(line.h for line in lines)
    typical = heights[len(heights) // 2] or 1.0
    rows: list[list[Line]] = []
    current: list[Line] = []
    centre = 0.0
    for line in sorted(lines, key=lambda ln: (ln.y + ln.h / 2, ln.x)):
        middle = line.y + line.h / 2
        if current and abs(middle - centre) <= _ROW_TOLERANCE * max(line.h, 0.8 * typical):
            current.append(line)
            centre = (centre * (len(current) - 1) + middle) / len(current)
        else:
            if current:
                rows.append(sorted(current, key=lambda c: c.x))
            current, centre = [line], middle
    rows.append(sorted(current, key=lambda c: c.x))
    return rows


def _render_run(run: list[list[Line]], kinds: set[str]) -> list[str]:
    """One stretch of consecutive rows that each hold two or more cells."""
    if len(run) == 1:
        return ["  ".join(cell.text for cell in run[0])]        # side by side, once: no claim
    cell_words = [len(cell.text.split()) for row in run for cell in row]
    typical = statistics.median(cell_words)
    # Rows are "aligned" when most of them have the same number of cells: a table has a header
    # or a caption above it with fewer, and that must not stop the rows below being a table.
    counts = collections.Counter(len(row) for row in run)
    modal, frequency = counts.most_common(1)[0]
    aligned = frequency >= max(2, math.ceil(0.6 * len(run)))
    if aligned and typical >= 8 and frequency == len(run):
        # Long cells in aligned rows are columns of prose: read the left one to its end, then
        # the next -- not across, which would splice one sentence into another.
        kinds.add("columns")
        return [run[r][c].text for c in range(modal) for r in range(len(run))]
    if aligned:
        kinds.add("table")
        return ["  ".join(cell.text for cell in row) for row in run]
    if typical <= 6:
        kinds.add("rows")                     # pieces of one line the engine split: joined in order
        return ["  ".join(cell.text for cell in row) for row in run]
    kinds.add("mixed")                        # cannot tell: keep the engine's order, and say so
    return [cell.text for cell in sorted((c for row in run for c in row), key=lambda c: c.index)]


def assemble(lines: list[Line]) -> tuple[str, str, list[str]]:
    """The page's text in reading order, its layout kind, and the flags that layout earns.

    ``prose`` -- one column of lines, kept as the engine gave them. ``table`` -- aligned rows of
    short cells, rebuilt row by row. ``columns`` -- side-by-side prose, read column by column.
    ``rows`` -- lines the engine broke into pieces (code, a caption beside a heading), put back
    together left to right. ``mixed`` -- side-by-side text that is none of those, left in the
    engine's order and *flagged*: the reading order there is a guess, and the page says so.
    """
    lines = [ln for ln in lines if ln.text.strip()]
    if not lines:
        return "", "prose", []
    rows = build_rows(lines)
    out: list[str] = []
    kinds: set[str] = set()
    i = 0
    while i < len(rows):
        if len(rows[i]) == 1:
            out.append(rows[i][0].text)
            i += 1
            continue
        j = i
        while j < len(rows) and len(rows[j]) >= 2:
            j += 1
        out.extend(_render_run(rows[i:j], kinds))
        i = j
    layout = next((k for k in ("columns", "table", "mixed", "rows") if k in kinds), "prose")
    flags = [
        flag for kind, flag in (
            ("table", "table_layout"), ("columns", "multi_column"),
            ("mixed", "layout_uncertain"), ("rows", "rows_joined"),
        ) if kind in kinds
    ]
    return "\n".join(out), layout, flags


# --- the page: size, ink, orientation ---------------------------------------------------------


def png_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a PNG's header, or ``None`` if it is not one. Read before decoding,
    so an image larger than the budget is refused without ever being allocated."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def plan_render(
    width_pt: float, height_pt: float, dpi: int, max_pixels: int, max_dim: int
) -> tuple[float, bool] | None:
    """The resolution to draw a page at, and whether that is lower than asked; ``None`` if the
    page would have to be drawn too small to read.

    Sized from the page's *claimed* dimensions, so a file that says its page is 200 inches wide
    is drawn at a low resolution rather than allocated at a high one -- or refused.
    """
    if not (math.isfinite(width_pt) and math.isfinite(height_pt)):
        return None
    if width_pt <= 0 or height_pt <= 0:
        return None
    inches_w, inches_h = width_pt / 72.0, height_pt / 72.0
    effective = min(
        float(dpi),
        math.sqrt(max_pixels / (inches_w * inches_h)),
        max_dim / max(inches_w, inches_h),
    )
    if effective < MIN_DPI:
        return None
    return effective, effective < dpi - 0.5


def ink_stats(
    raw: bytes, width: int, height: int, boxes: list[tuple[float, float, float, float]]
) -> tuple[int, float | None]:
    """(dark pixels on the page, the share of them lying outside every recognised line).

    The second number is the figure indicator: ink that is not text. It is ``None`` for a page
    with too little ink to say anything, and it is an *indicator* -- padding and overlapping
    boxes make it approximate -- not a measurement of a figure's area.
    """
    dark = raw.translate(_DARK).count(1)
    if dark < FIGURE_MIN_INK_PIXELS:
        return dark, None
    inside = 0
    for x, y, w, h in boxes:
        x0, x1 = max(0, int(x) - 4), min(width, int(x + w) + 5)
        y0, y1 = max(0, int(y) - 4), min(height, int(y + h) + 5)
        if x1 <= x0 or y1 <= y0:
            continue
        for row in range(y0, y1):
            inside += raw[row * width + x0 : row * width + x1].translate(_DARK).count(1)
    return dark, max(0.0, (dark - min(inside, dark)) / dark)


def needs_orientation_check(
    words: int, dark_pixels: int, common: float, tokens: int, non_text: float | None = None
) -> bool:
    """Whether the upright reading looks wrong enough to try the page turned.

    A page turned a quarter either way reads as almost nothing -- or as a scatter of fragments --
    although it is full of ink, most of it outside anything the engine recognised; a page upside
    down reads as plenty of words that are not words. Ordinary pages, code pages and pages whose
    figure has a caption that reads as language do none of these, so they are not put through
    three more readings.
    """
    if dark_pixels < ORIENTATION_MIN_INK_PIXELS:
        return False
    if words < ORIENTATION_MIN_WORDS:
        return True
    if tokens >= IMPLAUSIBLE_MIN_TOKENS and common < IMPLAUSIBLE_COMMON:
        return True
    unread = non_text is not None and non_text >= ORIENTATION_UNREAD_INK
    return unread and common < ORIENTATION_PLAUSIBLE


def reads_as_language(common: float, tokens: int) -> bool:
    """Whether what was recognised is ordinary words -- so a page that was checked for its
    orientation and not turned can be said to be upright after all (a figure whose caption
    reads well), rather than flagged as unconfirmed."""
    return tokens >= ORIENTATION_MIN_TOKENS and common >= ORIENTATION_PLAUSIBLE


def choose_orientation(upright: float, turned: dict[int, float]) -> int | None:
    """The rotation to adopt, or ``None`` to keep the page as drawn.

    Only a turn whose text is *clearly* more like language than the upright reading is taken:
    a reading must be plausible on its own and beat the upright one by a margin, or the page
    stays as it was and is flagged -- never quietly re-ordered on a hunch.
    """
    if not turned:
        return None
    angle = max(turned, key=lambda a: turned[a])
    best = turned[angle]
    if best >= ROTATION_MIN_SCORE and best - upright >= ROTATION_MIN_GAIN:
        return angle
    return None


def page_flags(
    *,
    words: int,
    dark_pixels: int,
    non_text: float | None,
    common: float,
    tokens: int,
    stability: float | None,
    layout_flags: list[str],
    rotation: int,
    orientation_uncertain: bool,
    downscaled: bool,
) -> list[str]:
    """The warnings a page has earned, as stable codes the parent turns into sentences."""
    flags: list[str] = list(layout_flags)
    if dark_pixels < BLANK_INK_PIXELS and words == 0:
        flags.append("blank")
    elif words < LOW_TEXT_WORDS:
        flags.append("low_text")
    if non_text is not None and non_text >= FIGURE_HEAVY:
        flags.append("figure_heavy")
    elif non_text is not None and non_text >= FIGURE_PRESENT:
        flags.append("figure")
    if tokens >= IMPLAUSIBLE_MIN_TOKENS and common < IMPLAUSIBLE_COMMON and rotation == 0:
        flags.append("implausible")
    if stability is not None and stability < UNSTABLE_AGREEMENT:
        flags.append("unstable")
    if rotation:
        flags.append("rotated")
    if orientation_uncertain:
        flags.append("orientation_uncertain")
    if downscaled:
        flags.append("downscaled")
    return flags


# --- the Windows Runtime ------------------------------------------------------------------------


class _Windows:
    """The Windows Runtime calls this worker makes -- and no others. Imported here, when it runs."""

    def __init__(self, language: str) -> None:
        from winrt.windows.data.pdf import PdfDocument, PdfPageRenderOptions
        from winrt.windows.globalization import Language
        from winrt.windows.graphics.imaging import (
            BitmapAlphaMode,
            BitmapDecoder,
            BitmapPixelFormat,
            BitmapRotation,
            BitmapTransform,
            ColorManagementMode,
            ExifOrientationMode,
            SoftwareBitmap,
        )
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import (
            Buffer,
            DataReader,
            DataWriter,
            InMemoryRandomAccessStream,
        )

        self._m: dict[str, Any] = {
            "PdfDocument": PdfDocument, "PdfPageRenderOptions": PdfPageRenderOptions,
            "BitmapAlphaMode": BitmapAlphaMode, "BitmapDecoder": BitmapDecoder,
            "BitmapPixelFormat": BitmapPixelFormat, "BitmapRotation": BitmapRotation,
            "BitmapTransform": BitmapTransform, "ColorManagementMode": ColorManagementMode,
            "ExifOrientationMode": ExifOrientationMode, "SoftwareBitmap": SoftwareBitmap,
            "Buffer": Buffer, "DataReader": DataReader, "DataWriter": DataWriter,
            "InMemoryRandomAccessStream": InMemoryRandomAccessStream,
        }
        wanted = Language(language)
        engine = None
        if OcrEngine.is_language_supported(wanted):
            engine = OcrEngine.try_create_from_language(wanted)
        if engine is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            raise RuntimeError("no OCR recogniser is installed")
        self._engine = engine
        self.language = str(engine.recognizer_language.language_tag)
        self.max_dimension = int(OcrEngine.max_image_dimension)
        self._keep: list[Any] = []       # streams the document is still reading from
        self.scale: float | None = None  # output pixels per requested pixel (display scaling)

    async def _stream(self, data: bytes) -> Any:
        stream = self._m["InMemoryRandomAccessStream"]()
        writer = self._m["DataWriter"](stream)
        writer.write_bytes(data)
        await writer.store_async()
        await writer.flush_async()
        writer.detach_stream()          # else the writer closes the stream when it is collected
        stream.seek(0)
        return stream

    async def open(self, data: bytes) -> Any:
        stream = await self._stream(data)
        self._keep.append(stream)
        return await self._m["PdfDocument"].load_from_stream_async(stream)

    async def render(self, doc: Any, index: int, width: int) -> bytes:
        """The page as PNG bytes, ``width`` pixels wide before display scaling."""
        page = doc.get_page(index)
        try:
            options = self._m["PdfPageRenderOptions"]()
            options.destination_width = max(1, width)
            out = self._m["InMemoryRandomAccessStream"]()
            await page.render_with_options_to_stream_async(out, options)
            reader = self._m["DataReader"](out.get_input_stream_at(0))
            await reader.load_async(out.size)
            buf = bytearray(out.size)
            reader.read_bytes(buf)
            return bytes(buf)
        finally:
            page.close()

    async def calibrate(self, doc: Any, index: int) -> float:
        """Pixels drawn per pixel asked for. The renderer scales by the display's DPI setting
        (1.25 here), so the size to ask for is learned once, from a thumbnail, not assumed."""
        if self.scale is None:
            size = png_size(await self.render(doc, index, 96))
            scale = (size[0] / 96.0) if size else 1.0
            self.scale = scale if 0.25 <= scale <= 8.0 else 1.0
        return self.scale

    async def bitmap(self, png: bytes, turn: int = 0) -> Any:
        """A bitmap the engine can read, optionally turned ``turn`` degrees clockwise."""
        rotations = {
            0: self._m["BitmapRotation"].NONE,
            90: self._m["BitmapRotation"].CLOCKWISE90_DEGREES,
            180: self._m["BitmapRotation"].CLOCKWISE180_DEGREES,
            270: self._m["BitmapRotation"].CLOCKWISE270_DEGREES,
        }
        decoder = await self._m["BitmapDecoder"].create_async(await self._stream(png))
        transform = self._m["BitmapTransform"]()
        transform.rotation = rotations[turn]
        return await decoder.get_software_bitmap_transformed_async(
            self._m["BitmapPixelFormat"].BGRA8,
            self._m["BitmapAlphaMode"].IGNORE,
            transform,
            self._m["ExifOrientationMode"].IGNORE_EXIF_ORIENTATION,
            self._m["ColorManagementMode"].DO_NOT_COLOR_MANAGE,
        )

    async def recognise(self, bitmap: Any) -> list[Line]:
        result = await self._engine.recognize_async(bitmap)
        lines: list[Line] = []
        for index, line in enumerate(result.lines):
            rects = [word.bounding_rect for word in line.words]
            if not rects:
                continue
            x = min(r.x for r in rects)
            y = min(r.y for r in rects)
            lines.append(
                Line(str(line.text), x, y, max(r.x + r.width for r in rects) - x,
                     max(r.y + r.height for r in rects) - y, index)
            )
        return lines

    def gray(self, bitmap: Any) -> tuple[bytes, int, int]:
        """The bitmap as one byte per pixel, and its size."""
        converted = self._m["SoftwareBitmap"].convert(bitmap, self._m["BitmapPixelFormat"].GRAY8)
        width, height = int(converted.pixel_width), int(converted.pixel_height)
        buf = self._m["Buffer"](width * height)
        converted.copy_to_buffer(buf)
        return bytes(memoryview(buf)), width, height


# --- one page -----------------------------------------------------------------------------------


def _boxes(lines: list[Line]) -> list[tuple[float, float, float, float]]:
    return [(ln.x, ln.y, ln.w, ln.h) for ln in lines]


async def _read_at(win: _Windows, png: bytes, turn: int) -> tuple[list[Line], bytes, int, int]:
    bitmap = await win.bitmap(png, turn)
    lines = await win.recognise(bitmap)
    raw, width, height = win.gray(bitmap)
    return lines, raw, width, height


async def _read_page(
    win: _Windows, doc: Any, index: int, dpi: int, max_pixels: int
) -> tuple[str, dict[str, Any], int]:
    """(text, quality record, pixels drawn) for one page. Never raises for a page it cannot read."""
    number = index + 1
    record: dict[str, Any] = {
        "page": number, "words": 0, "chars": 0, "alpha": 0.0, "common": 0.0, "ink": 0.0,
        "non_text": None, "layout": "prose", "rotation": 0, "stability": None, "dpi": 0,
        "flags": [],
    }
    try:
        page = doc.get_page(index)
        try:
            width_pt = float(page.size.width) * 72.0 / 96.0
            height_pt = float(page.size.height) * 72.0 / 96.0
        finally:
            page.close()
        plan = plan_render(width_pt, height_pt, dpi, max_pixels, min(win.max_dimension, 10_000))
        if plan is None:
            record["flags"] = ["too_large"]
            return "", record, 0
        effective, downscaled = plan
        record["dpi"] = int(effective)
        scale = await win.calibrate(doc, index)
        png = await win.render(doc, index, round(width_pt * effective / 72.0 / scale))
        size = png_size(png)
        if size is None or size[0] * size[1] > max_pixels * 1.5:
            record["flags"] = ["too_large"]
            return "", record, 0
        pixels = size[0] * size[1]

        lines, raw, width, height = await _read_at(win, png, 0)
        text, layout, layout_flags = assemble(lines)
        common, tokens = common_ratio(text)
        dark, non_text = ink_stats(raw, width, height, _boxes(lines))

        rotation, uncertain = 0, False
        if needs_orientation_check(len(text.split()), dark, common, tokens, non_text):
            turned: dict[int, float] = {}
            trials: dict[int, tuple[list[Line], bytes, int, int]] = {}
            for angle in (90, 270, 180):
                trial = await _read_at(win, png, angle)
                trials[angle] = trial
                trial_common, trial_tokens = common_ratio(assemble(trial[0])[0])
                turned[angle] = trial_common if trial_tokens >= IMPLAUSIBLE_MIN_TOKENS else 0.0
            chosen = choose_orientation(common if tokens >= IMPLAUSIBLE_MIN_TOKENS else 0.0, turned)
            if chosen is None:
                uncertain = not reads_as_language(common, tokens)
            else:
                rotation = chosen
                lines, raw, width, height = trials[chosen]
                text, layout, layout_flags = assemble(lines)
                common, tokens = common_ratio(text)
                dark, non_text = ink_stats(raw, width, height, _boxes(lines))

        stability = None
        odd = common < 0.25 or layout != "prose" or alpha_ratio(text) < 0.85
        if tokens >= IMPLAUSIBLE_MIN_TOKENS and odd:
            # A page that reads oddly is read a second time at a lower resolution: if the two
            # readings differ, the page is marked unstable rather than trusted.
            lower = max(MIN_DPI, round(effective * 0.75))
            png2 = await win.render(doc, index, round(width_pt * lower / 72.0 / scale))
            lines2, _, _, _ = await _read_at(win, png2, rotation)
            stability = round(agreement(text, assemble(lines2)[0]), 3)

        text = clean_text(text)
        record.update(
            words=len(text.split()), chars=len(text), alpha=round(alpha_ratio(text), 3),
            common=round(common, 3), ink=round(dark / max(1, width * height), 4),
            non_text=None if non_text is None else round(non_text, 3), layout=layout,
            rotation=rotation, stability=stability,
            flags=page_flags(
                words=len(text.split()), dark_pixels=dark, non_text=non_text, common=common,
                tokens=tokens, stability=stability, layout_flags=layout_flags, rotation=rotation,
                orientation_uncertain=uncertain, downscaled=downscaled,
            ),
        )
        return text, record, pixels
    except MemoryError:
        raise
    except Exception:
        record["flags"] = ["unreadable"]
        return "", record, 0


# --- the document ---------------------------------------------------------------------------


def _error(code: str, page_count: int | None = None) -> dict[str, Any]:
    """A structured failure: a fixed code, never an exception's message, which may echo the file."""
    return {"status": "error", "code": code, "page_count": page_count}


def read_file(path: str, max_bytes: int) -> tuple[bytes | None, dict[str, Any] | None]:
    """The file's bytes, or the error to report. Every property the caller checked is checked
    again, so this is safe to run on its own."""
    if not os.path.isabs(path):
        return None, _error("not_file")
    try:
        info = os.stat(path)
    except OSError:
        return None, _error("not_file")
    if not stat.S_ISREG(info.st_mode):
        return None, _error("not_file")
    # The caller passes an already-resolved path. If resolving it *now* gives something else,
    # some part of it became a link after the sandbox checked it -- so refuse rather than
    # follow it out of the sandbox.
    if os.path.normcase(os.path.realpath(path)) != os.path.normcase(path):
        return None, _error("not_file")
    if info.st_size == 0:
        return None, _error("empty_file")
    if info.st_size > max_bytes:
        return None, _error("too_large")
    try:
        with open(path, "rb") as handle:
            data = handle.read(max_bytes + 1)
    except OSError:
        return None, _error("not_file")
    if len(data) > max_bytes:
        return None, _error("too_large")
    if b"%PDF-" not in data[:_HEADER_SCAN]:
        return None, _error("not_pdf")
    return data, None


async def _document(
    data: bytes, first: int, last: int, dpi: int, max_chars: int, max_doc_pages: int,
    max_pixels: int, max_total_pixels: int, language: str,
) -> dict[str, Any]:
    try:
        win = _Windows(language)
    except ImportError:
        return _error("dependency_missing")
    except Exception:
        return _error("no_engine")
    try:
        doc = await win.open(data)
        if bool(doc.is_password_protected):
            return _error("encrypted")
        page_count = int(doc.page_count)
    except Exception:
        return _error("encrypted" if b"/Encrypt" in data[-8192:] else "malformed")

    if page_count < 1:
        return _error("malformed", page_count)
    if page_count > max_doc_pages:
        return _error("too_many_pages", page_count)
    if first > page_count:
        return _error("bad_page_range", page_count)
    last = min(last, page_count)

    pages: list[list[Any]] = []
    quality: list[dict[str, Any]] = []
    remaining, spent = max_chars, 0
    truncated = page_cut = False
    delivered = first - 1
    next_page: int | None = None
    for number in range(first, last + 1):
        if quality and spent >= max_total_pixels:
            next_page, truncated = number, True          # the pixel budget for this call is used
            break
        text, record, pixels = await _read_page(win, doc, number - 1, dpi, max_pixels)
        if text and len(text) > remaining:
            truncated = True
            if pages:
                next_page = number                         # stop before a page that would be halved
                break
            text, page_cut = text[:remaining], True        # one page alone is over budget
            record["chars"] = len(text)
            record["words"] = len(text.split())
            record["flags"] = [*record["flags"], "cut"]
            pages.append([number, text])
            quality.append(record)
            delivered = number
            next_page = number + 1
            break
        spent += pixels
        remaining -= len(text)
        if text:
            pages.append([number, text])
        quality.append(record)
        delivered = number
    if next_page is None and delivered < page_count:
        next_page = delivered + 1
    if next_page is not None and next_page > page_count:
        next_page = None
    return {
        "status": "ok", "page_count": page_count, "first_page": first, "last_page": delivered,
        "pages": pages, "quality": quality, "truncated": truncated, "page_cut": page_cut,
        "next_page": next_page, "engine": win.language, "dpi": dpi,
    }


def run_ocr(
    path: str, *, first_page: int, last_page: int, dpi: int, max_chars: int, max_doc_pages: int,
    max_bytes: int, max_pixels: int, max_total_pixels: int, language: str,
) -> dict[str, Any]:
    """Recognise pages ``first_page``..``last_page`` of one PDF. Never raises for a bad *file*."""
    data, problem = read_file(path, max_bytes)
    if problem is not None or data is None:
        return problem or _error("internal")
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(
            _document(data, first_page, last_page, dpi, max_chars, max_doc_pages, max_pixels,
                      max_total_pixels, language)
        )
    except MemoryError:
        return _error("memory")
    except Exception:
        return _error("internal")


def _leave() -> NoReturn:
    """End the process now, with status 0, without running any DLL's shutdown code.

    The answer is already on stdout. The Windows Runtime's PDF renderer can fault while the
    process unloads it (an access violation, exit status 0xC0000005) even after ``os._exit``,
    which the parent would read as a crash and discard a good answer for. Terminating the
    process directly skips that shutdown; the parent still validates every byte it printed.
    """
    try:
        import _winapi

        _winapi.TerminateProcess(_winapi.GetCurrentProcess(), 0)
    except ImportError:  # not Windows: an ordinary hard exit
        pass
    os._exit(0)


def main(argv: list[str]) -> NoReturn:
    """Entry point when run as a script: arguments in, one JSON line out, then exit 0 at once."""
    try:
        path, language = argv[0], argv[9]
        first, last, dpi, max_chars, max_doc_pages, max_bytes, max_pixels, max_total = (
            int(v) for v in argv[1:9]
        )
        if min(first, last, dpi, max_chars, max_doc_pages, max_bytes, max_pixels, max_total) < 1:
            raise ValueError("limits must be positive")
        if last < first or not _LANGUAGE.match(language):
            raise ValueError("bad range or language")
    except (IndexError, ValueError):
        result = _error("bad_arguments")
    else:
        result = run_ocr(
            path, first_page=first, last_page=last, dpi=dpi, max_chars=max_chars,
            max_doc_pages=max_doc_pages, max_bytes=max_bytes, max_pixels=max_pixels,
            max_total_pixels=max_total, language=language,
        )
    # ASCII-only JSON: no dependence on the console's encoding, one line, nothing else.
    sys.stdout.write(json.dumps(result, ensure_ascii=True))
    sys.stdout.flush()
    _leave()


if __name__ == "__main__":  # pragma: no cover - exercised through the subprocess in tests
    main(sys.argv[1:])

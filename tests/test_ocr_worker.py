r"""The OCR worker's own logic, without the Windows Runtime.

    .venv\Scripts\python.exe -m pytest tests/test_ocr_worker.py -q

Everything here runs in the test process, and none of it may import ``winrt`` -- a process that
has loaded the Windows Runtime access-violates if onnxruntime is loaded after it, and this
suite loads onnxruntime. That is itself asserted below. What is covered is the part of the
worker that is *decisions*: the file checks that run before anything is drawn, the sizing that
keeps a page that claims to be a poster from being allocated, the row reconstruction, the
orientation and figure signals, the warnings a page earns, and the shape of the source itself
(what it imports and what it never calls).

The recogniser end of it -- real pages through the real engine -- is in ``tests/test_ocr_tool.py``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from jarvis.tools import ocr_worker as worker
from jarvis.tools import pdf_worker
from jarvis.tools.ocr_worker import Line
from tests.pdf_fixtures import text_pdf

WORKER_SOURCE = Path(worker.__file__).resolve()

_DEFAULTS: dict[str, Any] = {
    "first_page": 1,
    "last_page": 2,
    "dpi": 200,
    "max_chars": 10_000,
    "max_doc_pages": 100,
    "max_bytes": 5_000_000,
    "max_pixels": 12_000_000,
    "max_total_pixels": 48_000_000,
    "language": "en-US",
}


def _run(path: Path, **overrides: Any) -> dict[str, Any]:
    return worker.run_ocr(str(path), **{**_DEFAULTS, **overrides})


# =============================================================================================
# What the worker is allowed to be made of
# =============================================================================================


def test_importing_and_using_the_worker_loads_no_windows_runtime() -> None:
    assert not any(name == "winrt" or name.startswith("winrt.") for name in sys.modules)
    worker.assemble([Line("word", 0, 0, 10, 10)])
    worker.plan_render(595, 842, 200, 12_000_000, 10_000)
    assert not any(name == "winrt" or name.startswith("winrt.") for name in sys.modules)


def _imports(tree: ast.AST) -> tuple[set[str], set[str]]:
    """(modules imported at module level, modules imported anywhere else)."""
    top: set[str] = set()
    nested: set[str] = set()
    module_level = {id(n) for n in getattr(tree, "body", [])}
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        (top if id(node) in module_level else nested).update(n.split(".")[0] for n in names)
    return top, nested


def test_the_worker_imports_only_the_standard_library_and_takes_winrt_lazily() -> None:
    tree = ast.parse(WORKER_SOURCE.read_text("utf-8"))
    top, nested = _imports(tree)

    assert top <= {
        "__future__",
        "asyncio",
        "collections",
        "difflib",
        "json",
        "math",
        "os",
        "re",
        "stat",
        "statistics",
        "sys",
        "unicodedata",
        "dataclasses",
        "typing",
    }, top
    # Inside functions: only the Windows Runtime (once the engine is needed) and _winapi (to
    # end the process). Never the project, never onnxruntime, never anything that can talk out.
    assert nested <= {"winrt", "_winapi"}, nested
    assert not (
        {"jarvis", "onnxruntime", "socket", "subprocess", "urllib", "http", "ctypes"}
        & (top | nested)
    )


def test_the_worker_never_calls_anything_that_writes_starts_a_process_or_evaluates() -> None:
    tree = ast.parse(WORKER_SOURCE.read_text("utf-8"))
    # On ``os`` only: ``str.replace`` is an ordinary string method and not what is looked for.
    banned_os = {
        "system",
        "popen",
        "spawnl",
        "spawnv",
        "remove",
        "unlink",
        "rename",
        "replace",
        "mkdir",
        "makedirs",
        "rmdir",
        "removedirs",
        "chmod",
        "startfile",
        "putenv",
        "environ",
        "getenv",
    }
    banned_anywhere = {"write_text", "write_bytes", "touch", "unlink", "rmdir", "mkdir"}
    banned_names = {"eval", "exec", "compile", "__import__"}
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else ""
            # ``writer.write_bytes``: the Windows Runtime's DataWriter filling an in-memory stream.
            if owner == "writer":
                continue
            if node.attr in banned_anywhere or (owner == "os" and node.attr in banned_os):
                found.append(f"{node.attr} (line {node.lineno})")
        if isinstance(node, ast.Name) and node.id in banned_names:
            found.append(f"{node.id} (line {node.lineno})")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "open"
        ):
            mode = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(mode, ast.Constant) and mode.value == "rb"):
                found.append(f"open() not in 'rb' mode (line {node.lineno})")
    assert found == []


def test_the_worker_writes_exactly_one_thing_and_it_is_the_answer_on_stdout() -> None:
    source = WORKER_SOURCE.read_text("utf-8")

    assert source.count("sys.stdout.write(") == 1 and "print(" not in source
    assert "sys.stderr" not in source and "logging" not in source


# =============================================================================================
# Text hygiene: the same sanitiser as the text-layer reader
# =============================================================================================

_DIRTY = [
    "plain text",
    "zero\u200bwidth\u200c\u200dspace",
    "rtl\u202eoverride\u202c and \u2066isolate\u2069",
    "nul\x00 and bell\x07 and esc\x1b[31m",
    "crlf\r\nline\rbreak",
    "private\ue000use \U000f0000plane",
    "surrogate-ish \ud800 lone",
    "trailing   \nspaces \t\nhere",
    "a\n\n\n\n\nb",
    "  padded  ",
    "\ufeffbom and \u00adsoft hyphen",
    "caf\u00e9 \u00fcber na\u00efve",
    "",
]


@pytest.mark.parametrize("text", _DIRTY)
def test_clean_text_is_identical_to_the_text_layer_readers(text: str) -> None:
    assert worker.clean_text(text) == pdf_worker.clean_text(text)


def test_clean_text_removes_what_hides_or_reorders_text() -> None:
    cleaned = worker.clean_text("a\u202eb\u200bc\x00d\ue000e")

    assert cleaned == "abcde"
    assert worker.clean_text("x\r\ny\r\n\n\n\nz") == "x\ny\n\nz"


# =============================================================================================
# Signals about a reading
# =============================================================================================


def test_words_and_ratios() -> None:
    assert worker.words_of("The Quick, brown fox-jumps 42!") == [
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
    ]
    assert worker.alpha_ratio("abc 123") == pytest.approx(0.5)
    assert worker.alpha_ratio("") == 0.0
    assert worker.alpha_ratio("   \n") == 0.0
    ratio, count = worker.common_ratio("the model and the data are here xqzv")
    assert count == 8 and ratio == pytest.approx(7 / 8)
    assert worker.common_ratio("a an of") == (0.0, 0)  # words under three letters do not count
    assert worker.common_ratio("zxqv wjkl") == (0.0, 2)


def test_ordinary_prose_scores_high_and_gibberish_scores_low() -> None:
    prose = "the retrieval model selects passages that are relevant to the question " * 3
    noise = "xqz wvk plm jrt ghd bnc zzk qqw mmn ttp " * 5

    assert worker.common_ratio(prose)[0] > 0.5
    assert worker.common_ratio(noise)[0] == 0.0


def test_agreement_between_two_readings() -> None:
    assert worker.agreement("one two three", "one two three") == 1.0
    assert worker.agreement("", "") == 1.0
    assert worker.agreement("one two", "") == 0.0
    assert 0.0 < worker.agreement("one two three four", "one two tree four") < 1.0
    assert worker.agreement("alpha beta", "gamma delta") == 0.0


# =============================================================================================
# From the engine's lines back to reading order
# =============================================================================================


def _row(y: float, *cells: tuple[float, str], h: float = 12.0, start: int = 0) -> list[Line]:
    return [Line(text, x, y, 8 * len(text), h, start + i) for i, (x, text) in enumerate(cells)]


def test_a_single_column_of_lines_is_prose_in_the_engines_order() -> None:
    lines = [Line("first line", 10, 10, 200, 12, 0), Line("second line", 10, 30, 200, 12, 1)]

    text, layout, flags = worker.assemble(lines)

    assert (text, layout, flags) == ("first line\nsecond line", "prose", [])


def test_nothing_recognised_is_nothing() -> None:
    assert worker.assemble([]) == ("", "prose", [])
    assert worker.assemble([Line("   ", 0, 0, 5, 5)]) == ("", "prose", [])
    assert worker.build_rows([]) == []


def test_a_table_the_engine_read_cell_by_cell_is_put_back_row_by_row() -> None:
    # The engine returns column 1 top to bottom, then column 2 ... -- not a person's reading order.
    header = ("Model", "Size", "Licence")
    body = [("Alpha", "7B", "Open"), ("Beta", "13B", "Open"), ("Gamma", "70B", "Restricted")]
    rows = [header, *body]
    columns = (10.0, 150.0, 260.0)
    lines = [
        Line(rows[r][c], columns[c], 20.0 + 24 * r, 60, 12, c * len(rows) + r)
        for c in range(3)
        for r in range(len(rows))
    ]

    text, layout, flags = worker.assemble(lines)

    assert layout == "table" and flags == ["table_layout"]
    assert text.split("\n") == ["  ".join(r) for r in rows]


def test_a_header_with_fewer_cells_does_not_stop_the_rows_below_being_a_table() -> None:
    lines = [
        *_row(10, (10, "Table of results")),
        *_row(40, (10, "Name"), (150, "Value"), start=1),
        *_row(64, (10, "alpha"), (150, "1"), start=3),
        *_row(88, (10, "beta"), (150, "2"), start=5),
    ]

    text, layout, _ = worker.assemble(lines)

    assert layout == "table"
    assert text.split("\n") == ["Table of results", "Name  Value", "alpha  1", "beta  2"]


def test_two_columns_of_prose_are_read_one_after_the_other_not_spliced() -> None:
    left = [
        "the first column reads down the page and then carries on",
        "with its own sentence for a while longer today",
        "until the column finally comes to an end somewhere below",
    ]
    right = [
        "the second column has entirely other words in every row",
        "that must never be spliced into the first one at all",
        "and it also ends after just three lines of its own text",
    ]
    lines = [
        *(Line(t, 10, 20.0 + 20 * i, 240, 12, i) for i, t in enumerate(left)),
        *(Line(t, 300, 20.0 + 20 * i, 240, 12, 3 + i) for i, t in enumerate(right)),
    ]

    text, layout, flags = worker.assemble(lines)

    assert layout == "columns" and flags == ["multi_column"]
    assert text.split("\n") == left + right


def test_pieces_of_one_line_the_engine_split_are_joined_left_to_right() -> None:
    # Rows with different numbers of short pieces: not a table, and not columns of prose.
    lines = [
        *_row(10, (10, "def"), (60, "f(x):")),
        *_row(30, (10, "return"), (90, "x"), (120, "+ 1"), start=2),
    ]

    text, layout, flags = worker.assemble(lines)

    assert layout == "rows" and flags == ["rows_joined"]
    assert text.split("\n") == ["def  f(x):", "return  x  + 1"]


def test_side_by_side_text_of_no_recognisable_shape_is_left_in_engine_order_and_flagged() -> None:
    long = "a long remark with quite a few words in it that goes on"
    lines = [
        *_row(10, (10, long + " one"), (350, long + " two")),
        *_row(40, (10, long + " three"), (250, long + " four"), (480, long + " five"), start=2),
        *_row(70, (10, long + " six"), (350, long + " seven"), start=5),
        *_row(100, (10, "x"), (100, "y"), (200, "z"), (300, long + " eight"), start=7),
    ]

    text, layout, flags = worker.assemble(lines)

    assert layout == "mixed" and flags == ["layout_uncertain"]
    assert text.split("\n")[0].endswith("one")  # the engine's own order, not a guess


def test_one_row_of_two_cells_is_a_single_row_with_no_claim_made() -> None:
    text, layout, flags = worker.assemble(_row(10, (10, "left"), (200, "right")))

    assert (text, layout, flags) == ("left  right", "prose", [])


def test_rows_are_grouped_by_baseline_and_sorted_top_to_bottom_left_to_right() -> None:
    lines = [Line("b", 100, 52, 10, 12), Line("c", 10, 100, 10, 12), Line("a", 10, 50, 10, 12)]

    rows = worker.build_rows(lines)

    assert [[c.text for c in row] for row in rows] == [["a", "b"], ["c"]]


# =============================================================================================
# Sizing: what a page is drawn at
# =============================================================================================


def test_png_size_reads_the_header_without_decoding() -> None:
    header = (
        b"\x89PNG\r\n\x1a\n"
        + (13).to_bytes(4, "big")
        + b"IHDR"
        + (640).to_bytes(4, "big")
        + (480).to_bytes(4, "big")
    )

    assert worker.png_size(header) == (640, 480)
    assert worker.png_size(header[:20]) is None
    assert worker.png_size(b"\xff\xd8\xff" + header[3:]) is None
    assert worker.png_size(header.replace(b"IHDR", b"IDAT")) is None
    assert worker.png_size(b"") is None


def test_an_ordinary_page_is_drawn_at_the_requested_resolution() -> None:
    assert worker.plan_render(595, 842, 200, 12_000_000, 10_000) == (200.0, False)


def test_a_larger_page_is_drawn_smaller_to_stay_inside_the_pixel_budget() -> None:
    plan = worker.plan_render(1191, 1684, 200, 12_000_000, 10_000)  # A2

    assert plan is not None
    dpi, lowered = plan
    assert lowered and 96 <= dpi < 200
    pixels = (1191 / 72 * dpi) * (1684 / 72 * dpi)
    assert pixels <= 12_000_000 * 1.001


def test_a_page_that_claims_to_be_a_poster_is_refused_not_allocated() -> None:
    assert worker.plan_render(14_400, 14_400, 200, 12_000_000, 10_000) is None  # 200 inches square


def test_the_longest_side_is_capped_too() -> None:
    assert worker.plan_render(72 * 500, 72, 200, 10**12, 10_000) is None  # 500 in x 1 in


@pytest.mark.parametrize(
    ("w", "h"),
    [
        (0, 842),
        (595, 0),
        (-1, 842),
        (595, -5),
        (float("nan"), 842),
        (595, float("inf")),
        (float("-inf"), 1),
    ],
)
def test_a_page_with_no_sane_size_is_refused(w: float, h: float) -> None:
    assert worker.plan_render(w, h, 200, 12_000_000, 10_000) is None


def test_the_smallest_legible_resolution_is_the_floor() -> None:
    # A square page of side s inches is drawn at sqrt(pixels) / s dpi; 96 dpi is reached at:
    edge_pt = (12_000_000**0.5 / worker.MIN_DPI) * 72

    assert worker.plan_render(edge_pt * 0.99, edge_pt * 0.99, 200, 12_000_000, 10_000) is not None
    assert worker.plan_render(edge_pt * 1.01, edge_pt * 1.01, 200, 12_000_000, 10_000) is None


# =============================================================================================
# Ink, figures and blank pages
# =============================================================================================


def _grey(width: int, height: int, boxes: list[tuple[int, int, int, int]]) -> bytes:
    """A white page with black rectangles (x, y, w, h)."""
    canvas = bytearray(b"\xff" * (width * height))
    for x, y, w, h in boxes:
        for row in range(y, y + h):
            canvas[row * width + x : row * width + x + w] = b"\x00" * w
    return bytes(canvas)


def test_a_page_with_almost_no_ink_has_no_figure_measure() -> None:
    raw = _grey(200, 200, [(10, 10, 10, 10)])

    assert worker.ink_stats(raw, 200, 200, []) == (100, None)
    assert worker.ink_stats(bytes([255] * 40_000), 200, 200, []) == (0, None)


def test_ink_inside_recognised_text_is_not_a_figure() -> None:
    raw = _grey(400, 400, [(20, 20, 200, 40)])

    dark, non_text = worker.ink_stats(raw, 400, 400, [(20.0, 20.0, 200.0, 40.0)])

    assert dark == 8000 and non_text == 0.0


def test_ink_no_text_accounts_for_is_reported_as_a_share_of_the_ink() -> None:
    raw = _grey(400, 400, [(20, 20, 100, 40), (20, 200, 200, 100)])  # text-like block + a big block

    dark, non_text = worker.ink_stats(raw, 400, 400, [(20.0, 20.0, 100.0, 40.0)])

    assert dark == 4000 + 20000
    assert non_text == pytest.approx(20000 / 24000, abs=0.03)


def test_boxes_outside_the_page_are_ignored_not_indexed() -> None:
    raw = _grey(100, 100, [(0, 0, 100, 60)])

    dark, non_text = worker.ink_stats(
        raw, 100, 100, [(500.0, 500.0, 10.0, 10.0), (-50.0, -50.0, 5.0, 5.0)]
    )

    assert dark == 6000 and non_text == 1.0


# =============================================================================================
# Orientation
# =============================================================================================


def test_an_ordinary_page_is_not_put_through_the_turned_readings() -> None:
    assert not worker.needs_orientation_check(
        words=180, dark_pixels=80_000, common=0.7, tokens=150, non_text=0.0
    )


def test_a_page_full_of_ink_that_reads_as_almost_nothing_is_tried_turned() -> None:
    assert worker.needs_orientation_check(
        words=2, dark_pixels=60_000, common=0.0, tokens=0, non_text=0.9
    )


def test_a_page_with_little_ink_is_never_tried_turned() -> None:
    assert not worker.needs_orientation_check(
        words=0, dark_pixels=5_000, common=0.0, tokens=0, non_text=None
    )


def test_plenty_of_words_that_are_not_words_is_tried_turned() -> None:
    assert worker.needs_orientation_check(
        words=90, dark_pixels=90_000, common=0.02, tokens=80, non_text=0.0
    )


def test_a_scatter_of_fragments_with_most_ink_unread_is_tried_turned() -> None:
    """The page laid on its side reads as dozens of fragments, so 'few words' does not catch it."""
    assert worker.needs_orientation_check(
        words=37, dark_pixels=90_000, common=0.0, tokens=10, non_text=0.88
    )


def test_a_figure_whose_caption_reads_as_language_is_not_tried_turned_on_ink_alone() -> None:
    assert not worker.needs_orientation_check(
        words=40, dark_pixels=90_000, common=0.6, tokens=25, non_text=0.9
    )


@pytest.mark.parametrize(
    ("upright", "turned", "expected"),
    [
        (0.0, {90: 0.05, 270: 0.71, 180: 0.02}, 270),
        (0.10, {90: 0.60, 270: 0.30, 180: 0.20}, 90),
        (0.30, {90: 0.45, 270: 0.0, 180: 0.0}, None),  # not enough better than upright
        (0.0, {90: 0.30, 270: 0.20, 180: 0.10}, None),  # not plausible by itself
        (0.0, {90: 0.35, 270: 0.0, 180: 0.0}, 90),  # exactly at both thresholds: adopted
        (0.0, {90: 0.349, 270: 0.0, 180: 0.0}, None),
        (0.16, {90: 0.35, 270: 0.0, 180: 0.0}, None),  # gain of 0.19
        (0.0, {}, None),
    ],
)
def test_a_turn_is_adopted_only_if_it_is_plausible_and_clearly_better(
    upright: float, turned: dict[int, float], expected: int | None
) -> None:
    assert worker.choose_orientation(upright, turned) == expected


def test_reads_as_language_needs_enough_ordinary_words() -> None:
    assert worker.reads_as_language(0.9, 5)
    assert not worker.reads_as_language(0.9, 2)
    assert not worker.reads_as_language(0.1, 40)
    assert worker.reads_as_language(worker.ORIENTATION_PLAUSIBLE, worker.ORIENTATION_MIN_TOKENS)


# =============================================================================================
# The warnings a page earns
# =============================================================================================


def _flags(**overrides: Any) -> list[str]:
    base: dict[str, Any] = {
        "words": 150,
        "dark_pixels": 50_000,
        "non_text": 0.0,
        "common": 0.7,
        "tokens": 120,
        "stability": None,
        "layout_flags": [],
        "rotation": 0,
        "orientation_uncertain": False,
        "downscaled": False,
    }
    return worker.page_flags(**{**base, **overrides})


def test_an_ordinary_page_earns_no_warning() -> None:
    assert _flags() == []


def test_blank_and_low_text_are_distinguished() -> None:
    assert _flags(words=0, dark_pixels=10, non_text=None, common=0.0, tokens=0) == ["blank"]
    assert _flags(words=0, dark_pixels=5_000, non_text=0.9, common=0.0, tokens=0) == [
        "low_text",
        "figure_heavy",
    ]
    assert _flags(words=19, tokens=15) == ["low_text"]
    assert _flags(words=20, tokens=15) == []


def test_figures_are_graded() -> None:
    assert "figure_heavy" in _flags(non_text=0.25)
    assert "figure" in _flags(non_text=0.05) and "figure_heavy" not in _flags(non_text=0.05)
    assert "figure" not in _flags(non_text=0.049)
    assert _flags(non_text=None) == []


def test_implausible_text_is_flagged_unless_the_page_was_turned() -> None:
    assert "implausible" in _flags(common=0.05, tokens=60)
    assert "implausible" not in _flags(common=0.05, tokens=10)
    assert "implausible" not in _flags(common=0.05, tokens=60, rotation=180)


def test_instability_rotation_and_downscaling_are_reported() -> None:
    flags = _flags(
        stability=0.5,
        rotation=90,
        orientation_uncertain=True,
        downscaled=True,
        layout_flags=["table_layout"],
    )

    assert flags == ["table_layout", "unstable", "rotated", "orientation_uncertain", "downscaled"]
    assert "unstable" not in _flags(stability=0.9)
    assert "unstable" in _flags(stability=0.899)


# =============================================================================================
# The file, checked again inside the worker
# =============================================================================================


def test_a_pdf_is_read_into_memory_once(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(text_pdf(["hello"]))

    data, problem = worker.read_file(str(path.resolve()), 5_000_000)

    assert problem is None and data == path.read_bytes()


def test_junk_before_the_header_is_tolerated_but_only_a_little(tmp_path: Path) -> None:
    ok, bad = tmp_path / "ok.pdf", tmp_path / "bad.pdf"
    ok.write_bytes(b"junk" * 100 + b"%PDF-1.7\nrest")
    bad.write_bytes(b"junk" * 400 + b"%PDF-1.7\nrest")

    assert worker.read_file(str(ok.resolve()), 5_000_000)[1] is None
    assert worker.read_file(str(bad.resolve()), 5_000_000)[1] == worker._error("not_pdf")


@pytest.mark.parametrize(
    ("build", "code"),
    [
        (lambda p: p.write_bytes(b""), "empty_file"),
        (lambda p: p.write_bytes(b"not a pdf at all"), "not_pdf"),
        (lambda p: p.write_bytes(b"%PDF-1.7\n" + b"x" * 5000), "too_large"),
    ],
    ids=["empty", "not-pdf", "too-large"],
)
def test_a_file_that_is_not_a_readable_pdf_is_a_coded_failure(
    tmp_path: Path, build: Any, code: str
) -> None:
    path = tmp_path / "f.pdf"
    build(path)

    assert worker.read_file(str(path.resolve()), 4096) == (None, worker._error(code))


def test_a_relative_path_a_missing_file_and_a_folder_are_refused(tmp_path: Path) -> None:
    (tmp_path / "folder.pdf").mkdir()

    assert worker.read_file("relative.pdf", 100)[1] == worker._error("not_file")
    assert worker.read_file(str((tmp_path / "missing.pdf").resolve()), 100)[1] == worker._error(
        "not_file"
    )
    assert worker.read_file(str((tmp_path / "folder.pdf").resolve()), 100)[1] == worker._error(
        "not_file"
    )


def test_a_path_that_is_not_its_own_real_path_is_refused_as_a_late_link(tmp_path: Path) -> None:
    """The caller passes a resolved path. If resolving it *now* gives something else, some part of
    it became a link after the sandbox looked, and the worker will not follow it."""
    from tests.pdf_fixtures import make_directory_link

    target = tmp_path / "outside"
    target.mkdir()
    (target / "doc.pdf").write_bytes(text_pdf(["x"]))
    link = tmp_path / "link"
    if not make_directory_link(link, target):
        pytest.skip("cannot create a directory link here")

    assert worker.read_file(str(link / "doc.pdf"), 5_000_000)[1] == worker._error("not_file")
    assert worker.read_file(str((target / "doc.pdf").resolve()), 5_000_000)[1] is None


def test_run_ocr_reports_file_problems_without_starting_the_engine(tmp_path: Path) -> None:
    empty = tmp_path / "e.pdf"
    empty.write_bytes(b"")

    assert _run(empty) == worker._error("empty_file")
    assert _run(tmp_path / "missing.pdf") == worker._error("not_file")
    assert not any(name.startswith("winrt") for name in sys.modules)


def test_the_worker_error_shape_carries_a_code_and_never_a_message() -> None:
    assert worker._error("malformed", 4) == {
        "status": "error",
        "code": "malformed",
        "page_count": 4,
    }


# =============================================================================================
# As a program: arguments in, one line out
# =============================================================================================


def _launch(*args: str) -> subprocess.CompletedProcess[bytes]:
    env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "TEMP": os.environ.get("TEMP", "")}
    return subprocess.run(
        [sys.executable, "-I", "-B", str(WORKER_SOURCE), *args],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["only-a-path"],
        ["p", "1", "2", "200", "1000", "100", "1000", "1000", "1000"],  # no language
        ["p", "x", "2", "200", "1000", "100", "1000", "1000", "1000", "en-US"],  # not a number
        ["p", "0", "2", "200", "1000", "100", "1000", "1000", "1000", "en-US"],  # zero limit
        ["p", "3", "2", "200", "1000", "100", "1000", "1000", "1000", "en-US"],  # last < first
        ["p", "1", "2", "200", "1000", "100", "1000", "1000", "1000", "not a language"],
        ["p", "1", "2", "200", "1000", "100", "1000", "1000", "1000", "en-US; calc"],
        ["p", "1", "2", "-5", "1000", "100", "1000", "1000", "1000", "en-US"],
    ],
    ids=[
        "none",
        "path-only",
        "no-language",
        "nan",
        "zero",
        "reversed",
        "bad-lang",
        "injected-lang",
        "negative",
    ],
)
def test_bad_arguments_are_a_coded_answer_not_a_traceback(args: list[str]) -> None:
    done = _launch(*args)

    assert done.returncode == 0 and done.stderr == b""
    assert json.loads(done.stdout) == {
        "status": "error",
        "code": "bad_arguments",
        "page_count": None,
    }


def test_a_missing_file_as_a_program_is_one_json_line_and_exit_zero(tmp_path: Path) -> None:
    done = _launch(
        str((tmp_path / "nothing.pdf").resolve()),
        "1",
        "1",
        "200",
        "1000",
        "100",
        "1000",
        "1000",
        "1000",
        "en-US",
    )

    assert done.returncode == 0
    assert done.stdout.count(b"\n") == 0
    assert json.loads(done.stdout) == worker._error("not_file")
    assert done.stdout.isascii()

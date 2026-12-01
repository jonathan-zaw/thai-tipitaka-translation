"""Draw one Volume 9 page from its category, not from a contents-or-scripture guess.

``translation_pdf.py`` still draws a confirmed contents list and a
scripture page. This module chooses that path, or one of the other
layouts, from the classifier category and the relationship strategy.
A missing English draft stays in page order and is not marked complete.
No model is called, and no combined book is written.

Blank pages
-----------
The batch stores a blank page as a review record. It does not insert
that page into a combined PDF, because this project does not assemble
one. That volume rule is undecided, so this module does not build a
book and does not change an existing book's pagination.

When the caller asks for this page by itself and the page has no source
lines, the file is one empty sheet. The sheet keeps a position the
caller can use later. ``translation_complete`` stays false.

When a page labeled blank still has source lines, those lines are drawn
and are not dropped. An empty sheet would hide them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import pymupdf

from collection_batch import PROTECTED_PATHS, PROJECT_ROOT
from nonscripture_package import NonScriptureEntry, NonScripturePackage
from nonscripture_review import attribute_class, parse_nonscripture_response
from page_classifier import BLANK, CANONICAL, CHART, FRONT_MATTER, INDEX as INDEX_CATEGORY, OTHER, TOC
from page_layout import PageLayout, measure_page_geometry
from paragraph_pairing import PagePairing, english_lines, pair_prose_page, prose_items
from page_relationships import (
    ABBREVIATIONS,
    COMMITTEE,
    CONTENTS,
    FOLLOWING_NAME_ROW,
    INDEX,
    LayoutRelationship,
    PageColumnMeasure,
    SAME_ROW,
    measure_page_columns,
)
from page_strategy import BLANK_STRATEGY, CHART_STRATEGY, FRONT_MATTER_STRATEGY
from pali_romanizer import normalize_roman_pali, romanize_abbreviation_token, thai_pali_to_roman
from translation_pdf import (
    MARGIN_BOTTOM,
    MARGIN_LEFT,
    MARGIN_RIGHT,
    MARGIN_TOP,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    PDF_REPLACEMENTS,
    THAI_DIGITS,
    PdfBlock,
    _dropped_characters,
    _page_number_on_right,
    bold_font_path,
    font_path_for,
    SHEET_SIZES,
    layout_blocks,
    write_translation_pdf,
)


SCRIPTURE = "scripture"
CONTENTS_LAYOUT = "contents"
CONTENTS_UNCONFIRMED = "contents_unconfirmed"
FRONT_LAYOUT = "front_matter"
BLANK_LAYOUT = "blank"
ABBREVIATIONS_LAYOUT = "abbreviations"
INDEX_LAYOUT = "index"
COMMITTEE_LAYOUT = "committee"
UNKNOWN_LAYOUT = "unknown"
CHART_LAYOUT = "chart"

_CONFIRMED_STRATEGIES = {
    CONTENTS: CONTENTS_LAYOUT,
    ABBREVIATIONS: ABBREVIATIONS_LAYOUT,
    INDEX: INDEX_LAYOUT,
    COMMITTEE: COMMITTEE_LAYOUT,
}
_PAIRED_LAYOUTS = frozenset({ABBREVIATIONS_LAYOUT, INDEX_LAYOUT, COMMITTEE_LAYOUT})
_LEGACY_LAYOUTS = frozenset({SCRIPTURE, CONTENTS_LAYOUT})

UNTRANSLATED_NOTICE = "No English translation is stored for this page."
PARTIAL_NOTICE = "Some English lines are missing."
UNCONFIRMED_NOTICE = "This layout is unconfirmed. Lines are not paired."
MISSING_PACKAGE_NOTICE = (
    "This layout needs its structural package. "
    "The text was not drawn as a scripture page or a contents list."
)
BLANK_PAGE_POLICY = (
    "A blank page stays in page order. No combined Volume 9 PDF is written here, "
    "and the current batch has no rule for a blank sheet inside such a book. "
    "A request for this page alone writes one empty sheet when the page has no source lines. "
    "That sheet is not a completed translation. "
    "Source lines on a page labeled blank are drawn rather than dropped."
)

_EXTRA_PROTECTED = (
    PROJECT_ROOT / "data" / "output" / "english",
    PROJECT_ROOT / "data" / "output" / "context_tests",
    PROJECT_ROOT / "data" / "output" / "experiments" / "page_0077",
    PROJECT_ROOT / "data" / "output" / "gemini_tests",
)


@dataclass(frozen=True)
class FlowRow:
    """One drawn row. ``cells`` is a same-row committee line.

    ``edges`` is the source page's column starts, in source points, plus
    the right edge of that column run. An imprint row uses them. Other
    rows leave the field empty and keep the drawer's own widths.
    """

    kind: str
    left: str = ""
    right: str = ""
    flag: str = ""
    cells: tuple[str, ...] = ()
    edges: tuple[float, ...] = ()


@dataclass(frozen=True)
class PageRender:
    """How one PDF page was classified for drawing.

    ``translation_complete`` is true only when the English for this layout
    was supplied and a PDF was written. It does not mean the English says
    what the Thai says.
    """

    pdf_page: int
    layout: str
    status: str
    translation_complete: bool
    occupies_position: bool
    note: str
    path: Path | None = None
    rows: tuple[FlowRow, ...] = ()
    legacy_blocks: tuple[PdfBlock, ...] = ()
    certifies_semantic_accuracy: bool = False
    model_called: bool = False
    pairing: PagePairing | None = None

    def __post_init__(self) -> None:
        if self.certifies_semantic_accuracy:
            raise ValueError("A page drawing does not certify translation accuracy")
        if self.model_called:
            raise ValueError("The page renderer does not call a model")
        if not self.occupies_position:
            raise ValueError("A classified page stays in page order")
        if self.translation_complete and self.status != "rendered":
            raise ValueError("Only a rendered page with English can be marked complete")
        if self.translation_complete and self.path is None:
            raise ValueError("A complete page has a written PDF")


def select_render_layout(
    *,
    category: str | None = None,
    strategy: str | None = None,
    confirmed: bool = False,
    reason: str | None = None,
) -> str:
    """Choose a layout from the category and the strategy.

    Canonical scripture wins, as it does in ``select_page_strategy``.
    A confirmed relationship pattern then wins over the shared index
    category. Front matter and blank pages do not become a contents list
    or a scripture page. An index page with no confirmed pattern stays
    unknown, because that category covers both abbreviations and the
    subject index. A committee or degree-credit reason names the committee
    list. A chart category names the chart.
    """
    if category == CANONICAL:
        return SCRIPTURE
    if confirmed and strategy in _CONFIRMED_STRATEGIES:
        return _CONFIRMED_STRATEGIES[strategy]
    if strategy == FRONT_MATTER_STRATEGY or category == FRONT_MATTER:
        return FRONT_LAYOUT
    if strategy == BLANK_STRATEGY or category == BLANK:
        return BLANK_LAYOUT
    if strategy == CHART_STRATEGY or category == CHART:
        return CHART_LAYOUT
    if strategy == CONTENTS or category == TOC:
        return CONTENTS_UNCONFIRMED
    if strategy in {ABBREVIATIONS, INDEX, COMMITTEE}:
        return f"{strategy}_unconfirmed"
    if category == OTHER and _committee_list_reason(reason):
        return f"{COMMITTEE}_unconfirmed"
    if category in {INDEX_CATEGORY, OTHER}:
        return UNKNOWN_LAYOUT
    return UNKNOWN_LAYOUT


def _committee_list_reason(reason: str | None) -> bool:
    """A credits list stays in the other category and still names its layout."""
    if not reason:
        return False
    return reason.startswith("committee/credits") or reason.startswith("person/degree credits")


def order_page_renders(renders: tuple[PageRender, ...] | list[PageRender]) -> tuple[PageRender, ...]:
    """Return every page, including blank and untranslated pages, in page order."""
    pages = [item.pdf_page for item in renders]
    if len(pages) != len(set(pages)):
        raise ValueError("A page number appears more than once")
    return tuple(sorted(renders, key=lambda item: item.pdf_page))


def render_classified_page(
    *,
    pdf_page: int,
    category: str | None = None,
    strategy: str | None = None,
    confirmed: bool = False,
    english: str | None = None,
    package: NonScripturePackage | None = None,
    relationships: tuple[LayoutRelationship, ...] = (),
    heading_line_ids: tuple[str, ...] = (),
    destination: Path | None = None,
    source_layout: PageLayout | None = None,
    source_thai: str = "",
    reason: str | None = None,
    use_pairing: bool = False,
) -> PageRender:
    """Draw one page, or describe it when no destination is given.

    ``heading_line_ids`` marks a front-matter line as a heading only when
    the caller already knows that line from structure. A short line is not
    promoted on its own. ``source_layout`` supplies the measured columns
    of the source page. The drawing follows those edges when they exist.
    On a front-matter page those edges are used when the lines form an
    imprint: short labels, values on the same row, and wrapped value
    lines that stay in the value column. A saved draft line replaces one
    of those cells only when its number tokens, after Thai digits are
    normalized, belong to that cell and to no other cell or draft line.
    Any other cell keeps its source text. A volume-title page is a stack
    of centered lines with one open gap before the commemorative lines.
    The same number-token rule is the only draft match. Any other
    front-matter page keeps its paragraph drawing. ``source_thai`` is
    forwarded to the
    contents and scripture drawer so that drawer can keep its existing
    source-order rules.
    """
    if destination is not None:
        _refuse_protected(Path(destination))
    columns = measure_page_columns(source_layout) if source_layout is not None else None
    layout = select_render_layout(
        category=category, strategy=strategy, confirmed=confirmed, reason=reason
    )
    if layout == UNKNOWN_LAYOUT:
        return _unknown(pdf_page, destination)
    if layout == CHART_LAYOUT:
        return _chart_page(pdf_page, source_layout, destination)
    if layout in _LEGACY_LAYOUTS:
        return _legacy_page(pdf_page, layout, english, destination, source_thai)
    if layout == BLANK_LAYOUT:
        return _blank_page(pdf_page, package, english, destination)
    if layout == FRONT_LAYOUT:
        return _front_matter_page(
            pdf_page,
            english,
            package,
            heading_line_ids,
            destination,
            source_layout,
            use_pairing,
        )
    if layout == CONTENTS_UNCONFIRMED or layout.endswith("_unconfirmed"):
        return _unconfirmed_page(pdf_page, layout, english, package, destination)
    if layout in _PAIRED_LAYOUTS:
        package = _package_in_reading_order(package, source_layout)
        return _paired_page(
            pdf_page, layout, package, relationships, english, destination, columns, source_layout
        )
    return _unknown(pdf_page, destination)


_CHART_ROW_GAP = 14.0
_CHART_COLUMN_SNAP = 48.0


def chart_flow_rows(layout: PageLayout) -> tuple[FlowRow, ...]:
    """Turn a แผนภูมิ page into prose lines plus one table.

    Lines up to the chart title stay in reading order. Lines after that
    title share a row when they sit on the same baseline, and a short
    following line joins the cell above it when it has no entry in the
    first column.
    """
    lines = [line for line in layout.lines if line.text.strip()]
    title_at = None
    for index, line in enumerate(lines):
        text = line.text.strip()
        if "แผนภูมิ" in text and len(text) <= 48:
            title_at = index
    if title_at is None:
        prose: list = lines
        table: list = []
    else:
        prose = lines[: title_at + 1]
        table = lines[title_at + 1 :]
    rows: list[FlowRow] = []
    for line in prose:
        text = line.text.strip()
        kind = "heading" if "แผนภูมิ" in text else "paragraph"
        rows.append(FlowRow(kind, left=text))
    rows.extend(_chart_table_rows(table))
    return tuple(rows)


def _chart_table_rows(lines: list) -> tuple[FlowRow, ...]:
    if not lines:
        return ()
    ordered = sorted(lines, key=lambda line: (line.bbox[1], line.bbox[0]))
    bands: list[list] = [[ordered[0]]]
    for line in ordered[1:]:
        if abs(line.bbox[1] - bands[-1][0].bbox[1]) <= _CHART_ROW_GAP:
            bands[-1].append(line)
        else:
            bands.append([line])
    header = sorted(bands[0], key=lambda line: line.bbox[0])
    anchors = [line.bbox[0] for line in header]
    rows: list[FlowRow] = []
    for band in bands:
        cells = [""] * len(anchors)
        for line in sorted(band, key=lambda item: item.bbox[0]):
            text = line.text.strip()
            nearest = min(range(len(anchors)), key=lambda index: abs(line.bbox[0] - anchors[index]))
            if abs(line.bbox[0] - anchors[nearest]) <= _CHART_COLUMN_SNAP:
                cells[nearest] = f"{cells[nearest]} {text}".strip()
        if not any(cells):
            continue
        if rows and not cells[0]:
            previous = list(rows[-1].cells)
            for index, cell in enumerate(cells):
                if cell:
                    previous[index] = f"{previous[index]} {cell}".strip()
            rows[-1] = FlowRow("columns", left=previous[0], flag="table", cells=tuple(previous))
            continue
        rows.append(FlowRow("columns", left=cells[0], flag="table", cells=tuple(cells)))
    return tuple(rows)


def _chart_page(
    pdf_page: int,
    source_layout: PageLayout | None,
    destination: Path | None,
) -> PageRender:
    note = (
        "The chart keeps the Thai column order. "
        "The cells are the source text. English has not replaced them."
    )
    if source_layout is None:
        return _result(
            pdf_page,
            CHART_LAYOUT,
            "unknown",
            False,
            "The chart has no measured columns. The page was not drawn.",
        )
    rows = (FlowRow("banner", note),) + chart_flow_rows(source_layout)
    path = _write_rows(destination, rows) if destination is not None else None
    return _result(pdf_page, CHART_LAYOUT, "untranslated", False, note, path=path, rows=rows)


def _unknown(pdf_page: int, destination: Path | None) -> PageRender:
    if destination is not None:
        raise ValueError(
            f"PDF page {pdf_page} has no confirmed layout. "
            "It was not drawn as a scripture page or a contents list."
        )
    return _result(
        pdf_page,
        UNKNOWN_LAYOUT,
        "unknown",
        False,
        "No confirmed layout. The page was not drawn.",
    )


def _legacy_page(
    pdf_page: int,
    layout: str,
    english: str | None,
    destination: Path | None,
    source_thai: str = "",
) -> PageRender:
    text = (english or "").strip()
    if not text:
        return _notice_page(pdf_page, layout, destination, UNTRANSLATED_NOTICE, "untranslated")
    blocks = layout_blocks(text, source_thai)
    path = None
    if destination is not None:
        write_translation_pdf(destination, text, source_thai)
        path = Path(destination)
    status = "rendered"
    return _result(
        pdf_page,
        layout,
        status,
        path is not None,
        "The existing contents or scripture rules drew this page. The drawing does not certify the English.",
        path=path,
        legacy_blocks=blocks,
    )


def _blank_page(
    pdf_page: int,
    package: NonScripturePackage | None,
    english: str | None,
    destination: Path | None,
) -> PageRender:
    lines = () if package is None else package.unresolved_lines
    if lines:
        rows, status = _line_rows(package, english, heading_line_ids=())
        note = BLANK_PAGE_POLICY
        path = _write_rows(destination, rows) if destination is not None else None
        return _result(pdf_page, BLANK_LAYOUT, "blank", False, note, path=path, rows=rows)
    path = None
    if destination is not None:
        _write_empty_page(Path(destination))
        path = Path(destination)
    return _result(pdf_page, BLANK_LAYOUT, "blank", False, BLANK_PAGE_POLICY, path=path)


# A label is one short field, not a catalogue entry or a formula line.
_IMPRINT_LABEL_CHARS = 16
_IMPRINT_LABEL_WIDTH = 110.0
_IMPRINT_ANCHOR_TOLERANCE = 16.0
_IMPRINT_MIN_PAIRS = 3
_IMPRINT_MIN_GAP = 70.0
_IMPRINT_MIN_WRAPS = 1
_CATALOGUE_ITEM_RE = re.compile(r"^(?:\(\s*[๐-๙0-9]{1,2}\s*\)|[๐-๙0-9]{1,2}\.)\s+\S")
IMPRINT_NOTE = (
    "An imprint page keeps each source label with the value on its row. "
    "A following line in the value column stays in that column. "
    "The cells are the source text. "
    "A line that sits on neither column is marked ambiguous and is not assigned."
)


def _front_matter_page(
    pdf_page: int,
    english: str | None,
    package: NonScripturePackage | None,
    heading_line_ids: tuple[str, ...],
    destination: Path | None,
    source_layout: PageLayout | None = None,
    use_pairing: bool = False,
) -> PageRender:
    imprint = imprint_flow_rows(source_layout, heading_line_ids) if source_layout is not None else None
    if imprint is not None:
        linked = link_imprint_cells(imprint, english)
        path = _write_rows(destination, linked) if destination is not None else None
        return _result(
            pdf_page,
            FRONT_LAYOUT,
            "untranslated",
            False,
            IMPRINT_NOTE,
            path=path,
            rows=linked,
        )
    title = volume_title_flow_rows(source_layout) if source_layout is not None else None
    if title is not None:
        linked = link_imprint_cells(title, english)
        path = _write_rows(destination, linked) if destination is not None else None
        return _result(
            pdf_page,
            FRONT_LAYOUT,
            "untranslated",
            False,
            VOLUME_TITLE_NOTE,
            path=path,
            rows=linked,
        )
    guide = guide_flow_rows(source_layout) if source_layout is not None else None
    if guide is not None and use_pairing:
        linked, pairing = link_paired_paragraphs(guide, english, pdf_page)
        unpaired = any(row.flag in {"unresolved", "ambiguous"} for row in linked)
        path = _write_rows(destination, linked) if destination is not None else None
        return _result(
            pdf_page,
            FRONT_LAYOUT,
            "partial" if unpaired else "rendered",
            False,
            GUIDE_PAIRED_NOTE,
            path=path,
            rows=linked,
            pairing=pairing,
        )
    if guide is not None:
        linked = link_preface_draft(guide, english)
        path = _write_rows(destination, linked) if destination is not None else None
        return _result(
            pdf_page,
            FRONT_LAYOUT,
            "untranslated",
            False,
            GUIDE_NOTE,
            path=path,
            rows=linked,
        )
    preface = preface_flow_rows(source_layout) if source_layout is not None else None
    if preface is not None:
        linked = link_preface_draft(preface, english)
        path = _write_rows(destination, linked) if destination is not None else None
        return _result(
            pdf_page,
            FRONT_LAYOUT,
            "untranslated",
            False,
            PREFACE_NOTE,
            path=path,
            rows=linked,
        )
    if package is not None:
        rows, status = _line_rows(package, english, heading_line_ids)
    else:
        rows, status = _plain_paragraphs(english)
    note = "Front matter is drawn as paragraphs. A heading is used only for a line id the caller supplied."
    if status != "rendered":
        rows = (FlowRow("banner", UNTRANSLATED_NOTICE if status == "untranslated" else PARTIAL_NOTICE),) + rows
    path = _write_rows(destination, rows) if destination is not None and rows else None
    if destination is not None and not rows:
        path = _write_rows(destination, (FlowRow("banner", UNTRANSLATED_NOTICE),))
        status = "untranslated"
    return _result(
        pdf_page,
        FRONT_LAYOUT,
        status,
        status == "rendered" and path is not None,
        note,
        path=path,
        rows=rows,
    )


def imprint_flow_rows(
    layout: PageLayout | None,
    heading_line_ids: tuple[str, ...] = (),
) -> tuple[FlowRow, ...] | None:
    """Return imprint rows, or None when the lines are not an imprint.

    A pair is a short label and the line sharing its row in the value
    column. The two columns come from the repeated left edges. A later
    line on the value edge continues that value. A line on neither edge
    stays on its own and is marked ambiguous. A catalogue, a formula
    column, or a lifespan row does not have this combination, so this
    returns None and the caller keeps the paragraph drawing.
    """
    if layout is None:
        return None
    grouped = _imprint_rows(layout)
    candidates = [row for row in grouped if _imprint_candidate(row)]
    if len(candidates) < _IMPRINT_MIN_PAIRS:
        return None
    label_x = _median(line.bbox[0] for line, _right in candidates)
    value_x = _median(right.bbox[0] for _left, right in candidates)
    if value_x - label_x < _IMPRINT_MIN_GAP:
        return None
    matched = [
        row
        for row in candidates
        if _near(row[0].bbox[0], label_x) and _near(row[1].bbox[0], value_x)
    ]
    if len(matched) < _IMPRINT_MIN_PAIRS:
        return None
    label_x = _median(line.bbox[0] for line, _right in matched)
    value_x = _median(right.bbox[0] for _left, right in matched)
    if value_x - label_x < _IMPRINT_MIN_GAP:
        return None
    wraps = [
        row[0]
        for row in grouped
        if len(row) == 1 and _near(row[0].bbox[0], value_x) and not _near(row[0].bbox[0], label_x)
    ]
    if len(wraps) < _IMPRINT_MIN_WRAPS:
        return None
    matched_ids = {(row[0].line_id, row[1].line_id) for row in matched}
    right_x = max(line.bbox[2] for row in matched for line in row[1:])
    right_x = max(right_x, max(line.bbox[2] for line in wraps))
    if right_x < value_x + 40:
        right_x = value_x + 40
    edges = (label_x, value_x, right_x)
    headings = set(heading_line_ids)
    drawn: list[FlowRow] = []
    started = False
    open_value = False
    for row in grouped:
        identity = (row[0].line_id, row[1].line_id) if len(row) == 2 else None
        if identity in matched_ids:
            left, right = row
            drawn.append(
                FlowRow(
                    "columns",
                    left=left.text.strip(),
                    cells=(left.text.strip(), right.text.strip()),
                    edges=edges,
                )
            )
            started = True
            open_value = True
            continue
        if len(row) == 1 and open_value and _near(row[0].bbox[0], value_x):
            drawn.append(FlowRow("columns", cells=("", row[0].text.strip()), edges=edges))
            continue
        if len(row) != 1 or (started and _imprint_ambiguous(row[0], label_x, value_x)):
            drawn.extend(
                FlowRow("paragraph", line.text.strip(), flag="ambiguous") for line in row
            )
            open_value = False
            continue
        line = row[0]
        kind = "heading" if line.line_id in headings else "paragraph"
        drawn.append(FlowRow(kind, line.text.strip()))
        open_value = False
    if not drawn:
        return None
    return tuple(drawn)


# A hyphenated number stays one token, so 224-8214 is not the same evidence as 224.
_IMPRINT_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:-\d+)*|\d+(?:-\d+)+|\d+")


def link_imprint_cells(rows: tuple[FlowRow, ...] | list[FlowRow], english: str | None) -> tuple[FlowRow, ...]:
    """Replace a source cell with one draft line when the numbers identify both.

    Thai digits are normalized with the same map the drawer uses. The
    number tokens must be non-empty, and that same set must occur on one
    source cell and one draft line. Line order, a colon, and a repeated
    name are not evidence. A cell without that evidence keeps its source
    text. The page is still untranslated.
    """
    drawn = tuple(rows)
    if not english or not str(english).strip():
        return drawn
    draft_lines = [line.strip() for line in str(english).splitlines() if line.strip()]
    draft_keys = [_imprint_numbers(line) for line in draft_lines]
    slots: list[tuple[int, str, tuple[str, ...]]] = []
    for row_index, row in enumerate(drawn):
        for slot, text in _imprint_slots(row):
            slots.append((row_index, slot, _imprint_numbers(text)))
    source_counts: dict[tuple[str, ...], int] = {}
    draft_counts: dict[tuple[str, ...], int] = {}
    for _row_index, _slot, key in slots:
        if key:
            source_counts[key] = source_counts.get(key, 0) + 1
    for key in draft_keys:
        if key:
            draft_counts[key] = draft_counts.get(key, 0) + 1
    replacements: dict[tuple[int, str], str] = {}
    for row_index, slot, key in slots:
        if not key or source_counts.get(key) != 1 or draft_counts.get(key) != 1:
            continue
        replacements[(row_index, slot)] = draft_lines[draft_keys.index(key)]
    if not replacements:
        return drawn
    return tuple(_replace_imprint_slots(row, index, replacements) for index, row in enumerate(drawn))


def _imprint_numbers(text: str) -> tuple[str, ...]:
    normalized = text.strip().translate(THAI_DIGITS)
    return tuple(sorted(_IMPRINT_NUMBER.findall(normalized)))


def _imprint_slots(row: FlowRow) -> tuple[tuple[str, str], ...]:
    """The text an imprint row draws, with a slot name for each piece."""
    if row.cells:
        return tuple((str(index), cell) for index, cell in enumerate(row.cells) if cell.strip())
    if row.left.strip():
        return (("left", row.left.strip()),)
    return ()


def _replace_imprint_slots(
    row: FlowRow,
    row_index: int,
    replacements: dict[tuple[int, str], str],
) -> FlowRow:
    if row.cells:
        cells = list(row.cells)
        changed = False
        for index, cell in enumerate(cells):
            english = replacements.get((row_index, str(index)))
            if english is not None and cell.strip():
                cells[index] = english
                changed = True
        if not changed:
            return row
        return replace(row, cells=tuple(cells))
    english = replacements.get((row_index, "left"))
    if english is None:
        return row
    return replace(row, left=english)


_VOLUME_TITLE_CENTER = 16.0
_VOLUME_TITLE_GAP = 200.0
_VOLUME_TITLE_MIN_SIDE = 2
VOLUME_TITLE_NOTE = (
    "A volume title keeps each centered source line in its stack. "
    "The open space between the title and the commemorative lines stays open. "
    "A draft line replaces a source line only when its number tokens belong to that line alone. "
    "Every other line keeps the source text."
)


def volume_title_flow_rows(layout: PageLayout | None) -> tuple[FlowRow, ...] | None:
    """Return centered title rows, or None when the lines are not a volume title.

    Every line is alone on its row and centered on the page. One wide gap
    splits a title stack from the commemorative lines under it. A preface,
    a catalogue, or an imprint does not have this combination.
    """
    if layout is None:
        return None
    lines = [line for line in layout.lines if line.text.strip()]
    if len(lines) < _VOLUME_TITLE_MIN_SIDE * 2:
        return None
    lines.sort(key=lambda line: (line.bbox[1], line.reading_order))
    grouped: dict[int, int] = {}
    for line in lines:
        grouped[line.row_index] = grouped.get(line.row_index, 0) + 1
    if any(count != 1 for count in grouped.values()):
        return None
    midline = layout.page_width / 2
    if any(abs((line.bbox[0] + line.bbox[2]) / 2 - midline) > _VOLUME_TITLE_CENTER for line in lines):
        return None
    gaps = [lines[index + 1].bbox[1] - lines[index].bbox[3] for index in range(len(lines) - 1)]
    wide = [index for index, gap in enumerate(gaps) if gap >= _VOLUME_TITLE_GAP]
    if len(wide) != 1:
        return None
    split = wide[0]
    if split + 1 < _VOLUME_TITLE_MIN_SIDE or len(lines) - split - 1 < _VOLUME_TITLE_MIN_SIDE:
        return None
    scale = (MARGIN_BOTTOM - MARGIN_TOP) / layout.page_height if layout.page_height else 1
    drawn: list[FlowRow] = []
    for index, line in enumerate(lines):
        drawn.append(FlowRow("centered", line.text.strip()))
        if index == split:
            drawn.append(FlowRow("spacer", edges=(gaps[index] * scale,)))
    return tuple(drawn)


_FOLIO_RE = re.compile(r"^\[\s*[๐-๙0-9]{1,3}\s*\]$")
PREFACE_NOTE = (
    "A preface keeps the centered heading, the indented paragraphs, and the centered closing lines. "
    "A bracketed page number is taken from the draft only when that same number is the whole draft line. "
    "An English passage that does not meet one source paragraph is marked ambiguous and is not paired."
)


def preface_flow_rows(layout: PageLayout | None) -> tuple[FlowRow, ...] | None:
    """Return preface rows, or None when the lines are not a preface.

    A preface is one text column. A paragraph begins at an indent and
    continues at the left edge. A short centered line is a heading or a
    closing line. A bracketed folio sits in the corner. A catalogue, a
    formula, and a title page do not have this combination.
    """
    if layout is None:
        return None
    lines = [line for line in layout.lines if line.text.strip()]
    if len(lines) < 8:
        return None
    lines.sort(key=lambda line: (line.bbox[1], line.reading_order))
    grouped: dict[int, int] = {}
    for line in lines:
        grouped[line.row_index] = grouped.get(line.row_index, 0) + 1
    if any(count != 1 for count in grouped.values()):
        return None
    right = max(line.bbox[2] for line in lines)
    full = [line for line in lines if line.bbox[2] >= right - 25]
    if len(full) < 6:
        return None
    min_left = min(line.bbox[0] for line in full)
    body_lefts = [line.bbox[0] for line in full if line.bbox[0] <= min_left + 12]
    if len(body_lefts) < 4:
        return None
    body_left = _median(body_lefts)
    indent_lefts = [line.bbox[0] for line in full if body_left + 18 <= line.bbox[0] <= body_left + 45]
    if not indent_lefts:
        return None
    indent_x = _median(indent_lefts)
    midline = layout.page_width / 2
    classified = [_preface_role(line, body_left, indent_x, right, midline) for line in lines]
    if any(role == "other" for role in classified):
        return None
    if classified.count("indent") < 1 or classified.count("body") < 4:
        return None
    source_width = right - body_left
    if source_width < 40:
        return None
    text_width = MARGIN_RIGHT - MARGIN_LEFT
    indent = (indent_x - body_left) / source_width * text_width
    drawn: list[FlowRow] = []
    paragraph: list[str] = []
    paragraph_indent = 0.0

    def close_paragraph() -> None:
        nonlocal paragraph, paragraph_indent
        if not paragraph:
            return
        drawn.append(
            FlowRow(
                "paragraph",
                "".join(paragraph),
                edges=(paragraph_indent,) if paragraph_indent else (),
            )
        )
        paragraph = []
        paragraph_indent = 0.0

    for line, role in zip(lines, classified):
        text = line.text.strip()
        if role == "folio":
            close_paragraph()
            drawn.append(FlowRow("page_number", text))
            continue
        if role == "centered":
            close_paragraph()
            drawn.append(FlowRow("centered", text))
            continue
        if role == "indent":
            close_paragraph()
            paragraph_indent = indent
            paragraph = [text]
            continue
        if not paragraph:
            paragraph_indent = 0.0
        paragraph.append(text)
    close_paragraph()
    if not drawn:
        return None
    return tuple(drawn)


def link_preface_draft(rows: tuple[FlowRow, ...] | list[FlowRow], english: str | None) -> tuple[FlowRow, ...]:
    """Keep source paragraphs. Pair a folio only when the draft line is that number.

    Any other draft line stays after the source rows and is marked ambiguous.
    It is not split or attached to a paragraph.
    """
    drawn = tuple(rows)
    if not english or not str(english).strip():
        return drawn
    draft_lines = [line.strip() for line in str(english).splitlines() if line.strip()]
    used: set[int] = set()
    linked = list(drawn)
    folio_rows = [index for index, row in enumerate(linked) if row.kind == "page_number"]
    if len(folio_rows) == 1:
        source = _preface_key(linked[folio_rows[0]].left)
        hits = [index for index, line in enumerate(draft_lines) if _preface_key(line) == source]
        if len(hits) == 1:
            used.add(hits[0])
            linked[folio_rows[0]] = replace(linked[folio_rows[0]], left=draft_lines[hits[0]])
    ambiguous = [
        FlowRow("paragraph", line, flag="ambiguous")
        for index, line in enumerate(draft_lines)
        if index not in used
    ]
    return tuple(linked) + tuple(ambiguous)


def link_paired_paragraphs(
    rows: tuple[FlowRow, ...] | list[FlowRow],
    english: str | None,
    pdf_page: int,
) -> tuple[tuple[FlowRow, ...], PagePairing]:
    """Put English in a source paragraph only where the pairing evidence allows it.

    Rows keep their order, kind and indent. A paired row draws the draft
    line. Any other source row keeps its Thai and is marked unresolved. A
    corner number takes the draft line with the same number. Draft lines
    that no row used follow the source rows and are marked ambiguous.
    """
    drawn = tuple(rows)
    lines = english_lines(english or "")
    pairing = pair_prose_page(pdf_page, prose_items(drawn), next((r.left for r in drawn if r.kind == "page_number"), None), lines)
    by_source = {pair.source_index: pair for pair in pairing.pairs}
    used = {pair.english_index for pair in pairing.pairs}
    linked: list[FlowRow] = []
    ordinal = 0
    for row in drawn:
        if row.kind == "page_number":
            hits = [i for i, line in enumerate(lines) if _preface_key(line) == _preface_key(row.left)]
            if len(hits) == 1:
                used.add(hits[0])
                row = replace(row, left=lines[hits[0]])
            linked.append(row)
            continue
        pair = by_source.get(ordinal)
        ordinal += 1
        if pair is not None:
            linked.append(replace(row, left=pair.english, flag="" if pair.status == "established" else "supported"))
        else:
            linked.append(replace(row, flag="unresolved"))
    leftover = [FlowRow("paragraph", line, flag="ambiguous") for i, line in enumerate(lines) if i not in used]
    return tuple(linked) + tuple(leftover), pairing


def _preface_role(line, body_left: float, indent_x: float, right: float, midline: float) -> str:
    text = line.text.strip()
    if _FOLIO_RE.match(text):
        return "folio"
    x0, _y0, x1, _y1 = line.bbox
    full = x1 >= right - 25
    if abs(x0 - body_left) <= 12 and full:
        return "body"
    if abs(x0 - body_left) <= 12:
        return "body"
    if abs(x0 - indent_x) <= 12 and full:
        return "indent"
    center = (x0 + x1) / 2
    if abs(center - midline) <= 24 and x1 < right - 20:
        return "centered"
    return "other"


def _preface_key(text: str) -> str:
    return "".join(text.translate(THAI_DIGITS).split())


_THAI_IN_TEXT = re.compile(r"[\u0e01-\u0e4e]")
_GUIDE_SUB = re.compile(r"^[๐-๙0-9]{1,2}(?:\.[๐-๙0-9]{1,2})+\s*\S")
_GUIDE_ITEM = re.compile(r"^(?:\(\s*[๐-๙0-9]{1,2}\s*\)|[๐-๙0-9]{1,2}\.)\s+\S")
_GUIDE_TITLE = re.compile(r"^(?:บทนำ|[๐-๙0-9]{1,2}\.\s*\S)")
_GUIDE_SPEAKER = re.compile(r"^(?:พระเถระ|เจ้าปายาสิ|เถ้าปายาสิ)|^[ก-๙].{0,24}:")
GUIDE_PAIRED_NOTE = (
    "A sutta guide keeps the centered title, the left subsection headings, the indented paragraphs, "
    "the numbered items, and the corner folio in source order. English replaces a source paragraph only "
    "where the pairing evidence is sufficient: a unique numbered anchor, a gap between two anchors, or "
    "equal counts with matching lengths beside an anchor. Every other source paragraph keeps its Thai and "
    "is marked unresolved. A draft line that meets no source paragraph is marked ambiguous. "
    "These are machine-generated candidates, not accepted translations."
)
GUIDE_NOTE = (
    "A sutta guide keeps the centered title, the left subsection headings, the indented paragraphs, "
    "the numbered items, and the corner folio. A wrapped list item stays with its number. "
    "A speaker turn stays one paragraph. "
    "A bracketed page number is taken from the draft only when that same number is the whole draft line. "
    "An English passage that does not meet one source paragraph is marked ambiguous and is not paired. "
    "A line split across two positions on the same row stays in order and is marked uncertain."
)


def guide_flow_rows(layout: PageLayout | None) -> tuple[FlowRow, ...] | None:
    """Return ordinary sutta-guide rows, or None when the page is not that layout.

    A guide has one prose column, a body margin, and a paragraph indent.
    A centered title, a numbered subsection, a numbered item, or a speaker
    label marks the page. A repeated two-column block is a catalogue, a
    formula, or a lifespan table, and this returns None so that block stays
    with the current writer. The page number is not a rule.
    """
    if layout is None:
        return None
    lines = [line for line in layout.lines if line.text.strip()]
    if len(lines) < 8:
        return None
    if _guide_embedded(lines):
        return None
    rows: dict[int, list] = {}
    for line in lines:
        rows.setdefault(line.row_index, []).append(line)
    if any(len(group) > 2 for group in rows.values()):
        return None
    ordered = sorted(rows, key=lambda index: min(line.bbox[1] for line in rows[index]))
    singles = [rows[index][0] for index in ordered if len(rows[index]) == 1 and not _guide_folio(rows[index][0], layout.page_width)]
    if not any(_guide_signal(line, layout.page_width) for line in lines if not _guide_folio(line, layout.page_width)):
        return None
    clusters = _x_clusters([line.bbox[0] for line in singles])
    body = next((cluster for cluster in clusters if cluster[0] < 100 and cluster[1] >= 1), None)
    if body is None:
        return None
    indent = next((cluster for cluster in clusters if body[0] + 16 <= cluster[0] <= body[0] + 70 and cluster[1] >= 2), None)
    if indent is None:
        return None
    right_edge = max(line.bbox[2] for line in singles)
    geometry = measure_page_geometry(layout)

    def reaches_right_edge(line) -> bool:
        # The shared record's observation; the private measure when it has none.
        observed = geometry.line(line.line_id).reaches_right_edge
        return line.bbox[2] >= right_edge - 25 if observed is None else observed

    def starts_at_body_margin(line) -> bool:
        observed = geometry.line(line.line_id).starts_at_body_left
        return _near_x(line.bbox[0], body[0]) if observed is None else observed

    source_width = right_edge - body[0]
    if source_width < 40:
        return None
    text_width = MARGIN_RIGHT - MARGIN_LEFT

    def scaled(x: float) -> float:
        return max(0.0, (x - body[0]) / source_width * text_width)

    drawn: list[FlowRow] = []
    parts: list[str] = []
    kind = "paragraph"
    first = 0.0
    wrap: float | None = None
    flag = ""
    item_x: float | None = None

    def close() -> None:
        nonlocal parts, kind, first, wrap, flag, item_x
        if not parts:
            return
        edges: tuple[float, ...] = ()
        if wrap is not None:
            edges = (first, wrap)
        elif first:
            edges = (first,)
        drawn.append(FlowRow(kind, "".join(parts), flag=flag, edges=edges))
        parts = []
        kind = "paragraph"
        first = 0.0
        wrap = None
        flag = ""
        item_x = None

    def open_row(text: str, row_kind: str, indent_at: float, marker: str = "", item: float | None = None) -> None:
        nonlocal parts, kind, first, flag, item_x
        parts = [text]
        kind = row_kind
        first = indent_at
        flag = marker
        item_x = item

    last = None
    for index in ordered:
        group = sorted(rows[index], key=lambda line: line.bbox[0])
        previous, last = last, group[-1]
        if len(group) == 1 and _guide_folio(group[0], layout.page_width):
            close()
            drawn.append(FlowRow("page_number", group[0].text.strip()))
            continue
        if len(group) == 2:
            close()
            left, right = group
            text = left.text.strip() + right.text.strip()
            if _guide_item(left.text):
                open_row(text, "paragraph", scaled(left.bbox[0]), "uncertain", left.bbox[0])
            elif _near_x(left.bbox[0], indent[0]):
                open_row(text, "paragraph", scaled(left.bbox[0]), "uncertain")
            else:
                open_row(text, "paragraph", 0.0, "uncertain")
            continue
        line = group[0]
        text = line.text.strip()
        if _guide_title(line, layout.page_width, right_edge):
            close()
            drawn.append(FlowRow("centered", text))
            continue
        if _GUIDE_SUB.match(text):
            close()
            heading_indent = scaled(line.bbox[0]) if line.bbox[0] > body[0] + 10 else 0.0
            drawn.append(FlowRow("heading", text, edges=(heading_indent,) if heading_indent else ()))
            continue
        if _guide_item(text):
            if (
                parts
                and wrap is None
                and previous is not None
                and reaches_right_edge(previous)
                and starts_at_body_margin(line)
            ):
                # A marker at the body margin right after a full-width line is an
                # inline enumeration that wrapped, such as "(๑) ... (๒) ...". A
                # genuine item starts at the item indent, so this stays in the
                # open paragraph.
                parts.append(text)
                continue
            close()
            open_row(text, "paragraph", scaled(line.bbox[0]), item=line.bbox[0])
            continue
        if item_x is not None and item_x + 12 <= line.bbox[0] <= item_x + 70:
            parts.append(text)
            if wrap is None:
                wrap = scaled(line.bbox[0])
            continue
        if (
            item_x is not None
            and wrap is None
            and previous is not None
            and reaches_right_edge(previous)
            and starts_at_body_margin(line)
        ):
            # An item with no hanging indent whose line ran to the right edge
            # wraps back to the body margin, so this line is still that item.
            # Later lines are ordinary paragraph text, not a hanging indent.
            parts.append(text)
            item_x = None
            continue
        if item_x is not None and _near_x(line.bbox[0], body[0]):
            close()
            open_row(text, "paragraph", 0.0)
            continue
        if _near_x(line.bbox[0], body[0]):
            if not parts:
                open_row(text, "paragraph", 0.0)
            else:
                parts.append(text)
            continue
        if _near_x(line.bbox[0], indent[0]):
            close()
            open_row(text, "paragraph", scaled(line.bbox[0]))
            continue
        if body[0] + 14 < line.bbox[0] < indent[0] - 14:
            close()
            open_row(text, "paragraph", scaled(line.bbox[0]))
            continue
        return None
    close()
    if not drawn:
        return None
    if not any(row.kind in {"centered", "heading", "paragraph"} for row in drawn):
        return None
    return tuple(drawn)


def _guide_embedded(lines) -> bool:
    """A catalogue, a formula, or a lifespan table repeats a second column."""
    rows: dict[int, list] = {}
    for line in lines:
        rows.setdefault(line.row_index, []).append(line)
    rights: list[float] = []
    for group in rows.values():
        if len(group) != 2:
            continue
        left, right = sorted(group, key=lambda line: line.bbox[0])
        if _guide_item(left.text) and _guide_item(right.text):
            return True
        if right.bbox[0] - left.bbox[0] < 70:
            continue
        rights.append(right.bbox[0])
    if len(rights) < 3:
        return False
    return max(sum(1 for other in rights if abs(other - anchor) <= 22) for anchor in rights) >= 3


def _guide_folio(line, page_width: float) -> bool:
    text = line.text.strip()
    if not re.match(r"^\[\s*[๐-๙0-9]{1,3}\s*\]?$", text):
        return False
    if line.bbox[2] - line.bbox[0] > 45:
        return False
    return line.bbox[0] < 110 or line.bbox[0] > page_width - 140


def _guide_title(line, page_width: float, right: float) -> bool:
    text = line.text.strip()
    x0, _y0, x1, _y1 = line.bbox
    if x0 < 160 or x1 - x0 > 180:
        return False
    if abs((x0 + x1) / 2 - page_width / 2) > 24:
        return False
    if x1 >= right - 20:
        return False
    return _GUIDE_TITLE.match(text) is not None


def _guide_item(text: str) -> bool:
    stripped = text.strip()
    return _GUIDE_SUB.match(stripped) is None and _GUIDE_ITEM.match(stripped) is not None


def _guide_signal(line, page_width: float) -> bool:
    text = line.text.strip()
    right = line.bbox[2]
    if _GUIDE_SUB.match(text):
        return True
    if _guide_title(line, page_width, right + 40):
        return True
    if _guide_item(text):
        return True
    return _GUIDE_SPEAKER.match(text) is not None


def _x_clusters(values: list[float], tolerance: float = 14) -> list[tuple[float, int]]:
    if not values:
        return []
    ordered = sorted(values)
    groups: list[list[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [(sum(group) / len(group), len(group)) for group in groups]


def _near_x(x: float, anchor: float, tolerance: float = 14) -> bool:
    return abs(x - anchor) <= tolerance


def _imprint_rows(layout: PageLayout) -> list[list]:
    grouped: dict[int, list] = {}
    for line in layout.lines:
        if not line.text.strip():
            continue
        grouped.setdefault(line.row_index, []).append(line)
    rows = []
    for index in sorted(grouped):
        rows.append(sorted(grouped[index], key=lambda line: (line.column_index, line.bbox[0], line.reading_order)))
    return rows


def _imprint_candidate(row: list) -> bool:
    if len(row) != 2:
        return False
    left, right = row
    if not _short_label(left):
        return False
    if _CATALOGUE_ITEM_RE.match(left.text.strip()) or _CATALOGUE_ITEM_RE.match(right.text.strip()):
        return False
    if right.bbox[0] < left.bbox[2] - 2:
        return False
    return right.bbox[0] - left.bbox[0] >= _IMPRINT_MIN_GAP


def _imprint_ambiguous(line, label_x: float, value_x: float) -> bool:
    """A line inside the imprint that belongs to neither column."""
    if _near(line.bbox[0], value_x) or _near(line.bbox[0], label_x):
        if _short_label(line) and _near(line.bbox[0], label_x):
            return True
        return False
    return True


def _short_label(line) -> bool:
    text = line.text.strip()
    width = line.bbox[2] - line.bbox[0]
    return 0 < len(text) <= _IMPRINT_LABEL_CHARS and width <= _IMPRINT_LABEL_WIDTH


def _near(x: float, anchor: float) -> bool:
    return abs(x - anchor) <= _IMPRINT_ANCHOR_TOLERANCE


def _median(values) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) / 2.0


def _unconfirmed_page(
    pdf_page: int,
    layout: str,
    english: str | None,
    package: NonScripturePackage | None,
    destination: Path | None,
) -> PageRender:
    rows = [FlowRow("banner", UNCONFIRMED_NOTICE)]
    rows.extend(_unpaired_source_rows(package))
    if len(rows) == 1:
        rows.extend(_plain_paragraphs(english)[0])
    path = _write_rows(destination, tuple(rows)) if destination is not None else None
    return _result(
        pdf_page,
        layout,
        "unconfirmed",
        False,
        UNCONFIRMED_NOTICE,
        path=path,
        rows=tuple(rows),
    )


def _package_in_reading_order(
    package: NonScripturePackage | None,
    source_layout: PageLayout | None,
) -> NonScripturePackage | None:
    """Walk the printed page from top to bottom.

    The stored line ids follow the PDF text layer. On a multi-column
    abbreviation page that layer lists the tokens first and the section
    headings after them, so a heading was drawn at the bottom of its group.
    ``reading_order`` is the order of the printed rows.
    """
    if package is None or source_layout is None:
        return package
    order = {line.line_id: line.reading_order for line in source_layout.lines}
    if any(line_id not in order for line_id in package.source_line_ids):
        return package
    source_line_ids = tuple(sorted(package.source_line_ids, key=lambda line_id: order[line_id]))
    if source_line_ids == package.source_line_ids:
        return package
    return replace(package, source_line_ids=source_line_ids)


def _paired_page(
    pdf_page: int,
    layout: str,
    package: NonScripturePackage | None,
    relationships: tuple[LayoutRelationship, ...],
    english: str | None,
    destination: Path | None,
    columns: PageColumnMeasure | None = None,
    source_layout: PageLayout | None = None,
) -> PageRender:
    if package is None or not package.confirmed:
        rows = (FlowRow("banner", MISSING_PACKAGE_NOTICE),)
        path = _write_rows(destination, rows) if destination is not None else None
        return _result(pdf_page, layout, "untranslated", False, MISSING_PACKAGE_NOTICE, path=path, rows=rows)
    parsed = None
    if english and english.strip():
        parsed = parse_nonscripture_response(package, english)
    rows, status = _package_rows(
        package,
        parsed if parsed and parsed.get("followed_format") else None,
        relationships,
        source_layout,
    )
    if status != "rendered":
        notice = UNTRANSLATED_NOTICE if status == "untranslated" else PARTIAL_NOTICE
        rows = (FlowRow("banner", notice),) + rows
    note = _paired_note(layout)
    path = _write_rows(destination, rows, columns) if destination is not None else None
    return _result(
        pdf_page,
        layout,
        status,
        status == "rendered" and path is not None,
        note,
        path=path,
        rows=rows,
    )


def _paired_note(layout: str) -> str:
    if layout == ABBREVIATIONS_LAYOUT:
        return (
            "Each abbreviation token keeps its own description lines. "
            "The token is copied from the package."
        )
    if layout == INDEX_LAYOUT:
        return (
            "Each index term keeps the locators recorded for it. "
            "A locator is copied exactly. An unresolved line is not given a locator."
        )
    return (
        "Each committee name keeps the attributes recorded for it, in that order. "
        "Attributes that the relationship marks as the same row share one line. "
        "Other attributes stay on following lines. "
        "A Thai role is drawn from role english. A degree and a personal name stay as printed."
    )


def _package_rows(
    package: NonScripturePackage,
    parsed: dict | None,
    relationships: tuple[LayoutRelationship, ...],
    source_layout: PageLayout | None = None,
) -> tuple[tuple[FlowRow, ...], str]:
    entry_english, unresolved_english = _accepted_english(package, parsed)
    lines = {} if source_layout is None else {line.line_id: line for line in source_layout.lines}
    rows: list[FlowRow] = []
    page_numbers: list[FlowRow] = []
    consumed: set[str] = set()
    entry_at = {entry.source_line_id: index for index, entry in enumerate(package.entries)}
    unresolved_at = {line.line_id: index for index, line in enumerate(package.unresolved_lines)}
    prose_gaps = 0
    prose_filled = 0
    for line_id in package.source_line_ids:
        if line_id in consumed:
            continue
        if line_id in entry_at:
            entry = package.entries[entry_at[line_id]]
            reply = None if entry_english is None else entry_english[entry_at[line_id]]
            entry_rows, gaps, filled = _entry_rows(package.kind, entry, reply, relationships, lines)
            rows.extend(entry_rows)
            prose_gaps += gaps
            prose_filled += filled
            consumed.add(entry.source_line_id)
            consumed.update(entry.related_line_ids)
            continue
        if line_id not in unresolved_at:
            continue
        index = unresolved_at[line_id]
        line = package.unresolved_lines[index]
        reply = None if unresolved_english is None else unresolved_english[index]
        continuation = line_id in package.continuation_line_ids
        if continuation:
            rows.append(FlowRow("flagged", line.text, flag="continuation"))
            consumed.add(line_id)
            continue
        english_text = "" if reply is None else str(reply.get("english", "")).strip()
        if _is_printed_page_number(line.text):
            # The folio is printed on the page. It is not an untranslated term.
            # The same number extracted twice, as on one index page, is one folio.
            shown = _displayed_page_number(line.text)
            if shown not in {row.left for row in page_numbers}:
                page_numbers.append(FlowRow("page_number", shown))
            prose_filled += 1
        elif package.kind == COMMITTEE:
            rows.append(FlowRow("heading", english_text or line.text))
            if english_text:
                prose_filled += 1
            else:
                prose_gaps += 1
        elif english_text:
            # The reply already translated this line. The review label is not
            # part of that English. Section titles such as Index and หมวด ๒
            # are headings. A line with no English stays flagged below.
            if package.kind == ABBREVIATIONS and _centered_heading(line_id, lines, package):
                rows.append(FlowRow("centered_heading", english_text))
            else:
                rows.append(FlowRow("heading", english_text))
            prose_filled += 1
        elif package.kind == ABBREVIATIONS and _centered_heading(line_id, lines, package):
            # The source prints this line alone and centered over the table.
            # The Thai stays as printed and is marked.
            rows.append(FlowRow("centered_heading", f"[unresolved] {line.text.strip()}"))
            prose_gaps += 1
        else:
            rows.append(FlowRow("flagged", line.text, flag="unresolved"))
            prose_gaps += 1
        consumed.add(line_id)
    return tuple(page_numbers + rows), _status_from_gaps(prose_gaps, prose_filled)


def _entry_rows(
    kind: str,
    entry: NonScriptureEntry,
    reply: dict | None,
    relationships: tuple[LayoutRelationship, ...],
    lines: dict | None = None,
) -> tuple[list[FlowRow], int, int]:
    same, following = _split_related(entry, relationships)
    gaps = 0
    filled = 0
    rows: list[FlowRow] = []
    if kind == ABBREVIATIONS:
        # A description beside the token is a same-row relationship. It is
        # still that token's description. The committee split must not drop it.
        descriptions = _description_texts(entry.related_texts, reply)
        descriptions = _regroup_description_cells(entry, descriptions, lines or {})
        gaps, filled = _count_markers(descriptions)
        if not descriptions:
            descriptions = ("[untranslated]",)
            gaps += 1
        # The printed row is a table: the token, then each description in
        # its own column. Stacking those descriptions in the locator column
        # right-aligns them against the margin and leaves the token alone.
        rows.append(FlowRow("columns", flag="table", cells=(entry.source_text, *descriptions)))
        return rows, gaps, filled
    if kind == INDEX:
        term, term_gap, term_filled = _prose_or_marker(
            None if reply is None else reply.get("english"),
            entry.source_text,
        )
        gaps += term_gap
        filled += term_filled
        # The locator on the term's own row is marked same-row. It is still
        # the locator. Every related text is drawn, in source order.
        locators = entry.related_texts
        if locators:
            rows.append(FlowRow("pair", term, locators[0]))
            rows.extend(FlowRow("pair", "", text) for text in locators[1:])
        else:
            rows.append(FlowRow("pair", term, ""))
        return rows, gaps, filled
    _english_name, name_gap, name_filled = _prose_or_marker(
        None if reply is None else reply.get("english"),
        entry.source_text,
    )
    gaps += name_gap
    filled += name_filled
    member_rows, role_filled = _committee_member_rows(entry.source_text.strip(), entry, reply, same, following)
    rows.extend(member_rows)
    filled += role_filled
    return rows, gaps, filled


def _committee_member_rows(
    name: str,
    entry: NonScriptureEntry,
    reply: dict | None,
    same: tuple[str, ...],
    following: tuple[str, ...],
) -> tuple[list[FlowRow], int]:
    """One person keeps the printed columns.

    The name is the printed name. A translated role replaces the Thai role
    in that column. A role printed on the next line stays in the role column.
    A parenthetical name stays under the name. The English role is not a
    second full-width line.
    """
    roles = () if reply is None else tuple(str(item).strip() for item in reply.get("role_english") or ())
    same_queue = list(same)
    following_queue = list(following)
    same_cells: list[tuple[str, str]] = []
    role_follow: list[str] = []
    other_follow: list[str] = []
    name_parts: list[str] = []
    member_numbers: list[str] = []
    filled = 0
    for index, text in enumerate(entry.related_texts):
        english = roles[index] if index < len(roles) else ""
        place = _take_attribute(text, same_queue, following_queue)
        if place is None:
            continue
        if _is_member_number(text):
            member_numbers.append(text.strip())
            continue
        if attribute_class(text) == "preserved_name" and not text.strip().startswith("("):
            name_parts.append(text.strip())
            continue
        mixed = _degree_and_role(text)
        if mixed is not None:
            degree, role_thai = mixed
            if english:
                filled += 1
            role_shown = english or role_thai
            if place == "same":
                same_cells.append((degree, degree))
                same_cells.append((role_thai, role_shown))
            else:
                role_follow.append(role_shown)
            continue
        shown = english if attribute_class(text) == "role_prose" and english else text
        if english and attribute_class(text) == "role_prose":
            filled += 1
        if place == "same":
            same_cells.append((text, shown))
        elif attribute_class(text) == "role_prose":
            role_follow.append(shown)
        else:
            other_follow.append(shown)
    shown_name = name
    for part in name_parts:
        if part not in shown_name:
            shown_name = f"{shown_name} {part}".strip()
    for number in member_numbers:
        shown_name = _with_member_number(shown_name, number)
    name = shown_name
    role_at = next((index for index, (raw, _shown) in enumerate(same_cells) if attribute_class(raw) == "role_prose"), None)
    rows: list[FlowRow] = []
    if role_at is None and role_follow:
        width = len(same_cells) + 2
        first = (name, *(shown for _raw, shown in same_cells), "")
        rows.append(FlowRow("columns", cells=first))
        _append_continuations(rows, width, other_follow, role_follow, width - 1)
    elif same_cells or role_follow:
        first = (name, *(shown for _raw, shown in same_cells))
        rows.append(FlowRow("columns", cells=first))
        role_column = (role_at or 0) + 1
        _append_continuations(rows, len(first), other_follow, role_follow, role_column)
    else:
        rows.append(FlowRow("pair", name, ""))
        rows.extend(FlowRow("follow", text) for text in other_follow)
    return rows, filled


def _append_continuations(
    rows: list[FlowRow],
    width: int,
    under_name: list[str],
    roles: list[str],
    role_column: int,
) -> None:
    """A parenthetical stays under the name. A following role stays in the role column."""
    count = max(len(under_name), len(roles))
    for index in range(count):
        cells = [""] * width
        if index < len(under_name):
            cells[0] = under_name[index]
        if index < len(roles) and role_column < width:
            cells[role_column] = roles[index]
        rows.append(FlowRow("columns", cells=tuple(cells)))


def _is_printed_page_number(text: str) -> bool:
    stripped = text.strip().strip("[]")
    return bool(stripped) and all(char.isdigit() or char in "๐๑๒๓๔๕๖๗๘๙" or char.isspace() for char in stripped)


def _displayed_page_number(text: str) -> str:
    """The printed folio, with Thai digits shown as Western digits.

    Brackets stay when the printed page uses them. This is the same digit
    map scripture and contents pages already use.
    """
    return text.strip().translate(THAI_DIGITS)


def _western_page_number(text: str) -> str:
    return text.strip().strip("[]").translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))


_ROLE_MARKERS = ("กรรมการ", "บรรณาธิการ", "บรรณกร", "ประธาน", "เลขานุการ")
_COLUMN_PAD = 6


def _take_attribute(text: str, same_queue: list[str], following_queue: list[str]) -> str | None:
    if same_queue and same_queue[0] == text:
        same_queue.pop(0)
        return "same"
    if following_queue and following_queue[0] == text:
        following_queue.pop(0)
        return "follow"
    return None


def _is_member_number(text: str) -> bool:
    """A short printed number beside a name, not a degree and not a page number."""
    if attribute_class(text) != "numeral":
        return False
    digits = "".join(char for char in text if char.isdigit() or char in "๐๑๒๓๔๕๖๗๘๙")
    return 0 < len(digits) <= 3


def _with_member_number(name: str, number: str) -> str:
    printed = number.strip()
    western = _western_page_number(printed)
    compact = western.rstrip(".")
    if name.startswith((printed, western)) or (compact and name.startswith(compact + ".")):
        return name
    return f"{printed} {name}".strip()


def _degree_and_role(text: str) -> tuple[str, str] | None:
    """Split a degree and a role that the text layer kept on one line."""
    stripped = text.strip()
    if "." not in stripped:
        return None
    positions = [stripped.find(marker) for marker in _ROLE_MARKERS if marker in stripped]
    if not positions:
        return None
    at = min(positions)
    split_at = stripped.rfind(" ", 0, at)
    if split_at <= 0:
        split_at = at
    degree = stripped[:split_at].strip(" ,")
    role = stripped[split_at:].strip()
    if not degree or "." not in degree or not any(marker in role for marker in _ROLE_MARKERS):
        return None
    return degree, role


def _description_texts(descriptions: tuple[str, ...], reply: dict | None) -> tuple[str, ...]:
    supplied = () if reply is None else tuple(str(item).strip() for item in reply.get("description_english", ()))
    rendered: list[str] = []
    for index, source in enumerate(descriptions):
        english = supplied[index] if index < len(supplied) else ""
        rendered.append(english or _untranslated(source))
    return tuple(rendered)


_DESCRIPTION_GAP = 14.0


def _centered_heading(line_id: str, lines: dict, package: NonScripturePackage) -> bool:
    """A line alone on its printed row, set inside the table's width."""
    line = lines.get(line_id)
    if line is None:
        return False
    if any(other.row_index == line.row_index and other.line_id != line_id and other.text.strip() for other in lines.values()):
        return False
    cell_ids = {entry.source_line_id for entry in package.entries}
    for entry in package.entries:
        cell_ids.update(entry.related_line_ids)
    boxes = [lines[cell_id].bbox for cell_id in cell_ids if cell_id in lines]
    if not boxes:
        return False
    left = min(box[0] for box in boxes)
    right = max(box[2] for box in boxes)
    return left + 20 <= line.bbox[0] and line.bbox[2] <= right - 20


def _gap_groups(line) -> list[list]:
    """Words of one text-layer line, split where the printed gap is a column gap."""
    words = sorted((word for word in line.words if word.text.strip()), key=lambda word: word.bbox[0])
    groups: list[list] = []
    for word in words:
        if groups and word.bbox[0] - groups[-1][-1].bbox[2] < _DESCRIPTION_GAP:
            groups[-1].append(word)
        else:
            groups.append([word])
    return groups


def _regroup_description_cells(
    entry: NonScriptureEntry,
    descriptions: tuple[str, ...],
    lines: dict,
) -> tuple[str, ...]:
    """Draw each printed column of a description row as its own cell.

    A text-layer line that holds two columns is split where the printed
    gap is wide. English is split with it only when the draft's words pair
    one to one with those pieces by exact romanization. A hyphenated piece
    that wraps onto the next printed row under the same column is joined to
    the wrapped line. Only a column this function split is joined, so a cell
    that stays whole is never moved.
    """
    if not lines or len(entry.related_line_ids) != len(descriptions):
        return descriptions
    pieces: list[dict] = []
    for line_id, thai, shown in zip(entry.related_line_ids, entry.related_texts, descriptions):
        line = lines.get(line_id)
        english = not shown.startswith("[untranslated]")
        if line is None:
            pieces.append({"text": shown, "thai": thai.strip(), "english": english, "row": None, "x": None, "split": False})
            continue
        groups = _gap_groups(line)
        if len(groups) >= 2:
            thai_pieces = [" ".join(word.text for word in group) for group in groups]
            cells = None
            if english:
                words = shown.split()
                if len(words) == len(groups) and all(
                    normalize_roman_pali(thai_pali_to_roman(source)) == normalize_roman_pali(word)
                    for source, word in zip(thai_pieces, words)
                ):
                    cells = words
            else:
                cells = [_untranslated(source) for source in thai_pieces]
            if cells is not None:
                for group, source, cell in zip(groups, thai_pieces, cells):
                    pieces.append(
                        {
                            "text": cell,
                            "thai": source,
                            "english": english,
                            "row": line.row_index,
                            "x": (group[0].bbox[0], group[-1].bbox[2]),
                            "split": True,
                        }
                    )
                continue
        pieces.append(
            {
                "text": shown,
                "thai": thai.strip(),
                "english": english,
                "row": line.row_index,
                "x": (line.bbox[0], line.bbox[2]),
                "split": False,
            }
        )
    merged: list[dict] = []
    for piece in pieces:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous["split"]
            and not piece["split"]
            and piece["row"] is not None
            and previous["row"] is not None
            and piece["row"] == previous["row"] + 1
            and previous["thai"].endswith("-")
            and previous["english"] == piece["english"]
            and piece["x"][0] >= previous["x"][0] - 8
            and piece["x"][1] <= previous["x"][1] + 12
        ):
            thai = previous["thai"] + piece["thai"]
            text = previous["text"] + piece["text"] if piece["english"] else _untranslated(thai)
            merged[-1] = {**previous, "text": text, "thai": thai, "row": piece["row"], "split": True}
            continue
        merged.append(piece)
    return tuple(piece["text"] for piece in merged)


def _split_related(
    entry: NonScriptureEntry,
    relationships: tuple[LayoutRelationship, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Same-row attributes stay beside the name. Later lines stay below it.

    Without relationship evidence, every related line stays below the name.
    Nothing is paired because two strings look alike.
    """
    same_ids: set[str] = set()
    for item in relationships:
        if item.source_line_id != entry.source_line_id:
            continue
        if SAME_ROW in item.evidence and FOLLOWING_NAME_ROW not in item.evidence:
            same_ids.update(item.related_line_ids)
    same: list[str] = []
    following: list[str] = []
    for line_id, text in zip(entry.related_line_ids, entry.related_texts):
        if line_id in same_ids:
            same.append(text)
        else:
            following.append(text)
    following.extend(entry.related_texts[len(entry.related_line_ids) :])
    return tuple(same), tuple(following)


def _accepted_english(
    package: NonScripturePackage,
    parsed: dict | None,
) -> tuple[list[dict] | None, list[dict] | None]:
    if parsed is None:
        return None, None
    entries: list[dict] = []
    for index, entry in enumerate(package.entries):
        row = parsed["entries"][index] if index < len(parsed["entries"]) else None
        if row is None or str(row.get("thai", "")).strip() != entry.source_text.strip():
            entries.append({})
        else:
            entries.append(row)
    unresolved: list[dict] = []
    for index, line in enumerate(package.unresolved_lines):
        row = parsed["unresolved"][index] if index < len(parsed["unresolved"]) else None
        if row is None or str(row.get("thai", "")).strip() != line.text.strip():
            unresolved.append({})
        else:
            unresolved.append(row)
    return entries, unresolved


def _line_rows(
    package: NonScripturePackage,
    english: str | None,
    heading_line_ids: tuple[str, ...],
) -> tuple[tuple[FlowRow, ...], str]:
    parsed = None
    if english and english.strip():
        parsed = parse_nonscripture_response(package, english)
    followed = parsed is not None and parsed.get("followed_format")
    headings = set(heading_line_ids)
    rows: list[FlowRow] = []
    gaps = 0
    filled = 0
    for index, line in enumerate(package.unresolved_lines):
        reply = None
        if followed and index < len(parsed["unresolved"]):
            candidate = parsed["unresolved"][index]
            if str(candidate.get("thai", "")).strip() == line.text.strip():
                reply = candidate
        text, gap, got = _prose_or_marker(None if reply is None else reply.get("english"), fallback=line.text)
        gaps += gap
        filled += got
        kind = "heading" if line.line_id in headings else "paragraph"
        rows.append(FlowRow(kind, text))
    if package.entries:
        for entry in package.entries:
            rows.append(FlowRow("paragraph", entry.source_text, flag="unresolved"))
            rows.extend(FlowRow("paragraph", text, flag="unresolved") for text in entry.related_texts)
            gaps += 1
    return tuple(rows), _status_from_gaps(gaps, filled)


def _plain_paragraphs(english: str | None) -> tuple[tuple[FlowRow, ...], str]:
    lines = [line.strip() for line in (english or "").splitlines() if line.strip()]
    if not lines:
        return (), "untranslated"
    return tuple(FlowRow("paragraph", line) for line in lines), "rendered"


def _unpaired_source_rows(package: NonScripturePackage | None) -> list[FlowRow]:
    if package is None:
        return []
    rows: list[FlowRow] = []
    seen: set[str] = set()
    texts = {line.line_id: line.text for line in package.unresolved_lines}
    for entry in package.entries:
        texts[entry.source_line_id] = entry.source_text
        for line_id, text in zip(entry.related_line_ids, entry.related_texts):
            texts[line_id] = text
    for line_id in package.source_line_ids:
        if line_id in seen or line_id not in texts:
            continue
        rows.append(FlowRow("paragraph", texts[line_id], flag="unresolved"))
        seen.add(line_id)
    for entry in package.entries:
        for text in entry.related_texts[len(entry.related_line_ids) :]:
            rows.append(FlowRow("paragraph", text, flag="unresolved"))
    return rows


def _notice_page(
    pdf_page: int,
    layout: str,
    destination: Path | None,
    notice: str,
    status: str,
) -> PageRender:
    rows = (FlowRow("banner", f"PDF page {pdf_page}"), FlowRow("banner", notice))
    path = _write_rows(destination, rows) if destination is not None else None
    return _result(pdf_page, layout, status, False, notice, path=path, rows=rows)


def _prose_or_marker(english: object, fallback: str = "") -> tuple[str, int, int]:
    text = "" if english is None else str(english).strip()
    if text:
        return text, 0, 1
    return _untranslated(fallback), 1, 0


def _untranslated(source: str) -> str:
    source = source.strip()
    if source:
        return f"[untranslated] {source}"
    return "[untranslated]"


def _count_markers(texts: tuple[str, ...]) -> tuple[int, int]:
    gaps = sum(1 for text in texts if text.startswith("[untranslated]"))
    return gaps, len(texts) - gaps


def _status_from_gaps(gaps: int, filled: int) -> str:
    if gaps and filled:
        return "partial"
    if gaps or not filled:
        return "untranslated"
    return "rendered"


def _result(
    pdf_page: int,
    layout: str,
    status: str,
    translation_complete: bool,
    note: str,
    *,
    path: Path | None = None,
    rows: tuple[FlowRow, ...] = (),
    legacy_blocks: tuple[PdfBlock, ...] = (),
    pairing: PagePairing | None = None,
) -> PageRender:
    return PageRender(
        pdf_page=pdf_page,
        layout=layout,
        status=status,
        translation_complete=translation_complete,
        occupies_position=True,
        note=note,
        path=path,
        rows=rows,
        legacy_blocks=legacy_blocks,
        pairing=pairing,
    )


def _write_rows(
    destination: Path | None,
    rows: tuple[FlowRow, ...],
    columns: PageColumnMeasure | None = None,
) -> Path | None:
    """Save one sheet. The page number is not used to choose the size."""
    if destination is None:
        return None
    path = Path(destination)
    _refuse_protected(path)
    source = "\n".join(_row_text(row) for row in rows)
    font_path = font_path_for(source)
    doc = None
    for compact in (False, True):
        for size in SHEET_SIZES:
            attempt = pymupdf.open()
            if _draw_rows(attempt, rows, font_path, size, columns, compact=compact) and attempt.page_count == 1:
                doc = attempt
                break
            attempt.close()
        if doc is not None:
            break
    if doc is None:
        raise ValueError("This page does not fit on one sheet.")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    saved = pymupdf.open(path)
    extracted = "".join(page.get_text() for page in saved)
    saved.close()
    dropped = _dropped_characters(source.translate(PDF_REPLACEMENTS), extracted)
    if dropped:
        path.unlink(missing_ok=True)
        raise ValueError(f"The PDF font dropped characters {dropped!r}. The file was not kept.")
    return path


def _write_empty_page(path: Path) -> None:
    _refuse_protected(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    doc.save(path)
    doc.close()


def _draw_rows(
    doc: pymupdf.Document,
    rows: tuple[FlowRow, ...],
    font_path: Path,
    size: float,
    columns: PageColumnMeasure | None = None,
    compact: bool = False,
) -> bool:
    """Draw every row on the one sheet. A row that does not fit means this size failed.

    Compact leading is the second attempt. A dense abbreviation page keeps
    every description on the same single sheet instead of dropping lines.
    """
    page = _add_page(doc, font_path)
    gap = 1 if compact else 3
    y = MARGIN_TOP
    token_width = _table_token_width(rows, size, font_path)
    column_count = _table_column_count(rows)
    for row in rows:
        height = _row_height(
            row, size, font_path, columns, compact=compact, token_width=token_width, column_count=column_count
        )
        if y + height > MARGIN_BOTTOM:
            return False
        _draw_row(
            page, row, y, height, size, font_path, columns, token_width=token_width, column_count=column_count
        )
        y += height + gap
    return True


def _draw_row(
    page: pymupdf.Page,
    row: FlowRow,
    top: float,
    height: float,
    size: float,
    font_path: Path,
    columns: PageColumnMeasure | None = None,
    token_width: float | None = None,
    column_count: int = 1,
) -> None:
    if row.kind == "page_number":
        on_right = _page_number_on_right(row.left)
        if on_right:
            rect = pymupdf.Rect(PAGE_WIDTH / 2, top, MARGIN_RIGHT, top + height)
            align = 2
        else:
            rect = pymupdf.Rect(MARGIN_LEFT, top, PAGE_WIDTH / 2, top + height)
            align = 0
        _put(page, rect, row.left, size, align, font_path=font_path)
        return
    if row.kind == "columns":
        cells = row.cells or (row.left,)
        spans = _row_spans(row, columns, token_width, column_count)
        left = MARGIN_LEFT
        for index, (cell, span) in enumerate(zip(cells, spans)):
            shown = _drawn_cell(row, index, cell)
            _put(page, pymupdf.Rect(left, top, left + span - _COLUMN_PAD, top + height), shown, size, 0, font_path=font_path)
            left += span
        return
    if row.kind == "pair" and row.right:
        _put(page, pymupdf.Rect(MARGIN_LEFT, top, 360, top + height), row.left, size, 0, font_path=font_path)
        _put(page, pymupdf.Rect(370, top, MARGIN_RIGHT, top + height), row.right, size, 2, font_path=font_path)
        return
    if row.kind == "spacer":
        return
    if row.kind == "centered":
        _put(
            page,
            pymupdf.Rect(MARGIN_LEFT, top, MARGIN_RIGHT, top + height),
            _unresolved_prefix(row),
            size,
            1,
            font_path=font_path,
        )
        return
    if row.kind == "centered_heading":
        _put(
            page,
            pymupdf.Rect(MARGIN_LEFT, top, MARGIN_RIGHT, top + height),
            row.left,
            size,
            1,
            "bold",
            font_path=font_path,
        )
        return
    if row.kind == "heading":
        indent = row.edges[0] if row.edges else 0.0
        _put(
            page,
            pymupdf.Rect(MARGIN_LEFT + indent, top, MARGIN_RIGHT, top + height),
            _unresolved_prefix(row),
            size,
            0,
            "bold",
            font_path=font_path,
        )
        return
    if row.kind == "paragraph" and row.edges and row.flag != "ambiguous":
        _draw_indented_paragraph(page, row, top, size, font_path)
        return
    text = _row_text(row)
    font = "bold" if row.kind == "heading" else "body"
    _put(page, pymupdf.Rect(MARGIN_LEFT, top, MARGIN_RIGHT, top + height), text, size, 0, font, font_path=font_path)


def _row_text(row: FlowRow) -> str:
    if row.kind == "columns":
        return " ".join(cell for cell in row.cells if cell)
    if row.flag and row.flag != "supported":
        # "supported" records how a paired row was matched. The page does not print it.
        body = row.left or row.right
        return f"[{row.flag}] {body}".strip()
    if row.right:
        return f"{row.left} {row.right}".strip()
    return row.left


def _row_height(
    row: FlowRow,
    size: float,
    font_path: Path,
    columns: PageColumnMeasure | None = None,
    compact: bool = False,
    token_width: float | None = None,
    column_count: int = 1,
) -> float:
    slack = 2 if compact else 4
    extra = 1 if compact else 2
    if row.kind == "spacer":
        return row.edges[0] if row.edges else 0
    if row.kind == "paragraph" and row.edges and row.flag != "ambiguous":
        return _indented_paragraph_height(row, size, font_path) + (1 if compact else 2)
    if row.kind == "columns":
        cells = row.cells or (row.left,)
        spans = _row_spans(row, columns, token_width, column_count)
        shown = [_drawn_cell(row, index, cell) for index, cell in enumerate(cells)]
        return max(_block_height(cell or " ", span - _COLUMN_PAD, size, font_path) for cell, span in zip(shown, spans)) + extra
    if row.kind == "pair" and row.right:
        left = _block_height(row.left or " ", 300, size, font_path)
        right = _block_height(row.right, 165, size, font_path)
        return max(left, right, size + slack) + extra
    width = MARGIN_RIGHT - MARGIN_LEFT
    return max(size + slack, _block_height(_row_text(row) or " ", width, size, font_path)) + extra


def _draw_indented_paragraph(
    page: pymupdf.Page,
    row: FlowRow,
    top: float,
    size: float,
    font_path: Path,
) -> None:
    """The first line starts at the measured indent. A list wrap keeps its own indent."""
    indent, wrap = _paragraph_indents(row)
    width = MARGIN_RIGHT - MARGIN_LEFT
    font = _body_font(font_path)
    first, rest = _split_indented_line(_paragraph_text(row), width - indent, size, font)
    first_height = _block_height(first or " ", width - indent, size, font_path)
    _put(
        page,
        pymupdf.Rect(MARGIN_LEFT + indent, top, MARGIN_RIGHT, top + first_height),
        first,
        size,
        0,
        font_path=font_path,
    )
    if rest:
        rest_height = _block_height(rest, width - wrap, size, font_path)
        _put(
            page,
            pymupdf.Rect(MARGIN_LEFT + wrap, top + first_height, MARGIN_RIGHT, top + first_height + rest_height),
            rest,
            size,
            0,
            font_path=font_path,
        )


def _indented_paragraph_height(row: FlowRow, size: float, font_path: Path) -> float:
    indent, wrap = _paragraph_indents(row)
    width = MARGIN_RIGHT - MARGIN_LEFT
    font = _body_font(font_path)
    first, rest = _split_indented_line(_paragraph_text(row), width - indent, size, font)
    height = _block_height(first or " ", width - indent, size, font_path)
    if rest:
        height += _block_height(rest, width - wrap, size, font_path)
    return height


def _paragraph_text(row: FlowRow) -> str:
    """Source text, with an uncertain split marked in front of the line."""
    text = _shown(row.left)
    if row.flag == "uncertain":
        return f"[uncertain] {text}"
    if row.flag == "unresolved":
        return f"[unresolved] {text}"
    return text


def _unresolved_prefix(row: FlowRow) -> str:
    """A heading or centered line the pairing left in Thai is marked, as a paragraph is."""
    return f"[unresolved] {row.left}" if row.flag == "unresolved" else row.left


def _paragraph_indents(row: FlowRow) -> tuple[float, float]:
    """First-line indent, then the continuation indent. A preface continuation stays at the margin."""
    first = row.edges[0] if row.edges else 0.0
    wrap = row.edges[1] if len(row.edges) > 1 else 0.0
    return first, wrap


def _split_indented_line(text: str, first_width: float, size: float, font: pymupdf.Font) -> tuple[str, str]:
    """Return the first visual line and the unwrapped remainder."""
    if not text:
        return "", ""
    if font.text_length(text, fontsize=size) <= first_width:
        return text, ""
    buf = ""
    for index, char in enumerate(text):
        trial = buf + char
        if font.text_length(trial, fontsize=size) > first_width and buf:
            if not _THAI_IN_TEXT.search(text):
                # Latin text breaks at a space. Thai has no word spaces to prefer.
                space = buf.rfind(" ")
                if space > 0:
                    return buf[:space], text[space + 1 :]
            return buf, text[index:]
        buf = trial
    return buf, ""


def _table_token_width(rows: tuple[FlowRow, ...], size: float, font_path: Path) -> float:
    """Width of the abbreviation column, shared by every row on the page.

    A long token may use up to half the text width. The descriptions keep
    the rest, so a short gloss is not pushed against the right margin.
    """
    font = _body_font(font_path)
    width = MARGIN_RIGHT - MARGIN_LEFT
    longest = 0.0
    for row in rows:
        if row.flag != "table" or not row.cells:
            continue
        longest = max(longest, font.text_length(_shown(_drawn_cell(row, 0, row.cells[0] or " ")), fontsize=size))
    return min(max(longest + 10, 48), width * 0.45)


def _table_column_count(rows: tuple[FlowRow, ...]) -> int:
    """The widest abbreviation row on the page sets the columns for every row."""
    counts = [len(row.cells) for row in rows if row.flag == "table" and row.cells]
    return max(counts, default=1)


def _table_spans(column_count: int, token_width: float) -> list[float]:
    width = MARGIN_RIGHT - MARGIN_LEFT
    count = max(column_count, 1)
    if count == 1:
        return [width]
    token = min(token_width, width * 0.45)
    share = (width - token) / (count - 1)
    return [token, *([share] * (count - 1))]


def _row_spans(
    row: FlowRow,
    columns: PageColumnMeasure | None,
    token_width: float | None,
    column_count: int = 1,
) -> list[float]:
    cells = row.cells or (row.left,)
    if len(row.edges) >= len(cells) + 1:
        measured = _spans_from_source_edges(row.edges)
        if measured is not None and len(measured) == len(cells):
            return measured
    if row.flag == "table":
        return _table_spans(max(column_count, len(cells)), 48 if token_width is None else token_width)
    return _column_spans(len(cells), columns)


def _spans_from_source_edges(edges: tuple[float, ...]) -> list[float] | None:
    """Map source column edges onto the English text width."""
    if any(edges[index + 1] - edges[index] < 8 for index in range(len(edges) - 1)):
        return None
    left = edges[0]
    right = edges[-1]
    if right - left < 8:
        return None
    width = MARGIN_RIGHT - MARGIN_LEFT
    scaled = [MARGIN_LEFT + (edge - left) / (right - left) * width for edge in edges]
    return [scaled[index + 1] - scaled[index] for index in range(len(edges) - 1)]


def _column_spans(count: int, columns: PageColumnMeasure | None = None) -> list[float]:
    """Use the source page's columns. A page with no measured edges keeps fixed widths."""
    measured = None if columns is None else _spans_from_measure(columns, count)
    if measured is not None:
        return measured
    span = MARGIN_RIGHT - MARGIN_LEFT
    if count <= 1:
        return [span]
    if count == 2:
        weights = (0.58, 0.42)
    elif count == 3:
        weights = (0.38, 0.25, 0.37)
    else:
        share = 0.62 / (count - 1)
        weights = (0.38, *(share for _ in range(count - 1)))
    return [span * weight for weight in weights]


def _spans_from_measure(columns: PageColumnMeasure, count: int) -> list[float] | None:
    """Map the source column edges onto the English page. Return None when they do not fit."""
    if count == 3 and None not in (columns.name_x, columns.degree_x, columns.role_x):
        edges = [columns.name_x, columns.degree_x, columns.role_x, columns.right_x]
    elif count == 2 and columns.name_x is not None and columns.role_x is not None:
        edges = [columns.name_x, columns.role_x, columns.right_x]
    else:
        return None
    if any(edges[index + 1] - edges[index] < 8 for index in range(len(edges) - 1)):
        return None
    left = edges[0]
    right = edges[-1]
    width = MARGIN_RIGHT - MARGIN_LEFT
    scaled = [MARGIN_LEFT + (edge - left) / (right - left) * width for edge in edges]
    return [scaled[index + 1] - scaled[index] for index in range(count)]


_BODY_FONTS: dict[str, pymupdf.Font] = {}


def _body_font(font_path: Path) -> pymupdf.Font:
    key = str(font_path)
    font = _BODY_FONTS.get(key)
    if font is None:
        font = pymupdf.Font(fontfile=key)
        _BODY_FONTS[key] = font
    return font


def _drawn_cell(row: FlowRow, index: int, cell: str) -> str:
    """The abbreviation token is drawn in Roman letters.

    The stored cell stays in Thai so the checker can match the source.
    ``ที.สี.อ.`` is drawn ``Dī.Sī.A.``, the same form the sutta pages use.
    A description in a later column is already English and is left as written.
    """
    if row.flag == "table" and index == 0:
        return romanize_abbreviation_token(cell)
    return cell


def _shown(text: str) -> str:
    """Digits on the English page use Western numerals.

    Scripture and contents pages already do this when they are drawn.
    An index locator and a committee number are copied from the Thai page
    for the checker, and the drawing then uses the same digit map.
    A personal name stays in Thai. An abbreviation token is romanized
    before it reaches this map.
    """
    return text.translate(THAI_DIGITS).translate(PDF_REPLACEMENTS)


def _block_height(text: str, width: float, size: float, font_path: Path) -> float:
    """Height of wrapped text. Matches a text box closely enough that the line is not clipped."""
    font = _body_font(font_path)
    factor = font.ascender - font.descender
    lines = max(1, len(_fit_lines(_shown(text) or " ", width, size, font)))
    return lines * size * factor + size * 0.28


def _fit_lines(text: str, width: float, size: float, font: pymupdf.Font) -> list[str]:
    """Break text onto the lines a text box of this width can hold.

    A word with no spaces, such as a commentary name, breaks by character.
    The text box does not do that on its own, so a word wider than the
    column would otherwise be omitted.
    """
    if not text:
        return []
    if width <= 1:
        return [text]
    lines: list[str] = []
    for part in text.split("\n"):
        lines.extend(_fit_part(part, width, size, font))
    return lines


def _fit_part(text: str, width: float, size: float, font: pymupdf.Font) -> list[str]:
    if not text:
        return [""]
    lines: list[str] = []
    buf = ""
    current = 0.0
    piece = ""

    def place(token: str, buf: str, current: float) -> tuple[str, float]:
        advance = font.text_length(token, fontsize=size)
        if token.strip() and advance > width and "-" in token:
            bits = token.split("-")
            chunks = [bit + ("-" if index < len(bits) - 1 else "") for index, bit in enumerate(bits)]
            chunks = [chunk for chunk in chunks if chunk and chunk != token]
            if len(chunks) > 1:
                for chunk in chunks:
                    buf, current = place(chunk, buf, current)
                return buf, current
        if token.strip() and advance > width:
            for char in token:
                char_advance = font.text_length(char, fontsize=size)
                if current + char_advance > width and buf:
                    lines.append(buf)
                    buf = char
                    current = char_advance
                else:
                    buf += char
                    current += char_advance
            return buf, current
        if current > 0 and current + advance > width:
            lines.append(buf)
            if token.isspace():
                return "", 0.0
            return token, advance
        return buf + token, current + advance

    for char in text:
        if char.isspace() and piece:
            buf, current = place(piece, buf, current)
            piece = ""
            buf, current = place(char, buf, current)
            continue
        piece += char
    if piece:
        buf, current = place(piece, buf, current)
    if buf:
        lines.append(buf)
    return lines or [""]


def _put(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    size: float,
    align: int,
    font: str = "body",
    font_path: Path | None = None,
) -> None:
    if not text:
        return
    shown = _shown(text)
    if font_path is not None and rect.width > 1:
        # The row height was measured with the body face. Wrapping with that
        # face keeps every character inside the box.
        shown = "\n".join(_fit_lines(shown, rect.width, size, _body_font(font_path)))
    page.insert_textbox(rect, shown, fontname=font, fontsize=size, align=align)


def _add_page(doc: pymupdf.Document, font_path: Path) -> pymupdf.Page:
    page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    page.insert_font(fontname="body", fontfile=str(font_path))
    page.insert_font(fontname="bold", fontfile=str(bold_font_path(font_path)))
    return page


def _refuse_protected(path: Path) -> None:
    resolved = path.resolve()
    for item in (*PROTECTED_PATHS, *_EXTRA_PROTECTED):
        protected = item.resolve()
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"Refusing to write a protected artifact: {path}")

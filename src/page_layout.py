"""Read positioned lines and words from one PDF page's existing text layer.

The Volume 9 PDF already contains ABBYY FineReader text. This module
reads that text with PyMuPDF. It does not run OCR, write the PDF, or
replace ``extracted_pages.json``.

A line keeps the text and box PyMuPDF reports. Words keep their own
boxes. Reading order places side-by-side boxes on one row, then orders
rows from top to bottom and lines on a row from left to right. A shared
row is that geometric fact. It is not a title, locator, name, or role.

Disagreements compare this reading order, and the PDF text-layer order,
with the line order already stored in the extracted-pages artifact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pymupdf

from dtipitaka_search import PROJECT_ROOT


DEFAULT_PDF_PATH = PROJECT_ROOT / "data" / "input" / "9.พระสุตตันตปิฎก (สุตตันต. ๑).pdf"
DEFAULT_EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"

# Side-by-side lines share a row when their boxes overlap vertically and
# do not occupy the same horizontal span. Stacked prose stays separate.
_VERTICAL_OVERLAP = 0.5
_HORIZONTAL_OVERLAP_LIMIT = 0.2
_BOX_DECIMALS = 3


@dataclass(frozen=True)
class LayoutWord:
    """One word box from the PDF text layer, in that line's word order."""

    text: str
    bbox: tuple[float, float, float, float]
    block_index: int
    line_index: int
    word_index: int


@dataclass(frozen=True)
class LayoutLine:
    """One text-layer line and the words PyMuPDF assigned to it."""

    line_id: str
    text: str
    bbox: tuple[float, float, float, float]
    block_index: int
    line_index: int
    source_order: int
    row_index: int
    column_index: int
    reading_order: int
    words: tuple[LayoutWord, ...]


@dataclass(frozen=True)
class OrderDisagreement:
    """One index where a layout order differs from the saved extraction."""

    index: int
    extracted_line: str | None
    layout_line: str | None


@dataclass(frozen=True)
class PageLayout:
    """Positioned lines for one PDF page, plus order comparisons.

    ``lines`` is in reading order. ``source_order`` on each line is the
    text-layer order. ``pdf_text`` is the unmodified ``get_text()`` string.
    ``extracted_text`` is the string already stored for this page, or
    ``None`` when the artifact has no such page.
    """

    pdf_page: int
    page_width: float
    page_height: float
    lines: tuple[LayoutLine, ...]
    pdf_text: str
    extracted_text: str | None
    extraction_matches_pdf_text: bool
    pdf_text_disagreements: tuple[OrderDisagreement, ...]
    reading_order_disagreements: tuple[OrderDisagreement, ...]

    def lines_in_source_order(self) -> tuple[LayoutLine, ...]:
        """The same lines in text-layer order."""
        return tuple(sorted(self.lines, key=lambda line: line.source_order))

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready copy. Building it does not write a file."""
        return {
            "pdf_page": self.pdf_page,
            "page_width": self.page_width,
            "page_height": self.page_height,
            "pdf_text": self.pdf_text,
            "extracted_text": self.extracted_text,
            "extraction_matches_pdf_text": self.extraction_matches_pdf_text,
            "pdf_text_disagreements": [_disagreement_dict(item) for item in self.pdf_text_disagreements],
            "reading_order_disagreements": [
                _disagreement_dict(item) for item in self.reading_order_disagreements
            ],
            "lines": [_line_dict(line) for line in self.lines],
        }


def build_page_layout(
    pdf_page: int,
    *,
    pdf_path: Path | None = None,
    extracted_pages_path: Path | None = None,
) -> PageLayout:
    """Read one page from the PDF text layer and the saved extraction.

    The same files produce the same record. Nothing is written.
    """
    if pdf_page < 1:
        raise ValueError(f"PDF page numbers start at 1, got {pdf_page}")
    source = pdf_path if pdf_path is not None else DEFAULT_PDF_PATH
    extracted_path = (
        extracted_pages_path if extracted_pages_path is not None else DEFAULT_EXTRACTED_PAGES_PATH
    )
    document = pymupdf.open(source)
    try:
        if pdf_page > document.page_count:
            raise ValueError(f"PDF page {pdf_page} is outside a document of {document.page_count} pages")
        page = document[pdf_page - 1]
        pdf_text = page.get_text()
        drafts = _text_layer_lines(page)
        width = round(float(page.rect.width), _BOX_DECIMALS)
        height = round(float(page.rect.height), _BOX_DECIMALS)
    finally:
        document.close()

    extracted_text = _extracted_text(extracted_path, pdf_page)
    lines = _assign_reading_order(drafts)
    extracted_order = _order_lines(extracted_text or "")
    return PageLayout(
        pdf_page=pdf_page,
        page_width=width,
        page_height=height,
        lines=lines,
        pdf_text=pdf_text,
        extracted_text=extracted_text,
        extraction_matches_pdf_text=extracted_text is not None and pdf_text.strip() == extracted_text,
        pdf_text_disagreements=_compare_orders(extracted_order, _order_lines(pdf_text)),
        reading_order_disagreements=_compare_orders(
            extracted_order,
            tuple(line.text.strip() for line in lines if line.text.strip()),
        ),
    )


def _text_layer_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Every text-layer line, with the words reported for that line."""
    payload = page.get_text("dict")
    words_by_line: dict[tuple[int, int], list[tuple[Any, ...]]] = {}
    for word in page.get_text("words"):
        words_by_line.setdefault((int(word[5]), int(word[6])), []).append(word)

    drafts: list[dict[str, Any]] = []
    for block_index, block in enumerate(payload["blocks"]):
        if block.get("type") != 0:
            continue
        for line_index, line in enumerate(block.get("lines", [])):
            text = "".join(span.get("text", "") for span in line.get("spans", []))
            raw_words = words_by_line.pop((block_index, line_index), [])
            raw_words.sort(key=lambda word: int(word[7]))
            drafts.append(
                {
                    "text": text,
                    "bbox": _box(line["bbox"]),
                    "block_index": block_index,
                    "line_index": line_index,
                    "source_order": len(drafts),
                    "words": tuple(
                        LayoutWord(
                            text=str(word[4]),
                            bbox=_box(word[:4]),
                            block_index=int(word[5]),
                            line_index=int(word[6]),
                            word_index=int(word[7]),
                        )
                        for word in raw_words
                    ),
                }
            )
    if words_by_line:
        raise ValueError(
            f"PDF text layer has {sum(len(item) for item in words_by_line.values())} words "
            "that do not belong to a reported line"
        )
    return drafts


def _assign_reading_order(drafts: Sequence[dict[str, Any]]) -> tuple[LayoutLine, ...]:
    rows = _cluster_rows(drafts)
    lines: list[LayoutLine] = []
    for row_index, row in enumerate(rows):
        for column_index, draft in enumerate(row):
            source_order = int(draft["source_order"])
            lines.append(
                LayoutLine(
                    line_id=f"l{source_order}",
                    text=str(draft["text"]),
                    bbox=draft["bbox"],
                    block_index=int(draft["block_index"]),
                    line_index=int(draft["line_index"]),
                    source_order=source_order,
                    row_index=row_index,
                    column_index=column_index,
                    reading_order=len(lines),
                    words=draft["words"],
                )
            )
    return tuple(lines)


def _cluster_rows(drafts: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group boxes that sit beside each other. Do not join stacked lines."""
    ordered = sorted(drafts, key=lambda draft: (draft["bbox"][1], draft["bbox"][0], draft["source_order"]))
    rows: list[list[dict[str, Any]]] = []
    for draft in ordered:
        best_index: int | None = None
        best_overlap = 0.0
        for index, row in enumerate(rows):
            vertical = _vertical_overlap_ratio(draft["bbox"], _union_bbox(item["bbox"] for item in row))
            if vertical < _VERTICAL_OVERLAP:
                continue
            if any(
                _horizontal_overlap_ratio(draft["bbox"], item["bbox"]) >= _HORIZONTAL_OVERLAP_LIMIT
                for item in row
            ):
                continue
            if vertical > best_overlap:
                best_overlap = vertical
                best_index = index
        if best_index is None:
            rows.append([draft])
        else:
            rows[best_index].append(draft)
    rows.sort(key=lambda row: (min(item["bbox"][1] for item in row), min(item["bbox"][0] for item in row)))
    for row in rows:
        row.sort(key=lambda item: (item["bbox"][0], item["bbox"][1], item["source_order"]))
    return rows


def _extracted_text(path: Path, pdf_page: int) -> str | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        pages = json.load(handle)
    if not isinstance(pages, list):
        raise ValueError(f"Expected a list of pages in {path}")
    for page in pages:
        if isinstance(page, dict) and page.get("page") == pdf_page:
            text = page.get("text")
            return text if isinstance(text, str) else None
    return None


def _order_lines(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.splitlines() if line.strip())


def _compare_orders(extracted: Sequence[str], layout: Sequence[str]) -> tuple[OrderDisagreement, ...]:
    found: list[OrderDisagreement] = []
    for index in range(max(len(extracted), len(layout))):
        extracted_line = extracted[index] if index < len(extracted) else None
        layout_line = layout[index] if index < len(layout) else None
        if extracted_line != layout_line:
            found.append(
                OrderDisagreement(
                    index=index,
                    extracted_line=extracted_line,
                    layout_line=layout_line,
                )
            )
    return tuple(found)


# ---------------------------------------------------------------------------
# Page geometry
#
# Every measurement below is in PDF points, in the coordinate system the
# boxes above already use: the origin is the top-left corner of the page,
# x grows to the right and y grows downward. A measurement that the page
# does not support is ``None``. A value is never guessed.

ANCHOR_TOLERANCE = 8.0
"""Two left edges, or two right edges, within this many points are one anchor.
The same distance decides whether a line "starts at" an anchor. On the
Volume 9 and 10 pages checked, lines at one anchor vary by 1 to 3 points."""

MIN_MEASURED_WIDTH = 45.0
"""A line narrower than this does not vote for an anchor. It covers corner
numbers and one-word wraps, which sit at an edge by accident."""

MIN_BODY_LINES = 3
"""Lines needed at one left edge before it is a body-left margin."""

MIN_INDENT_LINES = 2
"""Lines needed at one inset left edge before it is an indent anchor."""

MIN_RIGHT_LINES = 3
"""Lines needed at one right edge before it is the right text edge."""

MIN_COLUMN_ROWS = 3
"""Same-row boxes needed at one inset left edge before it is a column anchor."""

INDENT_MIN_OFFSET = 12.0
INDENT_MAX_OFFSET = 80.0
"""An indent anchor sits this far to the right of the body-left margin. Each
step of a nested list sits this far to the right of the step before it."""

MIN_LADDER_RUNGS = 3
"""Left-edge groups, each one step inside the last, that make a nested list.
A margin that fewer than ``MIN_BODY_LINES`` lines share is accepted only as
the outer rung of such a ladder."""

RIGHT_EDGE_REACH = 25.0
"""A line whose right end is within this distance of the right text edge
reaches it."""

RIGHT_EDGE_SHORT = 60.0
"""A line whose right end is farther than this from the right text edge is
short of it. A line between the two distances is neither."""


@dataclass(frozen=True)
class LeftAnchor:
    """One group of left edges: its mean x in points and the lines that share it."""

    x: float
    lines: int


@dataclass(frozen=True)
class LineGeometry:
    """Geometric observations about one non-empty line. Nothing here is a role.

    ``left_offset`` is ``bbox[0] - body_left`` in points. ``right_gap`` is
    ``right_edge - bbox[2]`` in points. Every boolean is ``None`` when the
    anchor it compares against was not measured. ``row_index`` and
    ``column_index`` are copied from the layout line. ``shares_row`` means
    another line is on the same printed row. ``in_repeated_column`` means this
    line is not the first box of a shared row and starts at a column anchor
    that repeats on the page.
    """

    line_id: str
    left_offset: float | None
    right_gap: float | None
    starts_at_body_left: bool | None
    starts_at_indent: bool | None
    reaches_right_edge: bool | None
    short_of_right_edge: bool | None
    shares_row: bool
    in_repeated_column: bool
    row_index: int
    column_index: int


@dataclass(frozen=True)
class PageGeometry:
    """Margins, anchors and per-line observations for one page.

    ``left_anchors`` lists every group of left edges of the single-box lines
    that vote, from left to right, with the number of lines in each.
    ``body_left`` is the leftmost group that is a credible body margin. A group
    of at least ``MIN_BODY_LINES`` lines is one. A smaller group is one only
    when it is the outer rung of a ladder of at least ``MIN_LADDER_RUNGS``
    groups, each ``INDENT_MIN_OFFSET`` to ``INDENT_MAX_OFFSET`` points inside
    the last, with at least one well-supported rung: that is a nested list
    whose margin lines are few. When a group of two or more lines sits left of
    the group that would be chosen and is not part of such a ladder, the page
    does not show where the margin is, and ``body_left`` is ``None``.
    ``body_left_supported`` is true when ``body_left`` rests on at least
    ``MIN_BODY_LINES`` lines. ``indent_anchor`` is the leftmost group of at
    least ``MIN_INDENT_LINES`` lines, between ``INDENT_MIN_OFFSET`` and
    ``INDENT_MAX_OFFSET`` points inside the body-left margin. ``right_edge`` is the rightmost right end
    shared by at least ``MIN_RIGHT_LINES`` single-box lines. Each is the mean
    of its group and has a ``*_lines`` count that says how much supports it.
    ``column_anchors`` are left edges that repeat as the second or later box
    of at least ``MIN_COLUMN_ROWS`` shared rows. A catalogue, a table, an
    abbreviation list and a committee list all produce them, so they do not
    name a page type. ``measured_lines`` is the number of lines that voted.
    """

    pdf_page: int
    page_width: float
    page_height: float
    measured_lines: int
    body_left: float | None
    body_left_lines: int
    indent_anchor: float | None
    indent_lines: int
    right_edge: float | None
    right_edge_lines: int
    column_anchors: tuple[float, ...]
    lines: tuple[LineGeometry, ...]
    left_anchors: tuple[LeftAnchor, ...] = ()
    body_left_supported: bool = False

    def line(self, line_id: str) -> LineGeometry:
        for item in self.lines:
            if item.line_id == line_id:
                return item
        raise KeyError(line_id)

    def as_dict(self) -> dict[str, Any]:
        return {
            "pdf_page": self.pdf_page,
            "page_width": self.page_width,
            "page_height": self.page_height,
            "measured_lines": self.measured_lines,
            "body_left": self.body_left,
            "body_left_lines": self.body_left_lines,
            "indent_anchor": self.indent_anchor,
            "indent_lines": self.indent_lines,
            "right_edge": self.right_edge,
            "right_edge_lines": self.right_edge_lines,
            "column_anchors": list(self.column_anchors),
            "body_left_supported": self.body_left_supported,
            "left_anchors": [{"x": item.x, "lines": item.lines} for item in self.left_anchors],
            "lines": [
                {
                    "line_id": item.line_id,
                    "left_offset": item.left_offset,
                    "right_gap": item.right_gap,
                    "starts_at_body_left": item.starts_at_body_left,
                    "starts_at_indent": item.starts_at_indent,
                    "reaches_right_edge": item.reaches_right_edge,
                    "short_of_right_edge": item.short_of_right_edge,
                    "shares_row": item.shares_row,
                    "in_repeated_column": item.in_repeated_column,
                    "row_index": item.row_index,
                    "column_index": item.column_index,
                }
                for item in self.lines
            ],
        }


def measure_page_geometry(layout: PageLayout) -> PageGeometry:
    """Measure one page's margins and anchors from its layout lines.

    The same layout gives the same record. Only single-box rows whose line is
    at least ``MIN_MEASURED_WIDTH`` wide vote for the body-left margin, the
    indent anchor and the right edge, so side-by-side boxes and corner
    numbers do not move them. Nothing is read from the PDF again, and no
    text pattern is used.
    """
    if not isinstance(layout, PageLayout):
        raise TypeError("Geometry is measured from a page layout")
    content = [line for line in layout.lines if line.text.strip()]
    row_sizes: dict[int, int] = {}
    for line in content:
        row_sizes[line.row_index] = row_sizes.get(line.row_index, 0) + 1
    voters = [
        line
        for line in content
        if row_sizes[line.row_index] == 1 and line.bbox[2] - line.bbox[0] >= MIN_MEASURED_WIDTH
    ]

    lefts = _anchor_groups([line.bbox[0] for line in voters])
    body = _body_margin(lefts)
    body_left = _mean(body)
    indent = None
    if body_left is not None:
        indent = next(
            (
                group
                for group in lefts
                if len(group) >= MIN_INDENT_LINES
                and body_left + INDENT_MIN_OFFSET <= _mean(group) <= body_left + INDENT_MAX_OFFSET
            ),
            None,
        )
    indent_anchor = _mean(indent)

    rights = _anchor_groups([line.bbox[2] for line in voters])
    edge = next((group for group in reversed(rights) if len(group) >= MIN_RIGHT_LINES), None)
    right_edge = _mean(edge)

    anchors = _anchor_groups(
        [
            line.bbox[0]
            for line in content
            if row_sizes[line.row_index] > 1 and line.column_index > 0
        ]
    )
    column_anchors = tuple(
        round(_mean(group), _BOX_DECIMALS) for group in anchors if len(group) >= MIN_COLUMN_ROWS
    )

    observed: list[LineGeometry] = []
    for line in content:
        x0, _y0, x1, _y1 = line.bbox
        right_gap = None if right_edge is None else right_edge - x1
        observed.append(
            LineGeometry(
                line_id=line.line_id,
                left_offset=None if body_left is None else x0 - body_left,
                right_gap=right_gap,
                starts_at_body_left=None if body_left is None else abs(x0 - body_left) <= ANCHOR_TOLERANCE,
                starts_at_indent=None if indent_anchor is None else abs(x0 - indent_anchor) <= ANCHOR_TOLERANCE,
                reaches_right_edge=None if right_gap is None else right_gap <= RIGHT_EDGE_REACH,
                short_of_right_edge=None if right_gap is None else right_gap > RIGHT_EDGE_SHORT,
                shares_row=row_sizes[line.row_index] > 1,
                in_repeated_column=(
                    row_sizes[line.row_index] > 1
                    and line.column_index > 0
                    and any(abs(x0 - anchor) <= ANCHOR_TOLERANCE for anchor in column_anchors)
                ),
                row_index=line.row_index,
                column_index=line.column_index,
            )
        )
    return PageGeometry(
        pdf_page=layout.pdf_page,
        page_width=layout.page_width,
        page_height=layout.page_height,
        measured_lines=len(voters),
        body_left=_rounded(body_left),
        body_left_lines=0 if body is None else len(body),
        indent_anchor=_rounded(indent_anchor),
        indent_lines=0 if indent is None else len(indent),
        right_edge=_rounded(right_edge),
        right_edge_lines=0 if edge is None else len(edge),
        column_anchors=column_anchors,
        lines=tuple(observed),
        left_anchors=tuple(LeftAnchor(round(_mean(group), _BOX_DECIMALS), len(group)) for group in lefts),
        body_left_supported=body is not None and len(body) >= MIN_BODY_LINES,
    )


def _body_margin(groups: Sequence[Sequence[float]]) -> Sequence[float] | None:
    """The leftmost credible body margin among left-edge groups, or None.

    Groups are in left-to-right order. A group is credible when it has
    ``MIN_BODY_LINES`` lines, or when it starts a ladder (``_ladder``). A
    group of two or more lines that is neither, and lies left of the group
    that would be chosen, leaves the margin uncertain. A lone line that is
    neither is ignored: one line cannot say where a margin is.
    """
    uncertain = False
    for index, group in enumerate(groups):
        if len(group) >= MIN_BODY_LINES or _ladder(groups, index):
            return None if uncertain else group
        if len(group) >= 2:
            uncertain = True
    return None


def _ladder(groups: Sequence[Sequence[float]], start: int) -> bool:
    """Whether the groups from ``start`` rightward step inward like a nested list."""
    rungs = [groups[start]]
    for group in groups[start + 1 :]:
        offset = _mean(group) - _mean(rungs[-1])
        if offset < INDENT_MIN_OFFSET:
            continue
        if offset > INDENT_MAX_OFFSET:
            break
        rungs.append(group)
    return len(rungs) >= MIN_LADDER_RUNGS and any(len(group) >= MIN_BODY_LINES for group in rungs)


def _anchor_groups(values: Sequence[float]) -> list[list[float]]:
    """Sort values and chain those within ``ANCHOR_TOLERANCE`` of the previous one."""
    groups: list[list[float]] = []
    for value in sorted(values):
        if groups and value - groups[-1][-1] <= ANCHOR_TOLERANCE:
            groups[-1].append(value)
        else:
            groups.append([value])
    return groups


def _mean(group: Sequence[float] | None) -> float | None:
    if not group:
        return None
    return sum(group) / len(group)


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, _BOX_DECIMALS)


def _box(values: Sequence[float]) -> tuple[float, float, float, float]:
    return tuple(round(float(value), _BOX_DECIMALS) for value in values[:4])


def _union_bbox(boxes: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    listed = list(boxes)
    return (
        min(box[0] for box in listed),
        min(box[1] for box in listed),
        max(box[2] for box in listed),
        max(box[3] for box in listed),
    )


def _vertical_overlap_ratio(
    box: Sequence[float],
    other: Sequence[float],
) -> float:
    overlap = min(box[3], other[3]) - max(box[1], other[1])
    if overlap <= 0:
        return 0.0
    shorter = min(box[3] - box[1], other[3] - other[1])
    if shorter <= 0:
        return 0.0
    return overlap / shorter


def _horizontal_overlap_ratio(
    box: Sequence[float],
    other: Sequence[float],
) -> float:
    overlap = min(box[2], other[2]) - max(box[0], other[0])
    if overlap <= 0:
        return 0.0
    narrower = min(box[2] - box[0], other[2] - other[0])
    if narrower <= 0:
        return 0.0
    return overlap / narrower


def _line_dict(line: LayoutLine) -> dict[str, Any]:
    return {
        "line_id": line.line_id,
        "text": line.text,
        "bbox": list(line.bbox),
        "block_index": line.block_index,
        "line_index": line.line_index,
        "source_order": line.source_order,
        "row_index": line.row_index,
        "column_index": line.column_index,
        "reading_order": line.reading_order,
        "words": [
            {
                "text": word.text,
                "bbox": list(word.bbox),
                "block_index": word.block_index,
                "line_index": word.line_index,
                "word_index": word.word_index,
            }
            for word in line.words
        ],
    }


def _disagreement_dict(item: OrderDisagreement) -> dict[str, Any]:
    return {
        "index": item.index,
        "extracted_line": item.extracted_line,
        "layout_line": item.layout_line,
    }

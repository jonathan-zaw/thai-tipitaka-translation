"""Page geometry: margins, anchors and per-line observations.

The record is measured from the existing layout lines and holds geometric
facts only. The expected values are the measurements made on Volume 9 and
Volume 10 pages 13, 68, 22, 38, 16 and 41, and on Volume 10 page 73. PDF
page numbers start at 1 and are not the printed folios. The PDFs and
extracted pages are read and not written.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pymupdf  # noqa: E402

from gemini_batch_sample import VOLUME_10_PDF, VOLUME_10_ROOT  # noqa: E402
from page_layout import (  # noqa: E402
    DEFAULT_EXTRACTED_PAGES_PATH,
    DEFAULT_PDF_PATH,
    LayoutLine,
    PageGeometry,
    PageLayout,
    build_page_layout,
    measure_page_geometry,
)


def _v9(page: int):
    layout = build_page_layout(page, pdf_path=DEFAULT_PDF_PATH, extracted_pages_path=DEFAULT_EXTRACTED_PAGES_PATH)
    return layout, measure_page_geometry(layout)


def _v10(page: int):
    layout = build_page_layout(
        page,
        pdf_path=VOLUME_10_PDF,
        extracted_pages_path=VOLUME_10_ROOT / "extracted_pages.json",
    )
    return layout, measure_page_geometry(layout)


def _line(layout: PageLayout, geometry: PageGeometry, prefix: str):
    found = [item for item in layout.lines if item.text.strip().startswith(prefix)]
    if len(found) != 1:
        raise AssertionError(f"{prefix!r} matched {len(found)} lines")
    return found[0], geometry.line(found[0].line_id)


def _synthetic(boxes, rows=None, columns=None) -> PageLayout:
    """A layout from (x0, y0, x1, y1) boxes. ``rows`` and ``columns`` default to one box per row."""
    lines = []
    for number, box in enumerate(boxes):
        lines.append(
            LayoutLine(
                line_id=f"l{number}",
                text=f"line {number}",
                bbox=tuple(float(value) for value in box),
                block_index=number,
                line_index=0,
                source_order=number,
                row_index=number if rows is None else rows[number],
                column_index=0 if columns is None else columns[number],
                reading_order=number,
                words=(),
            )
        )
    return PageLayout(1, 530.0, 737.0, tuple(lines), "", None, False, (), ())


def _prose(count: int, left: float = 60.0, right: float = 470.0):
    return [(left, 80 + 22 * index, right, 100 + 22 * index) for index in range(count)]


class IndexingTests(unittest.TestCase):
    def test_pdf_pages_start_at_one_and_the_folio_is_not_the_index(self) -> None:
        layout, geometry = _v9(13)
        self.assertEqual((layout.pdf_page, geometry.pdf_page), (13, 13))
        document = pymupdf.open(DEFAULT_PDF_PATH)
        try:
            self.assertEqual(document[12].get_text(), layout.pdf_text)
        finally:
            document.close()
        # The printed folio on PDF page 13 is [๙], not 13.
        self.assertTrue(any(line.text.strip() == "[๙]" for line in layout.lines))
        layout_73, _geometry = _v10(73)
        self.assertTrue(any(line.text.strip() == "[๖๙]" for line in layout_73.lines))
        with self.assertRaises(ValueError):
            build_page_layout(0, pdf_path=DEFAULT_PDF_PATH, extracted_pages_path=DEFAULT_EXTRACTED_PAGES_PATH)

    def test_the_page_size_is_the_layout_size(self) -> None:
        layout, geometry = _v9(13)
        self.assertEqual((geometry.page_width, geometry.page_height), (layout.page_width, layout.page_height))
        self.assertAlmostEqual(geometry.page_width, 530.15, places=1)
        self.assertAlmostEqual(geometry.page_height, 737.05, places=1)


class RepresentativePageTests(unittest.TestCase):
    def test_volume_9_page_13_one_prose_column(self) -> None:
        layout, geometry = _v9(13)
        self.assertAlmostEqual(geometry.body_left, 59.8, delta=1.5)
        self.assertAlmostEqual(geometry.indent_anchor, 89.2, delta=1.5)
        self.assertAlmostEqual(geometry.right_edge, 471.4, delta=1.5)
        self.assertGreaterEqual(geometry.body_left_lines, 15)
        self.assertGreaterEqual(geometry.indent_lines, 6)
        self.assertEqual(geometry.column_anchors, ())
        self.assertFalse(any(item.shares_row or item.in_repeated_column for item in geometry.lines))
        # The line that opens the paragraph starts at the indent and reaches the edge.
        opening, opening_geometry = _line(layout, geometry, "พระสูตรที่มีองค์ประกอบ")
        self.assertTrue(opening_geometry.starts_at_indent)
        self.assertFalse(opening_geometry.starts_at_body_left)
        self.assertTrue(opening_geometry.reaches_right_edge)
        # "(๑)" starts at the body margin on the line after it.
        marker, marker_geometry = _line(layout, geometry, "(๑) งามในเบื้องต้น")
        self.assertTrue(marker_geometry.starts_at_body_left)
        self.assertFalse(marker_geometry.starts_at_indent)
        self.assertTrue(marker_geometry.reaches_right_edge)
        self.assertLess(opening.bbox[1], marker.bbox[1])
        # A short last line ends well before the edge.
        _short, short_geometry = _line(layout, geometry, "สูตรที่มีความงามครบทั้ง ๓")
        self.assertTrue(short_geometry.short_of_right_edge)
        self.assertFalse(short_geometry.reaches_right_edge)
        # The corner number is far from the body margin.
        _folio, folio_geometry = _line(layout, geometry, "[๙]")
        self.assertFalse(folio_geometry.starts_at_body_left)

    def test_volume_10_page_68_inline_enumeration_marker(self) -> None:
        layout, geometry = _v10(68)
        self.assertAlmostEqual(geometry.body_left, 58.1, delta=1.5)
        self.assertAlmostEqual(geometry.indent_anchor, 87.9, delta=1.5)
        self.assertAlmostEqual(geometry.right_edge, 474.3, delta=1.5)
        self.assertEqual(geometry.column_anchors, ())
        before, before_geometry = _line(layout, geometry, "ทิฏฐิชั่ว คือ (๑)")
        marker, marker_geometry = _line(layout, geometry, "(๓) อุปมาด้วยนักเลงสกา")
        self.assertTrue(before_geometry.starts_at_body_left)
        self.assertTrue(before_geometry.reaches_right_edge)
        self.assertTrue(marker_geometry.starts_at_body_left)
        self.assertTrue(marker_geometry.short_of_right_edge)
        self.assertLess(before.bbox[1], marker.bbox[1])
        _next, next_geometry = _line(layout, geometry, "ในที่สุด เจ้าปายาสิ")
        self.assertTrue(next_geometry.starts_at_indent)

    def test_volume_10_page_22_formula_lines_are_indented_and_short(self) -> None:
        layout, geometry = _v10(22)
        self.assertAlmostEqual(geometry.body_left, 58.5, delta=1.5)
        self.assertAlmostEqual(geometry.indent_anchor, 87.9, delta=1.5)
        self.assertGreaterEqual(geometry.indent_lines, 10)
        self.assertAlmostEqual(geometry.right_edge, 475.7, delta=2.0)
        formula, formula_geometry = _line(layout, geometry, "เพราะนามรูปเป็นปัจจัย วิญญาณจึงมี")
        self.assertTrue(formula_geometry.starts_at_indent)
        self.assertTrue(formula_geometry.short_of_right_edge)
        self.assertFalse(formula_geometry.reaches_right_edge)
        # Only a few rows hold side-by-side boxes, so at most one column repeats.
        self.assertLessEqual(len(geometry.column_anchors), 1)
        self.assertLess(sum(1 for item in geometry.lines if item.shares_row), 10)
        self.assertGreater(formula.bbox[2], 0)

    def test_volume_10_page_38_has_no_second_column(self) -> None:
        _layout, geometry = _v10(38)
        self.assertAlmostEqual(geometry.body_left, 57.5, delta=1.5)
        self.assertAlmostEqual(geometry.indent_anchor, 87.4, delta=1.5)
        self.assertGreaterEqual(geometry.indent_lines, 4)
        self.assertAlmostEqual(geometry.right_edge, 474.1, delta=1.5)
        self.assertEqual(geometry.column_anchors, ())
        self.assertFalse(any(item.shares_row for item in geometry.lines))

    def test_volume_9_page_16_two_column_block(self) -> None:
        layout, geometry = _v9(16)
        self.assertAlmostEqual(geometry.body_left, 59.3, delta=1.5)
        self.assertEqual(len(geometry.column_anchors), 1)
        self.assertAlmostEqual(geometry.column_anchors[0], 289.1, delta=2.0)
        self.assertGreaterEqual(sum(item.in_repeated_column for item in geometry.lines), 10)
        left, left_geometry = _line(layout, geometry, "(๑) พรหมชาลสูตร")
        right, right_geometry = _line(layout, geometry, "(๒) สามัญญผลสูตร")
        self.assertEqual(left.row_index, right.row_index)
        self.assertTrue(left_geometry.shares_row)
        self.assertFalse(left_geometry.in_repeated_column)
        self.assertTrue(right_geometry.in_repeated_column)
        self.assertFalse(left_geometry.starts_at_body_left)
        self.assertFalse(left_geometry.starts_at_indent)

    def test_volume_10_page_41_lifespan_table_column(self) -> None:
        layout, geometry = _v10(41)
        self.assertAlmostEqual(geometry.body_left, 58.8, delta=1.5)
        self.assertAlmostEqual(geometry.right_edge, 474.8, delta=1.5)
        self.assertEqual(len(geometry.column_anchors), 1)
        self.assertAlmostEqual(geometry.column_anchors[0], 359.9, delta=2.0)
        values = [item for item in geometry.lines if item.in_repeated_column]
        self.assertGreaterEqual(len(values), 5)
        # Most of the page is ordinary full-width prose.
        self.assertGreaterEqual(sum(bool(item.reaches_right_edge) for item in geometry.lines), 12)
        years = [line for line in layout.lines if line.text.strip().startswith("๘๔,๐๐๐ ปี")]
        self.assertEqual(len(years), 4)
        for line in years:
            item = geometry.line(line.line_id)
            self.assertTrue(item.in_repeated_column)
            self.assertTrue(item.shares_row)

    def test_a_repeated_column_does_not_make_a_page_a_catalogue(self) -> None:
        _layout, catalogue = _v9(16)
        _layout, table = _v10(41)
        _layout, abbreviations = _v10(73)
        for geometry in (catalogue, table, abbreviations):
            self.assertTrue(geometry.column_anchors)
            # The record offers anchors and counts only, never a page type.
            self.assertFalse(hasattr(geometry, "is_catalogue"))
            self.assertFalse(hasattr(geometry, "page_type"))
        # An abbreviation table repeats several columns and has no prose margin.
        self.assertGreaterEqual(len(abbreviations.column_anchors), 3)
        self.assertIsNone(abbreviations.body_left)
        self.assertIsNone(abbreviations.right_edge)
        # The catalogue and the table repeat one second column each, at different places.
        self.assertGreater(abs(catalogue.column_anchors[0] - table.column_anchors[0]), 40)


class LeftAnchorTests(unittest.TestCase):
    def test_left_anchors_are_sorted_and_counted(self) -> None:
        _layout, geometry = _v9(13)
        xs = [item.x for item in geometry.left_anchors]
        self.assertEqual(xs, sorted(xs))
        self.assertAlmostEqual(geometry.left_anchors[0].x, 59.8, delta=1.5)
        self.assertGreaterEqual(geometry.left_anchors[0].lines, 15)
        self.assertEqual(sum(item.lines for item in geometry.left_anchors), geometry.measured_lines)
        self.assertTrue(geometry.body_left_supported)
        self.assertEqual(geometry.as_dict()["left_anchors"][0]["lines"], geometry.left_anchors[0].lines)

    def test_nested_list_pages_keep_their_outer_margin(self) -> None:
        # The margin has one or two wide lines. Each next level sits about 25 to 30 points further in.
        for page, margin, levels in ((19, 54.6, 4), (20, 57.9, 4), (21, 61.9, 4), (22, 56.4, 4)):
            _layout, geometry = _v9(page)
            self.assertAlmostEqual(geometry.body_left, margin, delta=1.5, msg=page)
            self.assertFalse(geometry.body_left_supported, page)
            self.assertGreaterEqual(len(geometry.left_anchors), levels, page)
            self.assertGreater(geometry.indent_anchor, geometry.body_left + 12, page)
        _layout, geometry = _v10(102)
        self.assertAlmostEqual(geometry.body_left, 58.1, delta=1.5)
        self.assertEqual(geometry.body_left_lines, 1)

    def test_a_page_with_two_stray_lines_left_of_the_text_has_no_margin(self) -> None:
        # Two lines at x=86 and a body at x=146 do not show whether 86 is a margin or an indent.
        for page in (97, 98):
            _layout, geometry = _v10(page)
            self.assertEqual([item.lines for item in geometry.left_anchors][:2], [2, 16 if page == 97 else 20])
            self.assertIsNone(geometry.body_left, page)
            self.assertIsNone(geometry.indent_anchor, page)
            self.assertFalse(geometry.body_left_supported, page)
        # The ladder rule gives a margin when the groups step inward, as on page 100.
        _layout, geometry = _v10(100)
        self.assertAlmostEqual(geometry.body_left, 59.4, delta=1.5)

    def test_the_margin_rule_on_synthetic_groups(self) -> None:
        from page_layout import _body_margin

        def groups(*sizes_at):
            return [[x] * count for x, count in sizes_at]

        # A well-supported leftmost group is the margin.
        self.assertEqual(_body_margin(groups((60, 5), (90, 3))), [60] * 5)
        # A weak outer rung of a ladder with a well-supported rung is the margin.
        self.assertEqual(_body_margin(groups((55, 2), (85, 3), (112, 12), (140, 7))), [55] * 2)
        self.assertEqual(_body_margin(groups((58, 1), (87, 2), (114, 15), (138, 5))), [58])
        # A ladder with no well-supported rung is not a margin.
        self.assertIsNone(_body_margin(groups((55, 2), (85, 2), (112, 2))))
        # Two rungs are not a ladder, so two weak lines left of the text leave the margin unknown.
        self.assertIsNone(_body_margin(groups((86, 2), (146, 16))))
        # One stray line is ignored, because one line cannot say where a margin is.
        self.assertEqual(_body_margin(groups((20, 1), (60, 5))), [60] * 5)
        # A weak group left of a strong one that is not a ladder leaves the margin unknown.
        self.assertIsNone(_body_margin(groups((30, 2), (60, 5))))
        self.assertIsNone(_body_margin([]))


class UncertaintyTests(unittest.TestCase):
    def test_an_empty_page_has_no_measurement(self) -> None:
        geometry = measure_page_geometry(_synthetic([]))
        self.assertEqual(geometry.measured_lines, 0)
        self.assertIsNone(geometry.body_left)
        self.assertIsNone(geometry.indent_anchor)
        self.assertIsNone(geometry.right_edge)
        self.assertEqual(geometry.column_anchors, ())
        self.assertEqual(geometry.lines, ())

    def test_too_few_lines_leave_every_anchor_unmeasured(self) -> None:
        geometry = measure_page_geometry(_synthetic(_prose(2)))
        self.assertIsNone(geometry.body_left)
        self.assertIsNone(geometry.right_edge)
        item = geometry.lines[0]
        self.assertIsNone(item.left_offset)
        self.assertIsNone(item.right_gap)
        self.assertIsNone(item.starts_at_body_left)
        self.assertIsNone(item.starts_at_indent)
        self.assertIsNone(item.reaches_right_edge)
        self.assertIsNone(item.short_of_right_edge)

    def test_no_indent_anchor_is_invented(self) -> None:
        geometry = measure_page_geometry(_synthetic(_prose(6)))
        self.assertAlmostEqual(geometry.body_left, 60.0)
        self.assertAlmostEqual(geometry.right_edge, 470.0)
        self.assertIsNone(geometry.indent_anchor)
        self.assertEqual(geometry.indent_lines, 0)
        self.assertTrue(all(item.starts_at_indent is None for item in geometry.lines))
        self.assertTrue(all(item.starts_at_body_left for item in geometry.lines))

    def test_one_indented_line_is_not_enough_for_an_indent_anchor(self) -> None:
        boxes = _prose(5) + [(90, 300, 470, 320)]
        self.assertIsNone(measure_page_geometry(_synthetic(boxes)).indent_anchor)
        boxes = _prose(5) + [(90, 300, 470, 320), (91, 330, 470, 350)]
        self.assertAlmostEqual(measure_page_geometry(_synthetic(boxes)).indent_anchor, 90.5)

    def test_a_ragged_right_edge_is_not_measured(self) -> None:
        boxes = [(60, 80 + 22 * index, 200 + 40 * index, 100 + 22 * index) for index in range(6)]
        geometry = measure_page_geometry(_synthetic(boxes))
        self.assertIsNotNone(geometry.body_left)
        self.assertIsNone(geometry.right_edge)
        self.assertTrue(all(item.reaches_right_edge is None for item in geometry.lines))

    def test_narrow_lines_and_side_by_side_boxes_do_not_vote(self) -> None:
        narrow = [(300, 80 + 22 * index, 320, 100 + 22 * index) for index in range(6)]
        self.assertIsNone(measure_page_geometry(_synthetic(narrow)).body_left)
        boxes = [(60, 80, 200, 100), (300, 80, 470, 100), (60, 102, 200, 122), (300, 102, 470, 122), (60, 124, 200, 144), (300, 124, 470, 144)]
        geometry = measure_page_geometry(_synthetic(boxes, rows=[0, 0, 1, 1, 2, 2], columns=[0, 1, 0, 1, 0, 1]))
        self.assertEqual(geometry.measured_lines, 0)
        self.assertIsNone(geometry.body_left)
        self.assertEqual(geometry.column_anchors, (300.0,))
        self.assertEqual(sum(item.in_repeated_column for item in geometry.lines), 3)

    def test_a_column_needs_three_rows_to_repeat(self) -> None:
        boxes = [(60, 80, 200, 100), (300, 80, 470, 100), (60, 102, 200, 122), (300, 102, 470, 122)]
        geometry = measure_page_geometry(_synthetic(boxes, rows=[0, 0, 1, 1], columns=[0, 1, 0, 1]))
        self.assertEqual(geometry.column_anchors, ())
        self.assertFalse(any(item.in_repeated_column for item in geometry.lines))
        self.assertTrue(all(item.shares_row for item in geometry.lines))

    def test_edges_within_the_tolerance_are_one_anchor(self) -> None:
        boxes = [(60, 80, 470, 100), (66, 102, 470, 122), (63, 124, 470, 144), (200, 146, 470, 166)]
        geometry = measure_page_geometry(_synthetic(boxes))
        self.assertAlmostEqual(geometry.body_left, 63.0)
        self.assertEqual(geometry.body_left_lines, 3)

    def test_the_same_layout_gives_the_same_record(self) -> None:
        layout, first = _v9(13)
        self.assertEqual(first, measure_page_geometry(layout))
        self.assertEqual(first.as_dict(), measure_page_geometry(layout).as_dict())

    def test_only_a_page_layout_is_measured(self) -> None:
        with self.assertRaises(TypeError):
            measure_page_geometry("not a layout")  # type: ignore[arg-type]

    def test_every_non_empty_line_has_one_observation(self) -> None:
        layout, geometry = _v10(68)
        expected = [line.line_id for line in layout.lines if line.text.strip()]
        self.assertEqual([item.line_id for item in geometry.lines], expected)
        for line in layout.lines:
            if line.text.strip():
                item = geometry.line(line.line_id)
                self.assertEqual((item.row_index, item.column_index), (line.row_index, line.column_index))
        with self.assertRaises(KeyError):
            geometry.line("missing")


if __name__ == "__main__":
    unittest.main()

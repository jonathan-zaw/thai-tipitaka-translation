"""Shadow comparison of the page-geometry record with the guide detector.

Nothing here changes a renderer. The record is measured and compared with
the guide detector's own private measurements on every guide page of
Volumes 9 and 10, PDF pages 1 to 120 (74 pages). Every difference is
listed with its volume, PDF page number, coordinates, old value and new
value. A difference that is understood is named in a table below with its
reason, and the test fails when the set of differences changes, so nothing
is excluded silently. The baseline file is described in
``tests/geometry_parity.py``.
"""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock


TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import classified_pdf  # noqa: E402
import geometry_parity as parity  # noqa: E402
from page_layout import LayoutLine, PageLayout, measure_page_geometry  # noqa: E402


# Agreement tolerances, in PDF points.
BODY_TOLERANCE = 3.0
INDENT_TOLERANCE = 3.0
RIGHT_EDGE_TOLERANCE = 6.0
RIGHT_EDGE_NOTE_ABOVE = 3.0

# (volume, PDF page): why the old and new measurement differ.
BODY_EXCEPTIONS = {
    (10, 102): (
        "The old detector clusters left edges with a 14-point chain and counts every line, so the "
        "wide line at x=58.1 and a 65-point citation line at x=67.2 average to 62.7. The record "
        "keeps only wide lines and groups within 8 points, and reports 58.1, the margin of the "
        "wide line."
    ),
}
# Pages whose right edge differs by more than RIGHT_EDGE_NOTE_ABOVE. The old detector takes the
# largest right end; the record takes the rightmost group shared by three lines, so it is lower
# when one line overruns. The values are the old minus the new edge, in points.
RIGHT_EDGE_NOTES = {
    (9, 14): 3.3,
    (9, 25): 3.59,
    (9, 30): 3.06,
    (9, 34): 3.03,
    (9, 44): 3.61,
    (9, 45): 3.69,
    (9, 50): 4.36,
    (9, 53): 5.13,
    (9, 56): 3.54,
    (10, 39): 3.28,
}

# (volume, PDF page, line id): the 14-point and 8-point "near the body margin" tests disagree.
BODY_PREDICATE_DIFFERENCES = {
    (10, 102, "l26"): "x0=67.2 is 4.5 from the old body margin 62.7 (near within 14) and 9.1 from the record's 58.1 (not near within 8)",
}
# (volume, PDF page, line id): the 25-point "reaches the right edge" tests disagree because the
# record's right edge is a little lower than the old maximum.
REACH_PREDICATE_DIFFERENCES = {
    (9, 56, "l13"): "x1=439.4 is 26.2 from the old edge 465.6 (not within 25) and 22.7 from the record's 462.1 (within 25)",
    (10, 25, "l8"): "x1=446.3 is 26.2 from the old edge 472.5 (not within 25) and 24.8 from the record's 471.1 (within 25)",
}


class ParityTests(unittest.TestCase):
    pages: list[tuple[int, int, object, dict, object]]
    snapshot: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.pages = []
        cls.snapshot = {}
        for book in parity.BOOK_NUMBERS:
            for page in parity.PAGES:
                layout = parity.layout_for(book, page)
                if parity.guide_flow_rows(layout) is None:
                    continue
                measured = parity.old_guide_measurements(layout)
                cls.pages.append((book, page, layout, measured, measure_page_geometry(layout)))

    def test_there_are_74_guide_pages_and_every_one_is_measured_by_both(self) -> None:
        self.assertEqual(len(self.pages), 74)
        for book, page, _layout, measured, geometry in self.pages:
            self.assertIsNotNone(measured, (book, page))
            self.assertIsNotNone(geometry.body_left, (book, page))
            self.assertIsNotNone(geometry.indent_anchor, (book, page))
            self.assertIsNotNone(geometry.right_edge, (book, page))

    def test_body_left_agrees_within_three_points_except_the_named_page(self) -> None:
        off = {}
        for book, page, _layout, measured, geometry in self.pages:
            if abs(geometry.body_left - measured["body_left"]) > BODY_TOLERANCE:
                off[(book, page)] = (round(measured["body_left"], 1), geometry.body_left)
        self.assertEqual(set(off), set(BODY_EXCEPTIONS), f"body_left differences (old, new): {off}")
        self.assertEqual(off[(10, 102)], (62.7, 58.1))

    def test_the_five_hanging_list_pages_now_find_the_margin(self) -> None:
        # Before the ladder rule, body_left was 85.9, 113.6, 115.2, 108.8 and 120.9 on these pages.
        for book, page, expected_old in ((9, 19, 54.6), (9, 20, 57.9), (9, 21, 61.9), (9, 22, 56.4), (10, 102, 58.1)):
            geometry = next(item[4] for item in self.pages if item[:2] == (book, page))
            self.assertAlmostEqual(geometry.body_left, expected_old, delta=1.5, msg=(book, page))
            self.assertFalse(geometry.body_left_supported, (book, page))
            self.assertLess(geometry.body_left_lines, 3, (book, page))

    def test_indent_anchor_agrees_within_three_points_on_every_page(self) -> None:
        off = {
            (book, page): (round(measured["indent"], 1), geometry.indent_anchor)
            for book, page, _layout, measured, geometry in self.pages
            if abs(geometry.indent_anchor - measured["indent"]) > INDENT_TOLERANCE
        }
        self.assertEqual(off, {}, f"indent differences (old, new): {off}")

    def test_right_edge_agrees_within_six_points_and_larger_gaps_are_named(self) -> None:
        beyond = {}
        noted = {}
        for book, page, _layout, measured, geometry in self.pages:
            gap = measured["right_edge"] - geometry.right_edge
            if abs(gap) > RIGHT_EDGE_TOLERANCE:
                beyond[(book, page)] = (round(measured["right_edge"], 1), geometry.right_edge)
            if abs(gap) > RIGHT_EDGE_NOTE_ABOVE:
                noted[(book, page)] = round(gap, 2)
        self.assertEqual(beyond, {}, f"right_edge differences above {RIGHT_EDGE_TOLERANCE} (old, new): {beyond}")
        self.assertEqual(noted, RIGHT_EDGE_NOTES)

    def _predicate_differences(self, old_test, observation: str, edge_key: str):
        found = {}
        for book, page, _layout, measured, geometry in self.pages:
            for line in measured["singles"]:
                before = old_test(line, measured)
                after = getattr(geometry.line(line.line_id), observation)
                if before != after:
                    found[(book, page, line.line_id)] = (
                        [round(value, 1) for value in line.bbox],
                        round(measured[edge_key], 1),
                        before,
                        after,
                    )
        return found

    def test_the_body_margin_predicate_matches_starts_at_body_left(self) -> None:
        found = self._predicate_differences(parity.old_body_predicate, "starts_at_body_left", "body_left")
        self.assertEqual(set(found), set(BODY_PREDICATE_DIFFERENCES), f"body predicate differences: {found}")
        box, old_edge, before, after = found[(10, 102, "l26")]
        self.assertEqual((box[0], old_edge, before, after), (67.2, 62.7, True, False))

    def test_the_right_edge_predicate_matches_reaches_right_edge(self) -> None:
        found = self._predicate_differences(parity.old_reach_predicate, "reaches_right_edge", "right_edge")
        self.assertEqual(set(found), set(REACH_PREDICATE_DIFFERENCES), f"reach predicate differences: {found}")
        for key, (box, old_edge, before, after) in found.items():
            self.assertEqual((before, after), (False, True), key)
            self.assertGreater(old_edge - box[2], 25.0, key)

    def test_the_tolerance_difference_is_the_only_cause_of_the_body_predicate_difference(self) -> None:
        # The old predicate uses 14 points around its own body; the record uses 8 around its own.
        # Lines 8 to 14 points from the old body that the record also counts are the ones that flip.
        within_old = within_new = 0
        for _book, _page, _layout, measured, geometry in self.pages:
            for line in measured["singles"]:
                distance = abs(line.bbox[0] - measured["body_left"])
                within_old += distance <= 14
                within_new += bool(geometry.line(line.line_id).starts_at_body_left)
        # 1 of 1817 lines differs, and it differs in one direction only.
        self.assertEqual(within_old - within_new, 1)

    def test_the_baseline_matches_the_current_guide_rows_and_routing(self) -> None:
        baseline = json.loads(parity.BASELINE_PATH.read_text(encoding="utf-8"))
        problems = parity.compare_to_baseline(parity.current_snapshot(), baseline)
        self.assertEqual(problems, [], "\n" + "\n".join(problems))

    def test_the_baseline_documents_itself_and_holds_no_thai_text(self) -> None:
        text = parity.BASELINE_PATH.read_text(encoding="utf-8")
        baseline = json.loads(text)
        self.assertIn("Regenerate only on purpose", baseline["_about"])
        self.assertFalse(any("฀" <= char <= "๿" for char in text))
        pages = baseline["pages"]
        self.assertEqual(len(pages), 240)
        self.assertEqual(sum(1 for entry in pages.values() if entry["guide"] is not None), 74)
        for entry in pages.values():
            if entry["guide"] is not None:
                self.assertEqual(len(entry["guide"]["sha256"]), 64)
                self.assertTrue(all(len(row["text8"]) == 8 for row in entry["guide"]["rows"]))

    def test_a_changed_row_is_reported_row_by_row(self) -> None:
        baseline = json.loads(parity.BASELINE_PATH.read_text(encoding="utf-8"))
        snapshot = json.loads(json.dumps(baseline["pages"]))
        entry = snapshot["9:13"]["guide"]
        entry["sha256"] = "0" * 64
        entry["rows"][2]["edges"] = [99.0]
        snapshot["10:68"]["writer"] = "preface"
        problems = parity.compare_to_baseline(snapshot, baseline)
        self.assertEqual(len(problems), 2)
        self.assertTrue(any(problem.startswith("Volume 9 PDF page 13: row 2 ") for problem in problems))
        self.assertTrue(any("Volume 10 PDF page 68: routing writer 'guide' -> 'preface'" in problem for problem in problems))


def _no_observations(layout: PageLayout):
    """The real record with every line observation withheld, as if nothing were measured."""
    geometry = measure_page_geometry(layout)
    return replace(
        geometry,
        lines=tuple(
            replace(item, reaches_right_edge=None, starts_at_body_left=None) for item in geometry.lines
        ),
    )


def _guard_page(marker_x: float, previous_right: float) -> PageLayout:
    """Nine lines. Line 5 starts "(๑)" at ``marker_x`` after a line ending at ``previous_right``."""
    boxes = [
        (449, 55, 470, 71, "[๑]"),
        (88, 79, 470, 108, "ย่อหน้าแรกเริ่มที่ระยะย่อหน้าและยาวจนเต็มบรรทัด"),
        (59, 103, 471, 130, "บรรทัดต่อที่หนึ่งชิดขอบซ้ายและยาวเต็มบรรทัด"),
        (59, 126, 471, 152, "บรรทัดต่อที่สองชิดขอบซ้ายและยาวเต็มบรรทัด"),
        (59, 152, previous_right, 176, "บรรทัดต่อที่สามชิดขอบซ้ายและสิ้นสุดตามกำหนด"),
        (marker_x, 176, 471, 200, "(๑) ข้อแรกเริ่มที่ตำแหน่งที่ทดสอบและยาวเต็มบรรทัด"),
        (59, 200, 250, 222, "ต่อข้อแรกสั้น"),
        (89, 224, 471, 248, "๒. ข้อสองเริ่มที่ระยะย่อหน้าของรายการและยาวเต็มบรรทัด"),
        (89, 248, 471, 272, "๓. ข้อสามเริ่มที่ระยะย่อหน้าของรายการและยาวเต็มบรรทัด"),
    ]
    lines = tuple(
        LayoutLine(f"l{n}", text, (float(a), float(b), float(c), float(d)), n, 0, n, n, 0, n, ())
        for n, (a, b, c, d, text) in enumerate(boxes)
    )
    return PageLayout(1, 530.0, 737.0, lines, "", None, False, (), ())


def _starts_an_item(layout: PageLayout) -> bool:
    rows = classified_pdf.guide_flow_rows(layout)
    return any(row.left.startswith("(๑)") for row in rows)


class WiredPredicateTests(unittest.TestCase):
    """``guide_flow_rows`` reads two observations from the shared record.

    "The previous line reaches the right edge" and "this line starts at the
    body margin" are read from the record at the two guards. When the record
    holds no observation, the detector's own measurement decides.
    """

    SAMPLE_PAGES = ((9, 13), (9, 11), (9, 19), (10, 68), (10, 25), (10, 102))

    def test_without_observations_the_rows_equal_the_baseline(self) -> None:
        baseline = json.loads(parity.BASELINE_PATH.read_text(encoding="utf-8"))["pages"]
        for book, page in self.SAMPLE_PAGES:
            layout = parity.layout_for(book, page)
            with mock.patch.object(classified_pdf, "measure_page_geometry", _no_observations):
                rows = classified_pdf.guide_flow_rows(layout)
            self.assertEqual(parity.row_hash(rows), baseline[f"{book}:{page}"]["guide"]["sha256"], (book, page))

    def test_with_observations_the_rows_equal_the_baseline(self) -> None:
        baseline = json.loads(parity.BASELINE_PATH.read_text(encoding="utf-8"))["pages"]
        for book, page in self.SAMPLE_PAGES:
            rows = classified_pdf.guide_flow_rows(parity.layout_for(book, page))
            self.assertEqual(parity.row_hash(rows), baseline[f"{book}:{page}"]["guide"]["sha256"], (book, page))

    def test_a_marker_three_points_off_the_margin_joins_the_paragraph(self) -> None:
        layout = _guard_page(marker_x=62, previous_right=471)
        self.assertFalse(_starts_an_item(layout))

    def test_a_marker_ten_points_off_the_margin_starts_an_item(self) -> None:
        # 10 points is inside the old 14-point test and outside the record's 8-point test.
        layout = _guard_page(marker_x=69, previous_right=471)
        measured = parity.old_guide_measurements(layout)
        marker = next(line for line in layout.lines if line.line_id == "l5")
        self.assertTrue(parity.old_body_predicate(marker, measured))
        geometry = measure_page_geometry(layout)
        self.assertFalse(geometry.line("l5").starts_at_body_left)
        self.assertTrue(_starts_an_item(layout))

    def test_the_old_fourteen_point_result_returns_when_the_record_has_no_observation(self) -> None:
        layout = _guard_page(marker_x=69, previous_right=471)
        with mock.patch.object(classified_pdf, "measure_page_geometry", _no_observations):
            self.assertFalse(_starts_an_item(layout))

    def test_the_reach_boundary_is_twenty_five_points_from_the_edge(self) -> None:
        # The right edge of this page is 471. A previous line ending 24 points short reaches it.
        reached = _guard_page(marker_x=59, previous_right=447)
        self.assertTrue(measure_page_geometry(reached).line("l4").reaches_right_edge)
        self.assertFalse(_starts_an_item(reached))
        # One ending 27 points short does not, so the marker starts an item.
        short = _guard_page(marker_x=59, previous_right=444)
        self.assertFalse(measure_page_geometry(short).line("l4").reaches_right_edge)
        self.assertTrue(_starts_an_item(short))


if __name__ == "__main__":
    unittest.main()

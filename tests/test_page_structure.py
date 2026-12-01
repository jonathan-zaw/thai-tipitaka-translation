"""Tests for printed-page structure detection.

Fixtures are the extracted page strings. Page numbers appear here only
as fixture selectors. The detector has no page-number branch.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_structure import analyze_structure  # noqa: E402


EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"


def _pages() -> dict[int, str]:
    payload = json.loads(EXTRACTED_PAGES_PATH.read_text(encoding="utf-8"))
    return {int(page["page"]): page["text"] or "" for page in payload}


def _of(structure, kind: str) -> list:
    return [element for element in structure.elements if element.kind == kind]


class PageStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not EXTRACTED_PAGES_PATH.is_file():
            raise unittest.SkipTest(f"Missing extracted pages: {EXTRACTED_PAGES_PATH}")
        cls.pages = _pages()

    def _structure(self, page: int):
        return analyze_structure(
            self.pages[page],
            self.pages.get(page - 1),
            self.pages.get(page + 1),
            pdf_page=page,
        )

    def test_page_77_structure_follows_the_extracted_text(self) -> None:
        structure = self._structure(77)
        self.assertEqual(structure.detection_status, "detected")
        self.assertEqual("".join(element.text for element in structure.elements), self.pages[77])
        # This extraction has no พระสุตตันตปิฎก line. The two จูฬศีล
        # lines are headings, one in the opening and one in the body.
        self.assertEqual(_of(structure, "running_header"), [])
        openings = _of(structure, "opening_fragment")
        self.assertEqual([element.text.strip() for element in openings], ["สูตร]"])
        headings = _of(structure, "heading")
        self.assertEqual([element.text.strip() for element in headings], ["จูฬศีล", "จูฬศีล"])
        self.assertEqual([element.occurrence for element in headings], [1, 2])
        numbers = _of(structure, "printed_page_number")
        self.assertEqual([(element.text.strip(), element.number) for element in numbers], [("๓", "3")])
        markers = _of(structure, "paragraph_marker")
        self.assertEqual([element.text.strip() for element in markers], ["[๖]", "[๗]", "[๘]"])
        self.assertEqual([element.number for element in markers], ["6", "7", "8"])
        items = _of(structure, "numbered_item")
        self.assertEqual([element.number for element in items], ["1", "2", "3"])
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["1", "2", "3"])
        self.assertIn("๑๘๙", notes[1].text)
        for note in notes:
            self.assertNotRegex(note.text.strip(), r"^[๐-๙]+\.")
        for item in items:
            self.assertRegex(item.text.strip(), r"^[๐-๙]+\.")
        self.assertLess(
            structure.elements.index(headings[0]),
            structure.elements.index(markers[0]),
        )
        self.assertLess(
            structure.elements.index(markers[0]),
            structure.elements.index(headings[1]),
        )
        self.assertLess(
            structure.elements.index(items[-1]),
            structure.elements.index(notes[0]),
        )

    def test_marker_stays_with_the_following_paragraph(self) -> None:
        structure = self._structure(77)
        elements = list(structure.elements)
        for index, element in enumerate(elements):
            if element.kind != "paragraph_marker":
                continue
            self.assertIn("following element", element.reason)
            follower = elements[index + 1]
            self.assertIn(follower.kind, {"paragraph", "numbered_item"})
            self.assertIn("preceding paragraph marker", follower.reason)

    def test_page_76_keeps_its_closing_fragment_and_not_the_next_page(self) -> None:
        structure = self._structure(76)
        self.assertEqual(structure.detection_status, "detected")
        text = "".join(element.text for element in structure.elements)
        self.assertEqual(text, self.pages[76])
        fragments = _of(structure, "closing_fragment")
        self.assertEqual([element.text.strip() for element in fragments], ["[๑. พรหมชาล"])
        self.assertNotIn("สูตร]", text)
        self.assertNotIn("จูฬศีล", text)
        self.assertTrue(any("next page" in element.reason for element in fragments))

    def test_page_78_list_footnotes_and_trailing_numeral(self) -> None:
        structure = self._structure(78)
        self.assertEqual(structure.detection_status, "review_required")
        items = _of(structure, "numbered_item")
        self.assertEqual([element.number for element in items], [str(number) for number in range(4, 15)])
        self.assertIn("แก่เวลา", items[3].text)
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["1", "2"])
        trailing = structure.elements[-1]
        self.assertEqual(trailing.text.strip(), "๔")
        self.assertEqual(trailing.confidence, "low")
        self.assertEqual(trailing.number, "4")
        self.assertTrue(any(warning["code"] == "low_confidence_element" for warning in structure.warnings))

    def test_page_80_keeps_inline_numbers_inside_the_list_item(self) -> None:
        structure = self._structure(80)
        items = _of(structure, "numbered_item")
        self.assertEqual([element.number for element in items], ["2", "3", "4", "5"])
        self.assertIn("๑๐ ตา", items[2].text)
        self.assertNotIn("10", [element.number for element in items])

    def test_page_82_has_two_section_headings(self) -> None:
        structure = self._structure(82)
        self.assertEqual(structure.detection_status, "detected")
        self.assertEqual(_of(structure, "running_header")[0].text.strip(), "พระสุตตันตปิฎก ทีฆนิกาย สีลขันธวรรค")
        self.assertEqual(_of(structure, "opening_fragment")[0].text.strip(), "[๑. พรหมชาล")
        headings = [element.text.strip() for element in _of(structure, "heading")]
        self.assertEqual(headings, ["มัชฌิมศีล จบ", "มหาศีล"])
        self.assertEqual([element.number for element in _of(structure, "footnote")], ["1", "2", "3"])

    def test_pages_83_and_86_leave_detached_numbers_for_review(self) -> None:
        for page in (83, 86):
            structure = self._structure(page)
            self.assertEqual(structure.detection_status, "review_required", page)
            notes = _of(structure, "footnote")
            self.assertGreaterEqual(len(notes), 2, page)
            gloss = notes[-2]
            number = notes[-1]
            self.assertIsNone(gloss.number, page)
            self.assertEqual(gloss.confidence, "low", page)
            self.assertIn("หมายถึง" if page == 83 else "ที.สี.อ.", gloss.text)
            self.assertEqual(number.text.strip(), "๑", page)
            self.assertEqual(number.number, "1", page)
            self.assertEqual(number.confidence, "low", page)
            self.assertNotEqual(number.kind, "printed_page_number")
            page_numbers = _of(structure, "printed_page_number")
            self.assertTrue(all(element.confidence == "high" for element in page_numbers), page)
            self.assertNotIn("1", [element.number for element in page_numbers])

    def test_pages_84_and_87_have_footnotes_so_they_are_not_the_empty_case(self) -> None:
        # Both pages were inspected. Page 84 jams the footnote number
        # against the word. Page 87 starts the note with "๑ " and
        # continues the citation on the next line.
        page_84 = self._structure(84)
        self.assertEqual([element.number for element in _of(page_84, "footnote")], ["1"])
        self.assertIn("โลกายตศาสตร์", _of(page_84, "footnote")[0].text)
        page_87 = self._structure(87)
        self.assertEqual(page_87.detection_status, "review_required")
        self.assertEqual([element.number for element in _of(page_87, "footnote")], ["1"])
        headings = _of(page_87, "heading")
        self.assertIn("มูลเหตุที่ ๒", [element.text.strip() for element in headings])
        uncertain = next(element for element in headings if element.text.strip() == "มูลเหตุที่ ๒")
        self.assertEqual(uncertain.confidence, "low")

    def test_page_91_has_no_footnote_block(self) -> None:
        structure = self._structure(91)
        self.assertEqual(structure.detection_status, "detected")
        self.assertEqual(_of(structure, "footnote"), [])
        self.assertEqual(_of(structure, "printed_page_number")[-1].number, "17")
        self.assertEqual("".join(element.text for element in structure.elements), self.pages[91])


class DetectorRuleTests(unittest.TestCase):
    def test_thai_numerals_are_normalized_and_the_source_span_is_kept(self) -> None:
        structure = analyze_structure("[๑๐] ข้อความ\n๑๒. รายการ\n")
        marker = _of(structure, "paragraph_marker")[0]
        item = _of(structure, "numbered_item")[0]
        self.assertEqual(marker.text.strip(), "[๑๐]")
        self.assertEqual(marker.number, "10")
        self.assertEqual(item.text.strip(), "๑๒. รายการ")
        self.assertEqual(item.number, "12")

    def test_duplicate_markers_are_kept_in_order(self) -> None:
        structure = analyze_structure("[๖] หนึ่ง\n[๖] สอง\n")
        markers = _of(structure, "paragraph_marker")
        self.assertEqual(len(markers), 2)
        self.assertEqual([element.number for element in markers], ["6", "6"])
        self.assertEqual([element.occurrence for element in markers], [1, 2])
        self.assertEqual([element.order for element in structure.elements], [1, 2, 3, 4])

    def test_repeated_headings_get_separate_occurrences(self) -> None:
        thai = "จูฬศีล\n๓\nข้อความ”\nจูฬศีล\n[๗] ต่อ\n"
        structure = analyze_structure(thai)
        headings = _of(structure, "heading")
        self.assertEqual([element.occurrence for element in headings], [1, 2])
        self.assertEqual([element.element_id for element in headings], ["e1", "e4"])

    def test_a_counted_pair_stays_inside_one_footnote(self) -> None:
        thai = (
            "๔ปุพเพนิวาส หมายถึงชีวิตในชาติก่อนอาจ ๑ ชาติบ้าง\n"
            "๒ ชาติบ้าง (ที.ม.อ.๑/๑)\n"
        )
        structure = analyze_structure(thai)
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["4"])
        self.assertIn("๒ ชาติบ้าง", notes[0].text)

    def test_a_list_item_is_not_a_footnote(self) -> None:
        thai = "๑. พระสมณโคดมทรงเว้น\n๒. อีกข้อ\n๑ คำว่า ตัวอย่าง หมายถึง คำอธิบาย (ที.สี.อ. ๑/๑)\n"
        structure = analyze_structure(thai)
        self.assertEqual([element.number for element in _of(structure, "numbered_item")], ["1", "2"])
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["1"])
        self.assertNotRegex(notes[0].text.strip(), r"^[๐-๙]+\.")

    def test_a_parenthetical_number_stays_inside_the_item(self) -> None:
        structure = analyze_structure("๑. ข้อ (๑) และข้อ (๒) ในบรรทัดเดียวกัน\n")
        self.assertEqual(len(_of(structure, "numbered_item")), 1)
        self.assertEqual(_of(structure, "footnote"), [])
        self.assertIn("(๑)", _of(structure, "numbered_item")[0].text)

    def test_neighbor_text_is_not_inserted(self) -> None:
        thai = "[๑. พรหมชาล\n๑ หมายถึง คำอธิบาย (ที.สี.อ. ๑/๑)\n"
        neighbor = "สูตร]\nจูฬศีล\n"
        structure = analyze_structure(thai, next_thai=neighbor)
        self.assertEqual("".join(element.text for element in structure.elements), thai)
        self.assertNotIn("สูตร]", "".join(element.text for element in structure.elements))
        self.assertNotIn("จูฬศีล", "".join(element.text for element in structure.elements))

    def test_a_trailing_footnote_digit_is_not_a_second_page_number(self) -> None:
        thai = (
            "๒๘\n"
            "ไม่พ้นไปจากนี้ ฯลฯ๑ อันเป็นเหตุ\n"
            "ความเต็มเหมือนสัสสตทิฏฐิ ข้อ ๓๖ และ ๓๗\n"
            "[๑. พรหมชาล\n"
            "๑"
        )
        structure = analyze_structure(thai)
        page_numbers = _of(structure, "printed_page_number")
        self.assertEqual([element.number for element in page_numbers], ["28"])
        notes = _of(structure, "footnote")
        self.assertTrue(any(element.text.strip() == "๑" and element.number == "1" for element in notes))
        cross = next(element for element in notes if "ความเต็มเหมือน" in element.text)
        self.assertNotIn("ความเต็มเหมือน", _of(structure, "paragraph")[0].text)
        self.assertIsNone(cross.number)
        self.assertEqual("".join(element.text for element in structure.elements), thai)

    def test_a_cross_reference_line_is_a_footnote(self) -> None:
        thai = (
            "[๖๘] ๑๗. ข้อที่สิบเจ็ด จึงน้อมไปเพื่อเป็นผู้สงบ’\n"
            "ความเต็มเหมือนสัสสตทิฏฐิ ข้อ ๓๖ และ ๓๗\n"
        )
        structure = analyze_structure(thai)
        item = _of(structure, "numbered_item")[0]
        self.assertNotIn("ความเต็มเหมือน", item.text)
        notes = _of(structure, "footnote")
        self.assertEqual(len(notes), 1)
        self.assertIn("ความเต็มเหมือนสัสสตทิฏฐิ ข้อ ๓๖ และ ๓๗", notes[0].text)
        self.assertEqual(notes[0].confidence, "high")

    def test_a_numbered_cross_reference_is_not_swallowed_by_the_previous_note(self) -> None:
        thai = (
            "ข้อความ\n"
            "๑ หมายถึง คำอธิบาย (ที.สี.อ. ๑/๑)\n"
            "๒ ความเต็มเหมือนในข้อ ๑๖๕\n"
        )
        structure = analyze_structure(thai)
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["1", "2"])
        self.assertNotIn("ความเต็มเหมือน", notes[0].text)
        self.assertIn("ความเต็มเหมือนในข้อ ๑๖๕", notes[1].text)

    def test_a_following_digit_joins_the_unnumbered_cross_reference(self) -> None:
        thai = (
            "สำรวม ฯลฯ๑ ท่านกล่าว\n"
            "ความเต็มเหมือนในข้อ ๑๖๕\n"
            "๑\n"
        )
        structure = analyze_structure(thai)
        notes = _of(structure, "footnote")
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].number, "1")
        self.assertIn("ความเต็มเหมือนในข้อ ๑๖๕", notes[0].text)
        self.assertTrue(notes[0].text.rstrip().endswith("๑"))
        self.assertNotIn("ความเต็มเหมือน", _of(structure, "paragraph")[0].text)
        self.assertEqual("".join(element.text for element in structure.elements), thai)

    def test_a_parenthesis_marker_joins_its_cross_reference(self) -> None:
        thai = (
            "รับสัมผัส (ผัสสะ)๑ ทางตา\n"
            "ความเต็มเหมือนในสามัญญผลสูตร ข้อ ๑๙๔\n"
            "๑\n"
        )
        structure = analyze_structure(thai)
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["1"])
        self.assertNotIn("ความเต็มเหมือน", _of(structure, "paragraph")[0].text)

    def test_a_wrapped_cross_reference_stays_one_footnote(self) -> None:
        thai = (
            "ข้อความ ฯลฯ๑ จบความ\n"
            "๑ ความเต็มเหมือนในสามัญญผลสูตรข้อ ๑๙๐ คือ เพิ่มจูฬศีล\n"
            "สติสัมปชัญญะเข้ามา\n"
        )
        structure = analyze_structure(thai)
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["1"])
        self.assertIn("สติสัมปชัญญะเข้ามา", notes[0].text)
        self.assertNotIn("ความเต็มเหมือน", _of(structure, "paragraph")[0].text)

    def test_a_cross_reference_does_not_absorb_the_next_numbered_note(self) -> None:
        thai = (
            "ข้อความ ฯลฯ๑\n"
            "๑ ความเต็มเหมือนในอัมพัฏฐสูตร ข้อ ๒๕๕\n"
            "๒ ครั้งนั้นไม่มีผู้ประจำ หน้าที่ (ขุ.อุ.อ. ๓๗/๒๓๐)\n"
        )
        structure = analyze_structure(thai)
        cross = next(element for element in structure.elements if "ความเต็มเหมือน" in element.text)
        self.assertEqual(cross.kind, "footnote")
        self.assertEqual(cross.number, "1")
        self.assertNotIn("ครั้งนั้น", cross.text)
        self.assertNotIn("(ขุ.", cross.text)
        following = next(element for element in structure.elements if "ครั้งนั้น" in element.text)
        self.assertEqual(following.kind, "footnote")
        self.assertEqual(following.number, "2")
        self.assertIn("(ขุ.อุ.อ. ๓๗/๒๓๐)", following.text)

    def test_a_citation_three_lines_under_the_number_stays_one_footnote(self) -> None:
        thai = (
            "สมัยนั้นท่านพระนาคิตะเป็นพระพุทธอุปัฏฐาก๒\n"
            "๑ ความเต็มเหมือนในอัมพัฏฐสูตร ข้อ ๒๕๕\n"
            "๒ ครั้งปฐมโพธิกาลไม่มีพระพุทธอุปัฏฐากประจำ ฉะนั้น บางคราว\n"
            "ท่านพระนาคิตะทำหน้าที่ บางคราวท่านพระอุปวาณะทำหน้าที่\n"
            "บางคราว สามเณรจุนทะทำหน้าที่ บางคราวท่านพระเมฆิยะทำ\n"
            "หน้าที่ (ขุ.อุ.อ. ๓๗/๒๓๐)\n"
        )
        structure = analyze_structure(thai)
        notes = _of(structure, "footnote")
        self.assertEqual([element.number for element in notes], ["1", "2"])
        self.assertIn("ความเต็มเหมือนในอัมพัฏฐสูตร ข้อ ๒๕๕", notes[0].text)
        self.assertNotIn("ปฐมโพธิ", notes[0].text)
        self.assertIn("(ขุ.อุ.อ. ๓๗/๒๓๐)", notes[1].text)
        self.assertIn("สามเณรจุนทะ", notes[1].text)
        self.assertNotIn("ความเต็มเหมือน", notes[1].text)
        self.assertEqual("".join(element.text for element in structure.elements), thai)

    def test_a_sentence_that_contains_the_same_words_stays_in_the_body(self) -> None:
        for thai in (
            "เขากล่าวความเต็มเหมือนในข้อนี้ว่าอย่างนั้น\n",
            "ความเต็มเหมือนกันทั้งสองฝ่าย\n",
        ):
            structure = analyze_structure(thai)
            self.assertEqual([element.kind for element in structure.elements], ["paragraph"], thai)
            self.assertEqual(_of(structure, "footnote"), [], thai)

    def test_element_ids_follow_reading_order(self) -> None:
        structure = analyze_structure("พระสุตตันตปิฎก ทีฆนิกาย สีลขันธวรรค\n[๓] ข้อความ\n")
        self.assertEqual(
            [element.element_id for element in structure.elements],
            [f"e{element.order}" for element in structure.elements],
        )
        self.assertEqual([element.order for element in structure.elements], [1, 2, 3])
        self.assertEqual("".join(element.text for element in structure.elements), "พระสุตตันตปิฎก ทีฆนิกาย สีลขันธวรรค\n[๓] ข้อความ\n")

    def test_empty_and_minimal_input(self) -> None:
        empty = analyze_structure("")
        self.assertEqual(empty.elements, ())
        self.assertEqual(empty.detection_status, "detected")
        self.assertIsNone(empty.pdf_page)
        minimal = analyze_structure("ข้อความสั้น")
        self.assertEqual([element.kind for element in minimal.elements], ["paragraph"])
        self.assertEqual(minimal.detection_status, "detected")

    def test_an_ambiguous_numeral_requires_review(self) -> None:
        thai = "ข้อความ\n๑ หมายถึง คำอธิบาย (ที.สี.อ. ๑/๑)\n๔\n"
        structure = analyze_structure(thai)
        self.assertEqual(structure.detection_status, "review_required")
        self.assertEqual(structure.elements[-1].confidence, "low")
        self.assertTrue(structure.warnings)

    def test_the_same_text_does_not_change_with_the_stored_page_number(self) -> None:
        thai = "สูตร]\nจูฬศีล\n๓\nข้อความ\n"
        first = analyze_structure(thai, pdf_page=77)
        second = analyze_structure(thai, pdf_page=300)
        self.assertEqual(first.elements, second.elements)
        self.assertEqual(first.detection_status, second.detection_status)
        self.assertEqual(first.pdf_page, 77)
        self.assertEqual(second.pdf_page, 300)

    def test_a_doctrine_title_and_its_subtitle_stay_out_of_the_paragraph(self) -> None:
        thai = (
            "[๖๖] ภิกษุทั้งหลาย กล่าวยกย่องถูกต้องตามความเป็นจริง\n"
            "อธิจจสมุปปันนวาทะ ๒\n"
            "เห็นว่าอัตตาและโลกเกิดขึ้นเองไม่มีเหตุปัจจัย\n"
            "[๖๗] ภิกษุทั้งหลาย มีวาทะ\n"
        )
        structure = analyze_structure(thai)
        paragraph = next(element for element in structure.elements if element.kind == "paragraph")
        self.assertNotIn("อธิจจสมุปปันนวาทะ", paragraph.text)
        self.assertNotIn("เห็นว่า", paragraph.text)
        headings = [element.text.strip() for element in structure.elements if element.kind == "heading"]
        self.assertEqual(
            headings,
            ["อธิจจสมุปปันนวาทะ ๒", "เห็นว่าอัตตาและโลกเกิดขึ้นเองไม่มีเหตุปัจจัย"],
        )

    def test_a_centered_inset_line_is_a_heading_and_a_left_aligned_line_is_not(self) -> None:
        body = "ภิกษุทั้งหลายกล่าวข้อความเต็มบรรทัดของหน้านี้จนจบความ"
        title = "เห็นว่าอัตตาเกิดขึ้นเอง"
        wrap = "ต้องตามความเป็นจริง"
        thai = f"{body}\n{title}\n{wrap}\n"
        width = 500.0
        boxes = (
            (body, (40.0, 120.0, 460.0, 140.0)),
            (title, (170.0, 180.0, 330.0, 196.0)),
            (wrap, (40.0, 210.0, 180.0, 226.0)),
        )
        structure = analyze_structure(thai, line_boxes=boxes, page_width=width)
        kinds = [(element.kind, element.text.strip()) for element in structure.elements]
        self.assertIn(("heading", title), kinds)
        self.assertIn(("paragraph", wrap), kinds)

    def test_mismatched_line_boxes_are_not_used(self) -> None:
        thai = "เห็นว่าอัตตาเกิดขึ้นเอง\n"
        boxes = (("คนละบรรทัด", (170.0, 180.0, 330.0, 196.0)),)
        structure = analyze_structure(thai, line_boxes=boxes, page_width=500.0)
        self.assertEqual([element.kind for element in structure.elements], ["paragraph"])

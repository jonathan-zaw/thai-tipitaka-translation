"""Tests for deterministic relationships on known non-sutta layouts.

The relationship reader consumes a layout record. It does not rewrite
extracted pages or the sutta pipeline.
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_layout import DEFAULT_EXTRACTED_PAGES_PATH, LayoutLine, PageLayout, build_page_layout  # noqa: E402
from page_relationships import (  # noqa: E402
    ABBREVIATION_HAS_DESCRIPTION,
    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
    CONTENTS,
    CONTENTS_TITLE_HAS_PAGE_NUMBER,
    FOLLOWING_DESCRIPTION_ROW,
    FOLLOWING_LOCATOR_ROW,
    FOLLOWING_NAME_ROW,
    HIGH,
    INLINE_LOCATOR,
    SAME_ROW,
    INDEX,
    INDEX_TERM_HAS_LOCATORS,
    MATCHED,
    UNRECOGNIZED,
    UNRESOLVED,
    analyze_page_relationships,
    last_index_term,
    measure_page_columns,
)


FIXTURE_PAGES = (65, 67, 73, 323, 59, 391, 404, 77)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


class PageRelationshipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_EXTRACTED_PAGES_PATH.is_file():
            raise unittest.SkipTest("Extracted pages are not available")
        cls.extracted_digest = _sha256(DEFAULT_EXTRACTED_PAGES_PATH)
        cls.layouts = {pdf_page: build_page_layout(pdf_page) for pdf_page in FIXTURE_PAGES}
        cls.results = {
            pdf_page: analyze_page_relationships(layout) for pdf_page, layout in cls.layouts.items()
        }

    @classmethod
    def tearDownClass(cls) -> None:
        if not hasattr(cls, "extracted_digest"):
            return
        digest = _sha256(DEFAULT_EXTRACTED_PAGES_PATH)
        if digest != cls.extracted_digest:
            raise AssertionError("extracted_pages.json changed during relationship tests")

    def test_every_source_line_is_kept_once_and_every_link_has_evidence(self) -> None:
        for pdf_page in FIXTURE_PAGES:
            with self.subTest(pdf_page=pdf_page):
                layout = self.layouts[pdf_page]
                result = self.results[pdf_page]
                source_ids = [line.line_id for line in layout.lines_in_source_order()]
                self.assertEqual([line.line_id for line in result.source_lines], source_ids)
                self.assertEqual([line.text for line in result.source_lines], [line.text for line in layout.lines_in_source_order()])
                self.assertEqual(len(source_ids), len(set(source_ids)))
                known = set(source_ids)
                for item in result.relationships:
                    self.assertIn(item.source_line_id, known)
                    self.assertTrue(item.evidence)
                    self.assertEqual(item.confidence, HIGH)
                    self.assertNotIn(item.source_line_id, item.related_line_ids)
                    for related in item.related_line_ids:
                        self.assertIn(related, known)
                    if SAME_ROW in item.evidence:
                        self.assertEqual(
                            _line(layout, item.source_line_id).row_index,
                            _line(layout, item.related_line_ids[0]).row_index,
                        )

    def test_the_same_layout_produces_the_same_relationships(self) -> None:
        for pdf_page, layout in self.layouts.items():
            with self.subTest(pdf_page=pdf_page):
                again = analyze_page_relationships(layout)
                self.assertEqual(again, self.results[pdf_page])
                self.assertEqual(again.as_dict(), self.results[pdf_page].as_dict())

    def test_contents_page_65_pairs_a_title_with_its_number_and_keeps_a_heading(self) -> None:
        layout = self.layouts[65]
        result = self.results[65]
        self.assertEqual(result.pattern, CONTENTS)
        title = _by_text(layout, "คำปรารภ")
        number = _by_text(layout, "[๑]")
        self.assertEqual(_related_text(layout, result, title.line_id), ("[๑]",))
        self.assertEqual(title.row_index, number.row_index)
        self.assertEqual(_status(result, _by_text(layout, "สารบัญ").line_id), UNRESOLVED)
        self.assertEqual(_status(result, _by_text(layout, "๑. พรหมชาลสูตร").line_id), UNRESOLVED)
        self.assertTrue(
            all(item.relationship_type == CONTENTS_TITLE_HAS_PAGE_NUMBER for item in result.relationships)
        )

    def test_contents_page_67_keeps_destination_numbers_and_unmatched_lines(self) -> None:
        layout = self.layouts[67]
        result = self.results[67]
        self.assertEqual(result.pattern, CONTENTS)
        printed = _by_text(layout, "[๖๓]")
        self.assertEqual(_status(result, printed.line_id), UNRESOLVED)
        self.assertFalse(_is_related(result, printed.line_id))
        section = _by_text(layout, "ลัทธิของครูปูรณะ กัสสปะ")
        self.assertEqual(_status(result, section.line_id), UNRESOLVED)
        destination = _by_text(layout, "๔๓")
        self.assertEqual(_status(result, destination.line_id), MATCHED)
        self.assertTrue(_is_related(result, destination.line_id))
        self.assertTrue(
            all(item.relationship_type == CONTENTS_TITLE_HAS_PAGE_NUMBER for item in result.relationships)
        )

    def test_contents_page_73_pairs_by_row_when_extraction_order_lists_titles_first(self) -> None:
        layout = self.layouts[73]
        result = self.results[73]
        self.assertEqual(result.pattern, CONTENTS)
        title = _by_text(layout, "ดรรชนี")
        number = _by_text(layout, "๒๔๙")
        self.assertEqual(_related_text(layout, result, title.line_id), ("๒๔๙",))
        self.assertEqual(title.row_index, number.row_index)
        self.assertGreater(number.source_order, title.source_order + 1)
        self.assertEqual(_status(result, _by_text(layout, "[๖๙]").line_id), UNRESOLVED)
        self.assertGreater(len(layout.reading_order_disagreements), 0)

    def test_index_page_323_links_a_same_row_term_and_its_wrapped_locator(self) -> None:
        layout = self.layouts[323]
        result = self.results[323]
        self.assertEqual(result.pattern, INDEX)
        term = _by_text(layout, "กบิลพัสดุ์, กรุง")
        self.assertEqual(_related_text(layout, result, term.line_id), ("๒๖๕/๙๑,๒๖๖/๙๒",))
        wrapped = _by_text(layout, "๔๗๘/๒๑๐-๒๑๑,๕๕๖/๒๔๔-๒๔๕")
        entry = _by_text(layout, "กรรม")
        self.assertEqual(
            _related_text(layout, result, entry.line_id),
            ("๑๖๖/๕๓-๕๔,๑๖๘/๕๕,๑๗๑/๕๖,๒๔๖-๒๔๗/๘๓,", "๔๗๘/๒๑๐-๒๑๑,๕๕๖/๒๔๔-๒๔๕"),
        )
        self.assertEqual(_status(result, wrapped.line_id), MATCHED)
        self.assertTrue(_is_related(result, wrapped.line_id))
        self.assertNotEqual(wrapped.row_index, entry.row_index)
        relationship = _relationship_from(result, entry.line_id)
        self.assertIn(FOLLOWING_LOCATOR_ROW, relationship.evidence)
        self.assertIn(SAME_ROW, relationship.evidence)
        self.assertTrue(all(item.relationship_type == INDEX_TERM_HAS_LOCATORS for item in result.relationships))
        self.assertEqual(_status(result, _by_text(layout, "ดรรชนี").line_id), UNRESOLVED)

    def test_index_page_363_keeps_the_damaged_locator_inside_its_source_line(self) -> None:
        layout = build_page_layout(363)
        result = analyze_page_relationships(layout)
        original = "มหาศาล, พราหมณ์ ๓๓๙/๑๓๒-๑๓๓,๓๔๔/๑๓๘,๓ร๖-๓๔๗/๑๔๔,๕๑๙/๒๓๐"
        line = _by_text(layout, original)
        relationship = _relationship_from(result, line.line_id)
        record = next(item for item in result.source_lines if item.line_id == line.line_id)
        self.assertEqual(record.text, line.text)
        self.assertIn("ร", record.text)
        self.assertEqual(relationship.related_line_ids, ())
        self.assertEqual(
            relationship.inline_related_texts,
            ("๓๓๙/๑๓๒-๑๓๓,๓๔๔/๑๓๘,๓ร๖-๓๔๗/๑๔๔,๕๑๙/๒๓๐",),
        )
        self.assertIn(INLINE_LOCATOR, relationship.evidence)
        self.assertEqual(_status(result, line.line_id), MATCHED)

    def test_abbreviation_page_59_links_repeated_columns_and_keeps_headings(self) -> None:
        layout = self.layouts[59]
        result = self.results[59]
        self.assertEqual(result.pattern, "abbreviations")
        abbreviation = _by_text(layout, "วิ.มหา.")
        self.assertEqual(
            _related_text(layout, result, abbreviation.line_id),
            ("วินยปิฏก", "มหาวิภงฺคปาลิ"),
        )
        relationship = _relationship_from(result, abbreviation.line_id)
        self.assertEqual(relationship.relationship_type, ABBREVIATION_HAS_DESCRIPTION)
        self.assertIn("repeated_column_alignment", relationship.evidence)
        self.assertEqual(_status(result, _by_text(layout, "อักษรย่อชื่อคัมภีร์").line_id), UNRESOLVED)
        self.assertEqual(_status(result, _by_text(layout, "พระวินัยปิฎก").line_id), UNRESOLVED)

    def test_committee_page_391_links_same_row_attributes_and_the_following_name(self) -> None:
        layout = self.layouts[391]
        result = self.results[391]
        self.assertEqual(result.pattern, "committee")
        name = _by_text(layout, "สมเด็จพระพุทธชินวงศ์")
        related = _related_text(layout, result, name.line_id)
        self.assertIn("ป.ธ.๗,พธ.ด.กิตติมศักดิ์", related)
        self.assertIn("ประธานกรรมการ", related)
        self.assertTrue(
            all(item.relationship_type == COMMITTEE_MEMBER_HAS_ATTRIBUTE for item in result.relationships)
        )
        parenthetical = _by_text(layout, "(สุวรรณ สุวณฺณโชโต)")
        self.assertEqual(_status(result, parenthetical.line_id), MATCHED)
        self.assertIn(parenthetical.line_id, _related_ids(result, name.line_id))
        self.assertNotEqual(parenthetical.row_index, name.row_index)
        continued = next(
            item
            for item in result.relationships
            if parenthetical.line_id in item.related_line_ids
        )
        self.assertIn(FOLLOWING_NAME_ROW, continued.evidence)
        number = _by_text(layout, "๑.")
        self.assertEqual(_status(result, number.line_id), MATCHED)
        self.assertIn(number.line_id, _related_ids(result, name.line_id))
        self.assertNotEqual(number.row_index, name.row_index)

    def test_committee_page_404_links_a_split_name_without_joining_the_text(self) -> None:
        layout = self.layouts[404]
        result = self.results[404]
        self.assertEqual(result.pattern, "committee")
        given = _by_text(layout, "๒. นายอดิศักดิ์")
        family = _by_text(layout, "ทองบุญ")
        self.assertNotEqual(given.line_id, family.line_id)
        self.assertNotIn("ทองบุญ", given.text)
        self.assertEqual(family.text.strip(), "ทองบุญ")
        self.assertEqual(given.row_index, family.row_index)
        self.assertEqual(_status(result, family.line_id), MATCHED)
        self.assertIn(family.line_id, _related_ids(result, given.line_id))
        self.assertNotIn(given.line_id, _related_ids(result, family.line_id))
        fragment = _by_text(layout, "ศรีสำแดง")
        person = _by_text(layout, "นายสนิท")
        self.assertEqual(_status(result, fragment.line_id), MATCHED)
        self.assertIn(fragment.line_id, _related_ids(result, person.line_id))
        self.assertNotEqual(fragment.text, person.text)

    def test_abbreviation_page_61_keeps_similar_tokens_distinct(self) -> None:
        layout = build_page_layout(61)
        result = analyze_page_relationships(layout)
        self.assertEqual(result.pattern, "abbreviations")
        dotted = _by_text(layout, "ขุทฺทสิกฺขา")
        plain = _leftmost_text(layout, "มูลสิกฺขา")
        self.assertEqual(_related_text(layout, result, dotted.line_id), ("ขุทฺทสิกขา",))
        self.assertEqual(_related_text(layout, result, plain.line_id), ("มูลสิกฺขา",))
        self.assertNotEqual(dotted.line_id, plain.line_id)
        self.assertNotEqual(_related_ids(result, dotted.line_id), _related_ids(result, plain.line_id))
        _assert_source_preserved(self, layout, result)

    def test_abbreviation_page_62_attaches_the_next_description_row(self) -> None:
        layout = build_page_layout(62)
        result = analyze_page_relationships(layout)
        first = _by_text(layout, "องฺ.ทุก.,ติก.,จตุกฺก.,อ.")
        second = _by_text(layout, "องฺ.ปญฺจก.,ฉกฺก.,สตฺตก.,อฏฺฐก.,นวก.,ทสก.,เอกาทสก.อ.")
        first_related = _related_text(layout, result, first.line_id)
        second_related = _related_text(layout, result, second.line_id)
        self.assertEqual(first_related, ("องฺคุตฺตรนิกาย", "มโนรถปูรณี", "ทุกาทินิปาตอฏฺฐกถา"))
        self.assertEqual(second_related, ("องฺคุตฺตรนิกาย", "มโนรถปูรณี", "ปญฺจกาทินิปาตอฏฺฐกถา"))
        self.assertIn("องฺคุตฺตรนิกาย", first_related)
        self.assertIn("องฺคุตฺตรนิกาย", second_related)
        self.assertNotEqual(first_related, second_related)
        relationship = _relationship_from(result, first.line_id)
        self.assertEqual(relationship.relationship_type, ABBREVIATION_HAS_DESCRIPTION)
        self.assertIn(FOLLOWING_DESCRIPTION_ROW, relationship.evidence)
        self.assertNotEqual(first.row_index, _by_text(layout, "ทุกาทินิปาตอฏฺฐกถา").row_index)
        _assert_source_preserved(self, layout, result)

    def test_abbreviation_page_63_keeps_a_parenthetical_token_distinct(self) -> None:
        layout = build_page_layout(63)
        result = analyze_page_relationships(layout)
        plain = _by_text(layout, "กงฺขา.ฏีกา")
        qualified = _by_text(layout, "กงฺขา.ฏีกา (อภินว)")
        self.assertNotEqual(plain.line_id, qualified.line_id)
        self.assertEqual(_related_text(layout, result, plain.line_id), ("กงฺขาวิตรณีปุราณฏีกา",))
        self.assertEqual(
            _related_text(layout, result, qualified.line_id),
            ("วินยตฺถมญฺชูสา กงฺขาวิตรณี อภินวฏีกา",),
        )
        self.assertIn("ฏ", _related_text(layout, result, plain.line_id)[0])
        _assert_source_preserved(self, layout, result)

    def test_abbreviation_page_64_links_a_spaced_token_and_keeps_the_heading(self) -> None:
        layout = build_page_layout(64)
        result = analyze_page_relationships(layout)
        token = _by_text(layout, "ปฏิ. คณฺฐิ")
        description = "ปฏิสมฺภิทามคฺคฏฺฐกถาคณฺฐิ"
        self.assertEqual(_related_text(layout, result, token.line_id), (description,))
        self.assertIn("ฺ", description)
        self.assertEqual(_status(result, _by_text(layout, "คัณฐ").line_id), UNRESOLVED)
        self.assertEqual(_status(result, _by_text(layout, "[๖๐]").line_id), UNRESOLVED)
        _assert_source_preserved(self, layout, result)

    def test_abbreviation_page_61_keeps_a_hyphenated_description_with_its_token(self) -> None:
        layout = build_page_layout(61)
        result = analyze_page_relationships(layout)
        token = _by_text(layout, "วิ.อ.")
        continued = _by_text(layout, "มหาวคฺคาทิอฏฺฐกถา")
        related = _related_text(layout, result, token.line_id)
        self.assertEqual(
            related,
            (
                "วินยปิฏก",
                "สมนฺตปาสาทิกา ปาราชิกกณฺฑ-สํฆาทิเสสาทิ-",
                "มหาวคฺคาทิอฏฺฐกถา",
            ),
        )
        self.assertEqual(_status(result, continued.line_id), MATCHED)
        self.assertNotEqual(token.row_index, continued.row_index)
        self.assertEqual(_status(result, _by_text(layout, "ปกรณวิเสส").line_id), UNRESOLVED)
        _assert_source_preserved(self, layout, result)

    def test_index_em_dash_locator_stays_with_its_term(self) -> None:
        layout = build_page_layout(329)
        result = analyze_page_relationships(layout)
        term = _by_text(layout, "คงคา, แม่น้ำ")
        locator = _by_text(layout, "๑๖๖/๕๓—๕๔")
        self.assertEqual(_related_text(layout, result, term.line_id), ("๑๖๖/๕๓—๕๔",))
        self.assertEqual(_status(result, locator.line_id), MATCHED)
        self.assertIn("—", locator.text)
        self.assertEqual(_status(result, _by_text(layout, "๒๕๕").line_id), UNRESOLVED)
        _assert_source_preserved(self, layout, result)

    def test_index_page_353_marks_opening_locators_as_a_continuation(self) -> None:
        previous = build_page_layout(352)
        layout = build_page_layout(353)
        result = analyze_page_relationships(layout)
        opening = _by_text(layout, "๕๒๖/๒๓๓,๕๒๘/๒๓๔,๕๓๐/๒๓๔,๕๓๑/๒๓๕,๕๓๓/๒๓๖,")
        folio = _by_text(layout, "๒๗๙")
        self.assertIn(opening.line_id, result.continuation_line_ids)
        self.assertNotIn(folio.line_id, result.continuation_line_ids)
        self.assertEqual(_status(result, folio.line_id), UNRESOLVED)
        self.assertEqual(_status(result, opening.line_id), UNRESOLVED)
        self.assertEqual(last_index_term(previous), "พระโคดม")
        _assert_source_preserved(self, layout, result)

    def test_committee_name_that_contains_a_degree_word_keeps_its_columns(self) -> None:
        layout = build_page_layout(396)
        result = analyze_page_relationships(layout)
        name = _by_text(layout, "๑๑. พระปริยัติบัณฑิต")
        related = _related_text(layout, result, name.line_id)
        self.assertIn("ป.ธ.๙", related)
        self.assertIn("กรรมการ", related)
        self.assertIn("(ไพศาล เขมวิสาโล)", related)
        self.assertEqual(name.text.strip(), "๑๑. พระปริยัติบัณฑิต")
        self.assertEqual(_status(result, _by_text(layout, "คณะกรรมการตรวจสำนวนการแปลพระไตรปิฎก").line_id), UNRESOLVED)
        _assert_source_preserved(self, layout, result)

    def test_committee_second_column_and_following_role_stay_with_the_name(self) -> None:
        shifted = build_page_layout(401)
        shifted_result = analyze_page_relationships(shifted)
        name = _by_text(shifted, "๒๙.นายแสวง อุดมศรี")
        related = _related_text(shifted, shifted_result, name.line_id)
        self.assertIn("ป.ธ.๖,พธ.บ.,M.A.", related)
        self.assertIn("กรรมการและผู้ช่วยเลขานุการ", related)
        following = build_page_layout(403)
        following_result = analyze_page_relationships(following)
        member = _by_text(following, "๑๙. พระมหาสมจินต์ สมฺมาปญฺโญ")
        role = next(
            line
            for line in following.lines
            if line.text.strip() == "บรรณาธิการและผู้ช่วยเลขานุการ" and line.row_index != member.row_index
            and line.row_index == member.row_index + 1
        )
        self.assertIn(role.line_id, _related_ids(following_result, member.line_id))
        self.assertNotEqual(member.row_index, role.row_index)
        self.assertNotIn(role.text, member.text)
        _assert_source_preserved(self, shifted, shifted_result)
        _assert_source_preserved(self, following, following_result)

    def test_committee_degree_title_and_editor_role_stay_with_the_name(self) -> None:
        degree_layout = build_page_layout(398)
        degree_result = analyze_page_relationships(degree_layout)
        name = _by_text(degree_layout, "๒๙. พระครูธรรมธรสุมนต์ นนฺทิโก")
        related = _related_text(degree_layout, degree_result, name.line_id)
        self.assertIn("อภิธรรมบัณฑิต", related)
        self.assertIn("กรรมการ", related)
        editor_layout = build_page_layout(402)
        editor_result = analyze_page_relationships(editor_layout)
        editor = _by_text(editor_layout, "๔. พระศรีสิทธิมุนี")
        self.assertIn("บรรณาธิการ", _related_text(editor_layout, editor_result, editor.line_id))
        _assert_source_preserved(self, degree_layout, degree_result)
        _assert_source_preserved(self, editor_layout, editor_result)

    def test_page_77_extracted_sutta_text_is_unchanged_and_not_given_relationships(self) -> None:
        layout = self.layouts[77]
        result = self.results[77]
        self.assertEqual(result.pattern, UNRECOGNIZED)
        self.assertEqual(result.relationships, ())
        self.assertTrue(all(line.status == UNRESOLVED for line in result.source_lines))
        self.assertEqual(layout.extracted_text, layout.pdf_text.strip())
        self.assertIn("สูตร]", layout.extracted_text or "")
        self.assertEqual(_sha256(DEFAULT_EXTRACTED_PAGES_PATH), self.extracted_digest)


def _assert_source_preserved(test, layout, result) -> None:
    source = layout.lines_in_source_order()
    test.assertEqual([line.line_id for line in result.source_lines], [line.line_id for line in source])
    test.assertEqual([line.text for line in result.source_lines], [line.text for line in source])


def _line(layout, line_id: str):
    found = [line for line in layout.lines if line.line_id == line_id]
    if len(found) != 1:
        raise AssertionError(f"Expected one line {line_id}, found {len(found)}")
    return found[0]


def _leftmost_text(layout, text: str):
    found = [line for line in layout.lines if line.text.strip() == text]
    if not found:
        raise AssertionError(f"Expected a line {text!r}")
    return min(found, key=lambda line: (line.bbox[0], line.line_id))


def _by_text(layout, text: str):
    found = [line for line in layout.lines if line.text.strip() == text]
    if len(found) != 1:
        raise AssertionError(f"Expected one line {text!r}, found {len(found)}")
    return found[0]


def _status(result, line_id: str) -> str:
    found = [line for line in result.source_lines if line.line_id == line_id]
    if len(found) != 1:
        raise AssertionError(f"Expected one source record {line_id}, found {len(found)}")
    return found[0].status


def _relationship_from(result, line_id: str):
    found = [item for item in result.relationships if item.source_line_id == line_id]
    if len(found) != 1:
        raise AssertionError(f"Expected one relationship from {line_id}, found {len(found)}")
    return found[0]


def _related_ids(result, line_id: str) -> tuple[str, ...]:
    found = [item for item in result.relationships if item.source_line_id == line_id]
    return tuple(related for item in found for related in item.related_line_ids)


def _related_text(layout, result, line_id: str) -> tuple[str, ...]:
    return tuple(_line(layout, related).text.strip() for related in _related_ids(result, line_id))


def _is_related(result, line_id: str) -> bool:
    return any(
        line_id == item.source_line_id or line_id in item.related_line_ids
        for item in result.relationships
    )


class PageColumnMeasureTests(unittest.TestCase):
    def test_columns_come_from_the_page_boxes(self) -> None:
        lines = []
        order = 0
        lines.append(_box("p", "๓๒๙", 540, 24, 36, 0, order))
        order += 1
        for row, top in ((1, 80), (2, 110)):
            lines.append(_box(f"n{row}", "พระเมธี", 60, top, 120, row, order))
            order += 1
            lines.append(_box(f"d{row}", "ป.ธ.๙", 220, top, 70, row, order))
            order += 1
            lines.append(_box(f"r{row}", "บรรณาธิการ", 430, top, 80, row, order))
            order += 1
        layout = PageLayout(
            pdf_page=9,
            page_width=600,
            page_height=800,
            lines=tuple(lines),
            pdf_text="",
            extracted_text=None,
            extraction_matches_pdf_text=True,
            pdf_text_disagreements=(),
            reading_order_disagreements=(),
        )
        measured = measure_page_columns(layout)
        self.assertEqual(measured.name_x, 60)
        self.assertEqual(measured.degree_x, 220)
        self.assertEqual(measured.role_x, 430)
        self.assertEqual(measured.right_x, 540)
        self.assertTrue(measured.page_number_on_right)

    def test_a_prose_page_has_no_committee_columns(self) -> None:
        line = _box("a", "คำนำของหนังสือ", 72, 80, 200, 0, 0)
        layout = PageLayout(
            pdf_page=3,
            page_width=600,
            page_height=800,
            lines=(line,),
            pdf_text="",
            extracted_text=None,
            extraction_matches_pdf_text=True,
            pdf_text_disagreements=(),
            reading_order_disagreements=(),
        )
        measured = measure_page_columns(layout)
        self.assertIsNone(measured.name_x)
        self.assertIsNone(measured.degree_x)
        self.assertIsNone(measured.role_x)
        self.assertIsNone(measured.page_number_on_right)


def _box(line_id: str, text: str, x: float, y: float, width: float, row: int, order: int) -> LayoutLine:
    return LayoutLine(
        line_id=line_id,
        text=text,
        bbox=(x, y, x + width, y + 14),
        block_index=0,
        line_index=order,
        source_order=order,
        row_index=row,
        column_index=0,
        reading_order=order,
        words=(),
    )


if __name__ == "__main__":
    unittest.main()

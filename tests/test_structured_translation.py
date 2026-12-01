"""End-to-end English for a confirmed index page and a confirmed committee page.

No model and no network are used. A page is complete only when every
required English field comes from an approved rendering.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nonscripture_package import build_nonscripture_package  # noqa: E402
from nonscripture_review import attribute_class  # noqa: E402
from page_context import load_context_sources  # noqa: E402
from page_relationships import (  # noqa: E402
    HIGH,
    INDEX,
    INDEX_TERM_HAS_LOCATORS,
    LayoutRelationship,
    SourceLineRecord,
    MATCHED,
    UNRESOLVED,
)
from page_strategy import StrategyReview  # noqa: E402
from structured_translation import (  # noqa: E402
    COMMITTEE_ROLES,
    translate_package,
    translate_structured_page,
)
from translation_package import REVIEW_REQUIRED  # noqa: E402
from translation_validator import lines_with_thai_letters  # noqa: E402


def _review(lines, relationships, continuation=()):
    used: set[str] = set()
    for item in relationships:
        used.add(item.source_line_id)
        used.update(item.related_line_ids)
    source = tuple(
        SourceLineRecord(line_id, text, MATCHED if line_id in used else UNRESOLVED)
        for line_id, text in lines
    )
    review = StrategyReview(
        strategy=INDEX,
        status=REVIEW_REQUIRED,
        confirmed=True,
        classification={"pdf_page": 9, "category": "synthetic"},
        source_lines=source,
        relationships=relationships,
        unresolved_line_ids=tuple(line_id for line_id, _text in lines if line_id not in used),
        notes=(),
        continuation_line_ids=continuation,
    )
    return review


class AttributeClassTests(unittest.TestCase):
    def test_a_role_is_translated_and_a_personal_name_is_not(self) -> None:
        self.assertEqual(attribute_class("ประธานกรรมการ"), "role_prose")
        self.assertEqual(attribute_class("ประธาน"), "role_prose")
        self.assertEqual(attribute_class("อภิธรรมบัณฑิต"), "role_prose")
        self.assertEqual(attribute_class("จอดพิมาย"), "preserved_name")
        self.assertEqual(attribute_class("ธมฺมญาโณ"), "preserved_name")
        self.assertEqual(attribute_class("(สุวรรณ สุวณฺณโชโต)"), "preserved_name")
        self.assertEqual(attribute_class("ป.ธ.๗"), "uncertain_token")
        self.assertEqual(attribute_class("๑."), "numeral")

    def test_every_approved_role_is_role_prose(self) -> None:
        for thai, _english in COMMITTEE_ROLES:
            self.assertEqual(attribute_class(thai), "role_prose", thai)


class StructuredPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        extracted = Path(__file__).resolve().parents[1] / "data" / "output" / "extracted_pages.json"
        if not extracted.is_file():
            raise unittest.SkipTest("Extracted pages are not available")
        cls.sources = load_context_sources()

    def test_page_323_is_a_complete_index_page(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page_0323.pdf"
            result = translate_structured_page(323, destination=path)
            self.assertTrue(path.is_file())
        self.assertEqual(result.page_kind, "index")
        self.assertEqual(result.uncovered, ())
        self.assertEqual(result.trapped_roles, ())
        self.assertTrue(result.report["programmatic_checks_passed"])
        self.assertEqual(result.report["translation_completeness"], "complete")
        self.assertEqual(result.report["locator_problems"], [])
        self.assertFalse(result.report["certifies_semantic_accuracy"])
        self.assertFalse(result.certifies_semantic_accuracy)
        self.assertTrue(result.complete_english_page)
        self.assertTrue(result.translation_complete)
        self.assertEqual(result.render_status, "rendered")
        self.assertIn("english: Kapilavatthu, the city", result.reply)
        self.assertIn("locator: ๒๖๕/๙๑,๒๖๖/๙๒", result.reply)
        self.assertIn("english: Index", result.reply)
        prose = [
            line.split(":", 1)[1]
            for line in result.reply.splitlines()
            if line.startswith("english:") and line.split(":", 1)[1].strip()
        ]
        self.assertFalse(any(lines_with_thai_letters(line) for line in prose))

    def test_page_391_is_a_complete_committee_page(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page_0391.pdf"
            result = translate_structured_page(391, destination=path)
            self.assertTrue(path.is_file())
        self.assertEqual(result.page_kind, "committee")
        self.assertEqual(result.uncovered, ())
        self.assertEqual(result.trapped_roles, ())
        self.assertEqual(result.report["name_review"], [])
        self.assertEqual(result.report["missing_role_english"], [])
        self.assertEqual(result.report["unsupported_role_translations"], [])
        self.assertTrue(result.report["programmatic_checks_passed"])
        self.assertEqual(result.report["translation_completeness"], "complete")
        self.assertFalse(result.certifies_semantic_accuracy)
        self.assertTrue(result.complete_english_page)
        self.assertTrue(result.translation_complete)
        self.assertEqual(result.render_status, "rendered")
        self.assertIn("english: สมเด็จพระพุทธชินวงศ์", result.reply)
        self.assertIn("role english: Chair", result.reply)
        self.assertIn("role english: Vice-Chair", result.reply)
        self.assertIn("role english: Member", result.reply)
        self.assertIn("attribute: ป.ธ.๗,พธ.ด.กิตติมศักดิ์\nrole english:\n", result.reply)
        self.assertIn(
            "english: Advisory Committee for the Translation of the Tipitaka",
            result.reply,
        )
        self.assertNotIn("role english: Pali", result.reply)

    def test_a_role_glued_to_a_degree_is_not_a_complete_page(self) -> None:
        result = translate_structured_page(404)
        self.assertFalse(result.complete_english_page)
        self.assertTrue(result.trapped_roles)
        self.assertIsNone(result.render_status)

    def test_an_unknown_index_term_is_not_a_complete_page(self) -> None:
        package = build_nonscripture_package(
            _review(
                (("t", "คำที่ยังไม่มี"), ("a", "๑๑")),
                (
                    LayoutRelationship(
                        INDEX_TERM_HAS_LOCATORS,
                        "t",
                        ("a",),
                        ("same_row", "text_pattern"),
                        HIGH,
                    ),
                ),
            )
        )
        result = translate_package(package, pdf_page=9)
        self.assertEqual(result.uncovered, ("คำที่ยังไม่มี",))
        self.assertFalse(result.complete_english_page)
        self.assertFalse(result.report["programmatic_checks_passed"])
        self.assertIn("locator: ๑๑", result.reply)

    def test_a_continuation_locator_is_copied_and_not_rewritten(self) -> None:
        locator = "๕๒๖/๒๓๓,๕๒๘/๒๓๔"
        package = build_nonscripture_package(
            _review(
                (("t", "กรรม"), ("a", "๑๑"), ("cont", locator)),
                (
                    LayoutRelationship(
                        INDEX_TERM_HAS_LOCATORS,
                        "t",
                        ("a",),
                        ("same_row", "text_pattern"),
                        HIGH,
                    ),
                ),
                continuation=("cont",),
            )
        )
        result = translate_package(package)
        self.assertTrue(result.complete_english_page)
        self.assertIn("english: kamma", result.reply)
        self.assertIn(f"locator: {locator}", result.reply)
        self.assertNotIn(f"english: {locator}", result.reply)
        self.assertEqual(result.report["locator_problems"], [])


if __name__ == "__main__":
    unittest.main()

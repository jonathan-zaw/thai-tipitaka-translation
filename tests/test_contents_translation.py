"""End-to-end English for a confirmed contents page.

No model and no network are used. Title digits stay as printed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contents_package import ContentsEntry, ContentsPackage  # noqa: E402
from contents_translation import translate_contents_package, translate_contents_page  # noqa: E402
from page_context import load_context_sources  # noqa: E402
from translation_package import REVIEW_REQUIRED  # noqa: E402


class ContentsTranslationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        extracted = Path(__file__).resolve().parents[1] / "data" / "output" / "extracted_pages.json"
        if not extracted.is_file():
            raise unittest.SkipTest("Extracted pages are not available")
        cls.sources = load_context_sources()

    def test_page_65_keeps_title_digits_and_uses_approved_titles(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page_0065.pdf"
            result = translate_contents_page(65, destination=path)
            self.assertTrue(path.is_file())
        self.assertEqual(result.uncovered, ())
        self.assertEqual(result.rewritten_digits, ())
        self.assertTrue(result.report["programmatic_checks_passed"])
        self.assertTrue(result.report["destination_numbers_match"])
        self.assertEqual(result.report["thai_digits_omitted"], [])
        self.assertEqual(result.report["semantically_unverified_entries"], [])
        self.assertFalse(result.report["certifies_semantic_accuracy"])
        self.assertFalse(result.certifies_semantic_accuracy)
        self.assertTrue(result.complete_english_page)
        self.assertTrue(result.translation_complete)
        self.assertEqual(result.render_status, "rendered")
        self.assertIn("english: the ๖๒ views", result.reply)
        self.assertIn("english: ground ๑", result.reply)
        self.assertIn("english: the shorter section on virtue", result.reply)
        self.assertIn("destination page number: [๑]", result.reply)
        self.assertIn("destination page number: ๑๑", result.reply)
        self.assertNotIn("62", result.reply)
        self.assertNotIn("First", result.reply)
        self.assertNotIn("Root Cause", result.reply)
        self.assertIn("the ๖๒ views", result.page_text)
        self.assertIn("[๑]", result.page_text)

    def test_a_rewritten_title_digit_is_not_a_complete_page(self) -> None:
        package = ContentsPackage(
            status=REVIEW_REQUIRED,
            entries=(ContentsEntry("t", "ทิฏฐิ ๖๒", "n", "๑๑", ("same_row",)),),
            unresolved_lines=(),
            source_line_ids=("t", "n"),
        )
        result = translate_contents_package(package, lines=(("ทิฏฐิ ๖๒", "the 62 views"),))
        self.assertEqual(result.rewritten_digits[0]["thai_digits"], "๖๒")
        self.assertFalse(result.complete_english_page)
        self.assertIsNone(result.render_status)

    def test_an_unknown_title_is_not_a_complete_page(self) -> None:
        package = ContentsPackage(
            status=REVIEW_REQUIRED,
            entries=(ContentsEntry("t", "ชื่อที่ยังไม่มี", "n", "๑", ("same_row",)),),
            unresolved_lines=(),
            source_line_ids=("t", "n"),
        )
        result = translate_contents_package(package, lines=())
        self.assertEqual(result.uncovered, ("ชื่อที่ยังไม่มี",))
        self.assertFalse(result.complete_english_page)


if __name__ == "__main__":
    unittest.main()

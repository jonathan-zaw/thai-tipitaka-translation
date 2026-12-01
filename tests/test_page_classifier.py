"""Tests for PDF page classification.

Uses real extracted pages and the existing alignment JSON.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_aligner import load_extracted_pages  # noqa: E402
from page_classifier import (  # noqa: E402
    BLANK,
    CANONICAL,
    FRONT_MATTER,
    INDEX,
    OTHER,
    TOC,
    classify_extracted_pages,
    classify_page,
    load_alignment_results,
)


class PageClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.pages = {page["page"]: page for page in load_extracted_pages()}
            cls.alignments = load_alignment_results()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.results = classify_extracted_pages(list(cls.pages.values()), cls.alignments)
        cls.by_page = {item["pdf_page"]: item for item in cls.results}

    def test_classifies_every_extracted_page(self) -> None:
        self.assertEqual(len(self.pages), 406)
        self.assertEqual(len(self.results), 406)
        self.assertEqual(sorted(self.by_page), sorted(self.pages))

    def test_blank_page_has_no_text(self) -> None:
        result = self.by_page[2]
        self.assertEqual(result["category"], BLANK)
        self.assertIn("no extracted text", result["reason"])

    def test_preface_is_front_matter(self) -> None:
        result = classify_page(self.pages[5], self.alignments.get(5))
        self.assertEqual(result["category"], FRONT_MATTER)
        self.assertIn("คำปรารภ", self.pages[5]["text"])

    def test_contents_page_is_toc(self) -> None:
        result = classify_page(self.pages[65], self.alignments.get(65))
        self.assertEqual(result["category"], TOC)
        self.assertTrue(self.pages[65]["text"].lstrip().startswith("สารบัญ"))

    def test_dhamma_index_is_reference_material(self) -> None:
        result = classify_page(self.pages[323], self.alignments.get(323))
        self.assertEqual(result["category"], INDEX)
        self.assertIn("ดรรชนี", self.pages[323]["text"])

    def test_brahmajala_opening_is_canonical_and_keeps_mcu_mapping(self) -> None:
        result = classify_page(self.pages[75], self.alignments.get(75))
        self.assertEqual(result["category"], CANONICAL)
        self.assertIsNotNone(result["mcu_match"])
        self.assertEqual(result["mcu_match"]["volume"], 9)
        self.assertEqual(result["mcu_match"]["page"], 1)
        self.assertEqual(result["mcu_match"]["items"], "1 2")

    def test_editorial_view_list_is_not_canonical(self) -> None:
        result = classify_page(self.pages[20], self.alignments.get(20))
        self.assertEqual(result["category"], FRONT_MATTER)
        self.assertIn("ลัทธิที่ถือว่า", self.pages[20]["text"])

    def test_committee_list_is_other(self) -> None:
        result = classify_page(self.pages[391], self.alignments.get(391))
        self.assertEqual(result["category"], OTHER)
        self.assertIn("คณะกรรมการ", self.pages[391]["text"])

    def test_canonical_body_mapping_is_preserved(self) -> None:
        body = []
        for pdf_page in range(75, 322):
            item = self.by_page[pdf_page]
            self.assertEqual(item["category"], CANONICAL, f"PDF {pdf_page}")
            self.assertIsNotNone(item["mcu_match"])
            self.assertEqual(item["mcu_match"]["volume"], 9)
            body.append(item["mcu_match"]["page"])
        self.assertEqual(body, list(range(1, 248)))

    def test_content_classification_covers_every_volume_page(self) -> None:
        """The ranges are the result of content classification, not its input."""
        expected = {page: FRONT_MATTER for page in range(1, 59)}
        expected.update({page: INDEX for page in range(59, 65)})
        expected.update({page: TOC for page in range(65, 74)})
        expected.update({page: CANONICAL for page in range(75, 322)})
        expected.update({page: INDEX for page in range(323, 390)})
        expected.update({page: OTHER for page in range(391, 405)})
        for page in (2, 74, 322, 390, 405, 406):
            expected[page] = BLANK
        self.assertEqual(set(expected), set(range(1, 407)))
        for pdf_page, category in expected.items():
            item = self.by_page[pdf_page]
            self.assertEqual(item["category"], category, f"PDF {pdf_page}: {item['reason']}")
            self.assertEqual(item["pdf_page"], pdf_page)
        source = (SRC_DIR / "page_classifier.py").read_text(encoding="utf-8")
        self.assertNotRegex(source, r"page\[.page.\]\s*[<>=]")
        self.assertNotIn("range(75", source)

    def test_classification_does_not_change_extracted_text(self) -> None:
        for pdf_page, page in self.pages.items():
            before = page["text"]
            result = classify_page(page, self.alignments.get(pdf_page))
            self.assertEqual(page["text"], before)
            self.assertEqual(result["pdf_page"], pdf_page)
            self.assertEqual(result["category"], self.by_page[pdf_page]["category"])


if __name__ == "__main__":
    unittest.main()

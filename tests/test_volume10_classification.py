"""Volume 10 page classes follow the scripture run, not footnote marks."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_classifier import (  # noqa: E402
    BLANK,
    CANONICAL,
    CHART,
    FRONT_MATTER,
    INDEX,
    OTHER,
    classify_extracted_pages,
    load_alignment_results,
    ordered_scripture_pages,
)
from volume10_candidate import CANONICAL_HIT_MINIMUM  # noqa: E402


PAGES_PATH = PROJECT_ROOT / "data" / "output" / "volume10" / "extracted_pages.json"
ALIGNMENT_PATH = PROJECT_ROOT / "data" / "output" / "volume10" / "page_alignment.json"


def _require_volume10_pages() -> None:
    if not PAGES_PATH.exists() or not ALIGNMENT_PATH.exists():
        raise unittest.SkipTest("Volume 10 extracted pages or alignment are not on disk")


class Volume10ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_volume10_pages()
        cls.pages = json.loads(PAGES_PATH.read_text(encoding="utf-8"))
        cls.alignments = load_alignment_results(ALIGNMENT_PATH)
        cls.scripture = ordered_scripture_pages(cls.alignments, 10)
        cls.results = classify_extracted_pages(
            cls.pages,
            cls.alignments,
            canonical_volume=10,
            use_scripture_run=True,
            canonical_hit_minimum=CANONICAL_HIT_MINIMUM,
        )
        cls.by_page = {item["pdf_page"]: item for item in cls.results}
        cls.plain = {
            item["pdf_page"]: item
            for item in classify_extracted_pages(
                cls.pages,
                cls.alignments,
                canonical_volume=10,
            )
        }

    def test_scripture_run_is_the_contiguous_body(self) -> None:
        self.assertEqual(self.scripture, set(range(85, 457)))
        canonical = {
            item["pdf_page"] for item in self.results if item["category"] == CANONICAL
        }
        self.assertEqual(canonical, self.scripture)

    def test_opening_page_is_thai_mcu_volume_10_page_1(self) -> None:
        result = self.by_page[85]
        self.assertEqual(result["category"], CANONICAL)
        self.assertEqual(result["mcu_match"]["volume"], 10)
        self.assertEqual(result["mcu_match"]["page"], 1)
        self.assertIn("inside the scripture run", result["reason"])

    def test_footnote_and_subsection_pages_stay_in_the_body(self) -> None:
        for pdf_page in (95, 120, 260):
            self.assertEqual(self.by_page[pdf_page]["category"], CANONICAL)
            self.assertNotEqual(self.plain[pdf_page]["category"], CANONICAL)

    def test_editorial_overlaps_before_the_opening_are_not_canonical(self) -> None:
        for pdf_page in (22, 23):
            self.assertNotEqual(self.by_page[pdf_page]["category"], CANONICAL)
            self.assertEqual(self.plain[pdf_page]["category"], CANONICAL)
            self.assertLess(self.plain[pdf_page]["mcu_match"]["token_hits"], CANONICAL_HIT_MINIMUM)

    def test_weak_scripture_overlap_is_front_matter(self) -> None:
        for pdf_page in (16, 22, 23, 41, 59):
            row = self.by_page[pdf_page]
            self.assertEqual(row["category"], FRONT_MATTER, pdf_page)
            self.assertIn("editorial prose sharing scripture wording", row["reason"])

    def test_the_buddha_chart_is_a_chart(self) -> None:
        row = self.by_page[13]
        self.assertEqual(row["category"], CHART)
        self.assertIn("แผนภูมิ", row["reason"])

    def test_committee_pages_keep_the_other_category_and_name_the_list(self) -> None:
        for pdf_page in (559, 561):
            row = self.by_page[pdf_page]
            self.assertEqual(row["category"], OTHER)
            self.assertTrue(row["reason"].startswith("committee/credits"), row["reason"])
        continued = self.by_page[560]
        self.assertEqual(continued["category"], OTHER)
        self.assertTrue(continued["reason"].startswith("person/degree credits"), continued["reason"])

    def test_front_matter_index_and_blank_pages(self) -> None:
        self.assertEqual(self.by_page[2]["category"], BLANK)
        self.assertEqual(self.by_page[562]["category"], BLANK)
        self.assertEqual(self.by_page[11]["category"], FRONT_MATTER)
        self.assertIn("บทนำ", self.pages_text(11))
        self.assertEqual(self.by_page[457]["category"], INDEX)
        self.assertIn("ดรรชนี", self.pages_text(457))

    def pages_text(self, pdf_page: int) -> str:
        return next(page["text"] for page in self.pages if page["page"] == pdf_page)


if __name__ == "__main__":
    unittest.main()

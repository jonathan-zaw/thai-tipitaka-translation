"""Tests for PDF → Thai MCU {N} → pali_siam alignment across volume 9."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dtipitaka_search import DEFAULT_THAI_MCU_DB  # noqa: E402
from page_classifier import CANONICAL  # noqa: E402
from pali_search import DEFAULT_PALI_SIAM_DB, lookup_pali_for_thai_mcu  # noqa: E402
from thai_pali_aligner import (  # noqa: E402
    align_canonical_pages,
    canonical_classification_pages,
    write_alignment_outputs,
)


def _require_inputs() -> None:
    if not DEFAULT_THAI_MCU_DB.exists():
        raise unittest.SkipTest(
            f"Real thai_mcu database not found: {DEFAULT_THAI_MCU_DB}"
        )
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(
            f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}"
        )
    try:
        canonical_classification_pages()
    except FileNotFoundError as exc:
        raise unittest.SkipTest(str(exc)) from exc


class ThaiPaliAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_inputs()
        cls.payload = align_canonical_pages()
        cls.summary = cls.payload["summary"]
        cls.by_thai_page = {
            item["thai_page"]: item for item in cls.payload["results"]
        }
        cls.by_pdf_page = {
            item["pdf_page"]: item for item in cls.payload["results"]
        }

    def test_aligns_all_247_canonical_pages(self) -> None:
        canonical = canonical_classification_pages()
        self.assertEqual(len(canonical), 247)
        self.assertTrue(all(item["category"] == CANONICAL for item in canonical))
        self.assertEqual(self.summary["total_canonical_thai_pages"], 247)
        self.assertEqual(self.summary["pages_successfully_mapped"], 247)
        self.assertEqual(
            [item["pdf_page"] for item in self.payload["results"]],
            list(range(75, 322)),
        )
        self.assertEqual(
            [item["thai_page"] for item in self.payload["results"]],
            list(range(1, 248)),
        )

    def test_continuation_pages_match_pages_without_braces(self) -> None:
        self.assertEqual(self.summary["pages_with_no_brace"], 40)
        self.assertEqual(self.summary["continuation_pages"], 40)
        self.assertEqual(len(self.summary["pages_with_no_brace_list"]), 40)
        self.assertNotIn(1, self.summary["pages_with_no_brace_list"])
        self.assertIn(2, self.summary["pages_with_no_brace_list"])

    def test_no_missing_pali_items_or_inconsistencies(self) -> None:
        self.assertEqual(self.summary["missing_pali_items"], [])
        self.assertEqual(self.summary["inconsistencies"], [])
        self.assertTrue(self.summary["mapping_reliable"])
        self.assertEqual(self.summary["pali_items_retrieved"], list(range(1, 386)))
        self.assertEqual(self.summary["pali_pages_involved"], list(range(1, 313)))

    def test_mcu_page_1_maps_to_pali_item_1_across_three_pages(self) -> None:
        item = self.by_thai_page[1]
        self.assertEqual(item["pdf_page"], 75)
        self.assertEqual(item["pali_items"], [1])
        self.assertEqual(item["brace_source"], "page")
        self.assertEqual([row["page"] for row in item["pali_rows"]], [1, 2, 3])
        self.assertTrue(all(row["volume"] == 9 for row in item["pali_rows"]))
        self.assertIn("พฺรหฺมชาลสุตฺตํ", item["pali_rows"][0]["content"])
        self.assertIn("เอวมฺเม", item["pali_rows"][0]["content"])

    def test_mcu_page_2_is_a_continuation_of_item_1(self) -> None:
        item = self.by_thai_page[2]
        self.assertEqual(item["pdf_page"], 76)
        self.assertEqual(item["status"], "continuation")
        self.assertEqual(item["brace_source"], "previous_page")
        self.assertEqual(item["brace_numbers_raw"], [])
        self.assertEqual(item["pali_items"], [1])
        self.assertEqual([row["page"] for row in item["pali_rows"]], [1, 2, 3])

    def test_selected_mcu_pages(self) -> None:
        expected = {
            1: [1],
            2: [1],
            10: [23, 24, 25],
            50: [92],
            100: [162, 163],
            247: [385],
        }
        for thai_page, pali_items in expected.items():
            item = self.by_thai_page[thai_page]
            self.assertEqual(item["pali_items"], pali_items, f"MCU page {thai_page}")
            self.assertGreater(len(item["pali_rows"]), 0, f"MCU page {thai_page}")
            lookup = lookup_pali_for_thai_mcu(9, thai_page)
            self.assertEqual(lookup["pali_items"], pali_items, f"lookup page {thai_page}")
            self.assertEqual(
                [row["page"] for row in item["pali_rows"]],
                [row["page"] for row in lookup["pali_rows"]],
                f"pali pages for MCU {thai_page}",
            )

    def test_mcu_page_50_item_spans_multiple_pali_pages(self) -> None:
        item = self.by_thai_page[50]
        self.assertEqual(item["pali_items"], [92])
        self.assertEqual([row["page"] for row in item["pali_rows"]], [63, 64, 65])
        self.assertNotIn(50, {row["page"] for row in item["pali_rows"]})

    def test_mcu_page_247_maps_to_final_pali_item(self) -> None:
        item = self.by_thai_page[247]
        self.assertEqual(item["pdf_page"], 321)
        self.assertEqual(item["pali_items"], [385])
        self.assertEqual([row["page"] for row in item["pali_rows"]], [312])
        self.assertEqual(item["thai_brackets"], [559])

    def test_page_numbers_are_not_used_as_the_pali_key(self) -> None:
        item = self.by_thai_page[100]
        pali_pages = {row["page"] for row in item["pali_rows"]}
        self.assertNotIn(100, pali_pages)
        self.assertNotEqual(item["thai_items"], "162 163")

    def test_repeated_braces_are_recorded_but_not_failures(self) -> None:
        duplicates = self.summary["duplicate_or_unexpected_mappings"]
        repeated_pages = {
            entry["thai_page"]
            for entry in duplicates["repeated_braces_on_same_thai_page"]
        }
        self.assertEqual(repeated_pages, {237, 243})
        self.assertEqual(self.by_thai_page[237]["pali_items"], [375])
        self.assertEqual(self.by_thai_page[243]["pali_items"], [382])
        multi = {
            entry["pali_item"]
            for entry in duplicates["same_brace_on_multiple_thai_pages"]
        }
        self.assertEqual(multi, {376})

    def test_report_and_json_contain_required_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report_path, json_path = write_alignment_outputs(
                self.payload,
                report_path=tmp_path / "thai_pali_alignment_report.txt",
                json_path=tmp_path / "thai_pali_alignment.json",
            )
            report = report_path.read_text(encoding="utf-8")
            for heading in (
                "Total canonical Thai pages",
                "Pages successfully mapped",
                "Continuation pages",
                "Pages with no {N}",
                "Missing Pāli items",
                "DUPLICATE / UNEXPECTED MAPPINGS",
                "Pāli items retrieved",
                "Pāli pages involved",
                "INCONSISTENCIES",
            ):
                self.assertIn(heading, report)

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["total_canonical_thai_pages"], 247)
            self.assertEqual(len(payload["results"]), 247)
            first = payload["results"][0]
            self.assertEqual(first["pdf_page"], 75)
            self.assertEqual(first["thai_page"], 1)
            self.assertNotIn("content", first["pali_rows"][0])


if __name__ == "__main__":
    unittest.main()

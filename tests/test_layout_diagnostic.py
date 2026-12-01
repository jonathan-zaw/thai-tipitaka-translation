"""The layout diagnostic reads existing pages and writes only its own report."""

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

from layout_diagnostic import (  # noqa: E402
    FIXTURES,
    Fixture,
    assert_report_destination,
    build_layout_report,
    write_layout_diagnostic,
)


VOLUME_10_CLASSIFICATION = PROJECT_ROOT / "data" / "output" / "volume10" / "page_classification.json"
PAGE_13_DRAFT = PROJECT_ROOT / "data" / "output" / "volume10" / "drafts" / "page_0013.json"
PAGE_13_PDF = PROJECT_ROOT / "data" / "output" / "volume10" / "pdf" / "page_0013.pdf"


class LayoutDiagnosticTests(unittest.TestCase):
    def test_a_report_cannot_overwrite_a_translation_directory(self) -> None:
        with self.assertRaises(ValueError):
            assert_report_destination(PROJECT_ROOT / "data" / "output" / "english")
        with self.assertRaises(ValueError):
            assert_report_destination(PROJECT_ROOT / "data" / "output" / "volume10" / "layout_diagnostic.txt")
        with self.assertRaises(ValueError):
            assert_report_destination(PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts")

    def test_the_sample_covers_each_known_layout(self) -> None:
        samples = {fixture.sample for fixture in FIXTURES}
        self.assertTrue(
            {
                "scripture",
                "scripture running header",
                "contents",
                "index",
                "counted index",
                "abbreviation list",
                "committee list",
                "chart",
            }
            <= samples
        )

    def test_volume_10_charts_are_reported_without_touching_their_files(self) -> None:
        before = (PAGE_13_DRAFT.stat().st_mtime_ns, PAGE_13_PDF.stat().st_mtime_ns)
        report = build_layout_report((Fixture(10, 13, "chart"), Fixture(10, 14, "chart")))
        after = (PAGE_13_DRAFT.stat().st_mtime_ns, PAGE_13_PDF.stat().st_mtime_ns)
        self.assertEqual(before, after)
        self.assertFalse(report.model_called)
        self.assertFalse(report.certifies_semantic_accuracy)
        self.assertFalse(report.pdf_written)
        self.assertFalse(report.translations_modified)

        stored = {
            item["pdf_page"]: item
            for item in json.loads(VOLUME_10_CLASSIFICATION.read_text(encoding="utf-8"))["results"]
        }
        by_page = {page.pdf_page: page for page in report.pages}
        chart = by_page[13]
        continuation = by_page[14]
        self.assertEqual(chart.stored_category, stored[13]["category"])
        self.assertEqual(continuation.stored_category, stored[14]["category"])
        self.assertEqual(chart.classified_renderer, "chart")
        self.assertEqual(continuation.classified_renderer, "contents_unconfirmed")
        self.assertIn("chart_row", chart.blocks_with_geometry)
        self.assertNotIn("chart_row", chart.blocks_without_geometry)
        self.assertTrue(chart.geometry_changes_blocks)
        self.assertTrue(continuation.geometry_changes_blocks)
        self.assertIsNone(chart.problem)
        self.assertIsNone(continuation.problem)

    def test_the_written_report_stays_outside_the_translation_directories(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            text_path, json_path = write_layout_diagnostic(
                Path(folder),
                (Fixture(10, 13, "chart"),),
            )
            self.assertEqual(text_path.parent, Path(folder))
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertFalse(payload["model_called"])
            self.assertFalse(payload["pdf_written"])
            self.assertFalse(payload["translations_modified"])
            self.assertFalse(payload["certifies_semantic_accuracy"])
            self.assertEqual(payload["pages"][0]["pdf_page"], 13)
            self.assertIn("chart", text_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

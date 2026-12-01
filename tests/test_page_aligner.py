"""Tests for PDF page → thai_mcu alignment.

Uses the real extracted JSON and the real thai_mcu database.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dtipitaka_search import DEFAULT_THAI_MCU_DB  # noqa: E402
from page_aligner import (  # noqa: E402
    align_extracted_pages,
    extract_bracket_markers,
    load_extracted_pages,
    long_tokens,
)


def _require_inputs() -> None:
    if not DEFAULT_THAI_MCU_DB.exists():
        raise unittest.SkipTest(
            f"Real thai_mcu database not found: {DEFAULT_THAI_MCU_DB}"
        )
    try:
        load_extracted_pages()
    except FileNotFoundError as exc:
        raise unittest.SkipTest(str(exc)) from exc


class MarkerAndTokenTests(unittest.TestCase):
    def test_extracts_bracket_markers(self) -> None:
        text = "[๑] ข้าพเจ้าได้สดับมาอย่างนี้ [๒] ต่อมา"
        self.assertEqual(extract_bracket_markers(text), ["[๑]", "[๒]"])

    def test_long_tokens_keep_thai_and_skip_short_words(self) -> None:
        text = "สมัยหนึ่ง พระผู้มีพระภาคเสด็จทางไกลระหว่างกรุงราชคฤห์กับเมืองนาลันทา"
        tokens = long_tokens(text, min_length=18)
        self.assertIn(
            "พระผู้มีพระภาคเสด็จทางไกลระหว่างกรุงราชคฤห์กับเมืองนาลันทา",
            tokens,
        )
        self.assertNotIn("สมัยหนึ่ง", tokens)


class FullAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_inputs()
        cls.results = align_extracted_pages()
        cls.by_page = {item["pdf_page"]: item for item in cls.results}

    def test_processes_all_extracted_pages(self) -> None:
        pages = load_extracted_pages()
        self.assertEqual(len(pages), 406)
        self.assertEqual(len(self.results), 406)
        self.assertEqual(
            [item["pdf_page"] for item in self.results],
            [page["page"] for page in pages],
        )

    def test_empty_pdf_page_is_not_forced_to_match(self) -> None:
        page = self.by_page[2]
        self.assertEqual(page["status"], "empty")
        self.assertEqual(page["matches"], [])

    def test_brahmajala_opening_matches_volume_9_page_1(self) -> None:
        page = self.by_page[75]
        self.assertEqual(page["status"], "matched")
        primary = page["matches"][0]
        self.assertEqual(primary["volume"], 9)
        self.assertEqual(primary["page"], 1)
        self.assertEqual(primary["items"], "1 2")
        self.assertIn("[๑]", page["pdf_bracket_markers"])
        self.assertIn("[๒]", page["pdf_bracket_markers"])

    def test_final_canonical_page_matches_volume_9_page_247(self) -> None:
        page = self.by_page[321]
        self.assertEqual(page["status"], "matched")
        primary = page["matches"][0]
        self.assertEqual(primary["volume"], 9)
        self.assertEqual(primary["page"], 247)
        self.assertIn("559", primary["items"])

    def test_canonical_body_maps_to_volume_9_pages_1_to_247(self) -> None:
        body = []
        for pdf_page in range(75, 322):
            item = self.by_page[pdf_page]
            self.assertEqual(item["status"], "matched", f"PDF {pdf_page}")
            primary = item["matches"][0]
            self.assertEqual(primary["volume"], 9, f"PDF {pdf_page}")
            body.append(primary["page"])
        self.assertEqual(body, list(range(1, 248)))

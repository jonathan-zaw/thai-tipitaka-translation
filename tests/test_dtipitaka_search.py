"""Tests for Thai MCU PDF → thai_mcu matching.

These tests use the real D-Tipitaka thai_mcu database and the real
extracted PDF JSON. They do not invent match data.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dtipitaka_search import (  # noqa: E402
    DEFAULT_THAI_MCU_DB,
    connect_thai_mcu,
    normalize_thai_text,
    search_thai_mcu,
    search_thai_mcu_normalized,
)


EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"

# Distinctive nidana phrase from the actual Brahmajāla Sutta, not the preface.
BRAHMAJALA_EXACT_PHRASE = "เสด็จทางไกลระหว่างกรุงราชคฤห์กับเมืองนาลันทา"


def _require_database() -> Path:
    if not DEFAULT_THAI_MCU_DB.exists():
        raise unittest.SkipTest(
            f"Real thai_mcu database not found: {DEFAULT_THAI_MCU_DB}"
        )
    return DEFAULT_THAI_MCU_DB


def _load_extracted_pages() -> list[dict]:
    if not EXTRACTED_PAGES_PATH.exists():
        raise unittest.SkipTest(
            f"Extracted PDF JSON not found: {EXTRACTED_PAGES_PATH}"
        )
    with EXTRACTED_PAGES_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def _canonical_brahmajala_pdf_page(pages: list[dict]) -> dict:
    """Return the extracted page that starts the actual sutta, not the intro."""
    for page in pages:
        text = page.get("text") or ""
        if BRAHMAJALA_EXACT_PHRASE not in text:
            continue
        if "ได้สดับมาอย่างนี้" in text and "สุปปิยปริพาชก" in text:
            return page
    raise unittest.SkipTest(
        "Could not find the canonical Brahmajāla opening in extracted_pages.json"
    )


class DatabaseConnectionTests(unittest.TestCase):
    def test_database_opens(self) -> None:
        db_path = _require_database()
        connection = connect_thai_mcu(db_path)
        try:
            self.assertIsInstance(connection, sqlite3.Connection)
            connection.execute("SELECT 1").fetchone()
        finally:
            connection.close()

    def test_thai_mcu_table_exists(self) -> None:
        _require_database()
        connection = connect_thai_mcu()
        try:
            row = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
                ("thai_mcu",),
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["name"], "thai_mcu")

            columns = [
                info["name"]
                for info in connection.execute("PRAGMA table_info(thai_mcu)")
            ]
            self.assertEqual(
                columns,
                ["volume", "page", "items", "header", "footer", "display", "content"],
            )

            count = connection.execute("SELECT COUNT(*) FROM thai_mcu").fetchone()[0]
            self.assertGreater(count, 0)
        finally:
            connection.close()


class NormalizationTests(unittest.TestCase):
    def test_collapses_repeated_spaces(self) -> None:
        spaced = "สมัยนั้น    พระผู้มีพระภาค"
        compact = "สมัยนั้น พระผู้มีพระภาค"
        self.assertEqual(normalize_thai_text(spaced), compact)
        self.assertEqual(normalize_thai_text(spaced), normalize_thai_text(compact))

    def test_collapses_line_breaks(self) -> None:
        raw = "สมัยหนึ่ง พระผู้มีพระภาคเสด็จทางไกลระหว่างกรุงราชคฤห์กับเมืองนาลันทา \nพร้อมด้วยภิกษุหมู่ใหญ่ประมาณ ๕๐๐ รูป"
        normalized = normalize_thai_text(raw)
        self.assertNotIn("\n", normalized)
        self.assertEqual(
            normalized,
            "สมัยหนึ่ง พระผู้มีพระภาคเสด็จทางไกลระหว่างกรุงราชคฤห์กับเมืองนาลันทา พร้อมด้วยภิกษุหมู่ใหญ่ประมาณ ๕๐๐ รูป",
        )

    def test_does_not_remove_thai_characters(self) -> None:
        text = "สมัยนั้น พระผู้มีพระภาค [๑]"
        normalized = normalize_thai_text(text)
        self.assertIn("สมัยนั้น", normalized)
        self.assertIn("พระผู้มีพระภาค", normalized)
        self.assertIn("[๑]", normalized)


class SearchFunctionTests(unittest.TestCase):
    def test_search_returns_expected_fields(self) -> None:
        _require_database()
        results = search_thai_mcu(BRAHMAJALA_EXACT_PHRASE, limit=5)
        self.assertGreater(len(results), 0)
        record = results[0]
        self.assertEqual(
            set(record.keys()),
            {"volume", "page", "items", "header", "footer", "display", "content"},
        )
        self.assertIn(BRAHMAJALA_EXACT_PHRASE, record["content"])

    def test_search_does_not_treat_like_wildcards_as_patterns(self) -> None:
        _require_database()
        results = search_thai_mcu("%ไม่มีทางที่ข้อความนี้จะอยู่ในฐานข้อมูล%", limit=5)
        self.assertEqual(results, [])


class RealPassageMatchTests(unittest.TestCase):
    def test_pdf_phrase_is_present_in_extracted_canonical_page(self) -> None:
        pages = _load_extracted_pages()
        page = _canonical_brahmajala_pdf_page(pages)
        self.assertIn(BRAHMAJALA_EXACT_PHRASE, page["text"])
        self.assertIn("พรหมชาลสูตร", page["text"])
        self.assertIn("[๑]", page["text"])

    def test_exact_substring_finds_real_brahmajala_passage(self) -> None:
        _require_database()
        pages = _load_extracted_pages()
        pdf_page = _canonical_brahmajala_pdf_page(pages)
        self.assertIn(BRAHMAJALA_EXACT_PHRASE, pdf_page["text"])

        results = search_thai_mcu(BRAHMAJALA_EXACT_PHRASE, limit=10)
        self.assertGreater(len(results), 0, "Exact substring search found no rows")

        match = results[0]
        self.assertEqual(match["volume"], 9)
        self.assertEqual(match["page"], 1)
        self.assertIn(BRAHMAJALA_EXACT_PHRASE, match["content"])
        self.assertIn("พรหมชาลสูตร", match["content"])

    def test_whitespace_normalized_search_finds_multiline_pdf_chunk(self) -> None:
        _require_database()
        pages = _load_extracted_pages()
        pdf_page = _canonical_brahmajala_pdf_page(pages)

        pdf_chunk = (
            "สมัยหนึ่ง พระผู้มีพระภาคเสด็จทางไกลระหว่างกรุงราชคฤห์กับเมืองนาลันทา \n"
            "พร้อมด้วยภิกษุหมู่ใหญ่ประมาณ ๕๐๐ รูป"
        )
        self.assertIn(
            "สมัยหนึ่ง พระผู้มีพระภาคเสด็จทางไกลระหว่างกรุงราชคฤห์กับเมืองนาลันทา",
            pdf_page["text"],
        )

        exact_results = search_thai_mcu(pdf_chunk, limit=10)
        self.assertEqual(
            exact_results,
            [],
            "Expected exact LIKE to fail on PDF line breaks / extra DB spaces",
        )

        normalized_results = search_thai_mcu_normalized(pdf_chunk, limit=10)
        self.assertGreater(
            len(normalized_results),
            0,
            "Whitespace-normalized search found no rows",
        )
        match = normalized_results[0]
        self.assertEqual(match["volume"], 9)
        self.assertEqual(match["page"], 1)
        self.assertIn(
            normalize_thai_text(pdf_chunk),
            normalize_thai_text(match["content"]),
        )


if __name__ == "__main__":
    unittest.main()

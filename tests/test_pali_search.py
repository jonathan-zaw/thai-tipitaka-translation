"""Tests for pali_siam lookup and Thai MCU {N} → Pāli item mapping."""

from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dtipitaka_search import DEFAULT_THAI_MCU_DB  # noqa: E402
from pali_search import (  # noqa: E402
    DEFAULT_PALI_SIAM_DB,
    connect_pali_siam,
    extract_brace_numbers,
    lookup_pali_for_thai_mcu,
    parse_items,
    search_pali_siam,
    search_pali_siam_by_item,
)


def _require_pali_db() -> Path:
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(
            f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}"
        )
    return DEFAULT_PALI_SIAM_DB


def _require_thai_db() -> Path:
    if not DEFAULT_THAI_MCU_DB.exists():
        raise unittest.SkipTest(
            f"Real thai_mcu database not found: {DEFAULT_THAI_MCU_DB}"
        )
    return DEFAULT_THAI_MCU_DB


class PaliDatabaseTests(unittest.TestCase):
    def test_database_opens_with_expected_schema(self) -> None:
        _require_pali_db()
        connection = connect_pali_siam()
        try:
            self.assertIsInstance(connection, sqlite3.Connection)
            row = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
                ("pali_siam",),
            ).fetchone()
            self.assertIsNotNone(row)
            columns = [
                info["name"]
                for info in connection.execute("PRAGMA table_info(pali_siam)")
            ]
            self.assertEqual(columns, ["volume", "page", "items", "content"])
            count = connection.execute("SELECT COUNT(*) FROM pali_siam").fetchone()[0]
            self.assertGreater(count, 0)
        finally:
            connection.close()


class PaliContentSearchTests(unittest.TestCase):
    def test_brahmajala_title_is_in_volume_9_page_1(self) -> None:
        _require_pali_db()
        results = search_pali_siam("พฺรหฺมชาลสุตฺตํ", limit=10)
        self.assertGreater(len(results), 0)
        opening = next(
            row
            for row in results
            if "พฺรหฺมชาลสุตฺตํ ปฐมํ" in (row["content"] or "")
            and "นิฏฺฐิตํ" not in (row["content"] or "")
        )
        self.assertEqual(opening["volume"], 9)
        self.assertEqual(opening["page"], 1)
        self.assertIn("เอวมฺเม", opening["content"])
        self.assertIn("ราชคหํ", opening["content"])

    def test_nidana_formula_is_found(self) -> None:
        _require_pali_db()
        results = search_pali_siam("เอวมฺเม สุตํ", limit=5)
        self.assertGreater(len(results), 0)
        self.assertIn("เอวมฺเม", results[0]["content"])


class ThaiToPaliMappingTests(unittest.TestCase):
    def test_brace_extraction(self) -> None:
        text = "{๑}[๑] ข้าพเจ้าได้สดับมาอย่างนี้ {๒}[๗]"
        self.assertEqual(extract_brace_numbers(text), [1, 2])

    def test_thai_page_1_maps_to_pali_item_1(self) -> None:
        _require_pali_db()
        _require_thai_db()
        result = lookup_pali_for_thai_mcu(9, 1)
        self.assertEqual(result["thai_volume"], 9)
        self.assertEqual(result["thai_page"], 1)
        self.assertEqual(result["pali_items"], [1])
        self.assertGreater(len(result["pali_rows"]), 0)
        first = result["pali_rows"][0]
        self.assertEqual(first["volume"], 9)
        self.assertEqual(first["page"], 1)
        self.assertIn("พฺรหฺมชาลสุตฺตํ", first["content"])
        self.assertIn("เอวมฺเม", first["content"])

    def test_thai_page_without_braces_uses_previous_pali_item(self) -> None:
        _require_pali_db()
        _require_thai_db()
        result = lookup_pali_for_thai_mcu(9, 2)
        self.assertEqual(result["brace_source"], "previous_page")
        self.assertEqual(result["pali_items"], [1])
        self.assertTrue(any(row["volume"] == 9 for row in result["pali_rows"]))

    def test_same_page_number_is_not_a_reliable_map(self) -> None:
        _require_pali_db()
        _require_thai_db()
        result = lookup_pali_for_thai_mcu(9, 100)
        pali_pages = {row["page"] for row in result["pali_rows"]}
        self.assertTrue(pali_pages)
        self.assertNotIn(100, pali_pages)

    def test_selected_thai_pages_map_by_brace_not_by_thai_items(self) -> None:
        _require_pali_db()
        _require_thai_db()
        expected = {
            1: [1],
            3: [2, 3],
            10: [23, 24, 25],
            20: [34],
            50: [92],
            100: [162, 163],
            200: [320, 321],
            247: [385],
        }
        for thai_page, pali_items in expected.items():
            result = lookup_pali_for_thai_mcu(9, thai_page)
            self.assertEqual(
                result["pali_items"],
                pali_items,
                f"Thai MCU vol 9 page {thai_page}",
            )
            self.assertGreater(len(result["pali_rows"]), 0, f"page {thai_page}")
            self.assertTrue(
                all(row["volume"] == 9 for row in result["pali_rows"]),
                f"page {thai_page}",
            )

    def test_pali_item_1_spans_multiple_pali_pages(self) -> None:
        _require_pali_db()
        rows = search_pali_siam_by_item(9, 1)
        self.assertEqual([row["page"] for row in rows], [1, 2, 3])
        self.assertTrue(all(1 in parse_items(row["items"]) for row in rows))

        result = lookup_pali_for_thai_mcu(9, 1)
        self.assertEqual([row["page"] for row in result["pali_rows"]], [1, 2, 3])

    def test_continuation_page_returns_the_same_multi_page_pali_item(self) -> None:
        _require_pali_db()
        _require_thai_db()
        page_1 = lookup_pali_for_thai_mcu(9, 1)
        page_2 = lookup_pali_for_thai_mcu(9, 2)
        self.assertEqual(page_2["pali_items"], [1])
        self.assertEqual(
            [row["page"] for row in page_2["pali_rows"]],
            [row["page"] for row in page_1["pali_rows"]],
        )


if __name__ == "__main__":
    unittest.main()

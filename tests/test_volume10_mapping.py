"""Volume 10 matching rules, checked before the candidate is registered."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bilara_mapper import (  # noqa: E402
    DEFAULT_BILARA_DIR,
    load_bilara_index,
    load_local_items,
    map_pali_item,
)
from bilara_volumes import validated_volumes  # noqa: E402
from pali_search import DEFAULT_PALI_SIAM_DB  # noqa: E402
from volume9_dataset import (  # noqa: E402
    audit_boundaries,
    record_from_failure,
    record_from_mapping,
)
from volume10_candidate import VOLUME_10  # noqa: E402


def _require_inputs() -> None:
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}")
    sample = DEFAULT_BILARA_DIR / VOLUME_10.documents[0].root_path
    if not sample.exists():
        raise unittest.SkipTest(f"Bilara data not found: {sample}")


class Volume10MappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_inputs()
        cls.items = load_local_items(VOLUME_10)
        cls.naive = load_local_items(10)
        cls.index = load_bilara_index(VOLUME_10)
        cls.records = {}
        for number in sorted(cls.items):
            try:
                mapping = map_pali_item(
                    VOLUME_10,
                    number,
                    items=cls.items,
                    index=cls.index,
                )
            except Exception as error:
                cls.records[number] = record_from_failure(cls.items[number], error, cls.index)
            else:
                cls.records[number] = record_from_mapping(mapping)
        cls.audit = audit_boundaries(
            list(cls.records.values()),
            cls.index,
            expected_item_count=len(cls.items),
        )

    def test_volume_10_is_registered(self) -> None:
        self.assertTrue(VOLUME_10.validated)
        self.assertIs(VOLUME_10, validated_volumes()[1])
        self.assertEqual(
            [spec.identifier for spec in validated_volumes()],
            ["sya-9", "sya-10"],
        )

    def test_items_column_keeps_the_opening_paragraph(self) -> None:
        self.assertEqual(sorted(self.items), list(range(1, 331)))
        opening = self.items[1]
        self.assertEqual(opening.start_page, 1)
        self.assertTrue(opening.text.startswith("เอวมฺเม"))
        self.assertNotEqual(self.naive[1].start_page, 1)
        self.assertFalse(self.naive[1].text.startswith("เอวมฺเม"))

    def test_strict_opening_still_starts_the_first_sutta(self) -> None:
        self._assert_range(1, "dn14:1.1.1", "dn14:1.4.7")

    def test_shared_segment_opens_the_paragraph_that_begins_inside_it(self) -> None:
        self._assert_range(28, "dn14:1.31.1", "dn14:1.32.6")
        self._assert_range(29, "dn14:1.32.7", "dn14:1.32.38")
        shared = set(self.records[28]["bilara_ids"]) & set(self.records[29]["bilara_ids"])
        self.assertEqual(shared, set())

    def test_vowel_length_is_only_a_fallback(self) -> None:
        self._assert_range(42, "dn14:3.1.1", "dn14:3.2.9")
        self._assert_range(111, "dn16:4.4.1", "dn16:4.4.6")
        self._assert_range(122, "dn16:4.37.1", "dn16:4.38.6")
        # The closing line is somavaṇṇa in Siam and hemavaṇṇa in the root text.
        self._assert_range(123, "dn16:4.38.7", "dn16:4.38.10")

    def test_repeated_aparihaniya_openings_stay_in_order(self) -> None:
        # The longer formula used to swallow the next three sets.
        self._assert_range(71, "dn16:1.7.1", "dn16:1.8.1")
        self._assert_range(72, "dn16:1.8.2", "dn16:1.8.10")
        self._assert_range(74, "dn16:1.10.2", "dn16:1.10.12")
        self._assert_range(75, "dn16:1.11.1", "dn16:1.12.6")

    def test_edition_opening_of_the_amatassa_verse(self) -> None:
        # Siam “evaṃ vutte” is the root “atha kho” of the same verse.
        # The next paragraph is the reply, which has an extra “so”.
        self._assert_range(46, "dn14:3.7.12", "dn14:3.7.16")
        self._assert_range(47, "dn14:3.7.17", "dn14:3.7.17")

    def test_boundary_audit_passes(self) -> None:
        mapped = sum(record["status"] == "mapped" for record in self.records.values())
        self.assertEqual(mapped, 330)
        self.assertEqual(self.audit["duplicate_segment_ids"], 0)
        self.assertEqual(self.audit["order_errors"], [])
        self.assertEqual(self.audit["body_segments_between_items"], [])
        self.assertEqual(self.audit["items_whose_range_is_not_contiguous"], [])
        self.assertEqual(self.audit["items_whose_empty_english_left_the_range"], [])
        self.assertTrue(self.audit["valid"])
        # The Siam paragraph continues through the uddāna, on sya pages
        # past the last numbered page of the book.
        self._assert_range(330, "dn23:33.1", "dn23:35.4")

    def test_a_gap_or_a_duplicate_fails_the_audit(self) -> None:
        def copied():
            rows = []
            for record in self.records.values():
                row = dict(record)
                row["bilara_ids"] = list(record["bilara_ids"])
                rows.append(row)
            return rows

        gapped = copied()
        by_item = {row["item"]: row for row in gapped}
        dropped = by_item[123]["bilara_ids"].pop()
        gap_audit = audit_boundaries(gapped, self.index, expected_item_count=330)
        self.assertFalse(gap_audit["valid"])
        self.assertIn(
            dropped,
            [row["segment_id"] for row in gap_audit["body_segments_between_items"]],
        )

        duplicated = copied()
        by_item = {row["item"]: row for row in duplicated}
        shared = by_item[47]["bilara_ids"][0]
        by_item[46]["bilara_ids"].append(shared)
        duplicate_audit = audit_boundaries(
            duplicated,
            self.index,
            expected_item_count=330,
        )
        self.assertFalse(duplicate_audit["valid"])
        self.assertGreater(duplicate_audit["duplicate_segment_ids"], 0)

    def _assert_range(self, item: int, first: str, last: str) -> None:
        record = self.records[item]
        self.assertEqual(record["status"], "mapped", record.get("error"))
        self.assertEqual(record["bilara_ids"][0], first)
        self.assertEqual(record["bilara_ids"][-1], last)


if __name__ == "__main__":
    unittest.main()

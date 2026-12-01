"""Volume 9 dataset records keep the mapper range and leave failures empty."""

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
from pali_search import DEFAULT_PALI_SIAM_DB  # noqa: E402
from volume9_dataset import (  # noqa: E402
    EXPECTED_ITEM_COUNT,
    build_volume9_payload,
    record_from_failure,
    record_from_mapping,
    summarize_volume9,
    unexpected_mapping_problems,
)


def _require_inputs() -> None:
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(
            f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}"
        )
    sample = DEFAULT_BILARA_DIR / "root" / "pli" / "ms" / "sutta" / "dn" / "dn1_root-pli-ms.json"
    if not sample.exists():
        raise unittest.SkipTest(f"Bilara data not found: {sample}")


class Volume9RecordShapeTests(unittest.TestCase):
    def test_summary_counts_mapped_and_unmapped_records(self) -> None:
        mapped = {
            "status": "mapped",
            "item": 1,
            "bilara_ids": ["dn1:1.1", "dn1:1.2"],
            "english_reference": {"dn1:1.1": "Heard.", "dn1:1.2": ""},
            "empty_english_ids": ["dn1:1.2"],
            "flags": {
                "heading": True,
                "pe": False,
                "colophon": False,
                "uddana": False,
                "empty_english": True,
                "unmapped": False,
            },
        }
        unmapped = {
            "status": "unmapped",
            "item": 2,
            "bilara_ids": [],
            "english_reference": {},
            "empty_english_ids": [],
            "flags": {
                "heading": False,
                "pe": False,
                "colophon": False,
                "uddana": False,
                "empty_english": False,
                "unmapped": True,
            },
        }
        summary = summarize_volume9([mapped, unmapped])
        self.assertEqual(summary["total_local_items"], 2)
        self.assertEqual(summary["successfully_mapped"], 1)
        self.assertEqual(summary["unmapped_items"], 1)
        self.assertEqual(summary["unmapped_item_numbers"], [2])
        self.assertEqual(summary["items_with_empty_english"], 1)
        self.assertEqual(summary["items_containing_headings"], 1)
        self.assertEqual(summary["items_containing_pe"], 0)
        self.assertEqual(summary["min_bilara_segments"], 2)
        self.assertEqual(summary["max_bilara_segments"], 2)
        self.assertFalse(summary["mapping_complete"])

    def test_overlap_count_uses_shared_segment_ids(self) -> None:
        records = [
            {"status": "mapped", "item": 4, "bilara_ids": ["a", "b", "c"]},
            {"status": "mapped", "item": 5, "bilara_ids": ["c", "d"]},
            {"status": "unmapped", "item": 6, "bilara_ids": []},
        ]
        problems = unexpected_mapping_problems(records)
        self.assertEqual(problems["segments_assigned_to_multiple_items"], 1)
        self.assertEqual(problems["successive_mapped_pairs_that_overlap"], 1)
        self.assertEqual(problems["largest_successive_overlaps"][0]["shared_segments"], 1)

    def test_failure_record_has_an_empty_bilara_range(self) -> None:
        from bilara_mapper import LocalItem

        local_item = LocalItem(volume=9, item=212, pages=(176,), text="อาคมิสฺสนฺติ", start_page=176)
        record = record_from_failure(local_item, ValueError("No Bilara start segment"))
        self.assertEqual(record["status"], "unmapped")
        self.assertEqual(record["bilara_ids"], [])
        self.assertEqual(record["bilara_pali_text"], {})
        self.assertEqual(record["english_reference"], {})
        self.assertTrue(record["flags"]["unmapped"])
        self.assertIn("No Bilara start segment", record["error"])


class Volume9DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_inputs()
        cls.items = load_local_items(9)
        cls.index = load_bilara_index(9)
        cls.payload = build_volume9_payload(items=cls.items, index=cls.index)

    def test_dataset_has_one_record_per_local_item(self) -> None:
        records = self.payload["records"]
        self.assertEqual([record["item"] for record in records], list(range(1, 386)))
        self.assertEqual(self.payload["summary"]["total_local_items"], EXPECTED_ITEM_COUNT)
        self.assertEqual(self.payload["documents"], [f"dn{number}" for number in range(1, 14)])
        self.assertEqual(self.payload["volume"], 9)
        mapped = self.payload["summary"]["successfully_mapped"]
        unmapped = self.payload["summary"]["unmapped_items"]
        self.assertEqual(mapped + unmapped, EXPECTED_ITEM_COUNT)

    def test_unmapped_records_have_no_bilara_range(self) -> None:
        for record in self.payload["records"]:
            if record["status"] != "unmapped":
                continue
            self.assertEqual(record["bilara_ids"], [])
            self.assertEqual(record["bilara_pali_text"], {})
            self.assertEqual(record["english_reference"], {})
            self.assertEqual(record["empty_english_ids"], [])
            self.assertTrue(record["error"])
            self.assertIsNone(record["sutta_uid"])

    def test_mapped_ranges_keep_empty_english_and_special_segments(self) -> None:
        for record in self.payload["records"]:
            if record["status"] != "mapped":
                continue
            ids = record["bilara_ids"]
            self.assertEqual(list(record["bilara_pali_text"]), ids)
            self.assertEqual(list(record["english_reference"]), ids)
            self.assertGreaterEqual(len(ids), 1)
            for segment_id in record["empty_english_ids"]:
                self.assertIn(segment_id, ids)
                self.assertEqual(record["english_reference"][segment_id].strip(), "")
                self.assertIn(segment_id, record["bilara_pali_text"])
            for key in ("heading_ids", "pe_ids", "colophon_ids", "uddana_ids"):
                for segment_id in record[key]:
                    self.assertIn(segment_id, ids)

    def test_known_items_keep_the_checked_ranges(self) -> None:
        by_item = {record["item"]: record for record in self.payload["records"]}
        expectations = {
            1: ("dn1:1.1.1", "dn1:1.6.6"),
            90: ("dn1:3.71.1", "dn1:3.74.7"),
            385: ("dn13:82.1", "dn13:83.5"),
        }
        for item, (first, last) in expectations.items():
            record = by_item[item]
            mapping = map_pali_item(9, item, items=self.items, index=self.index)
            shaped = record_from_mapping(mapping)
            self.assertEqual(record, shaped)
            self.assertEqual(record["bilara_ids"][0], first)
            self.assertEqual(record["bilara_ids"][-1], last)
            self.assertEqual(record["status"], "mapped")
        self.assertIn("dn1:3.71.1", by_item[90]["empty_english_ids"])
        self.assertEqual(by_item[90]["english_reference"]["dn1:3.71.1"], "")
        self.assertIn("dn1:3.74.7", by_item[90]["colophon_ids"])
        self.assertTrue(by_item[385]["uddana_ids"])
        self.assertTrue(by_item[385]["colophon_ids"])


if __name__ == "__main__":
    unittest.main()

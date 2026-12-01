"""Volume 9 ranges are ordered and exclusive, not merely present."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bilara_mapper import (  # noqa: E402
    DEFAULT_BILARA_DIR,
    _local_norm,
    _segment_head,
    is_colophon,
    is_heading_id,
    is_pe_only,
    is_uddana,
    load_bilara_index,
    load_local_items,
)
from pali_search import DEFAULT_PALI_SIAM_DB  # noqa: E402
from volume9_dataset import EXPECTED_ITEM_COUNT, audit_boundaries, build_volume9_payload  # noqa: E402


def _require_inputs() -> None:
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}")
    sample = DEFAULT_BILARA_DIR / "root" / "pli" / "ms" / "sutta" / "dn" / "dn1_root-pli-ms.json"
    if not sample.exists():
        raise unittest.SkipTest(f"Bilara data not found: {sample}")


def _is_body(index, segment_id: str) -> bool:
    segment = index.by_id[segment_id]
    head = _segment_head(segment)
    if (
        is_heading_id(segment.segment_id)
        or is_pe_only(segment.pali, segment.normalized)
        or is_colophon(segment.normalized)
        or is_uddana(segment.normalized)
        or len(head) < 20
    ):
        return False
    return True


class Volume9BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_inputs()
        cls.items = load_local_items(9)
        cls.index = load_bilara_index(9)
        cls.payload = build_volume9_payload(items=cls.items, index=cls.index)
        cls.audit = cls.payload["boundaries"]
        cls.by_item = {record["item"]: record for record in cls.payload["records"]}

    def test_every_item_is_mapped_and_the_boundary_audit_passes(self) -> None:
        self.assertEqual(len(self.payload["records"]), EXPECTED_ITEM_COUNT)
        self.assertEqual(self.audit["mapped_items"], EXPECTED_ITEM_COUNT)
        self.assertEqual(self.audit["duplicate_segment_ids"], 0)
        self.assertEqual(self.audit["order_errors"], [])
        self.assertEqual(self.audit["body_segments_between_items"], [])
        self.assertEqual(self.audit["items_whose_range_is_not_contiguous"], [])
        self.assertEqual(self.audit["items_whose_empty_english_left_the_range"], [])
        self.assertTrue(self.audit["valid"])
        self.assertTrue(self.payload["mapping_complete"])

    def test_ranges_follow_bilara_order_without_shared_segments(self) -> None:
        seen: dict[str, int] = {}
        previous_end = -1
        for number in range(1, EXPECTED_ITEM_COUNT + 1):
            record = self.by_item[number]
            self.assertEqual(record["status"], "mapped")
            ids = record["bilara_ids"]
            self.assertGreaterEqual(len(ids), 1)
            first = self.index.by_id[ids[0]].index
            last = self.index.by_id[ids[-1]].index
            self.assertLess(previous_end, first)
            self.assertEqual(
                ids,
                [self.index.segments[position].segment_id for position in range(first, last + 1)],
            )
            for segment_id in ids:
                self.assertNotIn(segment_id, seen)
                seen[segment_id] = number
            previous_end = last

    def test_a_body_sentence_is_not_left_between_items(self) -> None:
        for earlier, later in zip(range(1, EXPECTED_ITEM_COUNT), range(2, EXPECTED_ITEM_COUNT + 1)):
            end_index = self.index.by_id[self.by_item[earlier]["bilara_ids"][-1]].index
            next_index = self.index.by_id[self.by_item[later]["bilara_ids"][0]].index
            for position in range(end_index + 1, next_index):
                segment = self.index.segments[position]
                self.assertFalse(
                    _is_body(self.index, segment.segment_id),
                    f"{segment.segment_id} sits between items {earlier} and {later}",
                )

    def test_empty_english_stays_empty_inside_the_range(self) -> None:
        self.assertGreater(self.payload["summary"]["items_with_empty_english"], 0)
        for record in self.payload["records"]:
            for segment_id in record["empty_english_ids"]:
                self.assertIn(segment_id, record["bilara_ids"])
                self.assertEqual(record["english_reference"][segment_id], "")
                self.assertTrue(record["bilara_pali_text"][segment_id].strip())

    def test_a_pe_abbreviation_does_not_hide_the_spelled_out_opening(self) -> None:
        # The local paragraph spells the passage out. A later …pe… segment
        # repeats only the opening and must not become the start.
        self.assertEqual(self.by_item[312]["bilara_ids"][0], "dn9:51.1")
        self.assertNotEqual(self.by_item[312]["bilara_ids"][0], "dn9:53.1")

    def test_a_repeated_block_stops_before_the_next_copy(self) -> None:
        for earlier_item, later_item in ((47, 48), (356, 357), (372, 373)):
            earlier_ids = set(self.by_item[earlier_item]["bilara_ids"])
            later_ids = set(self.by_item[later_item]["bilara_ids"])
            self.assertFalse(earlier_ids & later_ids)
            earlier = self.index.by_id[self.by_item[earlier_item]["bilara_ids"][-1]].index
            later = self.index.by_id[self.by_item[later_item]["bilara_ids"][0]].index
            self.assertLess(earlier, later)
        self.assertEqual(self.by_item[48]["bilara_ids"][0], "dn1:3.5.1")

    def test_the_next_item_start_keeps_the_real_ending(self) -> None:
        # Five unmatched segments must not cut the walk short once the next
        # item's start is known. Item 255's local text includes the close.
        self.assertEqual(self.by_item[255]["bilara_ids"][0], "dn6:15.1")
        self.assertEqual(self.by_item[255]["bilara_ids"][-1], "dn6:19.11")
        self.assertLess(
            self.index.by_id[self.by_item[255]["bilara_ids"][-1]].index,
            self.index.by_id[self.by_item[256]["bilara_ids"][0]].index,
        )

    def test_the_closing_sentence_stays_inside_the_item(self) -> None:
        record = self.by_item[100]
        last = self.index.by_id[record["bilara_ids"][-1]]
        tail = _sentence_tail(_local_norm(self.items[100]))
        head = _segment_head(last)
        self.assertTrue(head[:24] in _local_norm(self.items[100]) or tail[:24] in head)

    def test_sharing_one_segment_fails_the_audit(self) -> None:
        records = copy.deepcopy(self.payload["records"])
        records[1]["bilara_ids"] = [records[0]["bilara_ids"][-1]]
        audit = audit_boundaries(records, self.index)
        self.assertFalse(audit["valid"])
        self.assertGreater(audit["duplicate_segment_ids"], 0)

    def test_dropping_a_body_ending_fails_the_audit(self) -> None:
        records = copy.deepcopy(self.payload["records"])
        donor = next(
            record
            for record in records
            if len(record["bilara_ids"]) >= 2 and _is_body(self.index, record["bilara_ids"][-1])
        )
        donor["bilara_ids"] = donor["bilara_ids"][:-1]
        audit = audit_boundaries(records, self.index)
        self.assertFalse(audit["valid"])
        self.assertTrue(
            audit["body_segments_between_items"] or audit["items_whose_range_is_not_contiguous"]
        )


def _sentence_tail(text: str) -> str:
    return text[-40:]


if __name__ == "__main__":
    unittest.main()

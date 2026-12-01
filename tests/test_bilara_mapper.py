"""Tests for the Volume 9 Pāli → Bilara → Sujato English mapper."""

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
    AmbiguousMapping,
    load_bilara_index,
    load_local_items,
    map_pali_item,
)
from pali_search import DEFAULT_PALI_SIAM_DB  # noqa: E402


def _require_inputs() -> None:
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(
            f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}"
        )
    sample = DEFAULT_BILARA_DIR / "root" / "pli" / "ms" / "sutta" / "dn" / "dn1_root-pli-ms.json"
    if not sample.exists():
        raise unittest.SkipTest(f"Bilara data not found: {sample}")


class BilaraMapperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_inputs()
        cls.items = load_local_items(9)
        cls.index = load_bilara_index(9)

    def _map(self, item: int) -> dict:
        return map_pali_item(9, item, items=self.items, index=self.index)

    def _assert_range(self, mapping: dict, first: str, last: str) -> None:
        ids = mapping["bilara_segment_ids"]
        self.assertEqual(mapping["first_segment_id"], first)
        self.assertEqual(mapping["last_segment_id"], last)
        self.assertEqual(ids[0], first)
        self.assertEqual(ids[-1], last)
        first_index = self.index.by_id[first].index
        last_index = self.index.by_id[last].index
        expected = [
            self.index.segments[index].segment_id
            for index in range(first_index, last_index + 1)
        ]
        self.assertEqual(ids, expected)
        self.assertEqual(set(mapping["english_by_segment"]), set(ids))
        self.assertEqual(set(mapping["pali_by_segment"]), set(ids))

    def test_volume_9_has_complete_item_markers(self) -> None:
        self.assertEqual(sorted(self.items), list(range(1, 386)))
        self.assertEqual(self.items[1].pages, (1, 2, 3, 4))
        self.assertTrue(self.items[1].text.startswith("เอวมฺเม"))
        self.assertIn("อเมฺหสูติ", self.items[1].text)
        self.assertNotIn("[๒]", self.items[1].text)

    def test_item_1_multi_segment_range(self) -> None:
        mapping = self._map(1)
        self._assert_range(mapping, "dn1:1.1.1", "dn1:1.6.6")
        self.assertEqual(mapping["sutta_uid"], "dn1")
        self.assertEqual(mapping["local_pages"], [1, 2, 3, 4])
        self.assertEqual(len(mapping["bilara_segment_ids"]), 35)
        self.assertNotIn("dn1:0.1", mapping["bilara_segment_ids"])
        self.assertNotIn("dn1:1.0", mapping["bilara_segment_ids"])
        self.assertTrue(mapping["english_by_segment"]["dn1:1.1.1"].strip())
        self.assertTrue(mapping["english_by_segment"]["dn1:1.6.6"].strip())
        for segment_id in mapping["empty_english_segments"]:
            self.assertEqual(mapping["english_by_segment"][segment_id].strip(), "")
            self.assertIn(segment_id, mapping["bilara_segment_ids"])

    def test_item_51_one_segment(self) -> None:
        mapping = self._map(51)
        self._assert_range(mapping, "dn1:3.32.1", "dn1:3.32.1")
        self.assertEqual(mapping["local_pages"], [50])
        self.assertEqual(mapping["bilara_segment_ids"], ["dn1:3.32.1"])
        self.assertTrue(mapping["english_by_segment"]["dn1:3.32.1"].strip())

    def test_item_64_one_segment(self) -> None:
        mapping = self._map(64)
        self._assert_range(mapping, "dn1:3.45.1", "dn1:3.45.1")
        self.assertEqual(mapping["local_pages"], [53])
        self.assertNotIn("dn1:3.45.0", mapping["bilara_segment_ids"])

    def test_item_8_multi_segment_on_one_page(self) -> None:
        mapping = self._map(8)
        self._assert_range(mapping, "dn1:1.10.16", "dn1:1.10.22")
        self.assertEqual(mapping["local_pages"], [7])
        self.assertEqual(len(mapping["bilara_segment_ids"]), 7)
        self.assertIn("Cūḷasīlaṁ niṭṭhitaṁ", mapping["pali_by_segment"]["dn1:1.10.22"])

    def test_item_2_crosses_printed_pages(self) -> None:
        mapping = self._map(2)
        self._assert_range(mapping, "dn1:1.7.1", "dn1:1.7.2")
        self.assertEqual(mapping["local_pages"], [4, 5])
        self.assertNotIn("dn1:1.7.0.1", mapping["bilara_segment_ids"])
        self.assertNotIn("dn1:1.7.0.2", mapping["bilara_segment_ids"])

    def test_item_90_keeps_empty_english(self) -> None:
        mapping = self._map(90)
        self._assert_range(mapping, "dn1:3.71.1", "dn1:3.74.7")
        self.assertEqual(mapping["local_pages"], [57, 58, 59, 60, 61])
        self.assertIn("dn1:3.72.0", mapping["bilara_segment_ids"])
        self.assertIn("dn1:3.71.1", mapping["empty_english_segments"])
        self.assertIn("dn1:3.74.7", mapping["empty_english_segments"])
        self.assertEqual(mapping["english_by_segment"]["dn1:3.71.1"], "")
        self.assertEqual(mapping["english_by_segment"]["dn1:3.74.7"], "")
        self.assertIn("dn1:3.71.1", mapping["pali_by_segment"])
        self.assertIn("dn1:3.74.7", mapping["special_cases"]["colophon_segments"])

    def test_item_91_later_sutta(self) -> None:
        mapping = self._map(91)
        self._assert_range(mapping, "dn2:1.1", "dn2:7.5")
        self.assertEqual(mapping["sutta_uid"], "dn2")
        self.assertEqual(mapping["local_pages"], [61, 62, 63])
        self.assertNotIn("dn2:8.0", mapping["bilara_segment_ids"])
        self.assertTrue(mapping["english_by_segment"]["dn2:1.1"].strip())

    def test_item_141_later_sutta_opening(self) -> None:
        mapping = self._map(141)
        self._assert_range(mapping, "dn3:1.1.1", "dn3:1.1.3")
        self.assertEqual(mapping["sutta_uid"], "dn3")
        self.assertEqual(mapping["local_pages"], [114])

    def test_item_365_dn13_opening(self) -> None:
        mapping = self._map(365)
        self._assert_range(mapping, "dn13:1.1", "dn13:1.3")
        self.assertEqual(mapping["sutta_uid"], "dn13")
        self.assertEqual(mapping["local_pages"], [295])

    def test_item_256_page_window_offset(self) -> None:
        mapping = self._map(256)
        self._assert_range(mapping, "dn7:1.1", "dn7:2.4")
        self.assertEqual(mapping["local_pages"], [203])
        self.assertEqual(mapping["sutta_uid"], "dn7")
        self.assertIn("dn7:2.1", mapping["bilara_segment_ids"])
        self.assertIn("dn7:2.3", mapping["bilara_segment_ids"])
        self.assertIn("dn7:2.3", mapping["empty_english_segments"])
        self.assertEqual(mapping["english_by_segment"]["dn7:2.3"].strip(), "")
        self.assertIn("dn7:2.3", mapping["special_cases"]["pe_segments"])
        sya_204 = self.index.sya_page_starts[(9, 204)]
        self.assertEqual(self.index.segments[sya_204].segment_id, "dn7:2.3")

    def test_item_385_final_item(self) -> None:
        mapping = self._map(385)
        self._assert_range(mapping, "dn13:82.1", "dn13:83.5")
        self.assertEqual(mapping["local_pages"], [312])
        self.assertEqual(mapping["sutta_uid"], "dn13")
        self.assertEqual(len(mapping["bilara_segment_ids"]), 13)
        self.assertIn("dn13:82.6", mapping["empty_english_segments"])
        self.assertIn("dn13:83.5", mapping["empty_english_segments"])
        self.assertTrue(mapping["special_cases"]["uddana_segments"])
        self.assertTrue(mapping["special_cases"]["colophon_segments"])

    def _assert_no_shared_segments(self, earlier: int, later: int) -> None:
        left = set(self._map(earlier)["bilara_segment_ids"])
        right = set(self._map(later)["bilara_segment_ids"])
        self.assertFalse(
            left & right,
            f"items {earlier} and {later} share {sorted(left & right)}",
        )

    def test_item_212_page_window_includes_the_rest_of_the_page(self) -> None:
        opening = self._map(211)
        abbreviated = self._map(212)
        self._assert_range(opening, "dn5:16.1", "dn5:16.4")
        self._assert_range(abbreviated, "dn5:16.5", "dn5:16.5")
        self.assertNotIn("dn5:16.5", opening["bilara_segment_ids"])
        self.assertIn("pe", abbreviated["pali_by_segment"]["dn5:16.5"].lower())
        self._assert_range(self._map(213), "dn5:16.6", "dn5:16.6")
        self._assert_range(self._map(214), "dn5:16.7", "dn5:16.7")
        self._assert_range(self._map(215), "dn5:16.8", "dn5:16.8")

    def test_variant_openings_for_the_investigated_items(self) -> None:
        self._assert_range(self._map(254), "dn6:14.1", "dn6:14.6")
        self._assert_range(self._map(257), "dn7:2.5", "dn7:3.3")
        self._assert_range(self._map(258), "dn7:3.4", "dn7:5.1")
        self._assert_range(self._map(259), "dn7:5.2", "dn7:5.11")
        self._assert_range(self._map(286), "dn9:17.1", "dn9:18.12")
        self._assert_range(self._map(297), "dn9:33.1", "dn9:33.18")
        self._assert_range(self._map(299), "dn9:34.1", "dn9:34.24")
        self._assert_range(self._map(347), "dn11:83.6", "dn11:83.11")
        self._assert_range(self._map(348), "dn11:84.1", "dn11:85.10")
        self._assert_range(self._map(381), "dn13:33.1", "dn13:36.3")
        self._assert_range(self._map(292), "dn9:24.1", "dn9:28.3")

    def test_repeated_openings_do_not_share_a_range(self) -> None:
        self._assert_range(self._map(47), "dn1:3.1.1", "dn1:3.4.2")
        self._assert_range(self._map(48), "dn1:3.5.1", "dn1:3.8.2")
        self._assert_no_shared_segments(47, 48)
        self._assert_range(self._map(356), "dn12:9.4", "dn12:10.16")
        self._assert_range(self._map(357), "dn12:11.1", "dn12:11.16")
        self._assert_no_shared_segments(356, 357)
        self._assert_range(self._map(372), "dn13:17.1", "dn13:18.10")
        self._assert_range(self._map(373), "dn13:18.11", "dn13:18.14")
        self._assert_no_shared_segments(372, 373)

    def test_consecutive_boundaries_stop_before_the_next_item(self) -> None:
        self._assert_range(self._map(255), "dn6:15.1", "dn6:19.11")
        self._assert_range(self._map(256), "dn7:1.1", "dn7:2.4")
        self._assert_no_shared_segments(255, 256)
        self.assertEqual(self._map(255)["sutta_uid"], "dn6")
        self.assertEqual(self._map(256)["sutta_uid"], "dn7")
        self._assert_no_shared_segments(1, 2)
        self._assert_no_shared_segments(90, 91)
        self._assert_no_shared_segments(257, 258)
        self._assert_no_shared_segments(258, 259)

    def test_empty_english_stays_inside_the_mapped_range(self) -> None:
        mapping = self._map(90)
        self.assertTrue(mapping["has_empty_english"])
        self.assertEqual(
            mapping["empty_english_segment_ids"],
            mapping["empty_english_segments"],
        )
        self.assertIn("dn1:3.71.1", mapping["empty_english_segment_ids"])
        self.assertIn("dn1:3.74.7", mapping["empty_english_segment_ids"])

    def test_repeated_verse_uses_the_next_item_boundary(self) -> None:
        verse = self._map(159)
        self._assert_range(verse, "dn3:1.28.2", "dn3:1.28.5")
        self._assert_no_shared_segments(159, 161)
        self.assertEqual(self._map(160)["first_segment_id"], "dn3:1.28.6")

    def test_parallel_blocks_use_distinctive_wording(self) -> None:
        self._assert_range(self._map(163), "dn3:2.2.1", "dn3:2.3.6")
        self._assert_range(self._map(164), "dn3:2.3.7", "dn3:2.3.10")
        self._assert_range(self._map(165), "dn3:2.3.11", "dn3:2.3.13")
        self._assert_range(self._map(166), "dn3:2.3.14", "dn3:2.3.18")
        self._assert_no_shared_segments(163, 164)
        self._assert_no_shared_segments(164, 165)
        self._assert_no_shared_segments(165, 166)
        self._assert_range(self._map(241), "dn6:3.1", "dn6:3.6")
        self._assert_range(self._map(245), "dn6:7.1", "dn6:7.8")
        self._assert_range(self._map(247), "dn6:9.1", "dn6:9.8")
        self._assert_range(self._map(248), "dn6:10.1", "dn6:10.5")
        self._assert_range(self._map(249), "dn6:11.1", "dn6:11.9")
        self._assert_no_shared_segments(247, 249)
        self._assert_no_shared_segments(245, 247)
        self._assert_range(self._map(262), "dn8:6.1", "dn8:6.4")
        self._assert_no_shared_segments(262, 263)
        self._assert_range(self._map(346), "dn11:81.2", "dn11:83.5")
        self._assert_no_shared_segments(346, 347)
        self._assert_no_shared_segments(346, 348)

    def test_ambiguous_mapping_stays_unmapped(self) -> None:
        error = AmbiguousMapping(1, ["dn1:1.1.1", "dn1:1.2.1"], "openings tie")
        self.assertEqual(error.item_number, 1)
        self.assertEqual(error.candidates, ["dn1:1.1.1", "dn1:1.2.1"])
        self.assertIn("openings tie", str(error))


if __name__ == "__main__":
    unittest.main()

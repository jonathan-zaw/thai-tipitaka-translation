"""Translation-input package copies mapper ranges and Bilara English only."""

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

from bilara_mapper import (  # noqa: E402
    DEFAULT_BILARA_DIR,
    load_bilara_index,
    load_local_items,
    map_pali_item,
)
from dtipitaka_search import DEFAULT_THAI_MCU_DB  # noqa: E402
from pali_search import DEFAULT_PALI_SIAM_DB  # noqa: E402
from thai_pali_aligner import canonical_classification_pages  # noqa: E402
from volume9_translation_inputs import (  # noqa: E402
    SELECTED_VOLUME9_ITEMS,
    build_translation_item,
    build_volume9_translation_inputs,
    render_volume9_translation_inputs_report,
    segments_from_mapping,
    write_volume9_translation_inputs,
)


EXPECTED_RANGES = {
    1: ("dn1:1.1.1", "dn1:1.6.6"),
    2: ("dn1:1.7.1", "dn1:1.7.2"),
    8: ("dn1:1.10.16", "dn1:1.10.22"),
    90: ("dn1:3.71.1", "dn1:3.74.7"),
    159: ("dn3:1.28.2", "dn3:1.28.5"),
    292: ("dn9:24.1", "dn9:28.3"),
    385: ("dn13:82.1", "dn13:83.5"),
}


def _require_inputs() -> None:
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(
            f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}"
        )
    if not DEFAULT_THAI_MCU_DB.exists():
        raise unittest.SkipTest(f"thai_mcu database not found: {DEFAULT_THAI_MCU_DB}")
    sample = DEFAULT_BILARA_DIR / "root" / "pli" / "ms" / "sutta" / "dn" / "dn1_root-pli-ms.json"
    if not sample.exists():
        raise unittest.SkipTest(f"Bilara data not found: {sample}")
    try:
        canonical_classification_pages()
    except FileNotFoundError as exc:
        raise unittest.SkipTest(str(exc)) from exc


class SegmentCopyTests(unittest.TestCase):
    def test_segment_ids_stay_in_mapper_order_and_share_one_id(self) -> None:
        mapping = {
            "bilara_segment_ids": ["dn1:1.1.1", "dn1:1.1.2", "dn1:1.1.3"],
            "pali_by_segment": {
                "dn1:1.1.1": "Evaṁ.",
                "dn1:1.1.2": "Pe.",
                "dn1:1.1.3": "Tatiyaṁ.",
            },
            "english_by_segment": {
                "dn1:1.1.1": "So I have heard.",
                "dn1:1.1.2": "",
                "dn1:1.1.3": "   ",
            },
        }
        segments = segments_from_mapping(mapping)
        self.assertEqual([segment["id"] for segment in segments], mapping["bilara_segment_ids"])
        self.assertEqual(segments[0]["pali"], "Evaṁ.")
        self.assertEqual(segments[0]["english"], "So I have heard.")
        self.assertTrue(segments[0]["has_english"])
        self.assertEqual(segments[1]["pali"], "Pe.")
        self.assertIsNone(segments[1]["english"])
        self.assertFalse(segments[1]["has_english"])
        self.assertIsNone(segments[2]["english"])
        self.assertFalse(segments[2]["has_english"])
        self.assertNotIn("llm_translation", segments[0])

    def test_report_keeps_empty_english_and_adds_no_translation(self) -> None:
        item = build_translation_item(
            {
                "volume": 9,
                "item": 90,
                "local_pages": [57],
                "local_text": "local",
                "bilara_segment_ids": ["dn1:3.71.1", "dn1:3.71.2"],
                "pali_by_segment": {
                    "dn1:3.71.1": "Tatra.",
                    "dn1:3.71.2": "Ye te.",
                },
                "english_by_segment": {
                    "dn1:3.71.1": "",
                    "dn1:3.71.2": "Whatever.",
                },
            },
            {
                "volume": 9,
                "item": 90,
                "thai_mcu_pages": [40],
                "thai": "ไทย",
            },
            {40: [114]},
        )
        payload = {
            "selected_items": [90],
            "english_reference": "existing Bilara English",
            "llm_translation": None,
            "items": [item],
        }
        report = render_volume9_translation_inputs_report(payload)
        self.assertIn("[dn1:3.71.1]", report)
        self.assertIn("Tatra.", report)
        self.assertIn("<EMPTY>", report)
        self.assertIn("Whatever.", report)
        self.assertIn("Future LLM translation:\n  none", report)
        self.assertIsNone(item["future_llm_translation"])
        self.assertIsNone(item["bilara"]["segments"][0]["english"])
        self.assertEqual(item["source"]["pdf_pages"], [114])


class Volume9TranslationInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_inputs()
        cls.items = load_local_items(9)
        cls.index = load_bilara_index(9)
        cls.payload = build_volume9_translation_inputs(
            SELECTED_VOLUME9_ITEMS,
            items=cls.items,
            index=cls.index,
        )
        cls.by_item = {item["item"]: item for item in cls.payload["items"]}

    def test_package_contains_only_the_selected_items(self) -> None:
        self.assertEqual(self.payload["volume"], 9)
        self.assertEqual(self.payload["selected_items"], list(SELECTED_VOLUME9_ITEMS))
        self.assertEqual(list(self.by_item), list(SELECTED_VOLUME9_ITEMS))
        self.assertIsNone(self.payload["llm_translation"])
        self.assertIn("not an LLM translation", self.payload["english_reference"])

    def test_selected_items_keep_the_mapper_ranges(self) -> None:
        for item_number, (first, last) in EXPECTED_RANGES.items():
            built = self.by_item[item_number]
            mapping = map_pali_item(9, item_number, items=self.items, index=self.index)
            ids = [segment["id"] for segment in built["bilara"]["segments"]]
            self.assertEqual(ids, mapping["bilara_segment_ids"])
            self.assertEqual(built["bilara"]["segment_ids"], ids)
            self.assertEqual(built["bilara"]["first_id"], first)
            self.assertEqual(built["bilara"]["last_id"], last)
            self.assertEqual(ids[0], first)
            self.assertEqual(ids[-1], last)
            positions = [self.index.by_id[segment_id].index for segment_id in ids]
            self.assertEqual(positions, list(range(positions[0], positions[-1] + 1)))

    def test_english_uses_the_same_bilara_id_and_blank_stays_null(self) -> None:
        for item_number in SELECTED_VOLUME9_ITEMS:
            built = self.by_item[item_number]
            mapping = map_pali_item(9, item_number, items=self.items, index=self.index)
            seen_empty = False
            for segment in built["bilara"]["segments"]:
                segment_id = segment["id"]
                reference = self.index.by_id[segment_id]
                self.assertEqual(segment["pali"], reference.pali)
                self.assertEqual(segment["pali"], mapping["pali_by_segment"][segment_id])
                raw_english = mapping["english_by_segment"][segment_id]
                self.assertEqual(raw_english, reference.english)
                if str(raw_english).strip():
                    self.assertEqual(segment["english"], raw_english)
                    self.assertTrue(segment["has_english"])
                else:
                    seen_empty = True
                    self.assertIsNone(segment["english"])
                    self.assertFalse(segment["has_english"])
                    self.assertTrue(segment["pali"].strip())
            if item_number in {90, 385}:
                self.assertTrue(seen_empty, f"item {item_number} should keep an empty segment")
                self.assertGreater(built["bilara"]["segments_without_english"], 0)
            self.assertEqual(
                built["bilara"]["segments_with_english"]
                + built["bilara"]["segments_without_english"],
                len(built["bilara"]["segments"]),
            )
            self.assertIsNone(built["future_llm_translation"])

    def test_known_empty_english_segments_are_kept(self) -> None:
        empty_ids = {
            90: "dn1:3.71.1",
            385: "dn13:82.6",
        }
        for item_number, segment_id in empty_ids.items():
            segments = {
                segment["id"]: segment
                for segment in self.by_item[item_number]["bilara"]["segments"]
            }
            self.assertIn(segment_id, segments)
            self.assertIsNone(segments[segment_id]["english"])
            self.assertFalse(segments[segment_id]["has_english"])
            self.assertTrue(segments[segment_id]["pali"].strip())

    def test_thai_source_and_local_pali_come_from_the_existing_records(self) -> None:
        item1 = self.by_item[1]
        self.assertEqual(item1["source"]["thai_mcu_pages"], [1, 2, 3])
        self.assertIn(75, item1["source"]["pdf_pages"])
        self.assertIn("ได้สดับมาอย่างนี้", item1["source"]["thai"])
        self.assertNotIn("{๑}", item1["source"]["thai"])
        self.assertEqual(item1["local_pali"]["text"], self.items[1].text)
        self.assertEqual(item1["local_pali"]["pages"], list(self.items[1].pages))
        self.assertTrue(item1["local_pali"]["text"].startswith("เอวมฺเม"))
        by_pdf = {page["pdf_page"]: page for page in canonical_classification_pages()}
        for item_number in SELECTED_VOLUME9_ITEMS:
            built = self.by_item[item_number]
            local = self.items[item_number]
            self.assertEqual(built["local_pali"]["volume"], 9)
            self.assertEqual(built["local_pali"]["text"], local.text)
            self.assertEqual(built["local_pali"]["pages"], list(local.pages))
            self.assertEqual(built["source"]["volume"], 9)
            self.assertTrue(built["source"]["thai"].strip())
            self.assertTrue(built["source"]["thai_mcu_pages"])
            for pdf_page in built["source"]["pdf_pages"]:
                match = by_pdf[pdf_page]["mcu_match"]
                self.assertEqual(match["volume"], 9)
                self.assertIn(match["page"], built["source"]["thai_mcu_pages"])

    def test_written_package_has_null_english_and_no_generated_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            json_path, report_path = write_volume9_translation_inputs(
                self.payload,
                json_path=directory / "inputs.json",
                report_path=directory / "inputs.txt",
            )
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            report = report_path.read_text(encoding="utf-8")
        self.assertIsNone(loaded["llm_translation"])
        item90 = next(item for item in loaded["items"] if item["item"] == 90)
        empty = next(
            segment
            for segment in item90["bilara"]["segments"]
            if segment["id"] == "dn1:3.71.1"
        )
        self.assertIsNone(empty["english"])
        self.assertFalse(empty["has_english"])
        self.assertIn("ITEM 159", report)
        self.assertIn("dn3:1.28.2 → dn3:1.28.5", report)
        self.assertIn("dn9:24.1 → dn9:28.3", report)
        self.assertIn("dn13:82.1 → dn13:83.5", report)
        self.assertIn("<EMPTY>", report)
        self.assertIn("Future LLM translation:\n  none", report)


if __name__ == "__main__":
    unittest.main()

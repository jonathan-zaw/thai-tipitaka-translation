"""The range mapper is spec-driven. Volume 9 is the registered case."""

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
    LocalItem,
    load_bilara_index,
    load_local_items,
    map_pali_item,
)
from bilara_paths import build_bilara_documents  # noqa: E402
from bilara_volumes import (  # noqa: E402
    NEW_VOLUME_REQUIREMENTS,
    VOLUME_9,
    LocalPaliSource,
    PageReference,
    VolumeNotConfigured,
    make_volume_spec,
    resolve_mapping_spec,
    validated_volumes,
)
from pali_search import DEFAULT_PALI_SIAM_DB  # noqa: E402


def _require_volume_9_inputs() -> None:
    if not DEFAULT_PALI_SIAM_DB.exists():
        raise unittest.SkipTest(
            f"Local pali_siam database not found: {DEFAULT_PALI_SIAM_DB}"
        )
    sample = DEFAULT_BILARA_DIR / VOLUME_9.documents[0].root_path
    if not sample.exists():
        raise unittest.SkipTest(f"Bilara data not found: {sample}")


class GenericVolume9MappingTests(unittest.TestCase):
    """Same expected Volume 9 ranges, loaded through the spec id."""

    @classmethod
    def setUpClass(cls) -> None:
        _require_volume_9_inputs()
        cls.items = load_local_items(9)
        cls.items_named = load_local_items("sya-9")
        cls.index = load_bilara_index(9)
        cls.index_named = load_bilara_index("sya-9")
        cls.index_spec = load_bilara_index(VOLUME_9)

    def _map_named(self, item: int) -> dict:
        return map_pali_item(
            "sya-9",
            item,
            items=self.items_named,
            index=self.index_named,
        )

    def _assert_range(self, mapping: dict, first: str, last: str) -> None:
        ids = mapping["bilara_segment_ids"]
        self.assertEqual(mapping["first_segment_id"], first)
        self.assertEqual(mapping["last_segment_id"], last)
        self.assertEqual(ids[0], first)
        self.assertEqual(ids[-1], last)
        first_index = self.index_named.by_id[first].index
        last_index = self.index_named.by_id[last].index
        expected = [
            self.index_named.segments[index].segment_id
            for index in range(first_index, last_index + 1)
        ]
        self.assertEqual(ids, expected)
        self.assertEqual(set(mapping["english_by_segment"]), set(ids))
        self.assertEqual(set(mapping["pali_by_segment"]), set(ids))

    def test_registered_ids_load_the_same_volume_9_corpus(self) -> None:
        named_rows = [
            (segment.segment_id, segment.pali, segment.english)
            for segment in self.index_named.segments
        ]
        for index in (self.index, self.index_spec):
            rows = [
                (segment.segment_id, segment.pali, segment.english)
                for segment in index.segments
            ]
            self.assertEqual(rows, named_rows)
            self.assertEqual(index.page_starts, self.index_named.page_starts)
        self.assertEqual(self.index_named.sya_page_starts, self.index_named.page_starts)
        self.assertEqual(self.index_named.page_edition_code, "sya")
        self.assertEqual(self.index_named.page_edition_volume, 9)
        self.assertEqual(self.index_named.match, VOLUME_9.match)
        self.assertEqual(self.items_named[1].text, self.items[1].text)
        self.assertEqual(sorted(self.items_named), list(range(1, 386)))

    def test_named_spec_matches_integer_api_for_every_checked_item(self) -> None:
        for item in (1, 2, 8, 51, 64, 90, 91, 141, 256, 365, 385):
            by_number = map_pali_item(9, item, items=self.items, index=self.index)
            by_name = self._map_named(item)
            by_spec = map_pali_item(
                VOLUME_9,
                item,
                items=self.items,
                index=self.index_spec,
            )
            self.assertEqual(by_name, by_number)
            self.assertEqual(by_spec, by_number)

    def test_item_markers_and_known_ranges(self) -> None:
        self.assertEqual(self.items_named[1].pages, (1, 2, 3, 4))
        self.assertTrue(self.items_named[1].text.startswith("เอวมฺเม"))
        self.assertIn("อเมฺหสูติ", self.items_named[1].text)
        self.assertNotIn("[๒]", self.items_named[1].text)

        mapping = self._map_named(1)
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

        mapping = self._map_named(51)
        self._assert_range(mapping, "dn1:3.32.1", "dn1:3.32.1")
        self.assertEqual(mapping["local_pages"], [50])
        self.assertEqual(mapping["bilara_segment_ids"], ["dn1:3.32.1"])
        self.assertTrue(mapping["english_by_segment"]["dn1:3.32.1"].strip())

        mapping = self._map_named(64)
        self._assert_range(mapping, "dn1:3.45.1", "dn1:3.45.1")
        self.assertEqual(mapping["local_pages"], [53])
        self.assertNotIn("dn1:3.45.0", mapping["bilara_segment_ids"])

        mapping = self._map_named(8)
        self._assert_range(mapping, "dn1:1.10.16", "dn1:1.10.22")
        self.assertEqual(mapping["local_pages"], [7])
        self.assertEqual(len(mapping["bilara_segment_ids"]), 7)
        self.assertIn("Cūḷasīlaṁ niṭṭhitaṁ", mapping["pali_by_segment"]["dn1:1.10.22"])

        mapping = self._map_named(2)
        self._assert_range(mapping, "dn1:1.7.1", "dn1:1.7.2")
        self.assertEqual(mapping["local_pages"], [4, 5])
        self.assertNotIn("dn1:1.7.0.1", mapping["bilara_segment_ids"])
        self.assertNotIn("dn1:1.7.0.2", mapping["bilara_segment_ids"])

        mapping = self._map_named(90)
        self._assert_range(mapping, "dn1:3.71.1", "dn1:3.74.7")
        self.assertEqual(mapping["local_pages"], [57, 58, 59, 60, 61])
        self.assertIn("dn1:3.72.0", mapping["bilara_segment_ids"])
        self.assertIn("dn1:3.71.1", mapping["empty_english_segments"])
        self.assertIn("dn1:3.74.7", mapping["empty_english_segments"])
        self.assertEqual(mapping["english_by_segment"]["dn1:3.71.1"], "")
        self.assertEqual(mapping["english_by_segment"]["dn1:3.74.7"], "")
        self.assertIn("dn1:3.71.1", mapping["pali_by_segment"])
        self.assertIn("dn1:3.74.7", mapping["special_cases"]["colophon_segments"])

        mapping = self._map_named(91)
        self._assert_range(mapping, "dn2:1.1", "dn2:7.5")
        self.assertEqual(mapping["sutta_uid"], "dn2")
        self.assertEqual(mapping["local_pages"], [61, 62, 63])
        self.assertNotIn("dn2:8.0", mapping["bilara_segment_ids"])
        self.assertTrue(mapping["english_by_segment"]["dn2:1.1"].strip())

        mapping = self._map_named(141)
        self._assert_range(mapping, "dn3:1.1.1", "dn3:1.1.3")
        self.assertEqual(mapping["sutta_uid"], "dn3")
        self.assertEqual(mapping["local_pages"], [114])

        mapping = self._map_named(365)
        self._assert_range(mapping, "dn13:1.1", "dn13:1.3")
        self.assertEqual(mapping["sutta_uid"], "dn13")
        self.assertEqual(mapping["local_pages"], [295])

        mapping = self._map_named(256)
        self._assert_range(mapping, "dn7:1.1", "dn7:2.4")
        self.assertEqual(mapping["local_pages"], [203])
        self.assertEqual(mapping["sutta_uid"], "dn7")
        self.assertIn("dn7:2.1", mapping["bilara_segment_ids"])
        self.assertIn("dn7:2.3", mapping["bilara_segment_ids"])
        self.assertIn("dn7:2.3", mapping["empty_english_segments"])
        self.assertEqual(mapping["english_by_segment"]["dn7:2.3"].strip(), "")
        self.assertIn("dn7:2.3", mapping["special_cases"]["pe_segments"])
        sya_204 = self.index_named.sya_page_starts[(9, 204)]
        self.assertEqual(self.index_named.segments[sya_204].segment_id, "dn7:2.3")

        mapping = self._map_named(385)
        self._assert_range(mapping, "dn13:82.1", "dn13:83.5")
        self.assertEqual(mapping["local_pages"], [312])
        self.assertEqual(mapping["sutta_uid"], "dn13")
        self.assertEqual(len(mapping["bilara_segment_ids"]), 13)
        self.assertIn("dn13:82.6", mapping["empty_english_segments"])
        self.assertIn("dn13:83.5", mapping["empty_english_segments"])
        self.assertTrue(mapping["special_cases"]["uddana_segments"])
        self.assertTrue(mapping["special_cases"]["colophon_segments"])


class VolumeConfigurationTests(unittest.TestCase):
    def test_volume_9_and_volume_10_are_registered(self) -> None:
        self.assertEqual(
            [spec.identifier for spec in validated_volumes()],
            ["sya-9", "sya-10"],
        )
        for key in (9, "9", "sya-9", "sya9", "volume-9"):
            self.assertIs(resolve_mapping_spec(key), VOLUME_9)
        from volume10_candidate import VOLUME_10

        for key in (10, "10", "sya-10", "sya10", "volume-10", "sya-10-candidate"):
            self.assertIs(resolve_mapping_spec(key), VOLUME_10)

    def test_volume_9_spec_lists_the_data_a_volume_needs(self) -> None:
        spec = resolve_mapping_spec("sya-9")
        required = spec.requirements()
        for name, _explanation in NEW_VOLUME_REQUIREMENTS:
            self.assertIn(name, required)
        self.assertEqual(required["local_pali_source"], {"edition": "pali_siam", "volume": 9})
        self.assertEqual(
            required["collection_mapping"],
            {
                "pitaka": "sutta",
                "collection": "dn",
                "document_uids": [f"dn{number}" for number in range(1, 14)],
            },
        )
        self.assertEqual(
            required["page_reference_edition"],
            {"edition_code": "sya", "edition_volume": 9, "token_example": "sya9.1"},
        )
        self.assertEqual(
            required["bilara_root"][0],
            "root/pli/ms/sutta/dn/dn1_root-pli-ms.json",
        )
        self.assertEqual(
            required["english_translation"][0],
            "translation/en/sujato/sutta/dn/dn1_translation-en-sujato.json",
        )
        self.assertEqual(
            required["page_reference_files"][-1],
            "reference/pli/ms/sutta/dn/dn13_reference.json",
        )
        self.assertTrue(spec.validated)
        self.assertNotIn("dn14", required["collection_mapping"]["document_uids"])

    def test_another_collection_is_paths_only_until_it_is_registered(self) -> None:
        documents = build_bilara_documents(
            pitaka="sutta",
            collection="mn",
            uids=("mn1",),
            include_translation=False,
        )
        self.assertEqual(
            documents[0].root_path,
            "root/pli/ms/sutta/mn/mn1_root-pli-ms.json",
        )
        self.assertIsNone(documents[0].translation_path)
        self.assertEqual(
            documents[0].reference_path,
            "reference/pli/ms/sutta/mn/mn1_reference.json",
        )
        trial = make_volume_spec(
            identifier="mn-trial",
            title="Unvalidated example",
            local_pali=LocalPaliSource(edition="pali_siam", volume=11),
            pitaka="sutta",
            collection="mn",
            document_uids=("mn1",),
            page_reference=PageReference(edition_code="sya", edition_volume=11),
            include_translation=False,
            validated=False,
            validation_note="Example only. Mapping has not been checked.",
        )
        self.assertFalse(trial.validated)
        self.assertEqual(trial.local_pali.volume, 11)
        self.assertEqual(trial.page_reference.edition_volume, 11)
        with self.assertRaises(VolumeNotConfigured) as caught:
            resolve_mapping_spec("mn-trial")
        message = str(caught.exception)
        for name, _explanation in NEW_VOLUME_REQUIREMENTS:
            self.assertIn(name, message)
        with self.assertRaises(VolumeNotConfigured):
            map_pali_item(11, 1)
        with self.assertRaises(VolumeNotConfigured):
            load_bilara_index("dn")

    def test_explicit_spec_maps_without_rewriting_the_matcher(self) -> None:
        spec = make_volume_spec(
            identifier="xy-trial",
            title="Synthetic collection with its own page edition",
            local_pali=LocalPaliSource(edition="pali_siam", volume=7),
            pitaka="sutta",
            collection="xy",
            document_uids=("xy1", "xy2"),
            root_edition="ms",
            translation_lang="en",
            translation_author="example",
            page_reference=PageReference(edition_code="xyz", edition_volume=3),
            validated=False,
            validation_note="Fixture for the generic loader. Not a Tipitaka volume.",
        )
        self.assertFalse(spec.validated)
        with self.assertRaises(VolumeNotConfigured):
            resolve_mapping_spec("xy-trial")

        xy1_root = {
            "xy1:0.1": "Decoy title.",
            "xy1:1.1": "Evaṃ me sutaṃ.",
            "xy1:1.2": "Completely different decoy sentence.",
            "xy1:2.1": "Evaṃ me sutaṃ.",
            "xy1:8.0": "Middle heading.",
            "xy1:2.2": "Tathāgato.",
            "xy1:2.3": "…pe…",
            "xy1:2.4": "Suttaṃ niṭṭhitaṃ.",
            "xy1:2.5": "Tassuddānaṃ.",
            "xy1:3.1": "A later sentence not in the local item.",
        }
        xy1_reference = {
            "xy1:0.1": "",
            "xy1:1.1": "xyz7.5",
            "xy1:1.2": "xyz7.8",
            "xy1:2.1": "xyz3.5",
            "xy1:8.0": "",
            "xy1:2.2": "",
            "xy1:2.3": "",
            "xy1:2.4": "",
            "xy1:2.5": "",
            "xy1:3.1": "xyz3.8",
        }
        xy1_english = {
            "xy1:0.1": "Decoy title.",
            "xy1:1.1": "Wrong opening.",
            "xy1:1.2": "Wrong sentence.",
            "xy1:2.1": "So I have heard.",
            "xy1:8.0": "Middle heading.",
            "xy1:2.2": "The Realized One.",
            "xy1:2.3": "",
            "xy1:2.5": "",
            "xy1:3.1": "Later.",
        }
        with tempfile.TemporaryDirectory() as temp_name:
            root = Path(temp_name)
            _write_documents(
                root,
                spec,
                {
                    "xy1": (xy1_root, xy1_reference, xy1_english),
                    "xy2": (
                        {"xy2:1.1": "Dutiyo pāṭho."},
                        {"xy2:1.1": "xyz3.40"},
                        {"xy2:1.1": "Second text."},
                    ),
                },
            )
            index = load_bilara_index(spec, bilara_dir=root)
            local_item = LocalItem(
                volume=7,
                item=1,
                pages=(5, 6),
                text="เอวมฺเม สุตํ ตถาคโต ฯเปฯ สุตฺตํ นิฏฺฐิตํ ตสฺสุทฺทานํ",
                start_page=5,
            )
            mapping = map_pali_item(spec, 1, items={1: local_item}, index=index)

        self.assertEqual(index.page_edition_code, "xyz")
        self.assertEqual(index.page_edition_volume, 3)
        self.assertEqual(index.segments[index.page_starts[(3, 5)]].segment_id, "xy1:2.1")
        self.assertEqual(index.segments[index.page_starts[(7, 5)]].segment_id, "xy1:1.1")
        self.assertIn("xy2:1.1", index.by_id)
        self.assertEqual(mapping["volume"], 7)
        self.assertEqual(mapping["local_pages"], [5, 6])
        self.assertEqual(mapping["sutta_uid"], "xy1")
        self.assertEqual(
            mapping["bilara_segment_ids"],
            ["xy1:2.1", "xy1:8.0", "xy1:2.2", "xy1:2.3", "xy1:2.4", "xy1:2.5"],
        )
        self.assertEqual(mapping["english_by_segment"]["xy1:2.1"], "So I have heard.")
        self.assertEqual(mapping["english_by_segment"]["xy1:2.2"], "The Realized One.")
        self.assertEqual(mapping["english_by_segment"]["xy1:2.3"], "")
        self.assertEqual(mapping["english_by_segment"]["xy1:2.4"], "")
        self.assertIn("xy1:2.4", mapping["pali_by_segment"])
        self.assertEqual(mapping["english_by_segment"]["xy1:2.5"], "")
        self.assertIn("xy1:8.0", mapping["special_cases"]["headings"])
        self.assertIn("xy1:2.3", mapping["special_cases"]["pe_segments"])
        self.assertIn("xy1:2.4", mapping["special_cases"]["colophon_segments"])
        self.assertIn("xy1:2.5", mapping["special_cases"]["uddana_segments"])
        self.assertNotIn("xy1:1.1", mapping["bilara_segment_ids"])
        self.assertNotIn("xy1:3.1", mapping["bilara_segment_ids"])
        self.assertNotIn("xy2:1.1", mapping["bilara_segment_ids"])


def _write_documents(
    root: Path,
    spec,
    payloads: dict[str, tuple[dict[str, str], dict[str, str], dict[str, str] | None]],
) -> None:
    for document in spec.documents:
        root_payload, reference_payload, translation_payload = payloads[document.uid]
        _write_json(root / document.root_path, root_payload)
        _write_json(root / document.reference_path, reference_payload)
        if document.translation_path is not None and translation_payload is not None:
            _write_json(root / document.translation_path, translation_payload)


def _write_json(path: Path, payload: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

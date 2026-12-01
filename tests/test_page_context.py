"""Offline tests for PDF page context packages.

These tests read existing artifacts or in-memory fixtures. They do not
call Ollama, Gemini, or the network, and they do not rewrite alignment.
"""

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

from page_context import (  # noqa: E402
    BILARA_MAPPING_PATH,
    CLASSIFICATION_PATH,
    EXTRACTED_PAGES_PATH,
    PAGE_ALIGNMENT_PATH,
    THAI_PALI_ALIGNMENT_PATH,
    CatalogSegment,
    ContextSources,
    build_page_context,
    load_context_sources,
    write_page_context,
)


PROTECTED_PATHS = (
    EXTRACTED_PAGES_PATH,
    CLASSIFICATION_PATH,
    PAGE_ALIGNMENT_PATH,
    THAI_PALI_ALIGNMENT_PATH,
    BILARA_MAPPING_PATH,
    PROJECT_ROOT / "data" / "bilara" / "root" / "pli" / "ms" / "sutta" / "dn" / "dn1_root-pli-ms.json",
    PROJECT_ROOT / "data" / "pali_siam.db",
    PROJECT_ROOT / "D-tipitaka" / "1.2" / "thai_mcu.db",
)


def _require_artifacts() -> None:
    missing = [path for path in PROTECTED_PATHS[:6] if not path.is_file()]
    if missing:
        raise unittest.SkipTest("Missing context artifacts: " + ", ".join(str(path) for path in missing))


def _ids(references: list[dict]) -> list[str]:
    return [reference["id"] for reference in references]


def _snapshot(paths: tuple[Path, ...]) -> dict[Path, tuple[int, int]]:
    found: dict[Path, tuple[int, int]] = {}
    for path in paths:
        if not path.is_file():
            continue
        stat = path.stat()
        found[path] = (stat.st_size, stat.st_mtime_ns)
    return found


class Page77ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_artifacts()
        cls.sources = load_context_sources()
        cls.context = build_page_context(77, sources=cls.sources)

    def test_page_77_uses_the_extracted_thai_and_alignment(self) -> None:
        context = self.context
        thai = context["source"]["thai"]
        self.assertEqual(context["pdf_page"], 77)
        self.assertEqual(context["source"]["role"], "target_page_source")
        self.assertTrue(thai.startswith("สูตร]"))
        self.assertIn("[๖]", thai)
        self.assertIn("[๗]", thai)
        self.assertIn("[๘]", thai)
        self.assertEqual(context["alignment"]["classification"]["category"], "canonical scripture")
        mcu = context["alignment"]["thai_mcu"]
        self.assertEqual(mcu["volume"], 9)
        self.assertEqual(mcu["page"], 3)
        self.assertEqual(mcu["items"], "6 7 8")
        self.assertEqual(context["alignment"]["pali_items_on_page"], [2, 3])
        self.assertEqual(context["authority"]["target_page_thai"], "authoritative_source")
        self.assertEqual(context["neighbor_context"]["previous_page"]["role"], "context_not_source")
        self.assertIn("[๑. พรหมชาล", context["neighbor_context"]["previous_page"]["thai"])
        self.assertNotIn("[๑. พรหมชาล", thai)

    def test_item_1_tail_keeps_the_reply_and_not_the_previous_question(self) -> None:
        included = _ids(
            [
                reference
                for reference in self.context["references"]["included"]
                if reference["local_item"] == 1
            ]
        )
        context_only = [
            reference
            for reference in self.context["references"]["context_only"]
            if reference["role"] == "previous_page_question"
        ]
        self.assertEqual(
            included,
            ["dn1:1.5.4", "dn1:1.6.1", "dn1:1.6.2", "dn1:1.6.3", "dn1:1.6.4", "dn1:1.6.5", "dn1:1.6.6"],
        )
        self.assertEqual(_ids(context_only), ["dn1:1.5.1", "dn1:1.5.2", "dn1:1.5.3"])
        for reference in context_only:
            self.assertIn("previous", reference["reason"].lower())
            self.assertIn("alignment data does not store", reference["reason"])
        self.assertNotIn("dn1:1.5.1", self.context["usable_english_reference_ids"])
        self.assertIn("dn1:1.5.4", self.context["usable_english_reference_ids"])
        previous = self.context["neighbor_context"]["previous_page"]
        self.assertEqual(previous["role"], "context_not_source")
        self.assertIn("หรือว่า", previous["thai"])
        self.assertNotIn("หรือว่า", self.context["source"]["thai"])
        self.assertFalse(self.context["alignment_stores_segment_to_pdf_page"])
        codes = {warning["code"] for warning in self.context["warnings"]}
        self.assertIn("question_cut_is_not_an_alignment_field", codes)

    def test_headings_keep_culasila_and_not_the_broader_ethics_heading(self) -> None:
        included = self.context["references"]["included"]
        heading = next(reference for reference in included if "Cūḷasīla" in reference["pali"])
        self.assertEqual(heading["id"], "dn1:1.7.0.2")
        self.assertFalse(heading["reproduce_bilara_numbering"])
        self.assertEqual(heading["bilara_numbering_not_printed"], "2.1.")
        self.assertNotIn("2.1.", self.context["source"]["thai"])
        broader = next(
            reference
            for reference in self.context["references"]["context_only"]
            if reference["id"] == "dn1:1.7.0.1"
        )
        self.assertEqual(broader["role"], "broader_heading_not_printed")
        self.assertNotIn("dn1:1.7.0.1", self.context["usable_english_reference_ids"])
        self.assertIn("dn1:1.7.0.2", self.context["usable_english_reference_ids"])

    def test_precepts_stay_and_repeated_refrains_are_context_only(self) -> None:
        included = set(_ids(self.context["references"]["included"]))
        context_only = {
            reference["id"]: reference for reference in self.context["references"]["context_only"]
        }
        for segment_id in ("dn1:1.8.1", "dn1:1.8.3", "dn1:1.8.5"):
            self.assertIn(segment_id, included)
        for segment_id in ("dn1:1.8.2", "dn1:1.8.4", "dn1:1.8.6"):
            self.assertNotIn(segment_id, included)
            self.assertEqual(context_only[segment_id]["role"], "repeated_pali_refrain")
            self.assertIn("not a sentence", context_only[segment_id]["reason"])
            self.assertNotIn(segment_id, self.context["usable_english_reference_ids"])

    def test_thai_source_is_the_extracted_page(self) -> None:
        extracted = json.loads(EXTRACTED_PAGES_PATH.read_text(encoding="utf-8"))
        page = next(item for item in extracted if item["page"] == 77)
        self.assertEqual(self.context["source"]["thai"], page["text"])
        self.assertIn("จูฬศีล", self.context["source"]["thai"])
        self.assertIn("[๘]", self.context["source"]["thai"])

    def test_every_reference_has_a_reason(self) -> None:
        for name in ("included", "context_only", "unresolved", "withheld"):
            for reference in self.context["references"][name]:
                self.assertTrue(reference["reason"].strip(), name + " " + reference["id"])

    def test_context_does_not_claim_a_stored_segment_page_map(self) -> None:
        self.assertFalse(self.context["alignment_stores_segment_to_pdf_page"])
        encoded = json.dumps(self.context["references"], ensure_ascii=False)
        self.assertNotIn("alignment_database_proves", encoded)
        self.assertIn(
            "The alignment artifacts do not store a segment-to-PDF-page map.",
            self.context["limitations"],
        )

    def test_the_same_inputs_build_the_same_context(self) -> None:
        again = build_page_context(77, sources=self.sources)
        self.assertEqual(again, self.context)

    def test_culasila_heading_is_kept_outside_item_ranges(self) -> None:
        included = self.context["references"]["included"]
        heading = next(reference for reference in included if "Cūḷasīla" in reference["pali"])
        self.assertTrue(heading["heading"])
        self.assertEqual(heading["role"], "between_item_ranges")
        self.assertIsNone(heading["local_item"])
        owned = {
            segment_id
            for record in self.sources.mapping_by_item.values()
            for segment_id in record["bilara_ids"]
        }
        self.assertNotIn(heading["id"], owned)
        self.assertTrue(heading["english_usable"])
        self.assertNotIn(heading["english"], self.context["source"]["thai"])

    def test_item_4_is_not_target_page_content(self) -> None:
        included_items = {reference["local_item"] for reference in self.context["references"]["included"]}
        withheld_items = {reference["local_item"] for reference in self.context["references"]["withheld"]}
        self.assertNotIn(4, included_items)
        self.assertIn(4, withheld_items)
        item_4 = [
            reference
            for reference in self.context["references"]["withheld"]
            if reference["local_item"] == 4
        ]
        self.assertEqual(_ids(item_4), self.sources.mapping_by_item[4]["bilara_ids"])
        self.assertTrue(any("Musāvāda" in reference["pali"] for reference in item_4))
        self.assertNotIn("Musāvāda", self.context["source"]["thai"])
        self.assertIn(4, self.context["alignment"]["pali_row_items_not_opened"])
        codes = {warning["code"] for warning in self.context["warnings"]}
        self.assertIn("pali_row_contains_unopened_item", codes)

    def test_empty_english_on_a_real_segment_is_not_usable(self) -> None:
        empty = next(
            reference
            for group in self.context["references"].values()
            for reference in group
            if reference["id"] == "dn1:1.4.4"
        )
        self.assertIsNone(empty["english"])
        self.assertFalse(empty["english_usable"])
        self.assertNotIn("dn1:1.4.4", self.context["usable_english_reference_ids"])


class FixtureContextTests(unittest.TestCase):
    def test_empty_english_is_not_a_usable_translation(self) -> None:
        sources = _fixture(
            page=3,
            thai="ข้อความ",
            category="canonical scripture",
            pali_items=[1],
            segments=(
                CatalogSegment(0, "dn9:1.1.1", "Evaṁ me sutaṁ.", "   ", "", 1),
            ),
            records={
                1: {"item": 1, "status": "mapped", "bilara_ids": ["dn9:1.1.1"]},
            },
        )
        context = build_page_context(3, sources=sources)
        included = context["references"]["included"]
        self.assertEqual(_ids(included), ["dn9:1.1.1"])
        self.assertIsNone(included[0]["english"])
        self.assertFalse(included[0]["english_usable"])
        self.assertEqual(context["usable_english_reference_ids"], [])

    def test_front_matter_has_no_bilara_references(self) -> None:
        _require_artifacts()
        context = build_page_context(1, sources=load_context_sources())
        self.assertIn("พระไตรปิฏก", context["source"]["thai"])
        self.assertEqual(context["references"]["included"], [])
        self.assertEqual(context["references"]["withheld"], [])
        self.assertEqual(context["references"]["unresolved"], [])
        codes = {warning["code"] for warning in context["warnings"]}
        self.assertIn("not_canonical_no_bilara", codes)

    def test_missing_alignment_does_not_invent_a_mapping(self) -> None:
        sources = _fixture(
            page=10,
            thai="พระสูตร",
            category="canonical scripture",
            pali_items=None,
            alignment_status="unmatched",
            segments=(),
            records={},
        )
        context = build_page_context(10, sources=sources)
        self.assertEqual(context["references"]["included"], [])
        self.assertEqual(context["alignment"]["pali_items_on_page"], [])
        self.assertIsNone(context["alignment"]["thai_mcu"])
        codes = {warning["code"] for warning in context["warnings"]}
        self.assertIn("unmatched_page", codes)
        self.assertIn("missing_pali_alignment", codes)
        self.assertNotIn("dn1:1.1.1", json.dumps(context["references"], ensure_ascii=False))

    def test_builder_does_not_modify_alignment_artifacts(self) -> None:
        _require_artifacts()
        before = _snapshot(PROTECTED_PATHS)
        sources = load_context_sources()
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "context.json"
            write_page_context(77, destination, sources=sources)
            self.assertTrue(destination.is_file())
            write_page_context(1, Path(tmp) / "front.json", sources=sources)
            with self.assertRaises(FileExistsError):
                write_page_context(77, destination, sources=sources)
        self.assertEqual(_snapshot(PROTECTED_PATHS), before)

    def test_builder_does_not_hardcode_page_77_segment_ids(self) -> None:
        source = (SRC_DIR / "page_context.py").read_text(encoding="utf-8")
        for segment_id in (
            "dn1:1.5.1",
            "dn1:1.5.4",
            "dn1:1.6.6",
            "dn1:1.7.0.1",
            "dn1:1.7.0.2",
            "dn1:1.8.1",
            "dn1:1.8.2",
            "dn1:1.9.1",
        ):
            self.assertNotIn(segment_id, source)
        self.assertNotIn("11434", source)
        self.assertNotIn("GEMINI", source)


def _fixture(
    *,
    page: int,
    thai: str,
    category: str,
    pali_items: list[int] | None,
    segments: tuple[CatalogSegment, ...],
    records: dict[int, dict],
    alignment_status: str = "matched",
) -> ContextSources:
    classification = {
        page: {
            "pdf_page": page,
            "category": category,
            "reason": "fixture",
            "mcu_match": None,
        }
    }
    alignment = {
        page: {
            "pdf_page": page,
            "status": alignment_status,
            "matches": [],
        }
    }
    thai_pali: dict[int, dict] = {}
    if pali_items is not None:
        thai_pali[page] = {
            "pdf_page": page,
            "thai_volume": 9,
            "thai_page": 1,
            "thai_items": " ".join(str(item) for item in pali_items),
            "thai_brackets": [],
            "brace_numbers_raw": list(pali_items),
            "brace_source": "page",
            "pali_items": list(pali_items),
            "pali_pages": [1],
            "pali_rows": [{"page": 1, "items": " ".join(str(item) for item in pali_items)}],
            "status": "mapped",
        }
    return ContextSources(
        extracted_by_page={page: thai},
        classification_by_page=classification,
        alignment_by_page=alignment,
        thai_pali_by_page=thai_pali,
        mapping_by_item=records,
        segments=segments,
        source_labels={"fixture": "memory"},
    )

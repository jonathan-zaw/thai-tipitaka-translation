"""Tests for the translation package assembler.

Fixtures are the extracted page strings and the existing page 77 context
file. Nothing is translated and nothing is written.
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_structure import analyze_structure  # noqa: E402
from translation_package import (  # noqa: E402
    APPROVED,
    ERROR,
    ESTABLISHED,
    NO_APPROVED_ENGLISH,
    NONE,
    READY,
    REVIEW_REQUIRED,
    UNESTABLISHED,
    UNKNOWN,
    UNSUPPORTED,
    assemble_translation_package,
)


EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
PAGE_77_CONTEXT_PATH = (
    PROJECT_ROOT / "data" / "output" / "context_tests" / "page_0077" / "context.json"
)
PROTECTED_PATHS = (
    EXTRACTED_PAGES_PATH,
    PAGE_77_CONTEXT_PATH,
    PAGE_77_CONTEXT_PATH.with_name("context.json.bak"),
    PROJECT_ROOT / "data" / "output" / "translation_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_text_files" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
)


def _pages() -> dict[int, str]:
    payload = json.loads(EXTRACTED_PAGES_PATH.read_text(encoding="utf-8"))
    return {int(page["page"]): page.get("text") or "" for page in payload}


def _snapshot(paths: tuple[Path, ...]) -> dict[Path, tuple[int, int] | None]:
    found: dict[Path, tuple[int, int] | None] = {}
    for path in paths:
        if not path.is_file():
            found[path] = None
            continue
        stat = path.stat()
        found[path] = (stat.st_size, stat.st_mtime_ns)
    return found


def _reference(segment_id: str, english: str, **extra: object) -> dict:
    record = {
        "id": segment_id,
        "local_item": None,
        "role": "fixture",
        "reason": "fixture",
        "certainty": "fixture",
        "sya_page": None,
        "heading": False,
        "pali": extra.pop("pali", english),
        "english": english,
        "english_usable": extra.pop("english_usable", True),
    }
    record.update(extra)
    return record


def _context(
    page: int,
    thai: str,
    included: list[dict],
    usable: list[str],
    **extra: object,
) -> dict:
    future = extra.pop("future_ids", list(usable))
    omit_ids = extra.pop("omit_ids", False)
    payload = {
        "pdf_page": page,
        "context_status": "ready_for_inspection",
        "source": {"role": "target_page_source", "thai": thai},
        "neighbor_context": {
            "previous_page": extra.pop("previous", None),
            "next_page": extra.pop("next", None),
        },
        "references": {
            "included": included,
            "context_only": extra.pop("context_only", []),
            "unresolved": extra.pop("unresolved", []),
            "withheld": extra.pop("withheld", []),
        },
        "warnings": extra.pop("warnings", []),
        "limitations": extra.pop("limitations", []),
        "alignment_stores_segment_to_pdf_page": False,
    }
    if "alignment" in extra:
        payload["alignment"] = extra.pop("alignment")
    if not omit_ids:
        payload["usable_english_reference_ids"] = list(usable)
        payload["for_a_future_model"] = {
            "translate_this": "source.thai",
            "supporting_references": "references.included",
            "usable_english_reference_ids": list(future),
        }
    payload.update(extra)
    return payload


def _ids(package) -> list[str]:
    return [reference.id for reference in package.supporting_references]


def _codes(package) -> set[str]:
    return {condition.code for condition in package.conditions}


class Page77PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not EXTRACTED_PAGES_PATH.is_file() or not PAGE_77_CONTEXT_PATH.is_file():
            raise unittest.SkipTest("Missing page 77 fixtures")
        cls.pages = _pages()
        cls.context = json.loads(PAGE_77_CONTEXT_PATH.read_text(encoding="utf-8"))
        cls.package = assemble_translation_package(77, cls.pages[77], cls.context)

    def test_page_77_source_text_and_structure(self) -> None:
        package = self.package
        previous = self.context["neighbor_context"]["previous_page"]["thai"]
        following = self.context["neighbor_context"]["next_page"]["thai"]
        self.assertEqual(package.pdf_page, 77)
        self.assertEqual(package.status, READY)
        self.assertEqual(package.source_thai, self.pages[77])
        self.assertEqual(package.source_thai, self.context["source"]["thai"])
        self.assertTrue(package.source_thai.startswith("สูตร]"))
        self.assertNotIn(previous, package.source_thai)
        self.assertNotIn(following, package.source_thai)
        self.assertNotIn("หรือว่า", package.source_thai)
        structure = package.structure
        self.assertIsNotNone(structure)
        self.assertEqual(
            structure,
            analyze_structure(self.pages[77], previous, following, pdf_page=77),
        )
        self.assertEqual("".join(element.text for element in structure.elements), package.source_thai)
        self.assertEqual(structure.detection_status, "detected")
        markers = [element.text.strip() for element in structure.elements if element.kind == "paragraph_marker"]
        self.assertEqual(markers, ["[๖]", "[๗]", "[๘]"])
        items = [element.number for element in structure.elements if element.kind == "numbered_item"]
        self.assertEqual(items, ["1", "2", "3"])

    def test_page_77_approved_reference_ids(self) -> None:
        approved = self.context["usable_english_reference_ids"]
        self.assertEqual(
            approved,
            self.context["for_a_future_model"]["usable_english_reference_ids"],
        )
        self.assertEqual(_ids(self.package), approved)
        self.assertEqual(self.package.reference_support, APPROVED)
        self.assertEqual(self.package.mapping_status, ESTABLISHED)
        self.assertIn("dn1:1.7.0.2", approved)
        self.assertNotIn("dn1:1.7.0.1", approved)
        self.assertNotIn("dn1:1.5.1", approved)
        flagged_english = [
            reference["id"]
            for name in ("included", "context_only", "unresolved", "withheld")
            for reference in self.context["references"][name]
            if reference.get("english_usable")
        ]
        self.assertNotEqual(_ids(self.package), flagged_english)
        self.assertGreater(len(flagged_english), len(approved))

    def test_page_77_display_english_drops_only_the_unprinted_prefix(self) -> None:
        heading = next(reference for reference in self.package.supporting_references if reference.id == "dn1:1.7.0.2")
        self.assertEqual(heading.original_english, "2.1. The Shorter Section on Ethics")
        self.assertEqual(heading.original_pali, "2.1. Cūḷasīla")
        self.assertEqual(heading.display_english, "The Shorter Section on Ethics")
        self.assertEqual(heading.display_pali, "Cūḷasīla")
        self.assertEqual(heading.removed_numbering, "2.1.")
        self.assertEqual(heading.record["english"], heading.original_english)
        self.assertEqual(heading.record["pali"], heading.original_pali)
        self.assertEqual(heading.record["bilara_numbering_not_printed"], "2.1.")
        self.assertIs(heading.record["reproduce_bilara_numbering"], False)
        for reference in self.package.supporting_references:
            if reference.id == heading.id:
                continue
            self.assertEqual(reference.display_english, reference.original_english)
            self.assertEqual(reference.display_pali, reference.original_pali)
            self.assertIsNone(reference.removed_numbering)
            self.assertNotIn("bilara_numbering_not_printed", reference.record)

    def test_previous_page_withheld_and_unresolved_stay_out_of_the_source(self) -> None:
        package = self.package
        separated = package.separated_context
        self.assertIsNotNone(separated)
        previous = self.context["neighbor_context"]["previous_page"]
        self.assertEqual(separated.previous_page["pdf_page"], 76)
        self.assertEqual(separated.previous_page["role"], "context_not_source")
        self.assertEqual(separated.previous_page["thai"], previous["thai"])
        self.assertIn("หรือว่า", separated.previous_page["thai"])
        withheld = self.context["references"]["withheld"]
        self.assertTrue(withheld)
        self.assertEqual(separated.withheld_reference_ids, tuple(reference["id"] for reference in withheld))
        self.assertTrue(any(reference["english_usable"] for reference in withheld))
        for reference in withheld:
            self.assertNotIn(reference["id"], _ids(package))
        context_only = [reference["id"] for reference in self.context["references"]["context_only"]]
        self.assertEqual(separated.context_only_reference_ids, tuple(context_only))
        for segment_id in context_only:
            self.assertNotIn(segment_id, _ids(package))
        self.assertEqual(separated.unresolved_references, ())
        self.assertFalse(separated.alignment_stores_segment_to_pdf_page)
        self.assertTrue(separated.warnings)
        self.assertIn("สุปปิยปริพาชก", separated.previous_page["thai"])
        self.assertNotIn("สุปปิยปริพาชก", package.source_thai)

    def test_assembly_preserves_inputs_and_is_deterministic(self) -> None:
        before_files = _snapshot(PROTECTED_PATHS)
        original = copy.deepcopy(self.context)
        again = assemble_translation_package(77, self.pages[77], self.context)
        self.assertEqual(self.context, original)
        self.assertEqual(again, self.package)
        self.assertEqual(again.source_thai, self.pages[77])
        self.assertEqual(_snapshot(PROTECTED_PATHS), before_files)


class ReferenceSelectionTests(unittest.TestCase):
    def test_numbering_is_removed_only_when_metadata_names_it(self) -> None:
        thai = "ข้อความบนหน้านี้"
        included = [
            _reference(
                "dn9:1.1.1",
                "2.1. The Shorter Section on Ethics",
                pali="2.1. Cūḷasīla",
                reproduce_bilara_numbering=False,
                bilara_numbering_not_printed="2.1.",
            ),
            _reference(
                "dn9:1.1.2",
                "2.1. Unusual numbering stays",
                pali="2.1. Unusual numbering stays",
            ),
            _reference(
                "dn9:1.1.3",
                "2.1. Title",
                pali="2.1. Title",
                reproduce_bilara_numbering=False,
                bilara_numbering_not_printed="2.",
            ),
            _reference(
                "dn9:1.1.4",
                "2.1. Kept because reproduction is allowed",
                pali="2.1. Kept because reproduction is allowed",
                reproduce_bilara_numbering=True,
                bilara_numbering_not_printed="2.1.",
            ),
            _reference(
                "dn9:1.1.5",
                "2.1. No prefix was named",
                pali="2.1. No prefix was named",
                reproduce_bilara_numbering=False,
            ),
        ]
        context = _context(9, thai, included, [record["id"] for record in included])
        package = assemble_translation_package(9, thai, context)
        by_id = {reference.id: reference for reference in package.supporting_references}
        self.assertEqual(by_id["dn9:1.1.1"].display_english, "The Shorter Section on Ethics")
        self.assertEqual(by_id["dn9:1.1.1"].original_english, included[0]["english"])
        self.assertEqual(by_id["dn9:1.1.2"].display_english, "2.1. Unusual numbering stays")
        self.assertEqual(by_id["dn9:1.1.3"].display_english, "2.1. Title")
        self.assertIsNone(by_id["dn9:1.1.3"].removed_numbering)
        self.assertEqual(
            by_id["dn9:1.1.4"].display_english,
            "2.1. Kept because reproduction is allowed",
        )
        self.assertEqual(by_id["dn9:1.1.5"].display_english, "2.1. No prefix was named")

    def test_english_usable_does_not_select_references(self) -> None:
        thai = "หน้าที่มีรายการอ้างอิง"
        included = [
            _reference("dn9:2.1.1", "Listed even though the flag is false.", english_usable=False),
            _reference("dn9:2.1.2", "Usable but not approved.", english_usable=True),
        ]
        withheld = [_reference("dn9:2.1.3", "Withheld and usable.", english_usable=True)]
        context = _context(
            12,
            thai,
            included,
            ["dn9:2.1.1"],
            withheld=withheld,
            previous={"pdf_page": 11, "role": "context_not_source", "thai": "หน้าก่อน"},
        )
        package = assemble_translation_package(12, thai, context)
        self.assertEqual(_ids(package), ["dn9:2.1.1"])
        self.assertEqual(package.source_thai, thai)
        self.assertEqual(package.separated_context.withheld_reference_ids, ("dn9:2.1.3",))
        self.assertEqual(package.separated_context.previous_page["thai"], "หน้าก่อน")
        self.assertNotIn("หน้าก่อน", package.source_thai)

    def test_explicit_empty_approval_adds_no_references(self) -> None:
        thai = "หน้าไม่มีอังกฤษที่อนุมัติ"
        included = [_reference("dn9:3.1.1", "Present and usable.", english_usable=True)]
        context = _context(
            20,
            thai,
            included,
            [],
            alignment={
                "classification": {"category": "canonical scripture"},
                "page_alignment_status": "matched",
            },
        )
        package = assemble_translation_package(20, thai, context)
        self.assertEqual(package.status, READY)
        self.assertEqual(package.reference_support, NONE)
        self.assertEqual(package.mapping_status, NO_APPROVED_ENGLISH)
        self.assertEqual(package.supporting_references, ())
        self.assertIn("no_approved_english_references", _codes(package))
        self.assertEqual(package.source_thai, thai)
        self.assertNotIn("Present and usable.", package.source_thai)

    def test_unsupported_mapping_does_not_invent_a_range(self) -> None:
        thai = "พระไตรปิฏกภาษาไทย"
        tempting = _reference("dn1:9.9.9", "Do not invent this range.", english_usable=True)
        context = _context(
            1,
            thai,
            [tempting],
            [],
            next={"pdf_page": 2, "role": "context_not_source", "thai": "NEXT PAGE ONLY"},
            warnings=[
                {
                    "code": "not_canonical_no_bilara",
                    "message": "This page is not classified as canonical scripture.",
                }
            ],
            alignment={
                "classification": {"category": "front matter"},
                "page_alignment_status": "unmatched",
            },
        )
        package = assemble_translation_package(1, thai, context)
        self.assertEqual(package.status, READY)
        self.assertEqual(package.reference_support, NONE)
        self.assertEqual(package.mapping_status, UNSUPPORTED)
        self.assertEqual(package.supporting_references, ())
        self.assertIn("unsupported_page_mapping", _codes(package))
        self.assertEqual(package.source_thai, thai)
        self.assertNotIn("NEXT PAGE ONLY", package.source_thai)
        self.assertNotIn("dn1:9.9.9", _ids(package))

    def test_unknown_mapping_does_not_invent_a_range(self) -> None:
        thai = "หน้าไม่ทราบการจับคู่"
        context = _context(
            30,
            thai,
            [_reference("dn1:8.8.8", "Not an established range.", english_usable=True)],
            [],
        )
        package = assemble_translation_package(30, thai, context)
        self.assertEqual(package.status, READY)
        self.assertEqual(package.mapping_status, UNKNOWN)
        self.assertEqual(package.supporting_references, ())
        self.assertIn("unknown_page_mapping", _codes(package))
        self.assertEqual(package.source_thai, thai)

    def test_an_approved_id_outside_included_is_not_promoted(self) -> None:
        thai = "หน้าเป้าหมาย"
        context = _context(
            31,
            thai,
            [_reference("dn9:4.1.1", "This one is included.")],
            ["dn9:4.1.1", "dn9:4.1.2"],
            withheld=[_reference("dn9:4.1.2", "This one is withheld.", english_usable=True)],
            unresolved=[
                {
                    "id": "dn9:4.1.3",
                    "role": "page_boundary_unresolved",
                    "reason": "The Siam page is shared.",
                    "english": "Unresolved.",
                    "english_usable": True,
                }
            ],
        )
        package = assemble_translation_package(31, thai, context)
        self.assertEqual(package.status, REVIEW_REQUIRED)
        self.assertEqual(_ids(package), ["dn9:4.1.1"])
        self.assertIn("approved_reference_not_included", _codes(package))
        self.assertEqual(package.separated_context.withheld_reference_ids, ("dn9:4.1.2",))
        self.assertEqual(package.separated_context.unresolved_references[0]["id"], "dn9:4.1.3")
        self.assertNotIn("Unresolved.", package.source_thai)
        self.assertNotIn("This one is withheld.", package.source_thai)


class PackageFailureTests(unittest.TestCase):
    def test_missing_context_selects_nothing(self) -> None:
        thai = "ข้อความที่มีอยู่"
        package = assemble_translation_package(77, thai, None)
        self.assertEqual(package.status, ERROR)
        self.assertEqual(package.pdf_page, 77)
        self.assertEqual(package.source_thai, thai)
        self.assertEqual(package.reference_support, UNESTABLISHED)
        self.assertEqual(package.supporting_references, ())
        self.assertIn("missing_context", _codes(package))
        self.assertIsNotNone(package.structure)
        self.assertEqual("".join(element.text for element in package.structure.elements), thai)

    def test_invalid_context_does_not_use_english_usable(self) -> None:
        thai = "ข้อความ"
        package = assemble_translation_package(4, thai, ["not", "a", "context"])
        self.assertEqual(package.status, ERROR)
        self.assertIn("invalid_context", _codes(package))
        self.assertEqual(package.supporting_references, ())

        unlabeled = {
            "references": {
                "included": [_reference("dn9:5.1.1", "Should not be selected.", english_usable=True)]
            }
        }
        missing_page = assemble_translation_package(4, thai, unlabeled)
        self.assertEqual(missing_page.status, ERROR)
        self.assertIn("context_page_missing", _codes(missing_page))
        self.assertEqual(missing_page.supporting_references, ())

        mismatched = _context(8, thai, [_reference("dn9:5.1.1", "Wrong page.")], ["dn9:5.1.1"])
        wrong_page = assemble_translation_package(4, thai, mismatched)
        self.assertEqual(wrong_page.status, ERROR)
        self.assertIn("context_page_mismatch", _codes(wrong_page))
        self.assertEqual(wrong_page.supporting_references, ())
        self.assertEqual(wrong_page.source_thai, thai)

    def test_missing_or_disagreeing_approval_lists_select_nothing(self) -> None:
        thai = "ข้อความ"
        included = [_reference("dn9:6.1.1", "Usable English.", english_usable=True)]
        missing = _context(6, thai, included, ["dn9:6.1.1"], omit_ids=True)
        package = assemble_translation_package(6, thai, missing)
        self.assertEqual(package.status, ERROR)
        self.assertIn("usable_reference_ids_missing", _codes(package))
        self.assertEqual(package.supporting_references, ())
        self.assertEqual(package.reference_support, UNESTABLISHED)

        disagreed = _context(6, thai, included, ["dn9:6.1.1"], future_ids=["dn9:6.9.9"])
        conflict = assemble_translation_package(6, thai, disagreed)
        self.assertEqual(conflict.status, ERROR)
        self.assertIn("usable_reference_ids_disagree", _codes(conflict))
        self.assertEqual(conflict.supporting_references, ())
        self.assertNotIn("Usable English.", conflict.source_thai)

        invalid = _context(6, thai, included, ["dn9:6.1.1"])
        invalid["usable_english_reference_ids"] = "dn9:6.1.1"
        broken = assemble_translation_package(6, thai, invalid)
        self.assertEqual(broken.status, ERROR)
        self.assertIn("usable_reference_ids_invalid", _codes(broken))
        self.assertEqual(broken.supporting_references, ())

    def test_missing_source_is_not_replaced_by_context_or_neighbors(self) -> None:
        context = _context(
            15,
            "ข้อความจากบริบท",
            [_reference("dn9:7.1.1", "Reference English.")],
            ["dn9:7.1.1"],
            previous={"pdf_page": 14, "role": "context_not_source", "thai": "หน้าก่อนหน้า"},
        )
        package = assemble_translation_package(15, None, context)
        self.assertEqual(package.status, ERROR)
        self.assertIn("missing_source", _codes(package))
        self.assertEqual(package.source_thai, "")
        self.assertIsNone(package.structure)
        self.assertNotEqual(package.source_thai, context["source"]["thai"])
        self.assertNotIn("หน้าก่อนหน้า", package.source_thai)
        self.assertEqual(_ids(package), ["dn9:7.1.1"])
        self.assertEqual(package.separated_context.previous_page["thai"], "หน้าก่อนหน้า")

    def test_source_mismatch_keeps_the_extracted_page(self) -> None:
        extracted = "ข้อความที่สกัดจากหน้า"
        context = _context(16, "ข้อความคนละชุด", [], [])
        package = assemble_translation_package(16, extracted, context)
        self.assertEqual(package.source_thai, extracted)
        self.assertEqual(package.status, REVIEW_REQUIRED)
        self.assertIn("source_context_mismatch", _codes(package))
        self.assertNotIn("ข้อความคนละชุด", package.source_thai)

    def test_assembler_has_no_page_specific_reference_ids(self) -> None:
        source = (SRC_DIR / "translation_package.py").read_text(encoding="utf-8")
        for segment_id in ("dn1:1.5.1", "dn1:1.7.0.2", "dn1:1.8.1", "dn1:1.9.1"):
            self.assertNotIn(segment_id, source)
        self.assertNotIn("ollama", source.lower())
        self.assertNotIn("gemini", source.lower())
        self.assertNotIn("requests", source)

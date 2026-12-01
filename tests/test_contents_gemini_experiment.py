"""Tests for the page 67 contents experiment. The network is not used."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pymupdf  # noqa: E402

from contents_gemini_experiment import (  # noqa: E402
    ESTIMATE_LIMIT_USD,
    MODEL_ID,
    _THAI_DIGITS,
    PreparedContentsExperiment,
    evaluate_contents_response,
    execute_prepared,
    prepare_page_67,
    render_contents_experiment_pdf,
    run_contents_page,
    run_page_67,
)
from contents_glossary import DEFAULT_CONTENTS_GLOSSARY  # noqa: E402
from contents_package import ContentsEntry, ContentsLine, ContentsPackage, build_contents_package  # noqa: E402
from contents_prompt import ENTRIES_HEADING, UNRESOLVED_HEADING, build_contents_prompt  # noqa: E402
from page_context import load_context_sources  # noqa: E402
from page_layout import build_page_layout  # noqa: E402
from page_relationships import (  # noqa: E402
    CONTENTS,
    CONTENTS_TITLE_HAS_PAGE_NUMBER,
    HIGH,
    MATCHED,
    UNRESOLVED,
    LayoutRelationship,
    SourceLineRecord,
    analyze_page_relationships,
)
from page_strategy import StrategyReview, select_page_strategy  # noqa: E402
from translation_package import REVIEW_REQUIRED  # noqa: E402


PROTECTED_PATHS = (
    PROJECT_ROOT / "data" / "output" / "request_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_text_files" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
    PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _review() -> StrategyReview:
    lines = (
        SourceLineRecord("l0", "ว่าด้วยสิ่งที่เป็นไปไม่ได้", MATCHED),
        SourceLineRecord("l1", "๔๓", MATCHED),
        SourceLineRecord("l2", "[๖๓]", UNRESOLVED),
        SourceLineRecord("l3", "ลัทธิของครูปูรณะ กัสสปะ", UNRESOLVED),
    )
    link = LayoutRelationship(
        CONTENTS_TITLE_HAS_PAGE_NUMBER,
        "l0",
        ("l1",),
        ("same_row", "text_pattern"),
        HIGH,
    )
    return StrategyReview(
        strategy=CONTENTS,
        status=REVIEW_REQUIRED,
        confirmed=True,
        classification={"pdf_page": 9, "category": "synthetic"},
        source_lines=lines,
        relationships=(link,),
        unresolved_line_ids=("l2", "l3"),
        notes=(),
    )


def _response(
    title: str = "Things that are impossible",
    number: str = "๔๓",
    thai: str = "ว่าด้วยสิ่งที่เป็นไปไม่ได้",
) -> str:
    return "\n".join(
        (
            ENTRIES_HEADING,
            f"thai: {thai}",
            f"english: {title}",
            f"destination page number: {number}",
            UNRESOLVED_HEADING,
            "thai: [๖๓]",
            "english: [63]",
            "thai: ลัทธิของครูปูรณะ กัสสปะ",
            "english: The doctrine of Purana Kassapa",
        )
    )


class _FakeClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def generate(self, body: dict) -> dict:
        self.calls += 1
        self.body = body
        return self.payload


class ContentsGeminiExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protected = {path: _sha256(path) for path in PROTECTED_PATHS}

    @classmethod
    def tearDownClass(cls) -> None:
        for path, digest in cls.protected.items():
            if _sha256(path) != digest:
                raise AssertionError(f"{path} changed during contents experiment tests")

    def test_a_matching_response_keeps_numbers_and_unresolved_lines(self) -> None:
        package = build_contents_package(_review())
        report = evaluate_contents_response(package, _response(), "STOP", None)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["status"], "review_required")
        self.assertEqual(report["parsed_destination_numbers"], ["๔๓"])
        self.assertEqual(report["folio_used_as_destination"], [])
        self.assertTrue(report["unresolved_source_text_present"]["[๖๓]"])
        self.assertIn("ลัทธิ", report["translation_quality"]["terms_requiring_human_review"])
        self.assertEqual(report["translation_quality"]["judgment"], "human_review_required")
        echo = evaluate_contents_response(
            package,
            _response(title="ว่าด้วยสิ่งที่เป็นไปไม่ได้"),
            "STOP",
            None,
        )
        self.assertFalse(echo["programmatic_checks_passed"])
        self.assertEqual(echo["english_lines_that_copy_the_thai"], ["ว่าด้วยสิ่งที่เป็นไปไม่ได้"])
        self.assertEqual(report["english_numerals"][0]["rendered_as"], "63")
        self.assertEqual(report["thai_digits_omitted"], [])
        self.assertEqual(report["inconsistent_gloss_warnings"], [])

    def test_a_destination_number_shared_by_two_source_entries_is_not_a_duplicate(self) -> None:
        lines = (
            SourceLineRecord("l0", "ชื่อแรก", MATCHED),
            SourceLineRecord("l1", "๔๕", MATCHED),
            SourceLineRecord("l2", "ชื่อที่สอง", MATCHED),
            SourceLineRecord("l3", "๔๕", MATCHED),
            SourceLineRecord("l4", "[๖๓]", UNRESOLVED),
        )
        links = (
            LayoutRelationship(
                CONTENTS_TITLE_HAS_PAGE_NUMBER,
                "l0",
                ("l1",),
                ("same_row", "text_pattern"),
                HIGH,
            ),
            LayoutRelationship(
                CONTENTS_TITLE_HAS_PAGE_NUMBER,
                "l2",
                ("l3",),
                ("same_row", "text_pattern"),
                HIGH,
            ),
        )
        review = StrategyReview(
            strategy=CONTENTS,
            status=REVIEW_REQUIRED,
            confirmed=True,
            classification={"pdf_page": 9, "category": "synthetic"},
            source_lines=lines,
            relationships=links,
            unresolved_line_ids=("l4",),
            notes=(),
        )
        package = build_contents_package(review)
        response = "\n".join(
            (
                ENTRIES_HEADING,
                "thai: ชื่อแรก",
                "english: First",
                "destination page number: ๔๕",
                "thai: ชื่อที่สอง",
                "english: Second",
                "destination page number: ๔๕",
                UNRESOLVED_HEADING,
                "thai: [๖๓]",
                "english: [63]",
            )
        )
        report = evaluate_contents_response(package, response, "STOP", None)
        self.assertEqual(report["duplicate_destination_numbers"], [])
        self.assertTrue(report["destination_numbers_match"])
        self.assertTrue(report["programmatic_checks_passed"])

    def test_a_western_folio_in_english_passes_and_a_dropped_number_fails(self) -> None:
        package = build_contents_package(_review())
        kept = evaluate_contents_response(package, _response(), "STOP", None)
        self.assertTrue(kept["programmatic_checks_passed"])
        self.assertEqual(kept["folio_used_as_destination"], [])
        self.assertEqual(kept["english_numerals"][0]["rendered_as"], "63")
        self.assertEqual(kept["thai_digits_omitted"], [])
        dropped = _response().replace("english: [63]", "english: Printed folio", 1)
        report = evaluate_contents_response(package, dropped, "STOP", None)
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(report["status"], "review_required")
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["thai_digits_omitted"][0]["thai_digits"], "๖๓")
        self.assertEqual(report["english_numerals"], [])
        self.assertEqual(report["folio_used_as_destination"], [])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "folio_review.pdf"
            render_contents_experiment_pdf(package, dropped, report, path)
            saved = pymupdf.open(path)
            try:
                text = "".join(page.get_text() for page in saved)
            finally:
                saved.close()
        self.assertIn("Thai digits ๖๓ are missing from the English line.", text)
        self.assertNotIn("was not copied unchanged", text)
        self.assertNotIn("were rendered as", text)
        self.assertIn("does not certify", text)
        self.assertIn("[๖๓]", text)

    def test_a_folio_destination_and_a_promoted_heading_fail(self) -> None:
        package = build_contents_package(_review())
        swapped = _response("ลัทธิของครูปูรณะ กัสสปะ", "[๖๓]")
        report = evaluate_contents_response(package, swapped, "STOP", None)
        self.assertFalse(report["programmatic_checks_passed"])
        repeated = evaluate_contents_response(
            package,
            "\n".join(
                (
                    ENTRIES_HEADING,
                    "thai: ว่าด้วยสิ่งที่เป็นไปไม่ได้",
                    "english: ว่าด้วยสิ่งที่เป็นไปไม่ได้",
                    "destination page number: ๔๓",
                    "thai: ว่าด้วยสิ่งที่เป็นไปไม่ได้",
                    "english: ว่าด้วยสิ่งที่เป็นไปไม่ได้",
                    "destination page number: ๔๓",
                    UNRESOLVED_HEADING,
                    "[๖๓]",
                    "ลัทธิของครูปูรณะ กัสสปะ",
                )
            ),
            "STOP",
            None,
        )
        self.assertEqual(repeated["duplicate_destination_numbers"], ["๔๓"])
        self.assertFalse(repeated["programmatic_checks_passed"])
        self.assertEqual(report["folio_used_as_destination"], ["[๖๓]"])
        self.assertIn("ลัทธิของครูปูรณะ กัสสปะ", report["unresolved_headings_promoted_to_entries"])
        self.assertFalse(report["destination_numbers_match"])

    def test_western_digits_and_ordinals_pass_and_a_dropped_number_fails(self) -> None:
        lines = (
            SourceLineRecord("l0", "ผลแห่งความเป็นสมณะที่เห็นประจักษ์ได้ข้อที่ ๑", MATCHED),
            SourceLineRecord("l1", "๖๐", MATCHED),
            SourceLineRecord("l2", "๒. สามัญญผลสูตร", UNRESOLVED),
            SourceLineRecord("l3", "[๖๓]", UNRESOLVED),
        )
        link = LayoutRelationship(
            CONTENTS_TITLE_HAS_PAGE_NUMBER,
            "l0",
            ("l1",),
            ("same_row", "text_pattern"),
            HIGH,
        )
        package = build_contents_package(
            StrategyReview(
                strategy=CONTENTS,
                status=REVIEW_REQUIRED,
                confirmed=True,
                classification={"pdf_page": 9, "category": "synthetic"},
                source_lines=lines,
                relationships=(link,),
                unresolved_line_ids=("l2", "l3"),
                notes=(),
            )
        )
        converted = _digit_response(
            "The first observable fruit of Samanahood",
            "2. Samannañphala Sutta",
            "[63]",
        )
        report = evaluate_contents_response(package, converted, "STOP", None)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["destination_numbers_match"], True)
        self.assertEqual(report["source_field_mismatches"], [])
        rendered = {item["thai_digits"]: item["rendered_as"] for item in report["english_numerals"]}
        self.assertEqual(rendered, {"๑": "first", "๒": "2", "๖๓": "63"})
        words = evaluate_contents_response(
            package,
            _digit_response(
                "The fruit that can be seen directly, point 1",
                "2. Sāmaññaphala Sutta",
                "sixty-three",
            ),
            "STOP",
            None,
        )
        self.assertEqual(
            {(item["thai_digits"], item["rendered_as"]) for item in words["english_numerals"]},
            {("๑", "1"), ("๒", "2"), ("๖๓", "sixty-three")},
        )
        self.assertTrue(words["programmatic_checks_passed"])
        self.assertEqual(words["parsed_destination_numbers"], ["๖๐"])
        omitted = evaluate_contents_response(
            package,
            _digit_response(
                "The fruit that can be seen directly",
                "Sāmaññaphala Sutta",
                "[63]",
            ),
            "STOP",
            None,
        )
        self.assertEqual([item["thai_digits"] for item in omitted["thai_digits_omitted"]], ["๑", "๒"])
        self.assertEqual([item["rendered_as"] for item in omitted["english_numerals"]], ["63"])
        self.assertFalse(omitted["programmatic_checks_passed"])
        self.assertTrue(omitted["destination_numbers_match"])

    def test_similar_thai_glosses_with_different_english_warn(self) -> None:
        first = "นัตถิกวาทะ = ลัทธิที่ถือว่าไม่มีเหตุไม่มีปัจจัย"
        second = "นัตถิกวาทะ = ลัทธิที่ถือว่าไม่มีเหตุ ไม่มีปัจจัย"
        lines = (
            SourceLineRecord("l0", first, MATCHED),
            SourceLineRecord("l1", "๕๔", MATCHED),
            SourceLineRecord("l2", second, MATCHED),
            SourceLineRecord("l3", "๕๗", MATCHED),
            SourceLineRecord("l4", "คำที่ไม่มีเลข", UNRESOLVED),
        )
        links = (
            LayoutRelationship(
                CONTENTS_TITLE_HAS_PAGE_NUMBER,
                "l0",
                ("l1",),
                ("same_row", "text_pattern"),
                HIGH,
            ),
            LayoutRelationship(
                CONTENTS_TITLE_HAS_PAGE_NUMBER,
                "l2",
                ("l3",),
                ("same_row", "text_pattern"),
                HIGH,
            ),
        )
        package = build_contents_package(
            StrategyReview(
                strategy=CONTENTS,
                status=REVIEW_REQUIRED,
                confirmed=True,
                classification={"pdf_page": 9, "category": "synthetic"},
                source_lines=lines,
                relationships=links,
                unresolved_line_ids=("l4",),
                notes=(),
            )
        )
        different = _gloss_response(
            "The doctrine denying causes and conditions",
            "The doctrine that there are no causes and conditions",
        )
        report = evaluate_contents_response(package, different, "STOP", None)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(len(report["inconsistent_gloss_warnings"]), 1)
        warning = report["inconsistent_gloss_warnings"][0]
        self.assertEqual(warning["thai_lines"], [first, second])
        self.assertEqual(report["translation_quality"]["inconsistent_gloss_warnings"], report["inconsistent_gloss_warnings"])
        same = evaluate_contents_response(
            package,
            _gloss_response(
                "The doctrine that there is no cause and no condition",
                "The doctrine that there is no cause and no condition",
            ),
            "STOP",
            None,
        )
        self.assertEqual(same["inconsistent_gloss_warnings"], [])
        self.assertTrue(same["programmatic_checks_passed"])

    def test_a_corrupted_destination_number_is_unknown_not_a_duplicate(self) -> None:
        package = _one_entry("อมราวิกเขปวาทะ = ลัทธิที่หลบเลี่ยงไม่แน่นอน", "๕๙")
        corrupted = _one_entry_response(
            "อมราวิกเขปวาทะ = ลัทธิที่หลบเลี่ยงไม่แน่นอน",
            "The doctrine of evasive ambiguity",
            "๕十九章",
        )
        report = evaluate_contents_response(package, corrupted, "STOP", None)
        self.assertFalse(report["destination_numbers_match"])
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(report["unknown_destination_numbers"], ["๕十九章"])
        self.assertEqual(report["missing_destination_numbers"], ["๕๙"])
        self.assertEqual(report["duplicate_destination_numbers"], [])
        self.assertEqual(
            report["destination_number_mismatches"],
            [{"index": 1, "expected": "๕๙", "parsed": "๕十九章"}],
        )
        western = evaluate_contents_response(
            package,
            _one_entry_response(
                "อมราวิกเขปวาทะ = ลัทธิที่หลบเลี่ยงไม่แน่นอน",
                "The doctrine of evasive ambiguity",
                "59",
            ),
            "STOP",
            None,
        )
        self.assertEqual(western["unknown_destination_numbers"], ["59"])
        self.assertEqual(western["missing_destination_numbers"], ["๕๙"])
        self.assertEqual(western["duplicate_destination_numbers"], [])
        self.assertFalse(western["destination_numbers_match"])

    def test_the_saved_page_67_glossary_response_keeps_its_known_failures(self) -> None:
        page_dir = (
            PROJECT_ROOT
            / "data"
            / "output"
            / "experiments"
            / "contents_gemini_flash_lite"
            / "page_0067_glossary"
            / "page_0067"
        )
        response_path = page_dir / "gemini_response.txt"
        package_path = page_dir / "contents_package.json"
        if not response_path.is_file() or not package_path.is_file():
            self.skipTest("The third page 67 experiment is not on disk")
        before = {path: path.read_bytes() for path in page_dir.iterdir() if path.is_file()}
        package = _package_from_json(package_path)
        report = evaluate_contents_response(package, response_path.read_text(encoding="utf-8"), "STOP", None)
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertFalse(report["destination_numbers_match"])
        self.assertEqual(report["duplicate_destination_numbers"], [])
        self.assertEqual(report["unknown_destination_numbers"], ["๕十九章"])
        self.assertEqual(report["missing_destination_numbers"], ["๕๙"])
        self.assertEqual(
            report["destination_number_mismatches"],
            [{"index": 14, "expected": "๕๙", "parsed": "๕十九章"}],
        )
        rendered = {item["thai_digits"]: item["rendered_as"] for item in report["english_numerals"]}
        self.assertEqual(rendered, {"๑": "first", "๒": "second"})
        self.assertEqual(len(report["inconsistent_gloss_warnings"]), 1)
        akiriya = "Akiriyavada = The doctrine that action produces no result"
        response_text = response_path.read_text(encoding="utf-8")
        self.assertIn(akiriya, response_text)
        self.assertNotIn(akiriya, [item["english"] for item in report["english_numerals"]])
        unverified = [item for item in report["semantically_unverified_entries"] if "อกิริยวาทะ" in item["thai"]]
        self.assertEqual(len(unverified), 1)
        self.assertEqual(set(unverified[0]), {"thai", "english", "reason"})
        self.assertIn("ทำแล้วไม่เป็นอันทำ", unverified[0]["thai"])
        self.assertIn("action produces no result", unverified[0]["english"])
        self.assertEqual(unverified[0]["reason"], "No trusted reference certifies this English.")
        self.assertNotIn("อกิริยวาทะ", {thai for thai, _english in DEFAULT_CONTENTS_GLOSSARY})
        self.assertFalse(any(item["thai"] == "อกิริยวาทะ" for item in report["glossary_term_provenance"]))
        self.assertIn("the self is annihilated", response_text.lower())
        for phrase in (
            "the round of rebirth",
            "the ascetic life",
            "self",
            "the shorter section on virtue",
            "the intermediate section on virtue",
        ):
            self.assertIn(phrase.lower(), response_text.lower())
            provenance = [item for item in report["glossary_term_provenance"] if item["approved_english"] == phrase]
            self.assertEqual(len(provenance), 1)
            self.assertTrue(provenance[0]["approved_english_in_response"])
            self.assertFalse(provenance[0]["certifies_sentence_meaning"])
            self.assertEqual(provenance[0]["provenance"], "contents_glossary")
        after = {path: path.read_bytes() for path in page_dir.iterdir() if path.is_file()}
        self.assertEqual(before, after)

    def test_the_saved_revised_prompt_response_stays_unapproved(self) -> None:
        # Destinations in this saved run match, including ๕๙. Digits were still converted, and อกิริยวาทะ stays unverified.
        page_dir = (
            PROJECT_ROOT
            / "data"
            / "output"
            / "experiments"
            / "contents_gemini_flash_lite"
            / "page_0067_revised_prompt"
            / "page_0067"
        )
        response_path = page_dir / "gemini_response.txt"
        package_path = page_dir / "contents_package.json"
        if not response_path.is_file() or not package_path.is_file():
            self.skipTest("The revised page 67 experiment is not on disk")
        before = {path: path.read_bytes() for path in page_dir.iterdir() if path.is_file()}
        package = _package_from_json(package_path)
        response_text = response_path.read_text(encoding="utf-8")
        report = evaluate_contents_response(package, response_text, "STOP", None)
        self.assertEqual(report["status"], "review_required")
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertTrue(report["destination_numbers_match"])
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["source_field_mismatches"], [])
        rendered = {(item["thai_digits"], item["rendered_as"]) for item in report["english_numerals"]}
        self.assertIn(("๑", "first"), rendered)
        self.assertIn(("๒", "second"), rendered)
        self.assertIn(("๒", "2"), rendered)
        self.assertIn(("๖๓", "63"), rendered)
        self.assertEqual(len(report["inconsistent_gloss_warnings"]), 1)
        self.assertEqual(report["inconsistent_gloss_warnings"][0]["thai_lines"][0].split("=", 1)[0].strip(), "นัตถิกวาทะ")
        unverified = [item for item in report["semantically_unverified_entries"] if "อกิริยวาทะ" in item["thai"]]
        self.assertEqual(set(unverified[0]), {"thai", "english", "reason"})
        self.assertIn("ทำแล้วไม่เป็นอันทำ", unverified[0]["thai"])
        self.assertEqual(unverified[0]["english"], "Akiriyavada = The doctrine that action produces no result")
        self.assertEqual(unverified[0]["reason"], "No trusted reference certifies this English.")
        self.assertNotIn("the round of rebirth", response_text.lower())
        rebirth = [item for item in report["glossary_term_provenance"] if item["thai"] == "วัฏฏะ"]
        self.assertEqual(len(rebirth), 1)
        self.assertFalse(rebirth[0]["approved_english_in_response"])
        self.assertFalse(rebirth[0]["certifies_sentence_meaning"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page_0067_revised_review.pdf"
            render_contents_experiment_pdf(package, response_text, report, path)
            saved = pymupdf.open(path)
            try:
                text = "".join(page.get_text() for page in saved)
            finally:
                saved.close()
        self.assertIn("Akiriyavada = The doctrine that action produces no result", text)
        self.assertIn("No trusted reference certifies this English.", text)
        self.assertIn("Structural validation: no structural error was detected.", text)
        self.assertNotIn("were rendered as", text)
        self.assertIn("absent from the response", text)
        self.assertIn("does not certify", text)
        after = {path: path.read_bytes() for path in page_dir.iterdir() if path.is_file()}
        self.assertEqual(before, after)

    def test_the_saved_first_page_67_reply_does_not_match_the_current_shape(self) -> None:
        # The stored evaluation_report.json came from an older parser. This re-reads the reply and leaves that file as it is.
        page_dir = _saved_contents_dir("page_0067")
        response_path = page_dir / "gemini_response.txt"
        package_path = page_dir / "contents_package.json"
        if not response_path.is_file() or not package_path.is_file():
            self.skipTest("The first page 67 experiment is not on disk")
        before = _snapshot(page_dir)
        response_text = response_path.read_text(encoding="utf-8")
        report = evaluate_contents_response(_package_from_json(package_path), response_text, "STOP", None)
        self.assertIn("title:", response_text)
        self.assertNotIn("\nenglish:", response_text)
        self.assertFalse(report["followed_requested_format"])
        self.assertFalse(report["response_repaired"])
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["status"], "review_required")
        self.assertEqual(report["parsed_entry_count"], 0)
        unverified = [item for item in report["semantically_unverified_entries"] if "อกิริยวาทะ" in item["thai"]]
        self.assertEqual(len(unverified), 1)
        self.assertEqual(unverified[0]["english"], "")
        self.assertIn("ทำแล้วไม่เป็นอันทำ", unverified[0]["thai"])
        self.assertEqual(unverified[0]["reason"], "No trusted reference certifies this English.")
        self.assertEqual(set(unverified[0]), {"thai", "english", "reason"})
        self.assertEqual(before, _snapshot(page_dir))

    def test_saved_page_65_and_page_67_replies_keep_structure_with_english_numerals(self) -> None:
        # Western digits and ordinals in the English line are accepted. Destinations stay exact.
        page_65 = _saved_contents_dir("page_0065")
        if not page_65.is_dir():
            self.skipTest("The page 65 contents experiment is not on disk")
        before = _snapshot(page_65)
        report = _evaluate_saved(page_65)
        response_text = (page_65 / "gemini_response.txt").read_text(encoding="utf-8")
        self.assertIn("The 62 Views", response_text)
        self.assertIn("The 4 Eternalist Theories", response_text)
        self.assertTrue(report["destination_numbers_match"])
        self.assertEqual(report["source_field_mismatches"], [])
        self.assertEqual(report["thai_digits_omitted"], [])
        self.assertEqual(report["untranslated_thai"], [])
        self.assertIn("๑. Brahmajala Sutta", report["thai_digits_retained"])
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["status"], "review_required")
        self.assertFalse(report["certifies_semantic_accuracy"])
        rendered = {(item["thai_digits"], item["rendered_as"]) for item in report["english_numerals"]}
        self.assertTrue(
            {("๖๒", "62"), ("๑๘", "18"), ("๑", "first"), ("๒", "second"), ("๓", "third"), ("๔", "fourth"), ("๔", "4")}
            <= rendered
        )
        saved_prompt = (page_65 / "contents_user_prompt.txt").read_text(encoding="utf-8")
        self.assertIn("english: Example\n", saved_prompt)
        self.assertNotIn("english: Example ๒", saved_prompt)
        self.assertIn("in its own words", saved_prompt)
        causes = [item for item in report["semantically_unverified_entries"] if item["thai"].startswith("มูลเหตุที่")]
        self.assertEqual(
            [item["english"] for item in causes],
            [
                "First Root Cause",
                "Second Root Cause",
                "Third Root Cause",
                "Fourth Root Cause",
                "First Root Cause",
                "Second Root Cause",
                "Third Root Cause",
                "Fourth Root Cause",
            ],
        )
        for item in causes:
            self.assertEqual(set(item), {"thai", "english", "reason"})
            self.assertEqual(item["reason"], "No trusted reference certifies this English.")
        self.assertNotIn("มูลเหตุ", {thai for thai, _english in DEFAULT_CONTENTS_GLOSSARY})
        self.assertEqual(report["thai_digits_omitted"], [])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page_0065_saved_review.pdf"
            render_contents_experiment_pdf(
                _package_from_json(page_65 / "contents_package.json"),
                (page_65 / "gemini_response.txt").read_text(encoding="utf-8"),
                report,
                path,
            )
            saved = pymupdf.open(path)
            try:
                text = "".join(page.get_text() for page in saved)
            finally:
                saved.close()
        self.assertIn("The 62 Views", text)
        self.assertIn("The 4 Eternalist Theories", text)
        self.assertIn("Structural validation: no structural error was detected.", text)
        self.assertNotIn("were rendered as", text)
        self.assertIn("First Root Cause", text)
        self.assertIn("No trusted reference certifies this English.", text)
        self.assertIn("does not certify", text)
        self.assertEqual(before, _snapshot(page_65))

        glossary = _evaluate_saved(_saved_contents_dir("page_0067_glossary", "page_0067"))
        glossary_digits = {(item["thai_digits"], item["rendered_as"]) for item in glossary["english_numerals"]}
        self.assertTrue({("๑", "first"), ("๒", "second")} <= glossary_digits)
        self.assertFalse(glossary["programmatic_checks_passed"])
        self.assertFalse(glossary["destination_numbers_match"])

        revised = _evaluate_saved(_saved_contents_dir("page_0067_revised_prompt", "page_0067"))
        revised_digits = {(item["thai_digits"], item["rendered_as"]) for item in revised["english_numerals"]}
        self.assertTrue({("๑", "first"), ("๒", "second"), ("๒", "2"), ("๖๓", "63")} <= revised_digits)
        self.assertTrue(revised["programmatic_checks_passed"])
        self.assertTrue(revised["destination_numbers_match"])
        self.assertFalse(revised["certifies_semantic_accuracy"])

    def test_an_unparsed_response_is_not_repaired(self) -> None:
        package = build_contents_package(_review())
        report = evaluate_contents_response(package, "Just some English.", "STOP", None)
        self.assertFalse(report["followed_requested_format"])
        self.assertFalse(report["response_repaired"])
        self.assertEqual(report["parsed_entry_count"], 0)
        self.assertFalse(report["programmatic_checks_passed"])

    def test_prepare_does_not_call_gemini_and_a_fake_call_is_once(self) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        if not extracted.is_file():
            self.skipTest("Extracted pages are not available")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = prepare_page_67(experiment_root=root)
            self.assertEqual(prepared.estimate["approximate"], True)
            self.assertLessEqual(prepared.estimate["estimated_total_usd"], ESTIMATE_LIMIT_USD)
            self.assertEqual(prepared.request_body["generationConfig"]["thinkingConfig"]["thinkingLevel"], "minimal")
            self.assertIn("ว่าด้วยสิ่งที่เป็นไปไม่ได้", (prepared.page_dir / "contents_user_prompt.txt").read_text(encoding="utf-8"))
            self.assertFalse((prepared.page_dir / "gemini_response.txt").exists())
            client = _FakeClient(
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {"parts": [{"text": _live_shaped_response(prepared.package)}]},
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 100,
                        "candidatesTokenCount": 80,
                        "thoughtsTokenCount": 0,
                    },
                }
            )
            result = execute_prepared(prepared, send=True, client=client)
            self.assertEqual(client.calls, 1)
            self.assertEqual(client.body["systemInstruction"]["parts"][0]["text"], prepared.prompt.system_prompt)
            self.assertTrue(result.called_model)
            self.assertIsNotNone(result.pdf_path)
            saved = pymupdf.open(result.pdf_path)
            try:
                self.assertGreaterEqual(saved.page_count, 1)
                extracted_text = "".join(page.get_text() for page in saved)
            finally:
                saved.close()
            self.assertIn("EXPERIMENTAL TRANSLATION", extracted_text)
            self.assertIn("ว่าด้วยสิ่งที่เป็นไปไม่ได้", extracted_text)
            self.assertIn("[๖๓]", extracted_text)
            metadata = (prepared.page_dir / "experiment_metadata.json").read_text(encoding="utf-8")
            self.assertIn(MODEL_ID, metadata)
            self.assertNotIn("GEMINI_API_KEY", metadata)

    def test_send_false_and_a_high_estimate_do_not_call_the_client(self) -> None:
        package = build_contents_package(_review())
        prompt = build_contents_prompt(package)
        with TemporaryDirectory() as tmp:
            page_dir = Path(tmp) / "page_0067"
            page_dir.mkdir()
            prepared = PreparedContentsExperiment(
                page_dir,
                package,
                prompt,
                {"estimated_total_usd": ESTIMATE_LIMIT_USD + 1, "approximate": True},
                {"generationConfig": {"maxOutputTokens": 4096}},
            )
            client = _FakeClient({})
            held = execute_prepared(prepared, send=False, client=client)
            self.assertEqual(held.status, "not_sent")
            self.assertEqual(client.calls, 0)
            blocked = execute_prepared(prepared, send=True, client=client)
            self.assertEqual(blocked.status, "estimate_above_limit")
            self.assertFalse(blocked.called_model)
            self.assertEqual(client.calls, 0)

    def test_the_experimental_pdf_keeps_thai_when_english_cannot_be_aligned(self) -> None:
        package = build_contents_package(_review())
        evaluation = evaluate_contents_response(package, "No headings here.", "STOP", None)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page_0067_translation.pdf"
            render_contents_experiment_pdf(package, "No headings here.", evaluation, path)
            saved = pymupdf.open(path)
            try:
                self.assertGreaterEqual(saved.page_count, 1)
                text = "".join(page.get_text() for page in saved)
            finally:
                saved.close()
        self.assertIn("ว่าด้วยสิ่งที่เป็นไปไม่ได้", text)
        self.assertIn("๔๓", text)
        self.assertIn("Not aligned", text)
        self.assertIn("ลัทธิของครูปูรณะ กัสสปะ", text)

    def test_a_transliteration_is_not_rejected_as_a_thai_copy(self) -> None:
        # A proper name is not a verbatim copy of the Thai source, and it needs no Latin-word quota.
        package = build_contents_package(_review())
        report = evaluate_contents_response(package, _response(title="Kassapa"), "STOP", None)
        self.assertEqual(report["english_lines_that_copy_the_thai"], [])
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["status"], "review_required")
        self.assertFalse(report["certifies_semantic_accuracy"])

    def test_replacing_the_thai_field_with_an_english_number_word_fails(self) -> None:
        # The source field must stay ข้อที่ ๑. "first" is not a corrupted destination when the destination is unchanged.
        package = _one_entry("ข้อที่ ๑", "๖๐")
        report = evaluate_contents_response(
            package,
            _one_entry_response("first", "first", "๖๐"),
            "STOP",
            None,
        )
        self.assertEqual(report["status"], "review_required")
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(report["source_field_mismatches"], [{"index": 1, "expected": "ข้อที่ ๑", "parsed": "first"}])
        self.assertEqual(report["destination_number_mismatches"], [])
        self.assertTrue(report["destination_numbers_match"])
        self.assertEqual(report["missing_destination_numbers"], [])
        self.assertEqual(report["unknown_destination_numbers"], [])
        self.assertIn("first", [item["thai"] for item in report["invented_entries"]])
        self.assertEqual(report["english_numerals"][0]["rendered_as"], "first")

    def test_a_bracketed_destination_converted_to_western_digits_fails(self) -> None:
        # [๖๓] as a real destination must stay [๖๓]. [63] is a different string.
        package = _one_entry("คำนำ", "[๖๓]")
        report = evaluate_contents_response(
            package,
            _one_entry_response("คำนำ", "Preface", "[63]"),
            "STOP",
            None,
        )
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(
            report["destination_number_mismatches"],
            [{"index": 1, "expected": "[๖๓]", "parsed": "[63]"}],
        )
        self.assertEqual(report["folio_used_as_destination"], [])
        self.assertEqual(report["source_field_mismatches"], [])

    def test_missing_invented_reordered_and_cross_paired_entries_fail(self) -> None:
        lines = (
            SourceLineRecord("l0", "ชื่อแรก", MATCHED),
            SourceLineRecord("l1", "๔๓", MATCHED),
            SourceLineRecord("l2", "ชื่อที่สอง", MATCHED),
            SourceLineRecord("l3", "๔๔", MATCHED),
            SourceLineRecord("l4", "คำที่ไม่มีเลข", UNRESOLVED),
        )
        links = (
            LayoutRelationship(CONTENTS_TITLE_HAS_PAGE_NUMBER, "l0", ("l1",), ("same_row", "text_pattern"), HIGH),
            LayoutRelationship(CONTENTS_TITLE_HAS_PAGE_NUMBER, "l2", ("l3",), ("same_row", "text_pattern"), HIGH),
        )
        package = build_contents_package(
            StrategyReview(
                strategy=CONTENTS,
                status=REVIEW_REQUIRED,
                confirmed=True,
                classification={"pdf_page": 9, "category": "synthetic"},
                source_lines=lines,
                relationships=links,
                unresolved_line_ids=("l4",),
                notes=(),
            )
        )
        missing = evaluate_contents_response(package, _pair_response(("ชื่อแรก", "๔๓")), "STOP", None)
        self.assertFalse(missing["programmatic_checks_passed"])
        self.assertEqual(missing["missing_destination_numbers"], ["๔๔"])
        self.assertEqual(missing["status"], "review_required")

        invented = evaluate_contents_response(
            package,
            _pair_response(("ชื่อแรก", "๔๓"), ("ชื่อที่สอง", "๔๔"), ("ชื่อที่ไม่มีในต้นฉบับ", "๙๙")),
            "STOP",
            None,
        )
        self.assertFalse(invented["programmatic_checks_passed"])
        self.assertEqual(invented["invented_entries"][0]["thai"], "ชื่อที่ไม่มีในต้นฉบับ")
        self.assertIn("๙๙", invented["unknown_destination_numbers"])

        reordered = evaluate_contents_response(
            package,
            _pair_response(("ชื่อที่สอง", "๔๔"), ("ชื่อแรก", "๔๓")),
            "STOP",
            None,
        )
        self.assertFalse(reordered["programmatic_checks_passed"])
        self.assertEqual(reordered["source_field_mismatches"][0]["parsed"], "ชื่อที่สอง")
        self.assertFalse(reordered["destination_numbers_match"])

        # Titles swapped, destination numbers left in source order: the numbers still match and the titles do not.
        crossed = evaluate_contents_response(
            package,
            _pair_response(("ชื่อที่สอง", "๔๓"), ("ชื่อแรก", "๔๔")),
            "STOP",
            None,
        )
        self.assertTrue(crossed["destination_numbers_match"])
        self.assertEqual(
            crossed["source_field_mismatches"],
            [
                {"index": 1, "expected": "ชื่อแรก", "parsed": "ชื่อที่สอง"},
                {"index": 2, "expected": "ชื่อที่สอง", "parsed": "ชื่อแรก"},
            ],
        )
        self.assertFalse(crossed["programmatic_checks_passed"])
        self.assertFalse(crossed["certifies_semantic_accuracy"])

    def test_a_full_line_glossary_can_resolve_a_gloss_warning_without_equating_the_thai(self) -> None:
        # Spacing differences keep the two Thai lines distinct. Only an exact glossary line suppresses the warning.
        first = "นัตถิกวาทะ = ลัทธิที่ถือว่าไม่มีเหตุไม่มีปัจจัย"
        second = "นัตถิกวาทะ = ลัทธิที่ถือว่าไม่มีเหตุ ไม่มีปัจจัย"
        lines = (
            SourceLineRecord("l0", first, MATCHED),
            SourceLineRecord("l1", "๕๔", MATCHED),
            SourceLineRecord("l2", second, MATCHED),
            SourceLineRecord("l3", "๕๗", MATCHED),
            SourceLineRecord("l4", "คำที่ไม่มีเลข", UNRESOLVED),
        )
        links = (
            LayoutRelationship(CONTENTS_TITLE_HAS_PAGE_NUMBER, "l0", ("l1",), ("same_row", "text_pattern"), HIGH),
            LayoutRelationship(CONTENTS_TITLE_HAS_PAGE_NUMBER, "l2", ("l3",), ("same_row", "text_pattern"), HIGH),
        )
        package = build_contents_package(
            StrategyReview(
                strategy=CONTENTS,
                status=REVIEW_REQUIRED,
                confirmed=True,
                classification={"pdf_page": 9, "category": "synthetic"},
                source_lines=lines,
                relationships=links,
                unresolved_line_ids=("l4",),
                notes=(),
            )
        )
        different = _gloss_response(
            "The doctrine denying causes and conditions",
            "The doctrine that there are no causes and conditions",
        )
        unresolved = evaluate_contents_response(package, different, "STOP", None, glossary=())
        self.assertEqual(len(unresolved["inconsistent_gloss_warnings"]), 1)
        self.assertEqual(unresolved["inconsistent_gloss_warnings"][0]["thai_lines"], [first, second])
        english_one = "Natthikavada = The doctrine denying causes and conditions"
        english_two = "Natthikavada = The doctrine that there are no causes and conditions"
        resolved = evaluate_contents_response(
            package,
            different,
            "STOP",
            None,
            glossary=((first, english_one), (second, english_two)),
        )
        self.assertEqual(resolved["inconsistent_gloss_warnings"], [])
        self.assertTrue(resolved["programmatic_checks_passed"])
        self.assertFalse(resolved["certifies_semantic_accuracy"])

    def test_a_destination_error_is_visible_in_the_review_pdf(self) -> None:
        package = _one_entry("อมราวิกเขปวาทะ = ลัทธิที่หลบเลี่ยงไม่แน่นอน", "๕๙")
        response = _one_entry_response(
            "อมราวิกเขปวาทะ = ลัทธิที่หลบเลี่ยงไม่แน่นอน",
            "The doctrine of evasive ambiguity",
            "59",
        )
        evaluation = evaluate_contents_response(package, response, "STOP", None)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "contents_review.pdf"
            render_contents_experiment_pdf(package, response, evaluation, path)
            saved = pymupdf.open(path)
            try:
                text = "".join(page.get_text() for page in saved)
            finally:
                saved.close()
        self.assertIn("Destination error", text)
        self.assertIn("59", text)
        self.assertIn("๕๙", text)
        self.assertIn("does not certify", text)
        self.assertIn("คำที่ไม่มีเลข", text)
        self.assertNotIn("Alignment: the destination matches this source entry.", text)

    def test_page_65_prepare_does_not_call_gemini(self) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        if not extracted.is_file():
            self.skipTest("Extracted pages are not available")
        with TemporaryDirectory() as tmp:
            result = run_contents_page(65, send=False, experiment_root=Path(tmp))
            self.assertEqual(result.status, "not_sent")
            self.assertFalse(result.called_model)
            prompt = (result.page_dir / "contents_user_prompt.txt").read_text(encoding="utf-8")
            self.assertIn("คำปรารภ", prompt)
            self.assertIn("destination page number: [๑]", prompt)
            metadata = json.loads((result.page_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["pdf_page"], 65)
            self.assertFalse((result.page_dir / "gemini_response.txt").exists())

    def test_run_page_67_without_send_makes_no_request(self) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        if not extracted.is_file():
            self.skipTest("Extracted pages are not available")
        with TemporaryDirectory() as tmp:
            result = run_page_67(send=False, experiment_root=Path(tmp))
        self.assertEqual(result.status, "not_sent")
        self.assertFalse(result.called_model)


class ContentsPage65ValidationTests(unittest.TestCase):
    """Validator and review PDF checks against PDF page 65's extracted structure.

    The English in these responses is a synthetic fixture. It does not show
    that a model translated page 65.
    """

    @classmethod
    def setUpClass(cls) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        if not extracted.is_file():
            raise unittest.SkipTest("Extracted pages are not available")
        sources = load_context_sources()
        layout = build_page_layout(65)
        relationships = analyze_page_relationships(layout)
        review = select_page_strategy(
            65,
            sources.extracted_by_page[65],
            None,
            sources.classification_by_page[65],
            relationships,
        )
        cls.package = build_contents_package(review)

    def test_a_synthetic_reply_keeps_shared_and_bracketed_destinations(self) -> None:
        report = evaluate_contents_response(self.package, _synthetic_contents_response(self.package), "STOP", None)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["status"], "review_required")
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["folio_used_as_destination"], [])
        self.assertEqual(report["duplicate_destination_numbers"], [])
        self.assertEqual(report["source_field_mismatches"], [])
        self.assertEqual(report["parsed_destination_numbers"].count("๑๑"), 4)
        self.assertEqual(report["parsed_destination_numbers"][:3], ["[๑]", "[๗]", "[๕๕]"])
        self.assertTrue(report["unresolved_source_text_present"]["สารบัญ"])
        self.assertTrue(report["unresolved_source_text_present"]["๑. พรหมชาลสูตร"])
        self.assertEqual(report["parsed_entry_count"], 22)

    def test_page_65_rejects_a_missing_entry_an_invented_entry_and_a_reorder(self) -> None:
        package = self.package
        complete = _synthetic_rows(package)
        missing = evaluate_contents_response(package, _rows_to_response(package, complete[:-1]), "STOP", None)
        self.assertFalse(missing["programmatic_checks_passed"])
        self.assertEqual(missing["missing_destination_numbers"], [package.entries[-1].number_text.strip()])
        self.assertEqual(missing["status"], "review_required")

        extra = complete + [("ชื่อที่ไม่มีในหน้า ๖๕", "English gloss", "๙๙๙")]
        invented = evaluate_contents_response(package, _rows_to_response(package, extra), "STOP", None)
        self.assertFalse(invented["programmatic_checks_passed"])
        self.assertEqual(invented["invented_entries"][-1]["thai"], "ชื่อที่ไม่มีในหน้า ๖๕")

        swapped = [complete[1], complete[0], *complete[2:]]
        reordered = evaluate_contents_response(package, _rows_to_response(package, swapped), "STOP", None)
        self.assertFalse(reordered["programmatic_checks_passed"])
        self.assertEqual(reordered["source_field_mismatches"][0]["expected"], package.entries[0].title_text.strip())
        self.assertEqual(reordered["source_field_mismatches"][0]["parsed"], package.entries[1].title_text.strip())
        self.assertFalse(reordered["destination_numbers_match"])

    def test_a_title_digit_is_not_accepted_as_that_entries_destination(self) -> None:
        package = self.package
        rows = _synthetic_rows(package)
        views = next(index for index, entry in enumerate(package.entries) if entry.title_text.strip() == "ทิฏฐิ ๖๒")
        thai, english, number = rows[views]
        self.assertEqual(number, "๑๑")
        self.assertIn("62", english)
        rows[views] = (thai, "The 62 Views", "๖๒")
        report = evaluate_contents_response(package, _rows_to_response(package, rows), "STOP", None)
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(
            report["destination_number_mismatches"][0],
            {"index": views + 1, "expected": "๑๑", "parsed": "๖๒"},
        )
        self.assertEqual(report["source_field_mismatches"], [])

    def test_a_western_bracket_and_a_stolen_destination_fail_on_page_65(self) -> None:
        package = self.package
        rows = _synthetic_rows(package)
        rows[0] = (rows[0][0], "English gloss", "[1]")
        western = evaluate_contents_response(package, _rows_to_response(package, rows), "STOP", None)
        self.assertEqual(western["destination_number_mismatches"][0]["expected"], "[๑]")
        self.assertEqual(western["destination_number_mismatches"][0]["parsed"], "[1]")
        self.assertEqual(western["folio_used_as_destination"], [])
        self.assertFalse(western["programmatic_checks_passed"])

        rows = _synthetic_rows(package)
        rows[0] = (rows[0][0], "English gloss", rows[1][2])
        stolen = evaluate_contents_response(package, _rows_to_response(package, rows), "STOP", None)
        self.assertFalse(stolen["programmatic_checks_passed"])
        self.assertEqual(stolen["destination_number_mismatches"][0]["expected"], "[๑]")
        self.assertEqual(stolen["destination_number_mismatches"][0]["parsed"], "[๗]")
        self.assertGreater(stolen["duplicate_destination_numbers"].count("[๗]"), 0)

    def test_the_page_65_review_pdf_shows_unresolved_lines_and_a_destination_error(self) -> None:
        package = self.package
        rows = _synthetic_rows(package)
        rows[0] = (rows[0][0], "Preface", "[1]")
        response = _rows_to_response(package, rows)
        evaluation = evaluate_contents_response(package, response, "STOP", None)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page_0065_review.pdf"
            render_contents_experiment_pdf(package, response, evaluation, path)
            saved = pymupdf.open(path)
            try:
                self.assertGreaterEqual(saved.page_count, 1)
                text = "".join(page.get_text() for page in saved)
            finally:
                saved.close()
        self.assertIn("สารบัญ", text)
        self.assertIn("๑. พรหมชาลสูตร", text)
        self.assertIn("Destination error", text)
        self.assertIn("[1]", text)
        self.assertIn("[๑]", text)
        self.assertIn("does not certify", text)
        self.assertIn("review_required", text)


def _one_entry(title: str, number: str) -> ContentsPackage:
    lines = (
        SourceLineRecord("l0", title, MATCHED),
        SourceLineRecord("l1", number, MATCHED),
        SourceLineRecord("l2", "คำที่ไม่มีเลข", UNRESOLVED),
    )
    link = LayoutRelationship(
        CONTENTS_TITLE_HAS_PAGE_NUMBER,
        "l0",
        ("l1",),
        ("same_row", "text_pattern"),
        HIGH,
    )
    return build_contents_package(
        StrategyReview(
            strategy=CONTENTS,
            status=REVIEW_REQUIRED,
            confirmed=True,
            classification={"pdf_page": 9, "category": "synthetic"},
            source_lines=lines,
            relationships=(link,),
            unresolved_line_ids=("l2",),
            notes=(),
        )
    )


def _one_entry_response(thai: str, english: str, number: str) -> str:
    return "\n".join(
        (
            ENTRIES_HEADING,
            f"thai: {thai}",
            f"english: {english}",
            f"destination page number: {number}",
            UNRESOLVED_HEADING,
            "thai: คำที่ไม่มีเลข",
            "english: A line with no number",
        )
    )


def _saved_contents_dir(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath("data", "output", "experiments", "contents_gemini_flash_lite", *parts)


def _snapshot(page_dir: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in page_dir.iterdir() if path.is_file()}


def _evaluate_saved(page_dir: Path) -> dict:
    response_path = page_dir / "gemini_response.txt"
    package_path = page_dir / "contents_package.json"
    if not response_path.is_file() or not package_path.is_file():
        raise AssertionError(f"Saved contents experiment is missing in {page_dir}")
    package = _package_from_json(package_path)
    return evaluate_contents_response(package, response_path.read_text(encoding="utf-8"), "STOP", None)


def _package_from_json(path: Path) -> ContentsPackage:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ContentsPackage(
        status=raw["status"],
        entries=tuple(
            ContentsEntry(**{**entry, "evidence": tuple(entry["evidence"])})
            for entry in raw["entries"]
        ),
        unresolved_lines=tuple(ContentsLine(**line) for line in raw["unresolved_lines"]),
        source_line_ids=tuple(raw["source_line_ids"]),
        certifies_semantic_accuracy=raw["certifies_semantic_accuracy"],
    )


def _digit_response(title: str, sutta: str, folio: str) -> str:
    return "\n".join(
        (
            ENTRIES_HEADING,
            "thai: ผลแห่งความเป็นสมณะที่เห็นประจักษ์ได้ข้อที่ ๑",
            f"english: {title}",
            "destination page number: ๖๐",
            UNRESOLVED_HEADING,
            "thai: ๒. สามัญญผลสูตร",
            f"english: {sutta}",
            "thai: [๖๓]",
            f"english: {folio}",
        )
    )


def _gloss_response(first: str, second: str) -> str:
    return "\n".join(
        (
            ENTRIES_HEADING,
            "thai: นัตถิกวาทะ = ลัทธิที่ถือว่าไม่มีเหตุไม่มีปัจจัย",
            f"english: Natthikavada = {first}",
            "destination page number: ๕๔",
            "thai: นัตถิกวาทะ = ลัทธิที่ถือว่าไม่มีเหตุ ไม่มีปัจจัย",
            f"english: Natthikavada = {second}",
            "destination page number: ๕๗",
            UNRESOLVED_HEADING,
            "thai: คำที่ไม่มีเลข",
            "english: A line with no number",
        )
    )


def _pair_response(*pairs: tuple[str, str]) -> str:
    lines = [ENTRIES_HEADING]
    for thai, number in pairs:
        lines.extend((f"thai: {thai}", "english: English gloss", f"destination page number: {number}"))
    lines.extend((UNRESOLVED_HEADING, "thai: คำที่ไม่มีเลข", "english: A line with no number"))
    return "\n".join(lines)


_WESTERN_FROM_THAI = str.maketrans(_THAI_DIGITS, "0123456789")


def _synthetic_english(thai: str) -> str:
    """Fixture English with Western digits. Not a model translation."""
    stripped = thai.strip()
    if re.fullmatch(rf"\[[{_THAI_DIGITS}]+\]", stripped):
        return "[" + stripped[1:-1].translate(_WESTERN_FROM_THAI) + "]"
    if re.fullmatch(rf"[{_THAI_DIGITS}]+", stripped):
        return stripped.translate(_WESTERN_FROM_THAI)
    runs = re.findall(rf"[{_THAI_DIGITS}]+", stripped)
    if not runs:
        return "English gloss"
    western = " ".join(run.translate(_WESTERN_FROM_THAI) for run in runs)
    return "English gloss " + western


def _synthetic_rows(package) -> list[tuple[str, str, str]]:
    """Synthetic English beside the real source strings. Not a model translation."""
    return [
        (entry.title_text.strip(), _synthetic_english(entry.title_text), entry.number_text.strip())
        for entry in package.entries
    ]


def _rows_to_response(package, rows: list[tuple[str, str, str]]) -> str:
    lines = [ENTRIES_HEADING]
    for thai, english, number in rows:
        lines.extend((f"thai: {thai}", f"english: {english}", f"destination page number: {number}"))
    lines.append(UNRESOLVED_HEADING)
    for line in package.unresolved_lines:
        lines.extend((f"thai: {line.text.strip()}", f"english: {_synthetic_english(line.text)}"))
    return "\n".join(lines)


def _synthetic_contents_response(package) -> str:
    return _rows_to_response(package, _synthetic_rows(package))


def _live_shaped_response(package) -> str:
    lines = [ENTRIES_HEADING]
    for entry in package.entries:
        lines.append(f"thai: {entry.title_text.strip()}")
        lines.append(f"english: {_synthetic_english(entry.title_text)}")
        lines.append(f"destination page number: {entry.number_text.strip()}")
    lines.append(UNRESOLVED_HEADING)
    for line in package.unresolved_lines:
        lines.append(f"thai: {line.text.strip()}")
        lines.append(f"english: {_synthetic_english(line.text)}")
    return "\n".join(lines)


if __name__ == "__main__":
    unittest.main()

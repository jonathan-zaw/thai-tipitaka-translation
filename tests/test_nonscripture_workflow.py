"""Tests for non-scripture review packages, exact references, and the batch gate.

No model and no network are used. Protected artifacts are only hashed.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_context import load_context_sources  # noqa: E402
from page_layout import build_page_layout  # noqa: E402
from collection_batch import (  # noqa: E402
    PROTECTED_PATHS,
    VOLUME_9_PDF_NAME,
    assert_output_allowed,
    inventory_pdfs,
    main as batch_main,
    plan_from_classification,
    run_plan,
    validate_reply,
    write_review_page,
)
from contents_glossary import DEFAULT_CONTENTS_GLOSSARY  # noqa: E402
from contents_package import build_contents_package  # noqa: E402
from nonscripture_package import REVIEW_PHRASES, NonScripturePackage, build_nonscripture_package  # noqa: E402
from nonscripture_prompt import build_nonscripture_prompt  # noqa: E402
from nonscripture_repair import (  # noqa: E402
    repair_misencoded_digit,
    repair_nonscripture_reply,
    repair_package_glyphs,
)
from nonscripture_review import evaluate_nonscripture_response  # noqa: E402
from page_classifier import CANONICAL  # noqa: E402
from page_relationships import (  # noqa: E402
    ABBREVIATION_HAS_DESCRIPTION,
    ABBREVIATIONS,
    COMMITTEE,
    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
    CONTENTS,
    CONTENTS_TITLE_HAS_PAGE_NUMBER,
    HIGH,
    INDEX,
    INDEX_TERM_HAS_LOCATORS,
    INLINE_LOCATOR,
    MATCHED,
    UNRECOGNIZED,
    UNRESOLVED,
    LayoutRelationship,
    SourceLineRecord,
    analyze_page_relationships,
)
from page_strategy import (  # noqa: E402
    BLANK_STRATEGY,
    FRONT_MATTER_STRATEGY,
    StrategyReview,
    select_page_strategy,
)
from reference_lookup import explain_terms, glossary_defines, lookup_segment  # noqa: E402
from translation_package import REVIEW_REQUIRED  # noqa: E402


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _review(
    strategy: str,
    lines: tuple[tuple[str, str], ...],
    relationships: tuple[LayoutRelationship, ...] = (),
    *,
    confirmed: bool = False,
    notes: tuple[str, ...] = (),
) -> StrategyReview:
    used: set[str] = set()
    for item in relationships:
        used.add(item.source_line_id)
        used.update(item.related_line_ids)
    source = tuple(
        SourceLineRecord(line_id, text, MATCHED if line_id in used else UNRESOLVED)
        for line_id, text in lines
    )
    return StrategyReview(
        strategy=strategy,
        status=REVIEW_REQUIRED,
        confirmed=confirmed,
        classification={"pdf_page": 9, "category": "synthetic"},
        source_lines=source,
        relationships=relationships,
        unresolved_line_ids=tuple(line_id for line_id, _text in lines if line_id not in used),
        notes=notes,
    )


def _link(kind: str, source: str, related: tuple[str, ...]) -> LayoutRelationship:
    return LayoutRelationship(kind, source, related, ("same_row", "text_pattern"), HIGH)


class NonScripturePackageTests(unittest.TestCase):
    def test_index_locators_stay_exact_and_unused_lines_stay_unresolved(self) -> None:
        package = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "ทิฏฐิ ๖๒"), ("a", "๑๑"), ("b", "๑๒"), ("h", "ดรรชนี")),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a", "b")),),
                confirmed=True,
            )
        )
        self.assertEqual(package.kind, INDEX)
        self.assertEqual(package.status, REVIEW_REQUIRED)
        self.assertFalse(package.certifies_semantic_accuracy)
        self.assertEqual(package.entries[0].source_text, "ทิฏฐิ ๖๒")
        self.assertEqual(package.entries[0].related_texts, ("๑๑", "๑๒"))
        self.assertEqual(package.unresolved_lines[0].text, "ดรรชนี")
        self.assertEqual(package.source_line_ids, ("t", "a", "b", "h"))

    def test_committee_attributes_group_under_one_name_in_source_order(self) -> None:
        package = build_nonscripture_package(
            _review(
                COMMITTEE,
                (("n", "ตัวอย่าง ชื่อ"), ("d", "ป.ธ. ๙"), ("r", "กรรมการ")),
                (
                    _link(COMMITTEE_MEMBER_HAS_ATTRIBUTE, "n", ("d",)),
                    _link(COMMITTEE_MEMBER_HAS_ATTRIBUTE, "n", ("r",)),
                ),
                confirmed=True,
            )
        )
        self.assertEqual(len(package.entries), 1)
        self.assertEqual(package.entries[0].related_texts, ("ป.ธ. ๙", "กรรมการ"))

    def test_unconfirmed_contents_and_front_matter_do_not_invent_pairs(self) -> None:
        contents = build_nonscripture_package(
            _review(CONTENTS, (("t", "ชื่อ"), ("n", "๑๒")), confirmed=False)
        )
        self.assertEqual(contents.kind, "contents_unconfirmed")
        self.assertEqual(contents.entries, ())
        self.assertEqual([line.text for line in contents.unresolved_lines], ["ชื่อ", "๑๒"])
        front = build_nonscripture_package(
            _review(
                FRONT_MATTER_STRATEGY,
                (("a", "มูลเหตุที่ ๑"), ("b", "ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ")),
                notes=("editorial prose",),
            )
        )
        self.assertEqual(front.kind, FRONT_MATTER_STRATEGY)
        self.assertEqual(front.human_review_phrases, REVIEW_PHRASES)
        self.assertEqual(front.notes, ("editorial prose",))
        with self.assertRaises(ValueError):
            build_nonscripture_package(
                _review(
                    CONTENTS,
                    (("t", "ชื่อ"), ("n", "๑๒")),
                    (_link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t", ("n",)),),
                    confirmed=True,
                )
            )
        unknown = build_nonscripture_package(
            _review(UNRECOGNIZED, (("a", "บรรทัดที่ไม่จับคู่"),), notes=("layout not confirmed",))
        )
        self.assertEqual(unknown.kind, UNRECOGNIZED)
        self.assertEqual(unknown.entries, ())
        self.assertEqual([line.text for line in unknown.unresolved_lines], ["บรรทัดที่ไม่จับคู่"])
        withheld = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "คำ"), ("n", "๑๑")),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("n",)),),
                confirmed=False,
            )
        )
        self.assertEqual(withheld.kind, "index_unconfirmed")
        self.assertEqual(withheld.entries, ())
        self.assertEqual([line.text for line in withheld.unresolved_lines], ["คำ", "๑๑"])

    def test_blank_page_has_no_invented_lines(self) -> None:
        package = build_nonscripture_package(_review(BLANK_STRATEGY, ()))
        self.assertEqual(package.kind, BLANK_STRATEGY)
        self.assertEqual(package.entries, ())
        self.assertEqual(package.unresolved_lines, ())

    def test_prompt_quotes_source_and_does_not_invent_review_english(self) -> None:
        package = build_nonscripture_package(
            _review(
                FRONT_MATTER_STRATEGY,
                (("a", "มูลเหตุที่ ๑"), ("b", "จูฬศีล")),
            )
        )
        system_prompt, user_prompt = build_nonscripture_prompt(package)
        self.assertIn("thai: มูลเหตุที่ ๑", user_prompt)
        self.assertIn("มูลเหตุที่ = ground", user_prompt)
        self.assertNotIn("Root Cause", system_prompt + user_prompt)
        self.assertNotIn("action produces no result", (system_prompt + user_prompt).lower())
        self.assertIn("จูฬศีล = the shorter section on virtue", user_prompt)
        self.assertIn("does not certify the meaning of the whole line", user_prompt)
        self.assertIn("Structural formatting is not semantic approval.", system_prompt)
        self.assertNotIn("HUMAN REVIEW", user_prompt)

    def test_a_locator_inside_its_source_line_is_copied_and_not_corrected(self) -> None:
        original = "มหาศาล, พราหมณ์ ๓๓๙/๑๓๒-๑๓๓,๓๔๔/๑๓๘,๓ร๖-๓๔๗/๑๔๔,๕๑๙/๒๓๐"
        locator = "๓๓๙/๑๓๒-๑๓๓,๓๔๔/๑๓๘,๓ร๖-๓๔๗/๑๔๔,๕๑๙/๒๓๐"
        package = build_nonscripture_package(
            _review(
                INDEX,
                (("t", original), ("h", "ดรรชนี")),
                (
                    LayoutRelationship(
                        INDEX_TERM_HAS_LOCATORS,
                        "t",
                        (),
                        ("text_pattern", INLINE_LOCATOR),
                        HIGH,
                        inline_related_texts=(locator,),
                    ),
                ),
                confirmed=True,
            )
        )
        entry = package.entries[0]
        self.assertEqual(entry.source_text, original)
        self.assertEqual(entry.related_line_ids, ())
        self.assertEqual(entry.related_texts, (locator,))
        self.assertIn("ร", entry.source_text)
        _system_prompt, user_prompt = build_nonscripture_prompt(package)
        self.assertIn(f"thai: {original}", user_prompt)
        self.assertIn(f"locator: {locator}", user_prompt)
        self.assertIn("Do not replace a character in that locator.", user_prompt)
        copied = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "INDEX ENTRIES",
                    f"thai: {original}",
                    "english: Mahasala, a brahmin",
                    f"locator: {locator}",
                    "UNRESOLVED LINES",
                    "thai: ดรรชนี",
                    "english: Index",
                )
            ),
        )
        self.assertTrue(copied["programmatic_checks_passed"])
        self.assertEqual(copied["semantic_accuracy"], "uncertified")
        changed = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "INDEX ENTRIES",
                    f"thai: {original}",
                    "english: Mahasala, a brahmin",
                    f"locator: {locator.replace('ร', '๖')}",
                    "UNRESOLVED LINES",
                    "thai: ดรรชนี",
                    "english: Index",
                )
            ),
        )
        self.assertFalse(changed["programmatic_checks_passed"])
        self.assertEqual(changed["related_field_mismatches"][0]["parsed"], [locator.replace("ร", "๖")])

    def test_a_copied_continuation_locator_is_not_rewritten_as_prose(self) -> None:
        locator = "๕๒๖/๒๓๓,๕๒๘/๒๓๔"
        package = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "พระจันทร์"), ("a", "๕๔๔/๒๓๙"), ("folio", "๒๗๙"), ("cont", locator)),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a",)),),
                confirmed=True,
                notes=("Opening locator lines continue the previous page's index term: พระโคดม. Copy each locator exactly.",),
            )
        )
        package = NonScripturePackage(
            kind=package.kind,
            status=package.status,
            confirmed=package.confirmed,
            entries=package.entries,
            unresolved_lines=package.unresolved_lines,
            source_line_ids=package.source_line_ids,
            notes=package.notes,
            human_review_phrases=package.human_review_phrases,
            continuation_line_ids=("cont",),
        )
        _system, user_prompt = build_nonscripture_prompt(package)
        self.assertIn(f"locator: {locator}", user_prompt)
        self.assertIn("พระโคดม", user_prompt)
        self.assertNotIn(f"thai: {locator}", user_prompt)
        reply = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: พระจันทร์",
                "english: the moon",
                "locator: ๕๔๔/๒๓๙",
                "UNRESOLVED LINES",
                "thai: ๒๗๙",
                "english: 279",
                f"locator: {locator}",
            )
        )
        report = evaluate_nonscripture_response(package, reply)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["structural_validity"], "passed")
        self.assertEqual(report["thai_digits_omitted"], [])


class NonScriptureReviewTests(unittest.TestCase):
    def _index_package(self):
        return build_nonscripture_package(
            _review(
                INDEX,
                (("t", "ทิฏฐิ ๖๒"), ("a", "๑๑"), ("u", "[๖๓]")),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a",)),),
                confirmed=True,
            )
        )

    def test_western_title_digits_pass_and_a_converted_locator_fails(self) -> None:
        package = self._index_package()
        passed = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "INDEX ENTRIES",
                    "thai: ทิฏฐิ ๖๒",
                    "english: The 62 Views",
                    "locator: ๑๑",
                    "UNRESOLVED LINES",
                    "thai: [๖๓]",
                    "english: [63]",
                )
            ),
        )
        self.assertTrue(passed["programmatic_checks_passed"])
        self.assertEqual(passed["structural_validity"], "passed")
        self.assertEqual(passed["translation_completeness"], "complete")
        self.assertEqual(passed["semantic_accuracy"], "uncertified")
        self.assertEqual(passed["human_approval"], "absent")
        self.assertEqual(passed["status"], "review_required")
        self.assertFalse(passed["certifies_semantic_accuracy"])
        self.assertEqual(passed["field_mixing"], [])
        self.assertIn(("๖๒", "62"), {(item["thai_digits"], item["rendered_as"]) for item in passed["english_numerals"]})
        self.assertIn(("๖๓", "63"), {(item["thai_digits"], item["rendered_as"]) for item in passed["english_numerals"]})

        corrupted = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "INDEX ENTRIES",
                    "thai: ทิฏฐิ ๖๒",
                    "english: The 62 Views",
                    "locator: 11",
                    "UNRESOLVED LINES",
                    "thai: [๖๓]",
                    "english: [63]",
                )
            ),
        )
        self.assertFalse(corrupted["programmatic_checks_passed"])
        self.assertEqual(corrupted["related_field_mismatches"][0]["parsed"], ["11"])
        self.assertEqual(corrupted["related_field_mismatches"][0]["expected"], ["๑๑"])
        self.assertFalse(corrupted["certifies_semantic_accuracy"])

    def test_missing_english_ordinal_digit_order_and_destination_mixing(self) -> None:
        package = build_nonscripture_package(
            _review(
                FRONT_MATTER_STRATEGY,
                (("a", "มูลเหตุที่ ๑"), ("b", "บรรทัดถัดไป"), ("c", "[๖๓]")),
            )
        )
        missing = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "SOURCE LINES",
                    "thai: มูลเหตุที่ ๑",
                    "english:",
                    "thai: บรรทัดถัดไป",
                    "english: Next line",
                    "thai: [๖๓]",
                    "english: [63]",
                )
            ),
        )
        self.assertEqual(missing["structural_validity"], "passed")
        self.assertEqual(missing["translation_completeness"], "incomplete")
        self.assertEqual(missing["missing_english"][0]["thai"], "มูลเหตุที่ ๑")
        self.assertFalse(missing["programmatic_checks_passed"])
        self.assertEqual(missing["semantically_unverified_phrases"], [])
        self.assertEqual(missing["semantic_accuracy"], "uncertified")

        ordinal = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "SOURCE LINES",
                    "thai: มูลเหตุที่ ๑",
                    "english: first heading",
                    "thai: บรรทัดถัดไป",
                    "english: Next line",
                    "thai: [๖๓]",
                    "english: [63]",
                )
            ),
        )
        self.assertTrue(ordinal["programmatic_checks_passed"])
        self.assertIn(("๑", "first"), {(item["thai_digits"], item["rendered_as"]) for item in ordinal["english_numerals"]})

        omitted = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "SOURCE LINES",
                    "thai: มูลเหตุที่ ๑",
                    "english: heading",
                    "thai: บรรทัดถัดไป",
                    "english: Next line",
                    "thai: [๖๓]",
                    "english: [63]",
                )
            ),
        )
        self.assertEqual([item["thai_digits"] for item in omitted["thai_digits_omitted"]], ["๑"])
        self.assertFalse(omitted["programmatic_checks_passed"])

        reordered = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "SOURCE LINES",
                    "thai: บรรทัดถัดไป",
                    "english: Next line",
                    "thai: มูลเหตุที่ ๑",
                    "english: first heading",
                    "thai: [๖๓]",
                    "english: [63]",
                )
            ),
        )
        self.assertEqual(reordered["unresolved_field_mismatches"][0]["parsed"], "บรรทัดถัดไป")
        self.assertFalse(reordered["programmatic_checks_passed"])

        mixed = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "SOURCE LINES",
                    "thai: มูลเหตุที่ ๑",
                    "english: first heading",
                    "destination page number: ๑๑",
                    "thai: บรรทัดถัดไป",
                    "english: Next line",
                    "thai: [๖๓]",
                    "english: [63]",
                )
            ),
        )
        self.assertTrue(mixed["field_mixing"])
        self.assertFalse(mixed["programmatic_checks_passed"])

    def test_abbreviation_token_stays_exact_and_blank_stays_empty(self) -> None:
        package = build_nonscripture_package(
            _review(
                ABBREVIATIONS,
                (("a", "ที.สี."), ("d", "ทีฆนิกาย ภาค ๑")),
                (_link(ABBREVIATION_HAS_DESCRIPTION, "a", ("d",)),),
                confirmed=True,
            )
        )
        passed = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "ABBREVIATION ENTRIES",
                    "thai: ที.สี.",
                    "english: ที.สี.",
                    "description thai: ทีฆนิกาย ภาค ๑",
                    "description english: Digha Nikaya, part 1",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertTrue(passed["programmatic_checks_passed"])
        changed = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "ABBREVIATION ENTRIES",
                    "thai: ที.สี.",
                    "english: DN",
                    "description thai: ทีฆนิกาย ภาค ๑",
                    "description english: Digha Nikaya, part 1",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertEqual(changed["identifier_mismatches"][0]["parsed"], "DN")
        self.assertFalse(changed["programmatic_checks_passed"])
        blank = build_nonscripture_package(_review(BLANK_STRATEGY, ()))
        report = evaluate_nonscripture_response(blank, "BLANK PAGE\n(no source lines)\n")
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["semantic_accuracy"], "uncertified")


class ReferenceLookupTests(unittest.TestCase):
    def test_cited_contents_phrases_use_glossary_english_without_certifying_a_sentence(self) -> None:
        self.assertTrue(glossary_defines("มูลเหตุที่"))
        self.assertTrue(glossary_defines("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ"))
        self.assertEqual(REVIEW_PHRASES, ())
        records = explain_terms("มูลเหตุที่ ๑\nลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ")
        self.assertEqual(
            [(item["thai"], item["approved_english"]) for item in records],
            [
                ("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ", "the doctrine of inaction"),
                ("มูลเหตุที่", "ground"),
            ],
        )
        self.assertTrue(all(item["human_review"] for item in records))
        self.assertTrue(all(item["semantic_similarity_used"] is False for item in records))
        self.assertTrue(all(item["certifies_sentence_meaning"] is False for item in records))

    def test_segment_lookup_is_exact_and_does_not_use_similarity(self) -> None:
        segments = {"dn1:1.1": "So I have heard."}
        found = lookup_segment("dn1:1.1", segments)
        self.assertTrue(found["found"])
        self.assertEqual(found["english"], "So I have heard.")
        self.assertFalse(found["certifies_sentence_meaning"])
        missed = lookup_segment("dn1:1.2", segments)
        self.assertFalse(missed["found"])
        self.assertIsNone(missed["english"])
        self.assertFalse(missed["semantic_similarity_used"])


class CollectionBatchTests(unittest.TestCase):
    def test_plan_keeps_canonical_pages_off_the_review_translator(self) -> None:
        plan = plan_from_classification(
            {
                "pdf_pages": 3,
                "counts": {"canonical scripture": 1},
                "results": [
                    {"pdf_page": 75, "category": CANONICAL},
                    {"pdf_page": 2, "category": "blank page"},
                ],
            }
        )
        self.assertEqual(plan["pages"][0]["pipeline"], "canonical_sutta")
        self.assertEqual(plan["pages"][0]["action"], "record_only")
        self.assertEqual(plan["pages"][1]["pipeline"], "nonscripture_review")
        self.assertFalse(plan["certifies_semantic_accuracy"])

    def test_resume_skips_existing_pages_and_records_errors(self) -> None:
        plan = plan_from_classification(
            {
                "results": [
                    {"pdf_page": 75, "category": CANONICAL},
                    {"pdf_page": 2, "category": "blank page"},
                    {"pdf_page": 3, "category": "blank page"},
                ]
            }
        )
        blank = _review(BLANK_STRATEGY, ())

        def loader(pdf_page: int) -> StrategyReview:
            if pdf_page == 75:
                raise AssertionError("the canonical page was sent to the review loader")
            if pdf_page == 3:
                raise RuntimeError("layout not confirmed")
            return blank

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            first = run_plan(plan, output, loader)
            self.assertEqual(first["prepared"], 1)
            self.assertEqual(first["canonical_not_modified"], 1)
            self.assertEqual(first["errors"], 1)
            self.assertFalse(first["model_called"])
            saved = json.loads((output / "page_0002" / "package.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["kind"], BLANK_STRATEGY)
            self.assertFalse(saved["certifies_semantic_accuracy"])
            second = run_plan(plan, output, loader)
            self.assertEqual(second["skipped_existing"], 2)
            self.assertEqual(second["prepared"], 0)
            self.assertTrue((output / "batch_report.json").is_file())

    def test_protected_outputs_and_the_existing_snapshot_are_refused(self) -> None:
        for path in PROTECTED_PATHS:
            with self.assertRaises(ValueError):
                assert_output_allowed(path)
        with self.assertRaises(ValueError):
            assert_output_allowed(PROJECT_ROOT / "data" / "output")

    def test_contents_pages_still_use_the_contents_package(self) -> None:
        review = _review(
            CONTENTS,
            (("t", "ชื่อเรื่อง"), ("n", "๑๒"), ("u", "คำที่ไม่มีเลข")),
            (_link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t", ("n",)),),
            confirmed=True,
        )
        with TemporaryDirectory() as tmp:
            record = write_review_page(65, review, Path(tmp))
        self.assertEqual(record["page_kind"], "contents")
        self.assertEqual(record["status"], "prepared")
        self.assertFalse(record["certifies_semantic_accuracy"])

    def test_volume_9_pdf_has_a_text_layer_among_whatever_pdfs_are_present(self) -> None:
        directory = PROJECT_ROOT / "data" / "input"
        if not (directory / VOLUME_9_PDF_NAME).is_file():
            self.skipTest("Volume 9 PDF is not on disk")
        before = {path: _sha256(path) for path in PROTECTED_PATHS if path.is_file()}
        report = inventory_pdfs(directory, expected_names=(VOLUME_9_PDF_NAME, "missing-volume.pdf"))
        names = [item["file_name"] for item in report["pdfs_present"]]
        self.assertIn(VOLUME_9_PDF_NAME, names)
        volume = next(item for item in report["pdfs_present"] if item["file_name"] == VOLUME_9_PDF_NAME)
        self.assertEqual(volume["file_name"], VOLUME_9_PDF_NAME)
        self.assertEqual(volume["page_count"], 406)
        self.assertTrue(volume["has_embedded_text"])
        self.assertEqual(report["expected_missing"], ["missing-volume.pdf"])
        self.assertFalse(report["model_called"])
        after = {path: _sha256(path) for path in before}
        self.assertEqual(before, after)

    def test_real_volume9_samples_keep_source_text_and_stay_unapproved(self) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        pdf = PROJECT_ROOT / "data" / "input" / VOLUME_9_PDF_NAME
        if not extracted.is_file() or not pdf.is_file():
            self.skipTest("Volume 9 PDF or extracted pages are not available")
        before = {path: _sha256(path) for path in PROTECTED_PATHS if path.is_file()}
        sources = load_context_sources()
        expected = {
            2: BLANK_STRATEGY,
            5: FRONT_MATTER_STRATEGY,
            59: ABBREVIATIONS,
            323: INDEX,
            391: COMMITTEE,
        }
        for pdf_page, kind in expected.items():
            layout = build_page_layout(pdf_page)
            relationships = analyze_page_relationships(layout)
            classification = sources.classification_by_page[pdf_page]
            review = select_page_strategy(
                pdf_page,
                sources.extracted_by_page[pdf_page],
                None,
                classification,
                relationships,
            )
            self.assertIsInstance(review, StrategyReview)
            package = build_nonscripture_package(review)
            self.assertEqual(package.kind, kind)
            self.assertEqual(package.status, REVIEW_REQUIRED)
            self.assertFalse(package.certifies_semantic_accuracy)
            self.assertEqual(package.source_line_ids, tuple(line.line_id for line in review.source_lines))
            packaged = [entry.source_text for entry in package.entries]
            for entry in package.entries:
                packaged.extend(entry.related_texts)
            packaged.extend(line.text for line in package.unresolved_lines)
            self.assertEqual(sorted(packaged), sorted(line.text for line in review.source_lines))
        self.assertEqual(before, {path: _sha256(path) for path in before})

    def test_prepare_command_writes_one_named_page_and_refuses_a_protected_directory(self) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        pdf = PROJECT_ROOT / "data" / "input" / VOLUME_9_PDF_NAME
        if not extracted.is_file() or not pdf.is_file():
            self.skipTest("Volume 9 PDF or extracted pages are not available")
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "one-page"
            code = batch_main(["prepare", "--output", str(output), "--pages", "2"])
            self.assertEqual(code, 0)
            record = json.loads((output / "page_0002" / "page_record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "prepared")
            self.assertFalse(record["model_called"])
            self.assertFalse(record["certifies_semantic_accuracy"])
        with self.assertRaises(ValueError):
            batch_main(
                [
                    "prepare",
                    "--output",
                    str(PROJECT_ROOT / "data" / "output" / "experiments" / "contents_current_validator_audit"),
                    "--pages",
                    "2",
                ]
            )


class ValidateReplyTests(unittest.TestCase):
    def test_a_passing_structural_mock_is_saved_and_not_certified(self) -> None:
        package = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "ทิฏฐิ ๖๒"), ("a", "๑๑")),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a",)),),
                confirmed=True,
            )
        )
        reply = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: ทิฏฐิ ๖๒",
                "english: mock view 62",
                "locator: ๑๑",
                "UNRESOLVED LINES",
            )
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "review"
            code = self._validate(package, reply, output)
            report = json.loads((output / "evaluation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(code, 0)
            self.assertFalse((output / "review.pdf").exists())
        self._assert_unapproved(report)
        self.assertEqual(report["command_result"], "evaluated")
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["structural_validity"], "passed")
        self.assertIsNone(report["review_pdf"])

    def test_a_failing_structural_reply_stays_unapproved(self) -> None:
        package = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "ทิฏฐิ ๖๒"), ("a", "๑๑")),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a",)),),
                confirmed=True,
            )
        )
        reply = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: ทิฏฐิ ๖๒",
                "english: mock view 62",
                "locator: 11",
                "UNRESOLVED LINES",
            )
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "review"
            code = self._validate(package, reply, output)
            report = json.loads((output / "evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self._assert_unapproved(report)
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(report["structural_validity"], "failed")
        self.assertEqual(report["related_field_mismatches"][0]["parsed"], ["11"])

    def test_a_blank_page_reply_passes_structure_and_stays_unapproved(self) -> None:
        package = build_nonscripture_package(_review(BLANK_STRATEGY, ()))
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "review"
            code = self._validate(package, "BLANK PAGE\n(no source lines)\n", output)
            report = json.loads((output / "evaluation_report.json").read_text(encoding="utf-8"))
            self.assertFalse((output / "review.pdf").exists())
        self.assertEqual(code, 0)
        self._assert_unapproved(report)
        self.assertEqual(report["page_kind"], BLANK_STRATEGY)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["human_approval"], "absent")

    def test_a_missing_reply_and_a_malformed_contents_reply_are_not_approved(self) -> None:
        package = build_contents_package(
            _review(
                CONTENTS,
                (("t", "ตัวอย่าง ๒"), ("n", "๑"), ("u", "[๔]")),
                (_link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t", ("n",)),),
                confirmed=True,
            )
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package_path = root / "package.json"
            package_path.write_text(json.dumps(package.as_dict(), ensure_ascii=False), encoding="utf-8")
            missing = root / "missing-reply.txt"
            rejected_dir = root / "rejected"
            code = batch_main(
                ["validate", "--package", str(package_path), "--reply", str(missing), "--output", str(rejected_dir)]
            )
            rejected = json.loads((rejected_dir / "evaluation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(code, 1)
            self._assert_unapproved(rejected)
            self.assertEqual(rejected["command_result"], "input_rejected")
            self.assertFalse(rejected["programmatic_checks_passed"])
            self.assertIn("missing", rejected["error"])
            self.assertFalse((rejected_dir / "review.pdf").exists())

            reply_path = root / "reply.txt"
            reply_path.write_text("This is not the requested entry format.\n", encoding="utf-8")
            before_reply = reply_path.read_bytes()
            output = root / "contents"
            code = batch_main(
                ["validate", "--package", str(package_path), "--reply", str(reply_path), "--output", str(output)]
            )
            report = json.loads((output / "evaluation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(code, 0)
            self.assertEqual(reply_path.read_bytes(), before_reply)
            self._assert_unapproved(report)
            self.assertFalse(report["programmatic_checks_passed"])
            self.assertFalse(report["followed_requested_format"])
            self.assertEqual(report["review_pdf"], "review.pdf")
            self.assertTrue((output / "review.pdf").is_file())
            with self.assertRaises(FileExistsError):
                validate_reply(package_path, reply_path, output)

    def test_a_contents_mock_writes_the_existing_review_pdf_without_certifying_it(self) -> None:
        package = build_contents_package(
            _review(
                CONTENTS,
                (("t", "ตัวอย่าง ๒"), ("n", "๑"), ("u", "[๔]")),
                (_link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t", ("n",)),),
                confirmed=True,
            )
        )
        reply = "\n".join(
            (
                "CONTENTS ENTRIES",
                "thai: ตัวอย่าง ๒",
                "english: Example 2",
                "destination page number: ๑",
                "UNRESOLVED LINES",
                "thai: [๔]",
                "english: [4]",
            )
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "review"
            code = self._validate(package, reply, output)
            report = json.loads((output / "evaluation_report.json").read_text(encoding="utf-8"))
            import pymupdf

            document = pymupdf.open(output / "review.pdf")
            try:
                text = "".join(page.get_text() for page in document)
            finally:
                document.close()
        self.assertEqual(code, 0)
        self._assert_unapproved(report)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertTrue(report["destination_numbers_match"])
        self.assertEqual(report["review_pdf"], "review.pdf")
        self.assertIn("does not certify", text)
        self.assertIn("ตัวอย่าง ๒", text)
        self.assertIn("[๔]", text)

    def test_a_saved_contents_reply_is_validated_without_changing_the_experiment(self) -> None:
        historical = (
            PROJECT_ROOT
            / "data"
            / "output"
            / "experiments"
            / "contents_gemini_flash_lite"
            / "page_0065"
        )
        package_path = historical / "contents_package.json"
        reply_path = historical / "gemini_response.txt"
        if not package_path.is_file() or not reply_path.is_file():
            self.skipTest("Saved page 65 contents reply is not available")
        before = {path: _sha256(path) for path in historical.rglob("*") if path.is_file()}
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "saved"
            code = batch_main(
                [
                    "validate",
                    "--package",
                    str(package_path),
                    "--reply",
                    str(reply_path),
                    "--output",
                    str(output),
                ]
            )
            report = json.loads((output / "evaluation_report.json").read_text(encoding="utf-8"))
            self.assertTrue((output / "review.pdf").is_file())
        self.assertEqual(code, 0)
        self._assert_unapproved(report)
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertEqual(report["untranslated_thai"], [])
        self.assertIn("๑. Brahmajala Sutta", report["thai_digits_retained"])
        self.assertEqual(report["command_result"], "evaluated")
        self.assertFalse(report["model_called"])
        self.assertFalse((historical / "review.pdf").exists())
        after = {path: _sha256(path) for path in historical.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    def test_validation_refuses_a_protected_output_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package_path = root / "package.json"
            reply_path = root / "reply.txt"
            package_path.write_text("{}", encoding="utf-8")
            reply_path.write_text("BLANK PAGE\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                batch_main(
                    [
                        "validate",
                        "--package",
                        str(package_path),
                        "--reply",
                        str(reply_path),
                        "--output",
                        str(PROJECT_ROOT / "data" / "output" / "experiments" / "contents_current_validator_audit"),
                    ]
                )

    def _validate(self, package: object, reply: str, output: Path) -> int:
        root = output.parent
        package_path = root / "package.json"
        reply_path = root / "reply.txt"
        package_path.write_text(
            json.dumps(package.as_dict(), ensure_ascii=False),  # type: ignore[attr-defined]
            encoding="utf-8",
        )
        reply_path.write_text(reply, encoding="utf-8")
        return batch_main(
            ["validate", "--package", str(package_path), "--reply", str(reply_path), "--output", str(output)]
        )

    def _assert_unapproved(self, report: dict) -> None:
        self.assertEqual(report["status"], "review_required")
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertFalse(report["model_called"])


class NonScriptureRepairTests(unittest.TestCase):
    def test_a_fold_compound_counts_as_the_numeral(self) -> None:
        package = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "กองทัพ ๔ เหล่า"), ("a", "๑")),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a",)),),
                confirmed=True,
            )
        )
        reply = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: กองทัพ ๔ เหล่า",
                "english: Fourfold army",
                "locator: ๑",
                "UNRESOLVED LINES",
                "(no unresolved lines)",
            )
        )
        report = evaluate_nonscripture_response(package, reply)
        self.assertEqual(report["thai_digits_omitted"], [])
        self.assertEqual(report["english_numerals"][0]["rendered_as"], "four")
        self.assertTrue(report["programmatic_checks_passed"])
        eight = evaluate_nonscripture_response(
            build_nonscripture_package(
                _review(
                    INDEX,
                    (("t", "อริยมรรคมีองค์ ๘"), ("a", "๑")),
                    (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a",)),),
                    confirmed=True,
                )
            ),
            "\n".join(
                (
                    "INDEX ENTRIES",
                    "thai: อริยมรรคมีองค์ ๘",
                    "english: the Noble Eightfold Path",
                    "locator: ๑",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertEqual(eight["thai_digits_omitted"], [])
        self.assertTrue(eight["programmatic_checks_passed"])
        bare = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "INDEX ENTRIES",
                    "thai: กองทัพ ๔ เหล่า",
                    "english: army",
                    "locator: ๑",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertEqual([item["thai_digits"] for item in bare["thai_digits_omitted"]], ["๔"])

    def test_repairs_restore_only_copied_values(self) -> None:
        self.assertEqual(repair_misencoded_digit("พราหมณ์"), "พราหมณ์")
        self.assertEqual(repair_misencoded_digit("๓ร๖"), "๓๖๖")
        self.assertEqual(repair_misencoded_digit("3ร6"), "366")

        cover = build_nonscripture_package(
            _review(FRONT_MATTER_STRATEGY, (("a", "พระไตรปิฏก"), ("b", "๒๕๓๙")))
        )
        repaired, names = repair_nonscripture_reply(
            cover,
            "thai: พระไตรปิฏก\nenglish: Thai Tipiṭaka\nthai: ๒๕๓๙\nenglish: Buddhist Era 2539",
        )
        self.assertEqual(names, ("source_heading",))
        self.assertTrue(evaluate_nonscripture_response(cover, repaired)["programmatic_checks_passed"])
        reordered, reordered_names = repair_nonscripture_reply(
            cover,
            "thai: ๒๕๓๙\nenglish: 2539\nthai: พระไตรปิฏก\nenglish: Tipitaka",
        )
        self.assertEqual(reordered_names, ())
        self.assertFalse(reordered.startswith("SOURCE LINES"))

        index = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "แก้ว"), ("a", "๔๒๗/๑๘๙"), ("c", "๔๒๗/๑๘๙")),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a",)),),
                confirmed=True,
                notes=("continuation",),
            )
        )
        # The continuation id is not on this review helper. Build the unresolved line as a normal line.
        broken = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: แก้ว",
                "english: gems",
                "locator: ๔๒๗/๑๙๙",
                "UNRESOLVED LINES",
                "locator: ๔๒๗/๑๙๙",
            )
        )
        fixed, fixed_names = repair_nonscripture_reply(index, broken)
        self.assertEqual(fixed_names, ("copied_identifier",))
        self.assertIn("locator: ๔๒๗/๑๘๙", fixed)
        self.assertNotIn("๑๙๙", fixed)
        self.assertTrue(evaluate_nonscripture_response(index, fixed)["programmatic_checks_passed"])
        different = repair_nonscripture_reply(
            index,
            "\n".join(
                (
                    "INDEX ENTRIES",
                    "thai: แก้ว",
                    "english: gems",
                    "locator: ๑/๒",
                    "UNRESOLVED LINES",
                    "locator: ๔๒๗/๑๘๙",
                )
            ),
        )
        self.assertIn("locator: ๑/๒", different[0])

        heading = build_nonscripture_package(
            _review(
                ABBREVIATIONS,
                (("t", "ขุ."), ("d", "คำอธิบาย"), ("h", "อรรถกถาปกรณวิเสส")),
                (_link(ABBREVIATION_HAS_DESCRIPTION, "t", ("d",)),),
                confirmed=True,
            )
        )
        filled, filled_names = repair_nonscripture_reply(
            heading,
            "\n".join(
                (
                    "ABBREVIATION ENTRIES",
                    "thai: ขุ.",
                    "english: ขุ.",
                    "description thai: คำอธิบาย",
                    "description english: Explanation",
                    "UNRESOLVED LINES",
                    "thai: อรรถกถาปกรณวิเสส",
                    "thai: [๑]",
                    "english: [1]",
                )
            ),
        )
        self.assertIn("approved_heading", filled_names)
        self.assertIn("english: Commentaries on Special Treatises", filled)
        report = evaluate_nonscripture_response(heading, filled)
        self.assertEqual(report["missing_english"], [])

    def test_glyph_repair_changes_only_the_digit_inside_a_locator(self) -> None:
        package = build_nonscripture_package(
            _review(
                INDEX,
                (("t", "มหาศาล, พราหมณ์ ๓ร๖"), ("a", "๓ร๖")),
                (
                    LayoutRelationship(
                        INDEX_TERM_HAS_LOCATORS,
                        "t",
                        (),
                        ("text_pattern", "inline_locator"),
                        HIGH,
                        ("๓ร๖",),
                    ),
                ),
                confirmed=True,
            )
        )
        repaired = repair_package_glyphs(package)
        self.assertIn("พราหมณ์", repaired.entries[0].source_text)
        self.assertIn("๓๖๖", repaired.entries[0].source_text)
        self.assertNotIn("ร", repaired.entries[0].related_texts[0])
        self.assertEqual(package.entries[0].related_texts[0], "๓ร๖")


if __name__ == "__main__":
    unittest.main()

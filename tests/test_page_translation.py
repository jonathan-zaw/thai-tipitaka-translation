"""Category rules for pages that are not sutta text.

These tests use short synthetic lines. They do not call a model and they
do not read or write a saved translation.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contents_gemini_experiment import evaluate_contents_response
from contents_package import build_contents_package
from nonscripture_package import build_nonscripture_package
from nonscripture_prompt import build_nonscripture_prompt
from nonscripture_review import attribute_class, description_is_clear, evaluate_nonscripture_response
from page_context import load_context_sources
from page_layout import build_page_layout
from page_classifier import BLANK, CANONICAL, FRONT_MATTER, OTHER, TOC
from page_relationships import (
    ABBREVIATION_HAS_DESCRIPTION,
    ABBREVIATIONS,
    COMMITTEE,
    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
    CONTENTS,
    CONTENTS_TITLE_HAS_PAGE_NUMBER,
    HIGH,
    INDEX,
    INDEX_TERM_HAS_LOCATORS,
    MATCHED,
    UNRECOGNIZED,
    UNRESOLVED,
    LayoutRelationship,
    PageRelationships,
    SourceLineRecord,
)
from page_relationships import analyze_page_relationships
from page_strategy import select_page_strategy
from page_translation import prepare_category_translation
from translation_package import TranslationPackage


def _record(line_id: str, text: str, status: str) -> SourceLineRecord:
    return SourceLineRecord(line_id, text, status)


def _link(kind: str, source: str, related: tuple[str, ...]) -> LayoutRelationship:
    return LayoutRelationship(kind, source, related, ("same_row", "text_pattern"), HIGH)


def _select(pdf_page: int, category: str, relationships: PageRelationships):
    text = "\n".join(line.text for line in relationships.source_lines)
    return select_page_strategy(
        pdf_page,
        text,
        None,
        {"pdf_page": pdf_page, "category": category},
        relationships,
    )


class CategoryPreparationTests(unittest.TestCase):
    def test_scripture_stays_on_the_sutta_pipeline(self) -> None:
        relationships = PageRelationships(UNRECOGNIZED, (_record("a", "ภิกษุทั้งหลาย", UNRESOLVED),), ())
        selection = _select(75, CANONICAL, relationships)
        self.assertIsInstance(selection, TranslationPackage)
        prepared = prepare_category_translation(selection)
        self.assertEqual(prepared["pipeline"], "canonical_sutta")
        self.assertEqual(prepared["page_category"], CANONICAL)
        self.assertTrue(prepared["call_translator"])
        self.assertEqual(prepared["translator"], "existing_sutta_prompt")
        self.assertIsNone(prepared["system_prompt"])
        self.assertFalse(prepared["model_called"])
        self.assertFalse(prepared["accepted_translation"])
        self.assertFalse(prepared["certifies_semantic_accuracy"])

    def test_blank_page_does_not_call_the_translator(self) -> None:
        selection = _select(2, BLANK, PageRelationships(UNRECOGNIZED, (), ()))
        prepared = prepare_category_translation(selection)
        self.assertEqual(prepared["page_category"], "blank")
        self.assertFalse(prepared["call_translator"])
        self.assertIsNone(prepared["translator"])
        self.assertFalse(prepared["model_called"])
        self.assertFalse(prepared["accepted_translation"])

    def test_preface_and_contents_use_the_existing_prompts(self) -> None:
        preface = _select(
            5,
            FRONT_MATTER,
            PageRelationships(UNRECOGNIZED, (_record("a", "คำนำ", UNRESOLVED),), ()),
        )
        contents = _select(
            65,
            TOC,
            PageRelationships(
                CONTENTS,
                (
                    _record("t1", "พรหมชาลสูตร", MATCHED),
                    _record("n1", "๖๕", MATCHED),
                    _record("t2", "สามัญญผลสูตร", MATCHED),
                    _record("n2", "๑๒๐", MATCHED),
                ),
                (
                    _link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t1", ("n1",)),
                    _link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t2", ("n2",)),
                ),
            ),
        )
        preface_request = prepare_category_translation(preface)
        contents_request = prepare_category_translation(contents)
        self.assertEqual(preface_request["page_category"], "front_matter")
        self.assertIn("SOURCE LINES", preface_request["user_prompt"])
        self.assertIn("thai: คำนำ", preface_request["user_prompt"])
        self.assertTrue(preface_request["call_translator"])
        self.assertEqual(contents_request["page_category"], CONTENTS)
        self.assertIn("destination page number:", contents_request["user_prompt"])
        self.assertIn("thai: พรหมชาลสูตร", contents_request["user_prompt"])
        self.assertIn("destination page number: ๖๕", contents_request["user_prompt"])
        self.assertFalse(contents_request["accepted_translation"])
        self.assertFalse(contents_request["model_called"])


class CategoryValidationTests(unittest.TestCase):
    def test_preface_rejects_a_thai_fragment_and_a_thai_digit(self) -> None:
        selection = _select(
            6,
            FRONT_MATTER,
            PageRelationships(UNRECOGNIZED, (_record("a", "[๒] คำนำ", UNRESOLVED),), ()),
        )
        package = build_nonscripture_package(selection)
        report = evaluate_nonscripture_response(
            package,
            "SOURCE LINES\nthai: [๒] คำนำ\nenglish: [๒] Preface",
        )
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(report["untranslated_thai"], [])
        self.assertEqual(report["thai_digits_retained"][0]["text"], "[๒] Preface")
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["status"], "review_required")

    def test_contents_rejects_a_missing_entry_and_a_thai_digit_in_english(self) -> None:
        selection = _select(
            67,
            TOC,
            PageRelationships(
                CONTENTS,
                (
                    _record("t1", "พรหมชาลสูตร", MATCHED),
                    _record("n1", "๖๕", MATCHED),
                    _record("t2", "สามัญญผลสูตร", MATCHED),
                    _record("n2", "๑๒๐", MATCHED),
                ),
                (
                    _link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t1", ("n1",)),
                    _link(CONTENTS_TITLE_HAS_PAGE_NUMBER, "t2", ("n2",)),
                ),
            ),
        )
        package = build_contents_package(selection)
        reply = "\n".join(
            (
                "CONTENTS ENTRIES",
                "thai: พรหมชาลสูตร",
                "english: Brahmajāla Sutta ๖๕",
                "destination page number: ๖๕",
                "UNRESOLVED LINES",
            )
        )
        report = evaluate_contents_response(package, reply)
        self.assertFalse(report["programmatic_checks_passed"])
        self.assertEqual(report["untranslated_thai"], [])
        self.assertIn("Brahmajāla Sutta ๖๕", report["thai_digits_retained"])
        self.assertEqual(report["source_field_mismatches"][0]["expected"], "สามัญญผลสูตร")
        self.assertEqual(report["missing_destination_numbers"], ["๑๒๐"])
        self.assertFalse(report["certifies_semantic_accuracy"])

    def test_abbreviation_keeps_the_token_and_records_an_unresolved_description(self) -> None:
        selection = _select(
            59,
            "index / reference material",
            PageRelationships(
                ABBREVIATIONS,
                (
                    _record("k", "ที.สี.", MATCHED),
                    _record("d", "ทีฆนิกาย สีลขันธวรรค", MATCHED),
                ),
                (_link(ABBREVIATION_HAS_DESCRIPTION, "k", ("d",)),),
            ),
        )
        package = build_nonscripture_package(selection)
        reply = "\n".join(
            (
                "ABBREVIATION ENTRIES",
                "thai: ที.สี.",
                "english: DN",
                "description thai: ทีฆนิกาย สีลขันธวรรค",
                "description english: Dīgha Nikāya, the section on virtue",
                "UNRESOLVED LINES",
                "(no unresolved lines)",
            )
        )
        report = evaluate_nonscripture_response(package, reply)
        self.assertEqual(report["identifier_mismatches"][0]["parsed"], "DN")
        self.assertEqual(report["unresolved_abbreviations"], [])
        self.assertFalse(report["programmatic_checks_passed"])

    def test_index_reports_reordered_locators(self) -> None:
        selection = _select(
            323,
            "index / reference material",
            PageRelationships(
                INDEX,
                (
                    _record("h", "ดรรชนี", UNRESOLVED),
                    _record("t", "ทิฏฐิ", MATCHED),
                    _record("a", "๑๑", MATCHED),
                    _record("b", "๑๒", MATCHED),
                ),
                (_link(INDEX_TERM_HAS_LOCATORS, "t", ("a", "b")),),
            ),
        )
        package = build_nonscripture_package(selection)
        reply = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: ทิฏฐิ",
                "english: view",
                "locator: ๑๒",
                "locator: ๑๑",
                "UNRESOLVED LINES",
                "thai: ดรรชนี",
                "english: Index",
            )
        )
        report = evaluate_nonscripture_response(package, reply)
        codes = {item["code"] for item in report["locator_problems"]}
        self.assertEqual(codes, {"reordered_locators"})
        self.assertEqual(report["related_field_mismatches"][0]["expected"], ["๑๑", "๑๒"])
        self.assertEqual(report["related_field_mismatches"][0]["parsed"], ["๑๒", "๑๑"])
        self.assertFalse(report["programmatic_checks_passed"])

    def test_committee_records_an_unauthorized_name_and_rejects_a_thai_fragment(self) -> None:
        selection = _select(
            391,
            OTHER,
            PageRelationships(
                COMMITTEE,
                (
                    _record("n", "สมเด็จพระพุทธโฆสาจารย์", MATCHED),
                    _record("a", "ประธาน", MATCHED),
                ),
                (_link(COMMITTEE_MEMBER_HAS_ATTRIBUTE, "n", ("a",)),),
            ),
        )
        package = build_nonscripture_package(selection)
        changed = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "COMMITTEE ENTRIES",
                    "thai: สมเด็จพระพุทธโฆสาจารย์",
                    "english: Somdet Phra Buddhaghosacariya ประธาน",
                    "attribute: ประธาน",
                    "role english: Chair",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertEqual(changed["name_review"][0]["source_name"], "สมเด็จพระพุทธโฆสาจารย์")
        self.assertEqual(changed["untranslated_thai"][0]["text"], "Somdet Phra Buddhaghosacariya ประธาน")
        self.assertFalse(changed["programmatic_checks_passed"])
        self.assertEqual(changed["status"], "review_required")

        kept = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "COMMITTEE ENTRIES",
                    "thai: สมเด็จพระพุทธโฆสาจารย์",
                    "english: สมเด็จพระพุทธโฆสาจารย์",
                    "attribute: ประธาน",
                    "role english: Chair",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertEqual(kept["name_review"], [])
        self.assertEqual(kept["untranslated_thai"], [])
        self.assertEqual(kept["missing_role_english"], [])
        self.assertTrue(kept["programmatic_checks_passed"])
        self.assertFalse(kept["certifies_semantic_accuracy"])

    def test_an_unexplained_abbreviation_stays_unresolved_and_a_degree_is_not_expanded(self) -> None:
        abbreviation = _select(
            59,
            "index / reference material",
            PageRelationships(
                ABBREVIATIONS,
                (_record("k", "ตย.", MATCHED), _record("d", "ตย.", MATCHED)),
                (_link(ABBREVIATION_HAS_DESCRIPTION, "k", ("d",)),),
            ),
        )
        from nonscripture_package import build_nonscripture_package as build_package

        package = build_package(abbreviation)
        invented = evaluate_nonscripture_response(
            package,
            "\n".join(
                (
                    "ABBREVIATION ENTRIES",
                    "thai: ตย.",
                    "english: ตย.",
                    "description thai: ตย.",
                    "description english: an invented expansion",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertEqual(invented["unresolved_abbreviations"][0]["token"], "ตย.")
        self.assertEqual(invented["invented_expansions"][0]["english"], "an invented expansion")
        self.assertFalse(invented["programmatic_checks_passed"])

        committee = _select(
            391,
            OTHER,
            PageRelationships(
                COMMITTEE,
                (
                    _record("n", "สมเด็จ", MATCHED),
                    _record("d", "ป.ธ.๗", MATCHED),
                    _record("r", "ประธาน", MATCHED),
                ),
                (
                    _link(COMMITTEE_MEMBER_HAS_ATTRIBUTE, "n", ("d",)),
                    _link(COMMITTEE_MEMBER_HAS_ATTRIBUTE, "n", ("r",)),
                ),
            ),
        )
        people = build_package(committee)
        expanded = evaluate_nonscripture_response(
            people,
            "\n".join(
                (
                    "COMMITTEE ENTRIES",
                    "thai: สมเด็จ",
                    "english: สมเด็จ",
                    "attribute: ป.ธ.๗",
                    "role english: Pali grade 7",
                    "attribute: ประธาน",
                    "role english: Chair",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        self.assertEqual(expanded["unsupported_role_translations"][0]["attribute"], "ป.ธ.๗")
        self.assertEqual(expanded["name_review"], [])
        self.assertFalse(expanded["programmatic_checks_passed"])
        self.assertFalse(expanded["certifies_semantic_accuracy"])


class RepresentativePageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        extracted = Path(__file__).resolve().parents[1] / "data" / "output" / "extracted_pages.json"
        if not extracted.is_file():
            raise unittest.SkipTest("Extracted pages are not available")
        cls.sources = load_context_sources()

    def _package(self, pdf_page: int):
        layout = build_page_layout(pdf_page)
        relationships = analyze_page_relationships(layout)
        review = select_page_strategy(
            pdf_page,
            self.sources.extracted_by_page[pdf_page],
            None,
            self.sources.classification_by_page[pdf_page],
            relationships,
        )
        return build_nonscripture_package(review)

    def test_page_59_translates_clear_descriptions_and_keeps_tokens(self) -> None:
        package = self._package(59)
        self.assertTrue(package.entries)
        self.assertTrue(all(description_is_clear(text) for entry in package.entries for text in entry.related_texts))
        _system, user = build_nonscripture_prompt(package)
        self.assertIn("Do not invent an expansion", user)
        reply = ["ABBREVIATION ENTRIES"]
        for entry in package.entries:
            reply.append(f"thai: {entry.source_text}")
            reply.append(f"english: {entry.source_text}")
            for description in entry.related_texts:
                reply.append(f"description thai: {description}")
                reply.append("description english: scripture name")
        reply.append("UNRESOLVED LINES")
        for line in package.unresolved_lines:
            reply.append(f"thai: {line.text}")
            reply.append("english: heading")
        report = evaluate_nonscripture_response(package, "\n".join(reply))
        self.assertEqual(report["unresolved_abbreviations"], [])
        self.assertEqual(report["invented_expansions"], [])
        self.assertEqual(report["identifier_mismatches"], [])
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["status"], "review_required")

    def test_page_323_keeps_every_locator_on_its_term(self) -> None:
        package = self._package(323)
        self.assertGreater(len(package.entries), 1)

        def reply_for(entries) -> str:
            lines = ["INDEX ENTRIES"]
            for entry in entries:
                lines.append(f"thai: {entry.source_text}")
                lines.append("english: index term")
                for locator in entry.related_texts:
                    lines.append(f"locator: {locator}")
            lines.append("UNRESOLVED LINES")
            for line in package.unresolved_lines:
                lines.append(f"thai: {line.text}")
                lines.append("english: Index")
            return "\n".join(lines)

        faithful = evaluate_nonscripture_response(package, reply_for(package.entries))
        self.assertEqual(faithful["locator_problems"], [])
        self.assertEqual(faithful["related_field_mismatches"], [])
        self.assertTrue(faithful["programmatic_checks_passed"])
        self.assertFalse(faithful["certifies_semantic_accuracy"])

        swapped = list(package.entries)
        first, second = swapped[0], swapped[1]
        broken_entries = (
            type(first)(
                kind=first.kind,
                source_line_id=first.source_line_id,
                source_text=first.source_text,
                related_line_ids=first.related_line_ids,
                related_texts=second.related_texts,
                evidence=first.evidence,
            ),
            type(second)(
                kind=second.kind,
                source_line_id=second.source_line_id,
                source_text=second.source_text,
                related_line_ids=second.related_line_ids,
                related_texts=first.related_texts,
                evidence=second.evidence,
            ),
            *swapped[2:],
        )
        crossed = evaluate_nonscripture_response(package, reply_for(broken_entries))
        self.assertTrue(crossed["locator_problems"])
        self.assertFalse(crossed["programmatic_checks_passed"])

    def test_page_391_keeps_names_and_translates_only_role_prose(self) -> None:
        package = self._package(391)
        _system, user = build_nonscripture_prompt(package)
        self.assertIn("role english: Chair", user)
        self.assertIn("role english:", user)
        reply = ["COMMITTEE ENTRIES"]
        for entry in package.entries:
            reply.append(f"thai: {entry.source_text}")
            reply.append(f"english: {entry.source_text}")
            for attribute in entry.related_texts:
                reply.append(f"attribute: {attribute}")
                if attribute_class(attribute) == "role_prose":
                    reply.append("role english: committee role")
                else:
                    reply.append("role english:")
        reply.append("UNRESOLVED LINES")
        for line in package.unresolved_lines:
            reply.append(f"thai: {line.text}")
            reply.append("english: committee heading")
        report = evaluate_nonscripture_response(package, "\n".join(reply))
        self.assertEqual(report["name_review"], [])
        self.assertEqual(report["missing_role_english"], [])
        self.assertEqual(report["unsupported_role_translations"], [])
        self.assertTrue(report["unresolved_roles"])
        self.assertTrue(report["preserved_names"])
        self.assertTrue(report["programmatic_checks_passed"])
        self.assertFalse(report["certifies_semantic_accuracy"])
        self.assertEqual(report["status"], "review_required")


if __name__ == "__main__":
    unittest.main()

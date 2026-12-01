"""Structural checks for a translation draft.

Drafts are built in memory from detected page structure. No model is called.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_structure import PageElement, PageStructure, analyze_structure  # noqa: E402
from translation_validator import (  # noqa: E402
    FAILED,
    PASS,
    REVIEW_REQUIRED,
    CompletionMetadata,
    DraftBlock,
    TranslationDraft,
    TranslationFormat,
    lines_with_thai_digits,
    lines_with_thai_letters,
    validate_translation,
)


EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"


def _pages() -> dict[int, str]:
    payload = json.loads(EXTRACTED_PAGES_PATH.read_text(encoding="utf-8"))
    return {int(page["page"]): page["text"] or "" for page in payload}


def _english(element: PageElement) -> str:
    number = element.number or ""
    if element.kind == "paragraph_marker":
        return f"[{number}]"
    if element.kind == "numbered_item":
        return f"{number}. A numbered item."
    if element.kind == "footnote":
        return f"{number} A footnote gloss." if number else "A footnote gloss."
    if element.kind == "printed_page_number":
        return number
    if element.kind in {"opening_fragment", "closing_fragment"}:
        if "[" in element.text and "]" not in element.text:
            return "[1. Brahmajala"
        if "]" in element.text and "[" not in element.text:
            return "Sutra]"
        return "Fragment"
    if element.kind == "heading":
        return "Section heading"
    if element.kind == "running_header":
        return "The Long Discourses"
    return "Body paragraph."


def _draft(structure: PageStructure, replacements: dict[str, str | None] | None = None) -> TranslationDraft:
    """One block per element. A replacement of None drops that element."""
    replacements = replacements or {}
    blocks: list[DraftBlock] = []
    for element in structure.elements:
        if element.element_id in replacements:
            text = replacements[element.element_id]
            if text is None:
                continue
        else:
            text = _english(element)
        blocks.append(DraftBlock(element.element_id, text))
    return TranslationDraft(
        text="\n".join(block.text for block in blocks),
        blocks=tuple(blocks),
        form="structured",
    )


def _ids(structure: PageStructure, kind: str) -> list[PageElement]:
    return [element for element in structure.elements if element.kind == kind]


class TranslationValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not EXTRACTED_PAGES_PATH.is_file():
            raise unittest.SkipTest(f"Missing extracted pages: {EXTRACTED_PAGES_PATH}")
        cls.pages = _pages()

    def _structure(self, page: int) -> PageStructure:
        return analyze_structure(
            self.pages[page],
            self.pages.get(page - 1),
            self.pages.get(page + 1),
            pdf_page=page,
        )

    def test_a_complete_structured_draft_passes_without_claiming_accuracy(self) -> None:
        structure = self._structure(77)
        result = validate_translation(structure, _draft(structure))
        self.assertEqual(result.status, PASS)
        self.assertFalse(result.certifies_semantic_accuracy)
        self.assertTrue(all(check.status == PASS for check in result.checks))
        headings = _ids(structure, "heading")
        self.assertEqual([element.occurrence for element in headings], [1, 2])

    def test_a_missing_paragraph_marker_fails(self) -> None:
        structure = self._structure(77)
        marker = next(element for element in _ids(structure, "paragraph_marker") if element.number == "7")
        result = validate_translation(structure, _draft(structure, {marker.element_id: None}))
        self.assertEqual(result.status, FAILED)
        failed = [check for check in result.checks if check.status == FAILED]
        self.assertIn(marker.element_id, failed[0].element_ids)

    def test_a_numbered_item_on_the_same_line_as_its_marker_counts(self) -> None:
        structure = self._structure(80)
        lines: list[str] = []
        elements = list(structure.elements)
        index = 0
        while index < len(elements):
            element = elements[index]
            following = elements[index + 1] if index + 1 < len(elements) else None
            if (
                element.kind == "paragraph_marker"
                and following is not None
                and following.kind == "numbered_item"
            ):
                lines.append(f"[{element.number}] {following.number}. The ascetic refrains.")
                index += 2
                continue
            lines.append(_english(element))
            index += 1
        result = validate_translation(structure, TranslationDraft(text="\n".join(lines), form="prose"))
        item_checks = [check for check in result.checks if check.code == "numbered_item"]
        self.assertEqual([check.status for check in item_checks], [PASS, PASS, PASS, PASS])
        self.assertNotEqual(result.status, FAILED)
        self.assertFalse(result.certifies_semantic_accuracy)

    def test_a_marker_line_without_its_item_still_fails(self) -> None:
        structure = self._structure(80)
        lines = ["6", "The Long Discourses", "[1. Brahmajala", "[12]", "[13] 3. The ascetic refrains."]
        result = validate_translation(structure, TranslationDraft(text="\n".join(lines), form="prose"))
        missing = [
            check
            for check in result.checks
            if check.code == "numbered_item" and check.status == FAILED and "numbered 2" in check.reason
        ]
        present = [
            check
            for check in result.checks
            if check.code == "numbered_item" and check.status == PASS and "numbered 3" in check.reason
        ]
        self.assertEqual(len(missing), 1)
        self.assertEqual(len(present), 1)
        self.assertEqual(result.status, FAILED)

    def test_a_missing_numbered_item_fails(self) -> None:
        structure = self._structure(77)
        item = next(element for element in _ids(structure, "numbered_item") if element.number == "2")
        result = validate_translation(structure, _draft(structure, {item.element_id: None}))
        self.assertEqual(result.status, FAILED)
        self.assertTrue(
            any(check.code == "numbered_item" and item.element_id in check.element_ids for check in result.checks if check.status == FAILED)
        )

    def test_a_missing_footnote_fails(self) -> None:
        structure = self._structure(77)
        note = next(element for element in _ids(structure, "footnote") if element.number == "1")
        result = validate_translation(structure, _draft(structure, {note.element_id: None}))
        self.assertEqual(result.status, FAILED)
        self.assertTrue(
            any(check.code == "footnote" and note.element_id in check.element_ids for check in result.checks if check.status == FAILED)
        )

    def test_a_list_line_does_not_satisfy_a_footnote(self) -> None:
        structure = self._structure(77)
        replacements = {
            element.element_id: f"{element.number}. A numbered item."
            for element in _ids(structure, "footnote")
        }
        result = validate_translation(structure, _draft(structure, replacements))
        self.assertEqual(result.status, FAILED)
        footnote_failures = [
            check for check in result.checks if check.status == FAILED and check.code == "footnote"
        ]
        self.assertEqual(len(footnote_failures), 3)
        self.assertIn("list item", footnote_failures[0].reason)
        item_checks = [check for check in result.checks if check.code == "numbered_item"]
        self.assertTrue(all(check.status == PASS for check in item_checks))

    def test_a_missing_repeated_heading_fails(self) -> None:
        structure = self._structure(77)
        second = next(element for element in _ids(structure, "heading") if element.occurrence == 2)
        result = validate_translation(structure, _draft(structure, {second.element_id: None}))
        self.assertEqual(result.status, FAILED)
        self.assertTrue(
            any(
                check.code == "heading" and second.element_id in check.element_ids and check.status == FAILED
                for check in result.checks
            )
        )

    def test_hierarchical_numbering_is_rejected(self) -> None:
        structure = self._structure(77)
        heading = _ids(structure, "heading")[0]
        result = validate_translation(
            structure,
            _draft(structure, {heading.element_id: "2.1. The Shorter Section on Ethics"}),
        )
        self.assertEqual(result.status, FAILED)
        numbering = next(check for check in result.checks if check.code == "unsupported_numbering")
        self.assertEqual(numbering.status, FAILED)
        self.assertIn(heading.element_id, numbering.element_ids)
        self.assertIn("2.1", numbering.reason)

    def test_a_low_confidence_page_number_is_not_a_failure(self) -> None:
        structure = self._structure(78)
        number = next(element for element in structure.elements if element.kind == "printed_page_number")
        self.assertEqual(number.confidence, "low")
        omitted = validate_translation(structure, _draft(structure, {number.element_id: None}))
        kept = validate_translation(structure, _draft(structure))
        for result in (omitted, kept):
            self.assertNotEqual(result.status, PASS)
            page_checks = [
                check
                for check in result.checks
                if number.element_id in check.element_ids and check.code == "printed_page_number"
            ]
            self.assertTrue(page_checks)
            self.assertTrue(all(check.status == REVIEW_REQUIRED for check in page_checks))

    def test_one_thai_letter_fails_every_draft(self) -> None:
        self.assertEqual(lines_with_thai_letters("Sutta]\nThe fourth ground\n"), ())
        self.assertEqual(lines_with_thai_letters("[2]\n"), ())
        leftover = lines_with_thai_letters("สูตร]\nThe doctrine of Teacher Ajita Kesakัมพล\n")
        self.assertEqual(leftover, ("สูตร]", "The doctrine of Teacher Ajita Kesakัมพล"))
        structure = self._structure(77)
        result = validate_translation(structure, TranslationDraft(text="สูตร]\nThe fourth ground\n", form="prose"))
        self.assertEqual(result.status, FAILED)
        check = next(item for item in result.checks if item.code == "untranslated_thai")
        self.assertIn("สูตร]", check.reason)

    def test_a_thai_digit_in_prose_fails_and_a_western_digit_does_not(self) -> None:
        self.assertEqual(lines_with_thai_digits("[2]\n"), ())
        self.assertEqual(lines_with_thai_digits("[๒ ]\n"), ("[๒ ]",))
        structure = self._structure(77)
        retained = validate_translation(structure, TranslationDraft(text="[๒ ]\nThe preface continues.", form="prose"))
        self.assertEqual(retained.status, FAILED)
        digit = next(item for item in retained.checks if item.code == "thai_digits_retained")
        self.assertIn("[๒ ]", digit.reason)
        converted = validate_translation(structure, TranslationDraft(text="[2]\nThe preface continues.", form="prose"))
        self.assertFalse(any(item.code == "thai_digits_retained" for item in converted.checks))

    def test_an_opening_fragment_is_required_in_its_own_block(self) -> None:
        structure = self._structure(77)
        fragment = _ids(structure, "opening_fragment")[0]
        result = validate_translation(structure, _draft(structure, {fragment.element_id: "Sutra"}))
        self.assertEqual(result.status, FAILED)
        self.assertTrue(
            any(
                check.code == "opening_fragment" and fragment.element_id in check.element_ids and check.status == FAILED
                for check in result.checks
            )
        )

    def test_a_closing_fragment_is_required_in_its_own_block(self) -> None:
        structure = self._structure(76)
        fragment = _ids(structure, "closing_fragment")[0]
        result = validate_translation(structure, _draft(structure, {fragment.element_id: "Brahmajala"}))
        self.assertEqual(result.status, FAILED)
        self.assertTrue(
            any(
                check.code == "closing_fragment" and fragment.element_id in check.element_ids and check.status == FAILED
                for check in result.checks
            )
        )

    def test_truncated_output_fails(self) -> None:
        structure = self._structure(77)
        result = validate_translation(
            structure,
            _draft(structure),
            completion=CompletionMetadata(truncated=True),
        )
        self.assertEqual(result.status, FAILED)
        self.assertTrue(any(check.code == "truncated" and check.status == FAILED for check in result.checks))

    def test_a_repeated_loop_fails(self) -> None:
        structure = self._structure(77)
        result = validate_translation(
            structure,
            _draft(structure),
            completion=CompletionMetadata(repeated_loop=True),
        )
        self.assertEqual(result.status, FAILED)
        self.assertTrue(any(check.code == "repeated_output" and check.status == FAILED for check in result.checks))

    def test_a_model_error_fails(self) -> None:
        structure = self._structure(77)
        result = validate_translation(
            structure,
            _draft(structure),
            completion=CompletionMetadata(error="connection reset"),
        )
        self.assertEqual(result.status, FAILED)
        self.assertTrue(any(check.code == "model_error" for check in result.checks))

    def test_a_superscript_footnote_line_counts(self) -> None:
        structure = self._structure(77)
        draft = _draft(structure)
        prose_lines = []
        for element in structure.elements:
            if element.kind == "footnote" and element.number:
                mark = element.number.translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
                prose_lines.append(f"{mark} A footnote gloss.")
            else:
                prose_lines.append(_english(element))
        prose = TranslationDraft(text="\n".join(prose_lines), form="prose")
        result = validate_translation(structure, prose)
        footnote_failures = [
            check for check in result.checks if check.code == "footnote" and check.status == FAILED
        ]
        self.assertEqual(footnote_failures, [])

    def test_free_form_prose_does_not_verify_heading_identity(self) -> None:
        structure = self._structure(77)
        draft = _draft(structure)
        prose = TranslationDraft(text=draft.text, form="prose")
        result = validate_translation(structure, prose)
        self.assertEqual(result.status, REVIEW_REQUIRED)
        unmapped = next(check for check in result.checks if check.code == "prose_unmapped")
        heading_ids = {element.element_id for element in _ids(structure, "heading")}
        self.assertTrue(heading_ids <= set(unmapped.element_ids))
        self.assertTrue(all(check.status != FAILED for check in result.checks if check.code == "heading"))

    def test_a_page_without_footnotes_can_pass(self) -> None:
        structure = self._structure(91)
        self.assertEqual(_ids(structure, "footnote"), [])
        result = validate_translation(structure, _draft(structure))
        self.assertEqual(result.status, PASS)
        self.assertFalse(any(check.code == "footnote" and check.status == FAILED for check in result.checks))

    def test_review_required_detection_cannot_pass(self) -> None:
        structure = self._structure(78)
        self.assertEqual(structure.detection_status, "review_required")
        result = validate_translation(structure, _draft(structure))
        self.assertEqual(result.status, REVIEW_REQUIRED)
        self.assertTrue(any(warning["code"] == "source_review_required" for warning in result.warnings))
        handmade = PageStructure(
            pdf_page=None,
            elements=(
                PageElement("e1", "paragraph", 1, "ข้อความ", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="review_required",
        )
        capped = validate_translation(handmade, _draft(handmade))
        self.assertEqual(capped.status, REVIEW_REQUIRED)
        self.assertTrue(any(check.code == "paragraph" and check.status == PASS for check in capped.checks))

    def test_an_unknown_element_id_is_reported(self) -> None:
        structure = self._structure(77)
        draft = _draft(structure)
        extra = TranslationDraft(
            text=draft.text,
            blocks=draft.blocks + (DraftBlock("e999", "Added section"),),
            form="structured",
        )
        result = validate_translation(structure, extra)
        self.assertEqual(result.status, FAILED)
        unexpected = next(check for check in result.checks if check.code == "unexpected_element")
        self.assertIn("e999", unexpected.element_ids)

    def test_a_page_number_can_be_optional(self) -> None:
        structure = self._structure(77)
        number = _ids(structure, "printed_page_number")[0]
        result = validate_translation(
            structure,
            _draft(structure, {number.element_id: None}),
            translation_format=TranslationFormat(require_page_number=False),
        )
        self.assertEqual(result.status, PASS)

    def test_an_extra_list_number_fails(self) -> None:
        structure = self._structure(77)
        heading = _ids(structure, "heading")[0]
        result = validate_translation(
            structure,
            _draft(structure, {heading.element_id: "Section heading\n9. An item this page does not number."}),
        )
        self.assertEqual(result.status, FAILED)
        check = next(item for item in result.checks if item.code == "incorrect_number")
        self.assertEqual(check.status, FAILED)
        self.assertIn("9", check.reason)
        self.assertFalse(result.certifies_semantic_accuracy)

    def test_an_added_ellipsis_fails(self) -> None:
        structure = self._structure(77)
        heading = _ids(structure, "heading")[0]
        result = validate_translation(
            structure,
            _draft(structure, {heading.element_id: "Section heading..."}),
        )
        self.assertEqual(result.status, FAILED)
        self.assertTrue(any(check.code == "unwanted_ellipsis" and check.status == FAILED for check in result.checks))
        self.assertFalse(result.certifies_semantic_accuracy)

    def test_a_missing_frozen_term_is_review_not_proof(self) -> None:
        structure = PageStructure(
            pdf_page=1,
            elements=(
                PageElement("e1", "paragraph", 1, "พระผู้มีพระภาคตรัสว่า", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="detected",
        )
        missing = validate_translation(structure, TranslationDraft(text="He spoke.", form="prose"))
        check = next(item for item in missing.checks if item.code == "terminology")
        self.assertEqual(check.status, REVIEW_REQUIRED)
        self.assertIn("the Blessed One", check.reason)
        self.assertFalse(missing.certifies_semantic_accuracy)
        kept = validate_translation(
            structure,
            TranslationDraft(text="The Blessed One spoke.", form="prose"),
        )
        self.assertFalse(any(item.code == "terminology" for item in kept.checks))

    def test_a_missing_question_mark_is_review_not_proof(self) -> None:
        structure = PageStructure(
            pdf_page=1,
            elements=(
                PageElement("e1", "paragraph", 1, "พวกภิกษุจะรู้ได้อย่างไร", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="detected",
        )
        missing = validate_translation(
            structure,
            TranslationDraft(text="They could not know.", form="prose"),
        )
        check = next(item for item in missing.checks if item.code == "missing_question")
        self.assertEqual(check.status, REVIEW_REQUIRED)
        self.assertFalse(missing.certifies_semantic_accuracy)
        kept = validate_translation(
            structure,
            TranslationDraft(text="How could they know?", form="prose"),
        )
        self.assertFalse(any(item.code == "missing_question" for item in kept.checks))

    def test_a_hierarchical_label_printed_in_thai_is_kept(self) -> None:
        structure = PageStructure(
            pdf_page=17,
            elements=(
                PageElement(
                    "e1",
                    "numbered_item",
                    1,
                    "๑. พรหมชาลสูตร ๑.๑ ที่มาของชื่อ",
                    "1",
                    1,
                    "high",
                    "body",
                ),
            ),
            warnings=(),
            detection_status="detected",
        )
        kept = validate_translation(
            structure,
            TranslationDraft(text="1. The Brahmajāla Sutta\n1.1 Origin of the Name", form="prose"),
        )
        invented = validate_translation(
            structure,
            TranslationDraft(text="1. The Brahmajāla Sutta\n9.9 Origin of the Name", form="prose"),
        )
        self.assertFalse(any(check.code == "unsupported_numbering" for check in kept.checks))
        invented_check = next(check for check in invented.checks if check.code == "unsupported_numbering")
        self.assertEqual(invented_check.status, FAILED)
        self.assertIn("9.9", invented_check.reason)

    def test_an_outline_head_printed_without_a_space_is_kept(self) -> None:
        structure = PageStructure(
            pdf_page=44,
            elements=(
                PageElement("e1", "paragraph", 1, "๗.ชาลิยสูตร", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="detected",
        )
        kept = validate_translation(
            structure,
            TranslationDraft(text="7. Jāliya Sutta", form="prose"),
        )
        invented = validate_translation(
            structure,
            TranslationDraft(text="8. Jāliya Sutta", form="prose"),
        )
        self.assertFalse(any(check.code == "incorrect_number" for check in kept.checks))
        invented_check = next(check for check in invented.checks if check.code == "incorrect_number")
        self.assertEqual(invented_check.status, FAILED)
        self.assertIn("8", invented_check.reason)

    def test_an_ellipsis_printed_in_thai_is_kept(self) -> None:
        structure = PageStructure(
            pdf_page=33,
            elements=(
                PageElement("e1", "paragraph", 1, "กล่าวไว้ตอนหนึ่งว่า “...เมื่อเขาแบ่ง", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="detected",
        )
        kept = validate_translation(
            structure,
            TranslationDraft(text='A passage says: “…when they divided', form="prose"),
        )
        added = validate_translation(
            structure,
            TranslationDraft(text='A passage says: “…when they divided... and later...', form="prose"),
        )
        self.assertFalse(any(check.code == "unwanted_ellipsis" for check in kept.checks))
        self.assertTrue(any(check.code == "unwanted_ellipsis" and check.status == FAILED for check in added.checks))

    def test_a_question_with_a_footnote_mark_is_not_a_merged_heading(self) -> None:
        structure = PageStructure(
            pdf_page=146,
            elements=(
                PageElement("e1", "paragraph_marker", 1, "[๒๑๓]", "213", 1, "high", "marker"),
                PageElement("e2", "paragraph", 2, "มหาบพิตร ภิกษุชื่อว่ารักษาทวารในอินทรีย์อย่างไร", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="detected",
        )
        text = (
            "[213]\n"
            "Great King, how is a bhikkhu one who guards the doors of the faculties?¹\n"
            "Here, when a bhikkhu sees a form with the eye, he does not grasp the sign."
        )
        result = validate_translation(structure, TranslationDraft(text=text, form="prose"))
        self.assertFalse(any(check.code == "heading_merged" for check in result.checks))

    def test_a_marked_question_is_not_a_merged_heading(self) -> None:
        structure = PageStructure(
            pdf_page=165,
            elements=(
                PageElement("e1", "paragraph_marker", 1, "[๒๖๕]", "265", 1, "high", "marker"),
                PageElement("e2", "paragraph", 2, "พระผู้มีพระภาคตรัสถามว่า", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="detected",
        )
        text = (
            "[265] The Blessed One asked, “Ambaṭṭha, what wrong have the Sakyans done to you?”\n"
            "The brahmin youth Ambaṭṭha answered."
        )
        result = validate_translation(structure, TranslationDraft(text=text, form="prose"))
        self.assertFalse(any(check.code == "heading_merged" for check in result.checks))

    def test_a_spaced_paragraph_marker_printed_in_thai_is_kept(self) -> None:
        structure = PageStructure(
            pdf_page=6,
            elements=(
                PageElement("e1", "paragraph", 1, "[๒ ]\nพระพุทธศาสนา", None, 1, "high", "body"),
            ),
            warnings=(),
            detection_status="detected",
        )
        kept = validate_translation(
            structure,
            TranslationDraft(text="[2]\nBuddhism and the royal kingdom.", form="prose"),
        )
        invented = validate_translation(
            structure,
            TranslationDraft(text="[9]\nBuddhism and the royal kingdom.", form="prose"),
        )
        self.assertFalse(any(check.code == "unsupported_numbering" for check in kept.checks))
        invented_check = next(check for check in invented.checks if check.code == "unsupported_numbering")
        self.assertEqual(invented_check.status, FAILED)
        self.assertIn("[9]", invented_check.reason)

    def test_a_count_of_kinds_is_not_a_missing_footnote(self) -> None:
        structure = PageStructure(
            pdf_page=14,
            elements=(
                PageElement(
                    "e1",
                    "footnote",
                    1,
                    "๒ อย่าง คือ (๑) ทูลถามเพื่อขอความรู้",
                    "2",
                    1,
                    "high",
                    "footnote",
                ),
            ),
            warnings=(),
            detection_status="detected",
        )
        kept = validate_translation(
            structure,
            TranslationDraft(text="It has two important characteristics.", form="prose"),
        )
        dropped = validate_translation(
            structure,
            TranslationDraft(text="It has important characteristics.", form="prose"),
        )
        self.assertFalse(any(check.code == "footnote" and check.status == FAILED for check in kept.checks))
        self.assertTrue(any(check.code == "footnote" and check.status == FAILED for check in dropped.checks))

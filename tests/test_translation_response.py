"""Parse a fake structured response into a TranslationDraft.

No model is called. Existing page 77 output files are not opened for writing.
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

from page_structure import PageElement, PageStructure  # noqa: E402
from translation_package import assemble_translation_package  # noqa: E402
from translation_prompt import parse_structured_draft  # noqa: E402
from translation_validator import (  # noqa: E402
    FAILED,
    PASS,
    CompletionMetadata,
    validate_translation,
)


EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
PAGE_77_CONTEXT_PATH = (
    PROJECT_ROOT / "data" / "output" / "context_tests" / "page_0077" / "context.json"
)
PROTECTED_PATHS = (
    EXTRACTED_PAGES_PATH,
    PAGE_77_CONTEXT_PATH,
    PROJECT_ROOT / "data" / "output" / "request_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_text_files" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
)


def _snapshot(paths: tuple[Path, ...]) -> dict[Path, tuple[int, int] | None]:
    found: dict[Path, tuple[int, int] | None] = {}
    for path in paths:
        if not path.is_file():
            found[path] = None
            continue
        stat = path.stat()
        found[path] = (stat.st_size, stat.st_mtime_ns)
    return found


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
    return "Body paragraph."


def _payload(structure: PageStructure, blocks: list[dict] | None = None) -> str:
    if blocks is None:
        blocks = [
            {"element_id": element.element_id, "kind": element.kind, "text": _english(element)}
            for element in structure.elements
        ]
    return json.dumps(
        {"pdf_page": structure.pdf_page, "form": "structured", "blocks": blocks, "uncertainties": []},
        ensure_ascii=False,
    )


class StructuredResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not EXTRACTED_PAGES_PATH.is_file() or not PAGE_77_CONTEXT_PATH.is_file():
            raise unittest.SkipTest("Missing page 77 fixtures")
        pages = json.loads(EXTRACTED_PAGES_PATH.read_text(encoding="utf-8"))
        by_page = {int(page["page"]): page.get("text") or "" for page in pages}
        context = json.loads(PAGE_77_CONTEXT_PATH.read_text(encoding="utf-8"))
        cls.package = assemble_translation_package(77, by_page[77], context)
        cls.structure = cls.package.structure
        cls.before = _snapshot(PROTECTED_PATHS)

    def tearDown(self) -> None:
        self.assertEqual(_snapshot(PROTECTED_PATHS), self.before)

    def test_a_complete_json_draft_passes_the_validator(self) -> None:
        parsed = parse_structured_draft(_payload(self.structure))
        self.assertIsNone(parsed.error)
        draft = parsed.draft
        self.assertEqual(
            [block.element_id for block in draft.blocks],
            [element.element_id for element in self.structure.elements],
        )
        result = validate_translation(self.structure, draft)
        self.assertEqual(result.status, PASS)
        self.assertFalse(result.certifies_semantic_accuracy)

    def test_a_missing_element_fails_validation(self) -> None:
        kept = [
            {"element_id": element.element_id, "kind": element.kind, "text": _english(element)}
            for element in self.structure.elements
            if element.kind != "paragraph_marker"
        ]
        parsed = parse_structured_draft(_payload(self.structure, kept))
        self.assertIsNone(parsed.error)
        result = validate_translation(self.structure, parsed.draft)
        self.assertEqual(result.status, FAILED)
        self.assertTrue(any(check.code == "paragraph_marker" for check in result.checks))

    def test_an_extra_element_fails_validation(self) -> None:
        blocks = [
            {"element_id": element.element_id, "kind": element.kind, "text": _english(element)}
            for element in self.structure.elements
        ]
        blocks.append({"element_id": "e999", "kind": "paragraph", "text": "Not on this page."})
        parsed = parse_structured_draft(_payload(self.structure, blocks))
        result = validate_translation(self.structure, parsed.draft)
        self.assertEqual(result.status, FAILED)
        self.assertTrue(any(check.code == "unexpected_element" for check in result.checks))

    def test_required_fields_and_broken_json_do_not_become_a_draft(self) -> None:
        missing_text = json.dumps(
            {"form": "structured", "blocks": [{"element_id": "e1", "kind": "heading"}]}
        )
        parsed = parse_structured_draft(missing_text)
        self.assertIsNone(parsed.draft)
        self.assertIn("text", parsed.error)
        complete = _payload(self.structure)
        truncated = parse_structured_draft(complete[: max(1, len(complete) // 2)])
        self.assertIsNone(truncated.draft)
        self.assertIn("not complete JSON", truncated.error)
        wrapped = parse_structured_draft("Here is the translation:\n" + complete)
        self.assertIsNone(wrapped.draft)
        self.assertIn("not complete JSON", wrapped.error)

    def test_a_truncated_completion_fails_even_when_the_json_parses(self) -> None:
        parsed = parse_structured_draft(_payload(self.structure))
        result = validate_translation(
            self.structure,
            parsed.draft,
            completion=CompletionMetadata(truncated=True),
        )
        self.assertEqual(result.status, FAILED)
        self.assertTrue(any(check.code == "truncated" for check in result.checks))

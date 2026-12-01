"""Lean Flash-Lite experiment checks.

Clients are fakes. No Gemini call is made. Page 77 and the production
translation folders are not written.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemini_flash_lite_experiment import (  # noqa: E402
    BLOCKED_OUTPUT_ROOTS,
    MODEL_ID,
    PAGES,
    execute_page,
    prepare_page,
)
from lean_prompt import build_lean_prompt  # noqa: E402
from page_context import build_page_context  # noqa: E402
from translation_package import (  # noqa: E402
    NONE,
    NO_APPROVED_ENGLISH,
    READY,
    TranslationPackage,
    assemble_translation_package,
)
EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
PROTECTED_PATHS = (
    EXTRACTED_PAGES_PATH,
    PROJECT_ROOT / "data" / "output" / "context_tests" / "page_0077" / "context.json",
    PROJECT_ROOT / "data" / "output" / "context_tests" / "page_0077" / "context.json.bak",
    PROJECT_ROOT / "data" / "output" / "request_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_text_files" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
    PROJECT_ROOT / "data" / "output" / "gemini_tests" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "gemini_tests" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "gemini_tests" / "page_0077.pdf",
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


def _prose(package: dict) -> str:
    lines: list[str] = []
    for element in package["structure"]["elements"]:
        kind = element["kind"]
        number = element.get("number") or ""
        text = element.get("text") or ""
        if kind == "paragraph_marker":
            lines.append(f"[{number}]")
        elif kind == "numbered_item":
            lines.append(f"{number}. A numbered item.")
        elif kind == "footnote":
            lines.append(f"{number} A footnote.")
        elif kind == "printed_page_number":
            lines.append(number)
        elif kind in {"opening_fragment", "closing_fragment"}:
            lines.append("]" if "]" in text and "[" not in text else "[")
        else:
            lines.append("English line.")
    return "\n".join(lines)


def _response(text: str, secret: str = "") -> dict:
    return {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": text + secret}]},
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 40,
            "thoughtsTokenCount": 0,
            "totalTokenCount": 140,
        },
    }


class FakeGemini:
    def __init__(self, text: str, secret: str = "") -> None:
        self.text = text
        self.secret = secret
        self.calls = 0
        self.body = None

    def generate(self, body):
        self.calls += 1
        self.body = body
        return _response(self.text, self.secret)


class LeanExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not EXTRACTED_PAGES_PATH.is_file():
            raise unittest.SkipTest("Missing extracted pages")
        cls.before = _snapshot(PROTECTED_PATHS)

    def tearDown(self) -> None:
        self.assertEqual(_snapshot(PROTECTED_PATHS), self.before)

    def test_three_pages_are_prepared_without_a_client(self) -> None:
        with self._root() as root:
            for page in PAGES:
                result = prepare_page(page, experiment_root=root)
                self.assertEqual(result.status, "prepared")
                self.assertFalse(result.called_model)
                self.assertTrue((result.page_dir / "package.json").is_file())
                self.assertTrue((result.page_dir / "prompt.json").is_file())
                self.assertFalse((result.page_dir / "response.json").exists())
            with self.assertRaises(FileExistsError):
                prepare_page(78, experiment_root=root)

    def test_prompt_contains_the_thai_source_once_and_only_approved_english(self) -> None:
        with self._root() as root:
            for page in PAGES:
                prepare_page(page, experiment_root=root)
                prompt = json.loads((root / f"page_{page:04d}" / "prompt.json").read_text(encoding="utf-8"))
                package = json.loads((root / f"page_{page:04d}" / "package.json").read_text(encoding="utf-8"))
                source = package["source_thai"]
                combined = prompt["system_prompt"] + "\n" + prompt["user_prompt"]
                self.assertEqual(combined.count(source), 1)
                self.assertNotIn(source, prompt["system_prompt"])
                self.assertEqual(prompt["model"], MODEL_ID)
                self.assertEqual(prompt["pricing"], "standard")
                self.assertFalse(prompt["batch"])
                self.assertEqual(prompt["thinking"]["thinkingLevel"], "minimal")
                self.assertFalse(prompt["thinking"]["fully_disabled"])
                self.assertFalse(prompt["structured_parser_used"])
                self.assertFalse(prompt["neighbor_text_included"])
                self.assertNotIn("temperature", prompt["request"]["generationConfig"])
                self.assertEqual(
                    prompt["request"]["generationConfig"]["thinkingConfig"]["thinkingLevel"],
                    "minimal",
                )
                for pair in (
                    ("พระผู้มีพระภาค", "the Blessed One"),
                    ("ภิกษุ", "bhikkhu"),
                    ("ปริพาชก", "wanderer"),
                ):
                    self.assertIn(f"{pair[0]} = {pair[1]}", prompt["user_prompt"])
                self.assertEqual(
                    prompt["approved_reference_ids"],
                    [reference["id"] for reference in package["supporting_references"]],
                )
                for reference in package["supporting_references"]:
                    self.assertIn(f"[{reference['id']}]", prompt["user_prompt"])
                    if reference["display_english"]:
                        self.assertIn(reference["display_english"], prompt["user_prompt"])
                self._assert_unapproved_text_stays_out(page, source, combined)
                self.assertNotIn("x-goog-api-key", json.dumps(prompt))
                self.assertGreater(prompt["estimate"]["estimated_input_tokens"], 0)
                self._assert_layout_uses_detected_kinds(page, prompt["user_prompt"])
                self.assertIn(
                    "Translate every heading and every fragment into English.",
                    prompt["user_prompt"],
                )
                self.assertIn(
                    "Sutta Piṭaka Dīghanikāya Sīlakkhandhavagga",
                    prompt["user_prompt"],
                )
                self.assertIn("Do not add an ellipsis", prompt["user_prompt"])
                self.assertIn("พรหมทัต = Brahmadatta", prompt["user_prompt"])
                self.assertIn(
                    "If a sentence is split across printed pages, translate only the words on this page and stop.",
                    prompt["system_prompt"],
                )

    def test_mocked_response_is_validated_as_prose_and_does_not_use_the_json_parser(self) -> None:
        with self._root() as root:
            prepare_page(79, experiment_root=root)
            package = json.loads((root / "page_0079" / "package.json").read_text(encoding="utf-8"))
            client = FakeGemini(_prose(package))
            experiment_source = (SRC_DIR / "gemini_flash_lite_experiment.py").read_text(encoding="utf-8")
            self.assertNotIn("parse_structured_draft", experiment_source)
            held = execute_page(79, client, send=False, experiment_root=root)
            self.assertEqual(held.status, "not_sent")
            self.assertEqual(client.calls, 0)
            result = execute_page(79, client, send=True, experiment_root=root)
            self.assertEqual(client.calls, 1)
            self.assertEqual(result.status, "structural_review")
            validation = json.loads((root / "page_0079" / "validation.json").read_text(encoding="utf-8"))
            self.assertEqual(validation["status"], "REVIEW_REQUIRED")
            self.assertFalse(validation["certifies_semantic_accuracy"])
            self.assertTrue(validation["prose_validation"])
            draft = json.loads((root / "page_0079" / "draft.json").read_text(encoding="utf-8"))
            self.assertEqual(draft["form"], "prose")
            self.assertIsNone(draft["blocks"])
            self.assertFalse(draft["accepted_translation"])
            response = json.loads((root / "page_0079" / "response.json").read_text(encoding="utf-8"))
            self.assertEqual(response["usage"]["promptTokenCount"], 100)
            self.assertEqual(response["model"], MODEL_ID)
            with self.assertRaises(FileExistsError):
                execute_page(79, client, send=True, experiment_root=root)

    def test_a_secret_in_the_response_is_not_saved(self) -> None:
        secret = "test-key-not-real"
        with self._root() as root:
            prepare_page(80, experiment_root=root)
            package = json.loads((root / "page_0080" / "package.json").read_text(encoding="utf-8"))
            client = FakeGemini(_prose(package), secret=secret)
            with patch.dict(os.environ, {"GEMINI_API_KEY": secret}):
                execute_page(80, client, send=True, experiment_root=root)
            saved = (root / "page_0080" / "response.json").read_text(encoding="utf-8")
            draft = (root / "page_0080" / "draft.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, saved)
            self.assertNotIn(secret, draft)
            self.assertIn("[redacted]", saved)

    def test_a_thai_copy_fails_even_when_the_numbers_match(self) -> None:
        with self._root() as root:
            prepare_page(81, experiment_root=root)
            package = json.loads((root / "page_0081" / "package.json").read_text(encoding="utf-8"))
            client = FakeGemini(package["source_thai"])
            result = execute_page(81, client, send=True, experiment_root=root)
            self.assertEqual(result.status, "failed")
            validation = json.loads((root / "page_0081" / "validation.json").read_text(encoding="utf-8"))
            self.assertEqual(validation["status"], "FAILED")
            self.assertIn("untranslated_thai", [check["code"] for check in validation["checks"]])

    def test_rejected_pages_and_legacy_directories_are_not_written(self) -> None:
        with self._root() as root:
            for page in (77, 92):
                with self.assertRaises(ValueError):
                    prepare_page(page, experiment_root=root)
            for blocked in BLOCKED_OUTPUT_ROOTS:
                with self.assertRaises(ValueError):
                    prepare_page(78, experiment_root=blocked)
    def _assert_unapproved_text_stays_out(self, page: int, source: str, prompt: str) -> None:
        context = build_page_context(page)
        included = {
            (record.get("english") or "")
            for record in context["references"]["included"]
        }
        approved_blob = "\n".join(included)
        for bucket in ("withheld", "context_only", "unresolved"):
            for record in context["references"][bucket]:
                english = record.get("english") or ""
                if len(english) < 40 or english in approved_blob or english in source:
                    continue
                self.assertNotIn(english, prompt, msg=f"{record.get('id')} leaked into page {page}")
                pali = record.get("pali") or ""
                if len(pali) >= 40 and pali not in source:
                    self.assertNotIn(pali, prompt)
        for record in context["references"]["included"]:
            pali = record.get("pali") or ""
            if len(pali) >= 24 and pali not in source:
                self.assertNotIn(pali, prompt)
            original = record.get("english") or ""
            numbering = record.get("bilara_numbering_not_printed")
            if (
                record.get("reproduce_bilara_numbering") is False
                and isinstance(numbering, str)
                and original.startswith(numbering)
                and len(original) > len(numbering)
                and original[len(numbering)].isspace()
            ):
                self.assertNotIn(original, prompt)
        previous = (context.get("neighbor_context") or {}).get("previous_page") or {}
        previous_thai = previous.get("thai") or ""
        for line in previous_thai.splitlines():
            line = line.strip()
            if len(line) >= 20 and line not in source:
                self.assertNotIn(line, prompt)
                break
        if page == 79:
            self.assertNotIn("2.2. The Middle Section on Ethics", prompt)
            self.assertIn("The Middle Section on Ethics", prompt)

    def _assert_layout_uses_detected_kinds(self, page: int, user_prompt: str) -> None:
        layout = user_prompt.split("Approved English references", 1)[0]
        self.assertIn("Print the opening block, then the body, then the footnotes.", layout)
        if page == 78:
            page_number = layout.index("printed_page_number 4")
            body = layout.index("paragraph_marker [9]")
            notes = layout.index("footnote ¹")
            self.assertLess(page_number, body)
            self.assertLess(body, notes)
            self.assertEqual(layout.count("printed_page_number 4"), 1)
            self.assertIn("paragraph_marker [10]", layout)
            self.assertIn("numbered_item 8.", layout)
            opening = layout.split("Opening, each on its own line:", 1)[1].split("Body, in this order", 1)[0]
            body = layout.split("Body, in this order", 1)[1].split("Footnotes at the end", 1)[0]
            self.assertIn("numbered_item 4.", body)
            self.assertNotIn("numbered_item 4.", opening)
            self.assertIn("Keep each citation on its own footnote.", user_prompt)
            self.assertIn("including any citation printed in that Thai footnote", user_prompt)

    def test_prompt_forbids_unsupported_bracketed_additions(self) -> None:
        package = TranslationPackage(
            pdf_page=1,
            status=READY,
            source_thai="มื้อเดียว",
            structure=None,
            supporting_references=(),
            reference_support=NONE,
            mapping_status=NO_APPROVED_ENGLISH,
            separated_context=None,
            conditions=(),
        )
        prompt = build_lean_prompt(package)
        text = prompt.system_prompt + "\n" + prompt.user_prompt
        self.assertIn("Translate only meaning supported by the Thai source.", text)
        self.assertIn("even when they seem culturally or contextually reasonable", text)
        self.assertIn("Do not use square brackets to insert implied words", text)
        self.assertIn('มื้อเดียว means "one meal."', text)
        self.assertIn('Do not expand it to "one meal [a day]"', text)
        self.assertIn("A Thai footnote marker such as ๑ attached to a word is a footnote reference", text)
        self.assertIn("Render it as a superscript such as ¹.", text)
        self.assertEqual(prompt.user_prompt.count("มื้อเดียว"), 2)

    def test_page_77_page_number_stays_with_the_opening(self) -> None:
        pages = json.loads(EXTRACTED_PAGES_PATH.read_text(encoding="utf-8"))
        thai = next(page["text"] for page in pages if int(page["page"]) == 77)
        package = assemble_translation_package(77, thai, build_page_context(77))
        prompt = build_lean_prompt(package)
        layout = prompt.user_prompt.split("Approved English references", 1)[0]
        self.assertLess(layout.index("printed_page_number 3"), layout.index("paragraph_marker [6]"))
        self.assertEqual(layout.count("printed_page_number 3"), 1)
        self.assertEqual(prompt.user_prompt.count(thai), 1)

    def _root(self):
        return _TemporaryRoot()


class SampleProblemEllipsisTests(unittest.TestCase):
    def test_an_ellipsis_the_thai_page_prints_is_not_a_problem(self) -> None:
        from gemini_flash_lite_experiment import _sample_problem

        thai = "เพราะภพเป็นปัจจัย ชาติจึงมี ...\nเพราะอุปาทานเป็นปัจจัย ภพจึงมี ..."
        english = "With becoming as condition, birth arises ...\nWith clinging as condition, becoming arises ..."
        self.assertIsNone(_sample_problem(thai, english, "STOP"))

    def test_an_ellipsis_the_thai_page_does_not_print_is_a_problem(self) -> None:
        from gemini_flash_lite_experiment import _sample_problem

        self.assertIn("ellipsis", _sample_problem("ภิกษุทั้งหลาย", "Bhikkhus ...", "STOP"))


class _TemporaryRoot:
    def __enter__(self) -> Path:
        import tempfile

        self._directory = tempfile.TemporaryDirectory()
        return Path(self._directory.name)

    def __exit__(self, *_args) -> None:
        self._directory.cleanup()


if __name__ == "__main__":
    unittest.main()

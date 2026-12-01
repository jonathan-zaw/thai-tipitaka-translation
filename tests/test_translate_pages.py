"""Coverage checks for a printed page."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import translate_pages  # noqa: E402
from translate_pages import (  # noqa: E402
    build_request,
    discard_translation,
    footnote_numbers,
    missing_parts,
    paragraph_marks,
    repeated_phrase,
    save_page,
    trim_repeated_tail,
)


class TranslatePagesTests(unittest.TestCase):
    def test_marks_and_footnotes_from_a_printed_page(self) -> None:
        thai = (
            "[๙] ข้อที่สี่\n"
            "๑๐. ข้อที่สิบ\n"
            "๑๔. ข้อที่สิบสี่๒\n"
            "๑ เวลาวิกาลหมายถึงหลังเที่ยง\n"
            "๒ ธัญญาหารดิบหมายถึงข้าวเปลือก\n"
            "๔\n"
        )
        self.assertEqual(paragraph_marks(thai), ["[9]"])
        self.assertEqual(footnote_numbers(thai), ["1", "2"])

    def test_complete_english_has_nothing_missing(self) -> None:
        thai = "[๙] ข้อความ\n๑ เชิงอรรถ\n"
        english = "[9] The passage.\n\n1 The footnote."
        self.assertEqual(missing_parts(thai, english), [])

    def test_missing_paragraph_and_footnote_are_reported(self) -> None:
        thai = "[๙] ข้อความ\n[๑๐] อีกข้อ\n๑ เชิงอรรถหมายถึงคำอธิบาย\n"
        english = "[9] Only the first paragraph."
        self.assertEqual(missing_parts(thai, english), ["[10]", "footnote 1"])

    def test_a_phrase_said_three_times_is_cut(self) -> None:
        phrase = "playing with a dice"
        text = ("The Buddha spoke. " + (phrase + ", ") * 6).strip()
        found = repeated_phrase(text)
        self.assertIsNotNone(found)
        self.assertLess(trim_repeated_tail(text, found or ""), text)

    def test_a_failed_pdf_is_removed_from_every_output_folder(self) -> None:
        page = 133
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(translate_pages, "OUTPUT_DIR", root):
                paths = (
                    root / "request_json_files" / f"page_{page:04d}.json",
                    root / "translation_json_files" / f"page_{page:04d}.json",
                    root / "translation_text_files" / f"page_{page:04d}.txt",
                    root / "translation_pdf_files" / f"page_{page:04d}.pdf",
                )
                for path in paths:
                    path.parent.mkdir(parents=True)
                    path.write_text("old", encoding="utf-8")
                record = build_request(page, "[๑] ข้อความ", "qwen3:8b")
                with patch.object(
                    translate_pages,
                    "write_translation_pdf",
                    side_effect=ValueError("The PDF font dropped characters '“”'."),
                ):
                    error = save_page(page, record, "[1] The passage.", {"done_reason": "stop"})
                self.assertIsNotNone(error)
                for path in paths:
                    self.assertFalse(path.exists())

    def test_discard_clears_a_repeated_page(self) -> None:
        page = 142
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(translate_pages, "OUTPUT_DIR", root):
                text_path = root / "translation_text_files" / f"page_{page:04d}.txt"
                request_path = root / "request_json_files" / f"page_{page:04d}.json"
                text_path.parent.mkdir(parents=True)
                request_path.parent.mkdir(parents=True)
                text_path.write_text("playing with a dice", encoding="utf-8")
                request_path.write_text("{}", encoding="utf-8")
                discard_translation(page)
                self.assertFalse(text_path.exists())
                self.assertFalse(request_path.exists())

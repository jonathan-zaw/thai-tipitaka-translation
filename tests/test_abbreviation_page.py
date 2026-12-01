"""Abbreviation tables: romanized Pali, column cells, anchored headings.

No model is called. The fixtures are Volume 10 PDF page 73 (printed folio
[69]) and Volume 9 PDF page 61. A Roman spelling of Thai-script Pali is
a spelling, not a translation, and a page marked complete still needs the
remaining checks. A written file is temporary.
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

import pymupdf  # noqa: E402

from draft_renderer_link import (  # noqa: E402
    _anchored_headings,
    _draft_spellings,
    _exact_romanization,
    _near_romanization,
)
from gemini_batch_sample import VOLUME_10_PDF, VOLUME_10_ROOT  # noqa: E402
from page_layout import DEFAULT_PDF_PATH  # noqa: E402
from page_pdf_route import CONFIRMED_ROUTE, load_classification_by_page, write_routed_page  # noqa: E402


_V9_DRAFTS = PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts"
_V9_EXTRACTED = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
_V9_CLASSES = PROJECT_ROOT / "data" / "output" / "page_classification.json"
_V10_DRAFTS = VOLUME_10_ROOT / "drafts"
_V10_EXTRACTED = VOLUME_10_ROOT / "extracted_pages.json"
_V10_CLASSES = VOLUME_10_ROOT / "page_classification.json"


def _record(pdf: Path, drafts: Path, extracted: Path, classes: Path, page: int, destination: Path):
    thai = next(
        item["text"]
        for item in json.loads(extracted.read_text(encoding="utf-8"))
        if int(item["page"]) == page
    )
    draft_path = drafts / f"page_{page:04d}.json"
    before = draft_path.read_bytes()
    english = json.loads(before.decode("utf-8"))["text"]
    record = write_routed_page(
        destination,
        english,
        pdf_page=page,
        source_thai=thai,
        pdf_path=pdf,
        extracted_pages_path=extracted,
        classification=load_classification_by_page(classes)[page],
    )
    if draft_path.read_bytes() != before:
        raise AssertionError("The saved draft changed")
    return record


def _cells(record) -> list[tuple[str, ...]]:
    return [tuple(row.cells) for row in record.render.rows if row.kind == "columns"]


class AbbreviationPageTests(unittest.TestCase):
    def test_volume_10_page_73_has_english_in_every_cell(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            record = _record(VOLUME_10_PDF, _V10_DRAFTS, _V10_EXTRACTED, _V10_CLASSES, 73, Path(folder) / "p73.pdf")
            self.assertEqual(record.route, CONFIRMED_ROUTE)
            self.assertFalse(record.model_called)
            self.assertFalse(record.certifies_semantic_accuracy)
            self.assertEqual(record.render.status, "rendered")
            self.assertFalse(any(row.kind == "banner" for row in record.render.rows))
            rows = {cells[0]: cells[1:] for cells in _cells(record)}
            # An exact romanization equals one draft spelling.
            self.assertEqual(rows["เนตฺติ."][0], "Nettipakaraṇa")
            self.assertEqual(rows["วิ.นิจฺฉย."][0], "Vinayavinicchaya")
            self.assertEqual(rows["มูลสิกฺขา"][0], "Mūlasikkhā")
            # A printed spelling a letter or two away from one draft spelling.
            self.assertEqual(rows["อภิ.สงฺ."][1], "Dhammasaṅgaṇīpāḷi")
            self.assertEqual(rows["อภิ.ป."][0], "Abhidhammapiṭaka")
            self.assertEqual(rows["วิ.สงฺคห. "][0], "Vinayasaṅgahāṭṭhakathā")
            self.assertEqual(rows["อุตฺตรวิ."][0], "Uttaravinicchaya")
            self.assertEqual(rows["ขุทฺทสิกฺขา "][0], "Khuddasikkhā")
            shown = [cell for cells in rows.values() for cell in cells]
            self.assertFalse(any(cell.startswith("[untranslated]") for cell in shown))
            self.assertFalse(any(any("\u0e00" <= char <= "\u0e7f" for char in cell) for cell in shown))
            near = [flag for flag in record.draft_flags if flag.code == "approximate_romanization"]
            exact = [flag for flag in record.draft_flags if flag.code == "romanized_description"]
            self.assertGreaterEqual(len(near), 8)
            self.assertTrue(exact)
            self.assertTrue(all("not a translation" in flag.detail for flag in near + exact))
            self.assertTrue(all("letter(s)" in flag.detail for flag in near))

    def test_volume_10_page_73_vi_a_row_keeps_four_source_columns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            record = _record(VOLUME_10_PDF, _V10_DRAFTS, _V10_EXTRACTED, _V10_CLASSES, 73, Path(folder) / "p73.pdf")
            row = next(cells for cells in _cells(record) if cells[0] == "วิ.อ.")
            self.assertEqual(
                row[1:],
                (
                    "Vinayapiṭaka",
                    "Samantapāsādikā",
                    "Pārājikakaṇḍa-Saṅghādisesādi-Mahāvaggādiaṭṭhakathā",
                ),
            )

    def test_volume_10_page_73_headings_are_centered_english(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p73.pdf"
            record = _record(VOLUME_10_PDF, _V10_DRAFTS, _V10_EXTRACTED, _V10_CLASSES, 73, path)
            headings = [row.left for row in record.render.rows if row.kind == "centered_heading"]
            self.assertEqual(
                headings,
                ["The Abhidhamma Piṭaka", "Special Treatises", "Commentaries on the Vinaya Piṭaka"],
            )
            anchored = [flag for flag in record.draft_flags if flag.code == "anchored_heading"]
            self.assertEqual(len(anchored), 3)
            document = pymupdf.open(path)
            try:
                self.assertEqual(document.page_count, 1)
                page = document[0]
                for heading in headings:
                    words = page.search_for(heading)
                    self.assertTrue(words, heading)
                    middle = (words[0].x0 + words[0].x1) / 2
                    self.assertAlmostEqual(middle, page.rect.width / 2, delta=60)
            finally:
                document.close()

    def test_a_heading_needs_the_printed_order(self) -> None:
        class _Package:
            source_line_ids = ("l1",)
            continuation_line_ids: tuple[str, ...] = ()
            unresolved_lines: tuple = ()

        self.assertEqual(_anchored_headings(_Package(), ["x"], {}, set(), ()), {})

    def test_volume_9_page_61_row_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            record = _record(DEFAULT_PDF_PATH, _V9_DRAFTS, _V9_EXTRACTED, _V9_CLASSES, 61, Path(folder) / "p61.pdf")
            row = next(cells for cells in _cells(record) if cells[0] == "วิ.อ.")
            self.assertEqual(len(row), 4)
            self.assertEqual(row[3], "Mahavaggadi-atthakatha")
            self.assertFalse(any(flag.code == "romanized_description" for flag in record.draft_flags))

    def test_a_romanization_needs_exactly_one_draft_spelling(self) -> None:
        spellings = _draft_spellings("Nettipakaraṇa\nวินยปิฏก")
        self.assertEqual(spellings, {"nettipakaraṇa": {"Nettipakaraṇa"}})
        self.assertEqual(_exact_romanization("เนตฺติปกรณ", {"nettipakaraṇa": {"Nettipakaraṇa"}}), "Nettipakaraṇa")
        self.assertEqual(_exact_romanization("เนตฺติปกรณ", {"nettipakaraṇa": {"Nettipakaraṇa", "Nettipakaraṇā"}}), None)
        self.assertEqual(_exact_romanization("เนตฺติปกรณ", {}), None)
        self.assertEqual(_exact_romanization("", {"": {"x"}}), None)

    def test_a_near_romanization_must_be_close_unique_and_isolated(self) -> None:
        near = {"khuddasikkhā": {"Khuddasikkhā"}, "mūlasikkhā": {"Mūlasikkhā"}}
        # ขุทฺทสิกขา drops one virama, so it is one letter from the first spelling only.
        self.assertEqual(_near_romanization("ขุทฺทสิกขา", near), ("Khuddasikkhā", 1))
        # Two draft spellings that close leave the cell open.
        crowded = {"khuddasikkhā": {"Khuddasikkhā"}, "khuddasikkhaa": {"Khuddasikkhaa"}}
        self.assertEqual(_near_romanization("ขุทฺทสิกขา", crowded), None)
        # A spelling far from every draft line stays open.
        self.assertEqual(_near_romanization("ขุทฺทสิกขา", {"nettipakaraṇa": {"Nettipakaraṇa"}}), None)
        self.assertEqual(_near_romanization("ขุทฺทสิกขา", {}), None)
        # A very short key is never matched by distance.
        self.assertEqual(_near_romanization("ก", {"ka": {"Ka"}}), None)


if __name__ == "__main__":
    unittest.main()

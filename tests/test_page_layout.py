"""Tests for the Volume 9 PDF text-layer layout record.

The PDF and extracted-pages artifact are read and not rewritten.
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_layout import (  # noqa: E402
    DEFAULT_EXTRACTED_PAGES_PATH,
    DEFAULT_PDF_PATH,
    build_page_layout,
)


SAMPLE_PAGES = (5, 59, 65, 323, 387, 391)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _pdf_lines(pdf_page: int) -> list[tuple[str, tuple[str, ...]]]:
    """Text-layer lines and their words, independent of the layout reader."""
    document = pymupdf.open(DEFAULT_PDF_PATH)
    try:
        page = document[pdf_page - 1]
        words: dict[tuple[int, int], list[str]] = {}
        for word in page.get_text("words"):
            words.setdefault((int(word[5]), int(word[6])), []).append(str(word[4]))
        found: list[tuple[str, tuple[tuple[str, ...], ...]]] = []
        payload = page.get_text("dict")
        for block_index, block in enumerate(payload["blocks"]):
            if block.get("type") != 0:
                continue
            for line_index, line in enumerate(block.get("lines", [])):
                text = "".join(span.get("text", "") for span in line.get("spans", []))
                found.append((text, tuple(words.get((block_index, line_index), []))))
        return found
    finally:
        document.close()


class PageLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_PDF_PATH.is_file() or not DEFAULT_EXTRACTED_PAGES_PATH.is_file():
            raise unittest.SkipTest("Volume 9 PDF or extracted pages are not available")
        cls.extracted_digest = _sha256(DEFAULT_EXTRACTED_PAGES_PATH)
        cls.layouts = {pdf_page: build_page_layout(pdf_page) for pdf_page in (*SAMPLE_PAGES, 77)}

    @classmethod
    def tearDownClass(cls) -> None:
        if not hasattr(cls, "extracted_digest"):
            return
        digest = _sha256(DEFAULT_EXTRACTED_PAGES_PATH)
        if digest != cls.extracted_digest:
            raise AssertionError("extracted_pages.json changed while reading page layouts")

    def test_sample_pages_preserve_every_text_layer_line_and_word(self) -> None:
        for pdf_page in SAMPLE_PAGES:
            with self.subTest(pdf_page=pdf_page):
                layout = self.layouts[pdf_page]
                source = layout.lines_in_source_order()
                expected = _pdf_lines(pdf_page)
                self.assertEqual(len(source), len(expected))
                self.assertEqual([line.text for line in source], [text for text, _words in expected])
                self.assertEqual(
                    [tuple(word.text for word in line.words) for line in source],
                    [words for _text, words in expected],
                )
                self.assertEqual([line.reading_order for line in layout.lines], list(range(len(layout.lines))))
                self.assertEqual(
                    sorted(line.source_order for line in layout.lines),
                    list(range(len(layout.lines))),
                )

    def test_the_same_page_builds_the_same_record(self) -> None:
        for pdf_page in (*SAMPLE_PAGES, 77):
            with self.subTest(pdf_page=pdf_page):
                again = build_page_layout(pdf_page)
                self.assertEqual(again, self.layouts[pdf_page])
                self.assertEqual(again.as_dict(), self.layouts[pdf_page].as_dict())

    def test_page_5_preface_lines_stay_in_text_layer_order(self) -> None:
        layout = self.layouts[5]
        self.assertEqual(
            [line.text for line in layout.lines],
            [line.text for line in layout.lines_in_source_order()],
        )
        self.assertEqual(layout.reading_order_disagreements, ())
        self.assertTrue(layout.extraction_matches_pdf_text)
        self.assertIn("คำปรารภ", layout.lines[0].text)

    def test_page_59_abbreviation_columns_share_a_row(self) -> None:
        layout = self.layouts[59]
        row = _row_containing(layout, "วิ.มหา.")
        self.assertEqual(
            [line.text.strip() for line in row],
            ["วิ.มหา.", "วินยปิฏก", "มหาวิภงฺคปาลิ"],
        )
        self.assertLess(row[0].bbox[0], row[1].bbox[0])
        self.assertLess(row[1].bbox[0], row[2].bbox[0])

    def test_page_65_contents_title_shares_a_row_with_its_number(self) -> None:
        layout = self.layouts[65]
        title = _only_line(layout, "คำปรารภ")
        number = _line_on_row(layout, title.row_index, "[๑]")
        self.assertLess(title.bbox[2], number.bbox[0])
        self.assertGreater(_vertical_overlap(title.bbox, number.bbox), 0)

    def test_page_323_index_term_shares_a_row_and_a_wrap_stays_separate(self) -> None:
        layout = self.layouts[323]
        term = _only_line(layout, "กบิลพัสดุ์, กรุง")
        locator = _line_on_row(layout, term.row_index, "๒๖๕/๙๑,๒๖๖/๙๒")
        self.assertLess(term.bbox[2], locator.bbox[0])
        wrapped = _only_line(layout, "๔๗๘/๒๑๐-๒๑๑,๕๕๖/๒๔๔-๒๔๕")
        entry = _only_line(layout, "กรรม")
        self.assertNotEqual(wrapped.row_index, entry.row_index)

    def test_page_387_first_term_shares_its_row_with_the_locator(self) -> None:
        layout = self.layouts[387]
        locator = _only_line(layout, "๒๕๘/๘๙-๙๐")
        row = [line for line in layout.lines if line.row_index == locator.row_index]
        terms = [line for line in row if line.text.strip() == "คติ ๒"]
        self.assertEqual(len(terms), 1)
        term = terms[0]
        self.assertLess(term.bbox[2], locator.bbox[0])
        self.assertGreater(_vertical_overlap(term.bbox, locator.bbox), 0)
        other_terms = [
            line
            for line in layout.lines
            if line.text.strip() == "คติ ๒" and line.line_id != term.line_id
        ]
        self.assertTrue(other_terms)
        self.assertTrue(all(line.row_index != term.row_index for line in other_terms))
        self.assertTrue(
            any(item.layout_line == "๒๕๘/๘๙-๙๐" for item in layout.reading_order_disagreements)
        )

    def test_page_391_preserves_lines_without_adding_a_relationship_record(self) -> None:
        layout = self.layouts[391]
        self.assertGreater(len(layout.lines), 0)
        self.assertIn("คณะกรรมการที่ปรึกษาการแปลพระไตรปิฎก", layout.pdf_text)
        self.assertFalse(hasattr(layout, "relationships"))
        name = _only_line(layout, "สมเด็จพระพุทธชินวงศ์")
        parenthetical = _only_line(layout, "(สุวรรณ สุวณฺณโชโต)")
        self.assertNotEqual(name.row_index, parenthetical.row_index)

    def test_page_77_extracted_sutta_text_remains_unchanged(self) -> None:
        layout = self.layouts[77]
        self.assertIsNotNone(layout.extracted_text)
        self.assertIn("สูตร]", layout.extracted_text or "")
        self.assertTrue(layout.extraction_matches_pdf_text)
        self.assertEqual(layout.pdf_text.strip(), layout.extracted_text)
        self.assertEqual(layout.pdf_text_disagreements, ())
        again = build_page_layout(77)
        self.assertEqual(again.extracted_text, layout.extracted_text)
        self.assertEqual(_sha256(DEFAULT_EXTRACTED_PAGES_PATH), self.extracted_digest)


def _only_line(layout, text: str):
    found = [line for line in layout.lines if line.text.strip() == text]
    if len(found) != 1:
        raise AssertionError(f"Expected one line {text!r}, found {len(found)}")
    return found[0]


def _row_containing(layout, text: str):
    line = _only_line(layout, text)
    return [item for item in layout.lines if item.row_index == line.row_index]


def _line_on_row(layout, row_index: int, text: str):
    found = [
        line
        for line in layout.lines
        if line.row_index == row_index and line.text.strip() == text
    ]
    if len(found) != 1:
        raise AssertionError(f"Expected {text!r} on row {row_index}, found {len(found)}")
    return found[0]


def _vertical_overlap(box, other) -> float:
    return min(box[3], other[3]) - max(box[1], other[1])


if __name__ == "__main__":
    unittest.main()

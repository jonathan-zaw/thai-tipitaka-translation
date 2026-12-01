"""Preface pages 5–10. No model is called.

Source paragraphs stay intact. A draft line is paired only when it is the
same bracketed page number. Other draft lines stay visible and unpaired.
A written file is temporary.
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

from classified_pdf import (  # noqa: E402
    PREFACE_NOTE,
    preface_flow_rows,
    render_classified_page,
)
from gemini_batch_sample import VOLUME_10_PDF, VOLUME_10_ROOT  # noqa: E402
from layout_validation import validate_rendered_page  # noqa: E402
from page_classifier import FRONT_MATTER  # noqa: E402
from page_layout import DEFAULT_PDF_PATH, build_page_layout  # noqa: E402
from page_pdf_route import CURRENT_ROUTE, load_classification_by_page, write_routed_page  # noqa: E402
from page_strategy import FRONT_MATTER_STRATEGY  # noqa: E402
from translation_pdf import PAGE_WIDTH  # noqa: E402


_BOOKS = {
    9: {
        "pdf_path": DEFAULT_PDF_PATH,
        "extracted_pages_path": PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
        "classification_path": PROJECT_ROOT / "data" / "output" / "page_classification.json",
        "draft_dir": PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts",
    },
    10: {
        "pdf_path": VOLUME_10_PDF,
        "extracted_pages_path": VOLUME_10_ROOT / "extracted_pages.json",
        "classification_path": VOLUME_10_ROOT / "page_classification.json",
        "draft_dir": VOLUME_10_ROOT / "drafts",
    },
}
_DRAWN = (5, 6, 8, 10)
_NOT_PREFACE = ((9, 3), (9, 4), (9, 16), (9, 19), (10, 3), (10, 11), (10, 23), (10, 41))


def _layout(book: int, pdf_page: int):
    spec = _BOOKS[book]
    return build_page_layout(
        pdf_page,
        pdf_path=spec["pdf_path"],
        extracted_pages_path=spec["extracted_pages_path"],
    )


def _draft(book: int, pdf_page: int) -> str:
    path = _BOOKS[book]["draft_dir"] / f"page_{pdf_page:04d}.json"
    return json.loads(path.read_text(encoding="utf-8"))["text"]


def _render(book: int, pdf_page: int, english: str | None, destination: Path | None):
    return render_classified_page(
        pdf_page=pdf_page,
        category=FRONT_MATTER,
        strategy=FRONT_MATTER_STRATEGY,
        english=english,
        destination=destination,
        source_layout=_layout(book, pdf_page),
    )


def _words(page: pymupdf.Page, needle: str) -> list[tuple]:
    found = [word for word in page.get_text("words") if needle in str(word[4])]
    if not found:
        raise AssertionError(f"{needle!r} is not on the page")
    return found


class PrefaceTests(unittest.TestCase):
    texts: dict[int, dict[int, str]]
    classes: dict[int, dict[int, dict]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.texts = {}
        cls.classes = {}
        for book, spec in _BOOKS.items():
            payload = json.loads(spec["extracted_pages_path"].read_text(encoding="utf-8"))
            cls.texts[book] = {int(item["page"]): item.get("text") or "" for item in payload}
            cls.classes[book] = load_classification_by_page(spec["classification_path"])

    def test_preface_pages_keep_source_paragraphs_and_flag_the_draft(self) -> None:
        drafts = {
            (book, page): (_BOOKS[book]["draft_dir"] / f"page_{page:04d}.json").read_bytes()
            for book in (9, 10)
            for page in range(5, 11)
        }
        try:
            with tempfile.TemporaryDirectory() as folder:
                for book in (9, 10):
                    for page in _DRAWN:
                        english = _draft(book, page)
                        plain = _render(book, page, None, None)
                        path = Path(folder) / f"book{book}_page{page}.pdf"
                        linked = _render(book, page, english, path)
                        self.assertEqual(linked.note, PREFACE_NOTE, (book, page))
                        self.assertFalse(linked.translation_complete)
                        self.assertEqual(linked.status, "untranslated")
                        source_rows = [row for row in plain.rows if row.flag != "ambiguous"]
                        kept = [row for row in linked.rows if row.flag != "ambiguous"]
                        for before, after in zip(source_rows, kept, strict=True):
                            if before.kind == "page_number":
                                self.assertEqual(after.kind, "page_number")
                                continue
                            self.assertEqual(after, before)
                        ambiguous = [row for row in linked.rows if row.flag == "ambiguous"]
                        self.assertTrue(ambiguous)
                        self.assertTrue(all(row.kind == "paragraph" for row in ambiguous))
                        source_text = " ".join(row.left for row in kept)
                        for row in ambiguous:
                            self.assertNotIn(row.left, source_text)
                        paragraphs = [row for row in kept if row.kind == "paragraph"]
                        self.assertGreaterEqual(len(paragraphs), 2)
                        self.assertTrue(any(row.edges for row in paragraphs))
                        document = pymupdf.open(path)
                        try:
                            self.assertEqual(document.page_count, 1)
                            text = document[0].get_text()
                            self.assertIn("[ambiguous]", text)
                            self.assertIn("พระ", text)
                        finally:
                            document.close()
                        report = validate_rendered_page(path, english=english, route_name=CURRENT_ROUTE)
                        for name in ("page_boundaries", "word_overlap", "page_area"):
                            check = report.check(name)
                            self.assertEqual(check.status, "passed", (book, page, check.detail))
                        route_path = Path(folder) / f"route_book{book}_page{page}.pdf"
                        record = write_routed_page(
                            route_path,
                            english,
                            pdf_page=page,
                            source_thai=self.texts[book][page],
                            pdf_path=_BOOKS[book]["pdf_path"],
                            extracted_pages_path=_BOOKS[book]["extracted_pages_path"],
                            classification=self.classes[book][page],
                            previous_thai=self.texts[book].get(page - 1),
                            next_thai=self.texts[book].get(page + 1),
                        )
                        self.assertEqual(record.route, CURRENT_ROUTE)
                        self.assertFalse(record.translation_complete)
                        self.assertFalse(record.copies_source_relationships)
                        self.assertEqual(record.draft_links, ())
                        self.assertFalse(record.model_called)
                        self.assertEqual(record.render.rows, linked.rows)
                self._assert_page_five(folder)
                self._assert_page_six(folder)
                self._assert_page_ten(folder)
        finally:
            for path, payload in drafts.items():
                book, page = path
                file = _BOOKS[book]["draft_dir"] / f"page_{page:04d}.json"
                self.assertEqual(file.read_bytes(), payload)
                self.assertFalse(json.loads(payload)["accepted_translation"])

    def test_other_layouts_are_not_prefaces(self) -> None:
        for book, page in _NOT_PREFACE:
            self.assertIsNone(preface_flow_rows(_layout(book, page)), (book, page))
        for book in (9, 10):
            for page in range(5, 11):
                self.assertIsNotNone(preface_flow_rows(_layout(book, page)), (book, page))

    def _assert_page_five(self, folder: str) -> None:
        for book in (9, 10):
            linked = _render(book, 5, _draft(book, 5), None)
            headings = [row.left for row in linked.rows if row.kind == "centered"]
            self.assertIn("คำปรารภ", headings)
            self.assertFalse(any(row.left == "Preface" and row.flag != "ambiguous" for row in linked.rows))
            self.assertTrue(any(row.left == "Preface" and row.flag == "ambiguous" for row in linked.rows))
            body = [row.left for row in linked.rows if row.kind == "paragraph" and row.flag != "ambiguous"]
            self.assertTrue(any("พระไตรปิฎก" in text and "นิพพาน" in text for text in body))
            self.assertFalse(any("Tipi" in text for text in body))
            path = Path(folder) / f"book{book}_page5.pdf"
            document = pymupdf.open(path)
            try:
                page = document[0]
                title = _words(page, "คำปรารภ")
                mid = (min(word[0] for word in title) + max(word[2] for word in title)) / 2
                self.assertLess(abs(mid - PAGE_WIDTH / 2), 24)
                start = _words(page, "พระสงฆ์สาวก")
                follow = _words(page, "สังคายนา")
                self.assertGreater(min(word[0] for word in start), min(word[0] for word in follow) + 12)
            finally:
                document.close()

    def _assert_page_six(self, folder: str) -> None:
        for book in (9, 10):
            linked = _render(book, 6, _draft(book, 6), None)
            numbers = [row for row in linked.rows if row.kind == "page_number"]
            self.assertEqual([row.left for row in numbers], ["[2]"])
            body = " ".join(row.left for row in linked.rows if row.flag != "ambiguous" and row.kind == "paragraph")
            self.assertIn("พระพุทธศาสนา", body)
            self.assertNotIn("Buddhism", body)
            path = Path(folder) / f"book{book}_page6.pdf"
            document = pymupdf.open(path)
            try:
                number = _words(document[0], "[2]")
                self.assertLess(max(word[2] for word in number), PAGE_WIDTH / 2)
            finally:
                document.close()

    def _assert_page_ten(self, folder: str) -> None:
        for book in (9, 10):
            linked = _render(book, 10, _draft(book, 10), None)
            centered = [row.left for row in linked.rows if row.kind == "centered"]
            self.assertTrue(any(line.startswith("จิร") for line in centered))
            self.assertTrue(any("มหาจุฬาลงกรณราชวิทยาลัย" in line for line in centered))
            self.assertFalse(any("Cira" in row.left and row.flag != "ambiguous" for row in linked.rows))
            self.assertTrue(any("Cira" in row.left and row.flag == "ambiguous" for row in linked.rows))
            self.assertEqual([row.left for row in linked.rows if row.kind == "page_number"], ["[6]"])
            path = Path(folder) / f"book{book}_page10.pdf"
            document = pymupdf.open(path)
            try:
                page = document[0]
                hit = next(word for word in page.get_text("words") if "จิร" in str(word[4]))
                band = [word for word in page.get_text("words") if abs(float(word[1]) - float(hit[1])) <= 3]
                mid = (min(word[0] for word in band) + max(word[2] for word in band)) / 2
                self.assertLess(abs(mid - PAGE_WIDTH / 2), 30)
                self.assertGreater(min(word[0] for word in band), 80)
            finally:
                document.close()

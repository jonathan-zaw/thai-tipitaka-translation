"""Volume-title stacks on page 3 of Volumes 9 and 10. No model is called.

The fixtures are the source pages and the saved drafts. A written file is
temporary. Matching a line does not show that the English is complete.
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
    IMPRINT_NOTE,
    VOLUME_TITLE_NOTE,
    imprint_flow_rows,
    render_classified_page,
    volume_title_flow_rows,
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
        "draft_path": PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts" / "page_0003.json",
    },
    10: {
        "pdf_path": VOLUME_10_PDF,
        "extracted_pages_path": VOLUME_10_ROOT / "extracted_pages.json",
        "classification_path": VOLUME_10_ROOT / "page_classification.json",
        "draft_path": VOLUME_10_ROOT / "drafts" / "page_0003.json",
    },
}
_OCCASION = {
    9: "on the auspicious occasion of the 5th cycle birthday anniversary",
    10: "on the auspicious occasion of Her 5th cycle birthday anniversary,",
}
_KEPT = (
    "พระสุตตันตปิฎก",
    "ทีฆนิกาย",
    "พิมพ์เฉลิมพระเกียรติ",
    "สิริกิติ์",
    "สิงหาคม",
)
_NOT_PLACED = (
    "Sutta",
    "Dīghanikāya",
    "Printed in honor",
    "Queen Sirikit",
    "1992",
)
_OTHER_PAGES = ((9, 1), (9, 4), (9, 5), (9, 16), (10, 1), (10, 4), (10, 5), (10, 23), (10, 41))


def _layout(book: int, pdf_page: int):
    spec = _BOOKS[book]
    return build_page_layout(
        pdf_page,
        pdf_path=spec["pdf_path"],
        extracted_pages_path=spec["extracted_pages_path"],
    )


def _render(book: int, english: str | None, destination: Path | None):
    return render_classified_page(
        pdf_page=3,
        category=FRONT_MATTER,
        strategy=FRONT_MATTER_STRATEGY,
        english=english,
        destination=destination,
        source_layout=_layout(book, 3),
    )


def _source_lines(book: int) -> list[str]:
    layout = _layout(book, 3)
    lines = [line for line in layout.lines if line.text.strip()]
    lines.sort(key=lambda line: (line.bbox[1], line.reading_order))
    return [line.text.strip() for line in lines]


def _words(page: pymupdf.Page, needle: str) -> list[tuple]:
    found = [word for word in page.get_text("words") if needle in str(word[4])]
    if not found:
        raise AssertionError(f"{needle!r} is not on the page")
    return found


class VolumeTitleTests(unittest.TestCase):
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

    def test_only_the_occasion_line_matches_and_the_stacks_stay_centered(self) -> None:
        stamps = {spec["draft_path"]: spec["draft_path"].read_bytes() for spec in _BOOKS.values()}
        try:
            with tempfile.TemporaryDirectory() as folder:
                for book, occasion in _OCCASION.items():
                    draft_path = _BOOKS[book]["draft_path"]
                    saved = json.loads(draft_path.read_text(encoding="utf-8"))
                    english = saved["text"]
                    self.assertFalse(saved["accepted_translation"])
                    source = _source_lines(book)
                    plain = _render(book, None, None)
                    path = Path(folder) / f"book{book}_page3.pdf"
                    linked = _render(book, english, path)
                    reversed_lines = "\n".join(reversed([line for line in english.splitlines() if line.strip()]))
                    self.assertEqual(_render(book, reversed_lines, None).rows, linked.rows)
                    centered = [row for row in linked.rows if row.kind == "centered"]
                    spacers = [row for row in linked.rows if row.kind == "spacer"]
                    self.assertEqual([row.kind for row in linked.rows], ["centered", "centered", "spacer", *["centered"] * 4])
                    self.assertEqual(len(centered), 6)
                    self.assertEqual(len(spacers), 1)
                    self.assertGreater(spacers[0].edges[0], 200)
                    self.assertEqual(centered[4].left, occasion)
                    for index, line in enumerate(source):
                        if index == 4:
                            continue
                        self.assertEqual(centered[index].left, line, (book, line))
                    self.assertFalse(linked.translation_complete)
                    self.assertEqual(linked.status, "untranslated")
                    self.assertEqual(linked.note, VOLUME_TITLE_NOTE)
                    plain_centered = [row for row in plain.rows if row.kind == "centered"]
                    self.assertEqual(plain_centered[4].left, source[4])
                    document = pymupdf.open(path)
                    try:
                        self.assertEqual(document.page_count, 1)
                        page = document[0]
                        text = page.get_text()
                        self.assertIn(occasion, text)
                        for marker in _KEPT:
                            self.assertIn(marker, text, (book, marker))
                        for marker in _NOT_PLACED:
                            self.assertNotIn(marker, text, (book, marker))
                        title = _words(page, "พระสุตตันตปิฎก")
                        title_mid = (min(word[0] for word in title) + max(word[2] for word in title)) / 2
                        self.assertLess(abs(title_mid - PAGE_WIDTH / 2), 24)
                        self.assertGreater(min(word[0] for word in title), 80)
                        honor = _words(page, "พิมพ์เฉลิมพระเกียรติ")
                        nikaya = _words(page, "ทีฆนิกาย")
                        gap = min(word[1] for word in honor) - max(word[3] for word in nikaya)
                        self.assertGreater(gap, 180)
                        date = _words(page, "สิงหาคม")
                        date_mid = (min(word[0] for word in date) + max(word[2] for word in date)) / 2
                        self.assertLess(abs(date_mid - PAGE_WIDTH / 2), 24)
                    finally:
                        document.close()
                    report = validate_rendered_page(path, english=english, route_name=CURRENT_ROUTE)
                    for name in ("page_boundaries", "word_overlap", "page_area"):
                        check = report.check(name)
                        self.assertEqual(check.status, "passed", check.detail)
                    route_path = Path(folder) / f"route_book{book}_page3.pdf"
                    record = write_routed_page(
                        route_path,
                        english,
                        pdf_page=3,
                        source_thai=self.texts[book][3],
                        pdf_path=_BOOKS[book]["pdf_path"],
                        extracted_pages_path=_BOOKS[book]["extracted_pages_path"],
                        classification=self.classes[book][3],
                        previous_thai=self.texts[book].get(2),
                        next_thai=self.texts[book].get(4),
                    )
                    self.assertEqual(record.route, CURRENT_ROUTE)
                    self.assertFalse(record.translation_complete)
                    self.assertFalse(record.copies_source_relationships)
                    self.assertEqual(record.draft_links, ())
                    self.assertFalse(record.model_called)
                    self.assertFalse(record.certifies_semantic_accuracy)
                    self.assertIn(VOLUME_TITLE_NOTE, record.note)
                    self.assertEqual(record.render.rows, linked.rows)
        finally:
            for path, payload in stamps.items():
                self.assertEqual(path.read_bytes(), payload)

    def test_other_front_matter_is_not_a_volume_title(self) -> None:
        for book, pdf_page in _OTHER_PAGES:
            layout = _layout(book, pdf_page)
            self.assertIsNone(volume_title_flow_rows(layout), (book, pdf_page))
        imprint = _layout(9, 4)
        self.assertIsNotNone(imprint_flow_rows(imprint))
        rendered = render_classified_page(
            pdf_page=4,
            category=FRONT_MATTER,
            strategy=FRONT_MATTER_STRATEGY,
            source_layout=imprint,
        )
        self.assertEqual(rendered.note, IMPRINT_NOTE)
        self.assertFalse(rendered.translation_complete)

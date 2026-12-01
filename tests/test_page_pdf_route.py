"""PDF routing for confirmed non-scripture pages. No model is called.

The fixtures are existing pages. The page number is not a routing rule.
A written file does not establish that the English is complete or correct.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pymupdf  # noqa: E402

from classified_pdf import render_classified_page  # noqa: E402
from draft_renderer_link import link_saved_page  # noqa: E402
from gemini_batch_sample import (  # noqa: E402
    BOOK_9_CLASSIFICATION,
    VOLUME_10_PDF,
    VOLUME_10_ROOT,
    _batch_settings,
)
from page_layout import DEFAULT_PDF_PATH  # noqa: E402
from page_pdf_route import (  # noqa: E402
    CONFIRMED_ROUTE,
    CURRENT_ROUTE,
    REMAINING_CHECKS,
    SCRIPTURE_ROUTE,
    RouteRecord,
    load_classification_by_page,
    write_routed_page,
)
from layout_validation import validate_rendered_page  # noqa: E402
from translation_pdf import THAI_DIGITS, write_translation_pdf  # noqa: E402


_BOOKS = {
    9: {
        "pdf_path": DEFAULT_PDF_PATH,
        "extracted_pages_path": PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
        "classification_path": PROJECT_ROOT / "data" / "output" / "page_classification.json",
    },
    10: {
        "pdf_path": PROJECT_ROOT / "data" / "input" / "10.พระสุตตันตปิฎก (สุตตันต. ๒).pdf",
        "extracted_pages_path": VOLUME_10_ROOT / "extracted_pages.json",
        "classification_path": VOLUME_10_ROOT / "page_classification.json",
    },
}
_PROSE = "Not the paired reply."
_SCRIPTURE = "The Blessed One was staying at Savatthi."
_WATCH = (
    VOLUME_10_ROOT / "pdf" / "page_0509.pdf",
    VOLUME_10_ROOT / "pdf" / "page_0013.pdf",
    VOLUME_10_ROOT / "pdf" / "page_0014.pdf",
    VOLUME_10_ROOT / "drafts" / "page_0077.json",
    VOLUME_10_ROOT / "drafts" / "page_0509.json",
    VOLUME_10_ROOT / "drafts" / "page_0539.json",
    VOLUME_10_ROOT / "page_classification.json",
    PROJECT_ROOT / "data" / "output" / "page_classification.json",
    PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
    PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts" / "page_0059.json",
)


def _stamp(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _pdf_text(path: Path) -> str:
    document = pymupdf.open(path)
    try:
        return "".join(page.get_text() for page in document).replace("\xa0", " ")
    finally:
        document.close()


class PagePdfRouteTests(unittest.TestCase):
    texts: dict[int, dict[int, str]]
    classes: dict[int, dict[int, dict]]
    before: dict[Path, tuple[int, int] | None]

    @classmethod
    def setUpClass(cls) -> None:
        cls.texts = {}
        cls.classes = {}
        for book, spec in _BOOKS.items():
            payload = json.loads(spec["extracted_pages_path"].read_text(encoding="utf-8"))
            cls.texts[book] = {int(item["page"]): item.get("text") or "" for item in payload}
            cls.classes[book] = load_classification_by_page(spec["classification_path"])
        cls.before = {path: _stamp(path) for path in _WATCH}

    @classmethod
    def tearDownClass(cls) -> None:
        for path, stamp in cls.before.items():
            if _stamp(path) != stamp:
                raise AssertionError(f"The route tests changed {path}")

    def test_a_route_record_keeps_the_remaining_checks(self) -> None:
        with self.assertRaises(ValueError):
            RouteRecord(
                pdf_page=1,
                route=SCRIPTURE_ROUTE,
                layout="scripture",
                pdf_written=True,
                translation_complete=False,
                english_followed_paired_format=None,
                copies_source_relationships=False,
                note="note",
                path=None,
                checks_still_required=(),
            )

    def test_batch_settings_name_each_books_source_pdf(self) -> None:
        book_9 = _batch_settings(9)
        book_10 = _batch_settings(10)
        self.assertEqual(book_9["pdf_path"], DEFAULT_PDF_PATH)
        self.assertEqual(book_9["classification_path"], BOOK_9_CLASSIFICATION)
        self.assertEqual(book_10["pdf_path"], VOLUME_10_PDF)
        self.assertEqual(
            book_10["classification_path"],
            VOLUME_10_ROOT / "page_classification.json",
        )

    def test_scripture_stays_on_the_current_writer(self) -> None:
        for book, page in ((9, 77), (10, 85)):
            with self.subTest(book=book, page=page):
                with tempfile.TemporaryDirectory() as tmp:
                    destination = Path(tmp) / "page.pdf"
                    with (
                        patch("page_pdf_route.build_page_layout") as layout,
                        patch("page_pdf_route.select_page_strategy") as strategy,
                        patch(
                            "page_pdf_route.write_translation_pdf",
                            wraps=write_translation_pdf,
                        ) as writer,
                        patch("draft_renderer_link.link_saved_page") as linker,
                    ):
                        record = self._route(book, page, _SCRIPTURE, destination)
                    layout.assert_not_called()
                    strategy.assert_not_called()
                    linker.assert_not_called()
                    self.assertEqual(record.draft_links, ())
                    self.assertIsNone(writer.call_args.kwargs.get("source_layout"))
                    self.assertEqual(writer.call_args.args[2], self.texts[book][page])
                    self._assert_current(record, SCRIPTURE_ROUTE, "scripture")
                    self.assertIn("Savatthi", _pdf_text(destination))

    def test_a_confirmed_index_uses_the_paired_renderer(self) -> None:
        for page in (509, 555):
            with self.subTest(page=page):
                record = self._draw(10, page, _PROSE)
                self._assert_paired(record, "index")
                locators = [
                    row.right
                    for row in record.render.rows
                    if row.kind == "pair" and row.right and not row.right.startswith("[untranslated]")
                ]
                terms = [row.left for row in record.render.rows if row.kind == "pair" and row.left]
                self.assertTrue(locators)
                self.assertTrue(terms[0].startswith("[untranslated]"))
                shown = locators[0].translate(THAI_DIGITS).split(",")[0].strip()
                text = _pdf_text(record.path)
                self.assertIn(shown, text)
                self.assertNotIn(_PROSE, text)

    def test_confirmed_abbreviations_and_committee_use_the_paired_renderer(self) -> None:
        cases = ((9, 59, "abbreviations"), (10, 71, "abbreviations"), (10, 559, "committee"))
        for book, page, layout in cases:
            with self.subTest(book=book, page=page, layout=layout):
                record = self._draw(book, page, _PROSE)
                self._assert_paired(record, layout)
                self.assertNotIn(_PROSE, _pdf_text(record.path))

    def test_confirmed_contents_keeps_each_source_number(self) -> None:
        draft = json.loads(
            (VOLUME_10_ROOT / "drafts" / "page_0077.json").read_text(encoding="utf-8")
        )["text"]
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "page.pdf"
            with (
                patch("page_pdf_route.render_classified_page") as renderer,
                patch(
                    "page_pdf_route.write_translation_pdf",
                    side_effect=AssertionError("contents used the current writer"),
                ),
                patch("draft_renderer_link.link_saved_page", wraps=link_saved_page) as linker,
            ):
                record = self._route(10, 77, draft, destination)
            linker.assert_called_once()
            renderer.assert_not_called()
            self.assertEqual(record.route, CONFIRMED_ROUTE)
            self.assertEqual(record.layout, "contents")
            self.assertTrue(record.copies_source_relationships)
            self.assertFalse(record.english_followed_paired_format)
            self.assertFalse(record.translation_complete)
            self.assertTrue(record.draft_links)
            title = next(link for link in record.draft_links if link.source_text.strip() == "คำปรารภ")
            self.assertEqual(title.status, "missing")
            self.assertIsNone(title.english)
            number = next(link for link in record.draft_links if link.source_id == title.partner_id)
            self.assertEqual(number.source_text.strip(), "[๑]")
            shared = [
                link.source_text.strip()
                for link in record.draft_links
                if link.role == "destination" and link.source_text.strip() == "๒๒"
            ]
            self.assertEqual(len(shared), 2)
            self.assertFalse(any(flag.detail.startswith("Destination") for flag in record.draft_flags))
            text = _pdf_text(destination)
            self.assertIn("คำปรารภ", text)
            self.assertIn("[๑]", text)
            self.assertIn("คนชรา", text)
            self.assertIn("เทวทูต", text)
            self.assertNotIn("Preface", text)
            self.assertNotIn("About the teaching", text)
            self._assert_unverified(record)

    def test_unconfirmed_pages_stay_on_the_current_writer(self) -> None:
        for page, layout in ((13, "chart"), (14, "contents")):
            with self.subTest(page=page):
                with tempfile.TemporaryDirectory() as tmp:
                    destination = Path(tmp) / "page.pdf"
                    with (
                        patch("page_pdf_route.render_classified_page") as renderer,
                        patch(
                            "page_pdf_route.write_translation_pdf",
                            wraps=write_translation_pdf,
                        ) as writer,
                        patch("draft_renderer_link.link_saved_page") as linker,
                    ):
                        record = self._route(10, page, _SCRIPTURE, destination)
                    renderer.assert_not_called()
                    linker.assert_not_called()
                    self.assertEqual(record.draft_links, ())
                    passed_layout = writer.call_args.kwargs.get("source_layout")
                    self.assertIsNotNone(passed_layout)
                    self.assertEqual(passed_layout.pdf_page, page)
                    self.assertEqual(len(writer.call_args.args), 3)
                    self._assert_current(record, CURRENT_ROUTE, layout)
                    direct = Path(tmp) / "direct.pdf"
                    write_translation_pdf(direct, _SCRIPTURE, self.texts[10][page])
                    self.assertEqual(_pdf_text(destination), _pdf_text(direct))

    def test_saved_chart_drafts_fit_when_the_source_layout_is_passed(self) -> None:
        for page, marker in ((13, "Chart 1: Before Awakening"), (14, "Chart 2 After Enlightenment")):
            with self.subTest(page=page):
                draft = json.loads(
                    (VOLUME_10_ROOT / "drafts" / f"page_{page:04d}.json").read_text(encoding="utf-8")
                )["text"]
                with tempfile.TemporaryDirectory() as tmp:
                    destination = Path(tmp) / "page.pdf"
                    with (
                        patch("page_pdf_route.render_classified_page") as renderer,
                        patch("draft_renderer_link.link_saved_page") as linker,
                    ):
                        record = self._route(10, page, draft, destination)
                    renderer.assert_not_called()
                    linker.assert_not_called()
                    self.assertEqual(record.route, CURRENT_ROUTE)
                    self.assertFalse(record.translation_complete)
                    self._assert_unverified(record)
                    text = _pdf_text(destination)
                    self.assertIn(marker, text)
                    self.assertIn("Vipassī", text)
                    missing = [
                        token
                        for token in dict.fromkeys(re.findall(r"[A-Za-zĀ-ž0-9]{4,}", draft))
                        if token not in text
                    ]
                    self.assertEqual(missing, [])
                    report = validate_rendered_page(
                        destination,
                        english=draft,
                        links=record.draft_links,
                        link_flags=record.draft_flags,
                        route_name=record.route,
                    )
                    self.assertEqual(report.check("page_boundaries").status, "passed")
                    self.assertEqual(report.check("word_overlap").status, "passed")
                    self.assertEqual(report.check("semantic_translation_accuracy").status, "unsupported")
                    self.assertFalse(report.certifies_semantic_accuracy)

    def test_thai_in_a_linked_field_is_flagged_and_not_drawn(self) -> None:
        from draft_renderer_link import RendererDraft, SourceLink
        from draft_renderer_link import link_saved_page as real_link

        draft = json.loads(
            (VOLUME_10_ROOT / "drafts" / "page_0509.json").read_text(encoding="utf-8")
        )["text"]

        def corrupt(page):
            linked = real_link(page)
            links = []
            replaced = False
            for link in linked.links:
                if not replaced and link.english:
                    links.append(
                        SourceLink(
                            link.source_id,
                            link.role,
                            link.source_text,
                            f"{link.english} พระ",
                            "linked",
                            link.partner_id,
                        )
                    )
                    replaced = True
                else:
                    links.append(link)
            if not replaced:
                raise AssertionError("The saved draft produced no English link to corrupt.")
            return RendererDraft(linked.pdf_page, linked.kind, tuple(links), linked.flags, linked.reply)

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "page.pdf"
            with (
                patch("draft_renderer_link.link_saved_page", side_effect=corrupt),
                patch("page_pdf_route.render_classified_page", wraps=render_classified_page) as renderer,
            ):
                record = self._route(10, 509, draft, destination)
            self.assertIsNone(renderer.call_args.kwargs["english"])
            self.assertTrue(any(flag.code == "unexpected_thai" for flag in record.draft_flags))
            self.assertNotIn("Brahmā", _pdf_text(destination))
            self.assertFalse(record.translation_complete)
            self.assertFalse(record.english_followed_paired_format)
            self._assert_unverified(record)

    def test_a_confirmed_page_is_not_written_into_the_english_folder(self) -> None:
        probe = PROJECT_ROOT / "data" / "output" / "english" / "pdf" / "page_route_probe.pdf"
        self.assertFalse(probe.exists())
        try:
            with self.assertRaises(ValueError):
                self._route(10, 509, _PROSE, probe)
            self.assertFalse(probe.exists())
        finally:
            probe.unlink(missing_ok=True)

    def _draw(self, book: int, page: int, english: str):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        destination = Path(temporary.name) / f"page_{page:04d}.pdf"
        with patch(
            "page_pdf_route.write_translation_pdf",
            side_effect=AssertionError("paired page used the current writer"),
        ):
            return self._route(book, page, english, destination)

    def _route(self, book: int, page: int, english: str, destination: Path):
        spec = _BOOKS[book]
        return write_routed_page(
            destination,
            english,
            pdf_page=page,
            source_thai=self.texts[book][page],
            pdf_path=spec["pdf_path"],
            extracted_pages_path=spec["extracted_pages_path"],
            classification=self.classes[book][page],
            previous_thai=self.texts[book].get(page - 1),
            next_thai=self.texts[book].get(page + 1),
        )

    def _assert_paired(self, record, layout: str) -> None:
        self.assertEqual(record.route, CONFIRMED_ROUTE)
        self.assertEqual(record.layout, layout)
        self.assertTrue(record.copies_source_relationships)
        self.assertTrue(record.english_followed_paired_format)
        self.assertFalse(record.translation_complete)
        self.assertTrue(record.draft_links)
        self.assertTrue(any(link.status in {"missing", "ambiguous"} for link in record.draft_links))
        self.assertFalse(any(link.status == "ambiguous" and link.english for link in record.draft_links))
        self.assertFalse(
            any(link.english and any("\u0e00" <= char <= "\u0e7f" for char in link.english) for link in record.draft_links)
        )
        self.assertIn("one source element", record.note)
        self._assert_unverified(record)

    def _assert_current(self, record, route: str, layout: str) -> None:
        self.assertEqual(record.route, route)
        self.assertEqual(record.layout, layout)
        self.assertFalse(record.copies_source_relationships)
        self.assertIsNone(record.english_followed_paired_format)
        self.assertFalse(record.translation_complete)
        self._assert_unverified(record)

    def _assert_unverified(self, record) -> None:
        self.assertFalse(record.certifies_semantic_accuracy)
        self.assertFalse(record.model_called)
        self.assertEqual(record.checks_still_required, REMAINING_CHECKS)
        self.assertIn("still need their own checks", record.note)
        self.assertTrue(record.pdf_written)
        document = pymupdf.open(record.path)
        try:
            self.assertEqual(document.page_count, 1)
        finally:
            document.close()

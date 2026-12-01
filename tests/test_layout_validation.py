"""Layout validation for a rendered English page. No model is called.

Synthetic sheets cover the word-box checks. Representative saved drafts
are drawn into a temporary directory. A passing check does not show that
the English means what the Thai means.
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

from gemini_batch_sample import VOLUME_10_ROOT  # noqa: E402
from layout_validation import CheckResult, PageValidation, validate_rendered_page  # noqa: E402
from page_pdf_route import load_classification_by_page, write_routed_page  # noqa: E402


_BOOK = {
    "pdf_path": PROJECT_ROOT / "data" / "input" / "10.พระสุตตันตปิฎก (สุตตันต. ๒).pdf",
    "extracted_pages_path": VOLUME_10_ROOT / "extracted_pages.json",
    "classification_path": VOLUME_10_ROOT / "page_classification.json",
    "draft_dir": VOLUME_10_ROOT / "drafts",
}
_PAGES = (
    (85, "scripture"),
    (77, "contents"),
    (509, "index"),
    (71, "abbreviations"),
    (559, "committee"),
    (13, "chart"),
    (14, "chart"),
)
_WATCH = tuple(_BOOK["draft_dir"] / f"page_{page:04d}.json" for page, _kind in _PAGES) + (
    VOLUME_10_ROOT / "pdf" / "page_0013.pdf",
    VOLUME_10_ROOT / "pdf" / "page_0509.pdf",
    VOLUME_10_ROOT / "page_classification.json",
    PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts" / "page_0059.json",
    PROJECT_ROOT / "data" / "output" / "english",
)


def _stamp(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _sheet(path: Path, draws: tuple[tuple[str, pymupdf.Rect], ...]) -> None:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    for text, rect in draws:
        page.insert_textbox(rect, text, fontsize=12, fontname="helv")
    document.save(path)
    document.close()


class LayoutValidationTests(unittest.TestCase):
    def test_semantic_accuracy_cannot_pass(self) -> None:
        with self.assertRaises(ValueError):
            CheckResult("semantic_translation_accuracy", "semantic", "passed", "no")
        report = validate_rendered_page(None, english="A sentence here.")
        with self.assertRaises(ValueError):
            PageValidation(report.checks, certifies_semantic_accuracy=True)

    def test_a_word_inside_the_sheet_passes_the_geometry_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inside.pdf"
            _sheet(path, (("Inside", pymupdf.Rect(72, 80, 200, 110)),))
            report = validate_rendered_page(path, english="Inside")
        self.assertEqual(report.check("page_boundaries").status, "passed")
        self.assertEqual(report.check("word_overlap").status, "passed")
        self.assertEqual(report.check("page_area").status, "passed")
        self.assertEqual(report.check("submitted_tokens").status, "passed")
        self.assertFalse(report.certifies_semantic_accuracy)
        self.assertEqual(report.check("semantic_translation_accuracy").status, "unsupported")

    def test_a_word_past_the_edge_fails_the_boundary_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outside.pdf"
            document = pymupdf.open()
            page = document.new_page(width=595, height=842)
            page.insert_text(pymupdf.Point(-5, 80), "Outside", fontsize=12, fontname="helv")
            document.save(path)
            document.close()
            report = validate_rendered_page(path, english="Outside")
        self.assertEqual(report.check("page_boundaries").status, "failed")
        self.assertIn("Outside", report.check("page_boundaries").evidence)

    def test_crossing_words_fail_and_neighboring_columns_do_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            crossed = Path(tmp) / "crossed.pdf"
            _sheet(
                crossed,
                (
                    ("Alpha", pymupdf.Rect(72, 80, 180, 110)),
                    ("Beta", pymupdf.Rect(90, 85, 200, 115)),
                ),
            )
            columns = Path(tmp) / "columns.pdf"
            _sheet(
                columns,
                (
                    ("Left", pymupdf.Rect(72, 80, 200, 110)),
                    ("Right", pymupdf.Rect(280, 80, 420, 110)),
                ),
            )
            crossed_report = validate_rendered_page(crossed, english="Alpha Beta")
            column_report = validate_rendered_page(columns, english="Left Right")
        self.assertEqual(crossed_report.check("word_overlap").status, "failed")
        self.assertIn("Alpha | Beta", crossed_report.check("word_overlap").evidence)
        self.assertEqual(column_report.check("word_overlap").status, "passed")
        self.assertIn("table", column_report.check("word_overlap").detail)

    def test_a_page_that_does_not_fit_is_a_page_area_failure(self) -> None:
        report = validate_rendered_page(
            None,
            english="Too much text.",
            write_error="This page does not fit on one sheet.",
        )
        self.assertEqual(report.check("page_area").status, "failed")
        self.assertEqual(report.check("page_boundaries").status, "unsupported")
        self.assertEqual(report.check("clipped_text").status, "unsupported")
        self.assertEqual(report.check("source_elements").status, "unsupported")
        self.assertEqual(report.check("duplicate_content").status, "unsupported")
        self.assertEqual(report.check("relationship_geometry").status, "unsupported")

    def test_added_question_marks_fail_the_font_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "marks.pdf"
            _sheet(path, (("What ?", pymupdf.Rect(72, 80, 200, 110)),))
            report = validate_rendered_page(path, english="What")
        self.assertEqual(report.check("font_replacement_marks").status, "failed")

    def test_links_are_reported_and_a_missing_record_stays_unsupported(self) -> None:
        class _Link:
            def __init__(self, status: str) -> None:
                self.status = status

        class _Flag:
            def __init__(self, code: str) -> None:
                self.code = code

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "linked.pdf"
            _sheet(path, (("Linked", pymupdf.Rect(72, 80, 200, 110)),))
            linked = validate_rendered_page(
                path,
                english="Linked",
                links=(_Link("linked"), _Link("ambiguous")),
                link_flags=(_Flag("ambiguous"),),
                route_name="confirmed_nonscripture",
                copies_source_relationships=True,
            )
            bare = validate_rendered_page(path, english="Linked", links=(), route_name="scripture")
        self.assertEqual(linked.check("translation_links").status, "reported")
        self.assertIn("linked=1", linked.check("translation_links").evidence)
        self.assertIn("ambiguous=1", linked.check("translation_links").evidence)
        self.assertEqual(linked.check("relationship_geometry").status, "unsupported")
        self.assertEqual(bare.check("translation_links").status, "unsupported")
        self.assertEqual(
            [item.category for item in linked.in_category("semantic")],
            ["semantic"],
        )


class RepresentativePageValidationTests(unittest.TestCase):
    texts: dict[int, str]
    classes: dict[int, dict]
    before: dict[Path, tuple[int, int] | None]

    @classmethod
    def setUpClass(cls) -> None:
        payload = json.loads(_BOOK["extracted_pages_path"].read_text(encoding="utf-8"))
        cls.texts = {int(item["page"]): item.get("text") or "" for item in payload}
        cls.classes = load_classification_by_page(_BOOK["classification_path"])
        cls.before = {path: _stamp(path) for path in _WATCH}

    @classmethod
    def tearDownClass(cls) -> None:
        for path, stamp in cls.before.items():
            if _stamp(path) != stamp:
                raise AssertionError(f"The layout validation tests changed {path}")

    def test_each_page_type_keeps_the_four_categories_apart(self) -> None:
        for page, kind in _PAGES:
            with self.subTest(page=page, kind=kind):
                draft = json.loads(
                    (_BOOK["draft_dir"] / f"page_{page:04d}.json").read_text(encoding="utf-8")
                )["text"]
                with tempfile.TemporaryDirectory() as tmp:
                    destination = Path(tmp) / "page.pdf"
                    write_error = None
                    record = None
                    try:
                        record = write_routed_page(
                            destination,
                            draft,
                            pdf_page=page,
                            source_thai=self.texts[page],
                            pdf_path=_BOOK["pdf_path"],
                            extracted_pages_path=_BOOK["extracted_pages_path"],
                            classification=self.classes[page],
                            previous_thai=self.texts.get(page - 1),
                            next_thai=self.texts.get(page + 1),
                        )
                    except ValueError as exc:
                        write_error = str(exc)
                    report = validate_rendered_page(
                        destination if write_error is None else None,
                        english=draft,
                        links=None if record is None else record.draft_links,
                        link_flags=None if record is None else record.draft_flags,
                        route_name=None if record is None else record.route,
                        copies_source_relationships=(
                            None if record is None else record.copies_source_relationships
                        ),
                        write_error=write_error,
                        contents_pairs=(
                            (
                                ("คำปรารภ", "[๑]"),
                                ("เทวทูต ๔", "๒๒"),
                                ("คนชรา", "๒๒"),
                            )
                            if page == 77
                            else None
                        ),
                    )
                    self.assertIsNone(write_error, write_error)
                    self.assertFalse(report.certifies_semantic_accuracy)
                    self.assertEqual(
                        [item.category for item in report.checks],
                        [
                            "layout",
                            "layout",
                            "layout",
                            "layout",
                            "source_completeness",
                            "source_completeness",
                            "source_completeness",
                            "source_completeness",
                            "source_completeness",
                            "source_completeness",
                            "source_completeness",
                            "linking",
                            "linking",
                            "semantic",
                        ],
                    )
                    self.assertEqual(report.check("page_boundaries").status, "passed")
                    self.assertEqual(report.check("word_overlap").status, "passed")
                    self.assertEqual(report.check("page_area").status, "passed")
                    self.assertEqual(report.check("clipped_text").status, "unsupported")
                    self.assertEqual(report.check("font_replacement_marks").status, "passed")
                    self.assertEqual(report.check("writer_font_gate").status, "reported")
                    self.assertEqual(report.check("extracted_words").status, "passed")
                    self.assertEqual(report.check("source_elements").status, "unsupported")
                    self.assertEqual(report.check("duplicate_content").status, "unsupported")
                    if page == 77:
                        self.assertEqual(report.check("relationship_geometry").status, "passed")
                    else:
                        self.assertEqual(report.check("relationship_geometry").status, "unsupported")
                    self.assertEqual(report.check("semantic_translation_accuracy").status, "unsupported")
                    tokens = report.check("submitted_tokens")
                    thai = report.check("thai_letters")
                    links = report.check("translation_links")
                    if page in {85, 13, 14}:
                        self.assertEqual(tokens.status, "passed")
                        self.assertEqual(thai.status, "passed")
                        self.assertEqual(links.status, "unsupported")
                        self.assertEqual(record.draft_links, ())
                    if page == 77:
                        self.assertEqual(tokens.status, "reported")
                        self.assertIn("Preface", tokens.evidence)
                        self.assertEqual(thai.status, "reported")
                        self.assertEqual(links.status, "reported")
                        self.assertIn("missing=23", links.evidence)
                        self.assertIn("ambiguous=0", links.evidence)
                        self.assertTrue(record.copies_source_relationships)
                        self.assertFalse(record.translation_complete)
                    if page == 13:
                        self.assertEqual(record.layout, "chart")
                    if page == 14:
                        self.assertEqual(record.route, "current")
                        self.assertEqual(record.layout, "contents")
                    if page == 509:
                        self.assertEqual(tokens.status, "reported")
                        self.assertIn("Bhāradvāja", tokens.evidence)
                        self.assertIn("Bhiyyosa", tokens.evidence)
                        self.assertEqual(thai.status, "reported")
                        self.assertEqual(links.status, "reported")
                        self.assertIn("ambiguous=2", links.evidence)
                    if page == 71:
                        self.assertEqual(tokens.status, "reported")
                        self.assertEqual(thai.status, "reported")
                        self.assertEqual(links.status, "reported")
                        # Only the two headings printed directly before an exactly matched
                        # token are linked. No description has English.
                        self.assertIn("linked=2", links.evidence)
                        self.assertEqual(
                            sum(1 for link in record.draft_links if link.status == "linked"),
                            sum(1 for link in record.draft_links if link.status == "linked" and link.role == "unresolved"),
                        )
                        self.assertIn("ambiguous=0", links.evidence)
                        self.assertTrue(any(flag.code == "token_identified" for flag in record.draft_flags))
                        self.assertTrue(
                            all(link.english is None for link in record.draft_links if link.role == "description")
                        )
                        self.assertTrue(
                            any(
                                link.role == "description" and link.status == "missing"
                                for link in record.draft_links
                            )
                        )
                        document = pymupdf.open(destination)
                        try:
                            sheet = "".join(item.get_text() for item in document)
                        finally:
                            document.close()
                        self.assertIn("Vi.Mahā.", sheet)
                        self.assertIn("วินย", sheet)
                        self.assertFalse(report.certifies_semantic_accuracy)
                    if page == 559:
                        self.assertEqual(tokens.status, "reported")
                        self.assertEqual(thai.status, "reported")
                        self.assertEqual(links.status, "reported")
                        self.assertIn("preserved=37", links.evidence)

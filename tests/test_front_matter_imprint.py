"""Imprint rows on the two volume-4 front-matter pages. No model is called.

The fixtures are the source pages. A written file is temporary. It does
not show that an English sentence means what the Thai says.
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

from classified_pdf import IMPRINT_NOTE, FlowRow, link_imprint_cells, render_classified_page  # noqa: E402
from gemini_batch_sample import VOLUME_10_PDF, VOLUME_10_ROOT  # noqa: E402
from layout_validation import validate_rendered_page  # noqa: E402
from page_classifier import FRONT_MATTER  # noqa: E402
from page_layout import DEFAULT_PDF_PATH, LayoutLine, PageLayout, build_page_layout  # noqa: E402
from page_pdf_route import (  # noqa: E402
    CURRENT_ROUTE,
    REMAINING_CHECKS,
    load_classification_by_page,
    write_routed_page,
)
from page_strategy import FRONT_MATTER_STRATEGY  # noqa: E402
from translation_pdf import THAI_DIGITS, write_translation_pdf  # noqa: E402


_BOOKS = {
    9: {
        "pdf_path": DEFAULT_PDF_PATH,
        "extracted_pages_path": PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
        "classification_path": PROJECT_ROOT / "data" / "output" / "page_classification.json",
    },
    10: {
        "pdf_path": VOLUME_10_PDF,
        "extracted_pages_path": VOLUME_10_ROOT / "extracted_pages.json",
        "classification_path": VOLUME_10_ROOT / "page_classification.json",
    },
}
_DRAFT = "Printed from the saved English draft."
_SAVED_DRAFTS = {
    9: PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts" / "page_0004.json",
    10: VOLUME_10_ROOT / "drafts" / "page_0004.json",
}
_LINKED_LINES = {
    9: (
        "ISBN 974 - 575 - 369 - 6",
        "6,000 sets",
        "Bangkok 10200",
        "Telephone: 224-8214, 221-8892",
        "Fax: 224-8214",
    ),
    10: (
        "ISBN 974 - 575 - 369 - 6",
        "6,000 sets",
        "Bangkok 10200",
        "Telephone 224-8214, 221-8892",
        "Fax 224-8214",
    ),
}
_UNRESOLVED_MARKERS = (
    "พระไตรปิฎกภาษาไทย",
    "ฉบับมหาจุฬาลงกรณราชวิทยาลัย",
    "พิมพ์ครั้งแรก",
    "มิถุนายน",
    "จำนวนพิมพ์",
    "พิมพ์เนื่องในมหามงคลสมัยฉลองสิริราชสมบัติ",
    "ของพระบาทสมเด็จพระเจ้าอยู่หัว",
    "พิมพ์เนื่องในมหามงคลสมัยเฉลิมพระชนมพรรษา",
    "ของสมเด็จพระนางเจ้าสิริกิติ์",
    "เรียงพิมพ์",
    "แผนกคอมพิวเตอร์",
    "มหาจุฬาลงกรณราชวิทยาลัย ในพระบรมราชูปถัมภ์",
    "พิมพ์ที่",
    "โรงพิมพ์มหาจุฬาลงกรณราชวิทยาลัย",
    "เขตพระนคร",
)
# Pages whose measured lines are not an imprint. Their paragraph drawing
# stays as it was when no layout is supplied.
_UNCHANGED = (
    (9, 16),
    (10, 11),
    (10, 23),
    (10, 41),
)


def _layout(book: int, pdf_page: int) -> PageLayout:
    spec = _BOOKS[book]
    return build_page_layout(
        pdf_page,
        pdf_path=spec["pdf_path"],
        extracted_pages_path=spec["extracted_pages_path"],
    )


def _render(pdf_page: int, layout: PageLayout | None, destination: Path | None, english: str | None = None):
    return render_classified_page(
        pdf_page=pdf_page,
        category=FRONT_MATTER,
        strategy=FRONT_MATTER_STRATEGY,
        english=english,
        destination=destination,
        source_layout=layout,
    )


def _flat(text: str) -> str:
    return "".join(text.translate(THAI_DIGITS).split())


def _shown_lines(rows) -> list[str]:
    shown: list[str] = []
    for row in rows:
        if row.cells:
            shown.extend(cell for cell in row.cells if cell)
        elif row.flag == "ambiguous":
            shown.append(row.left)
        elif row.left:
            shown.append(row.left)
    return shown


def _bands(page: pymupdf.Page) -> list[list[tuple]]:
    bands: list[list[tuple]] = []
    for word in sorted(page.get_text("words"), key=lambda item: (item[1], item[0])):
        if bands and abs(float(word[1]) - float(bands[-1][0][1])) <= 3:
            bands[-1].append(word)
        else:
            bands.append([word])
    for band in bands:
        band.sort(key=lambda item: item[0])
    return bands


def _band_with(bands: list[list[tuple]], needle: str) -> list[tuple]:
    for band in bands:
        text = "".join(str(word[4]) for word in band)
        if needle in text:
            return band
    raise AssertionError(f"{needle!r} is not on a drawn row")


class FrontMatterImprintTests(unittest.TestCase):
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

    def test_volume_imprint_pages_keep_label_value_columns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for book in (9, 10):
                layout = _layout(book, 4)
                source = [line.text.strip() for line in layout.lines if line.text.strip()]
                before = _render(4, None, None)
                path = Path(folder) / f"book{book}_page4.pdf"
                after = _render(4, layout, path)
                self.assertTrue(all(row.kind != "columns" for row in before.rows))
                self.assertIn("No English translation", before.rows[-1].left)
                self.assertEqual(after.layout, "front_matter")
                self.assertFalse(after.translation_complete)
                self.assertEqual(after.note, IMPRINT_NOTE)
                self.assertFalse(any(row.flag == "ambiguous" for row in after.rows))
                self.assertEqual(_shown_lines(after.rows), source)
                pairs = [row for row in after.rows if row.kind == "columns" and row.cells[0]]
                self.assertGreaterEqual(len(pairs), 4)
                self.assertTrue(pairs[0].cells[0].startswith("พิมพ์ครั้งแรก"))
                self.assertIn("มิถุนายน", pairs[0].cells[1])
                by_label = {row.cells[0]: row.cells[1] for row in pairs}
                self.assertIn("จำนวนพิมพ์", by_label)
                self.assertIn("๖,๐๐๐", by_label["จำนวนพิมพ์"])
                self.assertIn("เรียงพิมพ์", by_label)
                self.assertIn("แผนกคอมพิวเตอร์", by_label["เรียงพิมพ์"])
                self.assertIn("พิมพ์ที่", by_label)
                self.assertIn("โรงพิมพ์", by_label["พิมพ์ที่"])
                wraps = [row for row in after.rows if row.kind == "columns" and not row.cells[0]]
                self.assertGreaterEqual(len(wraps), 4)
                self.assertTrue(all(row.edges == pairs[0].edges for row in wraps))
                self.assertTrue(any(row.cells[1].startswith("พิมพ์เนื่องใน") for row in wraps))
                self.assertLess(pairs[0].edges[0], pairs[0].edges[1])
                self.assertLess(pairs[0].edges[1], pairs[0].edges[2])
                saved = pymupdf.open(path)
                try:
                    self.assertEqual(saved.page_count, 1)
                    bands = _bands(saved[0])
                    label = _band_with(bands, "จำนวนพิมพ์")
                    self.assertIn("6,000", "".join(str(word[4]) for word in label))
                    label_right = max(float(word[2]) for word in label if "จำนวนพิมพ์" in str(word[4]))
                    value_left = min(float(word[0]) for word in label if "6,000" in str(word[4]))
                    self.assertGreater(value_left, label_right)
                    wrap = _band_with(bands, "พิมพ์เนื่องใน")
                    self.assertNotIn("จำนวนพิมพ์", "".join(str(word[4]) for word in wrap))
                    self.assertGreater(min(float(word[0]) for word in wrap), label_right)
                    sheet = "".join(saved[0].get_text().translate(THAI_DIGITS).split())
                finally:
                    saved.close()
                cursor = 0
                for line in source:
                    token = _flat(line)
                    found = sheet.find(token, cursor)
                    self.assertGreaterEqual(found, cursor, line)
                    cursor = found + len(token)
                report = validate_rendered_page(path, english="ISBN 974")
                for name in ("page_boundaries", "word_overlap", "page_area"):
                    check = report.check(name)
                    self.assertEqual(check.status, "passed", check.detail)

    def test_other_front_matter_stays_paragraphs_when_a_layout_is_supplied(self) -> None:
        english = "The preface continues in ordinary paragraphs."
        for book, pdf_page in _UNCHANGED:
            layout = _layout(book, pdf_page)
            plain = _render(pdf_page, None, None, english)
            placed = _render(pdf_page, layout, None, english)
            self.assertEqual(placed.rows, plain.rows, (book, pdf_page))
            self.assertTrue(all(row.kind == "paragraph" for row in placed.rows))
            self.assertNotIn("imprint", placed.note)

    def test_a_line_between_the_columns_is_flagged_and_not_assigned(self) -> None:
        lines = (
            _line(0, "พิมพ์ครั้งแรก", 60, 80, 70, 0, 0),
            _line(1, "มิถุนายน ๒๕๓๙", 180, 80, 90, 0, 1),
            _line(2, "จำนวนพิมพ์", 60, 110, 60, 1, 0),
            _line(3, "๖,๐๐๐ ชุด", 180, 110, 70, 1, 1),
            _line(4, "เรียงพิมพ์", 60, 140, 50, 2, 0),
            _line(5, "แผนกคอมพิวเตอร์", 180, 140, 160, 2, 1),
            _line(6, "พิมพ์เนื่องในมหามงคล", 180, 170, 200, 3, 0),
            _line(7, "ก้ำกึ่ง", 120, 200, 40, 4, 0),
        )
        layout = PageLayout(
            pdf_page=4,
            page_width=530,
            page_height=737,
            lines=lines,
            pdf_text="",
            extracted_text=None,
            extraction_matches_pdf_text=True,
            pdf_text_disagreements=(),
            reading_order_disagreements=(),
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ambiguous.pdf"
            result = _render(4, layout, path)
            flagged = [row for row in result.rows if row.flag == "ambiguous"]
            self.assertEqual([row.left for row in flagged], ["ก้ำกึ่ง"])
            self.assertTrue(all(row.kind == "paragraph" for row in flagged))
            self.assertFalse(any("ก้ำกึ่ง" in cell for row in result.rows if row.cells for cell in row.cells))
            saved = pymupdf.open(path)
            try:
                text = saved[0].get_text()
                self.assertIn("ก้ำกึ่ง", text)
                self.assertIn("[ambiguous]", text)
                self.assertEqual(saved.page_count, 1)
            finally:
                saved.close()
            report = validate_rendered_page(path, english="[ambiguous]")
            self.assertEqual(report.check("page_boundaries").status, "passed")
            self.assertEqual(report.check("word_overlap").status, "passed")

    def test_the_batch_route_draws_both_imprint_pages(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for book in (9, 10):
                layout = _layout(book, 4)
                source = [line.text.strip() for line in layout.lines if line.text.strip()]
                path = Path(folder) / f"route_book{book}_page4.pdf"
                record = self._route(book, 4, _DRAFT, path)
                self.assertEqual(record.route, CURRENT_ROUTE)
                self.assertEqual(record.layout, "front_matter")
                self.assertFalse(record.translation_complete)
                self.assertIsNone(record.english_followed_paired_format)
                self.assertFalse(record.copies_source_relationships)
                self.assertEqual(record.draft_links, ())
                self.assertFalse(record.model_called)
                self.assertFalse(record.certifies_semantic_accuracy)
                self.assertEqual(record.checks_still_required, REMAINING_CHECKS)
                self.assertIn(IMPRINT_NOTE, record.note)
                self.assertIsNotNone(record.render)
                self.assertEqual(_shown_lines(record.render.rows), source)
                pairs = [row for row in record.render.rows if row.kind == "columns" and row.cells[0]]
                self.assertGreaterEqual(len(pairs), 4)
                self.assertTrue(pairs[0].cells[0].startswith("พิมพ์ครั้งแรก"))
                self.assertIn("มิถุนายน", pairs[0].cells[1])
                direct = Path(folder) / f"direct_book{book}_page4.pdf"
                drawn = _render(4, layout, direct)
                self.assertEqual(record.render.rows, drawn.rows)
                self.assertEqual(_pdf_text(path), _pdf_text(direct))
                plain = Path(folder) / f"plain_book{book}_page4.pdf"
                write_translation_pdf(plain, _DRAFT, self.texts[book][4], source_layout=layout)
                self.assertIn(_DRAFT, _pdf_text(plain))
                self.assertNotEqual(_pdf_text(path), _pdf_text(plain))
                saved = pymupdf.open(path)
                try:
                    self.assertEqual(saved.page_count, 1)
                    bands = _bands(saved[0])
                    label = _band_with(bands, "จำนวนพิมพ์")
                    shown = "".join(str(word[4]) for word in label)
                    self.assertIn("6,000", shown)
                    label_right = max(float(word[2]) for word in label if "จำนวนพิมพ์" in str(word[4]))
                    value_left = min(float(word[0]) for word in label if "6,000" in str(word[4]))
                    self.assertGreater(value_left, label_right)
                    wrap = _band_with(bands, "พิมพ์เนื่องใน")
                    self.assertNotIn("จำนวนพิมพ์", "".join(str(word[4]) for word in wrap))
                    self.assertGreater(min(float(word[0]) for word in wrap), label_right)
                    sheet = saved[0].get_text()
                    self.assertNotIn(_DRAFT, sheet)
                    flat = _flat(sheet)
                finally:
                    saved.close()
                cursor = 0
                for line in source:
                    token = _flat(line)
                    found = flat.find(token, cursor)
                    self.assertGreaterEqual(found, cursor, line)
                    cursor = found + len(token)
                report = validate_rendered_page(path, english=_DRAFT, route_name=record.route)
                for name in ("page_boundaries", "word_overlap", "page_area"):
                    check = report.check(name)
                    self.assertEqual(check.status, "passed", check.detail)

    def test_the_batch_route_keeps_other_front_matter_on_the_current_writer(self) -> None:
        english = "The preface continues in ordinary paragraphs."
        with tempfile.TemporaryDirectory() as folder:
            for book, pdf_page in _UNCHANGED:
                path = Path(folder) / f"route_book{book}_page{pdf_page}.pdf"
                record = self._route(book, pdf_page, english, path)
                self.assertEqual(record.route, CURRENT_ROUTE, (book, pdf_page))
                self.assertEqual(record.layout, "front_matter", (book, pdf_page))
                self.assertIsNone(record.render)
                self.assertNotIn("imprint", record.note)
                self.assertFalse(record.translation_complete)
                self.assertEqual(record.draft_links, ())
                plain = Path(folder) / f"plain_book{book}_page{pdf_page}.pdf"
                write_translation_pdf(
                    plain,
                    english,
                    self.texts[book][pdf_page],
                    source_layout=_layout(book, pdf_page),
                )
                self.assertEqual(_pdf_text(path), _pdf_text(plain), (book, pdf_page))
                self.assertIn(english, _pdf_text(path))

    def test_saved_drafts_fill_only_the_five_unique_cells(self) -> None:
        stamps = {path: path.read_bytes() for path in _SAVED_DRAFTS.values()}
        try:
            with tempfile.TemporaryDirectory() as folder:
                for book, expected in _LINKED_LINES.items():
                    english = json.loads(_SAVED_DRAFTS[book].read_text(encoding="utf-8"))["text"]
                    self.assertFalse(json.loads(stamps[_SAVED_DRAFTS[book]])["accepted_translation"])
                    layout = _layout(book, 4)
                    source = _render(4, layout, None)
                    path = Path(folder) / f"linked_book{book}_page4.pdf"
                    linked = _render(4, layout, path, english)
                    reversed_lines = "\n".join(reversed([line for line in english.splitlines() if line.strip()]))
                    self.assertEqual(link_imprint_cells(source.rows, reversed_lines), linked.rows)
                    shown = _shown_lines(linked.rows)
                    for line in expected:
                        self.assertEqual(shown.count(line), 1, (book, line))
                    self.assertEqual(len(shown), len(_shown_lines(source.rows)))
                    replaced = 0
                    for before, after in zip(_shown_lines(source.rows), shown):
                        if after in expected:
                            replaced += 1
                        else:
                            self.assertEqual(after, before, (book, before))
                    self.assertEqual(replaced, 5)
                    for marker in _UNRESOLVED_MARKERS:
                        self.assertTrue(any(marker in line for line in shown), (book, marker))
                    self.assertFalse(any("Mahachulalongkornrajavidyalaya" in line for line in shown))
                    self.assertFalse(any("auspicious occasion" in line for line in shown))
                    self.assertFalse(any("1996" in line for line in shown))
                    self.assertFalse(any(line.startswith("First printing") for line in shown))
                    self.assertFalse(linked.translation_complete)
                    self.assertEqual(linked.note, IMPRINT_NOTE)
                    self.assertEqual(linked.status, "untranslated")
                    saved = pymupdf.open(path)
                    try:
                        self.assertEqual(saved.page_count, 1)
                        text = saved[0].get_text()
                        bands = _bands(saved[0])
                        label = _band_with(bands, "จำนวนพิมพ์")
                        band = "".join(str(word[4]) for word in label)
                        self.assertIn("6,000", band)
                        self.assertIn("sets", band)
                        label_right = max(float(word[2]) for word in label if "จำนวนพิมพ์" in str(word[4]))
                        value_left = min(float(word[0]) for word in label if "6,000" in str(word[4]))
                        self.assertGreater(value_left, label_right)
                        bangkok = _band_with(bands, "Bangkok")
                        self.assertIn("10200", "".join(str(word[4]) for word in bangkok))
                        self.assertGreater(min(float(word[0]) for word in bangkok), label_right)
                        phone = _band_with(bands, "221-8892")
                        phone_text = " ".join(str(word[4]) for word in phone)
                        self.assertIn("224-8214", phone_text)
                        self.assertNotIn("โทรสาร", phone_text)
                        fax = _band_with(bands, "Fax")
                        fax_text = " ".join(str(word[4]) for word in fax)
                        self.assertIn("224-8214", fax_text)
                        self.assertNotIn("221-8892", fax_text)
                        self.assertIn("พิมพ์เนื่องใน", text)
                        self.assertNotIn("auspicious occasion", text)
                        self.assertNotIn("Mahachulalongkornrajavidyalaya", text)
                        self.assertNotIn("June 1996", text)
                    finally:
                        saved.close()
                    report = validate_rendered_page(path, english=english, route_name=CURRENT_ROUTE)
                    for name in ("page_boundaries", "word_overlap", "page_area"):
                        check = report.check(name)
                        self.assertEqual(check.status, "passed", check.detail)
                    route_path = Path(folder) / f"route_linked_book{book}_page4.pdf"
                    record = self._route(book, 4, english, route_path)
                    self.assertEqual(record.route, CURRENT_ROUTE)
                    self.assertFalse(record.translation_complete)
                    self.assertIsNone(record.english_followed_paired_format)
                    self.assertFalse(record.copies_source_relationships)
                    self.assertEqual(record.draft_links, ())
                    self.assertFalse(record.model_called)
                    self.assertFalse(record.certifies_semantic_accuracy)
                    self.assertEqual(record.render.rows, linked.rows)
                    self.assertEqual(_pdf_text(route_path), _pdf_text(path))
        finally:
            for path, payload in stamps.items():
                self.assertEqual(path.read_bytes(), payload)

    def test_telephone_and_fax_numbers_stay_on_their_own_cells(self) -> None:
        phone = "โทรศัพท์ ๒๒๔-๘๒๑๔, ๒๒๑-๘๘๙๒"
        fax = "โทรสาร ๒๒๔-๘๒๑๔"
        rows = (
            FlowRow("columns", cells=("", phone)),
            FlowRow("columns", cells=("", fax)),
        )
        shared_only = link_imprint_cells(rows, "224-8214")
        self.assertEqual(shared_only[0].cells[1], phone)
        self.assertEqual(shared_only[1].cells[1], "224-8214")
        self.assertEqual(link_imprint_cells(rows, "221-8892"), rows)
        both = link_imprint_cells(rows, "Fax: 224-8214\nTelephone: 224-8214, 221-8892")
        self.assertEqual(both[0].cells[1], "Telephone: 224-8214, 221-8892")
        self.assertEqual(both[1].cells[1], "Fax: 224-8214")
        repeated = link_imprint_cells(rows, "224-8214\n224-8214")
        self.assertEqual(repeated, rows)

    def test_a_repeated_name_a_colon_and_the_year_do_not_match(self) -> None:
        rows = (
            FlowRow("paragraph", "ฉบับมหาจุฬาลงกรณราชวิทยาลัย"),
            FlowRow("columns", left="พิมพ์ครั้งแรก", cells=("พิมพ์ครั้งแรก", "มิถุนายน ๒๕๓๙")),
            FlowRow("columns", cells=("", "มหาจุฬาลงกรณราชวิทยาลัย ในพระบรมราชูปถัมภ์")),
            FlowRow("columns", left="พิมพ์ที่", cells=("พิมพ์ที่", "โรงพิมพ์มหาจุฬาลงกรณราชวิทยาลัย")),
            FlowRow("columns", cells=("", "พิมพ์เนื่องในมหามงคลสมัยฉลองสิริราชสมบัติ ๕๐ ปี")),
            FlowRow("columns", cells=("", "ของพระบาทสมเด็จพระเจ้าอยู่หัว ๑,๐๐๐ ชุด")),
        )
        english = "\n".join(
            (
                "Mahachulalongkornrajavidyalaya Edition",
                "First printing :",
                "June 1996",
                "Mahachulalongkornrajavidyalaya under Royal Patronage",
                "Printed at :",
                "Mahachulalongkornrajavidyalaya Printing Press",
                "1,000 sets printed on the auspicious occasion of the 50th Anniversary Celebrations of His Majesty the King's Accession to the Throne",
            )
        )
        self.assertEqual(link_imprint_cells(rows, english), rows)

    def _route(self, book: int, pdf_page: int, english: str, destination: Path):
        spec = _BOOKS[book]
        return write_routed_page(
            destination,
            english,
            pdf_page=pdf_page,
            source_thai=self.texts[book][pdf_page],
            pdf_path=spec["pdf_path"],
            extracted_pages_path=spec["extracted_pages_path"],
            classification=self.classes[book][pdf_page],
            previous_thai=self.texts[book].get(pdf_page - 1),
            next_thai=self.texts[book].get(pdf_page + 1),
        )


def _pdf_text(path: Path) -> str:
    document = pymupdf.open(path)
    try:
        return "".join(page.get_text() for page in document).replace("\xa0", " ")
    finally:
        document.close()


def _line(
    index: int,
    text: str,
    x: float,
    y: float,
    width: float,
    row: int,
    column: int,
) -> LayoutLine:
    return LayoutLine(
        line_id=f"l{index}",
        text=text,
        bbox=(x, y, x + width, y + 14),
        block_index=0,
        line_index=index,
        source_order=index,
        row_index=row,
        column_index=column,
        reading_order=index,
        words=(),
    )


if __name__ == "__main__":
    unittest.main()

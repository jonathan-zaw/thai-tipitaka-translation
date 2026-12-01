"""Ordinary sutta-guide pages. No model is called.

A centered title, a left heading, an indented paragraph, a numbered
item, a speaker turn, and a corner folio stay in source order. A draft
line is paired only when it is the same bracketed page number. A
catalogue, a formula, and a lifespan table stay on the current writer.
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
    GUIDE_NOTE,
    IMPRINT_NOTE,
    PREFACE_NOTE,
    VOLUME_TITLE_NOTE,
    guide_flow_rows,
    preface_flow_rows,
    render_classified_page,
)
from gemini_batch_sample import VOLUME_10_PDF, VOLUME_10_ROOT  # noqa: E402
from layout_validation import validate_rendered_page  # noqa: E402
from page_classifier import FRONT_MATTER  # noqa: E402
from page_layout import DEFAULT_PDF_PATH, LayoutLine, PageLayout, build_page_layout  # noqa: E402
from page_pdf_route import CURRENT_ROUTE, load_classification_by_page, write_routed_page  # noqa: E402
from page_strategy import FRONT_MATTER_STRATEGY  # noqa: E402
from translation_pdf import PAGE_WIDTH, write_translation_pdf  # noqa: E402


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
_EMBEDDED = ((9, 16), (10, 11), (10, 21), (10, 22), (10, 23), (10, 41))
_NOT_GUIDE = ((9, 1), (9, 3), (9, 4), (9, 5), (10, 1), (10, 3), (10, 4), (10, 5), (10, 13), (10, 14))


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


def _source_rows(rows):
    return [row for row in rows if row.flag != "ambiguous"]


# Measured text-layer lines of Volume 9, PDF page 13 (printed folio [๙]):
# row, x0, y0, x1, y1, leading text. A numbered item starts at x about 89
# and its wrapped lines return to the body margin at x about 60.
_V9_P13 = (
    (449, 55, 470, 71, "[๙]"),
    (88, 79, 470, 108, "พระสูตรที่มีองค์ประกอบครบทั้ง ๓ ส่วนนี้ถือว่ามีความงาม"),
    (59, 103, 471, 130, "(๑) งามในเบื้องต้นด้วยนิทานวจนะ (๒) งามในท่ามกลางด้วยเน"),
    (59, 124, 471, 153, "พุทธภาษิตหรือสาวกภาษิต และ (๓) งามในที่สุดด้วยนิคมวจนะ"),
    (60, 146, 471, 177, "มังคลาจารย์ผู้รจนาคัมภีร์มังคลัตถทีปนีกล่าวว่า มังคลสูต"),
    (60, 174, 272, 196, "สูตรที่มีความงามครบทั้ง ๓ อย่างดังกล่าว"),
    (89, 196, 471, 226, "นอกจากนี้ พระสูตรแต่ละสูตรในพระสุตตันตปิฎก ล้วนมีรูปแบบ"),
    (60, 220, 471, 248, "อย่างหนึ่งหรือหลายอย่าง ในรูปแบบ ๙ อย่างแห่งพุทธพจน์ ที"),
    (60, 247, 362, 269, "“นวังคสัตถุศาสน์” (คำสั่งสอนของพระศาสดามีองค์ ๙) คือ"),
    (89, 273, 471, 297, "๑. สุตตะ คือระเบียบคำที่เป็นความเรียงแสดงหรือบรรยายข้อธ"),
    (60, 291, 471, 319, "ประจักษ์ บางกรณีอาจบรรยายเป็นอุปมาโวหารก็มีหรือตั้งประเ"),
    (60, 315, 471, 340, "แล้วตอบเองก็มี เช่น ระเบียบคำในพระสูตรทั่วไป รวมทั้งในพ"),
    (60, 342, 428, 363, "คัมภีร์นิทเทส (จูฬนิทเทส และมหานิทเทส ผลงานของพระสารีบุ"),
    (89, 365, 471, 389, "๒. เคยยะ คือระเบียบคำที่เป็นประเภทร้อยกรองผสมกับคำประเภ"),
    (60, 385, 329, 411, "เช่น ระเบียบคำในพระสูตรทั้งหลายที่มีคาถาประพันธ์"),
    (90, 414, 471, 439, "๓. เวยยากรณะ คือระเบียบคำที่เป็นประเภทร้อยแก้วล้วน เช่น"),
    (60, 445, 392, 457, "คำในพระอภิธรรมทั้งหมดและพระสูตรทั้งหลายที่ไม่มีคาถาประพ"),
)


# Measured text-layer lines of Volume 10, PDF page 68 (printed folio [๖๔]).
# The paragraph that starts "พระเถระจึงนำอุปมา" lists four similes inline. The
# lines that begin "(๓)" and "ในที่สุด" show the two positions a wrapped
# paragraph can take: the body margin and the paragraph indent.
_V10_P68 = (
    (58, 52, 77, 62, "[๖๔]"),
    (59, 89, 472, 108, "จะได้ไฟ ก็ไม่ได้อีก พอดีชฎิลกลับมา เมื่อทราบเรื่องจึงคิด"),
    (58, 110, 472, 132, "ไม่ถูกวิธี จึงไม่ได้ไฟ แล้วแสดงวิธีหาไฟที่ถูกวิธีให้ดู"),
    (58, 133, 319, 154, "โลกอื่นไม่ถูกวิธีฉันนั้น ขอให้สละทิฏฐิชั่ว นั้นเสียเถิด"),
    (89, 160, 473, 183, "เจ้าปายาสิ : โยมสละไม่ได้ เพราะใคร ๆ ก็รู้จักโยมว่ามีวาทะ"),
    (59, 190, 94, 203, "อย่างนี้"),
    (88, 212, 473, 234, "พระเถระจึงนำอุปมามาเปรียบเทียบอีก ๔ อุปมาเพื่อให้เจ้าปายาสิ"),
    (58, 238, 473, 255, "ทิฏฐิชั่ว คือ (๑) อุปมาด้วยนายกองเกวียน ๒ คน (๒) อุปมาด้วยคนทูนห่อ"),
    (59, 259, 362, 281, "(๓) อุปมาด้วยนักเลงสกา (๔) อุปมาด้วยคนหอบเปลือกป่าน"),
    (87, 285, 473, 307, "ในที่สุด เจ้าปายาสิทรงรับสารภาพว่า พระองค์ทรงพอพระทัยตั้งแต่"),
    (59, 311, 473, 331, "แรกแล้ว แต่ทรงประสงค์จะฟังปฏิภาณของท่านพระกุมารกัสสปะต่อไป"),
    (58, 330, 474, 353, "พอพระทัย แล้วได้ทรงแสดงตนเป็นพุทธมามกะขอถึงพระรัตนตรัยเ"),
    (58, 363, 78, 375, "ชีวิต"),
    (88, 387, 476, 399, "นอกจากนี้ยังทรงขอให้ท่านพระกุมารกัสสปะอธิบายวิธีทำยัญ"),
    (58, 412, 202, 425, "สุขแก่พระองค์ตลอดกาลนาน"),
    (88, 430, 474, 452, "พระเถระได้ถวายคำแนะนำวิธีบูชายัญตามแบบพุทธว่า ยัญที่ไม่"),
)

# A small page that tests the three boundaries of the inline-enumeration
# guard: a marker at the margin after a short line, a marker at the item
# indent after a full line, and a marker at the margin after a full line.
_GUARD_PAGE = (
    (449, 55, 470, 71, "[๑]"),
    (88, 79, 470, 108, "ย่อหน้าแรกเริ่มที่ระยะย่อหน้าและยาวจนเต็มบรรทัด"),
    (59, 103, 471, 130, "บรรทัดต่อของย่อหน้าแรกที่ชิดขอบซ้ายและยาวเต็มบรรทัด"),
    (59, 124, 300, 150, "จบย่อหน้าแรกด้วยบรรทัดสั้น"),
    (59, 150, 471, 176, "(๑) ข้อแรกเริ่มที่ขอบซ้ายหลังบรรทัดสั้นและยาวเต็มบรรทัด"),
    (59, 175, 200, 198, "ต่อข้อแรกสั้น"),
    (89, 200, 471, 224, "๒. ข้อสองเริ่มที่ระยะย่อหน้าของรายการและยาวเต็มบรรทัด"),
    (59, 224, 471, 248, "(๓) ข้อสามเริ่มที่ขอบซ้ายหลังบรรทัดเต็มจึงเป็นการต่อเนื่อง"),
    (59, 248, 250, 270, "ต่อข้อสามสั้น"),
    (89, 272, 471, 296, "(๔) ข้อสี่เริ่มที่ระยะย่อหน้าหลังบรรทัดสั้นเป็นข้อใหม่แท้"),
    (89, 296, 471, 320, "๕. ข้อห้าเริ่มที่ระยะย่อหน้าหลังบรรทัดเต็มเป็นข้อใหม่แท้"),
)


def _layout_from(page: int, width: float, boxes) -> PageLayout:
    lines = []
    for number, (x0, y0, x1, y1, text) in enumerate(boxes):
        lines.append(
            LayoutLine(
                line_id=f"l{number}",
                text=text,
                bbox=(float(x0), float(y0), float(x1), float(y1)),
                block_index=number,
                line_index=0,
                source_order=number,
                row_index=number,
                column_index=0,
                reading_order=number,
                words=(),
            )
        )
    return PageLayout(page, width, 842.0, tuple(lines), "", None, False, (), ())


def _v9_p13_layout() -> PageLayout:
    lines = []
    for number, (x0, y0, x1, y1, text) in enumerate(_V9_P13):
        lines.append(
            LayoutLine(
                line_id=f"l{number}",
                text=text,
                bbox=(float(x0), float(y0), float(x1), float(y1)),
                block_index=number,
                line_index=0,
                source_order=number,
                row_index=number,
                column_index=0,
                reading_order=number,
                words=(),
            )
        )
    return PageLayout(13, 530.15, 842.0, tuple(lines), "", None, False, (), ())


class GuideTests(unittest.TestCase):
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

    def test_ordinary_guide_pages_keep_source_structure_and_flag_the_draft(self) -> None:
        drawn = ((9, 11), (9, 17), (9, 19), (9, 35), (9, 44), (10, 12), (10, 64), (10, 65))
        drafts = {
            (book, page): (_BOOKS[book]["draft_dir"] / f"page_{page:04d}.json").read_bytes()
            for book, page in drawn
        }
        try:
            with tempfile.TemporaryDirectory() as folder:
                for book, page in drawn:
                    english = _draft(book, page)
                    plain = _render(book, page, None, None)
                    path = Path(folder) / f"book{book}_page{page}.pdf"
                    linked = _render(book, page, english, path)
                    self.assertEqual(linked.note, GUIDE_NOTE, (book, page))
                    self.assertFalse(linked.translation_complete)
                    self.assertEqual(linked.status, "untranslated")
                    kept = _source_rows(linked.rows)
                    for before, after in zip(_source_rows(plain.rows), kept, strict=True):
                        if before.kind == "page_number":
                            self.assertEqual(after.kind, "page_number")
                            continue
                        self.assertEqual(after, before)
                    ambiguous = [row for row in linked.rows if row.flag == "ambiguous"]
                    self.assertTrue(ambiguous, (book, page))
                    source_text = " ".join(row.left for row in kept)
                    for row in ambiguous:
                        self.assertNotIn(row.left, source_text)
                    self.assertIn("พระ", source_text)
                    document = pymupdf.open(path)
                    try:
                        self.assertEqual(document.page_count, 1)
                        self.assertIn("[ambiguous]", document[0].get_text())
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
                    self.assertIn(GUIDE_NOTE, record.note)
                    self.assertFalse(record.translation_complete)
                    self.assertFalse(record.copies_source_relationships)
                    self.assertEqual(record.draft_links, ())
                    self.assertFalse(record.model_called)
                    self.assertEqual(record.render.rows, linked.rows)
                self._assert_titles(folder)
                self._assert_headings_and_paragraphs()
                self._assert_lists()
                self._assert_speakers()
                self._assert_folios(folder)
        finally:
            for (book, page), payload in drafts.items():
                file = _BOOKS[book]["draft_dir"] / f"page_{page:04d}.json"
                self.assertEqual(file.read_bytes(), payload)
                self.assertFalse(json.loads(payload)["accepted_translation"])

    def _assert_wrapped_items_stay_whole(self, rows) -> None:
        by_marker = {row.left[:2]: row for row in rows if row.left[:2] in ("๑.", "๒.", "๓.")}
        self.assertEqual(set(by_marker), {"๑.", "๒.", "๓."})
        self.assertIn("ประจักษ์", by_marker["๑."].left)
        self.assertIn("แล้วตอบเองก็มี", by_marker["๑."].left)
        self.assertIn("คัมภีร์นิทเทส", by_marker["๑."].left)
        self.assertNotIn("เคยยะ", by_marker["๑."].left)
        self.assertIn("เช่น ระเบียบคำในพระสูตรทั้งหลาย", by_marker["๒."].left)
        self.assertIn("คำในพระอภิธรรมทั้งหมด", by_marker["๓."].left)
        self.assertEqual(by_marker["๑."].edges, (by_marker["๑."].edges[0],))
        self.assertGreater(by_marker["๑."].edges[0], 0)
        # "(๑) ... (๒) ... (๓)" is an inline enumeration inside the opening paragraph.
        self.assertFalse(any(row.left.startswith("(๑)") for row in rows))
        opening = next(row for row in rows if row.left.startswith("พระสูตรที่มี"))
        for piece in ("(๑) งามในเบื้องต้น", "(๒) งามในท่ามกลาง", "พุทธภาษิตหรือสาวกภาษิต", "(๓) งามในที่สุด", "มังคลาจารย์", "สูตรที่มีความงามครบทั้ง ๓"):
            self.assertIn(piece, opening.left)
        # The indented line after a wrapped item starts its own paragraph.
        after = next(row for row in rows if row.left.startswith("นอกจากนี้"))
        self.assertNotIn("นอกจากนี้", opening.left)
        self.assertEqual(after.edges, (after.edges[0],))
        self.assertTrue(after.left.startswith("นอกจากนี้ พระสูตร"))
        self.assertNotIn("อย่างหนึ่งหรือหลายอย่าง", by_marker["๑."].left)
        self.assertIn("อย่างหนึ่งหรือหลายอย่าง", after.left)

    def test_wrapped_numbered_item_with_indented_first_line_stays_one_row(self) -> None:
        self._assert_wrapped_items_stay_whole(guide_flow_rows(_v9_p13_layout()))
        self._assert_wrapped_items_stay_whole(_source_rows(_render(9, 13, None, None).rows))
        real = guide_flow_rows(_layout(9, 13))
        starts = [row.left[:2] for row in real if row.left[:2] in ("๑.", "๒.", "๓.", "๔.", "๕.", "๖.")]
        self.assertEqual(starts, ["๑.", "๒.", "๓.", "๔.", "๕.", "๖."])
        self.assertEqual(sum(row.kind == "paragraph" for row in real), 8)

    def _assert_inline_enumeration_stays_in_prose(self, rows) -> None:
        # No row starts at "(๓)" or "(๑)": both markers wrapped onto a line start.
        self.assertFalse(any(row.left.startswith(("(๑)", "(๓)")) for row in rows))
        similes = next(row for row in rows if row.left.startswith("พระเถระจึงนำอุปมา"))
        for piece in ("(๑) อุปมาด้วยนายกองเกวียน", "(๒) อุปมาด้วยคนทูนห่อ", "(๓) อุปมาด้วยนักเลงสกา", "(๔) อุปมาด้วยคนหอบเปลือกป่าน"):
            self.assertIn(piece, similes.left)
        self.assertNotIn("ในที่สุด", similes.left)
        # The next indented line starts its own paragraph and keeps its wrapped lines.
        after = next(row for row in rows if row.left.startswith("ในที่สุด"))
        self.assertIn("แรกแล้ว แต่ทรงประสงค์", after.left)
        self.assertIn("พอพระทัย แล้วได้ทรง", after.left)
        self.assertNotIn("นอกจากนี้ยังทรงขอ", after.left)

    def test_inline_enumeration_wrapped_to_the_margin_stays_in_its_paragraph(self) -> None:
        self._assert_inline_enumeration_stays_in_prose(guide_flow_rows(_layout_from(68, 530.15, _V10_P68)))
        self._assert_inline_enumeration_stays_in_prose(guide_flow_rows(_layout(10, 68)))
        rows = guide_flow_rows(_layout(9, 13))
        self.assertFalse(any(row.left.startswith("(๑)") for row in rows))
        opening = next(row for row in rows if row.left.startswith("พระสูตรที่มีองค์ประกอบ"))
        self.assertIn("(๓) งามในที่สุด", opening.left)

    def test_the_enumeration_guard_keeps_genuine_items_apart(self) -> None:
        rows = guide_flow_rows(_layout_from(1, 530.15, _GUARD_PAGE))
        texts = [row.left for row in rows if row.kind == "paragraph"]
        starts = [text[:3] for text in texts]
        # A marker at the margin after a SHORT line starts a new item.
        item_one = next(text for text in texts if text.startswith("(๑)"))
        self.assertIn("ต่อข้อแรกสั้น", item_one)
        self.assertNotIn("(๓)", item_one)
        # A marker at the margin after a FULL line stays in the open item.
        item_two = next(text for text in texts if text.startswith("๒."))
        self.assertIn("(๓) ข้อสามเริ่มที่ขอบซ้าย", item_two)
        self.assertIn("ต่อข้อสามสั้น", item_two)
        self.assertNotIn("(๓)", starts)
        # A marker at the item indent is always a new item, even after a full line.
        self.assertTrue(any(text.startswith("(๔)") for text in texts))
        self.assertTrue(any(text.startswith("๕.") for text in texts))
        item_four = next(text for text in texts if text.startswith("(๔)"))
        self.assertNotIn("๕.", item_four)
        # Genuine hanging items on real pages still start one row each.
        introduction = _source_rows(_render(9, 11, None, None).rows)
        markers = [row.left[:3] for row in introduction if row.left.startswith("(")]
        self.assertEqual(markers, ["(๑)", "(๒)", "(๓)", "(๔)", "(๕)", "(๖)"])

    def test_guide_route_precedes_the_preface_and_leaves_other_paths(self) -> None:
        for book, page in ((9, 17), (9, 51), (10, 68)):
            self.assertIsNotNone(preface_flow_rows(_layout(book, page)), (book, page))
            self.assertIsNotNone(guide_flow_rows(_layout(book, page)), (book, page))
        for book in (9, 10):
            for page in range(5, 11):
                self.assertIsNone(guide_flow_rows(_layout(book, page)), (book, page))
                self.assertIsNotNone(preface_flow_rows(_layout(book, page)), (book, page))
        for book, page in _NOT_GUIDE:
            self.assertIsNone(guide_flow_rows(_layout(book, page)), (book, page))
        with tempfile.TemporaryDirectory() as folder:
            for book, page, note in ((9, 3, VOLUME_TITLE_NOTE), (9, 4, IMPRINT_NOTE), (9, 5, PREFACE_NOTE), (10, 5, PREFACE_NOTE)):
                record = write_routed_page(
                    Path(folder) / f"keep_{book}_{page}.pdf",
                    "The saved line stays with its own layout.",
                    pdf_page=page,
                    source_thai=self.texts[book][page],
                    pdf_path=_BOOKS[book]["pdf_path"],
                    extracted_pages_path=_BOOKS[book]["extracted_pages_path"],
                    classification=self.classes[book][page],
                )
                self.assertIn(note, record.note, (book, page))
                self.assertNotIn(GUIDE_NOTE, record.note, (book, page))

    def test_embedded_structures_stay_on_the_current_writer(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for book, page in _EMBEDDED:
                self.assertIsNone(guide_flow_rows(_layout(book, page)), (book, page))
                english = _draft(book, page)
                routed = Path(folder) / f"route_{book}_{page}.pdf"
                plain = Path(folder) / f"plain_{book}_{page}.pdf"
                record = write_routed_page(
                    routed,
                    english,
                    pdf_page=page,
                    source_thai=self.texts[book][page],
                    pdf_path=_BOOKS[book]["pdf_path"],
                    extracted_pages_path=_BOOKS[book]["extracted_pages_path"],
                    classification=self.classes[book][page],
                )
                write_translation_pdf(plain, english, self.texts[book][page], source_layout=_layout(book, page))
                self.assertEqual(record.route, CURRENT_ROUTE, (book, page))
                self.assertIsNone(record.render, (book, page))
                self.assertNotIn(GUIDE_NOTE, record.note, (book, page))
                self.assertFalse(record.translation_complete)
                routed_text = "".join(page.get_text() for page in pymupdf.open(routed))
                plain_text = "".join(page.get_text() for page in pymupdf.open(plain))
                pymupdf.open(routed).close()
                self.assertEqual(routed_text, plain_text, (book, page))
                if (book, page) in ((10, 22), (10, 23)):
                    self.assertIn("18", routed_text)
                    self.assertNotIn("[22]", routed_text)
                    self.assertNotIn("[23]", routed_text)

    def _assert_titles(self, folder: str) -> None:
        expected = ((9, 11, "บทนำ"), (9, 17, "พรหมชาลสูตร"), (10, 12, "มหาปทานสูตร"))
        for book, page, needle in expected:
            rows = _render(book, page, None, None).rows
            titles = [row.left for row in rows if row.kind == "centered"]
            self.assertTrue(any(needle in title for title in titles), (book, page, titles))
            document = pymupdf.open(Path(folder) / f"book{book}_page{page}.pdf")
            try:
                words = _words(document[0], needle)
                title = max(words, key=lambda word: float(word[0]))
                band = [word for word in document[0].get_text("words") if abs(float(word[1]) - float(title[1])) <= 3]
                mid = (min(word[0] for word in band) + max(word[2] for word in band)) / 2
                self.assertLess(abs(mid - PAGE_WIDTH / 2), 30, (book, page))
            finally:
                document.close()

    def _assert_headings_and_paragraphs(self) -> None:
        rows = _source_rows(_render(9, 17, _draft(9, 17), None).rows)
        headings = [row.left for row in rows if row.kind == "heading"]
        self.assertIn("๑.๑ ที่มาของชื่อ", headings)
        self.assertIn("๑.๒ ที่มาของพระสูตร", headings)
        paragraphs = [row.left for row in rows if row.kind == "paragraph"]
        self.assertTrue(any("พรหมชาลสูตร แปลว่า" in text and "หมายถึงพระสัพพัญญุตญาณ" in text for text in paragraphs))
        self.assertFalse(any("๑.๒ ที่มาของพระสูตร" in text for text in paragraphs))
        volume_ten = _source_rows(_render(10, 12, None, None).rows)
        self.assertIn("๑.๑ ที่มาของชื่อ", [row.left for row in volume_ten if row.kind == "heading"])
        section = _source_rows(_render(9, 35, None, None).rows)
        self.assertIn("๔.๔ ใจความสำคัญของพระสูตร", [row.left for row in section if row.kind == "heading"])

    def _assert_lists(self) -> None:
        introduction = _source_rows(_render(9, 11, None, None).rows)
        first = next(row for row in introduction if row.left.startswith("(๑)"))
        self.assertIn("ประโยชน์ผู้อื่น", first.left)
        self.assertGreater(first.edges[1], first.edges[0])
        doctrines = _source_rows(_render(9, 19, None, None).rows)
        fifth = next(row for row in doctrines if row.left.startswith("๕."))
        self.assertIn("ไม่เที่ยง", fifth.left)
        self.assertGreater(fifth.edges[1], fifth.edges[0])
        self.assertFalse(any(row.kind == "centered" and row.left.startswith("๙.") for row in doctrines))
        qualities = _source_rows(_render(9, 35, None, None).rows)
        birth = next(row for row in qualities if row.left.startswith("๑."))
        self.assertIn("เจ็ดชั่วบรรพบุรุษ", birth.left)
        self.assertGreater(birth.edges[1], birth.edges[0])
        split = next(row for row in introduction if row.flag == "uncertain")
        self.assertIn("เพราะผลิตประโยชน์", split.left)
        self.assertIn("คือก่อให้เกิดผล", split.left)
        sentence = next(row for row in qualities if row.flag == "uncertain")
        self.assertIn("พอโสณทัณฑพราหมณ์ตอบจบ", sentence.left)
        self.assertIn("พวกพราหมณ์ที่มาด้วย", sentence.left)

    def _assert_speakers(self) -> None:
        rows = _source_rows(_render(10, 64, None, None).rows)
        self.assertFalse(any(row.kind == "columns" for row in rows))
        blind = next(row for row in rows if row.left.startswith("พระเถระ") and "ไม่อาจเห็นรูป" in row.left)
        self.assertNotIn("พระเถระ :", blind.left)
        self.assertIn("ไม่อาจเห็นรูป", blind.left)
        labelled = next(row for row in rows if row.left.startswith("พระเถระ :"))
        self.assertIn("ผู้ไปเกิดเป็นเทพ", labelled.left)
        payasi = _source_rows(_render(10, 65, None, None).rows)
        self.assertTrue(any(row.left.startswith("เถ้าปายาสิ") for row in payasi))
        self.assertFalse(any("Pāyāsi" in row.left for row in payasi))

    def _assert_folios(self, folder: str) -> None:
        even = _render(10, 12, None, None)
        self.assertEqual([row.left for row in even.rows if row.kind == "page_number"], ["[๘]"])
        odd = _render(9, 17, None, None)
        self.assertEqual([row.left for row in odd.rows if row.kind == "page_number"], ["[๑๓]"])
        broken = _render(9, 44, None, None)
        self.assertEqual([row.left for row in broken.rows if row.kind == "page_number"], ["[๔๐"])
        self.assertTrue(any(row.flag == "uncertain" and "สามัญญผล" in row.left and "ความเป็นสมณะ" in row.left for row in broken.rows))
        for book, page in ((10, 22), (10, 23)):
            self.assertIsNone(guide_flow_rows(_layout(book, page)))
            self.assertIn("[๑๘]", self.texts[book][page])
        checks = ((10, 12, "[8]", False), (9, 17, "[13]", True), (9, 44, "[40", False))
        for book, page, needle, on_right in checks:
            document = pymupdf.open(Path(folder) / f"book{book}_page{page}.pdf")
            try:
                words = _words(document[0], needle)
                edge = max(word[2] for word in words)
                if on_right:
                    self.assertGreater(min(word[0] for word in words), PAGE_WIDTH / 2)
                else:
                    self.assertLess(edge, PAGE_WIDTH / 2)
            finally:
                document.close()

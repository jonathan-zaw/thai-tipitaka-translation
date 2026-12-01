"""Paired rendering of Volume 9 PDF pages 13, 35 and 67, written to temp files.

``use_pairing`` is off by default and changes nothing. With it on, an
ordinary guide page and a contents page put English in a source paragraph
or title only where ``paragraph_pairing`` has evidence. Everything else
keeps its Thai and is marked. A drawn English page shows where the English
sits; it does not show that the English is correct. PDF page numbers start
at 1 and are not the printed folios.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
TESTS_DIR = Path(__file__).resolve().parent
for folder in (SRC_DIR, TESTS_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import pymupdf  # noqa: E402

import geometry_parity as parity  # noqa: E402
from classified_pdf import GUIDE_NOTE, GUIDE_PAIRED_NOTE, _shown, _split_indented_line, guide_flow_rows  # noqa: E402
from layout_diagnostic import BOOKS, _classification_by_page  # noqa: E402
from layout_validation import validate_rendered_page  # noqa: E402
from page_pdf_route import write_routed_page  # noqa: E402
from paragraph_pairing import contents_items  # noqa: E402


V9 = PROJECT_ROOT / "data" / "output" / "v9_english"
_THAI = re.compile(r"[ก-๎]")


def _render(page: int, destination: Path, use_pairing: bool | None):
    spec = BOOKS[9]
    thai = next(
        item["text"]
        for item in json.loads(spec.extracted_path.read_text(encoding="utf-8"))
        if int(item["page"]) == page
    )
    english = json.loads((V9 / "drafts" / f"page_{page:04d}.json").read_text(encoding="utf-8"))["text"]
    kwargs = {} if use_pairing is None else {"use_pairing": use_pairing}
    record = write_routed_page(
        destination,
        english,
        pdf_page=page,
        source_thai=thai,
        pdf_path=spec.pdf_path,
        extracted_pages_path=spec.extracted_path,
        classification=_classification_by_page(spec.classification_path)[page],
        **kwargs,
    )
    text = "".join(sheet.get_text() for sheet in pymupdf.open(destination)).replace("\xa0", " ")
    return record, text


class PairedGuidePageTests(unittest.TestCase):
    def test_the_default_is_unchanged(self) -> None:
        baseline = json.loads(parity.BASELINE_PATH.read_text(encoding="utf-8"))["pages"]
        with tempfile.TemporaryDirectory() as folder:
            for page in (13, 35):
                record, text = _render(page, Path(folder) / f"p{page}.pdf", None)
                explicit, explicit_text = _render(page, Path(folder) / f"q{page}.pdf", False)
                self.assertEqual(record.render.note, GUIDE_NOTE)
                self.assertEqual(text, explicit_text)
                self.assertEqual(record.render.rows, explicit.render.rows)
                self.assertEqual(parity.row_hash(guide_flow_rows(parity.layout_for(9, page))), baseline[f"9:{page}"]["guide"]["sha256"])
                self.assertTrue(_THAI.search(text), "the unpaired page still draws the Thai source")
                self.assertGreaterEqual(text.count("[ambiguous]"), 8)

    def _paired(self, page: int):
        with tempfile.TemporaryDirectory() as folder:
            record, text = _render(page, Path(folder) / f"p{page}.pdf", True)
        return record, text

    def test_page_13_english_replaces_thai_in_place(self) -> None:
        record, text = self._paired(13)
        source = guide_flow_rows(parity.layout_for(9, 13))
        rows = record.render.rows
        self.assertEqual(record.render.note, GUIDE_PAIRED_NOTE)
        self.assertEqual(record.render.status, "rendered")
        self.assertFalse(record.translation_complete)
        self.assertFalse(record.model_called)
        self.assertFalse(record.certifies_semantic_accuracy)
        self.assertIsNone(_THAI.search(text))
        self.assertEqual(len(rows), len(source))
        for before, after in zip(source, rows):
            self.assertEqual((before.kind, before.edges), (after.kind, after.edges))
        self.assertEqual([row.flag for row in rows], ["", "supported", "supported", "", "", "", "", "", ""])
        self.assertEqual(rows[0].kind, "page_number")
        self.assertEqual(rows[0].left, "[9]")
        self.assertTrue(rows[1].left.startswith("A sutta having all three"))
        self.assertTrue(rows[2].left.startswith("In addition"))
        self.assertEqual([row.left[:2] for row in rows[3:]], ["1.", "2.", "3.", "4.", "5.", "6."])
        self.assertEqual(record.render.pairing.stats["paired"], 8)
        self.assertNotIn("[unresolved]", text)
        self.assertNotIn("[ambiguous]", text)

    def test_page_35_heading_list_and_folio_keep_their_order(self) -> None:
        record, text = self._paired(35)
        source = guide_flow_rows(parity.layout_for(9, 35))
        rows = record.render.rows
        self.assertIsNone(_THAI.search(text))
        for before, after in zip(source, rows):
            self.assertEqual((before.kind, before.edges), (after.kind, after.edges))
        kinds = [row.kind for row in rows]
        self.assertEqual(kinds[0], "page_number")
        self.assertEqual(rows[1].kind, "heading")
        self.assertEqual(rows[1].left, "4.4 Main Essence of the Sutta")
        self.assertEqual(rows[0].left, "[31]")
        anchors = [re.match(r"(\d+(?:\.\d+)?)\.? ", row.left).group(1) for row in rows if re.match(r"\d+(?:\.\d+)? ", row.left) or re.match(r"\d+\. ", row.left)]
        self.assertEqual(anchors, ["4.4", "1", "2", "3", "4", "5"])
        positions = [text.index(marker) for marker in ("4.4 Main", "1. Having good birth", "2. Being able", "3. Having a good", "4. Having virtue", "5. Having wisdom")]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual([row.flag for row in rows if row.flag], ["supported"] * 4)

    def test_uncertain_paragraphs_keep_their_thai_and_are_flagged(self) -> None:
        # Page 55's counts differ, so only the anchored heading is paired.
        record, text = self._paired(55)
        self.assertEqual(record.render.status, "partial")
        self.assertEqual(text.count("[unresolved]"), 6)
        self.assertEqual(text.count("[ambiguous]"), 13)
        self.assertTrue(_THAI.search(text))
        paired = [row for row in record.render.rows if row.flag == ""]
        self.assertEqual(sum(row.kind == "heading" for row in paired), 1)
        # Page 19 pairs 14 paragraphs and leaves its last one in Thai.
        record19, text19 = self._paired(19)
        self.assertEqual(text19.count("[unresolved]"), 1)
        self.assertEqual(text19.count("[ambiguous]"), 1)
        self.assertEqual([row.flag for row in record19.render.rows].count("unresolved"), 1)


class PairedContentsPageTests(unittest.TestCase):
    def test_the_default_keeps_the_thai_titles(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            record, text = _render(67, Path(folder) / "p67.pdf", None)
        self.assertTrue(_THAI.search(text))
        self.assertNotIn("On What Is Impossible", text)
        # The default order is the text layer's, which prints the folio last.
        self.assertEqual(text.splitlines()[-1], "[๖๓]")
        self.assertFalse(any(flag.code == "paired_title" for flag in record.draft_flags))

    def test_page_67_titles_numbers_headings_and_folio(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            record, text = _render(67, Path(folder) / "p67.pdf", True)
        lines = text.splitlines()
        self.assertIsNone(_THAI.search(text))
        self.assertEqual(record.route, "confirmed_nonscripture")
        self.assertFalse(record.translation_complete)
        self.assertFalse(record.model_called)
        # The folio is printed first, as on the source page, and the Thai digits of every
        # destination number are kept beside their titles.
        self.assertEqual(lines[0], "[63]")
        numbers = [line for line in lines if re.fullmatch(r"[๐-๙]{2}", line)]
        self.assertEqual(numbers, ["๔๓", "๔๔", "๔๕", "๔๕", "๔๖", "๔๘", "๕๐", "๕๑", "๕๓", "๕๔", "๕๖", "๕๗", "๕๘", "๕๙", "๖๐", "๖๒", "๖๓", "๖๕", "๖๗"])
        self.assertEqual(lines[1:5], ["On What Is Impossible", "๔๓", "On the Round of Rebirth Established by Sect Leaders", "๔๔"])
        at = lines.index("2. Sāmaññaphala Sutta")
        self.assertEqual(lines[at - 1], "๔๖")
        self.assertEqual(lines[at + 1], "The Story of King Ajātasattu and the Royal Ministers")
        self.assertEqual(lines[at + 2], "๔๘")
        gloss = lines.index("The Doctrine of Teacher Pūraṇa Kassapa")
        self.assertTrue(lines[gloss + 1].strip().startswith("Akiriyavāda = the doctrine of inaction"))
        self.assertEqual(lines[gloss + 2], "๕๓")
        evidence = [flag for flag in record.draft_flags if flag.code == "paired_title"]
        # 19 entry titles, 7 headings and gloss lines, and the folio.
        self.assertEqual(len(evidence), 27)
        self.assertTrue(all("established pairing:" in flag.detail for flag in evidence))
        self.assertTrue(any("equals sign" in flag.detail for flag in evidence))

    def test_a_contents_page_with_a_refused_block_keeps_that_block_in_thai(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            record, text = _render(65, Path(folder) / "p65.pdf", True)
        # The six heading lines before the first destination number could not be ordered.
        self.assertTrue(_THAI.search(text))
        self.assertIn("The shorter section on virtue", text)
        linked = [link for link in record.draft_links if link.status == "linked"]
        self.assertGreater(len(linked), 15)


# Phase 3B batches: (pairs, unresolved, ambiguous) as drawn with use_pairing, for each page.
# A guide page's pairs are its established plus supported pairings; a contents page's are its
# linked titles. Any change to a count fails the test, so nothing moves silently. The ten anchorless
# preface pages (5-10, 36, 37, 40, 57) and the seven special-layout pages (3, 4, 15, 16, 23, 48, 58)
# are not in a batch.
BATCH_A = {  # fully paired by established evidence
    20: (17, 0, 0), 21: (15, 0, 0), 22: (12, 0, 0), 27: (7, 0, 0),
    66: (28, 0, 0), 68: (27, 0, 0), 69: (26, 0, 0), 70: (26, 0, 0), 71: (27, 0, 0), 73: (13, 0, 0),
}
BATCH_B = {  # fully paired, with supported (count-and-shape) pairs beside anchors
    14: (12, 0, 0), 17: (6, 0, 0), 24: (6, 0, 0), 25: (9, 0, 0), 28: (7, 0, 0), 29: (7, 0, 0),
    30: (8, 0, 0), 32: (11, 0, 0), 33: (6, 0, 0), 34: (7, 0, 0), 38: (7, 0, 0), 42: (9, 0, 0),
    46: (7, 0, 0), 47: (9, 0, 0), 49: (5, 0, 0), 50: (7, 0, 0), 51: (11, 0, 0), 52: (9, 0, 0),
    54: (10, 0, 0), 56: (10, 0, 0),
}
BATCH_C = {  # partly paired: the rest keep their Thai, marked unresolved, and the unused English is ambiguous
    11: (6, 4, 4), 12: (1, 8, 8), 18: (7, 5, 4), 19: (14, 1, 1), 26: (8, 2, 2), 31: (9, 5, 5),
    39: (6, 3, 3), 41: (5, 5, 7), 43: (4, 3, 1), 44: (8, 2, 2), 45: (7, 3, 3), 53: (5, 3, 3),
    55: (1, 6, 13), 65: (18, 6, 9), 72: (21, 2, 2),
}
# Contents page 65 prints no folio. Its bracketed numbers are destination numbers for the front-matter
# entries, which the pairing sets aside with the folios, so those entries stay unresolved.
PAGES_WITHOUT_A_FOLIO = {65}
BATCHES = {"A": BATCH_A, "B": BATCH_B, "C": BATCH_C}


def _alnum(text: str) -> str:
    return re.sub(r"[\W_]+", "", text)


class BatchTests(unittest.TestCase):
    """Every page in a batch renders to one sheet and keeps its structure.

    The checks cover the page shape and the drawn text. They do not show
    that any English line is a correct translation of its Thai.
    """

    def _check(self, page: int, expected: tuple[int, int, int]) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"p{page}.pdf"
            record, text = _render(page, path, True)
            sheet = pymupdf.open(path)
            self.assertEqual(sheet.page_count, 1)
            english = json.loads((V9 / "drafts" / f"page_{page:04d}.json").read_text(encoding="utf-8"))["text"]
            report = validate_rendered_page(path, english=english, route_name=record.route)
            for name in ("page_boundaries", "word_overlap", "page_area"):
                self.assertEqual(report.check(name).status, "passed", (page, name))
        self.assertFalse(record.translation_complete)
        self.assertFalse(record.model_called)
        unresolved, ambiguous = text.count("[unresolved]"), text.count("[ambiguous]")
        if record.render is not None:
            source = guide_flow_rows(parity.layout_for(9, page))
            rows = record.render.rows
            for before, after in zip(source, rows):
                self.assertEqual((before.kind, before.edges), (after.kind, after.edges), page)
                if after.flag == "unresolved":
                    self.assertEqual(before.left, after.left, page)
            pairing = record.render.pairing
            for pair in pairing.pairs:
                self.assertIn(_alnum(pair.english), _alnum(text), (page, pair.source_id))
            self.assertEqual(sum(row.flag == "unresolved" for row in rows), unresolved, page)
            self.assertEqual(sum(row.flag == "ambiguous" for row in rows), ambiguous, page)
            pairs = len(pairing.pairs)
            if any(row.kind == "page_number" for row in rows):
                self.assertEqual(rows[0].kind, "page_number", page)
            # Draft lines that met no source row follow every source row.
            flags = [row.flag for row in rows]
            if "ambiguous" in flags:
                first = flags.index("ambiguous")
                self.assertTrue(all(flag == "ambiguous" for flag in flags[first:]), page)
        else:
            lines = text.splitlines()
            if page not in PAGES_WITHOUT_A_FOLIO:
                self.assertRegex(lines[0], r"^\[[0-9๐-๙]+\]$", page)
            numbers = [item.text.strip() for item in contents_items(parity.layout_for(9, page)) if item.kind == "number"]
            self.assertEqual([line.strip() for line in lines if re.fullmatch(r"[๐-๙]{1,3}", line.strip())], numbers, page)
            pairs = sum(1 for link in record.draft_links if link.status == "linked")
        self.assertEqual((pairs, unresolved, ambiguous), expected, page)
        if expected[1] == 0 and expected[2] == 0:
            self.assertIsNone(_THAI.search(text.replace("๐", "")) if record.render is not None else None, page)

    def _run(self, name: str) -> None:
        for page, expected in BATCHES[name].items():
            with self.subTest(batch=name, page=page):
                self._check(page, expected)

    def test_batch_a_established_pages(self) -> None:
        self._run("A")

    def test_batch_c_partly_paired_pages_flag_what_they_leave(self) -> None:
        self._run("C")
        with tempfile.TemporaryDirectory() as folder:
            for page in BATCH_C:
                record, text = _render(page, Path(folder) / f"p{page}.pdf", True)
                if record.render is not None:
                    unresolved = [row for row in record.render.rows if row.flag == "unresolved"]
                    self.assertTrue(unresolved, page)
                    self.assertTrue(all(_THAI.search(row.left) for row in unresolved), page)
                    self.assertEqual(record.render.status, "partial", page)
                self.assertIn("[unresolved]", text, page)
                self.assertIn("[ambiguous]", text, page)

    def test_batch_b_pages_with_supported_pairs(self) -> None:
        self._run("B")
        # A supported pair is drawn as plain English whether or not its row is indented.
        with tempfile.TemporaryDirectory() as folder:
            for page in (24, 33):
                record, text = _render(page, Path(folder) / f"p{page}.pdf", True)
                self.assertTrue(any(row.flag == "supported" for row in record.render.rows), page)
                self.assertNotIn("[supported]", text, page)


class OtherPagesAndSplitTests(unittest.TestCase):
    def test_pages_without_a_guide_or_contents_route_are_not_affected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for page in (59, 323):
                plain_record, plain = _render(page, Path(folder) / f"a{page}.pdf", None)
                paired_record, paired = _render(page, Path(folder) / f"b{page}.pdf", True)
                self.assertEqual(plain, paired, page)
                self.assertEqual(plain_record.route, paired_record.route)

    def test_the_baseline_still_matches(self) -> None:
        baseline = json.loads(parity.BASELINE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(parity.compare_to_baseline(parity.current_snapshot(), baseline), [])

    def test_latin_text_breaks_at_a_space_and_thai_is_unchanged(self) -> None:
        from classified_pdf import _body_font
        from translation_pdf import font_path_for

        english = "In addition each sutta in the Sutta Piṭaka possesses one or more forms among the nine forms of the word"
        font = _body_font(font_path_for(english))
        first, rest = _split_indented_line(english, 150.0, 9.0, font)
        self.assertTrue(first and rest)
        self.assertEqual(first + " " + rest, english)
        self.assertEqual(english[len(first)], " ")
        thai = "พระสูตรที่มีองค์ประกอบครบทั้งสามส่วนนี้ถือว่ามีความงามสามอย่างคือ งามในเบื้องต้นด้วยนิทานวจนะ"
        thai_font = _body_font(font_path_for(thai))
        first_t, rest_t = _split_indented_line(thai, 150.0, 9.0, thai_font)
        self.assertEqual(first_t + rest_t, thai)
        # The Thai split is the character-level one: the first line is as long as fits.
        self.assertGreater(thai_font.text_length(first_t + thai[len(first_t)], fontsize=9.0), 150.0)


if __name__ == "__main__":
    unittest.main()

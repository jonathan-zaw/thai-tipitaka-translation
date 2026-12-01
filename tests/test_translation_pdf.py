"""Translation PDFs must keep diacritics and quotation marks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pymupdf  # noqa: E402

from translation_pdf import (  # noqa: E402
    finish_broken_sentences,
    layout_blocks,
    romanize_thai_name,
    unicode_font_path,
    write_translation_pdf,
)


class TranslationPdfTests(unittest.TestCase):
    def test_diacritics_and_quotes_survive(self) -> None:
        unicode_font_path()
        source = (
            "Sūtra\n"
            "Cūḷasīla\n"
            "The Saṅgha and the Tathāgata.\n"
            "“We do not know.”\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            extracted = "".join(page.get_text() for page in saved)
            saved.close()
        for char in "ūḷṅā“”":
            self.assertIn(char, extracted)
        self.assertLessEqual(extracted.count("?"), source.count("?"))

    def test_footnote_markers_four_to_nine_are_drawn_not_boxes(self) -> None:
        body = "1. First (a)¹ and (b)⁴ and (c)⁹."
        notes = "¹ One note.\n⁴ Four note.\n⁹ Nine note."
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, f"{body}\n{notes}")
            page = pymupdf.open(path)[0]
            text = page.get_text().replace("\xa0", " ")
            self.assertIn("⁴", text)
            self.assertIn("⁹", text)
            self.assertNotIn("˒", text)
            self.assertNotIn("˯", text)
            self.assertIn("Four note.", text)
            marks = [
                span
                for block in page.get_text("dict")["blocks"]
                for line in block.get("lines", [])
                for span in line["spans"]
                if span["text"] in {"⁴", "⁹"}
            ]
            # each marker is drawn twice: once after its word, once before its note
            self.assertEqual(len(marks), 4)

    def test_footnotes_print_in_number_order(self) -> None:
        text = "1. First (a)¹ and (b)² and (c)³.\n⁴ Four note.\n⁵ Five note.\n¹ One note.\n² Two note.\n³ Three note."
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, text)
            extracted = pymupdf.open(path)[0].get_text().replace("\xa0", " ")
        order = [extracted.index(note) for note in ("One note.", "Two note.", "Three note.", "Four note.", "Five note.")]
        self.assertEqual(order, sorted(order))

    def test_pdf_with_thai_digits_is_kept(self) -> None:
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, "[22] ๒. The Blessed One ± the rest.\n")
            self.assertTrue(path.is_file())

    def test_thai_digits_do_not_fail_the_pdf_check(self) -> None:
        from translation_pdf import _dropped_characters

        self.assertEqual(_dropped_characters("house ๒๓๔", "house "), "")
        self.assertEqual(_dropped_characters("margin ± error", "margin  error"), "")
        self.assertIn("ā", _dropped_characters("Tathāgata", "Tathagata"))

    def test_title_page_keeps_opening_and_footnotes_apart(self) -> None:
        blocks = layout_blocks(
            "Suttanta Piṭaka\n"
            "Dīgha Nikāya\n"
            "1. Brahmajāla Sutta\n"
            "The Story of Suppiya\n"
            "[1] Thus have I heard.\n"
            "At one time the Blessed One was traveling.\n"
            "[2] Afterward, the Blessed One stayed there.\n"
            "¹ The word I refers to Ānanda.\n"
        )
        kinds = [block.kind for block in blocks]
        self.assertEqual(kinds[:4], ["title", "title", "numbered_title", "title"])
        self.assertEqual(blocks[4].kind, "paragraph")
        self.assertIn("At one time", blocks[4].text)
        self.assertEqual(blocks[-1].kind, "footnote")

    def test_a_sentence_after_the_page_number_is_body_text(self) -> None:
        blocks = layout_blocks(
            "Sutta Piṭaka\n"
            "14\n"
            "[1. Brahmajāla\n"
            "having such and such a lifespan, they arose in this realm.\n"
            "The third ground\n"
            "[33]\n"
            "3. Furthermore, the ascetics hold that view.\n"
        )
        kinds = [block.kind for block in blocks]
        self.assertEqual(kinds[:3], ["title", "page_number", "fragment"])
        self.assertEqual(blocks[3].kind, "paragraph")
        self.assertIn("having such", blocks[3].text)
        self.assertEqual(blocks[4].kind, "heading")
        self.assertEqual(blocks[4].text, "The third ground")

    def test_a_bracketed_preface_number_sits_in_the_left_corner(self) -> None:
        source = (
            "[2 ]\n"
            "Buddhism and the royal kingdom continued down to the present day.\n"
            "For this study the Tipitaka was translated into Thai.\n"
        )
        blocks = layout_blocks(source)
        self.assertEqual(blocks[0].kind, "page_number")
        self.assertEqual(blocks[0].text, "[2]")
        self.assertEqual(blocks[1].kind, "paragraph")
        self.assertIn("Buddhism and the royal kingdom", blocks[1].text)
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            number = _line_box(saved[0], "[2]")
            body = _line_box(saved[0], "Buddhism")
            saved.close()
        self.assertLess(number[1], body[1])
        self.assertLess(number[0], 90)

    def test_an_index_puts_the_term_on_the_left_and_the_locators_on_the_right(self) -> None:
        source = (
            "12\n"
            "The ancient teachers\n"
            "286/217\n"
            "Illness\n"
            "164/109, 190/139\n"
            "The one of broad wisdom 282/213, 284/216\n"
            "295/228, 300/234\n"
            "Wisdom\n"
            "57/31-33\n"
        )
        blocks = layout_blocks(source)
        rows = [block for block in blocks if block.kind == "index_row"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0].text, "The ancient teachers\n286/217")
        self.assertTrue(rows[2].text.startswith("The one of broad wisdom\n"))
        self.assertIn("295/228", rows[2].text)
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            term = _line_box(saved[0], "ancient")
            locators = _line_box(saved[0], "286/217")
            saved.close()
        self.assertLess(term[2], locators[0])

    def test_several_index_entries_on_one_line_become_separate_rows(self) -> None:
        source = (
            "406\n"
            "Golden banner 263/195, 266/197 Dhatarattha, clan 338/266 "
            "Dhanavati, brahmin lady 12/6 Dhamma 13/6-7, 14/9\n"
        )
        blocks = layout_blocks(source)
        rows = [block for block in blocks if block.kind == "index_row"]
        self.assertEqual(
            [block.text for block in rows],
            [
                "Golden banner\n263/195, 266/197",
                "Dhatarattha, clan\n338/266",
                "Dhanavati, brahmin lady\n12/6",
                "Dhamma\n13/6-7, 14/9",
            ],
        )
        sentence = "The note cites 12/6, 14/9 and the king 16/10, 18/12 in passing.\n"
        kinds = [block.kind for block in layout_blocks(sentence)]
        self.assertNotIn("index_row", kinds)

    def test_a_counted_index_keeps_the_count_with_the_locators(self) -> None:
        source = (
            "12\n"
            "Foundations of mindfulness: 4 (165/111, 289/222)\n"
            "Right efforts: 4 (402/336)\n"
            "The noble truths: 4 (155/99, 386/324)\n"
            "Great authorities: 4 (188/134-136)\n"
            "Set of 5\n"
            "Hindrances: 5 (382/316-317)\n"
        )
        blocks = layout_blocks(source)
        rows = [block for block in blocks if block.kind == "index_row"]
        self.assertEqual(rows[0].text, "Foundations of mindfulness\n4 (165/111, 289/222)")
        self.assertEqual(len(rows), 5)
        self.assertEqual(blocks[0].kind, "page_number")
        self.assertIn("Set of 5", [block.text for block in blocks if block.kind == "heading"])

    def test_a_two_column_index_uses_the_source_locator_rows(self) -> None:
        class _Line:
            def __init__(self, text: str, x: float, y: float) -> None:
                self.text = text
                self.bbox = (x, y, x + 80, y + 10)

        class _Layout:
            def __init__(self, lines: list[_Line]) -> None:
                self.lines = lines

        layout = _Layout(
            [
                _Line("12", 400, 40),
                _Line("สาวก", 60, 80),
                _Line("86/46, 168/113", 220, 80),
                _Line("สาวก, พระสงฆ์", 60, 110),
                _Line("159/104", 220, 110),
                _Line("สำนัก", 60, 140),
                _Line("76/43", 220, 140),
                _Line("สิขี", 60, 170),
                _Line("4/2", 220, 170),
            ]
        )
        english = "12\nDisciple\nDisciple, the Saṅgha\nResidence\nSikhī\n86/46\n"
        blocks = layout_blocks(english, source_layout=layout)
        rows = [block for block in blocks if block.kind == "index_row"]
        self.assertEqual(rows[0].text, "Disciple\n86/46, 168/113")
        self.assertEqual(rows[2].text, "Residence\n76/43")
        self.assertEqual(len(rows), 4)

    def test_a_chart_keeps_one_cell_row_across_the_page(self) -> None:
        class _Line:
            def __init__(self, text: str, x: float, y: float) -> None:
                self.text = text
                self.bbox = (x, y, x + 40, y + 10)

        class _Layout:
            def __init__(self, lines: list[_Line]) -> None:
                self.lines = lines

        layout = _Layout(
            [
                _Line("แผนภูมิที่ 1", 180, 40),
                _Line("ลำดับ", 50, 80),
                _Line("นาม", 140, 80),
                _Line("เมือง", 230, 80),
            ]
        )
        english = (
            "1\n2\n3\n4\n"
            "[9]\n"
            "Chart 1 Before Awakening\n"
            "No.\nName\nCity\n"
            "1\nVipassī\nBandhumatī\n"
        )
        blocks = layout_blocks(english, source_layout=layout)
        rows = [block.text for block in blocks if block.kind == "chart_row"]
        self.assertEqual(rows, ["No.\tName\tCity", "1\tVipassī\tBandhumatī"])
        self.assertEqual(blocks[0].kind, "page_number")

    def test_contents_titles_return_to_the_numbers_that_follow_them(self) -> None:
        source_thai = (
            "สารบัญ\n"
            "เรื่องแรก\n"
            "๑๐\n"
            "๒. หัวข้อที่ไม่มีเลข\n"
            "เรื่องที่มีสองเลข\n"
            "๑๑\n"
            "๑๒\n"
            "เรื่องท้าย\n"
            "๑๓\n"
            "เรื่องเพิ่ม\n"
            "๑๔\n"
            "[๓]\n"
        )
        english = (
            "10\n"
            "11\n"
            "12\n"
            "13\n"
            "14\n"
            "Contents\n"
            "The first account\n"
            "2.\n"
            "A heading with no number\n"
            "The account with two numbers\n"
            "The last account\n"
            "The extra account\n"
            "[3]\n"
        )
        blocks = layout_blocks(english, source_thai)
        rows = [block for block in blocks if block.kind == "contents_row"]
        self.assertEqual(
            [block.text for block in rows],
            [
                "The first account\n10",
                "The account with two numbers\n11 12",
                "The last account\n13",
                "The extra account\n14",
            ],
        )
        headings = [block.text for block in blocks if block.kind == "heading"]
        self.assertEqual(headings, ["Contents", "2. A heading with no number"])
        self.assertEqual(blocks[-1].kind, "page_number")
        self.assertEqual(blocks[-1].text, "[3]")

    def test_a_title_and_corner_on_one_line_keep_their_columns(self) -> None:
        source = (
            "18\n"
            "Series Title of This Book [4. Opening Discourse\n"
            "The sentence on this page continues from the page before.\n"
        )
        blocks = layout_blocks(source)
        self.assertEqual([block.kind for block in blocks[:3]], ["page_number", "title", "fragment"])
        self.assertEqual(blocks[1].text, "Series Title of This Book")
        self.assertEqual(blocks[2].text, "[4. Opening Discourse")
        self.assertEqual(blocks[3].kind, "paragraph")
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            number = _line_box(saved[0], "18")
            title = _line_box(saved[0], "Series")
            fragment = _line_box(saved[0], "Opening")
            body = _line_box(saved[0], "sentence")
            saved.close()
        self.assertLess(number[2], title[0])
        self.assertGreater(fragment[0], title[2])
        self.assertLess(title[3], body[1])

    def test_a_corner_fragment_printed_last_stays_on_the_header_row(self) -> None:
        source = (
            "22\n"
            "Sutta Piṭaka Dīghanikāya Sīlakkhandhavagga\n"
            "First basis\n"
            "[54]\n"
            "9. There is a case where the world is finite.\n"
            "Second basis\n"
            "[1. Brahmajāla\n"
        )
        blocks = layout_blocks(source)
        self.assertEqual(blocks[0].kind, "page_number")
        self.assertEqual(blocks[1].kind, "title")
        self.assertEqual(blocks[2].kind, "fragment")
        self.assertEqual(blocks[2].text, "[1. Brahmajāla")
        self.assertEqual(blocks[3].kind, "heading")
        self.assertEqual(blocks[3].text, "First basis")
        self.assertNotEqual(blocks[-1].text, "[1. Brahmajāla")
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            fragment = _line_box(saved[0], "Brahmajāla")
            title = _line_box(saved[0], "Sīlakkhandhavagga")
            basis = _line_box(saved[0], "First")
            number = _line_box(saved[0], "22")
            saved.close()
        self.assertLess(fragment[1], basis[1])
        self.assertGreater(fragment[0], title[2])
        self.assertLess(number[2], title[0])

    def test_paragraph_markers_stay_with_the_items_on_a_scripture_page(self) -> None:
        source = (
            "[\n"
            "7\n"
            "Middle Morality\n"
            "silk rugs adorned with gems.\n"
            "[16]\n"
            "6. The ascetic Gotama refrains from adornment.\n"
            "[17]\n"
            "7. The ascetic Gotama refrains from low talk.\n"
            "[18]\n"
            "8. The ascetic Gotama refrains from disputes.\n"
        )
        blocks = layout_blocks(source)
        kinds = [(block.kind, block.text) for block in blocks]
        self.assertNotIn("contents_row", [kind for kind, _text in kinds])
        self.assertNotIn(("fragment", "["), kinds)
        self.assertIn(("page_number", "7"), kinds)
        self.assertIn(("title", "Middle Morality"), kinds)
        self.assertIn(("marker", "[16]"), kinds)
        self.assertIn(("item", "6. The ascetic Gotama refrains from adornment."), kinds)
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            rows = _rows(saved[0])
            saved.close()
        marker = _row_containing(rows, "[16]")
        item = _row_containing(rows, "6. The ascetic")
        number = next(row for row in rows if row[2] == "7")
        self.assertLess(marker[0], item[0])
        self.assertLess(marker[1], 120)
        self.assertLess(item[1], number[1])

    def test_a_marker_before_a_sentence_stays_on_the_paragraph(self) -> None:
        source = (
            "Discourse]\n"
            "The Shorter Section on Morality\n"
            "3\n"
            "The bhikkhus replied, “They could not know, venerable sir.”\n"
            "The Blessed One said, “If that criticism is untrue, you should explain it.”\n"
            "[6]\n"
            "“Bhikkhus, even if others should speak in praise of me, do not be glad.”\n"
            "The Shorter Section on Morality\n"
            "[7]\n"
            "“Bhikkhus, when an ordinary person speaks praise, he speaks of morality.”\n"
            "[8]\n"
            "“When an ordinary person speaks in praise of the Tathāgata, he would say:”\n"
            "1. The ascetic Gotama has given up killing living beings.\n"
        )
        blocks = layout_blocks(source)
        kinds = [block.kind for block in blocks]
        self.assertNotIn("contents_row", kinds)
        texts = [block.text for block in blocks]
        self.assertIn("[6] “Bhikkhus, even if others should speak in praise of me, do not be glad.”", texts)
        self.assertIn("[7] “Bhikkhus, when an ordinary person speaks praise, he speaks of morality.”", texts)
        self.assertIn("[8] “When an ordinary person speaks in praise of the Tathāgata, he would say:”", texts)
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            box = _line_box(saved[0], "[6]")
            line = _row_containing(_rows(saved[0]), "[6]")
            saved.close()
        self.assertIn("Bhikkhus", line[2])
        self.assertLess(box[0], 80)

    def test_a_contents_list_keeps_each_title_with_its_number(self) -> None:
        blocks = layout_blocks(
            "About impossible things\n"
            "43\n"
            "Simile of fishermen casting a net\n"
            "45\n"
            "2. Sāmaññaphala Sutta\n"
            "The story of King Ajātasattu\n"
            "48\n"
            "Cūḷasīla\n"
            "65\n"
            "[63]\n"
        )
        rows = [block for block in blocks if block.kind == "contents_row"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0].text, "About impossible things\n43")
        self.assertEqual(rows[-1].text, "Cūḷasīla\n65")
        heading = next(block for block in blocks if block.text == "2. Sāmaññaphala Sutta")
        self.assertEqual(heading.kind, "heading")
        self.assertEqual(blocks[-1].kind, "page_number")
        self.assertEqual(blocks[-1].text, "[63]")
        unicode_font_path()
        source = "\n".join(
            "About impossible things\n43\nSimile of fishermen casting a net\n45\n"
            "The story of King Ajātasattu\n48\nCūḷasīla\n65".split("\n")
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contents.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            rows = _rows(saved[0])
            saved.close()
        title = _row_containing(rows, "About impossible things")
        number = _row_containing(rows, "43")
        self.assertLess(abs(title[0] - number[0]), 8)
        self.assertLess(title[1], number[1])

    def test_running_page_splits_a_marker_off_the_next_item(self) -> None:
        blocks = layout_blocks(
            "Sutta Piṭaka Dīghanikāya\n"
            "[1. Brahmajāla\n"
            "4\n"
            "[9]\n"
            "4. The ascetic Gotama has given up false speech.\n"
            "[10] 8. The ascetic Gotama refrains from destroying seeds.\n"
            "9. The ascetic Gotama eats only one meal.\n"
            "¹ The time prohibited for each case.\n"
        )
        kinds = [(block.kind, block.text) for block in blocks]
        self.assertIn(("page_number", "4"), kinds)
        self.assertIn(("fragment", "[1. Brahmajāla"), kinds)
        self.assertIn(("marker", "[9]"), kinds)
        self.assertIn(("marker", "[10]"), kinds)
        self.assertIn(("item", "8. The ascetic Gotama refrains from destroying seeds."), kinds)
        self.assertEqual(blocks[-1].kind, "footnote")

    def test_pdf_puts_the_footnote_below_the_body(self) -> None:
        unicode_font_path()
        source = (
            "Sutta Piṭaka\n"
            "[1. Brahmajāla\n"
            "4\n"
            "[9]\n"
            "4. The ascetic Gotama speaks the truth.\n"
            "[10] 8. The ascetic Gotama refrains from destroying seeds.\n"
            "¹ A note on the time.\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            rows = _rows(saved[0])
            saved.close()
        marker = _row_containing(rows, "[10]")
        item = _row_containing(rows, "8. The ascetic")
        note = _row_containing(rows, "A note on the time")
        number = _row_containing(rows, "4")
        header = _row_containing(rows, "Sutta Piṭaka")
        self.assertLess(marker[0], item[0])
        self.assertLess(item[0], note[0])
        self.assertLess(number[1], header[1])

    def test_a_thai_line_is_not_drawn_as_english(self) -> None:
        blocks = layout_blocks("สูตร]\nทิฏฐิ 62 สัสสตวาทะ 4\n15\nThe fourth ground\n")
        texts = [block.text for block in blocks]
        self.assertFalse(any("สูตร" in text or "ทิฏฐิ" in text for text in texts))
        self.assertIn("15", texts)
        self.assertIn("The fourth ground", texts)

    def test_odd_page_number_sits_on_the_right(self) -> None:
        unicode_font_path()
        source = "Sutta]\nThe intermediate section on virtue\n๕\n15. The ascetic Gotama refrains from accepting raw meat.\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            rows = _rows(saved[0])
            saved.close()
        number = _row_containing(rows, "5")
        title = _row_containing(rows, "intermediate section")
        fragment = _row_containing(rows, "Sutta]")
        self.assertLess(fragment[1], title[1])
        self.assertLess(title[1], number[1])

    def test_a_paragraph_marker_stays_out_of_the_page_number(self) -> None:
        source = (
            "Sutta]\n"
            "41\n"
            "1\n"
            "Being an Aristocrat Is the Most Excellent\n"
            "“He should receive them, worthy Gotama.”\n"
            "[18]\n"
            "The Blessed One said, “An aristocrat is still considered superior.”\n"
        )
        blocks = layout_blocks(source)
        self.assertEqual([block.text for block in blocks if block.kind == "page_number"], ["41"])
        paragraph = next(block for block in blocks if "Blessed One" in block.text)
        self.assertTrue(paragraph.text.startswith("[18]"))
        self.assertNotIn("1", [block.text for block in blocks if block.kind == "page_number"])
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            rows = _rows(saved[0])
            saved.close()
        number = _row_containing(rows, "41")
        title = _row_containing(rows, "Aristocrat")
        self.assertLess(title[1], number[1])

    def test_a_marker_printed_before_the_folio_stays_in_the_paragraph(self) -> None:
        source = (
            "Suttanta Piṭaka Dīgha Nikāya\n"
            "Summary of Eternalism\n"
            "[35]\n"
            "16\n"
            "[35] bhikkhus, those ascetics hold the doctrine of eternity.\n"
        )
        blocks = layout_blocks(source)
        self.assertEqual([block.text for block in blocks if block.kind == "page_number"], ["16"])
        body = " ".join(block.text for block in blocks if block.kind in {"paragraph", "marker"})
        self.assertEqual(body.count("[35]"), 1)

    def test_a_repeated_folio_is_printed_once(self) -> None:
        source = (
            "[sutta]\n"
            "The Sixty-Two Views\n"
            "13\n"
            "13\n"
            "Bhikkhus, this is the first ground on which they rely and which they take up.\n"
        )
        blocks = layout_blocks(source)
        self.assertEqual([block.text for block in blocks if block.kind == "page_number"], ["13"])

    def test_title_page_has_a_short_rule_under_the_series_title(self) -> None:
        unicode_font_path()
        source = (
            "Suttanta Piṭaka\n"
            "Dīgha Nikāya, Sīlakkhandhavagga\n"
            "Homage to the Blessed One, the Arahant, the Fully Enlightened One.\n"
            "1. Brahmajāla Sutta\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            lines = [
                item
                for item in saved[0].get_drawings()
                if item.get("items") and any(op[0] == "l" for op in item["items"])
            ]
            series = _row_containing(_rows(saved[0]), "Sīlakkhandhavagga")
            homage = _row_containing(_rows(saved[0]), "Homage")
            saved.close()
        self.assertEqual(len(lines), 1)
        rule_y = lines[0]["items"][0][1].y
        self.assertLess(series[0], rule_y)
        self.assertLess(rule_y, homage[0])

    def test_thai_marker_digits_become_arabic_and_an_echo_is_dropped(self) -> None:
        blocks = layout_blocks("[๓] ครั้นเวลาใกล้รุ่ง\n[๓] Then, at the near approach of dawn.\n[๔] Thereupon.\n")
        self.assertEqual([block.text for block in blocks], [
            "[3] Then, at the near approach of dawn.",
            "[4] Thereupon.",
        ])

    def test_a_short_title_after_an_item_is_a_heading(self) -> None:
        blocks = layout_blocks(
            "[9]\n"
            "4. The ascetic Gotama refrains from false speech.\n"
            "Minor section closed.\n"
            "Middle section\n"
            "[11] When an ordinary person speaks, he would speak thus.\n"
        )
        self.assertEqual(
            [block.kind for block in blocks],
            ["marker", "item", "heading", "heading", "paragraph"],
        )

    def test_a_thai_heading_is_left_off_the_english_page(self) -> None:
        unicode_font_path()
        source = "5\nมัชฌิมศีล\n]\n15. The ascetic Gotama refrains from accepting raw meat.\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            extracted = saved[0].get_text()
            saved.close()
        self.assertNotIn("มัชฌิม", extracted)
        self.assertIn("the intermediate section on virtue", extracted)
        self.assertIn("15. The ascetic", extracted)

    def test_a_plain_page_centers_its_title_and_fills_the_width(self) -> None:
        source = "Preface\n" + ("The Tipitaka is a scripture used for study. " * 12)
        blocks = layout_blocks(source)
        self.assertEqual(blocks[0].kind, "heading")
        self.assertEqual(blocks[0].text, "Preface")
        self.assertEqual(blocks[1].kind, "paragraph")
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            title = _line_box(saved[0], "Preface")
            body = _line_box(saved[0], "scripture")
            saved.close()
        self.assertLess(abs((title[0] + title[2]) / 2 - 297), 30)
        self.assertLess(body[0], 80)
        self.assertGreater(body[2], 480)

    def test_a_contents_section_title_is_centered_and_a_gloss_is_indented(self) -> None:
        unicode_font_path()
        source = (
            "About impossible things\n43\n"
            "2. Sāmaññaphala Sutta\n"
            "The doctrine of Teacher Pūraṇa Kassapa\n"
            "Akiriyavāda = The doctrine holding that when one acts, it is not an action\n53\n"
            "Cūḷasīla\n65\nMajjhimasīla\n67\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contents.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            section = _line_box(saved[0], "Sāmaññaphala")
            entry = _line_box(saved[0], "Teacher")
            gloss = _line_box(saved[0], "Akiriyavāda")
            number = _line_box(saved[0], "53")
            saved.close()
        self.assertLess(abs((section[0] + section[2]) / 2 - 297), 40)
        self.assertLess(entry[0], gloss[0])
        self.assertLess(abs(entry[1] - number[1]), 8)
        self.assertGreater(gloss[1], entry[1])

    def test_a_long_sentence_stays_one_paragraph_when_it_wraps(self) -> None:
        sentence = "having such and such a lifespan, they arose in this realm. " * 4
        blocks = layout_blocks(f"Sutta Piṭaka\n14\n[1. Brahmajāla\n{sentence}\nThe third ground\n")
        paragraphs = [block for block in blocks if block.kind == "paragraph"]
        self.assertEqual(len(paragraphs), 1)
        self.assertGreater(len(paragraphs[0].text), 80)

    def test_a_paragraph_fills_both_edges(self) -> None:
        unicode_font_path()
        source = "Preface\n" + ("The Tipitaka is a scripture used for study and learning. " * 8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            boxes = _line_boxes(saved[0], "Tipitaka")
            saved.close()
        full = [box for box in boxes if box[2] > 540]
        self.assertGreaterEqual(len(full), 2)
        rights = [box[2] for box in full]
        self.assertLess(max(rights) - min(rights), 1.5)
        self.assertLess(boxes[-1][2], 540)

    def test_a_contents_page_number_sits_in_the_top_corner(self) -> None:
        source = (
            "About impossible things\n43\n"
            "Simile of fishermen casting a net\n45\n"
            "The story of King Ajātasattu\n48\n"
            "Cūḷasīla\n65\n"
            "[63]\n"
        )
        blocks = layout_blocks(source)
        self.assertIn(("page_number", "[63]"), [(block.kind, block.text) for block in blocks])
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contents.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            number = _line_box(saved[0], "[63]")
            title = _line_box(saved[0], "impossible")
            saved.close()
        self.assertGreater(number[0], 400)
        self.assertLess(number[1], title[1])

    def test_an_even_contents_page_number_sits_on_the_left(self) -> None:
        unicode_font_path()
        source = (
            "[62]\n"
            "About impossible things\n43\n"
            "Simile of fishermen casting a net\n45\n"
            "The story of King Ajātasattu\n48\n"
            "Cūḷasīla\n65\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contents.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            number = _line_box(saved[0], "[62]")
            title = _line_box(saved[0], "impossible")
            saved.close()
        self.assertLess(number[0], 80)
        self.assertLess(number[1], title[1])

    def test_a_bracketed_destination_stays_on_the_right(self) -> None:
        source = (
            "Preface\n[1]\n"
            "About impossible things\n43\n"
            "Simile of fishermen casting a net\n45\n"
            "The story of King Ajātasattu\n48\n"
            "Cūḷasīla\n65\n"
        )
        rows = [block.text for block in layout_blocks(source) if block.kind == "contents_row"]
        self.assertIn("Preface\n[1]", rows)
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contents.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            title = _line_box(saved[0], "Preface")
            number = _line_box(saved[0], "[1]")
            saved.close()
        self.assertLess(abs(title[1] - number[1]), 8)
        self.assertLess(title[0], number[0])

    def test_a_gloss_does_not_take_the_destination_number(self) -> None:
        source = (
            "About impossible things\n43\n"
            "Simile of fishermen casting a net\n45\n"
            "The story of King Ajātasattu\n48\n"
            "The doctrine of Teacher Ajita Kesakัมพล\n"
            "Ucchedavāda = The doctrine holding that the self is annihilated\n"
            "56\n"
        )
        blocks = layout_blocks(source, "ลัทธิของครูอชิตะ เกสกัมพล\n")
        row = next(block for block in blocks if "Kesakambala" in block.text)
        self.assertEqual(row.kind, "contents_row")
        self.assertEqual(row.text, "The doctrine of Teacher Ajita Kesakambala\n56")
        gloss = next(block for block in blocks if block.kind == "contents_gloss")
        self.assertIn("Ucchedavāda", gloss.text)
        self.assertNotIn("56", gloss.text)
        self.assertNotIn("ั", row.text)

    def test_an_unfinished_sentence_is_finished_from_the_next_page(self) -> None:
        current = "Preface\nThis matter is an important duty in"
        following = (
            "[2 ]\n"
            "Buddhism and the kingdom, and it remains so today.\n"
            "The next paragraph starts here."
        )
        done = finish_broken_sentences([current, following, ""])
        self.assertIn("duty in Buddhism and the kingdom, and it remains so today.", done[0])
        self.assertNotIn("Buddhism and the kingdom", done[1])
        self.assertIn("The next paragraph starts here.", done[1])
        self.assertIn("[2 ]", done[1])
        self.assertEqual(done[2], "")

    def test_an_ellipsis_is_replaced_by_the_next_pages_words(self) -> None:
        current = "5. He refrains from high beds: silk covers embroidered with gems, and..."
        following = "7\nMiddle Morality\nsilk rugs adorned with gems, and large woolen rugs.\n[16]\n6. The next item."
        done = finish_broken_sentences([current, following])
        self.assertIn("gems, silk rugs adorned with gems, and large woolen rugs.", done[0])
        self.assertNotIn("and...", done[0])
        self.assertNotIn("silk rugs", done[1])
        self.assertIn("6. The next item.", done[1])

    def test_a_finished_sentence_stays_on_its_own_page(self) -> None:
        pages = ["The sentence is complete.", "The next page starts a new sentence."]
        self.assertEqual(finish_broken_sentences(pages), pages)

    def test_kesakambala_keeps_the_coda_of_mai_han_akat(self) -> None:
        self.assertEqual(romanize_thai_name("เกสกัมพล"), "kesakambala")

    def test_a_cessation_formula_stays_one_sentence_on_the_left(self) -> None:
        blocks = layout_blocks(
            "Sutta]\n"
            "The Bodhisatta’s Awakening\n"
            "35\n"
            "Then he thought, ‘When name-and-form is absent, consciousness does not come to be.’\n"
            "That is how the cessation of this entire mass of suffering comes to be.’\n"
            "With the cessation of name-and-form,\n"
            "consciousness ceases.\n"
            "With the cessation of consciousness,\n"
            "name-and-form ceases.\n"
        )
        headings = [block.text for block in blocks if block.kind == "heading"]
        self.assertEqual(headings, [])
        paragraphs = [block.text for block in blocks if block.kind == "paragraph"]
        self.assertIn("With the cessation of name-and-form, consciousness ceases.", paragraphs)
        self.assertIn("With the cessation of consciousness, name-and-form ceases.", paragraphs)
        self.assertTrue(any("entire mass of suffering" in text for text in paragraphs))
        formula = (
            "Sutta]\n"
            "The Bodhisatta’s Awakening\n"
            "35\n"
            "With the cessation of name-and-form,\n"
            "consciousness ceases.\n"
            "With the cessation of consciousness,\n"
            "name-and-form ceases.\n"
        )
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, formula)
            saved = pymupdf.open(path)
            lines = _line_boxes(saved[0], "With")
            saved.close()
        self.assertEqual(len(lines), 2)
        for box in lines:
            self.assertLess(box[0], 80)

    def test_a_leading_page_number_still_catalogues_the_sigla(self) -> None:
        source = "\n".join(
            [
                "[68]",
                "Aṅg.Tika.",
                "Aṅguttaranikāya",
                "Tikanipātapāḷi",
                "Aṅg.Catukka.",
                "Aṅguttaranikāya",
                "Catukkanipātapāḷi",
                "Khu.Dha.",
                "Khuddakanikāya",
                "Dhammapadapāḷi",
                "Khu.U.",
                "Khuddakanikāya",
                "Udānapāḷi",
            ]
        )
        blocks = layout_blocks(source)
        rows = [block for block in blocks if block.kind == "catalogue_row"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(blocks[0].kind, "page_number")
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            saved.close()

    def test_a_committee_list_is_one_entry_per_person(self) -> None:
        source = "\n".join(
            [
                "Editorial Board",
                "1. First Editor",
                "P.Dh. 9",
                "Chief Editor",
                "2. Second Editor",
                "P.Dh. 8",
                "Editor",
                "3. Third Editor",
                "P.Dh. 7",
                "Editor",
                "4. Fourth Editor",
                "P.Dh. 6",
                "Editor",
            ]
        )
        blocks = layout_blocks(source)
        items = [block.text for block in blocks if block.kind == "item"]
        self.assertEqual(len(items), 4)
        self.assertIn("Chief Editor", items[0])
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            saved.close()

    def test_an_abbreviation_catalogue_keeps_each_siglum_with_its_names(self) -> None:
        source = "\n".join(
            [
                "Khu.Buddha.A.",
                "Khuddakanikāya",
                "Madhuratthavilāsinī",
                "Buddhavaṃsa Commentary",
                "Khu.Cariyā.A.",
                "Khuddakanikāya",
                "Paramatthadīpanī",
                "Cariyāpiṭaka Commentary",
                "Abhidhamma Piṭaka Commentary",
                "Abhi.Saṅ.A.",
                "Abhidhamma Piṭaka",
                "Dhammasaṅgaṇī",
                "Aṭṭhasālinī Commentary",
                "Abhi.Vi.A.",
                "Abhidhamma Piṭaka",
                "Vibhaṅga",
                "Sammohavinodanī Commentary",
                "[71]",
            ]
        )
        blocks = layout_blocks(source)
        rows = [block.text for block in blocks if block.kind == "catalogue_row"]
        self.assertEqual(
            rows[0],
            "Khu.Buddha.A.\nKhuddakanikāya\nMadhuratthavilāsinī\nBuddhavaṃsa Commentary",
        )
        self.assertIn("Abhidhamma Piṭaka Commentary", [block.text for block in blocks if block.kind == "heading"])
        self.assertEqual([block.text for block in blocks if block.kind == "page_number"], ["[71]"])
        self.assertFalse(any(block.kind == "title" for block in blocks))
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            siglum = _line_box(saved[0], "Khu.Buddha")
            name = _line_box(saved[0], "Buddhavaṃsa")
            number = _line_box(saved[0], "[71]")
            saved.close()
        self.assertLess(siglum[2], name[0])
        self.assertLess(number[1], siglum[1])
        self.assertGreater(number[0], 400)

    def test_a_short_formula_is_not_the_running_header(self) -> None:
        lines = [f"Because this is a condition, result {number} comes to be." for number in range(1, 9)]
        source = "\n".join(lines) + "\n[18]\nThen he explained the meaning at length for the disciples who were present."
        blocks = layout_blocks(source)
        self.assertFalse(any(block.kind == "title" for block in blocks))
        self.assertEqual([block.text for block in blocks if block.kind == "page_number"], ["[18]"])
        self.assertTrue(any(block.kind == "item" and block.text.startswith("Because this") for block in blocks))

    def test_a_comma_title_stays_apart_from_the_paragraph(self) -> None:
        blocks = layout_blocks(
            "22\n"
            "Sutta Piṭaka\n"
            "[54]\n"
            "Bhikkhus, the ascetics state the doctrine on these grounds and so on.\n"
            "The doctrine that the self and the world arise spontaneously, without cause or condition 2\n"
            "Holding that the self and the world arise spontaneously, without cause or condition\n"
            "[55]\n"
            "Bhikkhus, there is a further statement of that doctrine here.\n"
        )
        headings = [block.text for block in blocks if block.kind == "heading"]
        self.assertIn(
            "The doctrine that the self and the world arise spontaneously, without cause or condition 2",
            headings,
        )
        self.assertIn(
            "Holding that the self and the world arise spontaneously, without cause or condition",
            headings,
        )
        paragraph = next(block for block in blocks if block.kind == "paragraph" and "[54]" in block.text)
        self.assertNotIn("without cause or condition 2", paragraph.text)

    def test_a_recitation_notice_is_its_own_line(self) -> None:
        blocks = layout_blocks(
            "[77]\n"
            "Bhikkhus, the ascetics lay down the doctrine on these grounds and so on.\n"
            "The second recitation section is finished.\n"
            "The 8 doctrines\n",
            "ภาณวารที่ ๒ จบ\n",
        )
        notice = next(block for block in blocks if "recitation section" in block.text)
        self.assertEqual(notice.kind, "heading")
        self.assertEqual(notice.text, "The second recitation section is finished.")
        paragraph = next(block for block in blocks if block.kind == "paragraph")
        self.assertNotIn("finished", paragraph.text)

    def test_a_short_sentence_after_a_paragraph_stays_in_the_paragraph(self) -> None:
        blocks = layout_blocks(
            "[66]\n"
            "Bhikkhus, they hold the view for the reason he gives.\n"
            "He speaks thus.\n"
        )
        paragraphs = [block for block in blocks if block.kind == "paragraph"]
        self.assertEqual(len(paragraphs), 1)
        self.assertIn("He speaks thus.", paragraphs[0].text)

    def test_a_header_fragment_after_a_footnote_stays_out_of_the_note(self) -> None:
        blocks = layout_blocks(
            "22\n"
            "Sutta Piṭaka\n"
            "[54]\n"
            "Bhikkhus, the ascetics state the doctrine on these grounds and so on.\n"
            "¹ The full text is the same as items 36 and 37\n"
            "[1. Brahmajāla\n"
        )
        fragment = next(block for block in blocks if block.kind == "fragment")
        self.assertEqual(fragment.text, "[1. Brahmajāla")
        note = next(block for block in blocks if block.kind == "footnote")
        self.assertNotIn("Brahmajāla", note.text)
        self.assertNotIn("[1.", note.text)

    def test_a_repeated_footnote_digit_is_not_its_own_body_line(self) -> None:
        blocks = layout_blocks(
            "28\n"
            "Sutta Piṭaka\n"
            "[66]\n"
            "and so on¹ in accordance with reality for the reason given here.\n"
            "1\n"
            "¹ The full text is the same as items 36 and 37\n"
        )
        self.assertFalse(any(block.kind == "paragraph" and block.text.strip() == "1" for block in blocks))
        self.assertTrue(any(block.kind == "footnote" for block in blocks))
        self.assertTrue(any(block.kind == "page_number" and block.text == "28" for block in blocks))

    def test_a_sentence_after_a_late_page_number_fills_the_width(self) -> None:
        source = (
            "5. The Kūṭadanta Sutta\n"
            "5.1 Origin of the Name\n"
            + ("The sutta is a dialogue between the Blessed One and the brahmin. " * 6)
            + "\n[34]"
        )
        blocks = layout_blocks(source)
        self.assertEqual(blocks[0].kind, "numbered_title")
        self.assertEqual(blocks[1].kind, "page_number")
        self.assertEqual(blocks[2].kind, "heading")
        self.assertEqual(blocks[2].text, "5.1 Origin of the Name")
        self.assertEqual(blocks[3].kind, "paragraph")
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            body = _line_box(saved[0], "dialogue")
            saved.close()
        self.assertLess(body[0], 80)
        self.assertGreater(body[2], 480)

    def test_a_catalogue_stays_on_one_page_and_on_the_left(self) -> None:
        names = "\n".join(f"({number}) The Example Sutta" for number in range(1, 35))
        source = "[12]\n" + ("This page introduces the suttas in the section. " * 8) + "\n" + names
        source += "\nThere are 10 suttas in the next group, namely:"
        blocks = layout_blocks(source)
        self.assertTrue(any(block.kind == "item" and block.text.startswith("(1)") for block in blocks))
        self.assertFalse(any(block.kind == "heading" and block.text.startswith("(1)") for block in blocks))
        self.assertTrue(any(block.kind == "paragraph" and "next group" in block.text for block in blocks))
        self.assertFalse(any(block.kind == "item" and "next group" in block.text for block in blocks))
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            entry = _line_box(saved[0], "(1)")
            saved.close()
        self.assertLess(entry[0], 80)

    def test_a_long_contents_list_shrinks_onto_one_sheet(self) -> None:
        lines = []
        for number in range(1, 51):
            lines.append(f"Entry number {number}")
            lines.append(str(100 + number))
        source = "\n".join(lines)
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contents.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            text = saved[0].get_text().replace("\xa0", " ")
            saved.close()
        self.assertIn("Entry number 1", text)
        self.assertIn("Entry number 50", text)

    def test_a_page_outside_the_book_stays_on_one_sheet(self) -> None:
        sentences = " ".join(
            f"Sentence {number} belongs to a page that has not been stored."
            for number in range(1, 70)
        )
        source = f"9001\nAn unseen preface\n{sentences}\n¹ A note for this unseen page.\n"
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unseen.pdf"
            write_translation_pdf(path, source)
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            text = saved[0].get_text().replace("\xa0", " ")
            saved.close()
        self.assertIn("Sentence 1", text)
        self.assertIn("Sentence 69", text)
        self.assertIn("unseen page", text)

    def test_a_page_that_cannot_fit_is_not_saved_as_two_sheets(self) -> None:
        lines = []
        for number in range(1, 91):
            lines.append(f"Entry number {number}")
            lines.append(str(100 + number))
        source = "\n".join(lines)
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contents.pdf"
            with self.assertRaises(ValueError) as raised:
                write_translation_pdf(path, source)
            self.assertIn("one sheet", str(raised.exception))
            self.assertFalse(path.exists())

    def test_saved_english_pdfs_are_one_sheet(self) -> None:
        # Saved Volume 9 sheets are under v9_english. data/output/english is empty.
        folder = PROJECT_ROOT / "data" / "output" / "v9_english" / "pdf"
        paths = sorted(folder.glob("page_*.pdf"))
        self.assertGreater(len(paths), 0)
        extra = []
        for path in paths:
            saved = pymupdf.open(path)
            if saved.page_count != 1:
                extra.append(f"{path.name}:{saved.page_count}")
            saved.close()
        self.assertEqual(extra, [])

    def test_missing_font_is_an_error(self) -> None:
        import translation_pdf

        original = translation_pdf.FONT_CANDIDATES
        translation_pdf.FONT_CANDIDATES = ("/no/such/font.ttf",)
        try:
            with self.assertRaises(FileNotFoundError):
                translation_pdf.unicode_font_path()
        finally:
            translation_pdf.FONT_CANDIDATES = original


def _rows(page: pymupdf.Page) -> list[tuple[float, float, str]]:
    """Each text line as (top, horizontal center, text)."""
    rows: list[tuple[float, float, str]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).replace("\xa0", " ").strip()
            if not text:
                continue
            box = line["bbox"]
            rows.append((box[1], (box[0] + box[2]) / 2, text))
    return rows


def _line_boxes(page: pymupdf.Page, needle: str) -> list[tuple[float, float, float, float]]:
    found = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            if needle in text:
                found.append(tuple(line["bbox"]))
    if not found:
        raise AssertionError(f"{needle!r} not found")
    return found


def _line_box(page: pymupdf.Page, needle: str) -> tuple[float, float, float, float]:
    return _line_boxes(page, needle)[0]


def _row_containing(rows: list[tuple[float, float, str]], needle: str) -> tuple[float, float, str]:
    for row in rows:
        if needle in row[2]:
            return row
    raise AssertionError(f"{needle!r} not found in {rows!r}")

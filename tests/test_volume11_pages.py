"""Volume 11 contents and abbreviation pages are drawn from the source structure."""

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

from column_pages import cell_plan, split_english_row, write_column_page  # noqa: E402
from group_numbers import SourceEvents, group_blocks, regroup  # noqa: E402
from contents_pages import contents_rows, write_contents_page  # noqa: E402
from translation_pdf import font_path_for, write_columns_pdf  # noqa: E402


THAI_FIRST = "\n".join(
    ["สารบัญ", "คำปรารภ", "[๑]", "๑. ปาฏิกสูตร", "เรื่องหนึ่ง", "๑", "เรื่องสอง", "๗", "๒. อุทุมพริกสูตร", "เรื่องสาม", "๑๐"]
)
# the model moved the numbers to the top and split "1." from its title
ENGLISH_FIRST = "\n".join(["1", "7", "10", "Table of Contents", "Preface", "[1]", "1. Pāṭika Sutta", "Story one", "Story two", "2. Udumbarika Sutta", "Story three"])


class ContentsPageTests(unittest.TestCase):
    def test_numbers_come_from_the_thai_in_source_order(self) -> None:
        rows, folio, reason = contents_rows(THAI_FIRST, ENGLISH_FIRST, first_page=True)
        self.assertIsNone(reason)
        self.assertIsNone(folio)
        self.assertEqual(
            [(row.kind, row.english, row.number) for row in rows],
            [
                ("title", "Table of Contents", ""),
                ("entry", "Preface", "[1]"),
                ("heading", "1. Pāṭika Sutta", ""),
                ("entry", "Story one", "1"),
                ("entry", "Story two", "7"),
                ("heading", "2. Udumbarika Sutta", ""),
                ("entry", "Story three", "10"),
            ],
        )

    def test_a_page_number_first_on_a_later_page_is_the_pages_own_number(self) -> None:
        rows, folio, reason = contents_rows("[๖๒]\n๓. จักกวัตติสูตร\nเรื่องหนึ่ง\n๕๙", "59\n3. Cakkavatti Sutta\nStory one", pdf_page=66)
        self.assertIsNone(reason)
        self.assertEqual(folio, "62")
        self.assertEqual([row.number for row in rows], ["", "59"])

    def test_a_page_is_refused_when_the_title_counts_differ(self) -> None:
        rows, _, reason = contents_rows("เรื่องหนึ่ง\n๑\nเรื่องสอง\n๒", "Story one\n1", pdf_page=70)
        self.assertEqual(rows, [])
        self.assertIn("2 Thai title lines but 1 English", reason)

    def test_a_wrapped_numbered_line_is_one_entry(self) -> None:
        thai = "๑. ลักขณสูตร\n๑๕-๑๖. ลักษณะแรก\n๑๗๙\nและต่อจากนั้น\n๒. ลักษณะที่สอง\n๑๘๐"
        english = "1. Lakkhaṇa Sutta\n15–16. The first characteristic and what follows\n2. The second characteristic"
        rows, _, reason = contents_rows(thai.replace("๑. ลักขณสูตร", "๗. ลักขณสูตร"), english.replace("1. Lakkhaṇa", "7. Lakkhaṇa"), pdf_page=70)
        self.assertIsNone(reason)
        self.assertEqual([row.number for row in rows], ["", "179", "180"])

    def test_a_reviewed_number_fix_replaces_an_ocr_misreading(self) -> None:
        rows, _, reason = contents_rows(
            "๑. ปาฏิกสูตร\nเรื่องการประกาศทฤษฏีว่าด้วยต้นกำเนิดของโลก\n๖๗", "1. Pāṭika Sutta\nThe origin of the world", first_page=False, pdf_page=65
        )
        self.assertIsNone(reason)
        self.assertEqual(rows[1].number, "27")

    def test_the_page_is_drawn_with_numbers_on_the_right(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            self.assertIsNone(write_contents_page(path, THAI_FIRST, ENGLISH_FIRST, first_page=True))
            page = pymupdf.open(path)[0]
            words = {w[4]: w for w in page.get_text("words")}
            self.assertGreater(words["10"][0], 400)
            self.assertLess(words["Story"][0], 100)
            self.assertEqual(len(pymupdf.open(path)), 1)


def _source_page(path: Path, rows: list[list[tuple[float, str]]]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=530, height=737)
    page.insert_font(fontname="body", fontfile=str(font_path_for("x")))
    for y, cells in rows:
        for x, text in cells:
            page.insert_text(pymupdf.Point(x, y), text, fontname="body", fontsize=11)
    doc.save(path)


class ContentsWrapTests(unittest.TestCase):
    def rows(self, thai: str, english: str):
        from contents_pages import contents_rows

        rows, _folio, reason = contents_rows(thai, english, first_page=False)
        self.assertIsNone(reason)
        return [(row.kind, row.english, row.number) for row in rows]

    def test_a_small_number_ending_a_title_is_not_its_page(self) -> None:
        thai = "[๑๒๗]\nก. เรื่องหนึ่ง\n๓\n๒๐๔\nข. เรื่องสอง\n๒๐๘"
        rows = self.rows(thai, "[127]\nOne topic 3\nTwo topic")
        self.assertEqual(rows, [("entry", "One topic 3", "204"), ("entry", "Two topic", "208")])

    def test_a_title_wrapped_onto_a_second_line_is_one_entry(self) -> None:
        thai = "[๑๒๓]\nนายปุณณะแสดงตนและ\nเสนิยะขอบวช\n๘๒\nธรรมอื่น\n๘๔"
        rows = self.rows(thai, "[123]\nPuṇṇa and Seniya\nAnother")
        self.assertEqual([r[2] for r in rows], ["82", "84"])

    def test_a_count_on_its_own_line_continues_the_title(self) -> None:
        thai = "[๑๒๙]\nธรรมเป็นเหตุให้ทำความเคารพ\n๕ ประการ\n๒๘๔\nฌาน ๔\n๒๙๘"
        rows = self.rows(thai, "[129]\nFive causes of respect\nFour jhānas")
        self.assertEqual([r[2] for r in rows], ["284", "298"])

    def test_a_folio_with_a_space_inside_its_brackets_ends_its_title(self) -> None:
        thai = "[๑๒๙]\nคำปรารภ\n[๑ ]\nบทนำ\n[๗]"
        rows = self.rows(thai, "[129]\nPreface [1 ]\nIntroduction\n[7]")
        self.assertEqual([(r[1], r[2]) for r in rows], [("Preface", "[1]"), ("Introduction", "[7]")])

    def test_a_title_and_its_page_set_on_one_line_with_a_wide_gap_are_two_things(self) -> None:
        thai = "[๗๖]\n๑. วาตสูตร" + " " * 40 + "๒๗๘\nว่าด้วยทิฏฐิว่าลมไม่พัดเป็นต้น\n๒. เอตังมมสูตร\n๒๘๐\nว่าด้วยทิฏฐิว่านั่นของเรา"
        rows = self.rows(thai, "[76]\n1. Vātasutta\nOn the View That the Wind Does Not Blow\n2. Etaṃmamasutta\nOn the View That This Is Mine")
        self.assertEqual([r[2] for r in rows if r[0] != "subtitle"], ["278", "280"])

    def test_an_unnumbered_subtitle_after_a_numbered_title_is_its_subtitle(self) -> None:
        thai = "[๘๗]\n๑๑-๑๕. รูปอนภิสมยาทิสุตตปัญจกะ\n๓๗๙\nว่าด้วยพระสูตร ๕ สูตร มีรูปอนภิสมยสูตรเป็นต้น\n๑๖-๒๐. รูปอนนุโพธาทิสุตตปัญจกะ\n๓๘๐\nว่าด้วยพระสูตร ๕ สูตร มีรูปอนนุโพธสูตรเป็นต้น"
        rows = self.rows(thai, "[87]\n11-15. Rūpa-anabhisamayādisuttapañcaka\nOn the five discourses beginning with the Rūpa-anabhisamaya Sutta\n16-20. Rūpa-ananubodhādisuttapañcaka\nOn the five discourses beginning with the Rūpa-ananubodha Sutta")
        self.assertEqual([(r[0], r[2]) for r in rows if r[0] != "subtitle"], [("head_row", "379"), ("head_row", "380")])

    def test_a_list_number_on_its_own_line_joins_its_title(self) -> None:
        thai = "[๑๒๙]\n๑.\nอนุปทสูตร\n๑๑๐\nรูปฌาน\n๑๑๑"
        rows = self.rows(thai, "[129]\n1. Anupadasutta\nThe jhānas")
        self.assertEqual([r[2] for r in rows], ["110", "111"])

    def test_the_pages_own_folio_between_two_entries_is_the_header(self) -> None:
        from contents_pages import contents_rows

        thai = "ก. หนึ่ง\n๑๐\n[๑๑๒]\nข. สอง\n๒๐"
        rows, folio, reason = contents_rows(thai, "One\nTwo", first_page=False)
        self.assertIsNone(reason)
        self.assertEqual(folio, "112")
        self.assertEqual([r.number for r in rows], ["10", "20"])


class KeepParagraphsTests(unittest.TestCase):
    def test_each_finished_line_is_its_own_paragraph_on_a_front_matter_page(self) -> None:
        from translation_pdf import layout_blocks

        text = "[29]\nThe first paragraph ends here.\nThe second paragraph ends here.\nThe third paragraph ends here."
        kept = [b.text for b in layout_blocks(text, keep_paragraphs=True) if b.kind == "paragraph"]
        joined = [b.text for b in layout_blocks(text) if b.kind == "paragraph"]
        self.assertEqual(kept, ["The first paragraph ends here.", "The second paragraph ends here.", "The third paragraph ends here."])
        self.assertEqual(len(joined), 1)


class ReviewedParagraphCellTests(unittest.TestCase):
    def test_a_reviewed_heading_and_paragraph_are_drawn_from_marked_cells(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=530, height=737)
            page.insert_font(fontname="body", fontfile=str(font_path_for("x")))
            for x, y, text in [(60, 100, "firstline"), (60, 120, "secondline"), (200, 200, "heading"), (120, 250, "itemone"), (290, 250, "itemtwo")]:
                page.insert_text(pymupdf.Point(x, y), text, fontname="body", fontsize=11)
            doc.save(source)
            reviewed = {"firstline": "¶A whole paragraph.", "secondline": "¶", "heading": "**A heading", "itemone": "One", "itemtwo": "Two"}
            drawn, reason = cell_plan(source, 1, "", reviewed)
            self.assertIsNone(reason)
            self.assertEqual([(d[0], d[3]) for d in drawn], [("paragraph", "A whole paragraph."), ("heading", "A heading"), ("cell", "One"), ("cell", "Two")])


class ColumnPageTests(unittest.TestCase):
    def test_an_english_row_splits_one_word_per_source_word(self) -> None:
        self.assertEqual(split_english_row("Abhi.Mūlaṭīkā Abhidhamma Piṭaka Dhammasaṅgaṇī", (1, 1, 1)), ("Abhi.Mūlaṭīkā", "Abhidhamma Piṭaka", "Dhammasaṅgaṇī"))
        self.assertIsNone(split_english_row("One Two Three", (1, 1)))

    def test_rows_keep_their_columns_and_a_refused_page_writes_nothing(self) -> None:
        english = "[60]\nDī.Pā.Ṭīkā Dīghanikāya Pāṭikavaggaṭīkā\nSubcommentary to Special Treatises\nNetti.Ṭīkā Nettiṭīkā"
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "source.pdf", Path(folder) / "out.pdf"
            _source_page(
                source,
                [
                    (40, [(71, "[60]")]),
                    (80, [(71, "abbr1"), (161, "nikaya"), (330, "title1")]),
                    (130, [(207, "heading")]),
                    (170, [(72, "abbr2"), (158, "title2")]),
                ],
            )
            self.assertIsNone(write_column_page(target, source, 1, english))
            page = pymupdf.open(target)[0]
            first = [w for w in page.get_text("words") if w[4] in {"Dī.Pā.Ṭīkā", "Dīghanikāya", "Pāṭikavaggaṭīkā"}]
            self.assertEqual(len({round(w[3]) for w in first}), 1)
            self.assertLess(first[0][0], first[1][0])
            self.assertLess(first[1][0], first[2][0])
            self.assertIn("[60]", page.get_text())
            refused = Path(folder) / "refused.pdf"
            self.assertIn("English rows", write_column_page(refused, source, 1, english + "\nExtra.Ṭīkā Row"))
            self.assertFalse(refused.exists())


class GroupNumberTests(unittest.TestCase):
    SOURCE = SourceEvents(
        320,
        (("NUM", 11), ("LINE", None), ("RUN", None), ("LINE", None), ("NUM", 12), ("LINE", None), ("RUN", None), ("LINE", None)),
    )
    DRAFT = "\n".join(
        [
            "Sutta Piṭaka Dīghanikāya Pāṭikavagga",
            "[10. Saṅgīti",
            "12",
            "320",
            "11",
            "The six applications of joy:",
            "1. Having seen a form",
            "2. Having heard a sound",
            "The six applications of pain:",
            "1. Having seen a form",
            "2. Having heard a sound",
        ]
    )

    def test_group_numbers_return_above_their_headings(self) -> None:
        text, reason = regroup(self.DRAFT, self.SOURCE)
        self.assertIsNone(reason)
        lines = text.splitlines()
        self.assertEqual(lines[0], "320")
        self.assertEqual(lines[lines.index("11") + 1], "The six applications of joy:")
        self.assertEqual(lines[lines.index("12") + 1], "The six applications of pain:")
        self.assertEqual(sum(line in {"11", "12", "320"} for line in lines), 3)

    def test_a_page_with_a_different_number_of_lists_is_left_alone(self) -> None:
        text, reason = regroup(self.DRAFT + "\n1. A third list", self.SOURCE)
        self.assertEqual(text, self.DRAFT + "\n1. A third list")
        self.assertIn("3 lists start at 1.", reason)

    def test_blocks_put_each_number_in_its_own_centered_heading(self) -> None:
        blocks, reason = group_blocks(self.DRAFT, self.SOURCE, "")
        self.assertIsNone(reason)
        kinds = [(block.kind, block.text[:12]) for block in blocks]
        self.assertIn(("heading", "11"), kinds)
        self.assertEqual(kinds[kinds.index(("heading", "11")) + 1][0], "marker")
        self.assertEqual(blocks[0].kind, "page_number")
        with tempfile.TemporaryDirectory() as folder:
            from translation_pdf import write_contents_blocks_pdf

            path = Path(folder) / "page.pdf"
            write_contents_blocks_pdf(path, blocks)
            words = {w[4]: w for w in pymupdf.open(path)[0].get_text("words") if w[4] in {"11", "12"}}
            self.assertEqual(len(words), 2)
            self.assertTrue(250 < words["11"][0] < 350)


class OpeningContinuationTests(unittest.TestCase):
    def test_a_short_first_line_before_a_lowercase_line_is_not_a_title(self) -> None:
        from translation_pdf import layout_blocks

        text = "\n".join(
            [
                "[50]",
                "Pāsādika Sutta",
                "by presenting a method for councils,",
                "which the Blessed One endorsed.",
                "4. First point of four.",
                "5. Second point.",
                "6. Third point.",
                "7. Fourth point.",
            ]
        )
        blocks = layout_blocks(text, "")
        self.assertEqual(blocks[0].kind, "page_number")
        self.assertEqual(blocks[1].kind, "paragraph")
        self.assertTrue(blocks[1].text.startswith("Pāsādika Sutta by presenting"))
        self.assertIn("which the Blessed One endorsed.", blocks[1].text)


class SuttaListContentsTests(unittest.TestCase):
    THAI = "\n".join(
        ["[๑๖๙]", "๗. วัตถูปมสูตร", "๖๒", "ว่าด้วยข้ออุปมาด้วยผ้า", "อุปกิเลสแห่งจิต 16 ชนิด", "๖๓", "การอาบน้ำในพระศาสนา", "๖๘", "๘. สัลเลขสูตร", "๗๐", "ว่าด้วยธรรมเครื่องขัดเกลา", "รูปฌาน 4", "๗๐"]
    )
    ENGLISH = "\n".join(
        ["62", "63", "68", "70", "70", "[169]", "7. Vatthūpama Sutta", "On the Simile of the Cloth", "Sixteen Kinds of Defilements", "Bathing", "8. Sallekha Sutta", "On the Dhamma That Scrapes Away", "The Four Jhānas"]
    )

    def test_a_sutta_heading_keeps_its_page_and_its_subtitle_has_none(self) -> None:
        rows, folio, reason = contents_rows(self.THAI, self.ENGLISH, pdf_page=173)
        self.assertIsNone(reason)
        self.assertEqual(folio, "169")
        self.assertEqual(
            [(row.kind, row.number) for row in rows],
            [("head_row", "62"), ("subtitle", ""), ("entry", "63"), ("entry", "68"), ("head_row", "70"), ("subtitle", ""), ("entry", "70")],
        )

    def test_a_heading_and_subtitle_joined_by_a_colon_are_split(self) -> None:
        english = self.ENGLISH.replace("7. Vatthūpama Sutta\nOn the Simile of the Cloth", "7. Vatthūpama Sutta: On the Simile of the Cloth")
        rows, _, reason = contents_rows(self.THAI, english, pdf_page=173)
        self.assertIsNone(reason)
        self.assertEqual(rows[1].english, "On the Simile of the Cloth")

    def test_the_page_is_drawn_with_bold_headings_and_indented_entries(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            self.assertIsNone(write_contents_page(path, self.THAI, self.ENGLISH, pdf_page=173))
            words = {w[4]: w for w in pymupdf.open(path)[0].get_text("words")}
            self.assertLess(words["7."][0], 60)
            self.assertGreater(words["Sixteen"][0], 80)
            self.assertGreater(words["62"][0], 400)


class StoryContentsTests(unittest.TestCase):
    """The Dhammapada contents: a story title, its "เรื่อง…" subtitle and the page, in either order."""

    def test_a_story_entry_takes_the_page_printed_after_its_subtitle(self) -> None:
        thai = "[๑๐๐]\n๑. จักขุปาลเถรวัตถุ\nเรื่องพระจักขุบาลเถระ\n๒๓\n๒. มัฏฐกุณฑลีวัตถุ\n๒๔\nเรื่องนายมัฏฐกุณฑลี"
        english = "100\n23\n24\n1. Cakkhupālattheravatthu: The Story of the Elder Cakkhupāla\n2. Maṭṭhakuṇḍalīvatthu The story of Maṭṭhakuṇḍalī"
        rows, folio, reason = contents_rows(thai, english, pdf_page=104)
        self.assertIsNone(reason)
        self.assertEqual([(r.kind, r.number) for r in rows], [("head_row", "23"), ("subtitle", ""), ("head_row", "24"), ("subtitle", "")])

    def test_a_numbered_nipata_is_a_heading_and_a_book_title_after_the_folio_is_not_a_subtitle(self) -> None:
        thai = "๑. โลภสูตร\n๓๔๕\nว่าด้วยโลภะ\n[๑๓๖]\nอิติวุตตกะ"
        english = "1. Lobhasutta\nOn Greed\nItivuttaka\n345"
        rows, folio, reason = contents_rows(thai, english, pdf_page=140)
        self.assertIsNone(reason)
        self.assertEqual(folio, "136")
        self.assertEqual([r.kind for r in rows], ["head_row", "subtitle", "heading"])


class RunningHeaderTests(unittest.TestCase):
    HEADER = "Sutta Piṭaka Khuddakanikāya Khuddakapāṭha-Dhammapada-Udāna-Itivuttaka-Suttanipāta"

    def test_a_long_volume_header_becomes_the_nikaya_and_the_book_the_thai_names(self) -> None:
        from redraw_volume import shorten_running_header

        thai = "[๔๒]\nพระสุตตันตปิฎก ขุททกนิกาย ธรรมบท\n๔. ปติปูชิกาวัตถุ"
        english = f"42\n{self.HEADER}\n4. Patipūjikāvatthu"
        self.assertEqual(shorten_running_header(english, thai, self.HEADER), "42\nSutta Piṭaka Khuddakanikāya Dhammapada\n4. Patipūjikāvatthu")

    def test_a_short_header_is_left_alone(self) -> None:
        from redraw_volume import shorten_running_header

        english = "Sutta Piṭaka Aṅguttaranikāya Catukkanipāta\n5"
        self.assertEqual(shorten_running_header(english, "", "Sutta Piṭaka Aṅguttaranikāya Catukkanipāta"), english)


class IndexPlanTests(unittest.TestCase):
    def test_locator_digits_are_read_from_the_thai_and_split_terms_keep_their_order(self) -> None:
        from column_pages import _TERM_THEN_LOCATOR, _locator_key

        self.assertEqual(_TERM_THEN_LOCATOR.match("38 blessings 5/6-8, 262-271/562-563").groups(), ("38 blessings", "5/6-8, 262-271/562-563"))
        self.assertEqual(_TERM_THEN_LOCATOR.match("Matters 3 89/458").groups(), ("Matters 3", "89/458"))
        self.assertEqual(_locator_key("๑๓๗-๑๔๐/๗๔-๗๕"), "137-140/74-75")

    def test_a_given_name_under_a_name_is_its_own_cell_not_part_of_the_role(self) -> None:
        import json
        import tempfile

        from column_pages import cell_plan

        pdf = PROJECT_ROOT / "data" / "input" / "25.พระสุตตันตปิฎก (สุตตันต. ๑๗).pdf"
        if not pdf.exists():
            self.skipTest("Volume 25 PDF is not in data/input")
        reviewed = json.loads((PROJECT_ROOT / "data" / "corrections" / "volume25_cells.json").read_text(encoding="utf-8"))["pages"]["1007"]
        plan, why = cell_plan(pdf, 1007, "", reviewed)
        self.assertIsNone(why)
        self.assertIn("(Prayoon Dhammacitto)", [text for _kind, _x, _y, text in plan])
        self.assertIn("Chief Editor", [text for _kind, _x, _y, text in plan])


class ColumnsFallbackTests(unittest.TestCase):
    def test_a_long_list_flows_down_two_columns_without_dropping_a_line(self) -> None:
        lines = [f"Line number {index} of a long list" for index in range(120)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_columns_pdf(path, "\n".join(lines))
            document = pymupdf.open(path)
            self.assertEqual(len(document), 1)
            text = document[0].get_text().replace("\xa0", " ")
            self.assertEqual(sum(f"Line number {index} of" in text for index in range(120)), 120)
            xs = {round(w[0] / 100) for w in document[0].get_text("words") if w[4] == "Line"}
            self.assertEqual(len(xs), 2)


class DraftCorrectionTests(unittest.TestCase):
    def test_a_correction_is_applied_once_to_a_copy_and_the_original_is_backed_up(self) -> None:
        import json

        import redraw_volume

        with tempfile.TemporaryDirectory() as folder:
            root, backup = Path(folder) / "volume", Path(folder) / "backup"
            (root / "drafts").mkdir(parents=True)
            (root / "drafts" / "page_0036.json").write_text(json.dumps({"pdf_page": 36, "text": "he should think 이렇게: \"No\""}), encoding="utf-8")
            corrections = Path(folder) / "corrections.json"
            corrections.write_text(
                json.dumps({"corrections": [{"pdf_page": 36, "old": "이렇게:", "new": "thus:", "defect": "stray word", "thai_evidence": "none", "basis": "test"}]}),
                encoding="utf-8",
            )
            notes = redraw_volume.apply_draft_corrections(12, root, backup, corrections)
            self.assertIn("page 36", notes[0])
            fixed = json.loads((root / "drafts" / "page_0036.json").read_text(encoding="utf-8"))
            self.assertIn("thus:", fixed["text"])
            self.assertIn("이렇게", json.loads((backup / "drafts" / "page_0036.json").read_text(encoding="utf-8"))["text"])
            self.assertEqual(redraw_volume.apply_draft_corrections(12, root, backup, corrections), [])
            self.assertEqual(json.loads((root / "drafts" / "page_0036.json").read_text(encoding="utf-8"))["text"].count("thus:"), 1)


class CellTableTests(unittest.TestCase):
    def test_a_table_with_one_english_line_per_cell_keeps_its_columns(self) -> None:
        english = "Abbreviations\nThe Vinaya\nVi.Mahā.\nVinayapiṭaka\nMahāvibhaṅgapāḷi\nVi.Ma.\nVinayapiṭaka\nMahāvaggapāḷi"
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "source.pdf", Path(folder) / "out.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=530, height=737)
            page.insert_font(fontname="body", fontfile=str(font_path_for("x")))
            for x, y, text in [
                (196, 100, "title words"),
                (224, 160, "heading"),
                (156, 200, "abc"),
                (238, 200, "vinayapitaka"),
                (320, 200, "mahavibhanga"),
                (156, 230, "abd"),
                (238, 230, "vinayapitaka"),
                (320, 230, "mahavagga"),
            ]:
                page.insert_text(pymupdf.Point(x, y), text, fontname="body", fontsize=11)
            doc.save(source)
            # the Pali check needs real Thai in the middle and last columns; Latin stand-ins are refused
            drawn, reason = cell_plan(source, 1, english)
            self.assertIsNone(drawn)
            self.assertIn("Pali cells", reason)
            self.assertIn("source cells", cell_plan(source, 1, english + "\nExtra line")[1])

    def test_reviewed_cells_stand_for_cells_the_draft_left_out(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=530, height=737)
            page.insert_font(fontname="body", fontfile=str(font_path_for("x")))
            for x, y, text in [(66, 100, "abc"), (182, 100, "def"), (66, 130, "abd"), (182, 130, "deg")]:
                page.insert_text(pymupdf.Point(x, y), text, fontname="body", fontsize=11)
            doc.save(source)
            reviewed = {"abc": "Abc.", "def": "Def", "abd": "Abd.", "deg": "Deg"}
            drawn, reason = cell_plan(source, 1, "garbled draft that pairs with nothing", reviewed)
            self.assertIsNone(reason)
            self.assertEqual([cell[3] for cell in drawn], ["Abc.", "Def", "Abd.", "Deg"])
            # a cell missing from the reviewed table falls back to pairing with the draft
            _, reason = cell_plan(source, 1, "garbled draft that pairs with nothing", {"abc": "Abc."})
            self.assertIn("source cells", reason)


class ClosingNoticeTests(unittest.TestCase):
    def test_a_closing_line_with_commas_is_a_heading_when_the_thai_prints_one(self) -> None:
        from translation_pdf import _is_structural_notice

        thai = "อัจเจนติสูตรที่ ๔ จบ\nข้อความ"
        for line in ("The seventh, the Dukkara Sutta, ends.", "The fourth chapter, the Rājavagga, is completely finished.", "End of the third Annasutta."):
            self.assertTrue(_is_structural_notice(line, thai))
            self.assertFalse(_is_structural_notice(line, ""))

    def test_a_sentence_about_a_closing_stays_a_paragraph(self) -> None:
        from translation_pdf import _is_structural_notice

        thai = "อัจเจนติสูตรที่ ๔ จบ"
        self.assertFalse(_is_structural_notice("He said that the sutta ends.", thai))
        self.assertFalse(_is_structural_notice("the Sutta ends.", thai))


def layout_blocks_strict(text, thai):
    from translation_pdf import layout_blocks

    return layout_blocks(text, thai, keep_paragraphs=True, strict_headings=True)


class StrictHeadingTests(unittest.TestCase):
    THAI = "สังยุต]\n๕. อาทิตตวรรค ๔. เอกมูลสูตร\n๕๙\n๓. อันนสูตร\nว่าด้วยข้าว\n[๔๓] เทวดากล่าวว่า"

    def kinds(self, text: str):
        from translation_pdf import layout_blocks

        return [(b.kind, b.text) for b in layout_blocks(text, self.THAI, keep_paragraphs=True, strict_headings=True)]

    def test_a_sutta_title_and_its_subtitle_are_headings_and_verse_lines_are_not(self) -> None:
        text = "59\n3. Annasutta\nOn Food\n[43] The devatā said:\nJust as kusa grass held wrongly\nsurely cuts the hand.\nA second verse line without a mark\nThe Blessed One said:"
        kinds = self.kinds(text)
        self.assertIn(("heading", "3. Annasutta"), kinds)
        self.assertIn(("heading", "On Food"), kinds)
        self.assertNotIn("heading", [k for k, t in kinds if t.startswith(("Just as", "A second"))])
    def test_a_sutta_title_of_two_words_is_a_heading_and_a_footer_of_two_titles_is_not(self) -> None:
        from translation_pdf import layout_blocks

        thai = "๒. ทุติยทสพลสูตร\nว่าด้วยทสพลญาณ สูตรที่ ๒\n[๒๒] พระผู้มีพระภาคประทับอยู่\n๑. พุทธวรรค ๒. วิภังคสูตร"
        text = "2. Dutiyadasabala Sutta\nOn the Ten Powers, the Second\n[22] The Blessed One was staying.\n1. Buddhavagga 2. Vibhaṅga Sutta"
        kinds = [(b.kind, b.text) for b in layout_blocks(text, thai, keep_paragraphs=True, strict_headings=True)]
        self.assertIn(("numbered_title", "2. Dutiyadasabala Sutta"), kinds)
        self.assertNotIn(("numbered_title", "1. Buddhavagga 2. Vibhaṅga Sutta"), kinds)

    def test_a_run_of_numbered_titles_is_a_list_and_not_headings(self) -> None:
        thai = "340\nข้อความในหน้านี้จบแล้ว\nรวมพระสูตรที่มีในสังยุตนี้ คือ\n๑. โกลิตสูตร\n๒. อุปติสสสูตร\nนิทานวรรคที่ ๒ จบ"
        text = "340\nThe text on this page ends here.\nA summary of the suttas contained in this saṃyutta:\n1. Kolitasutta\n2. Upatissasutta\nThe second, Nidānavagga, ends."
        kinds = [(b.kind, b.text) for b in layout_blocks_strict(text, thai)]
        self.assertNotIn("numbered_title", [k for k, t in kinds])
        self.assertNotIn("heading", [k for k, t in kinds if t.startswith(("1.", "2."))])

    def test_the_old_rule_still_makes_a_short_line_a_heading_by_default(self) -> None:
        from translation_pdf import layout_blocks

        kinds = [(b.kind, b.text) for b in layout_blocks("59\nBody sentence here.\nA short verse line\nAnother sentence here.", self.THAI)]
        self.assertIn(("heading", "A short verse line"), kinds)


class TrailingHeaderTests(unittest.TestCase):
    THAI = "คาถานี้อชิตมาณพกล่าวไว้\nบุคคลชื่อว่ามีสังขาตธรรม\nสังยุต] \n๔. กฬารขัตติยวรรค ๑. ภูตสูตร \n๖๑"

    def test_a_title_left_after_the_story_moves_to_the_header_row(self) -> None:
        from redraw_volume import lift_trailing_header

        english = "Saṃyut]\n61\n\nThis verse was spoken by Ajita:\nA person is so.\n\n4. Kaḷārakhattiyavagga 1. Bhūtasutta"
        self.assertEqual(
            lift_trailing_header(english, self.THAI),
            "Saṃyut]\n4. Kaḷārakhattiyavagga 1. Bhūtasutta\n61\n\nThis verse was spoken by Ajita:\nA person is so.\n",
        )

    def test_a_title_left_before_the_footnotes_moves_to_the_header_row(self) -> None:
        from redraw_volume import lift_trailing_header

        english = "Saṃyut]\n85\n\nBody text.\n\n5. Gahapativagga 1. Pañcaverabhayasutta\n¹ A footnote."
        self.assertEqual(
            lift_trailing_header(english, self.THAI),
            "Saṃyut]\n5. Gahapativagga 1. Pañcaverabhayasutta\n85\n\nBody text.\n\n¹ A footnote.\n",
        )

    def test_a_header_written_as_one_line_is_cut_into_fragment_title_and_folio(self) -> None:
        from redraw_volume import split_merged_header

        english = "Saṃyutta] 3. Tatiyapaṇṇāsaka 4. Devadahavagga 7. Ajjhattaniccahetusutta 175\n\nBody text."
        thai = "สังยุต] \n๓. ตติยปัณณาสก์ ๔. เทวทหวรรค ๗. อัชฌัตตอนิจจเหตุสูตร \n๑๗๕\nข้อความ"
        self.assertEqual(split_merged_header(english, thai), "Saṃyutta]\n3. Tatiyapaṇṇāsaka 4. Devadahavagga 7. Ajjhattaniccahetusutta\n175\n\nBody text.")

    def test_a_merged_header_without_the_folio_keeps_the_folio_line_after_it(self) -> None:
        from redraw_volume import split_merged_header

        english = "Saṃyut] 1. Paṭhamapaṇṇāsaka 1. Aniccavagga 6. Bāhirānattasutta\n5\n\nBody."
        thai = "สังยุต] \n๑. ปฐมปัณณาสก์\n๕\nข้อความ"
        self.assertEqual(split_merged_header(english, thai), "Saṃyut]\n1. Paṭhamapaṇṇāsaka 1. Aniccavagga 6. Bāhirānattasutta\n5\n\nBody.")

    def test_a_line_that_is_not_a_header_is_left_alone(self) -> None:
        from redraw_volume import split_merged_header

        english = "Saṃyutta] 3. Something 175\n\nBody."
        self.assertEqual(split_merged_header(english, "ภิกษุทั้งหลาย"), english)

    def test_a_header_row_written_as_fragment_folio_title_is_put_in_order(self) -> None:
        from redraw_volume import order_header_row

        english = "Saṃyutta]\n133\n2. Gilānavagga 10. Nibbidāsutta\n9. Ariyasutta\nBody."
        thai = "สังยุต] \n๑๓๓\n๒. คิลานวรรค ๑๐. นิพพิทาสูตร\n๙. อริยสูตร"
        self.assertEqual(order_header_row(english, thai), "Saṃyutta]\n2. Gilānavagga 10. Nibbidāsutta\n133\n9. Ariyasutta\nBody.")

    def test_a_first_sutta_heading_after_the_folio_is_not_moved(self) -> None:
        from redraw_volume import order_header_row

        english = "Saṃyutta]\n133\n9. Ariyasutta\nOn Noble Qualities"
        self.assertEqual(order_header_row(english, "สังยุต] \n๑๓๓\n๙. อริยสูตร"), english)

    def test_the_first_text_page_has_bold_title_lines_and_its_marker_joins_its_line(self) -> None:
        from redraw_volume import opening_page_blocks

        thai = "พระสุตตันตปิฎก \nสังยุตตนิกาย มหาวารวรรค\nขอนอบน้อมพระผู้มีพระภาค\n๑. มัคคสังยุต\n[๑] ข้าพเจ้าได้สดับมาอย่างนี้"
        english = "Sutta Piṭaka Saṃyuttanikāya Mahāvāravagga\n\nHomage to the Blessed One.\n1. Maggasaṃyutta\n[1]\nThus have I heard:\nAt one time the Blessed One was staying in Sāvatthī."
        kinds = [(b.kind, b.text) for b in opening_page_blocks(english, thai)]
        self.assertEqual(kinds[:3], [("heading", "Sutta Piṭaka Saṃyuttanikāya Mahāvāravagga"), ("heading", "Homage to the Blessed One."), ("heading", "1. Maggasaṃyutta")])
        self.assertIn(("paragraph", "[1] Thus have I heard:"), kinds)

    def test_an_ordinary_page_is_not_a_first_text_page(self) -> None:
        from redraw_volume import opening_page_blocks

        self.assertIsNone(opening_page_blocks("[1]\nBhikkhus, ...", "[๑] ภิกษุทั้งหลาย\nข้อความ\nข้อความ"))

    def test_a_page_whose_header_is_already_in_place_is_left_alone(self) -> None:
        from redraw_volume import lift_trailing_header

        english = "Saṃyut]\n2. Āhāravagga 2. Moḷiyaphaggunasutta\n19\n\nBody text.\n\n3. Another Sutta"
        self.assertEqual(lift_trailing_header(english, self.THAI), english)

    def test_a_page_without_a_header_at_its_end_is_left_alone(self) -> None:
        from redraw_volume import lift_trailing_header

        english = "Saṃyut]\n61\n\nBody text.\n\n4. Kaḷārakhattiyavagga 1. Bhūtasutta"
        self.assertEqual(lift_trailing_header(english, "ภิกษุทั้งหลาย"), english)

    def test_a_sentence_ending_in_a_colon_is_not_part_of_the_header(self) -> None:
        from translation_pdf import layout_blocks

        text = "Saṃyut]\n4. Kaḷārakhattiyavagga 1. Bhūtasutta\n61\nThis verse was spoken by the young man Ajita:\nThose arahants who are here,"
        kinds = [(b.kind, b.text) for b in layout_blocks(text, "", keep_paragraphs=True, strict_headings=True)]
        self.assertNotIn("title", [k for k, t in kinds if t.startswith("This verse")])


if __name__ == "__main__":
    unittest.main()

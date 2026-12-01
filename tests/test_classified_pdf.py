"""Layouts for every Volume 9 page category, without a model call."""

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

from classified_pdf import (  # noqa: E402
    BLANK_PAGE_POLICY,
    UNTRANSLATED_NOTICE,
    order_page_renders,
    render_classified_page,
    select_render_layout,
)
from nonscripture_package import NonScriptureEntry, NonScripturePackage, ReviewLine  # noqa: E402
from page_classifier import BLANK, CANONICAL, CHART, FRONT_MATTER, INDEX as INDEX_CATEGORY, OTHER, TOC  # noqa: E402
from page_layout import LayoutLine, PageLayout, build_page_layout  # noqa: E402
from page_relationships import (  # noqa: E402
    ABBREVIATION_HAS_DESCRIPTION,
    ABBREVIATIONS,
    COMMITTEE,
    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
    CONTENTS,
    FOLLOWING_NAME_ROW,
    HIGH,
    INDEX,
    INDEX_TERM_HAS_LOCATORS,
    SAME_ROW,
    TEXT_PATTERN,
    LayoutRelationship,
)
from page_strategy import BLANK_STRATEGY, FRONT_MATTER_STRATEGY  # noqa: E402
from translation_package import REVIEW_REQUIRED  # noqa: E402
from translation_pdf import layout_blocks, unicode_font_path  # noqa: E402


DAMAGED_LOCATOR = "๓๓๙/๑๓๒-๑๓๓,๓๔๔/๑๓๘,๓ร๖-๓๔๗/๑๔๔,๕๑๙/๒๓๐"


def _entry(kind: str, line_id: str, text: str, related: tuple[tuple[str, str], ...] = ()) -> NonScriptureEntry:
    return NonScriptureEntry(
        kind=kind,
        source_line_id=line_id,
        source_text=text,
        related_line_ids=tuple(item[0] for item in related),
        related_texts=tuple(item[1] for item in related),
        evidence=(TEXT_PATTERN,),
    )


def _package(
    kind: str,
    entries: tuple[NonScriptureEntry, ...] = (),
    unresolved: tuple[ReviewLine, ...] = (),
    continuation: tuple[str, ...] = (),
    *,
    confirmed: bool = True,
    source_ids: tuple[str, ...] | None = None,
) -> NonScripturePackage:
    if source_ids is None:
        ordered: list[str] = []
        for entry in entries:
            ordered.append(entry.source_line_id)
            ordered.extend(entry.related_line_ids)
        ordered.extend(line.line_id for line in unresolved)
        source_ids = tuple(ordered)
    return NonScripturePackage(
        kind=kind,
        status=REVIEW_REQUIRED,
        confirmed=confirmed,
        entries=entries,
        unresolved_lines=unresolved,
        source_line_ids=tuple(source_ids),
        notes=(),
        continuation_line_ids=continuation,
    )


def _link(source: str, related: str, evidence: tuple[str, ...]) -> LayoutRelationship:
    return LayoutRelationship(
        relationship_type=COMMITTEE_MEMBER_HAS_ATTRIBUTE,
        source_line_id=source,
        related_line_ids=(related,),
        evidence=evidence,
        confidence=HIGH,
    )


def _rows(page: pymupdf.Page) -> list[tuple[float, float, str]]:
    found: list[tuple[float, float, str]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).replace("\xa0", " ").strip()
            if not text:
                continue
            box = line["bbox"]
            found.append((box[1], (box[0] + box[2]) / 2, text))
    return found


def _row_containing(rows: list[tuple[float, float, str]], needle: str) -> tuple[float, float, str]:
    for row in rows:
        if needle in row[2]:
            return row
    raise AssertionError(f"{needle!r} not found in {rows!r}")


class LayoutSelectionTests(unittest.TestCase):
    def test_each_category_has_its_own_layout(self) -> None:
        chosen = {
            "front matter": select_render_layout(category=FRONT_MATTER, strategy=FRONT_MATTER_STRATEGY),
            "abbreviations": select_render_layout(
                category=INDEX_CATEGORY, strategy=ABBREVIATIONS, confirmed=True
            ),
            "contents": select_render_layout(category=TOC, strategy=CONTENTS, confirmed=True),
            "scripture": select_render_layout(category=CANONICAL),
            "index": select_render_layout(category=INDEX_CATEGORY, strategy=INDEX, confirmed=True),
            "committee": select_render_layout(category=OTHER, strategy=COMMITTEE, confirmed=True),
            "blank": select_render_layout(category=BLANK, strategy=BLANK_STRATEGY),
            "chart": select_render_layout(category=CHART),
        }
        self.assertEqual(
            list(chosen.values()),
            [
                "front_matter",
                "abbreviations",
                "contents",
                "scripture",
                "index",
                "committee",
                "blank",
                "chart",
            ],
        )
        self.assertEqual(len(set(chosen.values())), 8)

    def test_a_shared_index_category_is_not_guessed(self) -> None:
        self.assertEqual(select_render_layout(category=INDEX_CATEGORY), "unknown")
        self.assertEqual(select_render_layout(category=OTHER), "unknown")
        self.assertEqual(select_render_layout(category=CHART), "chart")
        self.assertEqual(
            select_render_layout(category=OTHER, reason="committee/credits list and academic/degree lines"),
            "committee_unconfirmed",
        )
        self.assertEqual(
            select_render_layout(category=OTHER, reason="person/degree credits without scripture prose"),
            "committee_unconfirmed",
        )

    def test_the_buddha_chart_keeps_one_row_per_buddha(self) -> None:
        pdf = PROJECT_ROOT / "data" / "input" / "10.พระสุตตันตปิฎก (สุตตันต. ๒).pdf"
        extracted = PROJECT_ROOT / "data" / "output" / "volume10" / "extracted_pages.json"
        layout = build_page_layout(13, pdf_path=pdf, extracted_pages_path=extracted)
        drawn = render_classified_page(pdf_page=13, category=CHART, source_layout=layout)
        self.assertEqual(drawn.layout, "chart")
        self.assertFalse(drawn.translation_complete)
        tables = [row for row in drawn.rows if row.flag == "table"]
        self.assertEqual(tables[0].cells[0], "ลำดับที่")
        self.assertEqual(len(tables), 8)
        vipassi = tables[1]
        joined = " ".join(vipassi.cells)
        self.assertIn("พระวิปัสสี", joined)
        self.assertIn("พระนางพันธุมดี", joined)
        self.assertIn("กรุงพันธุมดี", joined)

    def test_scripture_wins_over_another_strategy(self) -> None:
        self.assertEqual(
            select_render_layout(category=CANONICAL, strategy=CONTENTS, confirmed=True),
            "scripture",
        )

    def test_unconfirmed_contents_does_not_use_the_contents_layout(self) -> None:
        self.assertEqual(
            select_render_layout(category=TOC, strategy=CONTENTS, confirmed=False),
            "contents_unconfirmed",
        )


class ClassifiedPdfTests(unittest.TestCase):
    def test_abbreviations_keep_each_token_with_its_descriptions(self) -> None:
        unicode_font_path()
        package = _package(
            ABBREVIATIONS,
            (
                _entry(
                    ABBREVIATION_HAS_DESCRIPTION,
                    "a1",
                    "วิ.",
                    (("d1", "วินัยปิฎก"), ("d2", "คำอธิบาย")),
                ),
                _entry(ABBREVIATION_HAS_DESCRIPTION, "a2", "สุต.", (("d3", "สุตตันตปิฎก"),)),
            ),
            (ReviewLine("u1", "[๔]"),),
        )
        reply = "\n".join(
            (
                "ABBREVIATION ENTRIES",
                "thai: วิ.",
                "english: CHANGED",
                "description thai: วินัยปิฎก",
                "description english: Tathāgata",
                "description thai: คำอธิบาย",
                "description english: A basket.",
                "thai: สุต.",
                "english: สุต.",
                "description thai: สุตตันตปิฎก",
                "description english: A basket.",
                "UNRESOLVED LINES",
                "thai: [๔]",
                "english: [4]",
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "abbreviations.pdf"
            result = render_classified_page(
                pdf_page=59,
                category=INDEX_CATEGORY,
                strategy=ABBREVIATIONS,
                confirmed=True,
                package=package,
                english=reply,
                destination=path,
            )
            saved = pymupdf.open(path)
            extracted = saved[0].get_text()
            positions = _rows(saved[0])
            saved.close()
        tables = [row for row in result.rows if row.flag == "table"]
        self.assertEqual([row.cells for row in tables], [("วิ.", "Tathāgata", "A basket."), ("สุต.", "A basket.")])
        self.assertNotIn("CHANGED", extracted)
        self.assertIn("Vi.", extracted)
        self.assertIn("Suta.", extracted)
        self.assertNotIn("วิ.", extracted)
        self.assertIn("ā", extracted)
        self.assertTrue(result.translation_complete)
        self.assertFalse(result.certifies_semantic_accuracy)
        token = _row_containing(positions, "Vi.")
        pitaka = _row_containing(positions, "Tathāgata")
        basket = _row_containing(positions, "A basket.")
        self.assertLess(abs(token[0] - pitaka[0]), 8)
        self.assertLess(abs(token[0] - basket[0]), 8)
        self.assertLess(token[1], pitaka[1])
        self.assertLess(pitaka[1], basket[1])
        self.assertLess(pitaka[1], 360)
        second = _row_containing(positions, "Suta.")
        second_gloss = next(row for row in positions if "A basket." in row[2] and abs(row[0] - second[0]) < 8)
        self.assertLess(abs(second_gloss[1] - pitaka[1]), abs(second_gloss[1] - basket[1]))

    def test_a_description_wider_than_its_column_stays_on_the_token_row(self) -> None:
        unicode_font_path()
        wide = "Parajikakanda-Sanghadisesadi-"
        package = _package(
            ABBREVIATIONS,
            (
                _entry(
                    ABBREVIATION_HAS_DESCRIPTION,
                    "a1",
                    "วิ.อ.",
                    (("d1", "วินัย"), ("d2", "ปาราชิก"), ("d3", "มหาวรรค")),
                ),
            ),
        )
        reply = "\n".join(
            (
                "ABBREVIATION ENTRIES",
                "thai: วิ.อ.",
                "english: วิ.อ.",
                "description thai: วินัย",
                "description english: Vinayapiṭaka",
                "description thai: ปาราชิก",
                "description english: " + wide,
                "description thai: มหาวรรค",
                "description english: Mahāvagga",
                "UNRESOLVED LINES",
                "(no unresolved lines)",
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wide.pdf"
            render_classified_page(
                pdf_page=61,
                category=INDEX_CATEGORY,
                strategy=ABBREVIATIONS,
                confirmed=True,
                package=package,
                english=reply,
                destination=path,
            )
            saved = pymupdf.open(path)
            positions = _rows(saved[0])
            text = saved[0].get_text()
            saved.close()
        self.assertIn(wide, text.replace("\n", ""))
        token = _row_containing(positions, "Vi.A.")
        name = _row_containing(positions, "Parajikakanda")
        self.assertLess(abs(token[0] - name[0]), 8)
        self.assertLess(name[1], 450)

    def test_a_heading_drawn_from_the_text_layer_returns_to_its_printed_row(self) -> None:
        package = _package(
            INDEX,
            (
                _entry(INDEX_TERM_HAS_LOCATORS, "t1", "กองทัพ", (("d1", "๑/๒"),)),
                _entry(INDEX_TERM_HAS_LOCATORS, "t2", "กรรม", (("d2", "๓/๔"),)),
            ),
            (ReviewLine("h1", "ดรรชนี"),),
            source_ids=("t1", "d1", "t2", "d2", "h1"),
        )
        lines = []
        for order, line_id, text in (
            (0, "t1", "กองทัพ"),
            (1, "d1", "๑/๒"),
            (2, "h1", "ดรรชนี"),
            (3, "t2", "กรรม"),
            (4, "d2", "๓/๔"),
        ):
            lines.append(
                LayoutLine(
                    line_id=line_id,
                    text=text,
                    bbox=(50, 40 + order * 20, 200, 54 + order * 20),
                    block_index=0,
                    line_index=order,
                    source_order=order,
                    row_index=order,
                    column_index=0,
                    reading_order=order,
                    words=(),
                )
            )
        layout = PageLayout(
            pdf_page=63,
            page_width=595,
            page_height=842,
            lines=tuple(lines),
            pdf_text="",
            extracted_text=None,
            extraction_matches_pdf_text=False,
            pdf_text_disagreements=(),
            reading_order_disagreements=(),
        )
        result = render_classified_page(
            pdf_page=63,
            category=INDEX_CATEGORY,
            strategy=INDEX,
            confirmed=True,
            package=package,
            english="\n".join(
                (
                    "INDEX ENTRIES",
                    "thai: กองทัพ",
                    "english: Army",
                    "locator: ๑/๒",
                    "thai: กรรม",
                    "english: Kamma",
                    "locator: ๓/๔",
                    "UNRESOLVED LINES",
                    "thai: ดรรชนี",
                    "english: Index",
                )
            ),
            source_layout=layout,
        )
        visible = [(row.kind, row.left or (row.cells[0] if row.cells else "")) for row in result.rows]
        self.assertEqual(visible, [("pair", "Army"), ("heading", "Index"), ("pair", "Kamma")])

    def test_index_locators_stay_exact_and_unresolved_lines_stay_separate(self) -> None:
        package = _package(
            INDEX,
            (
                NonScriptureEntry(
                    kind=INDEX_TERM_HAS_LOCATORS,
                    source_line_id="t1",
                    source_text="มหาศาล พราหมณ์",
                    related_line_ids=("l1",),
                    related_texts=("๔/๕", DAMAGED_LOCATOR),
                    evidence=(TEXT_PATTERN,),
                ),
            ),
            (ReviewLine("c1", "๓/๔"), ReviewLine("u1", "ก. คำนำ")),
            continuation=("c1",),
            source_ids=("c1", "t1", "l1", "u1"),
        )
        reply = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: มหาศาล พราหมณ์",
                "english: The great brahmin",
                "locator: ๙๙๙",
                "UNRESOLVED LINES",
                "locator: ๓/๔",
                "thai: ก. คำนำ",
                "english: A. Preface",
            )
        )
        result = render_classified_page(
            pdf_page=363,
            category=INDEX_CATEGORY,
            strategy=INDEX,
            confirmed=True,
            package=package,
            english=reply,
        )
        self.assertEqual(result.rows[0].flag, "continuation")
        self.assertEqual(result.rows[0].left, "๓/๔")
        term = next(row for row in result.rows if row.left == "The great brahmin")
        self.assertEqual(term.right, "๔/๕")
        wrapped = next(row for row in result.rows if row.right == DAMAGED_LOCATOR)
        self.assertEqual(wrapped.left, "")
        heading = next(row for row in result.rows if row.left == "A. Preface")
        self.assertEqual(heading.kind, "heading")
        self.assertEqual(heading.flag, "")
        self.assertFalse(any(row.flag == "unresolved" for row in result.rows))
        self.assertNotIn("๙๙๙", " ".join(row.right for row in result.rows))
        self.assertIn("ร", wrapped.right)
        self.assertFalse(result.translation_complete)

    def test_a_folio_and_a_translated_heading_are_drawn_without_the_review_label(self) -> None:
        package = _package(
            INDEX,
            (
                _entry(INDEX_TERM_HAS_LOCATORS, "t1", "ขู่กรรโชก", (("l1", "๑๐/๕"),)),
            ),
            (
                ReviewLine("p1", "๒๕๕"),
                ReviewLine("p2", "๒๕๕"),
                ReviewLine("h1", "ดรรชนี"),
                ReviewLine("h2", "หมวด ๒"),
                ReviewLine("u1", "คำที่ไม่มีคำแปล"),
            ),
            source_ids=("p1", "p2", "h1", "h2", "t1", "l1", "u1"),
        )
        reply = "\n".join(
            (
                "INDEX ENTRIES",
                "thai: ขู่กรรโชก",
                "english: Extortion",
                "locator: ๑๐/๕",
                "UNRESOLVED LINES",
                "thai: ๒๕๕",
                "english: 255",
                "thai: ๒๕๕",
                "english: 255",
                "thai: ดรรชนี",
                "english: Index",
                "thai: หมวด ๒",
                "english: Category of 2",
                "thai: คำที่ไม่มีคำแปล",
                "english:",
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.pdf"
            result = render_classified_page(
                pdf_page=329,
                category=INDEX_CATEGORY,
                strategy=INDEX,
                confirmed=True,
                package=package,
                english=reply,
                destination=path,
            )
            saved = pymupdf.open(path)
            text = saved[0].get_text()
            saved.close()
        self.assertEqual([row.left for row in result.rows if row.kind == "page_number"], ["255"])
        self.assertEqual(
            [row.left for row in result.rows if row.kind == "heading"],
            ["Index", "Category of 2"],
        )
        unresolved = next(row for row in result.rows if row.flag == "unresolved")
        self.assertEqual(unresolved.left, "คำที่ไม่มีคำแปล")
        self.assertIn("[unresolved] คำที่ไม่มีคำแปล", text)
        self.assertEqual(text.count("[unresolved]"), 1)
        self.assertNotIn("๒", text)
        self.assertIn("Extortion", text)
        self.assertIn("10/5", text)

    def test_a_same_row_locator_and_description_are_still_drawn(self) -> None:
        index = _package(
            INDEX,
            (
                NonScriptureEntry(
                    kind=INDEX_TERM_HAS_LOCATORS,
                    source_line_id="t1",
                    source_text="กองทัพ",
                    related_line_ids=("l1",),
                    related_texts=("๔/๕",),
                    evidence=(SAME_ROW, TEXT_PATTERN),
                ),
            ),
            source_ids=("t1", "l1"),
        )
        relationship = LayoutRelationship(
            relationship_type=INDEX_TERM_HAS_LOCATORS,
            source_line_id="t1",
            related_line_ids=("l1",),
            evidence=(SAME_ROW, TEXT_PATTERN),
            confidence=HIGH,
        )
        drawn = render_classified_page(
            pdf_page=324,
            category=INDEX_CATEGORY,
            strategy=INDEX,
            confirmed=True,
            package=index,
            relationships=(relationship,),
            english="\n".join(
                (
                    "INDEX ENTRIES",
                    "thai: กองทัพ",
                    "english: Army",
                    "locator: ๔/๕",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        term = next(row for row in drawn.rows if row.left == "Army")
        self.assertEqual(term.right, "๔/๕")
        unicode_font_path()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.pdf"
            render_classified_page(
                pdf_page=324,
                category=INDEX_CATEGORY,
                strategy=INDEX,
                confirmed=True,
                package=index,
                relationships=(relationship,),
                english="\n".join(
                    (
                        "INDEX ENTRIES",
                        "thai: กองทัพ",
                        "english: Army",
                        "locator: ๙๙๙",
                        "UNRESOLVED LINES",
                        "(no unresolved lines)",
                    )
                ),
                destination=path,
            )
            saved = pymupdf.open(path)
            extracted = saved[0].get_text()
            saved.close()
        self.assertIn("4/5", extracted)
        self.assertNotIn("๔", extracted)
        self.assertNotIn("999", extracted)

        abbreviations = _package(
            ABBREVIATIONS,
            (
                _entry(
                    ABBREVIATION_HAS_DESCRIPTION,
                    "a1",
                    "วิ.",
                    (("d1", "วินัยปิฎก"),),
                ),
            ),
            source_ids=("a1", "d1"),
        )
        described = render_classified_page(
            pdf_page=59,
            category=INDEX_CATEGORY,
            strategy=ABBREVIATIONS,
            confirmed=True,
            package=abbreviations,
            relationships=(
                LayoutRelationship(
                    relationship_type=ABBREVIATION_HAS_DESCRIPTION,
                    source_line_id="a1",
                    related_line_ids=("d1",),
                    evidence=(SAME_ROW, TEXT_PATTERN),
                    confidence=HIGH,
                ),
            ),
            english="\n".join(
                (
                    "ABBREVIATION ENTRIES",
                    "thai: วิ.",
                    "english: วิ.",
                    "description thai: วินัยปิฎก",
                    "description english: Vinaya Piṭaka",
                    "UNRESOLVED LINES",
                    "(no unresolved lines)",
                )
            ),
        )
        pair = next(row for row in described.rows if row.cells and row.cells[0] == "วิ.")
        self.assertEqual(pair.cells[1], "Vinaya Piṭaka")
        self.assertFalse(any(cell.startswith("[untranslated]") for row in described.rows for cell in row.cells))

    def test_a_dense_abbreviation_page_keeps_every_description_on_one_sheet(self) -> None:
        unicode_font_path()
        count = 70
        entries = tuple(
            _entry(ABBREVIATION_HAS_DESCRIPTION, f"a{index}", f"ท.{index}.", ((f"d{index}", "คำอธิบาย"),))
            for index in range(count)
        )
        package = _package(ABBREVIATIONS, entries)
        lines = ["ABBREVIATION ENTRIES"]
        for index in range(count):
            lines.extend(
                (
                    f"thai: ท.{index}.",
                    f"english: ท.{index}.",
                    "description thai: คำอธิบาย",
                    f"description english: Explanation {index}",
                )
            )
        lines.extend(("UNRESOLVED LINES", "(no unresolved lines)"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dense.pdf"
            result = render_classified_page(
                pdf_page=62,
                category=INDEX_CATEGORY,
                strategy=ABBREVIATIONS,
                confirmed=True,
                package=package,
                english="\n".join(lines),
                destination=path,
            )
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            self.assertIn("Explanation 69", saved[0].get_text())
            saved.close()
        self.assertTrue(result.translation_complete)
        self.assertFalse(result.certifies_semantic_accuracy)

    def test_committee_columns_do_not_merge_people_who_share_a_role(self) -> None:
        unicode_font_path()
        first = _entry(
            COMMITTEE_MEMBER_HAS_ATTRIBUTE,
            "n1",
            "สมเด็จ",
            (("d1", "ป.ธ.๗"), ("r1", "ประธาน"), ("p1", "(สุวรรณ)")),
        )
        second = _entry(
            COMMITTEE_MEMBER_HAS_ATTRIBUTE,
            "n2",
            "อุดม",
            (("d2", "พธ.ด."), ("r2", "ประธาน")),
        )
        package = _package(COMMITTEE, (first, second), (ReviewLine("h1", "คณะกรรมการ"),))
        reply = "\n".join(
            (
                "COMMITTEE ENTRIES",
                "thai: สมเด็จ",
                "english: Somdet",
                "attribute: ป.ธ.๗",
                "attribute: ประธาน",
                "attribute: (สุวรรณ)",
                "thai: อุดม",
                "english: Udom",
                "attribute: พธ.ด.",
                "attribute: ประธาน",
                "UNRESOLVED LINES",
                "thai: คณะกรรมการ",
                "english: The committee",
            )
        )
        links = (
            _link("n1", "d1", (SAME_ROW, TEXT_PATTERN)),
            _link("n1", "r1", (SAME_ROW, TEXT_PATTERN)),
            _link("n1", "p1", (FOLLOWING_NAME_ROW, TEXT_PATTERN)),
            _link("n2", "d2", (SAME_ROW, TEXT_PATTERN)),
            _link("n2", "r2", (SAME_ROW, TEXT_PATTERN)),
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "committee.pdf"
            result = render_classified_page(
                pdf_page=391,
                category=OTHER,
                strategy=COMMITTEE,
                confirmed=True,
                package=package,
                relationships=links,
                english=reply,
                destination=path,
            )
            saved = pymupdf.open(path)
            positions = _rows(saved[0])
            saved.close()
        columns = [row for row in result.rows if row.kind == "columns"]
        self.assertEqual(columns[0].cells, ("สมเด็จ", "ป.ธ.๗", "ประธาน"))
        udom = next(row for row in columns if row.cells and row.cells[0] == "อุดม")
        self.assertEqual(udom.cells, ("อุดม", "พธ.ด.", "ประธาน"))
        self.assertEqual(sum(row.cells.count("ประธาน") for row in columns), 2)
        parenthetical_row = next(row for row in result.rows if row.cells and row.cells[0] == "(สุวรรณ)")
        self.assertEqual(parenthetical_row.cells, ("(สุวรรณ)", "", ""))
        name = _row_containing(positions, "สมเด็จ")
        degree = _row_containing(positions, "ป.ธ.7")
        parenthetical = _row_containing(positions, "สุวรรณ")
        second_name = _row_containing(positions, "อุดม")
        self.assertLess(abs(name[0] - degree[0]), 8)
        self.assertLess(name[0], parenthetical[0])
        self.assertLess(parenthetical[0], second_name[0])

    def test_a_translated_role_stays_in_its_column_on_one_page(self) -> None:
        unicode_font_path()
        people = []
        links = []
        reply = ["COMMITTEE ENTRIES"]
        for number in range(1, 31):
            name_id = f"n{number}"
            degree_id = f"d{number}"
            role_id = f"r{number}"
            people.append(
                _entry(
                    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
                    name_id,
                    f"ชื่อ {number}",
                    ((degree_id, "ป.ธ.๙"), (role_id, "กรรมการ")),
                )
            )
            links.append(_link(name_id, degree_id, (SAME_ROW, TEXT_PATTERN)))
            links.append(_link(name_id, role_id, (FOLLOWING_NAME_ROW, TEXT_PATTERN)))
            reply.extend(
                (
                    f"thai: ชื่อ {number}",
                    f"english: ชื่อ {number}",
                    "attribute: ป.ธ.๙",
                    "role english:",
                    "attribute: กรรมการ",
                    "role english: Committee Member",
                )
            )
        reply.extend(("UNRESOLVED LINES", "thai: ๓๒๙", "english: 329"))
        package = _package(COMMITTEE, tuple(people), (ReviewLine("p1", "๓๒๙"),))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "committee.pdf"
            result = render_classified_page(
                pdf_page=4,
                category=OTHER,
                strategy=COMMITTEE,
                confirmed=True,
                package=package,
                relationships=tuple(links),
                english="\n".join(reply),
                destination=path,
            )
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            text = saved[0].get_text()
            saved.close()
        self.assertIn("ชื่อ 30", text)
        self.assertNotIn("[unresolved]", text)
        self.assertNotIn("กรรมการ", text)
        self.assertIn("Committee Member", text)
        self.assertIn("329", text)
        role_row = next(row for row in result.rows if row.kind == "columns" and "Committee Member" in row.cells)
        self.assertEqual(role_row.cells[-1], "Committee Member")
        self.assertEqual(result.rows[0].kind, "page_number")
        self.assertEqual(result.rows[0].left, "329")

    def test_an_unseen_page_uses_the_same_one_sheet_rule(self) -> None:
        prose = "\n".join(
            f"Unseen paragraph {number}. " + ("The preface continues. " * 6)
            for number in range(1, 19)
        )
        entries = tuple(
            _entry(
                ABBREVIATION_HAS_DESCRIPTION,
                f"a{number}",
                f"u{number}.",
                ((f"d{number}", f"คำ {number}"),),
            )
            for number in range(1, 25)
        )
        reply = ["ABBREVIATION ENTRIES"]
        for number in range(1, 25):
            reply.extend(
                (
                    f"thai: u{number}.",
                    f"english: u{number}.",
                    f"description thai: คำ {number}",
                    f"description english: Unseen gloss {number}",
                )
            )
        reply.append("UNRESOLVED LINES")
        terms = tuple(
            NonScriptureEntry(
                kind=INDEX_TERM_HAS_LOCATORS,
                source_line_id=f"t{number}",
                source_text=f"คำ {number}",
                related_line_ids=(f"l{number}",),
                related_texts=(f"{number}/9",),
                evidence=(TEXT_PATTERN,),
            )
            for number in range(1, 25)
        )
        index_reply = ["INDEX ENTRIES"]
        for number in range(1, 25):
            index_reply.extend(
                (
                    f"thai: คำ {number}",
                    f"english: Unseen term {number}",
                    "locator: kept",
                )
            )
        index_reply.append("UNRESOLVED LINES")
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            preface = folder_path / "preface.pdf"
            render_classified_page(
                pdf_page=9001,
                category=FRONT_MATTER,
                strategy=FRONT_MATTER_STRATEGY,
                english=prose,
                destination=preface,
            )
            abbreviations = folder_path / "abbreviations.pdf"
            render_classified_page(
                pdf_page=9001,
                category=INDEX_CATEGORY,
                strategy=ABBREVIATIONS,
                confirmed=True,
                package=_package(ABBREVIATIONS, entries),
                english="\n".join(reply),
                destination=abbreviations,
            )
            index = folder_path / "index.pdf"
            render_classified_page(
                pdf_page=9001,
                category=INDEX_CATEGORY,
                strategy=INDEX,
                confirmed=True,
                package=_package(INDEX, terms),
                english="\n".join(index_reply),
                destination=index,
            )
            saved = {
                "preface": pymupdf.open(preface),
                "abbreviations": pymupdf.open(abbreviations),
                "index": pymupdf.open(index),
            }
            counts = {name: doc.page_count for name, doc in saved.items()}
            texts = {name: doc[0].get_text().replace("\xa0", " ") for name, doc in saved.items()}
            for doc in saved.values():
                doc.close()
        self.assertEqual(counts, {"preface": 1, "abbreviations": 1, "index": 1})
        self.assertIn("Unseen paragraph 1", texts["preface"])
        self.assertIn("Unseen paragraph 18", texts["preface"])
        self.assertIn("Unseen gloss 1", texts["abbreviations"])
        self.assertIn("Unseen gloss 24", texts["abbreviations"])
        self.assertIn("Unseen term 1", texts["index"])
        self.assertIn("Unseen term 24", texts["index"])

    def test_a_degree_sharing_a_line_with_a_role_keeps_both_columns(self) -> None:
        entry = _entry(
            COMMITTEE_MEMBER_HAS_ATTRIBUTE,
            "n1",
            "นายอดิศักดิ์",
            (
                ("num", "๑."),
                ("rest", "ทองบุญ"),
                ("deg", "ป.ธ.๙,พธ.บ.,Ph.D. กรรมการและเลขานุการ"),
                ("paren", "(จรรยา ชินวํโส)"),
            ),
        )
        package = _package(COMMITTEE, (entry,))
        reply = "\n".join(
            (
                "COMMITTEE ENTRIES",
                "thai: นายอดิศักดิ์",
                "english: Mr. Adisak",
                "attribute: ๑.",
                "role english:",
                "attribute: ทองบุญ",
                "role english:",
                "attribute: ป.ธ.๙,พธ.บ.,Ph.D. กรรมการและเลขานุการ",
                "role english: Member and Secretary",
                "attribute: (จรรยา ชินวํโส)",
                "role english:",
                "UNRESOLVED LINES",
            )
        )
        links = (
            _link("n1", "num", (SAME_ROW, TEXT_PATTERN)),
            _link("n1", "rest", (SAME_ROW, TEXT_PATTERN)),
            _link("n1", "deg", (SAME_ROW, TEXT_PATTERN)),
            _link("n1", "paren", (FOLLOWING_NAME_ROW, TEXT_PATTERN)),
        )
        result = render_classified_page(
            pdf_page=399,
            category=OTHER,
            strategy=COMMITTEE,
            confirmed=True,
            package=package,
            relationships=links,
            english=reply,
        )
        person = next(row for row in result.rows if row.kind == "columns" and "นายอดิศักดิ์" in row.cells[0])
        self.assertEqual(person.cells[0], "๑. นายอดิศักดิ์ ทองบุญ")
        self.assertEqual(person.cells[1], "ป.ธ.๙,พธ.บ.,Ph.D.")
        self.assertEqual(person.cells[2], "Member and Secretary")
        parenthetical = next(row for row in result.rows if row.cells and row.cells[0].startswith("("))
        self.assertEqual(parenthetical.cells[0], "(จรรยา ชินวํโส)")
        self.assertNotIn("กรรมการ", " ".join(person.cells))

    def test_the_english_columns_follow_the_source_page(self) -> None:
        unicode_font_path()
        entry = _entry(
            COMMITTEE_MEMBER_HAS_ATTRIBUTE,
            "n1",
            "พระเมธี",
            (("d1", "ป.ธ.๙"), ("r1", "ประธาน")),
        )
        package = _package(COMMITTEE, (entry,))
        reply = "\n".join(
            (
                "COMMITTEE ENTRIES",
                "thai: พระเมธี",
                "english: พระเมธี",
                "attribute: ป.ธ.๙",
                "role english:",
                "attribute: ประธาน",
                "role english: Chair",
                "UNRESOLVED LINES",
                "(no unresolved lines)",
            )
        )
        links = (
            _link("n1", "d1", (SAME_ROW, TEXT_PATTERN)),
            _link("n1", "r1", (SAME_ROW, TEXT_PATTERN)),
        )
        lines = []
        order = 0
        for row, top in ((0, 90), (1, 120)):
            for line_id, text, x, width in (
                (f"n{row}", "พระเมธี", 60, 100),
                (f"d{row}", "ป.ธ.๙", 180, 50),
                (f"r{row}", "ประธาน", 470, 50),
            ):
                lines.append(
                    LayoutLine(
                        line_id=line_id,
                        text=text,
                        bbox=(x, top, x + width, top + 14),
                        block_index=0,
                        line_index=order,
                        source_order=order,
                        row_index=row,
                        column_index=0,
                        reading_order=order,
                        words=(),
                    )
                )
                order += 1
        layout = PageLayout(
            pdf_page=391,
            page_width=600,
            page_height=840,
            lines=tuple(lines),
            pdf_text="",
            extracted_text=None,
            extraction_matches_pdf_text=True,
            pdf_text_disagreements=(),
            reading_order_disagreements=(),
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "committee.pdf"
            render_classified_page(
                pdf_page=391,
                category=OTHER,
                strategy=COMMITTEE,
                confirmed=True,
                package=package,
                relationships=links,
                english=reply,
                destination=path,
                source_layout=layout,
            )
            saved = pymupdf.open(path)
            positions = _rows(saved[0])
            saved.close()
        role = _row_containing(positions, "Chair")
        degree = _row_containing(positions, "ป.ธ.9")
        self.assertLess(degree[1], role[1])
        self.assertGreater(role[1], 430)

    def test_front_matter_stays_paragraphs_until_a_heading_is_supplied(self) -> None:
        contents_shape = "\n".join(
            (
                "Preface",
                "About impossible things",
                "43",
                "Simile of the net",
                "45",
                "The story of the king",
                "48",
                "Virtue",
                "65",
            )
        )
        plain = render_classified_page(
            pdf_page=5,
            category=FRONT_MATTER,
            strategy=FRONT_MATTER_STRATEGY,
            english=contents_shape,
        )
        self.assertEqual(plain.layout, "front_matter")
        self.assertTrue(all(row.kind == "paragraph" for row in plain.rows))
        self.assertTrue(all(row.right == "" for row in plain.rows))
        package = _package(
            FRONT_MATTER_STRATEGY,
            unresolved=(ReviewLine("h1", "คำนำ"), ReviewLine("b1", "ข้อความ")),
            confirmed=False,
        )
        reply = "\n".join(
            (
                "SOURCE LINES",
                "thai: คำนำ",
                "english: Preface",
                "thai: ข้อความ",
                "english: The book opens with a preface.",
            )
        )
        marked = render_classified_page(
            pdf_page=5,
            category=FRONT_MATTER,
            strategy=FRONT_MATTER_STRATEGY,
            package=package,
            english=reply,
            heading_line_ids=("h1", "missing"),
        )
        self.assertEqual([row.kind for row in marked.rows], ["heading", "paragraph"])
        self.assertEqual(marked.rows[0].left, "Preface")

    def test_blank_pages_keep_their_position_and_are_not_complete(self) -> None:
        self.assertIn("No combined", BLANK_PAGE_POLICY)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "blank.pdf"
            blank = render_classified_page(
                pdf_page=2,
                category=BLANK,
                strategy=BLANK_STRATEGY,
                destination=path,
            )
            saved = pymupdf.open(path)
            self.assertEqual(saved.page_count, 1)
            self.assertEqual(saved[0].get_text().strip(), "")
            saved.close()
        self.assertEqual(blank.status, "blank")
        self.assertFalse(blank.translation_complete)
        self.assertTrue(blank.occupies_position)
        sourced = _package(
            BLANK_STRATEGY,
            unresolved=(ReviewLine("s1", "คำนำ"),),
            confirmed=False,
        )
        kept = render_classified_page(
            pdf_page=74,
            category=BLANK,
            strategy=BLANK_STRATEGY,
            package=sourced,
        )
        self.assertIn("คำนำ", kept.rows[0].left)
        self.assertFalse(kept.translation_complete)

    def test_page_order_keeps_blank_and_untranslated_pages(self) -> None:
        blank = render_classified_page(pdf_page=2, category=BLANK, strategy=BLANK_STRATEGY)
        missing = render_classified_page(pdf_page=92, category=CANONICAL)
        ready = render_classified_page(
            pdf_page=59,
            category=INDEX_CATEGORY,
            strategy=ABBREVIATIONS,
            confirmed=True,
            package=_package(
                ABBREVIATIONS,
                (_entry(ABBREVIATION_HAS_DESCRIPTION, "a1", "วิ.", (("d1", "วินัย"),)),),
            ),
            english="\n".join(
                (
                    "ABBREVIATION ENTRIES",
                    "thai: วิ.",
                    "english: วิ.",
                    "description thai: วินัย",
                    "description english: Vinaya",
                    "UNRESOLVED LINES",
                )
            ),
        )
        ordered = order_page_renders([ready, missing, blank])
        self.assertEqual([item.pdf_page for item in ordered], [2, 59, 92])
        self.assertTrue(all(item.occupies_position for item in ordered))
        self.assertFalse(missing.translation_complete)
        self.assertFalse(blank.translation_complete)
        self.assertFalse(ready.translation_complete)

    def test_a_missing_scripture_draft_is_not_marked_complete(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing.pdf"
            result = render_classified_page(
                pdf_page=92,
                category=CANONICAL,
                destination=path,
            )
            saved = pymupdf.open(path)
            extracted = saved[0].get_text().replace("\xa0", " ")
            saved.close()
        self.assertIn(UNTRANSLATED_NOTICE, extracted)
        self.assertIn("PDF page 92", extracted)
        self.assertEqual(result.legacy_blocks, ())
        self.assertFalse(result.translation_complete)
        self.assertFalse(result.model_called)

    def test_an_unknown_layout_is_not_drawn_as_contents_or_scripture(self) -> None:
        english = "About impossible things\n43\nSimile\n45\nStory\n48\nVirtue\n65\n"
        plan = render_classified_page(pdf_page=300, category=INDEX_CATEGORY, english=english)
        self.assertEqual(plan.layout, "unknown")
        self.assertEqual(plan.rows, ())
        self.assertFalse(plan.translation_complete)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unknown.pdf"
            with self.assertRaises(ValueError):
                render_classified_page(
                    pdf_page=300,
                    category=INDEX_CATEGORY,
                    english=english,
                    destination=path,
                )
            self.assertFalse(path.exists())

    def test_unconfirmed_contents_is_not_forced_into_contents_rows(self) -> None:
        english = "About impossible things\n43\nSimile\n45\nStory\n48\nVirtue\n65\n"
        result = render_classified_page(
            pdf_page=65,
            category=TOC,
            strategy=CONTENTS,
            confirmed=False,
            english=english,
        )
        self.assertEqual(result.layout, "contents_unconfirmed")
        self.assertFalse(any(row.kind == "pair" for row in result.rows))
        self.assertFalse(result.translation_complete)
        self.assertIn("unconfirmed", result.rows[0].left)

    def test_scripture_and_contents_still_use_the_existing_rules(self) -> None:
        scripture = (
            "Sutta Piṭaka\n"
            "14\n"
            "[1. Brahmajāla\n"
            "having such and such a lifespan, they arose in this realm.\n"
            "The third ground\n"
            "[33]\n"
            "3. Furthermore, the ascetics hold that view.\n"
        )
        scripture_result = render_classified_page(pdf_page=88, category=CANONICAL, english=scripture)
        self.assertEqual(scripture_result.legacy_blocks, layout_blocks(scripture))
        self.assertEqual(scripture_result.legacy_blocks[3].kind, "paragraph")
        contents = "About impossible things\n43\nSimile of the net\n45\nThe story\n48\nVirtue\n65\n"
        contents_result = render_classified_page(
            pdf_page=67,
            category=TOC,
            strategy=CONTENTS,
            confirmed=True,
            english=contents,
        )
        self.assertEqual(contents_result.legacy_blocks, layout_blocks(contents))
        self.assertIn("contents_row", [block.kind for block in contents_result.legacy_blocks])

    def test_a_partial_abbreviation_page_stays_incomplete(self) -> None:
        package = _package(
            ABBREVIATIONS,
            (
                _entry(ABBREVIATION_HAS_DESCRIPTION, "a1", "วิ.", (("d1", "วินัยปิฎก"),)),
                _entry(ABBREVIATION_HAS_DESCRIPTION, "a2", "สุต.", (("d2", "สุตตันตปิฎก"),)),
            ),
        )
        reply = "\n".join(
            (
                "ABBREVIATION ENTRIES",
                "thai: วิ.",
                "english: วิ.",
                "description thai: วินัยปิฎก",
                "description english: Vinaya Piṭaka",
                "thai: สุต.",
                "english: สุต.",
                "description thai: สุตตันตปิฎก",
                "description english: ",
                "UNRESOLVED LINES",
            )
        )
        result = render_classified_page(
            pdf_page=60,
            category=INDEX_CATEGORY,
            strategy=ABBREVIATIONS,
            confirmed=True,
            package=package,
            english=reply,
        )
        self.assertEqual(result.status, "partial")
        self.assertFalse(result.translation_complete)
        self.assertEqual(result.rows[0].left, "Some English lines are missing.")
        drawn = [row.cells[0] for row in result.rows if row.flag == "table"]
        self.assertEqual(drawn, ["วิ.", "สุต."])
        self.assertTrue(any(cell.startswith("[untranslated]") for row in result.rows for cell in row.cells))

    def test_protected_artifacts_and_saved_drafts_are_not_written(self) -> None:
        targets = (
            PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
            PROJECT_ROOT / "data" / "output" / "english" / "drafts" / "page_0005.json",
            PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
        )
        for path in targets:
            before = path.read_bytes() if path.exists() else None
            with self.assertRaises(ValueError):
                render_classified_page(
                    pdf_page=5,
                    category=CANONICAL,
                    english="Preface\nThis sentence is only a fixture.\n",
                    destination=path,
                )
            if before is None:
                self.assertFalse(path.exists())
            else:
                self.assertEqual(path.read_bytes(), before)


class OrderTests(unittest.TestCase):
    def test_a_repeated_page_number_is_rejected(self) -> None:
        first = render_classified_page(pdf_page=2, category=BLANK, strategy=BLANK_STRATEGY)
        second = render_classified_page(pdf_page=2, category=BLANK, strategy=BLANK_STRATEGY)
        with self.assertRaises(ValueError):
            order_page_renders([first, second])


if __name__ == "__main__":
    unittest.main()

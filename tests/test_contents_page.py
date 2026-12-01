"""Tests for the page 67 contents package and prompt.

The package is built from the existing layout, relationships, and strategy
review. No model is called and no translation file is written.
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from contents_package import ContentsPackage, build_contents_package  # noqa: E402
from contents_glossary import DEFAULT_CONTENTS_GLOSSARY  # noqa: E402
from contents_prompt import (  # noqa: E402
    ENTRIES_HEADING,
    GLOSSARY_HEADING,
    UNRESOLVED_HEADING,
    ContentsPrompt,
    build_contents_prompt,
)
from page_context import load_context_sources  # noqa: E402
from page_layout import build_page_layout  # noqa: E402
from page_relationships import (  # noqa: E402
    CONTENTS,
    CONTENTS_TITLE_HAS_PAGE_NUMBER,
    HIGH,
    INDEX as INDEX_PATTERN,
    MATCHED,
    UNRESOLVED,
    LayoutRelationship,
    SourceLineRecord,
    analyze_page_relationships,
)
from page_strategy import (  # noqa: E402
    FRONT_MATTER_STRATEGY,
    StrategyReview,
    select_page_strategy,
)
from translation_package import REVIEW_REQUIRED, TranslationPackage  # noqa: E402


PAGE = 67
PROTECTED_PATHS = (
    PROJECT_ROOT / "data" / "output" / "request_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_text_files" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
    PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
)
UNRESOLVED_TITLES = (
    "[๖๓]",
    "๒. สามัญญผลสูตร",
    "ลัทธิของครูปูรณะ กัสสปะ",
    "ลัทธิของครูมักขลิ โคศาล",
    "ลัทธิของครูอชิตะ เกสกัมพล",
    "ลัทธิของครูปกุธะ กัจจายนะ",
    "ลัทธิของครูนิครนถ์ นาฏบุตร",
    "ลัทธิของครูสัญชัย เวลัฏฐบุตร",
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _review(lines, relationships, unresolved_ids, *, strategy=CONTENTS, confirmed=True, pdf_page=9):
    return StrategyReview(
        strategy=strategy,
        status=REVIEW_REQUIRED,
        confirmed=confirmed,
        classification={"pdf_page": pdf_page, "category": "synthetic"},
        source_lines=tuple(lines),
        relationships=tuple(relationships),
        unresolved_line_ids=tuple(unresolved_ids),
        notes=(),
    )


def _link(title_id: str, number_id: str) -> LayoutRelationship:
    return LayoutRelationship(
        CONTENTS_TITLE_HAS_PAGE_NUMBER,
        title_id,
        (number_id,),
        ("same_row", "text_pattern"),
        HIGH,
    )


class ContentsPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        classification_path = PROJECT_ROOT / "data" / "output" / "page_classification.json"
        if not extracted.is_file() or not classification_path.is_file():
            raise unittest.SkipTest("Extracted pages or classification are not available")
        cls.protected = {path: _sha256(path) for path in PROTECTED_PATHS}
        sources = load_context_sources()
        layout = build_page_layout(PAGE)
        relationships = analyze_page_relationships(layout)
        classification = sources.classification_by_page[PAGE]
        text = sources.extracted_by_page[PAGE]
        cls.review = select_page_strategy(PAGE, text, None, classification, relationships)
        cls.package = build_contents_package(cls.review)
        cls.prompt = build_contents_prompt(cls.package)

    @classmethod
    def tearDownClass(cls) -> None:
        if not hasattr(cls, "protected"):
            return
        for path, digest in cls.protected.items():
            if _sha256(path) != digest:
                raise AssertionError(f"{path} changed during contents tests")

    def test_page_67_entries_keep_the_thai_title_and_destination_number(self) -> None:
        package = self.package
        review = self.review
        self.assertIsInstance(package, ContentsPackage)
        self.assertNotIsInstance(package, TranslationPackage)
        self.assertEqual(package.status, REVIEW_REQUIRED)
        self.assertFalse(package.certifies_semantic_accuracy)
        self.assertEqual(package.source_line_ids, tuple(line.line_id for line in review.source_lines))
        self.assertEqual(len(package.entries), len(review.relationships))
        by_id = {line.line_id: line for line in review.source_lines}
        for entry, relationship in zip(package.entries, review.relationships):
            self.assertEqual(entry.title_line_id, relationship.source_line_id)
            self.assertEqual(entry.number_line_id, relationship.related_line_ids[0])
            self.assertEqual(entry.title_text, by_id[entry.title_line_id].text)
            self.assertEqual(entry.number_text, by_id[entry.number_line_id].text)
            self.assertEqual(entry.evidence, relationship.evidence)
        paired = _entry(package, "ว่าด้วยสิ่งที่เป็นไปไม่ได้")
        self.assertEqual(paired.number_text.strip(), "๔๓")

    def test_unresolved_lines_stay_visible_and_unpaired(self) -> None:
        package = self.package
        unresolved = {line.text.strip() for line in package.unresolved_lines}
        self.assertTrue(all(title in unresolved for title in UNRESOLVED_TITLES))
        entry_ids = {
            line_id
            for entry in package.entries
            for line_id in (entry.title_line_id, entry.number_line_id)
        }
        self.assertEqual(len(package.source_line_ids), len(package.entries) * 2 + len(package.unresolved_lines))
        for line in package.unresolved_lines:
            self.assertNotIn(line.line_id, entry_ids)
            self.assertEqual(line.text, _source_text(self.review, line.line_id))
        section_title = "ลัทธิของครูปูรณะ กัสสปะ"
        self.assertNotIn(section_title, {entry.title_text.strip() for entry in package.entries})
        gloss = _entry(package, "อกิริยวาทะ = ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ")
        self.assertEqual(gloss.number_text.strip(), "๕๓")

    def test_prompt_quotes_the_source_and_adds_no_translation(self) -> None:
        prompt = self.prompt
        self.assertIsInstance(prompt, ContentsPrompt)
        source, output = prompt.user_prompt.split("\nOUTPUT\n", 1)
        entries, unresolved = source.split(f"\n{UNRESOLVED_HEADING}\n", 1)
        paired = _entry(self.package, "ว่าด้วยสิ่งที่เป็นไปไม่ได้")
        self.assertIn(f"thai: {paired.title_text}\ndestination page number: {paired.number_text}", entries)
        for title in UNRESOLVED_TITLES:
            line = _unresolved(self.package, title)
            self.assertIn(f"thai: {line.text}", unresolved)
            self.assertNotIn(line.text, entries)
        self.assertNotIn("ว่าด้วยสิ่งที่เป็นไปไม่ได้", prompt.system_prompt)
        self.assertIn("Copying a thai title into the english line is not a translation.", prompt.system_prompt)
        self.assertIn("write a Thai numeral as a Western digit", prompt.system_prompt)
        self.assertIn("An English ordinal such as first or fourth is also acceptable when the Thai phrase is ordinal.", prompt.system_prompt)
        self.assertIn("A number inside a title is not that entry's destination number.", prompt.system_prompt)
        self.assertIn("Do not convert those destination digits to other numerals.", prompt.system_prompt)
        self.assertNotIn("Keep every Thai digit in a title, a name, and an unresolved line.", prompt.system_prompt)
        self.assertNotIn("Do not write a Thai digit as a Western digit", prompt.system_prompt)
        self.assertIn("translate the words after the equals sign in their own order.", prompt.system_prompt)
        self.assertIn("Do not replace that gloss with a different summary.", prompt.system_prompt)
        self.assertIn("The thai field copies its source line exactly, including Thai digits.", prompt.system_prompt)
        self.assertIn("An unresolved bracketed folio stays unresolved.", prompt.system_prompt)
        self.assertIn("Copy a bracketed destination exactly when the source lists that bracketed number as the destination.", prompt.system_prompt)
        self.assertNotIn("A bracketed folio is not a destination number.", prompt.system_prompt)
        self.assertNotIn("in its own words", prompt.system_prompt)
        self.assertNotIn("in its own words", prompt.user_prompt)
        self.assertNotIn("Copying the thai line into the english line is not a translation.", prompt.system_prompt)
        self.assertNotIn("\nenglish:", source)
        self.assertIn("Using it does not certify the meaning of the whole line.", prompt.user_prompt)
        self.assertIn("translate the words after the equals sign in their own order.", output.lower())
        self.assertIn("english: Example 2", output)
        self.assertIn("thai: ตัวอย่าง ๒", output)
        self.assertIn("destination page number: ๑", output)
        self.assertIn("english: [4]", output)
        self.assertIn("thai: [๔]", output)
        self.assertNotIn("english: Example ๒", output)
        self.assertNotIn("english: Example no.", output)
        self.assertIn("Use a glossary rendering when one is listed.", output)
        self.assertNotIn("Root Cause", output)
        self.assertNotIn("action produces no result", prompt.user_prompt.lower())
        self.assertNotIn("ว่าด้วยสิ่งที่เป็นไปไม่ได้", output)
        self.assertNotIn("Bilara", prompt.system_prompt)
        self.assertNotIn("footnote", prompt.system_prompt)
        package_text = "\n".join(
            [entry.title_text for entry in self.package.entries]
            + [line.text for line in self.package.unresolved_lines]
        )
        for thai, english in DEFAULT_CONTENTS_GLOSSARY:
            rendered = f"{thai} = {english}"
            if thai in package_text:
                self.assertIn(rendered, prompt.user_prompt)
            else:
                self.assertNotIn(rendered, prompt.user_prompt)
        glossary_terms = {thai for thai, _english in DEFAULT_CONTENTS_GLOSSARY}
        self.assertIn(("มูลเหตุที่", "ground"), DEFAULT_CONTENTS_GLOSSARY)
        self.assertIn(("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ", "the doctrine of inaction"), DEFAULT_CONTENTS_GLOSSARY)
        self.assertNotIn("อกิริยวาทะ", glossary_terms)
        self.assertIn("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ = the doctrine of inaction", prompt.user_prompt)

    def test_the_same_review_produces_the_same_package_and_prompt(self) -> None:
        again = build_contents_package(self.review)
        self.assertEqual(again, self.package)
        self.assertEqual(again.as_dict(), self.package.as_dict())
        self.assertEqual(build_contents_prompt(again), self.prompt)

    def test_sutta_builders_are_not_called_and_no_output_is_written(self) -> None:
        def forbidden(*args: object, **kwargs: object) -> None:
            raise AssertionError("the sutta path was called")

        with patch("translation_package.analyze_structure", forbidden), patch(
            "translation_package.assemble_translation_package",
            forbidden,
        ), patch("lean_prompt.build_lean_prompt", forbidden):
            package = build_contents_package(self.review)
            prompt = build_contents_prompt(package)
        self.assertEqual(package, self.package)
        self.assertEqual(prompt, self.prompt)
        for path, digest in self.protected.items():
            self.assertIsNotNone(digest)
            self.assertEqual(_sha256(path), digest)

    def test_contents_modules_do_not_select_a_pdf_page_or_call_a_model(self) -> None:
        for name in ("contents_package.py", "contents_prompt.py", "contents_glossary.py"):
            source = (SRC_DIR / name).read_text(encoding="utf-8")
            self.assertNotRegex(source, r"\b67\b")
            self.assertNotIn("analyze_structure", source)
            self.assertNotIn("build_lean_prompt", source)
            self.assertNotIn("gemini", source.lower())
            self.assertNotIn("ollama", source.lower())


class ContentsRuleTests(unittest.TestCase):
    def test_a_synthetic_page_number_uses_the_same_contents_rules(self) -> None:
        lines = (
            SourceLineRecord("l0", "ชื่อเรื่อง", MATCHED),
            SourceLineRecord("l1", "๑๒", MATCHED),
            SourceLineRecord("l2", "คำที่ไม่มีเลข", UNRESOLVED),
        )
        link = _link("l0", "l1")
        early = build_contents_package(_review(lines, (link,), ("l2",), pdf_page=9))
        later = build_contents_package(_review(lines, (link,), ("l2",), pdf_page=PAGE))
        self.assertEqual(early, later)
        self.assertEqual(early.entries[0].title_text, "ชื่อเรื่อง")
        self.assertEqual(early.entries[0].number_text, "๑๒")
        self.assertEqual(early.unresolved_lines[0].text, "คำที่ไม่มีเลข")
        self.assertEqual(early.source_line_ids, ("l0", "l1", "l2"))
        prompt = build_contents_prompt(early)
        self.assertIn("thai: ชื่อเรื่อง\ndestination page number: ๑๒", prompt.user_prompt)
        self.assertIn("คำที่ไม่มีเลข", prompt.user_prompt.split(UNRESOLVED_HEADING, 1)[1])
        self.assertNotIn(GLOSSARY_HEADING, prompt.user_prompt)
        custom = build_contents_prompt(early, glossary=(("ชื่อเรื่อง", "a heading"),))
        self.assertIn("ชื่อเรื่อง = a heading", custom.user_prompt)
        self.assertNotIn("วัฏฏะ", custom.user_prompt)
        self.assertNotIn(GLOSSARY_HEADING, build_contents_prompt(early, glossary=()).user_prompt)
        with self.assertRaises(TypeError):
            build_contents_prompt(early, glossary=(("ชื่อเรื่อง",),))  # type: ignore[arg-type]

    def test_an_unseen_contents_page_uses_the_shared_terminology(self) -> None:
        lines = (
            SourceLineRecord("l0", "ปฐมฌาน", MATCHED),
            SourceLineRecord("l1", "๗๕", MATCHED),
            SourceLineRecord("l2", "มหาศีล", MATCHED),
            SourceLineRecord("l3", "๖๙", MATCHED),
            SourceLineRecord("l4", "อริยมรรคมีองค์ ๘", MATCHED),
            SourceLineRecord("l5", "๑๕๖", MATCHED),
            SourceLineRecord("l6", "อกิริยวาทะ = ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ", MATCHED),
            SourceLineRecord("l7", "๕๓", MATCHED),
            SourceLineRecord("l8", "มูลเหตุที่ ๑", MATCHED),
            SourceLineRecord("l9", "๒๒", MATCHED),
        )
        links = (
            _link("l0", "l1"),
            _link("l2", "l3"),
            _link("l4", "l5"),
            _link("l6", "l7"),
            _link("l8", "l9"),
        )
        package = build_contents_package(_review(lines, links, (), pdf_page=4))
        prompt = build_contents_prompt(package)
        self.assertIn("ปฐมฌาน = the first jhāna", prompt.user_prompt)
        self.assertIn("มหาศีล = the great section on virtue", prompt.user_prompt)
        self.assertIn("อริยมรรคมีองค์ ๘ = the noble eightfold path", prompt.user_prompt)
        self.assertIn("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ = the doctrine of inaction", prompt.user_prompt)
        self.assertIn("มูลเหตุที่ = ground", prompt.user_prompt)
        self.assertNotIn("ฌาน = jhāna", prompt.user_prompt)
        self.assertNotIn("อกิริยวาทะ = the doctrine of inaction", prompt.user_prompt)
        self.assertNotIn("มูลเหตุ = ground", prompt.user_prompt)
        self.assertIn("Keep that numeral in the same place", prompt.system_prompt)
        from contents_gemini_experiment import _converted_number

        self.assertEqual(_converted_number("๘", "the noble eightfold path"), "eight")
        self.assertEqual(_converted_number("๘", "The Noble Eightfold Path"), "eight")
        self.assertIsNone(_converted_number("๘", "eighteen"))
        self.assertIsNone(_converted_number("๔", "fourteen"))

    def test_other_strategies_and_dropped_lines_are_refused(self) -> None:
        lines = (
            SourceLineRecord("l0", "ชื่อเรื่อง", MATCHED),
            SourceLineRecord("l1", "๑๒", MATCHED),
        )
        link = _link("l0", "l1")
        unconfirmed = _review(lines, (), ("l0", "l1"), confirmed=False)
        front_matter = _review(lines, (), ("l0", "l1"), strategy=FRONT_MATTER_STRATEGY, confirmed=False)
        index = _review(lines, (link,), (), strategy=INDEX_PATTERN, confirmed=True)
        for review in (unconfirmed, front_matter, index):
            with self.assertRaises(ValueError):
                build_contents_package(review)

        hidden = (
            SourceLineRecord("l0", "ชื่อเรื่อง", MATCHED),
            SourceLineRecord("l1", "๑๒", MATCHED),
            SourceLineRecord("l2", "ส่วนเกิน", MATCHED),
        )
        with self.assertRaises(ValueError):
            build_contents_package(_review(hidden, (_link("l0", "l1"),), ()))
        with self.assertRaises(TypeError):
            build_contents_prompt(TranslationPackage(
                pdf_page=9,
                status=REVIEW_REQUIRED,
                source_thai="ชื่อเรื่อง",
                structure=None,
                supporting_references=(),
                reference_support="none",
                mapping_status="unknown",
                separated_context=None,
                conditions=(),
            ))


class ContentsPage65Tests(unittest.TestCase):
    """PDF page 65 is a second contents page, read from the extracted layout.

    Bracketed strings on this page are destination numbers when the layout
    pairs them with a title. Section headings without a partner stay unresolved.
    """

    @classmethod
    def setUpClass(cls) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        classification_path = PROJECT_ROOT / "data" / "output" / "page_classification.json"
        if not extracted.is_file() or not classification_path.is_file():
            raise unittest.SkipTest("Extracted pages or classification are not available")
        cls.protected = {path: _sha256(path) for path in PROTECTED_PATHS}
        sources = load_context_sources()
        layout = build_page_layout(65)
        relationships = analyze_page_relationships(layout)
        classification = sources.classification_by_page[65]
        text = sources.extracted_by_page[65]
        cls.review = select_page_strategy(65, text, None, classification, relationships)
        cls.package = build_contents_package(cls.review)
        cls.prompt = build_contents_prompt(cls.package)

    @classmethod
    def tearDownClass(cls) -> None:
        if not hasattr(cls, "protected"):
            return
        for path, digest in cls.protected.items():
            if _sha256(path) != digest:
                raise AssertionError(f"{path} changed during page 65 contents tests")

    def test_page_65_keeps_every_source_line_and_stays_unapproved(self) -> None:
        package = self.package
        review = self.review
        self.assertEqual(package.status, REVIEW_REQUIRED)
        self.assertFalse(package.certifies_semantic_accuracy)
        self.assertEqual(len(package.entries), 22)
        self.assertEqual(len(package.unresolved_lines), 2)
        self.assertEqual(package.source_line_ids, tuple(line.line_id for line in review.source_lines))
        self.assertEqual(len(package.source_line_ids), len(package.entries) * 2 + len(package.unresolved_lines))
        by_id = {line.line_id: line for line in review.source_lines}
        for entry, relationship in zip(package.entries, review.relationships):
            self.assertEqual(entry.title_line_id, relationship.source_line_id)
            self.assertEqual(entry.number_line_id, relationship.related_line_ids[0])
            self.assertEqual(entry.title_text, by_id[entry.title_line_id].text)
            self.assertEqual(entry.number_text, by_id[entry.number_line_id].text)
            self.assertEqual(entry.evidence, relationship.evidence)

    def test_bracketed_destinations_stay_destinations_and_headings_stay_unresolved(self) -> None:
        # [๑], [๗], and [๕๕] are paired with titles by the layout. They are not unresolved folios.
        self.assertEqual(_entry(self.package, "คำปรารภ").number_text.strip(), "[๑]")
        self.assertEqual(_entry(self.package, "บทนำ").number_text.strip(), "[๗]")
        self.assertEqual(_entry(self.package, "อักษรย่อชื่อคัมภีร์").number_text.strip(), "[๕๕]")
        unresolved = {line.text.strip() for line in self.package.unresolved_lines}
        self.assertEqual(unresolved, {"สารบัญ", "๑. พรหมชาลสูตร"})
        self.assertNotIn("๑. พรหมชาลสูตร", {entry.title_text.strip() for entry in self.package.entries})

    def test_shared_destinations_and_numbers_inside_titles_stay_distinct(self) -> None:
        # Four different titles legitimately use destination ๑๑. The digits inside a title are not that destination.
        elevens = [entry for entry in self.package.entries if entry.number_text.strip() == "๑๑"]
        self.assertEqual(
            [entry.title_text.strip() for entry in elevens],
            ["ทิฏฐิ ๖๒", "ปุพพันตกัปปิกวาทะ ๑๘", "สัสสตวาทะ ๔", "มูลเหตุที่ ๑"],
        )
        views = _entry(self.package, "ทิฏฐิ ๖๒")
        self.assertIn("๖๒", views.title_text)
        self.assertNotEqual(views.number_text.strip(), "๖๒")
        causes = [entry for entry in self.package.entries if entry.title_text.strip() == "มูลเหตุที่ ๑"]
        self.assertEqual([entry.number_text.strip() for entry in causes], ["๑๑", "๑๘"])

    def test_entry_order_follows_the_layout_relationships(self) -> None:
        titles = [entry.title_text.strip() for entry in self.package.entries]
        self.assertEqual(titles[0], "คำปรารภ")
        self.assertEqual(titles[-1], "สรุปเอกัจจสัสสตวาทะ")
        self.assertLess(titles.index("จูฬศีล"), titles.index("มัชฌิมศีล"))
        self.assertLess(titles.index("มัชฌิมศีล"), titles.index("มหาศีล"))

    def test_prompt_quotes_page_65_without_turning_bracketed_numbers_into_unresolved_lines(self) -> None:
        source, _output = self.prompt.user_prompt.split("\nOUTPUT\n", 1)
        entries, unresolved = source.split(f"\n{UNRESOLVED_HEADING}\n", 1)
        preface = _entry(self.package, "คำปรารภ")
        views = _entry(self.package, "ทิฏฐิ ๖๒")
        self.assertIn(f"thai: {preface.title_text}\ndestination page number: {preface.number_text}", entries)
        self.assertIn(f"thai: {views.title_text}\ndestination page number: {views.number_text}", entries)
        self.assertIn("thai: สารบัญ", unresolved)
        self.assertIn("thai: ๑. พรหมชาลสูตร", unresolved)
        self.assertNotIn("destination page number: [๑]", unresolved)
        self.assertIn("จูฬศีล = the shorter section on virtue", self.prompt.user_prompt)
        self.assertIn("มัชฌิมศีล = the intermediate section on virtue", self.prompt.user_prompt)


def _entry(package: ContentsPackage, title: str):
    found = [entry for entry in package.entries if entry.title_text.strip() == title]
    if len(found) != 1:
        raise AssertionError(f"Expected one entry {title!r}, found {len(found)}")
    return found[0]


def _unresolved(package: ContentsPackage, text: str):
    found = [line for line in package.unresolved_lines if line.text.strip() == text]
    if len(found) != 1:
        raise AssertionError(f"Expected one unresolved line {text!r}, found {len(found)}")
    return found[0]


def _source_text(review: StrategyReview, line_id: str) -> str:
    found = [line for line in review.source_lines if line.line_id == line_id]
    if len(found) != 1:
        raise AssertionError(f"Expected one source line {line_id}, found {len(found)}")
    return found[0].text


if __name__ == "__main__":
    unittest.main()

"""Tests for the strategy gate in front of sutta package assembly.

The gate is called directly. Existing package, prompt, and experiment
entry points are not wired to it here.
"""

from __future__ import annotations

import copy
import hashlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_classifier import BLANK, CANONICAL, FRONT_MATTER, INDEX, TOC  # noqa: E402
from page_context import build_page_context, load_context_sources  # noqa: E402
from page_layout import build_page_layout  # noqa: E402
from page_relationships import (  # noqa: E402
    ABBREVIATIONS,
    COMMITTEE,
    CONTENTS,
    HIGH,
    INDEX as INDEX_PATTERN,
    CONTENTS_TITLE_HAS_PAGE_NUMBER,
    UNRECOGNIZED,
    UNRESOLVED,
    LayoutRelationship,
    PageRelationships,
    SourceLineRecord,
    analyze_page_relationships,
)
from page_strategy import (  # noqa: E402
    BLANK_STRATEGY,
    FRONT_MATTER_STRATEGY,
    StrategyReview,
    select_page_strategy,
)
from page_structure import analyze_structure  # noqa: E402
from translation_package import (  # noqa: E402
    NONE,
    READY,
    REVIEW_REQUIRED,
    UNKNOWN,
    TranslationPackage,
    assemble_translation_package,
)


CANONICAL_PAGES = (75, 76, 77, 78, 79, 80)
NON_SUTTA_PAGES = (2, 5, 59, 65, 67, 73, 323, 387, 389, 391, 404)
PROTECTED_PATHS = (
    PROJECT_ROOT / "data" / "output" / "request_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_text_files" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
    PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
)
EXPECTED_STRATEGY = {
    2: BLANK_STRATEGY,
    5: FRONT_MATTER_STRATEGY,
    59: ABBREVIATIONS,
    65: CONTENTS,
    67: CONTENTS,
    73: CONTENTS,
    323: INDEX_PATTERN,
    387: INDEX_PATTERN,
    389: INDEX_PATTERN,
    391: COMMITTEE,
    404: COMMITTEE,
}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _package(
    pdf_page: int,
    source_thai: str,
    status: str = READY,
) -> TranslationPackage:
    return TranslationPackage(
        pdf_page=pdf_page,
        status=status,
        source_thai=source_thai,
        structure=None,
        supporting_references=(),
        reference_support=NONE,
        mapping_status=UNKNOWN,
        separated_context=None,
        conditions=(),
    )


def _line(text: str, line_id: str, status: str = UNRESOLVED) -> SourceLineRecord:
    return SourceLineRecord(line_id, text, status)


def _link(source_id: str, related_id: str) -> LayoutRelationship:
    return LayoutRelationship(
        CONTENTS_TITLE_HAS_PAGE_NUMBER,
        source_id,
        (related_id,),
        ("same_row", "text_pattern"),
        HIGH,
    )


class PageStrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        classification = PROJECT_ROOT / "data" / "output" / "page_classification.json"
        if not extracted.is_file() or not classification.is_file():
            raise unittest.SkipTest("Extracted pages or classification are not available")
        cls.protected = {path: _sha256(path) for path in PROTECTED_PATHS}
        cls.sources = load_context_sources()
        cls.pages = {}
        for pdf_page in CANONICAL_PAGES + NON_SUTTA_PAGES:
            layout = build_page_layout(pdf_page)
            cls.pages[pdf_page] = {
                "classification": cls.sources.classification_by_page[pdf_page],
                "relationships": analyze_page_relationships(layout),
                "text": cls.sources.extracted_by_page[pdf_page],
            }
        cls.contexts = {}
        cls.direct = {}
        cls.canonical = {}
        for pdf_page in CANONICAL_PAGES:
            context = build_page_context(pdf_page, sources=cls.sources)
            page = cls.pages[pdf_page]
            cls.contexts[pdf_page] = context
            cls.direct[pdf_page] = assemble_translation_package(pdf_page, page["text"], context)
            cls.canonical[pdf_page] = select_page_strategy(
                pdf_page,
                page["text"],
                context,
                page["classification"],
                page["relationships"],
            )
        cls.reviews = {}
        for pdf_page in NON_SUTTA_PAGES:
            page = cls.pages[pdf_page]
            cls.reviews[pdf_page] = select_page_strategy(
                pdf_page,
                page["text"],
                None,
                page["classification"],
                page["relationships"],
            )

    @classmethod
    def tearDownClass(cls) -> None:
        if not hasattr(cls, "protected"):
            return
        for path, digest in cls.protected.items():
            if _sha256(path) != digest:
                raise AssertionError(f"{path} changed during strategy tests")

    def test_canonical_pages_match_a_direct_package_call(self) -> None:
        for pdf_page in CANONICAL_PAGES:
            with self.subTest(pdf_page=pdf_page):
                gated = self.canonical[pdf_page]
                direct = self.direct[pdf_page]
                self.assertIsInstance(gated, TranslationPackage)
                self.assertNotIsInstance(gated, StrategyReview)
                self.assertEqual(gated.source_thai, direct.source_thai)
                self.assertEqual(gated.structure, direct.structure)
                self.assertEqual(gated.supporting_references, direct.supporting_references)
                self.assertEqual(gated.mapping_status, direct.mapping_status)
                self.assertEqual(gated.reference_support, direct.reference_support)
                self.assertEqual(gated.conditions, direct.conditions)
                self.assertEqual(gated.status, direct.status)
                self.assertEqual(gated.separated_context, direct.separated_context)
                self.assertEqual(gated.pdf_page, direct.pdf_page)
                self.assertEqual(gated, direct)
                self.assertIn(gated.status, {READY, REVIEW_REQUIRED})
                self.assertEqual(
                    self.pages[pdf_page]["classification"]["category"],
                    CANONICAL,
                )

    def test_page_75_keeps_the_existing_title_numbering(self) -> None:
        package = self.canonical[75]
        title = [
            element
            for element in package.structure.elements
            if element.text.startswith("๑. พรหมชาลสูตร")
        ]
        self.assertEqual([element.kind for element in title], ["numbered_item"])
        self.assertEqual(package, self.direct[75])

    def test_canonical_classification_selects_the_sutta_path_without_relationships(self) -> None:
        for pdf_page in CANONICAL_PAGES:
            with self.subTest(pdf_page=pdf_page):
                self.assertEqual(self.pages[pdf_page]["relationships"].pattern, UNRECOGNIZED)
                self.assertEqual(self.pages[pdf_page]["relationships"].relationships, ())
                self.assertIsInstance(self.canonical[pdf_page], TranslationPackage)

    def test_canonical_structure_detection_runs_once_inside_the_package_builder(self) -> None:
        for pdf_page in CANONICAL_PAGES:
            with self.subTest(pdf_page=pdf_page):
                page = self.pages[pdf_page]
                with patch("translation_package.analyze_structure", wraps=analyze_structure) as seen:
                    gated = select_page_strategy(
                        pdf_page,
                        page["text"],
                        self.contexts[pdf_page],
                        page["classification"],
                        page["relationships"],
                    )
                self.assertEqual(seen.call_count, 1)
                self.assertEqual(gated, self.direct[pdf_page])

    def test_non_sutta_pages_stay_out_of_the_sutta_package(self) -> None:
        for pdf_page, strategy in EXPECTED_STRATEGY.items():
            with self.subTest(pdf_page=pdf_page):
                review = self.reviews[pdf_page]
                relationships = self.pages[pdf_page]["relationships"]
                self._assert_review(
                    review,
                    relationships,
                    strategy,
                    self.pages[pdf_page]["classification"]["category"],
                )

    def test_non_sutta_representative_links_and_unresolved_lines(self) -> None:
        contents = self.reviews[65]
        self.assertEqual(_related(contents, "คำปรารภ"), ("[๑]",))
        self.assertIn(_line_id(contents, "สารบัญ"), contents.unresolved_line_ids)
        self.assertIn(_line_id(contents, "๑. พรหมชาลสูตร"), contents.unresolved_line_ids)

        later = self.reviews[67]
        self.assertIn(_line_id(later, "[๖๓]"), later.unresolved_line_ids)
        self.assertIn(_line_id(later, "ลัทธิของครูปูรณะ กัสสปะ"), later.unresolved_line_ids)
        self.assertFalse(_is_linked(later, "ลัทธิของครูปูรณะ กัสสปะ"))
        self.assertTrue(_is_linked(later, "๔๓"))

        reordered = self.reviews[73]
        self.assertEqual(_related(reordered, "ดรรชนี"), ("๒๔๙",))
        self.assertIn(_line_id(reordered, "[๖๙]"), reordered.unresolved_line_ids)

        abbreviations = self.reviews[59]
        self.assertEqual(_related(abbreviations, "วิ.มหา."), ("วินยปิฏก", "มหาวิภงฺคปาลิ"))
        self.assertIn(_line_id(abbreviations, "อักษรย่อชื่อคัมภีร์"), abbreviations.unresolved_line_ids)

        index = self.reviews[323]
        self.assertEqual(_related(index, "กบิลพัสดุ์, กรุง"), ("๒๖๕/๙๑,๒๖๖/๙๒",))
        wrapped = "๔๗๘/๒๑๐-๒๑๑,๕๕๖/๒๔๔-๒๔๕"
        self.assertNotIn(_line_id(index, wrapped), index.unresolved_line_ids)
        self.assertTrue(_is_linked(index, wrapped))
        self.assertIn(wrapped, _related(index, "กรรม"))

        dhamma = self.reviews[387]
        self.assertTrue(
            any(
                _text(dhamma, item.source_line_id).strip() == "คติ ๒"
                and "๒๕๘/๘๙-๙๐" in _related_of(dhamma, item.source_line_id)
                for item in dhamma.relationships
            )
        )

        committee = self.reviews[391]
        self.assertEqual(
            _related(committee, "สมเด็จพระพุทธชินวงศ์"),
            ("ป.ธ.๗,พธ.ด.กิตติมศักดิ์", "ประธานกรรมการ", "๑.", "(สุวรรณ สุวณฺณโชโต)"),
        )
        self.assertNotIn(_line_id(committee, "(สุวรรณ สุวณฺณโชโต)"), committee.unresolved_line_ids)

        credits = self.reviews[404]
        self.assertNotIn(_line_id(credits, "ทองบุญ"), credits.unresolved_line_ids)
        self.assertIn("ทองบุญ", _related(credits, "๒. นายอดิศักดิ์"))
        self.assertNotIn(_line_id(credits, "ศรีสำแดง"), credits.unresolved_line_ids)
        self.assertIn("ศรีสำแดง", _related(credits, "นายสนิท"))

        preface = self.reviews[5]
        self.assertEqual(preface.strategy, FRONT_MATTER_STRATEGY)
        self.assertFalse(preface.confirmed)
        self.assertEqual(preface.relationships, ())
        self.assertTrue(all(line.status == UNRESOLVED for line in preface.source_lines))

    def test_non_sutta_builder_and_structure_detector_are_not_called(self) -> None:
        def forbidden(*args: object, **kwargs: object) -> None:
            raise AssertionError("the sutta package path was called")

        for pdf_page in NON_SUTTA_PAGES:
            with self.subTest(pdf_page=pdf_page):
                page = self.pages[pdf_page]
                with patch("page_strategy.assemble_translation_package", forbidden), patch(
                    "translation_package.analyze_structure",
                    forbidden,
                ):
                    review = select_page_strategy(
                        pdf_page,
                        page["text"],
                        {"alignment": {"classification": {"category": CANONICAL}}},
                        page["classification"],
                        page["relationships"],
                    )
                self.assertIsInstance(review, StrategyReview)
                self.assertEqual(review, self.reviews[pdf_page])

    def test_unconfirmed_contents_stays_out_of_the_sutta_detector(self) -> None:
        lines = (
            _line("สารบัญ", "l0"),
            _line("ชื่อเรื่อง", "l1"),
            _line("คำอธิบาย", "l2"),
        )
        stray = _link("l1", "l2")
        relationships = PageRelationships(UNRECOGNIZED, lines, (stray,))
        classification = {"pdf_page": 77, "category": TOC, "reason": "synthetic contents"}

        def forbidden(*args: object, **kwargs: object) -> None:
            raise AssertionError("the sutta package path was called")

        with patch("page_strategy.assemble_translation_package", forbidden), patch(
            "translation_package.analyze_structure",
            forbidden,
        ):
            review = select_page_strategy(9, "ชื่อเรื่อง", None, classification, relationships)
        self.assertIsInstance(review, StrategyReview)
        self.assertEqual(review.strategy, CONTENTS)
        self.assertFalse(review.confirmed)
        self.assertEqual(review.status, REVIEW_REQUIRED)
        self.assertEqual(review.relationships, ())
        self.assertEqual(tuple(line.line_id for line in review.source_lines), ("l0", "l1", "l2"))
        self.assertEqual(review.unresolved_line_ids, ("l0", "l1", "l2"))
        self.assertTrue(review.notes)
        self.assertEqual(review.classification["category"], TOC)

    def test_missing_and_conflicting_evidence_does_not_invent_a_strategy(self) -> None:
        empty = select_page_strategy(77, "synthetic", None, None, None)
        self.assertIsInstance(empty, StrategyReview)
        self.assertEqual(empty.strategy, UNRECOGNIZED)
        self.assertFalse(empty.confirmed)
        self.assertEqual(empty.source_lines, ())
        self.assertEqual(empty.relationships, ())
        self.assertTrue(any("Classification is missing" in note for note in empty.notes))
        self.assertTrue(any("Relationship evidence is missing" in note for note in empty.notes))

        unknown = select_page_strategy(
            9,
            "synthetic",
            None,
            {"category": "mystery page"},
            PageRelationships(UNRECOGNIZED, (_line("บรรทัด", "l0"),), ()),
        )
        self.assertEqual(unknown.strategy, UNRECOGNIZED)
        self.assertEqual(unknown.relationships, ())
        self.assertEqual(unknown.source_lines[0].text, "บรรทัด")
        self.assertTrue(any("mystery page" in note for note in unknown.notes))

        lines = (_line("คำย่อ", "l0"), _line("คำอธิบาย", "l1"))
        link = _link("l0", "l1")
        abbreviations = PageRelationships(ABBREVIATIONS, lines, (link,))
        classified_as_index = select_page_strategy(
            77,
            "synthetic",
            None,
            {"pdf_page": 59, "category": INDEX, "reason": "broad index label"},
            abbreviations,
        )
        self.assertEqual(classified_as_index.strategy, ABBREVIATIONS)
        self.assertTrue(classified_as_index.confirmed)
        self.assertEqual(classified_as_index.relationships, (link,))
        self.assertEqual(classified_as_index.notes, ())

        contents_label = select_page_strategy(
            65,
            "synthetic",
            None,
            {"category": TOC},
            PageRelationships(INDEX_PATTERN, lines, (link,)),
        )
        self.assertEqual(contents_label.strategy, INDEX_PATTERN)
        self.assertEqual(contents_label.relationships, (link,))
        self.assertEqual(contents_label.classification["category"], TOC)
        self.assertTrue(any(TOC in note and INDEX_PATTERN in note for note in contents_label.notes))

    def test_synthetic_page_numbers_do_not_select_the_strategy(self) -> None:
        relationships = PageRelationships(UNRECOGNIZED, (_line("คำนำ", "l0"),), ())
        front_matter = {"pdf_page": 5, "category": FRONT_MATTER, "reason": "synthetic"}
        first = select_page_strategy(9, "คำนำ", None, front_matter, relationships)
        second = select_page_strategy(77, "คำนำ", None, front_matter, relationships)
        self.assertIsInstance(first, StrategyReview)
        self.assertEqual(first.strategy, FRONT_MATTER_STRATEGY)
        self.assertEqual(first, second)

        canonical = {"pdf_page": 5, "category": CANONICAL, "reason": "synthetic"}
        seen: list[tuple] = []

        def fake_package(pdf_page, source_thai, context, **kwargs):
            seen.append((pdf_page, source_thai, context, kwargs))
            return _package(pdf_page, source_thai or "", REVIEW_REQUIRED)

        with patch("page_strategy.assemble_translation_package", fake_package):
            early = select_page_strategy(
                9,
                "พระสูตร",
                {"marker": "nine"},
                canonical,
                relationships,
                previous_thai="ก่อน",
                next_thai="ถัด",
                use_context_neighbors=False,
            )
            later = select_page_strategy(77, "อีกหน้า", None, canonical, relationships)
        self.assertIsInstance(early, TranslationPackage)
        self.assertEqual(early.pdf_page, 9)
        self.assertEqual(early.status, REVIEW_REQUIRED)
        self.assertEqual(
            seen[0],
            (
                9,
                "พระสูตร",
                {"marker": "nine"},
                {
                    "previous_thai": "ก่อน",
                    "next_thai": "ถัด",
                    "use_context_neighbors": False,
                },
            ),
        )
        self.assertEqual(later.pdf_page, 77)
        self.assertEqual(seen[1][0], 77)

        context = {"alignment": {"classification": {"category": CANONICAL}}}
        diverted = select_page_strategy(
            75,
            "คำปรารภ",
            context,
            {"pdf_page": 75, "category": FRONT_MATTER},
            relationships,
        )
        self.assertIsInstance(diverted, StrategyReview)
        self.assertEqual(diverted.strategy, FRONT_MATTER_STRATEGY)

    def test_the_same_inputs_produce_the_same_review_without_mutation(self) -> None:
        for pdf_page in (5, 65, 323, 391):
            with self.subTest(pdf_page=pdf_page):
                page = self.pages[pdf_page]
                classification = page["classification"]
                relationships = page["relationships"]
                before_classification = copy.deepcopy(classification)
                before_relationships = relationships.as_dict()
                before_text = page["text"]
                first = select_page_strategy(
                    pdf_page,
                    page["text"],
                    None,
                    classification,
                    relationships,
                )
                second = select_page_strategy(
                    pdf_page,
                    page["text"],
                    None,
                    classification,
                    relationships,
                )
                self.assertEqual(first, second)
                self.assertEqual(first.as_dict(), second.as_dict())
                self.assertEqual(classification, before_classification)
                self.assertEqual(relationships.as_dict(), before_relationships)
                self.assertEqual(page["text"], before_text)

    def test_protected_page_77_artifacts_are_unchanged(self) -> None:
        for path, digest in self.protected.items():
            with self.subTest(path=path.name):
                self.assertIsNotNone(digest)
                self.assertEqual(_sha256(path), digest)
        self.assertIsInstance(self.canonical[77], TranslationPackage)
        self.assertEqual(self.canonical[77], self.direct[77])

    def test_gate_source_does_not_detect_structure_or_choose_by_page_number(self) -> None:
        source = (SRC_DIR / "page_strategy.py").read_text(encoding="utf-8")
        self.assertNotIn("analyze_structure", source)
        self.assertNotRegex(source, r"\b(?:59|65|67|73|75|77|80|321|323|387|389|391|404)\b")

    def _assert_review(
        self,
        review: StrategyReview,
        relationships: PageRelationships,
        strategy: str,
        category: str,
    ) -> None:
        self.assertIsInstance(review, StrategyReview)
        self.assertNotIsInstance(review, TranslationPackage)
        self.assertEqual(review.strategy, strategy)
        self.assertEqual(review.status, REVIEW_REQUIRED)
        self.assertEqual(review.confirmed, strategy in {CONTENTS, ABBREVIATIONS, INDEX_PATTERN, COMMITTEE})
        self.assertEqual(
            [(line.line_id, line.text, line.status) for line in review.source_lines],
            [(line.line_id, line.text, line.status) for line in relationships.source_lines],
        )
        if review.confirmed:
            self.assertEqual(review.relationships, relationships.relationships)
        else:
            self.assertEqual(review.relationships, ())
        self.assertEqual(
            review.unresolved_line_ids,
            tuple(line.line_id for line in relationships.source_lines if line.status == UNRESOLVED),
        )
        payload = review.as_dict()
        self.assertNotIn("english", payload)
        self.assertNotIn("prompt", payload)
        self.assertNotIn("structure", payload)
        self.assertEqual(review.classification["category"], category)


def _by_text(review: StrategyReview, text: str) -> SourceLineRecord:
    found = [line for line in review.source_lines if line.text.strip() == text]
    if len(found) != 1:
        raise AssertionError(f"Expected one line {text!r}, found {len(found)}")
    return found[0]


def _line_id(review: StrategyReview, text: str) -> str:
    return _by_text(review, text).line_id


def _text(review: StrategyReview, line_id: str) -> str:
    found = [line for line in review.source_lines if line.line_id == line_id]
    if len(found) != 1:
        raise AssertionError(f"Expected one line {line_id}, found {len(found)}")
    return found[0].text


def _related_of(review: StrategyReview, line_id: str) -> tuple[str, ...]:
    return tuple(
        _text(review, related).strip()
        for item in review.relationships
        if item.source_line_id == line_id
        for related in item.related_line_ids
    )


def _related(review: StrategyReview, text: str) -> tuple[str, ...]:
    return _related_of(review, _line_id(review, text))


def _is_linked(review: StrategyReview, text: str) -> bool:
    line_id = _line_id(review, text)
    return any(
        line_id == item.source_line_id or line_id in item.related_line_ids
        for item in review.relationships
    )


if __name__ == "__main__":
    unittest.main()

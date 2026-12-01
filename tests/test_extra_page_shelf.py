"""Shelf lookup for extra pages on the current book.

These tests do not call a model, an embedding API, or a scripture
segment lookup. A similar spelling is not treated as approved English
for the whole line.
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from collection_batch import _artifacts  # noqa: E402
from contents_glossary import DEFAULT_CONTENTS_GLOSSARY  # noqa: E402
from contents_package import ContentsEntry, ContentsPackage  # noqa: E402
from contents_prompt import build_contents_prompt  # noqa: E402
from extra_page_shelf import (  # noqa: E402
    EXAMPLE,
    EXACT,
    NORMALIZED,
    SIMILAR,
    SIMILAR_HEADING,
    TERM,
    VOLUME_9_SHELF_SOURCE,
    ExtraPageShelf,
    volume9_extra_page_shelf,
)
from nonscripture_package import NonScripturePackage, ReviewLine  # noqa: E402
from nonscripture_prompt import build_nonscripture_prompt  # noqa: E402
from page_relationships import (  # noqa: E402
    CONTENTS,
    CONTENTS_TITLE_HAS_PAGE_NUMBER,
    HIGH,
    MATCHED,
    LayoutRelationship,
    SourceLineRecord,
)
from page_strategy import FRONT_MATTER_STRATEGY, REVIEW_REQUIRED, StrategyReview  # noqa: E402
from reference_lookup import explain_terms, lookup_segment  # noqa: E402
import lean_prompt  # noqa: E402
import reference_lookup  # noqa: E402
import translate_pages  # noqa: E402
import translation_prompt  # noqa: E402


def _contents_package(title: str) -> ContentsPackage:
    return ContentsPackage(
        status=REVIEW_REQUIRED,
        entries=(
            ContentsEntry(
                title_line_id="title",
                title_text=title,
                number_line_id="number",
                number_text="๑",
                evidence=("same_row",),
            ),
        ),
        unresolved_lines=(),
        source_line_ids=("title", "number"),
    )


def _contents_review(title: str) -> StrategyReview:
    return StrategyReview(
        strategy=CONTENTS,
        status=REVIEW_REQUIRED,
        confirmed=True,
        classification=None,
        source_lines=(
            SourceLineRecord("title", title, MATCHED),
            SourceLineRecord("number", "๑", MATCHED),
        ),
        relationships=(
            LayoutRelationship(
                CONTENTS_TITLE_HAS_PAGE_NUMBER,
                "title",
                ("number",),
                ("same_row",),
                HIGH,
            ),
        ),
        unresolved_line_ids=(),
        notes=(),
    )


class ShelfStoreTests(unittest.TestCase):
    def test_only_accepted_terms_and_examples_are_stored(self) -> None:
        shelf = ExtraPageShelf()
        stored = shelf.add("คำปรารภ", "preface", kind=TERM, source="volume-9 page 5", accepted=True)
        shelf.add("สารบัญ", "contents", kind=EXAMPLE, source="volume-9 page 65", accepted=True)
        self.assertEqual(stored.english, "preface")
        self.assertEqual([entry.kind for entry in shelf.entries], [TERM, EXAMPLE])
        with self.assertRaises(ValueError):
            shelf.add("ดัชนี", "index", kind=TERM, source="draft", accepted=False)
        with self.assertRaises(ValueError):
            shelf.add("dn1:1.1", "So I have heard.", kind="segment", source="bilara", accepted=True)
        with self.assertRaises(ValueError):
            shelf.add("คำปรารภ", "preface", kind=TERM, source="again", accepted=True)
        self.assertEqual(len(shelf.entries), 2)

    def test_volume9_shelf_copies_the_accepted_contents_glossary_only(self) -> None:
        shelf = volume9_extra_page_shelf()
        self.assertEqual(
            [(entry.thai, entry.english) for entry in shelf.entries],
            list(DEFAULT_CONTENTS_GLOSSARY),
        )
        self.assertTrue(all(entry.source == VOLUME_9_SHELF_SOURCE for entry in shelf.entries))
        self.assertNotIn("So I have heard.", [entry.english for entry in shelf.entries])


class ShelfRecallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shelf = volume9_extra_page_shelf()

    def test_exact_spelling_does_not_use_the_vector(self) -> None:
        recalls = self.shelf.recall("จูฬศีล และ ศีล")
        by_thai = {item.thai: item for item in recalls}
        self.assertEqual(by_thai["จูฬศีล"].match, EXACT)
        self.assertEqual(by_thai["ศีล"].match, EXACT)
        self.assertEqual(by_thai["จูฬศีล"].english, "the shorter section on virtue")
        self.assertTrue(all(item.semantic_similarity_used is False for item in recalls))
        self.assertTrue(all(item.certifies_sentence_meaning is False for item in recalls))
        self.assertGreater(len(recalls[0].thai), len(recalls[1].thai))

    def test_whitespace_is_the_same_word_and_not_a_vector_hit(self) -> None:
        recalls = self.shelf.recall("มูลเหตุ ที่")
        self.assertEqual(len(recalls), 1)
        self.assertEqual(recalls[0].thai, "มูลเหตุที่")
        self.assertEqual(recalls[0].match, NORMALIZED)
        self.assertFalse(recalls[0].semantic_similarity_used)
        self.assertFalse(recalls[0].certifies_sentence_meaning)

    def test_one_character_difference_is_only_a_similar_reminder(self) -> None:
        recalls = self.shelf.recall("อกิริยวาทะ = ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ")
        self.assertEqual([item.thai for item in recalls], ["ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ"])
        self.assertEqual(recalls[0].match, SIMILAR)
        self.assertTrue(recalls[0].semantic_similarity_used)
        self.assertEqual(recalls[0].english, "the doctrine of inaction")
        self.assertFalse(recalls[0].certifies_sentence_meaning)

    def test_a_different_word_and_a_shorter_word_are_not_recalled(self) -> None:
        self.assertEqual(self.shelf.recall("คณะกรรมการ"), ())
        self.assertEqual(self.shelf.recall("มูลเหตุ"), ())
        self.assertEqual(self.shelf.recall(""), ())
        self.assertEqual(self.shelf.recall("แคว้นโกศล เหตุที่ตรัสพระสูตร"), ())
        self.assertEqual(self.shelf.recall("พระเจ้าวัฏฏคามณีอภัย"), ())
        self.assertEqual(self.shelf.recall("ไม่มีใครรู้หรอก"), ())

    def test_an_example_matches_only_its_accepted_wording(self) -> None:
        shelf = ExtraPageShelf()
        shelf.add(
            "คำปรารภของคณะกรรมการ",
            "preface by the committee",
            kind=EXAMPLE,
            source="volume-9 page 5",
            accepted=True,
        )
        exact = shelf.recall("คำปรารภของคณะกรรมการ")
        self.assertEqual(exact[0].match, EXACT)
        self.assertFalse(exact[0].semantic_similarity_used)
        broken = shelf.recall("คำปรารภของคณะกรรมกา")
        self.assertEqual(broken, ())

    def test_a_newly_accepted_term_is_recalled_for_the_next_page(self) -> None:
        shelf = volume9_extra_page_shelf()
        shelf.add("คำปรารภ", "preface", kind=TERM, source="volume-9 page 5", accepted=True)
        recalls = shelf.recall("คำปรารภ")
        self.assertEqual(recalls[0].english, "preface")
        self.assertEqual(recalls[0].match, EXACT)


class ExtraPagePromptTests(unittest.TestCase):
    def test_the_default_prompt_does_not_add_a_similar_section(self) -> None:
        package = _contents_package("ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ")
        prompt = build_contents_prompt(package)
        self.assertNotIn(SIMILAR_HEADING, prompt.user_prompt)
        self.assertNotIn("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ = the doctrine of inaction", prompt.user_prompt)

    def test_volume9_shelf_adds_a_similar_reminder_without_making_it_glossary(self) -> None:
        package = _contents_package("ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ")
        plain = build_contents_prompt(package)
        prompted = build_contents_prompt(package, shelf=volume9_extra_page_shelf())
        self.assertEqual(plain.system_prompt, prompted.system_prompt)
        glossary, _similar = prompted.user_prompt.split(f"\n{SIMILAR_HEADING}\n", 1)
        self.assertNotIn("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ = the doctrine of inaction", glossary)
        self.assertIn("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ = the doctrine of inaction", prompted.user_prompt)
        self.assertIn("They are not exact matches.", prompted.user_prompt)
        self.assertIn("does not certify the meaning of the line.", prompted.user_prompt)

    def test_an_exact_current_book_term_stays_in_the_glossary(self) -> None:
        package = _contents_package("มูลเหตุที่ ๑")
        plain = build_contents_prompt(package)
        prompted = build_contents_prompt(package, shelf=volume9_extra_page_shelf())
        self.assertEqual(plain, prompted)
        self.assertIn("มูลเหตุที่ = ground", prompted.user_prompt)
        self.assertNotIn(SIMILAR_HEADING, prompted.user_prompt)

    def test_front_matter_can_receive_the_same_shelf(self) -> None:
        package = NonScripturePackage(
            kind=FRONT_MATTER_STRATEGY,
            status=REVIEW_REQUIRED,
            confirmed=False,
            entries=(),
            unresolved_lines=(ReviewLine("line-1", "ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ"),),
            source_line_ids=("line-1",),
            notes=(),
        )
        _system, user = build_nonscripture_prompt(package, shelf=volume9_extra_page_shelf())
        self.assertIn(SIMILAR_HEADING, user)
        self.assertNotIn("GLOSSARY", user.split(SIMILAR_HEADING)[0])

    def test_the_current_book_batch_uses_the_shelf_for_an_extra_page(self) -> None:
        _kind, _package, _system, user = _artifacts(_contents_review("ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ"))
        self.assertIn(SIMILAR_HEADING, user)
        self.assertIn("the doctrine of inaction", user)


class CurrentBookRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        extracted = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
        classification_path = PROJECT_ROOT / "data" / "output" / "page_classification.json"
        if not extracted.is_file() or not classification_path.is_file():
            raise unittest.SkipTest("Extracted pages or classification are not available")
        from page_context import load_context_sources

        cls.sources = load_context_sources()

    def test_exact_contents_page_stays_unchanged_when_the_shelf_is_used(self) -> None:
        from page_layout import build_page_layout
        from page_relationships import analyze_page_relationships
        from page_strategy import select_page_strategy
        from contents_package import build_contents_package

        page = 67
        text = self.sources.extracted_by_page[page]
        review = select_page_strategy(
            page,
            text,
            None,
            self.sources.classification_by_page[page],
            analyze_page_relationships(build_page_layout(page)),
        )
        package = build_contents_package(review)
        shelf = volume9_extra_page_shelf()
        self.assertEqual(build_contents_prompt(package), build_contents_prompt(package, shelf=shelf))
        self.assertTrue(all(item.match != SIMILAR for item in shelf.recall(text)))

    def test_extra_pages_do_not_receive_a_similar_hit_from_a_longer_word(self) -> None:
        shelf = volume9_extra_page_shelf()
        similar_pages = []
        for page, classification in self.sources.classification_by_page.items():
            if classification["category"] == "canonical scripture":
                continue
            text = self.sources.extracted_by_page.get(page) or ""
            similar = [item.thai for item in shelf.recall(text) if item.match == SIMILAR]
            if similar:
                similar_pages.append((page, similar))
        self.assertEqual(similar_pages, [])


class ScripturePathRegressionTests(unittest.TestCase):
    def test_scripture_lookup_stays_exact(self) -> None:
        records = explain_terms("มูลเหตุที่")
        self.assertEqual(records[0]["approved_english"], "ground")
        self.assertFalse(records[0]["semantic_similarity_used"])
        self.assertFalse(records[0]["certifies_sentence_meaning"])
        missed = lookup_segment("dn1:1.2", {"dn1:1.1": "So I have heard."})
        self.assertFalse(missed["found"])
        self.assertFalse(missed["semantic_similarity_used"])

    def test_scripture_prompt_modules_do_not_read_the_extra_page_shelf(self) -> None:
        for module in (reference_lookup, translation_prompt, lean_prompt, translate_pages):
            source = inspect.getsource(module)
            self.assertNotIn("extra_page_shelf", source)
            self.assertNotIn("volume9_extra_page_shelf", source)


if __name__ == "__main__":
    unittest.main()

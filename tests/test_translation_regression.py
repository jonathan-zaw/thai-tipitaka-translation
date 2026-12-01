"""Regressions for defects already found in pages 102–111.

A regression fails if a corrected mistake comes back. These checks do
not prove that a translation is faithful.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from buddhist_terminology import contextual_translation_rules  # noqa: E402
from page_structure import PageElement, PageStructure, analyze_structure  # noqa: E402
from translate_pages import SYSTEM_PROMPT  # noqa: E402
from translation_validator import (  # noqa: E402
    FAILED,
    REVIEW_REQUIRED,
    TranslationDraft,
    heading_is_between,
    item_numbers_in_order,
    validate_translation,
)


# The saved Volume 9 drafts and replies now live under v9_english.
# data/output/english is the empty destination for a later real run.
# Correction records still name data/output/english inside the JSON.
ENGLISH = PROJECT_ROOT / "data" / "output" / "v9_english"
RESPONSES = ENGLISH / "responses"


def _draft(page: int) -> str:
    payload = json.loads((ENGLISH / "drafts" / f"page_{page:04d}.json").read_text(encoding="utf-8"))
    return payload["text"]


def _reply(page: int) -> str:
    payload = json.loads((RESPONSES / f"page_{page:04d}.json").read_text(encoding="utf-8"))
    parts = payload["response"]["candidates"][0]["content"]["parts"]
    return "".join(part.get("text", "") for part in parts if not part.get("thought"))


def _structure(*elements: PageElement) -> PageStructure:
    return PageStructure(pdf_page=1, elements=elements, warnings=(), detection_status="detected")


class ClaimRegressionTests(unittest.TestCase):
    def test_the_present_nonexistence_stays_a_separate_claim(self) -> None:
        structure = _structure(
            PageElement(
                "e1",
                "paragraph",
                1,
                "เพราะเมื่อก่อนเราไม่ได้มีแล้ว บัดนี้ก็ไม่มี จึงน้อมไปเพื่อเป็นผู้สงบ",
                None,
                1,
                "high",
                "body",
            )
        )
        collapsed = (
            "Because formerly I did not exist, and now, not having existed, "
            "I have bent toward becoming one who is calmed."
        )
        kept = (
            "Because formerly I did not exist, and now I do not exist either. "
            "Therefore I incline toward being one who is calmed."
        )
        bad = validate_translation(structure, TranslationDraft(text=collapsed, form="prose"))
        good = validate_translation(structure, TranslationDraft(text=kept, form="prose"))
        self.assertTrue(any(check.code == "collapsed_claim" and check.status == FAILED for check in bad.checks))
        self.assertFalse(any(check.code == "collapsed_claim" for check in good.checks))
        self.assertFalse(bad.certifies_semantic_accuracy)
        self.assertFalse(good.certifies_semantic_accuracy)

    def test_page_102_keeps_the_present_claim_and_the_model_reply(self) -> None:
        text = _draft(102)
        self.assertIn("now I do not exist either", text)
        self.assertIn("Therefore I incline toward being one who is calmed.", text)
        self.assertNotIn("not having existed", text)
        reply = _reply(102)
        self.assertIn("not having existed", reply)
        self.assertNotEqual(text, reply)


class HeadingPositionTests(unittest.TestCase):
    def test_a_heading_can_be_present_and_still_be_in_the_wrong_place(self) -> None:
        heading = "The second recitation section is finished."
        misplaced = f"Summary\n{heading}\n[77]\nBhikkhus, the summary.\nThe 8 doctrines\n[78]"
        placed = f"Summary\n[77]\nBhikkhus, the summary.\n{heading}\nThe 8 doctrines\n[78]"
        self.assertEqual(misplaced.count(heading), 1)
        self.assertEqual(placed.count(heading), 1)
        self.assertFalse(heading_is_between(misplaced, heading, "[77]", "The 8 doctrines"))
        self.assertTrue(heading_is_between(placed, heading, "[77]", "The 8 doctrines"))

    def test_page_106_puts_the_recitation_heading_after_paragraph_77(self) -> None:
        text = _draft(106)
        heading = "The second recitation section is finished."
        self.assertEqual(text.count(heading), 1)
        self.assertTrue(heading_is_between(text, heading, "[77]", "The 8 doctrines"))
        self.assertIn(heading, _reply(106))
        self.assertNotEqual(text, _reply(106))


class FragmentAndFootnoteTests(unittest.TestCase):
    def test_a_paragraph_marker_does_not_supply_a_missing_opening_fragment(self) -> None:
        structure = _structure(
            PageElement("e1", "opening_fragment", 1, "สูตร]", None, 1, "high", "fragment"),
            PageElement("e2", "paragraph_marker", 2, "[๘๐]", "80", 1, "high", "marker"),
        )
        missing = validate_translation(structure, TranslationDraft(text="[80]\nBhikkhus, the summary.", form="prose"))
        restored = validate_translation(
            structure,
            TranslationDraft(text="Sutta]\n[80]\nBhikkhus, the summary.", form="prose"),
        )
        self.assertTrue(any(check.code == "opening_fragment" and check.status == FAILED for check in missing.checks))
        self.assertFalse(any(check.code == "opening_fragment" and check.status == FAILED for check in restored.checks))

    def test_page_107_restores_the_printed_fragment(self) -> None:
        text = _draft(107)
        self.assertTrue(any(line.strip() == "Sutta]" for line in text.splitlines()))
        self.assertNotIn("Sutta Piṭaka", text)
        self.assertNotIn("Sutta]", _reply(107))

    def test_a_standalone_footnote_digit_is_a_duplicate(self) -> None:
        structure = _structure(
            PageElement("e1", "printed_page_number", 1, "๒๘", "28", 1, "high", "page"),
            PageElement("e2", "paragraph", 2, "ฯลฯ๑ อันเป็นเหตุ", None, 1, "high", "body"),
            PageElement("e3", "printed_page_number", 3, "๑", "1", 1, "high", "trailing digit"),
        )
        duplicated = "28\n1\nand so on¹\n¹ The same wording as items 36 and 37"
        once = "28\nand so on¹\n¹ The same wording as items 36 and 37"
        bad = validate_translation(structure, TranslationDraft(text=duplicated, form="prose"))
        good = validate_translation(structure, TranslationDraft(text=once, form="prose"))
        self.assertTrue(any(check.code == "duplicate_footnote_marker" and check.status == FAILED for check in bad.checks))
        self.assertFalse(any(check.status == FAILED for check in good.checks))

    def test_pages_102_and_109_do_not_repeat_the_footnote_digit(self) -> None:
        for page in (102, 109):
            lines = [line.strip() for line in _draft(page).splitlines()]
            self.assertNotIn("1", lines, page)
            self.assertIn("¹", _draft(page), page)
            self.assertIn("\n1\n", _reply(page))


class ListAndBoundaryTests(unittest.TestCase):
    def test_swapped_item_numbers_fail_even_when_every_number_is_present(self) -> None:
        structure = _structure(
            PageElement("e1", "numbered_item", 1, "๓๕. ข้อ", "35", 1, "high", "item"),
            PageElement("e2", "numbered_item", 2, "๓๖. ข้อ", "36", 1, "high", "item"),
        )
        swapped = "36. The later item.\n35. The earlier item."
        result = validate_translation(structure, TranslationDraft(text=swapped, form="prose"))
        self.assertTrue(any(check.code == "item_order" and check.status == FAILED for check in result.checks))
        self.assertEqual(item_numbers_in_order("35. One.\n36. Two."), ("35", "36"))

    def test_page_106_keeps_items_35_through_42_after_marker_79(self) -> None:
        text = _draft(106)
        after = text.split("[79]", 1)[1]
        self.assertEqual(item_numbers_in_order(after), tuple(str(number) for number in range(35, 43)))

    def test_page_109_stops_where_the_thai_sentence_stops(self) -> None:
        page_109 = _draft(109)
        page_110 = _draft(110)
        body, separator, _note = page_109.partition("\n\n¹")
        self.assertTrue(separator)
        self.assertTrue(body.rstrip().endswith("But"))
        continuation = page_110.find("this self is not completely annihilated")
        self.assertGreater(continuation, 0)
        self.assertLess(continuation, page_110.find("[90]"))
        self.assertLess(continuation, page_110.find("56. "))


class SharedRuleTests(unittest.TestCase):
    """Synthetic passages. The expected result does not depend on a PDF page."""

    def _check(self, thai: str, english: str, code: str):
        structure = analyze_structure(thai)
        result = validate_translation(structure, TranslationDraft(text=english, form="prose"))
        self.assertFalse(result.certifies_semantic_accuracy)
        return [check for check in result.checks if check.code == code]

    def test_contextual_rules_are_in_the_translator_prompt(self) -> None:
        for line in contextual_translation_rules():
            self.assertIn(line, SYSTEM_PROMPT)

    def test_a_parenthetical_gloss_keeps_its_meaning(self) -> None:
        thai = "จุติ (เคลื่อน) จากชั้นนั้น"
        bad = self._check(thai, "pass away (fall) from that realm", "parenthetical_gloss")
        good = self._check(thai, "pass away (move) from that realm", "parenthetical_gloss")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_an_item_reference_does_not_become_a_section_reference(self) -> None:
        thai = "ข้อ ๓๖ และ ๓๗"
        bad = self._check(thai, "sections 36 and 37", "item_label")
        good = self._check(thai, "items 36 and 37", "item_label")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_a_truth_phrase_does_not_become_an_adverb_of_speech(self) -> None:
        thai = "กล่าวยกย่องตถาคตถูกต้องตามความเป็นจริง"
        bad = self._check(
            thai,
            "people rightly speaking would praise the Tathāgata in accordance with reality",
            "reality_phrase",
        )
        adverb = self._check(
            thai,
            "one would rightly speak in praise of the Tathāgata in accordance with reality",
            "reality_phrase",
        )
        good = self._check(
            thai,
            "people would praise the Tathāgata in accordance with reality",
            "reality_phrase",
        )
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual([check.status for check in adverb], [FAILED])
        self.assertEqual(good, [])

    def test_not_being_born_again_is_not_non_existence(self) -> None:
        thai = "ความไม่เกิดอีกของสัตว์"
        bad = self._check(thai, "the non-existence again of a being", "born_again")
        good = self._check(thai, "the not being born again of beings", "born_again")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_material_food_is_not_boiled_rice(self) -> None:
        thai = "บริโภคข้าวเป็นอาหาร"
        bad = self._check(thai, "feeding on boiled rice", "material_food")
        good = self._check(thai, "feeding on material food", "material_food")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_rice_refuse_as_food_is_a_different_food_from_material_food(self) -> None:
        # Volume 9 page 239: กินกากข้าวเป็นอาหาร is eating rice refuse. The phrase contains
        # ข้าวเป็นอาหาร, but boiled rice appears there only as the crust of boiled rice.
        thai = "กินกากข้าวเป็นอาหาร กินข้าวตังเป็นอาหาร"
        english = "eating rice refuse as food, eating crust from boiled rice as food"
        self.assertEqual(self._check(thai, english, "material_food"), [])
        # A page that really prints ข้าวเป็นอาหาร is still checked.
        bad = self._check("กินกากข้าวเป็นอาหาร บริโภคข้าวเป็นอาหาร", english, "material_food")
        self.assertEqual([check.status for check in bad], [FAILED])

    def test_address_follows_the_number_of_people(self) -> None:
        singular = "สมณะคนนั้นกล่าวว่า ‘ท่านผู้เจริญ อัตตานี้"
        plural = self._check(singular, "Venerable sirs, this self", "address_number")
        one = self._check(singular, "Venerable sir, this self", "address_number")
        referential = self._check("ท่านผู้เจริญนี้เป็นพระพรหม", "This venerable one is Brahmā", "address_number")
        self.assertEqual([check.status for check in plural], [FAILED])
        self.assertEqual(one, [])
        self.assertEqual(referential, [])

    def test_the_same_verb_and_a_generic_plural_stay_stable(self) -> None:
        thai = "เพราะล่วงอากาสานัญจายตนะได้โดยประการทั้งปวง และความไม่เกิดอีกของสัตว์"
        verb = self._check(thai, "completely overcoming, and not being born again of a being", "shared_verb")
        kept = self._check(thai, "completely transcending, and not being born again of beings", "shared_verb")
        number = self._check(thai, "transcending, and not being born again of a being", "grammatical_number")
        self.assertEqual([check.status for check in verb], [FAILED])
        self.assertEqual(kept, [])
        self.assertEqual([check.status for check in number], [REVIEW_REQUIRED])

    def test_an_unsupported_intensifier_is_review_not_a_certificate(self) -> None:
        bare = self._check("สงัดจากกามและอกุศลธรรม", "quite secluded from sensual pleasures", "intensifier")
        supported = self._check("สงัดจากกามทีเดียว", "quite secluded from sensual pleasures", "intensifier")
        self.assertEqual([check.status for check in bare], [REVIEW_REQUIRED])
        self.assertEqual(supported, [])
        self.assertFalse(any(check.status == FAILED for check in bare))

    def test_quotation_marks_absent_from_the_source_are_rejected(self) -> None:
        thai = "[๘๐] ภิกษุทั้งหลาย สมณพราหมณ์เหล่านั้นย่อมบัญญัติว่า"
        bad = self._check(thai, '[80]\n"Bhikkhus, they postulate:\n43. (1) \'The self is lasting.\'', "unsupported_quotes")
        good = self._check(thai, "[80]\nBhikkhus, they postulate:\n43. (1) The self is lasting.", "unsupported_quotes")
        clause = self._check(
            thai,
            "[72]\nThe Tathāgata clearly knows: ‘These grounds lead onward.’",
            "unsupported_quotes",
        )
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])
        self.assertEqual([check.status for check in clause], [REVIEW_REQUIRED])

    def test_a_page_boundary_conjunction_is_not_finished_on_this_page(self) -> None:
        thai = "อัตตาที่ท่านพูดถึงนั้นมีจริง แต่"
        finished = self._check(thai, "that self exists. But this self is not annihilated.", "page_boundary")
        stopped = self._check(thai, "that self of which you speak truly exists. But", "page_boundary")
        self.assertEqual([check.status for check in finished], [FAILED])
        self.assertEqual([check.status for check in stopped], [REVIEW_REQUIRED])

    def test_a_split_fragment_is_kept_when_each_page_has_its_half(self) -> None:
        opening = analyze_structure("สูตร]", previous_thai="[๑. พรหมชาล\n")
        closing = analyze_structure(("ข้อความหนึ่ง\n" * 6) + "[๑. พรหมชาล", next_thai="สูตร]\n")
        self.assertEqual(opening.elements[0].kind, "opening_fragment")
        self.assertEqual(closing.elements[-1].kind, "closing_fragment")
        self.assertIn("previous page", opening.elements[0].reason)
        self.assertIn("next page", closing.elements[-1].reason)
        restored = validate_translation(
            opening,
            TranslationDraft(text="Sutta]\nThe following sentence is on this page.", form="prose"),
        )
        self.assertFalse(any(check.code == "opening_fragment" and check.status == FAILED for check in restored.checks))


class RawBatchBaselineTests(unittest.TestCase):
    """Model replies stay the raw batch. A draft differs only where a correction is recorded."""

    def test_pages_112_to_122_drafts_diverge_only_where_corrected(self) -> None:
        corrected = {112, 115, 116, 117, 118, 119, 120, 121, 122}
        for page in range(112, 123):
            if page in corrected:
                self.assertNotEqual(_reply(page), _draft(page), page)
                record = json.loads(
                    (ENGLISH / "corrections" / f"page_{page:04d}.json").read_text(encoding="utf-8")
                )
                self.assertTrue(record["model_reply_unchanged"], page)
                self.assertEqual(
                    record["model_reply"],
                    f"data/output/english/responses/page_{page:04d}.json",
                    page,
                )
            else:
                self.assertEqual(_reply(page), _draft(page), page)

    def test_pages_102_to_111_corrections_are_not_the_raw_replies(self) -> None:
        for page in range(102, 112):
            if page == 105:
                self.assertEqual(_reply(page), _draft(page), page)
            else:
                self.assertNotEqual(_reply(page), _draft(page), page)


class StockPhraseTests(unittest.TestCase):
    def _check(self, thai: str, english: str, code: str):
        result = validate_translation(
            analyze_structure(thai),
            TranslationDraft(text=english, form="prose"),
        )
        self.assertFalse(result.certifies_semantic_accuracy)
        return [check for check in result.checks if check.code == code]

    def test_aggregates_stay_in_the_phrase(self) -> None:
        thai = "พวกที่กำหนดขันธ์ส่วนอนาคต ประกาศวาทะ"
        bad = self._check(thai, "Those who speculate about the future proclaim views.", "dropped_aggregates")
        good = self._check(thai, "Those who determine the aggregates of the future proclaim views.", "dropped_aggregates")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_an_evasive_doctrine_keeps_both_words(self) -> None:
        thai = "พวกที่มีวาทะหลบเลี่ยงไม่แน่นอน"
        equivocation = self._check(thai, "Those who resort to equivocation and uncertainty.", "evasive_doctrine")
        indefinite = self._check(thai, "Those who hold an evasive and indefinite doctrine.", "evasive_doctrine")
        good = self._check(thai, "Those who hold an evasive and indeterminate doctrine.", "evasive_doctrine")
        self.assertEqual([check.status for check in equivocation], [FAILED])
        self.assertEqual([check.status for check in indefinite], [FAILED])
        self.assertEqual(good, [])

    def test_contact_as_cause_is_not_called_a_condition(self) -> None:
        thai = "ข้อนั้นเพราะผัสสะเป็นเหตุ"
        bad = self._check(thai, "That is because contact is the condition.", "contact_cause")
        good = self._check(thai, "That is because contact is the cause.", "contact_cause")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_feeling_is_not_replaced_by_anything(self) -> None:
        thai = "เป็นไปไม่ได้เลยที่พวกเขาเว้นจากผัสสะแล้วจะยังรู้สึกได้"
        bad = self._check(thai, "It is impossible that they could experience anything without contact.", "feeling_word")
        good = self._check(thai, "It is impossible that they could experience feeling without contact.", "feeling_word")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_the_supreme_dhamma_is_not_a_supreme_state(self) -> None:
        thai = "บัญญัตินิพพานในปัจจุบันว่าเป็นบรมธรรมของสัตว์"
        bad = self._check(thai, "positing Nibbāna in the present life as the supreme state of beings", "supreme_dhamma")
        good = self._check(thai, "positing Nibbāna in the present life as the supreme Dhamma of beings", "supreme_dhamma")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_there_being_no_round_is_not_being_free_from_it(self) -> None:
        thai = "ว่าด้วยไม่มีวัฏฏะเป็นต้น"
        bad = self._check(thai, "On Being Free from the Round of Rebirth and Other Matters", "round_wording")
        good = self._check(thai, "On There Being No Round of Rebirth and So On", "round_wording")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_a_continued_this_is_not_a_question(self) -> None:
        thai = "นี้ เพราะเหตุไร เพราะปฐมฌานยังหยาบอยู่"
        bad = self._check(thai, "this? For what reason? Because the first jhāna is still coarse.", "split_fragment")
        good = self._check(thai, "this. For what reason? Because the first jhāna is still coarse.", "split_fragment")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_cessation_is_not_passing_away(self) -> None:
        thai = "รู้ชัดถึงความเกิด ความดับ คุณ โทษแห่งผัสสายตนะ"
        bad = self._check(thai, "understands the arising, the passing away, the gratification, and the danger", "cessation_word")
        good = self._check(thai, "understands the arising, the cessation, the gratification, and the danger", "cessation_word")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_passing_away_stays_when_the_page_also_says_cessation(self) -> None:
        thai = "ทรงพิจารณาเห็นความเกิดขึ้นและความเสื่อมไป\nความดับแห่งรูป"
        english = "contemplating the arising and the passing away. Such is the cessation of form."
        self.assertEqual(self._check(thai, english, "cessation_word"), [])

    def test_the_king_is_the_one_who_remains_silent(self) -> None:
        thai = "เมื่อราชอำมาตย์ผู้นั้นกราบทูลอย่างนี้ ท้าวเธอทรงนิ่ง"
        bad = self._check(thai, "When that royal minister had spoken thus, he remained silent.", "silent_subject")
        good = self._check(thai, "When that royal minister had spoken thus, the king remained silent.", "silent_subject")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertEqual(good, [])

    def test_a_paragraph_marker_duplicated_as_a_list_number_fails(self) -> None:
        thai = "[๑๔๘] เมื่อพระผู้มีพระภาคตรัสอย่างนี้\n[๑๔๙] ภิกษุเหล่านั้นมีใจยินดี"
        duplicated = "[148]\n148. When the Blessed One had spoken thus.\n[149]\n149. Those bhikkhus were delighted."
        once = "[148]\nWhen the Blessed One had spoken thus.\n[149]\nThose bhikkhus were delighted."
        bad = self._check(thai, duplicated, "duplicated_marker")
        good = self._check(thai, once, "duplicated_marker")
        self.assertEqual([check.status for check in bad], [FAILED])
        self.assertIn("148", bad[0].reason)
        self.assertIn("149", bad[0].reason)
        self.assertEqual(good, [])
        numbered = self._check(thai, once, "incorrect_number")
        self.assertEqual(numbered, [])

    def test_a_header_and_a_page_index_the_thai_does_not_print_fail(self) -> None:
        thai = "๒. สามัญญผลสูตร\n[๑๕๐] ข้าพเจ้าได้สดับมาอย่างนี้"
        invented = "Sutta Piṭaka Dīghanikāya Sīlakkhandhavagga\n122\n2. The Sāmaññaphala Sutta\n[150]\nThus have I heard."
        bare = "2. The Sāmaññaphala Sutta\n[150]\nThus have I heard."
        header = self._check(thai, invented, "added_header")
        number = self._check(thai, invented, "added_page_number")
        clean_header = self._check(thai, bare, "added_header")
        clean_number = self._check(thai, bare, "added_page_number")
        self.assertEqual([check.status for check in header], [FAILED])
        self.assertEqual([check.status for check in number], [FAILED])
        self.assertEqual(clean_header, [])
        self.assertEqual(clean_number, [])

    def test_one_printed_quote_does_not_license_a_new_pair(self) -> None:
        thai = "จึงชื่อว่าบรรลุนิพพานในปัจจุบันอันเป็นบรมธรรม’"
        added = self._check(
            thai,
            'It is then said to attain the supreme Dhamma.’ “One who is mindful dwells happily.”',
            "extra_quotes",
        )
        kept = self._check(thai, "It is then said to attain the supreme Dhamma.’", "extra_quotes")
        self.assertEqual([check.status for check in added], [REVIEW_REQUIRED])
        self.assertEqual(kept, [])

    def test_the_raw_112_to_122_replies_hit_these_checks(self) -> None:
        expected = {
            112: "split_fragment",
            115: "dropped_aggregates",
            116: "evasive_doctrine",
            117: "contact_cause",
            118: "feeling_word",
            119: "cessation_word",
            121: "duplicated_marker",
            122: "silent_subject",
        }
        extracted = {
            item["page"]: item["text"]
            for item in json.loads((PROJECT_ROOT / "data" / "output" / "extracted_pages.json").read_text(encoding="utf-8"))
        }
        for page, code in expected.items():
            result = validate_translation(
                analyze_structure(extracted[page], pdf_page=page),
                TranslationDraft(text=_reply(page), form="prose"),
            )
            self.assertTrue(
                any(check.code == code and check.status == FAILED for check in result.checks),
                page,
            )
            self.assertFalse(result.certifies_semantic_accuracy)

    def test_frozen_errors_from_102_to_111_do_not_return_in_the_raw_112_to_122_replies(self) -> None:
        later = "\n".join(_reply(page) for page in range(112, 123))
        for phrase in ("rightly speaking", "non-becoming", "non-existence", "boiled rice", "(fall)", "Venerable sirs", "Good sirs"):
            self.assertNotIn(phrase, later)

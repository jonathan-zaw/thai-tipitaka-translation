"""The sequence repair and the wording rules behind src/book_qa.py."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from book_qa import build_record, one_digit_apart, sequence_repairs  # noqa: E402
from term_standards import term_spans  # noqa: E402


class SequenceRepairTests(unittest.TestCase):
    def test_a_number_one_digit_from_the_only_value_that_fits_is_repaired(self) -> None:
        self.assertEqual(sequence_repairs([(0, 251), (1, 652), (2, 253)]), [(1, 252)])
        self.assertEqual(sequence_repairs([(0, 7), (1, 4), (2, 9)]), [(1, 8)])
        self.assertEqual(sequence_repairs([(0, 92), (1, 43), (2, 94)]), [(1, 93)])

    def test_a_number_that_does_not_fit_by_one_digit_is_left_for_a_person(self) -> None:
        self.assertEqual(sequence_repairs([(0, 5), (1, 20), (2, 7)]), [])

    def test_a_run_that_simply_skips_is_not_repaired(self) -> None:
        self.assertEqual(sequence_repairs([(0, 1), (1, 3), (2, 5)]), [])

    def test_two_column_lists_are_not_repaired(self) -> None:
        self.assertEqual(sequence_repairs([(0, 2), (1, 4), (2, 6)]), [])

    def test_numbers_far_apart_are_not_items_of_one_list(self) -> None:
        values = [(0, 7), (1, 4), (2, 9)]
        self.assertEqual(sequence_repairs(values, [0, 900, 1800], near=160), [])
        self.assertEqual(sequence_repairs(values, [0, 40, 90], near=160), [(1, 8)])

    def test_one_digit_apart(self) -> None:
        self.assertTrue(one_digit_apart(43, 93))
        self.assertFalse(one_digit_apart(14, 15 + 10))
        self.assertFalse(one_digit_apart(5, 5))


class BuildRecordTests(unittest.TestCase):
    def test_a_record_holds_unique_old_text_and_the_new_text(self) -> None:
        text = "Aaa.\n7. One sutta\n4. Two sutta\n9. Three sutta\nBbb."
        start = text.index("4.")
        record = build_record(3, text, [(start, start + 1, "8", "List number copied from a misread scan digit", "basis", ".")], "๗. หนึ่ง\n๔. สอง\n๙. สาม")
        self.assertEqual(text.count(record["old"]), 1)
        self.assertEqual(text.replace(record["old"], record["new"]), "Aaa.\n7. One sutta\n8. Two sutta\n9. Three sutta\nBbb.")
        self.assertEqual(record["pdf_page"], 3)


class TermRuleTests(unittest.TestCase):
    def test_the_closing_formula_has_one_wording(self) -> None:
        text = "there is nothing further for this state of being."
        spans = term_spans(text, "ไม่มีกิจอื่นเพื่อความเป็นอย่างนี้อีกต่อไป")
        self.assertEqual(spans[0][2], "no other task for the sake of this state anymore")

    def test_a_word_is_changed_only_where_the_thai_has_its_term(self) -> None:
        self.assertEqual(term_spans("tangibles and forms", "ภิกษุทั้งหลาย"), [])
        self.assertEqual(term_spans("tangibles and forms", "โผฏฐัพพะ")[0][2], "tangible objects")

    def test_a_rule_applies_only_from_its_first_volume(self) -> None:
        text = "the mind-object arises"
        self.assertEqual(term_spans(text, "ธรรมารมณ์", volume=17), [])
        self.assertEqual(term_spans(text, "ธรรมารมณ์", volume=18)[0][2], "mental phenomenon")

    def test_a_real_smell_is_left_alone(self) -> None:
        self.assertEqual(term_spans("the smell of salt", "กลิ่นเกลือ"), [])


class NipataHeaderTests(unittest.TestCase):
    def test_a_header_naming_the_whole_volume_is_given_the_nipata_of_the_page(self) -> None:
        import book_qa

        report = book_qa.Report(20)
        thai = {1: "๘๐ \nพระสุตตันตปิฎก อังคุตตรนิกาย ทุกนิบาต \n[๑. ปฐม\nข้อความ"}
        drafts = {1: "80\nSutta Piṭaka Aṅguttaranikāya Ekaka-Duka-Tikanipāta\n[1. Paṭhama\nText"}
        book_qa.check_nipata_header(report, drafts, thai)
        start, end, new, *_ = report.repairs[1][0]
        self.assertEqual(drafts[1][start:end], "Ekaka-Duka-Tikanipāta")
        self.assertEqual(new, "Dukanipāta")

    def test_a_header_that_already_names_the_nipata_is_left_alone(self) -> None:
        import book_qa

        report = book_qa.Report(20)
        thai = {1: "๘๐ \nพระสุตตันตปิฎก อังคุตตรนิกาย ทุกนิบาต \n[๑. ปฐม"}
        drafts = {1: "80\nSutta Piṭaka Aṅguttaranikāya Dukanipāta\n[1. Paṭhama"}
        book_qa.check_nipata_header(report, drafts, thai)
        self.assertEqual(report.repairs, {})


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
import unittest
from unittest import mock
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lean_prompt import build_lean_prompt, relevant_glossary  # noqa: E402
from translation_package import TranslationPackage  # noqa: E402
from translation_prompt import configured_glossary  # noqa: E402


def package(thai: str) -> TranslationPackage:
    return TranslationPackage(
        pdf_page=1,
        status="ready",
        source_thai=thai,
        structure=None,
        supporting_references=(),
        reference_support="none",
        mapping_status="unknown",
        separated_context=None,
        conditions=(),
    )


class RelevantGlossaryTests(unittest.TestCase):
    def test_only_entries_on_the_page_are_kept_in_glossary_order(self) -> None:
        glossary = (("พระพุทธเจ้า", "the Buddha"), ("ตถาคต", "Tathāgata"), ("นิพพาน", "Nibbāna"))
        kept = relevant_glossary(glossary, "นิพพาน และ พระพุทธเจ้า")
        self.assertEqual(kept, (("พระพุทธเจ้า", "the Buddha"), ("นิพพาน", "Nibbāna")))

    def test_a_term_wrapped_onto_a_second_line_is_still_found(self) -> None:
        glossary = (("พระผู้มีพระภาค", "the Blessed One"),)
        self.assertEqual(relevant_glossary(glossary, "พระผู้มี\nพระภาค"), glossary)
        self.assertEqual(relevant_glossary(glossary, "พระผู้มี พระภาค"), glossary)

    def test_the_prompt_changes_only_by_the_glossary_lines(self) -> None:
        thai = "ภิกษุทั้งหลาย ตถาคต"
        full = build_lean_prompt(package(thai))
        lean = build_lean_prompt(package(thai), only_relevant_glossary=True)
        self.assertEqual(full.system_prompt, lean.system_prompt)
        dropped = {f"{t} = {e}" for t, e in set(full.glossary) - set(lean.glossary)}
        self.assertTrue(dropped)
        expected = "\n".join(line for line in full.user_prompt.split("\n") if line not in dropped)
        self.assertEqual(lean.user_prompt, expected)
        for thai_term, english in lean.glossary:
            self.assertIn(f"{thai_term} = {english}", lean.user_prompt)

    def test_a_page_with_no_listed_term_does_not_claim_there_is_no_glossary(self) -> None:
        with mock.patch("lean_prompt.core_terms", return_value=frozenset()):
            lean = build_lean_prompt(package("ข้อความที่ไม่มีคำศัพท์"), only_relevant_glossary=True)
        self.assertEqual(lean.glossary, ())
        self.assertNotIn("No project glossary", lean.user_prompt)
        self.assertNotIn("Glossary:", lean.user_prompt)

    def test_a_term_written_without_its_honorific_still_finds_the_entry(self) -> None:
        glossary = (("พระธรรมวินัย", "the Dhamma and the Vinaya"), ("พระสงฆ์", "the Saṅgha"), ("พระธรรม", "the Dhamma"))
        kept = relevant_glossary(glossary, "ในธรรมวินัยนี้ สงฆ์")
        self.assertIn(("พระธรรมวินัย", "the Dhamma and the Vinaya"), kept)
        self.assertIn(("พระสงฆ์", "the Saṅgha"), kept)

    def test_a_page_naming_a_sutta_sees_a_few_listed_sutta_names(self) -> None:
        glossary = tuple((f"ก{i}สูตร", f"the K{i} Sutta") for i in range(6)) + (("อื่น", "other"),)
        kept = relevant_glossary(glossary, "เรื่องหนึ่งสูตร")
        self.assertEqual([t for t, _ in kept], [f"ก{i}สูตร" for i in range(3)])
        self.assertEqual(relevant_glossary(glossary, "ไม่มี"), ())

    def test_the_common_core_terms_are_always_kept(self) -> None:
        glossary = (("ภิกษุ", "bhikkhu"), ("นิพพาน", "Nibbāna"))
        self.assertEqual(relevant_glossary(glossary, "ไม่มี", frozenset({"ภิกษุ"})), (("ภิกษุ", "bhikkhu"),))

    def test_the_default_prompt_is_unchanged(self) -> None:
        thai = "ภิกษุ"
        self.assertEqual(build_lean_prompt(package(thai)).glossary, configured_glossary())


if __name__ == "__main__":
    unittest.main()

"""Tests for deterministic Thai-script Pāli → Roman conversion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pali_romanizer import (  # noqa: E402
    normalize_roman_pali,
    normalize_thai_pali,
    romanize_abbreviation_token,
    thai_pali_to_roman,
)


class ThaiPaliRomanizerTests(unittest.TestCase):
    def test_evaṃ_me_sutaṃ_matches_bilara(self) -> None:
        self.assertEqual(thai_pali_to_roman("เอวมฺเม สุตํ"), "evamme sutaṃ")
        self.assertEqual(
            normalize_thai_pali("เอวมฺเม สุตํ"),
            normalize_roman_pali("Evaṁ me sutaṁ—"),
        )

    def test_prefix_vowel_applies_to_cluster(self) -> None:
        self.assertEqual(thai_pali_to_roman("อเมฺหสุ"), "amhesu")
        self.assertEqual(normalize_thai_pali("อเมฺหสุ"), normalize_roman_pali("amhesu"))

    def test_saddhiṃ_uses_thai_iṃ_vowel(self) -> None:
        self.assertEqual(thai_pali_to_roman("สทฺธึ"), "saddhiṃ")
        self.assertEqual(normalize_thai_pali("สทฺธึ"), normalize_roman_pali("saddhiṁ"))

    def test_niggahita_before_velar_matches_ṅ(self) -> None:
        self.assertEqual(
            normalize_thai_pali("ภิกฺขุสํเฆน"),
            normalize_roman_pali("bhikkhusaṅghena"),
        )

    def test_pe_abbreviation(self) -> None:
        self.assertEqual(normalize_thai_pali("ฯเปฯ"), "pe")
        self.assertEqual(normalize_roman_pali("…pe…"), "pe")

    def test_siam_t_matches_bilara_retroflex_t(self) -> None:
        self.assertEqual(
            normalize_thai_pali("มนสากต"),
            normalize_roman_pali("manasākaṭa"),
        )

    def test_a_dotted_abbreviation_keeps_its_dots(self) -> None:
        self.assertEqual(romanize_abbreviation_token("ที.สี.อ."), "Dī.Sī.A.")
        self.assertEqual(romanize_abbreviation_token("องฺ.ติก"), "Aṅ.Tika")
        self.assertEqual(romanize_abbreviation_token("องฺ.จตุกฺก."), "Aṅ.Catukka.")
        self.assertEqual(romanize_abbreviation_token("ขุ.พุทฺธ."), "Khu.Buddha.")
        self.assertEqual(romanize_abbreviation_token("ที.สี.ฏีกา (อภินว)"), "Dī.Sī.Ṭīkā (Abhinava)")

    def test_colophon_matches_bilara(self) -> None:
        self.assertEqual(
            normalize_thai_pali("พฺรหฺมชาลสุตฺตํ ปฐมํ นิฏฺฐิตํ"),
            normalize_roman_pali("Brahmajālasuttaṁ paṭhamaṁ niṭṭhitaṁ."),
        )


if __name__ == "__main__":
    unittest.main()

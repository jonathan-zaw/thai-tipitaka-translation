"""Deterministic Thai-script Pāli → Roman Pāli conversion.

This is an exact script conversion for matching local Siam-edition text
against Bilara Mahāsaṅgīti Roman Pāli. It is not semantic search.
"""

from __future__ import annotations

import re
import unicodedata


CONSONANTS: dict[str, str] = {
    "ก": "k",
    "ข": "kh",
    "ค": "g",
    "ฆ": "gh",
    "ง": "ṅ",
    "จ": "c",
    "ฉ": "ch",
    "ช": "j",
    "ฌ": "jh",
    "ญ": "ñ",
    "ฏ": "ṭ",
    "ฐ": "ṭh",
    "ฑ": "ḍ",
    "ฒ": "ḍh",
    "ณ": "ṇ",
    "ต": "t",
    "ถ": "th",
    "ท": "d",
    "ธ": "dh",
    "น": "n",
    "ป": "p",
    "ผ": "ph",
    "พ": "b",
    "ภ": "bh",
    "ม": "m",
    "ย": "y",
    "ร": "r",
    "ล": "l",
    "ว": "v",
    "ส": "s",
    "ห": "h",
    "ฬ": "ḷ",
    "อ": "",
}

# Marks that follow a consonant. ึ is Siam-edition iṃ (niggahita after i).
VOWEL_AFTER: dict[str, str] = {
    "า": "ā",
    "ิ": "i",
    "ี": "ī",
    "ุ": "u",
    "ู": "ū",
    "ํ": "ṃ",
    "ะ": "a",
    "ึ": "iṃ",
}

VOWEL_BEFORE: dict[str, str] = {
    "เ": "e",
    "โ": "o",
}

VIRAMA = "ฺ"

_NON_LETTER_RE = re.compile(r"[^a-zāīūṅñṇṭḍḷṃ]")


def thai_pali_to_roman(text: str | None) -> str:
    """Convert Thai-script Pāli to Roman Pāli.

    Prefix vowels เ/โ apply to the last consonant of a ฺ-killed cluster, so
    อเมฺหสุ becomes amhesu rather than amehasu. ฯเปฯ becomes ``pe``.
    """
    if not text:
        return ""

    out: list[str] = []
    chars = list(text)
    length = len(chars)
    index = 0

    while index < length:
        char = chars[index]
        if char in VOWEL_BEFORE:
            vowel = VOWEL_BEFORE[char]
            index += 1
            consumed = False
            while index < length and chars[index] in CONSONANTS:
                consonant = CONSONANTS[chars[index]]
                index += 1
                if index < length and chars[index] == VIRAMA:
                    out.append(consonant)
                    index += 1
                    continue
                extras = ""
                while index < length and chars[index] in VOWEL_AFTER:
                    extras += VOWEL_AFTER[chars[index]]
                    index += 1
                out.append(consonant + vowel + extras)
                consumed = True
                break
            if not consumed:
                out.append(vowel)
            continue

        if char in CONSONANTS:
            consonant = CONSONANTS[char]
            index += 1
            if index < length and chars[index] == VIRAMA:
                out.append(consonant)
                index += 1
                continue
            vowel = "a"
            extras = ""
            while index < length and chars[index] in VOWEL_AFTER:
                mark = VOWEL_AFTER[chars[index]]
                if mark == "iṃ":
                    if vowel == "a":
                        vowel = "i"
                    extras += "ṃ"
                elif vowel == "a" and mark in "āiīuū":
                    vowel = mark
                elif mark == "ṃ":
                    extras += "ṃ"
                else:
                    extras += mark
                index += 1
            out.append(consonant + vowel + extras)
            continue

        if char == "ฯ" or char.isspace():
            out.append(" ")
            index += 1
            continue

        if char.isascii() and char.isalpha():
            out.append(char)
            index += 1
            continue

        if char in "āīūṅñṭḍṇḷṃṁ":
            out.append(char)
            index += 1
            continue

        index += 1

    return "".join(out)


def apply_niggahita_assimilation(text: str) -> str:
    """Fold ṃ/ṁ into the following consonant the way Pāli sandhi does."""
    text = text.replace("ṃ", "m").replace("ṁ", "m")
    text = re.sub(r"m([kg])", r"ṅ\1", text)
    text = re.sub(r"m([cj])", r"ñ\1", text)
    text = re.sub(r"m([ṭḍ])", r"ṇ\1", text)
    text = re.sub(r"m([tdn])", r"n\1", text)
    text = re.sub(r"m([pbm])", r"m\1", text)
    return re.sub(r"my", "ñy", text)


def normalize_roman_pali(text: str | None) -> str:
    """Lowercase, unify niggahita, and drop punctuation/spaces for exact compare."""
    if not text:
        return ""
    text = text.lower().replace("ṁ", "ṃ").replace("ŋ", "ṃ")
    text = unicodedata.normalize("NFC", text)
    text = _NON_LETTER_RE.sub("", text)
    text = apply_niggahita_assimilation(text)
    # Siam and Mahāsaṅgīti sometimes differ only on retroflex t/d.
    return text.replace("ṭ", "t").replace("ḍ", "d")


def normalize_thai_pali(text: str | None) -> str:
    """Thai-script Pāli → normalized Roman letters for exact matching."""
    return normalize_roman_pali(thai_pali_to_roman(text))


def romanize_abbreviation_token(text: str) -> str:
    """Romanize a printed abbreviation and keep its dots.

    ``ที.สี.อ.`` becomes ``Dī.Sī.A.``. Each piece is the Roman form of
    the letters actually printed. A description is not copied into the
    token, and a mark such as a dot, a comma, or a bracket stays.
    """
    if not text:
        return ""
    parts: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        roman = thai_pali_to_roman("".join(buf))
        if roman:
            roman = roman[0].upper() + roman[1:]
        parts.append(roman)
        buf.clear()

    for char in text:
        if _is_thai_pali_letter(char):
            buf.append(char)
        else:
            flush()
            parts.append(char)
    flush()
    return "".join(parts)


def _is_thai_pali_letter(char: str) -> bool:
    """A Thai letter or vowel sign. Digits stay, so the page can map them later."""
    code = ord(char)
    return 0x0E01 <= code <= 0x0E3A or 0x0E40 <= code <= 0x0E4E

"""Configurable renderings for words that recur on contents pages.

The default list is shared by every contents page. A caller can pass
another list. Nothing here selects a PDF page or translates a line.
"""

from __future__ import annotations

from buddhist_terminology import BUDDHIST_TERMINOLOGY


ContentsGlossary = tuple[tuple[str, str], ...]

# Cited from the local Sujato English, not invented here:
# มูลเหตุที่ — DN 1, dn1:1.31.12, "This is the first ground".
# ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ — DN 2, dn2:18.1, "the doctrine of inaction".
# A glossary word does not certify the meaning of a whole line.
DEFAULT_CONTENTS_GLOSSARY: ContentsGlossary = (
    ("วัฏฏะ", "the round of rebirth"),
    ("ความเป็นสมณะ", "the ascetic life"),
    ("จูฬศีล", "the shorter section on virtue"),
    ("มัชฌิมศีล", "the intermediate section on virtue"),
    ("ศีล", "virtue"),
    ("อัตตา", "self"),
    ("ครู", "Teacher"),
    ("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ", "the doctrine of inaction"),
    ("มูลเหตุที่", "ground"),
)


def contents_glossary(terms: ContentsGlossary | None = None) -> ContentsGlossary:
    """Return the default list, or the list the caller supplied."""
    if terms is None:
        return DEFAULT_CONTENTS_GLOSSARY
    if not isinstance(terms, tuple):
        raise TypeError("A contents glossary is a tuple of Thai and English pairs")
    for item in terms:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
            or not item[0].strip()
            or not item[1].strip()
        ):
            raise TypeError("Each glossary entry needs a Thai word and an English rendering")
    return terms


def terms_for_text(text: str) -> ContentsGlossary:
    """Contents terms plus scripture terms that this page actually prints.

    A longer phrase wins over a shorter one that occurs only inside it.
    A name that the page already defines with an equals sign is left to
    that printed gloss. The same text always returns the same list.
    """
    combined: list[tuple[str, str]] = []
    seen: set[str] = set()
    for thai, english in DEFAULT_CONTENTS_GLOSSARY + BUDDHIST_TERMINOLOGY:
        if thai in seen or thai not in text:
            continue
        seen.add(thai)
        combined.append((thai, english))
    default_terms = {thai for thai, _english in DEFAULT_CONTENTS_GLOSSARY}
    combined.sort(key=lambda item: len(item[0]), reverse=True)
    kept: list[tuple[str, str]] = []
    longer: list[str] = []
    for thai, english in combined:
        borrowed = thai not in default_terms
        if borrowed and (_defined_by_equals(thai, text) or _only_inside_longer(thai, text, longer)):
            continue
        kept.append((thai, english))
        longer.append(thai)
    return tuple(kept)


def _defined_by_equals(thai: str, text: str) -> bool:
    for line in text.splitlines():
        left, separator, _right = line.partition("=")
        if separator and left.strip() == thai:
            return True
    return False


def _only_inside_longer(thai: str, text: str, longer_terms: list[str]) -> bool:
    masked = text
    for longer in longer_terms:
        if len(longer) > len(thai) and thai in longer:
            masked = masked.replace(longer, " " * len(longer))
    return thai in text and thai not in masked

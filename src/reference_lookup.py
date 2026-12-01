"""Exact local reference lookup. This module does not embed text or call a model.

A hit is an exact glossary word or an exact segment id supplied by the
caller. A nearby or similar passage is not a match. Nothing returned
here certifies the meaning of a whole line.
"""

from __future__ import annotations

from typing import Mapping

from contents_glossary import DEFAULT_CONTENTS_GLOSSARY, ContentsGlossary, contents_glossary
from nonscripture_package import REVIEW_PHRASES


def explain_terms(text: str, glossary: ContentsGlossary | None = None) -> list[dict[str, object]]:
    """Record glossary hits and review phrases that occur in ``text``.

    Review phrases stay unapproved even when surrounding words have glossary
    entries. No English is invented for a phrase that is absent from the
    glossary.
    """
    selected = contents_glossary(glossary)
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    for thai, english in _longest_first(selected):
        if thai not in text or thai in seen:
            continue
        seen.add(thai)
        records.append(
            {
                "thai": thai,
                "approved_english": english,
                "provenance": "contents_glossary",
                "exact_term": True,
                "semantic_similarity_used": False,
                "certifies_sentence_meaning": False,
                "human_review": True,
            }
        )
    for phrase in REVIEW_PHRASES:
        if phrase not in text or phrase in seen:
            continue
        records.append(
            {
                "thai": phrase,
                "approved_english": None,
                "provenance": "none",
                "exact_term": False,
                "semantic_similarity_used": False,
                "certifies_sentence_meaning": False,
                "human_review": True,
                "reason": "No approved English for this phrase is stored in the local glossary or segment index.",
            }
        )
    return records


def lookup_segment(segment_id: str, segments: Mapping[str, str]) -> dict[str, object]:
    """Return one segment only when ``segment_id`` is an exact key."""
    if not isinstance(segment_id, str) or not segment_id:
        raise ValueError("A segment lookup needs an exact segment id")
    if segment_id not in segments:
        return {
            "segment_id": segment_id,
            "found": False,
            "english": None,
            "provenance": "exact_segment_id",
            "semantic_similarity_used": False,
            "certifies_sentence_meaning": False,
        }
    return {
        "segment_id": segment_id,
        "found": True,
        "english": segments[segment_id],
        "provenance": "exact_segment_id",
        "semantic_similarity_used": False,
        "certifies_sentence_meaning": False,
    }


def glossary_defines(phrase: str, glossary: ContentsGlossary | None = None) -> bool:
    """True only when the whole phrase is itself a glossary entry."""
    selected = contents_glossary(glossary) if glossary is not None else DEFAULT_CONTENTS_GLOSSARY
    return any(thai == phrase for thai, _english in selected)


def _longest_first(glossary: ContentsGlossary) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(glossary, key=lambda item: len(item[0]), reverse=True))

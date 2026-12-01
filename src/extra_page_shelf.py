"""Accepted extra-page terms for a local lookup.

The shelf stores Thai words and short examples whose English has been
accepted. A recall tries the printed spelling first, then the same
spelling with whitespace removed. A character-pair vector is used only
to compare a whole whitespace-separated word whose length is within one
character of an accepted term. The vector is computed here. It does not
call an embedding API or a language model, and it does not slide through
the middle of a longer word.

A similar spelling is a reminder. It is not an exact glossary entry and
it does not certify the meaning of a line. Scripture segment ids are not
shelf entries.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from contents_glossary import DEFAULT_CONTENTS_GLOSSARY, ContentsGlossary


TERM = "term"
EXAMPLE = "example"
EXACT = "exact"
NORMALIZED = "normalized"
SIMILAR = "similar"
_KINDS = frozenset({TERM, EXAMPLE})
_SIMILARITY_THRESHOLD = 0.80
_SIMILAR_LIMIT = 5
VOLUME_9_SHELF_SOURCE = "volume-9 contents glossary"

SIMILAR_HEADING = "SIMILAR APPROVED TERMS"
EXAMPLE_HEADING = "ACCEPTED EXAMPLES"


@dataclass(frozen=True)
class ShelfEntry:
    """One accepted Thai string and its English."""

    thai: str
    english: str
    kind: str
    source: str

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError("A shelf entry is a term or a short example")
        if not self.thai.strip() or not self.english.strip() or not self.source.strip():
            raise ValueError("A shelf entry needs Thai, English, and a source")


@dataclass(frozen=True)
class ShelfRecall:
    """One shelf hit for an extra page.

    ``certifies_sentence_meaning`` stays false. A similar hit has not
    matched the printed spelling.
    """

    thai: str
    english: str
    kind: str
    source: str
    match: str
    score: float
    semantic_similarity_used: bool
    certifies_sentence_meaning: bool = False

    def __post_init__(self) -> None:
        if self.certifies_sentence_meaning:
            raise ValueError("A shelf recall does not certify a sentence")
        if self.match == SIMILAR and not self.semantic_similarity_used:
            raise ValueError("A similar recall records that the vector was used")
        if self.match in {EXACT, NORMALIZED} and self.semantic_similarity_used:
            raise ValueError("An exact or whitespace recall does not use the vector")


class ExtraPageShelf:
    """In-memory shelf. Unaccepted English cannot be added."""

    def __init__(self) -> None:
        self._entries: list[ShelfEntry] = []
        self._vectors: list[Counter[str]] = []

    def add(
        self,
        thai: str,
        english: str,
        *,
        kind: str,
        source: str,
        accepted: bool,
    ) -> ShelfEntry:
        if accepted is not True:
            raise ValueError("Only accepted English can go on the shelf")
        entry = ShelfEntry(thai=thai.strip(), english=english.strip(), kind=kind, source=source.strip())
        if any(saved.thai == entry.thai and saved.kind == entry.kind for saved in self._entries):
            raise ValueError("That Thai shelf entry is already stored")
        self._entries.append(entry)
        self._vectors.append(_ngrams(entry.thai))
        return entry

    @property
    def entries(self) -> tuple[ShelfEntry, ...]:
        return tuple(self._entries)

    def recall(self, text: str) -> tuple[ShelfRecall, ...]:
        """Return accepted reminders found in ``text``.

        Exact and whitespace-normalized hits come first, longest Thai
        first. Similar hits are terms only, capped, and sorted by score.
        """
        if not text:
            return ()
        compact_text = _compact(text)
        found: list[ShelfRecall] = []
        similar: list[ShelfRecall] = []
        for entry, vector in zip(self._entries, self._vectors):
            match = _literal_match(entry.thai, text, compact_text)
            if match is not None:
                found.append(_recall(entry, match, score=1.0, semantic_similarity_used=False))
                continue
            if entry.kind != TERM:
                continue
            score = _best_word_score(text, _compact(entry.thai), vector)
            if score < _SIMILARITY_THRESHOLD:
                continue
            similar.append(_recall(entry, SIMILAR, score=score, semantic_similarity_used=True))
        found.sort(key=lambda item: len(item.thai), reverse=True)
        similar.sort(key=lambda item: (-item.score, -len(item.thai), item.thai))
        return tuple(found + similar[:_SIMILAR_LIMIT])


def volume9_extra_page_shelf() -> ExtraPageShelf:
    """Shelf for the current book, seeded from its accepted contents glossary.

    Saved drafts are not read. A correction that has not been accepted
    stays off the shelf.
    """
    shelf = ExtraPageShelf()
    for thai, english in DEFAULT_CONTENTS_GLOSSARY:
        shelf.add(thai, english, kind=TERM, source=VOLUME_9_SHELF_SOURCE, accepted=True)
    return shelf


def prompt_shelf_additions(
    text: str,
    shelf: ExtraPageShelf | None,
    glossary: ContentsGlossary,
) -> tuple[ContentsGlossary, tuple[str, ...]]:
    """Return glossary pairs plus reminder lines for one extra page.

    An exact or whitespace hit that is not already in ``glossary`` is
    added to the glossary. A similar spelling stays in the reminder
    lines and is not added as an approved glossary pair. No shelf leaves
    the glossary unchanged and adds no lines.
    """
    if shelf is None:
        return glossary, ()
    recalls = shelf.recall(text)
    have = {thai for thai, _english in glossary}
    added: list[tuple[str, str]] = []
    for recall in recalls:
        if recall.kind != TERM or recall.match not in {EXACT, NORMALIZED} or recall.thai in have:
            continue
        added.append((recall.thai, recall.english))
        have.add(recall.thai)
    return tuple(glossary) + tuple(added), _reminder_lines(recalls)


def _reminder_lines(recalls: tuple[ShelfRecall, ...]) -> tuple[str, ...]:
    examples = [item for item in recalls if item.kind == EXAMPLE and item.match in {EXACT, NORMALIZED}]
    similar = [item for item in recalls if item.match == SIMILAR]
    lines: list[str] = []
    if examples:
        lines.extend(
            (
                "",
                EXAMPLE_HEADING,
                "These accepted examples repeat words already approved on an extra page.",
                "They are reminders. An example does not certify the meaning of this line.",
            )
        )
        for item in examples:
            lines.append(f"{item.thai} = {item.english}")
    if similar:
        lines.extend(
            (
                "",
                SIMILAR_HEADING,
                "These accepted terms are spelled close to words on this page. They are not exact matches.",
                "Do not copy the English unless the Thai word is the same word.",
                "A similar term does not certify the meaning of the line.",
            )
        )
        for item in similar:
            lines.append(f"{item.thai} = {item.english}")
    return tuple(lines)


def _recall(entry: ShelfEntry, match: str, *, score: float, semantic_similarity_used: bool) -> ShelfRecall:
    return ShelfRecall(
        thai=entry.thai,
        english=entry.english,
        kind=entry.kind,
        source=entry.source,
        match=match,
        score=score,
        semantic_similarity_used=semantic_similarity_used,
    )


def _literal_match(thai: str, text: str, compact_text: str) -> str | None:
    if thai in text:
        return EXACT
    compact_thai = _compact(thai)
    if compact_thai and compact_thai in compact_text:
        return NORMALIZED
    return None


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _ngrams(text: str) -> Counter[str]:
    compact = _compact(text)
    if len(compact) < 2:
        return Counter([compact] if compact else [])
    return Counter(compact[index : index + 2] for index in range(len(compact) - 1))


def _best_word_score(text: str, compact_term: str, term_vector: Counter[str]) -> float:
    """Score whole words, not a slice taken from the middle of a word."""
    if len(compact_term) < 2 or not term_vector:
        return 0.0
    parts = [part for part in re.split(r"\s+", text) if part]
    candidates = list(parts)
    candidates.extend(left + right for left, right in zip(parts, parts[1:]))
    best = 0.0
    for candidate in candidates:
        compact = _compact(candidate)
        if compact == compact_term or abs(len(compact) - len(compact_term)) > 1:
            continue
        score = _cosine(term_vector, _ngrams(compact))
        if score > best:
            best = score
    return best


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[token] * right[token] for token in left if token in right)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)

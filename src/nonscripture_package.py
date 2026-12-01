"""Review packages for non-scripture layouts other than confirmed contents.

Confirmed contents pages stay on ``build_contents_package``. This module
does not open a PDF, call a model, or invent a missing relationship.
A paired entry is created only from a confirmed index, abbreviation, or
committee relationship. Every other review keeps its source lines
unresolved, in source order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from page_relationships import (
    ABBREVIATION_HAS_DESCRIPTION,
    ABBREVIATIONS,
    COMMITTEE,
    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
    CONTENTS,
    INDEX,
    INDEX_TERM_HAS_LOCATORS,
)
from page_strategy import BLANK_STRATEGY, FRONT_MATTER_STRATEGY, StrategyReview
from translation_package import REVIEW_REQUIRED


UNCONFIRMED_CONTENTS = "contents_unconfirmed"
PAIRED_RELATIONSHIPS = {
    INDEX: INDEX_TERM_HAS_LOCATORS,
    ABBREVIATIONS: ABBREVIATION_HAS_DESCRIPTION,
    COMMITTEE: COMMITTEE_MEMBER_HAS_ATTRIBUTE,
}
# Phrases with no cited English stay here. The two contents phrases that
# now have Sujato renderings live in the contents glossary instead.
REVIEW_PHRASES: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReviewLine:
    """One source line that is not part of a confirmed pair."""

    line_id: str
    text: str


@dataclass(frozen=True)
class NonScriptureEntry:
    """One confirmed source line plus the locator or attribute lines beside it."""

    kind: str
    source_line_id: str
    source_text: str
    related_line_ids: tuple[str, ...]
    related_texts: tuple[str, ...]
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.source_line_id in self.related_line_ids:
            raise ValueError("An entry cannot use one line as both source and related text")
        if not self.related_texts or len(self.related_texts) < len(self.related_line_ids):
            raise ValueError("An entry needs each related line's text")
        if not self.evidence:
            raise ValueError("An entry needs the relationship evidence")


@dataclass(frozen=True)
class NonScripturePackage:
    """Structured non-scripture page. The structure check is not a translation.

    ``certifies_semantic_accuracy`` stays false. No English is stored.
    """

    kind: str
    status: str
    confirmed: bool
    entries: tuple[NonScriptureEntry, ...]
    unresolved_lines: tuple[ReviewLine, ...]
    source_line_ids: tuple[str, ...]
    notes: tuple[str, ...]
    human_review_phrases: tuple[str, ...] = ()
    continuation_line_ids: tuple[str, ...] = ()
    certifies_semantic_accuracy: bool = False

    def __post_init__(self) -> None:
        if self.status != REVIEW_REQUIRED:
            raise ValueError("A non-scripture package stays review_required")
        if self.certifies_semantic_accuracy:
            raise ValueError("A non-scripture package does not certify translation accuracy")
        if self.confirmed and self.kind not in PAIRED_RELATIONSHIPS:
            raise ValueError("Only a confirmed paired layout can confirm a non-scripture package")
        if not self.confirmed and self.entries:
            raise ValueError("An unconfirmed package cannot invent paired entries")
        entry_ids = [
            line_id
            for entry in self.entries
            for line_id in (entry.source_line_id, *entry.related_line_ids)
        ]
        unresolved_ids = [line.line_id for line in self.unresolved_lines]
        combined = entry_ids + unresolved_ids
        if len(combined) != len(set(combined)):
            raise ValueError("A source line appears more than once")
        if len(self.source_line_ids) != len(set(self.source_line_ids)):
            raise ValueError("A source line id is repeated")
        if set(combined) != set(self.source_line_ids):
            raise ValueError("The package does not account for every source line")
        unresolved_ids = {line.line_id for line in self.unresolved_lines}
        if any(line_id not in unresolved_ids for line_id in self.continuation_line_ids):
            raise ValueError("A continuation locator is not an unresolved source line")

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "confirmed": self.confirmed,
            "certifies_semantic_accuracy": self.certifies_semantic_accuracy,
            "human_review_phrases": list(self.human_review_phrases),
            "continuation_line_ids": list(self.continuation_line_ids),
            "entries": [
                {
                    "kind": entry.kind,
                    "source_line_id": entry.source_line_id,
                    "source_text": entry.source_text,
                    "related_line_ids": list(entry.related_line_ids),
                    "related_texts": list(entry.related_texts),
                    "evidence": list(entry.evidence),
                }
                for entry in self.entries
            ],
            "unresolved_lines": [
                {"line_id": line.line_id, "text": line.text}
                for line in self.unresolved_lines
            ],
            "source_line_ids": list(self.source_line_ids),
            "notes": list(self.notes),
        }


def build_nonscripture_package(review: StrategyReview) -> NonScripturePackage:
    """Turn one non-contents review into entries and unresolved lines.

    Confirmed contents is refused so that path keeps its own schema.
    """
    if not isinstance(review, StrategyReview):
        raise TypeError("A non-scripture package is built from a strategy review")
    if review.strategy == CONTENTS and review.confirmed:
        raise ValueError("Confirmed contents uses the contents package")
    phrases = _phrases(review)
    if review.strategy in PAIRED_RELATIONSHIPS and review.confirmed:
        return _paired_package(review, phrases)
    kind = _unresolved_kind(review)
    lines = tuple(ReviewLine(line.line_id, line.text) for line in review.source_lines)
    return NonScripturePackage(
        kind=kind,
        status=REVIEW_REQUIRED,
        confirmed=False,
        entries=(),
        unresolved_lines=lines,
        source_line_ids=tuple(line.line_id for line in review.source_lines),
        notes=tuple(review.notes),
        human_review_phrases=phrases,
        continuation_line_ids=tuple(review.continuation_line_ids),
    )


def _paired_package(review: StrategyReview, phrases: tuple[str, ...]) -> NonScripturePackage:
    expected = PAIRED_RELATIONSHIPS[review.strategy]
    by_id = {line.line_id: line for line in review.source_lines}
    unresolved_ids = set(review.unresolved_line_ids)
    grouped: dict[str, list[str]] = {}
    inline: dict[str, list[str]] = {}
    evidence: dict[str, tuple[str, ...]] = {}
    order: list[str] = []
    for item in review.relationships:
        if item.relationship_type != expected:
            raise ValueError("A paired package received a relationship from another layout")
        if item.source_line_id not in by_id:
            raise ValueError("A relationship cites a missing source line")
        for related in item.related_line_ids:
            if related not in by_id:
                raise ValueError("A relationship cites a missing related line")
            if related in unresolved_ids or item.source_line_id in unresolved_ids:
                raise ValueError("A paired line is also unresolved")
        if item.inline_related_texts and item.source_line_id in unresolved_ids:
            raise ValueError("A paired line is also unresolved")
        if item.source_line_id not in grouped:
            grouped[item.source_line_id] = []
            evidence[item.source_line_id] = tuple(item.evidence)
            order.append(item.source_line_id)
        elif evidence[item.source_line_id] != tuple(item.evidence):
            evidence[item.source_line_id] = tuple(dict.fromkeys((*evidence[item.source_line_id], *item.evidence)))
        inline.setdefault(item.source_line_id, []).extend(item.inline_related_texts)
        for related in item.related_line_ids:
            if related in grouped[item.source_line_id] or related == item.source_line_id:
                raise ValueError("A source line is used by more than one pair")
            if any(related in values for values in grouped.values()):
                raise ValueError("A source line is used by more than one pair")
            grouped[item.source_line_id].append(related)
    if not order:
        raise ValueError("A confirmed paired layout has no relationships")
    entries = tuple(
        NonScriptureEntry(
            kind=expected,
            source_line_id=source_id,
            source_text=by_id[source_id].text,
            related_line_ids=tuple(grouped[source_id]),
            related_texts=tuple(by_id[line_id].text for line_id in grouped[source_id])
            + tuple(inline.get(source_id, ())),
            evidence=evidence[source_id],
        )
        for source_id in order
    )
    used = {
        line_id
        for entry in entries
        for line_id in (entry.source_line_id, *entry.related_line_ids)
    }
    unresolved = tuple(
        ReviewLine(line.line_id, line.text)
        for line in review.source_lines
        if line.line_id not in used
    )
    return NonScripturePackage(
        kind=review.strategy,
        status=REVIEW_REQUIRED,
        confirmed=True,
        entries=entries,
        unresolved_lines=unresolved,
        source_line_ids=tuple(line.line_id for line in review.source_lines),
        notes=tuple(review.notes),
        human_review_phrases=phrases,
        continuation_line_ids=tuple(
            line_id for line_id in review.continuation_line_ids if line_id in {line.line_id for line in unresolved}
        ),
    )


def _unresolved_kind(review: StrategyReview) -> str:
    if review.strategy == CONTENTS:
        return UNCONFIRMED_CONTENTS
    if review.strategy == FRONT_MATTER_STRATEGY:
        return FRONT_MATTER_STRATEGY
    if review.strategy == BLANK_STRATEGY:
        return BLANK_STRATEGY
    if review.strategy in PAIRED_RELATIONSHIPS and not review.confirmed:
        return f"{review.strategy}_unconfirmed"
    return review.strategy


def _phrases(review: StrategyReview) -> tuple[str, ...]:
    blob = "\n".join(line.text for line in review.source_lines)
    return tuple(phrase for phrase in REVIEW_PHRASES if phrase in blob)

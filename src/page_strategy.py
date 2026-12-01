"""Choose the sutta package path or a non-sutta review record.

The decision reads the classifier category and the relationship pattern.
``pdf_page`` is forwarded to the existing package builder and is not used
to choose a strategy. This module does not open a PDF, detect sutta
structure, build a prompt, translate, or write a file.

Selection order:

1. Canonical scripture returns the existing translation package.
2. A confirmed relationship pattern returns that review strategy.
3. Front matter, a chart, then a blank page.
4. A contents classification without a confirmed contents pattern
   returns an unconfirmed contents review.
5. Anything else is unrecognized.

A confirmed pattern is copied through. Relationships on an unconfirmed
or unrecognized layout are not adopted. When a non-canonical category
disagrees with a confirmed pattern, the pattern selects the strategy and
the note records the classifier category.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from page_classifier import BLANK, CANONICAL, CHART, FRONT_MATTER, INDEX, OTHER, TOC
from page_relationships import (
    ABBREVIATIONS,
    COMMITTEE,
    CONTENTS,
    INDEX as INDEX_PATTERN,
    UNRECOGNIZED,
    UNRESOLVED,
    LayoutRelationship,
    PageRelationships,
    SourceLineRecord,
)
from translation_package import (
    REVIEW_REQUIRED,
    TranslationPackage,
    assemble_translation_package,
)


FRONT_MATTER_STRATEGY = "front_matter"
BLANK_STRATEGY = "blank"
CHART_STRATEGY = "chart"

_CONFIRMED_PATTERNS = frozenset({CONTENTS, ABBREVIATIONS, INDEX_PATTERN, COMMITTEE})
_KNOWN_CATEGORIES = frozenset({CANONICAL, FRONT_MATTER, TOC, INDEX, BLANK, OTHER, CHART})


@dataclass(frozen=True)
class StrategyReview:
    """A non-sutta page held for review.

    This is not a ``TranslationPackage``. It has no sutta structure,
    English, or prompt.
    """

    strategy: str
    status: str
    confirmed: bool
    classification: Mapping[str, Any] | None
    source_lines: tuple[SourceLineRecord, ...]
    relationships: tuple[LayoutRelationship, ...]
    unresolved_line_ids: tuple[str, ...]
    notes: tuple[str, ...]
    continuation_line_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status != REVIEW_REQUIRED:
            raise ValueError("A non-sutta review record is review_required")
        known = {line.line_id for line in self.source_lines}
        if len(known) != len(self.source_lines):
            raise ValueError("A source line appears more than once")
        if any(line_id not in known for line_id in self.unresolved_line_ids):
            raise ValueError("An unresolved line is not a source line")

    @property
    def unresolved_lines(self) -> tuple[SourceLineRecord, ...]:
        wanted = set(self.unresolved_line_ids)
        return tuple(line for line in self.source_lines if line.line_id in wanted)

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "status": self.status,
            "confirmed": self.confirmed,
            "classification": None if self.classification is None else dict(self.classification),
            "source_lines": [
                {"line_id": line.line_id, "text": line.text, "status": line.status}
                for line in self.source_lines
            ],
            "relationships": [
                {
                    "relationship_type": item.relationship_type,
                    "source_line_id": item.source_line_id,
                    "related_line_ids": list(item.related_line_ids),
                    "inline_related_texts": list(item.inline_related_texts),
                    "evidence": list(item.evidence),
                    "confidence": item.confidence,
                }
                for item in self.relationships
            ],
            "unresolved_line_ids": list(self.unresolved_line_ids),
            "notes": list(self.notes),
            "continuation_line_ids": list(self.continuation_line_ids),
        }


def select_page_strategy(
    pdf_page: int,
    source_thai: str | None,
    context: Mapping[str, Any] | None,
    classification: Mapping[str, Any] | None,
    relationships: PageRelationships | None,
    *,
    previous_thai: str | None = None,
    next_thai: str | None = None,
    use_context_neighbors: bool = True,
    previous_index_term: str | None = None,
) -> TranslationPackage | StrategyReview:
    """Return the existing sutta package, or a non-sutta review record.

    Canonical scripture uses ``assemble_translation_package`` with these
    same arguments. Every other category returns a review record and does
    not build a package.
    """
    category = _category(classification)
    pattern = None if relationships is None else relationships.pattern

    if category == CANONICAL:
        return assemble_translation_package(
            pdf_page,
            source_thai,
            context,
            previous_thai=previous_thai,
            next_thai=next_thai,
            use_context_neighbors=use_context_neighbors,
        )

    if pattern in _CONFIRMED_PATTERNS:
        return _review(
            strategy=pattern,
            confirmed=True,
            classification=classification,
            relationships=relationships,
            keep_relationships=True,
            notes=_confirmed_notes(category, pattern) + _continuation_notes(relationships, previous_index_term),
        )

    if category == FRONT_MATTER:
        return _review(
            strategy=FRONT_MATTER_STRATEGY,
            confirmed=False,
            classification=classification,
            relationships=relationships,
            keep_relationships=False,
            notes=_withheld_notes(relationships),
        )

    if category == CHART:
        return _review(
            strategy=CHART_STRATEGY,
            confirmed=False,
            classification=classification,
            relationships=relationships,
            keep_relationships=False,
            notes=("The page is an editorial chart. Columns come from the source line positions.",),
        )

    if category == BLANK:
        return _review(
            strategy=BLANK_STRATEGY,
            confirmed=False,
            classification=classification,
            relationships=relationships,
            keep_relationships=False,
            notes=_withheld_notes(relationships),
        )

    if category == TOC:
        return _review(
            strategy=CONTENTS,
            confirmed=False,
            classification=classification,
            relationships=relationships,
            keep_relationships=False,
            notes=_unconfirmed_contents_notes(relationships),
        )

    return _review(
        strategy=UNRECOGNIZED,
        confirmed=False,
        classification=classification,
        relationships=relationships,
        keep_relationships=False,
        notes=_unrecognized_notes(category, relationships),
    )


def _review(
    *,
    strategy: str,
    confirmed: bool,
    classification: Mapping[str, Any] | None,
    relationships: PageRelationships | None,
    keep_relationships: bool,
    notes: tuple[str, ...],
) -> StrategyReview:
    source_lines = () if relationships is None else tuple(relationships.source_lines)
    kept = ()
    if keep_relationships and relationships is not None:
        kept = tuple(relationships.relationships)
    unresolved = tuple(line.line_id for line in source_lines if line.status == UNRESOLVED)
    continuation = ()
    if keep_relationships and relationships is not None:
        continuation = tuple(
            line_id for line_id in relationships.continuation_line_ids if line_id in unresolved
        )
    return StrategyReview(
        strategy=strategy,
        status=REVIEW_REQUIRED,
        confirmed=confirmed,
        classification=_copy_classification(classification),
        source_lines=source_lines,
        relationships=kept,
        unresolved_line_ids=unresolved,
        notes=notes,
        continuation_line_ids=continuation,
    )


def _category(classification: Mapping[str, Any] | None) -> str | None:
    if not isinstance(classification, Mapping):
        return None
    category = classification.get("category")
    if isinstance(category, str):
        return category
    return None


def _copy_classification(
    classification: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if classification is None:
        return None
    return MappingProxyType(copy.deepcopy(dict(classification)))


def _continuation_notes(
    relationships: PageRelationships | None,
    previous_index_term: str | None,
) -> tuple[str, ...]:
    if relationships is None or not relationships.continuation_line_ids:
        return ()
    if previous_index_term:
        return (
            "Opening locator lines continue the previous page's index term: "
            f"{previous_index_term}. Copy each locator exactly.",
        )
    return (
        "Opening locator lines continue an index entry from the previous page. "
        "Copy each locator exactly.",
    )


def _confirmed_notes(category: str | None, pattern: str) -> tuple[str, ...]:
    if category == TOC and pattern != CONTENTS:
        return (_disagreement(TOC, pattern),)
    if category == FRONT_MATTER:
        return (_disagreement(FRONT_MATTER, pattern),)
    if category == BLANK:
        return (_disagreement(BLANK, pattern),)
    if category is None:
        return (f"Classification is missing. The confirmed relationship pattern is {pattern}.",)
    if category not in _KNOWN_CATEGORIES:
        return (
            f"Classification category {category!r} is not a known category. "
            f"The confirmed relationship pattern is {pattern}.",
        )
    return ()


def _disagreement(category: str, pattern: str) -> str:
    return (
        f"The classifier category is {category!r}. "
        f"The confirmed relationship pattern is {pattern}."
    )


def _withheld_notes(relationships: PageRelationships | None) -> tuple[str, ...]:
    if relationships is None:
        return ("Relationship evidence is missing, so no links were created.",)
    if relationships.pattern not in {UNRECOGNIZED, *_CONFIRMED_PATTERNS}:
        return (
            f"Relationship pattern {relationships.pattern!r} is not a confirmed layout, "
            "so its relationships were not adopted.",
        )
    if relationships.relationships:
        return ("Relationships were not copied because no confirmed layout pattern applies.",)
    return ()


def _unconfirmed_contents_notes(relationships: PageRelationships | None) -> tuple[str, ...]:
    notes = [
        "The classifier category is table of contents, "
        "and the relationship pattern does not confirm that layout."
    ]
    if relationships is None:
        notes.append("Relationship evidence is missing, so no contents links were created.")
    elif relationships.relationships:
        notes.append("Relationship records were not copied because the contents layout is unconfirmed.")
    return tuple(notes)


def _unrecognized_notes(
    category: str | None,
    relationships: PageRelationships | None,
) -> tuple[str, ...]:
    notes: list[str] = []
    if category is None:
        notes.append("Classification is missing.")
    elif category not in _KNOWN_CATEGORIES:
        notes.append(f"Classification category {category!r} is not a known category.")
    if relationships is None:
        notes.append("Relationship evidence is missing.")
    elif relationships.pattern not in {UNRECOGNIZED, *_CONFIRMED_PATTERNS}:
        notes.append(
            f"Relationship pattern {relationships.pattern!r} is not a confirmed layout, "
            "so its relationships were not adopted."
        )
    elif relationships.relationships:
        notes.append("Relationships on an unrecognized layout were not adopted.")
    if not notes:
        notes.append("No confirmed strategy applies.")
    return tuple(notes)

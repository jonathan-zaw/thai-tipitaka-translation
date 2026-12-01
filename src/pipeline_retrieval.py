"""Deterministic retrieval for one extra page.

Exact and whitespace matches come from the trusted knowledge shelf.
A one-character reminder stays a reminder. Nothing returned here proves
that a translation is correct, and a similarity score is not equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass

from extra_page_shelf import EXAMPLE, EXACT, NORMALIZED, SIMILAR, TERM, ShelfRecall
from pipeline_knowledge import ExampleEntry, GlossaryEntry, TrustedKnowledge


AUTHORITATIVE = "authoritative"
EXAMPLE_ROLE = "example"
REMINDER = "reminder"
INVESTIGATION = "investigation"

NO_APPROVED_ENTRY = "No approved entry was found."


@dataclass(frozen=True)
class RetrievedItem:
    """One retrieved row, still carrying its acceptance and provenance."""

    thai: str
    english: str
    kind: str
    match: str
    role: str
    acceptance_status: str
    source_reference: str
    authoritative: bool
    investigation_required: bool
    provenance_clear: bool
    accepted_at: str | None
    entry_type: str | None
    source_page: str | None
    document_type: str | None
    terminology_refs: tuple[str, ...]
    structure_notes: str
    score: float
    semantic_similarity_used: bool
    certifies_sentence_meaning: bool = False

    def __post_init__(self) -> None:
        if self.certifies_sentence_meaning:
            raise ValueError("A retrieved item does not certify a sentence")
        if self.authoritative and self.role != AUTHORITATIVE:
            raise ValueError("Only an authoritative role is authoritative")
        if self.role == REMINDER and self.authoritative:
            raise ValueError("A near match is not authoritative")
        if self.match == SIMILAR and not self.semantic_similarity_used:
            raise ValueError("A similar recall records that the character vector was used")


@dataclass(frozen=True)
class RetrievalResult:
    """Evidence split by how it may be used in a prompt."""

    authoritative: tuple[RetrievedItem, ...]
    examples: tuple[RetrievedItem, ...]
    reminders: tuple[RetrievedItem, ...]
    investigation: tuple[RetrievedItem, ...]
    no_approved_entry: str | None
    certifies_sentence_meaning: bool = False

    def __post_init__(self) -> None:
        if self.certifies_sentence_meaning:
            raise ValueError("Retrieval does not certify a sentence")


def retrieve(knowledge: TrustedKnowledge, text: str) -> RetrievalResult:
    """Retrieve shelf evidence for ``text``.

    Authoritative rows are exact or whitespace matches of provenance-clear
    accepted terms. Examples are guidance. Reminders are not matches.
    Investigation rows are exact shelf hits whose provenance is incomplete.
    """
    items = classify(knowledge, knowledge.recall(text))
    authoritative = tuple(item for item in items if item.role == AUTHORITATIVE)
    examples = tuple(item for item in items if item.role == EXAMPLE_ROLE)
    reminders = tuple(item for item in items if item.role == REMINDER)
    investigation = tuple(item for item in items if item.role == INVESTIGATION)
    missing = None if authoritative else NO_APPROVED_ENTRY
    return RetrievalResult(
        authoritative=authoritative,
        examples=examples,
        reminders=reminders,
        investigation=investigation,
        no_approved_entry=missing,
    )


def classify(knowledge: TrustedKnowledge, recalls: tuple[ShelfRecall, ...]) -> tuple[RetrievedItem, ...]:
    """Attach provenance to shelf recalls. Near matches stay reminders."""
    items: list[RetrievedItem] = []
    for recall in recalls:
        items.append(_attach(knowledge, recall))
    return tuple(items)


def _attach(knowledge: TrustedKnowledge, recall: ShelfRecall) -> RetrievedItem:
    if recall.kind == TERM:
        entry = knowledge.glossary_by_thai(recall.thai)
        if entry is None:
            raise KeyError(f"Shelf term {recall.thai!r} is not in the knowledge store")
        return _from_glossary(entry, recall)
    entry = knowledge.example_by_thai(recall.thai)
    if entry is None:
        raise KeyError(f"Shelf example {recall.thai!r} is not in the knowledge store")
    return _from_example(entry, recall)


def _from_glossary(entry: GlossaryEntry, recall: ShelfRecall) -> RetrievedItem:
    if recall.match == SIMILAR or recall.kind != TERM:
        role = REMINDER
        authoritative = False
    elif entry.authoritative and recall.match in {EXACT, NORMALIZED}:
        role = AUTHORITATIVE
        authoritative = True
    else:
        role = INVESTIGATION
        authoritative = False
    return RetrievedItem(
        thai=entry.thai,
        english=entry.english,
        kind=TERM,
        match=recall.match,
        role=role,
        acceptance_status=entry.acceptance_status,
        source_reference=entry.source_reference,
        authoritative=authoritative,
        investigation_required=entry.investigation_required,
        provenance_clear=entry.provenance_clear,
        accepted_at=entry.accepted_at,
        entry_type=entry.entry_type,
        source_page=None,
        document_type=None,
        terminology_refs=(),
        structure_notes="",
        score=recall.score,
        semantic_similarity_used=recall.semantic_similarity_used,
    )


def _from_example(entry: ExampleEntry, recall: ShelfRecall) -> RetrievedItem:
    role = EXAMPLE_ROLE if recall.match in {EXACT, NORMALIZED} else REMINDER
    return RetrievedItem(
        thai=entry.thai,
        english=entry.english,
        kind=EXAMPLE,
        match=recall.match,
        role=role,
        acceptance_status=entry.acceptance_status,
        source_reference=entry.source_reference,
        authoritative=False,
        investigation_required=entry.investigation_required,
        provenance_clear=entry.provenance_clear,
        accepted_at=entry.accepted_at,
        entry_type=None,
        source_page=entry.source_page,
        document_type=entry.document_type,
        terminology_refs=entry.terminology_refs,
        structure_notes=entry.structure_notes,
        score=recall.score,
        semantic_similarity_used=recall.semantic_similarity_used,
    )

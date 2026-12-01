"""Trusted glossary and accepted examples for the translation workflow.

This store sits on the existing extra-page shelf. Exact and one-character
recall use ``ExtraPageShelf`` unchanged. A generated draft cannot be
inserted. A whole page cannot be stored as an example.

Entries copied from the Volume 9 contents glossary keep that module as
their source. Where ``contents_glossary.py`` records a segment citation,
provenance is marked clear. Where it does not, the entry stays on the
legacy shelf but is flagged for investigation and is not authoritative
for this workflow. No acceptance timestamp is invented.
"""

from __future__ import annotations

from dataclasses import dataclass

from contents_glossary import DEFAULT_CONTENTS_GLOSSARY
from extra_page_shelf import EXAMPLE, TERM, ExtraPageShelf, ShelfRecall


ACCEPTED = "accepted"
REJECTED = "rejected"
UNRESOLVED = "unresolved"
DRAFT = "draft"
ACCEPTANCE_STATUSES = frozenset({ACCEPTED, REJECTED, UNRESOLVED, DRAFT})

TERMINOLOGY = "terminology"
TITLE = "title"
NAME = "name"
DOCTRINE = "doctrine"
ENTRY_TYPES = frozenset({TERMINOLOGY, TITLE, NAME, DOCTRINE})

MAX_EXAMPLE_CHARS = 400
MAX_EXAMPLE_LINES = 6

# Citations already written in contents_glossary.py. Nothing else is inferred.
CITED_CONTENTS_GLOSSARY = {
    "มูลเหตุที่": {
        "entry_type": TERMINOLOGY,
        "source_reference": (
            "contents_glossary.py comment: DN 1, dn1:1.31.12, "
            "Sujato English, 'This is the first ground'"
        ),
        "context_notes": (
            "The glossary rendering is 'ground'. "
            "The citation is the comment in contents_glossary.py. "
            "That file does not record an acceptance timestamp."
        ),
    },
    "ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ": {
        "entry_type": DOCTRINE,
        "source_reference": (
            "contents_glossary.py comment: DN 2, dn2:18.1, "
            "Sujato English, 'the doctrine of inaction'"
        ),
        "context_notes": (
            "The glossary rendering is 'the doctrine of inaction'. "
            "The citation is the comment in contents_glossary.py. "
            "That file does not record an acceptance timestamp."
        ),
    },
}

_BLOCKED_SOURCE_TOKENS = (
    "gemini",
    "ollama",
    "typhoon",
    "model draft",
    "generated draft",
    "generated translation",
    "unaccepted",
    "this translation",
    "model output",
    "model response",
)


@dataclass(frozen=True)
class RevisionNote:
    """One saved state of a glossary or example entry."""

    revision: int
    english: str
    acceptance_status: str
    source_reference: str
    note: str


@dataclass(frozen=True)
class GlossaryEntry:
    """One glossary row. ``on_shelf`` is the legacy accepted-shelf flag.

    ``authoritative`` is narrower: accepted, provenance clear, and not
    flagged for investigation.
    """

    thai: str
    english: str
    entry_type: str
    source_reference: str
    acceptance_status: str
    accepted_at: str | None
    revision_history: tuple[RevisionNote, ...]
    context_notes: str
    provenance_clear: bool
    investigation_required: bool
    investigation_reason: str
    on_shelf: bool

    def __post_init__(self) -> None:
        if self.entry_type not in ENTRY_TYPES:
            raise ValueError("Unknown glossary entry type")
        if self.acceptance_status not in ACCEPTANCE_STATUSES:
            raise ValueError("Unknown glossary acceptance status")
        if self.on_shelf and self.acceptance_status != ACCEPTED:
            raise ValueError("Only an accepted entry can stay on the shelf")
        if self.provenance_clear and self.investigation_required:
            raise ValueError("Clear provenance is not an investigation flag")
        if not self.revision_history:
            raise ValueError("A glossary entry needs its revision history")

    @property
    def authoritative(self) -> bool:
        return self.on_shelf and self.provenance_clear and not self.investigation_required


@dataclass(frozen=True)
class ExampleEntry:
    """A short accepted passage. It is not a glossary term and not a page."""

    thai: str
    english: str
    source_page: str
    document_type: str
    acceptance_status: str
    terminology_refs: tuple[str, ...]
    structure_notes: str
    accepted_at: str | None
    provenance_clear: bool
    investigation_required: bool
    investigation_reason: str
    on_shelf: bool
    source_reference: str
    revision_history: tuple[RevisionNote, ...]

    def __post_init__(self) -> None:
        if self.acceptance_status not in ACCEPTANCE_STATUSES:
            raise ValueError("Unknown example acceptance status")
        if self.on_shelf and self.acceptance_status != ACCEPTED:
            raise ValueError("Only an accepted example can stay on the shelf")
        if not self.revision_history:
            raise ValueError("An example needs its revision history")


@dataclass(frozen=True)
class TermLookup:
    """Result of asking for one Thai term.

    A reminder or an investigation row is not an approved match.
    """

    approved_match: bool
    statement: str
    authoritative: GlossaryEntry | None
    investigation: tuple[GlossaryEntry, ...]
    reminders: tuple[ShelfRecall, ...]
    certifies_sentence_meaning: bool = False

    def __post_init__(self) -> None:
        if self.certifies_sentence_meaning:
            raise ValueError("A glossary lookup does not certify a sentence")
        if self.approved_match and self.authoritative is None:
            raise ValueError("An approved match needs an authoritative entry")
        if not self.approved_match and self.authoritative is not None:
            raise ValueError("A non-match cannot carry an authoritative entry")


class TrustedKnowledge:
    """In-memory glossary and examples. Retrieval reads only ``on_shelf`` rows."""

    def __init__(self) -> None:
        self._glossary: list[GlossaryEntry] = []
        self._examples: list[ExampleEntry] = []

    @property
    def glossary_entries(self) -> tuple[GlossaryEntry, ...]:
        return tuple(self._glossary)

    @property
    def examples(self) -> tuple[ExampleEntry, ...]:
        return tuple(self._examples)

    def fingerprint(self) -> tuple[tuple[str, str, str, bool], ...]:
        """Identity of every stored row, including rows that are not retrieved."""
        rows = [
            (entry.thai, entry.english, entry.acceptance_status, entry.on_shelf)
            for entry in self._glossary
        ]
        rows.extend(
            (entry.thai, entry.english, entry.acceptance_status, entry.on_shelf)
            for entry in self._examples
        )
        return tuple(rows)

    def add_glossary(
        self,
        thai: str,
        english: str,
        *,
        entry_type: str,
        source_reference: str,
        acceptance_status: str,
        accepted: bool,
        accepted_at: str | None = None,
        context_notes: str = "",
        provenance_clear: bool = False,
        investigation_required: bool | None = None,
        investigation_reason: str = "",
    ) -> GlossaryEntry:
        """Store one term. ``accepted=True`` is required before it can be retrieved."""
        cleaned_thai = _required(thai, "Thai")
        cleaned_english = _required(english, "English")
        source = _source(source_reference)
        status = _status(acceptance_status, accepted)
        flagged = _investigation(provenance_clear, investigation_required, investigation_reason)
        if any(item.thai == cleaned_thai for item in self._glossary):
            raise ValueError("That Thai glossary entry is already stored")
        entry = GlossaryEntry(
            thai=cleaned_thai,
            english=cleaned_english,
            entry_type=entry_type,
            source_reference=source,
            acceptance_status=status,
            accepted_at=accepted_at,
            revision_history=(
                RevisionNote(1, cleaned_english, status, source, "initial record"),
            ),
            context_notes=context_notes.strip(),
            provenance_clear=provenance_clear,
            investigation_required=flagged,
            investigation_reason=investigation_reason.strip(),
            on_shelf=status == ACCEPTED,
        )
        self._glossary.append(entry)
        return entry

    def add_example(
        self,
        thai: str,
        english: str,
        *,
        source_page: str,
        document_type: str,
        acceptance_status: str,
        accepted: bool,
        terminology_refs: tuple[str, ...] = (),
        structure_notes: str = "",
        accepted_at: str | None = None,
        provenance_clear: bool = False,
        investigation_required: bool | None = None,
        investigation_reason: str = "",
        source_reference: str = "",
    ) -> ExampleEntry:
        """Store one short example. A whole page is refused."""
        cleaned_thai = _required(thai, "Thai")
        cleaned_english = _required(english, "English")
        _short_example(cleaned_thai)
        page = _required(source_page, "Source page")
        document = _required(document_type, "Document type")
        source = source_reference.strip() or f"{document} page {page}"
        source = _source(source)
        status = _status(acceptance_status, accepted)
        flagged = _investigation(provenance_clear, investigation_required, investigation_reason)
        if any(item.thai == cleaned_thai for item in self._examples):
            raise ValueError("That Thai example is already stored")
        entry = ExampleEntry(
            thai=cleaned_thai,
            english=cleaned_english,
            source_page=page,
            document_type=document,
            acceptance_status=status,
            terminology_refs=tuple(terminology_refs),
            structure_notes=structure_notes.strip(),
            accepted_at=accepted_at,
            provenance_clear=provenance_clear,
            investigation_required=flagged,
            investigation_reason=investigation_reason.strip(),
            on_shelf=status == ACCEPTED,
            source_reference=source,
            revision_history=(
                RevisionNote(1, cleaned_english, status, source, "initial record"),
            ),
        )
        self._examples.append(entry)
        return entry

    def revise_glossary(
        self,
        thai: str,
        *,
        english: str,
        acceptance_status: str,
        accepted: bool,
        source_reference: str,
        note: str,
        accepted_at: str | None = None,
        provenance_clear: bool | None = None,
        investigation_required: bool | None = None,
        investigation_reason: str | None = None,
    ) -> GlossaryEntry:
        """Append a revision. The previous revision stays on the entry."""
        index = self._glossary_index(thai)
        current = self._glossary[index]
        source = _source(source_reference)
        status = _status(acceptance_status, accepted)
        clear = current.provenance_clear if provenance_clear is None else provenance_clear
        reason = current.investigation_reason if investigation_reason is None else investigation_reason
        flagged = _investigation(clear, investigation_required, reason)
        revision = RevisionNote(
            len(current.revision_history) + 1,
            english.strip(),
            status,
            source,
            note.strip() or "revision",
        )
        revised = GlossaryEntry(
            thai=current.thai,
            english=revision.english,
            entry_type=current.entry_type,
            source_reference=source,
            acceptance_status=status,
            accepted_at=accepted_at,
            revision_history=current.revision_history + (revision,),
            context_notes=current.context_notes,
            provenance_clear=clear,
            investigation_required=flagged,
            investigation_reason=reason.strip(),
            on_shelf=status == ACCEPTED,
        )
        self._glossary[index] = revised
        return revised

    def recall(self, text: str) -> tuple[ShelfRecall, ...]:
        """Recall accepted shelf rows. Drafts, rejections, and unresolved rows are absent."""
        return self._shelf().recall(text)

    def lookup(self, thai: str) -> TermLookup:
        """Look up one term. A near match does not become an approved match."""
        recalls = self.recall(thai.strip())
        exact = [
            item
            for item in recalls
            if item.kind == TERM and item.match in {"exact", "normalized"}
        ]
        authoritative = [
            entry
            for entry in (self.glossary_by_thai(item.thai) for item in exact)
            if entry is not None and entry.authoritative
        ]
        investigation = tuple(
            entry
            for entry in (self.glossary_by_thai(item.thai) for item in exact)
            if entry is not None and not entry.authoritative
        )
        reminders = tuple(item for item in recalls if item.match == "similar")
        if authoritative:
            return TermLookup(
                approved_match=True,
                statement="",
                authoritative=authoritative[0],
                investigation=(),
                reminders=(),
            )
        statement = "No approved entry was found."
        if investigation:
            statement = (
                "No approved entry was found. An existing shelf entry is flagged "
                "for investigation and is not authoritative."
            )
        return TermLookup(
            approved_match=False,
            statement=statement,
            authoritative=None,
            investigation=investigation,
            reminders=reminders,
        )

    def glossary_by_thai(self, thai: str) -> GlossaryEntry | None:
        for entry in self._glossary:
            if entry.thai == thai:
                return entry
        return None

    def example_by_thai(self, thai: str) -> ExampleEntry | None:
        for entry in self._examples:
            if entry.thai == thai:
                return entry
        return None

    def _glossary_index(self, thai: str) -> int:
        for index, entry in enumerate(self._glossary):
            if entry.thai == thai:
                return index
        raise KeyError(f"No glossary entry for {thai!r}")

    def _shelf(self) -> ExtraPageShelf:
        shelf = ExtraPageShelf()
        for entry in self._glossary:
            if not entry.on_shelf:
                continue
            shelf.add(
                entry.thai,
                entry.english,
                kind=TERM,
                source=entry.source_reference,
                accepted=True,
            )
        for entry in self._examples:
            if not entry.on_shelf:
                continue
            shelf.add(
                entry.thai,
                entry.english,
                kind=EXAMPLE,
                source=entry.source_reference,
                accepted=True,
            )
        return shelf


def volume9_trusted_knowledge() -> TrustedKnowledge:
    """Copy the current book's contents glossary without inventing citations.

    Saved drafts are not read. Scripture segment English is not added.
    """
    knowledge = TrustedKnowledge()
    for thai, english in DEFAULT_CONTENTS_GLOSSARY:
        cited = CITED_CONTENTS_GLOSSARY.get(thai)
        if cited is None:
            knowledge.add_glossary(
                thai,
                english,
                entry_type=TERMINOLOGY,
                source_reference=(
                    "volume-9 contents glossary (DEFAULT_CONTENTS_GLOSSARY); "
                    "segment citation is not recorded in contents_glossary.py"
                ),
                acceptance_status=ACCEPTED,
                accepted=True,
                accepted_at=None,
                context_notes=(
                    "Already present on the extra-page shelf. "
                    "Entry type here is the shelf kind, not a separate classification. "
                    "No acceptance timestamp is recorded in contents_glossary.py."
                ),
                provenance_clear=False,
                investigation_required=True,
                investigation_reason=(
                    "contents_glossary.py does not record a segment citation "
                    "or an acceptance timestamp for this entry."
                ),
            )
            continue
        knowledge.add_glossary(
            thai,
            english,
            entry_type=cited["entry_type"],
            source_reference=cited["source_reference"],
            acceptance_status=ACCEPTED,
            accepted=True,
            accepted_at=None,
            context_notes=cited["context_notes"],
            provenance_clear=True,
            investigation_required=False,
            investigation_reason="",
        )
    return knowledge


def refuse_self_evidence(source_reference: str) -> None:
    """Raise when a caller tries to treat a generated translation as evidence."""
    _source(source_reference)


def _required(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} is required")
    return value.strip()


def _source(source_reference: str) -> str:
    source = _required(source_reference, "Source reference")
    lowered = source.lower()
    for token in _BLOCKED_SOURCE_TOKENS:
        if token in lowered:
            raise ValueError("A generated or unaccepted draft cannot become a trusted entry")
    return source


def _status(acceptance_status: str, accepted: bool) -> str:
    if acceptance_status not in ACCEPTANCE_STATUSES:
        raise ValueError("Unknown acceptance status")
    if accepted is True and acceptance_status != ACCEPTED:
        raise ValueError("accepted=True requires acceptance status accepted")
    if accepted is not True and acceptance_status == ACCEPTED:
        raise ValueError("An unaccepted record cannot be stored as accepted")
    return acceptance_status


def _investigation(
    provenance_clear: bool,
    investigation_required: bool | None,
    investigation_reason: str,
) -> bool:
    if provenance_clear and investigation_required is True:
        raise ValueError("Clear provenance cannot be flagged as under investigation")
    if not provenance_clear:
        if not investigation_reason.strip():
            raise ValueError("Unclear provenance must say why the entry is flagged")
        return True
    if investigation_required is None:
        return False
    return investigation_required


def _short_example(thai: str) -> None:
    lines = [line for line in thai.splitlines() if line.strip()]
    if len(thai) > MAX_EXAMPLE_CHARS or len(lines) > MAX_EXAMPLE_LINES:
        raise ValueError("An example must be a short passage, not a whole translated page")

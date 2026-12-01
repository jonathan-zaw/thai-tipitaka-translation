"""Build a contents package from a confirmed contents review.

The review already carries the layout lines and the relationships. This
module does not open a PDF, detect sutta structure, translate, or write
a file. A destination number stays the text of its own source line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from page_relationships import CONTENTS, CONTENTS_TITLE_HAS_PAGE_NUMBER
from page_strategy import StrategyReview
from translation_package import REVIEW_REQUIRED


@dataclass(frozen=True)
class ContentsEntry:
    """One title line and the destination-number line beside it."""

    title_line_id: str
    title_text: str
    number_line_id: str
    number_text: str
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.title_line_id == self.number_line_id:
            raise ValueError("A contents entry cannot use one line as both title and number")
        if not self.evidence:
            raise ValueError("A contents entry needs the relationship evidence")


@dataclass(frozen=True)
class ContentsLine:
    """One source line that has no confirmed contents partner."""

    line_id: str
    text: str


@dataclass(frozen=True)
class ContentsPackage:
    """Structured contents page. Passing the structure check is not a translation.

    ``certifies_semantic_accuracy`` stays false. No English is stored.
    """

    status: str
    entries: tuple[ContentsEntry, ...]
    unresolved_lines: tuple[ContentsLine, ...]
    source_line_ids: tuple[str, ...]
    certifies_semantic_accuracy: bool = False

    def __post_init__(self) -> None:
        if self.status != REVIEW_REQUIRED:
            raise ValueError("A contents package stays review_required")
        if self.certifies_semantic_accuracy:
            raise ValueError("A contents package does not certify translation accuracy")
        entry_ids = [
            line_id
            for entry in self.entries
            for line_id in (entry.title_line_id, entry.number_line_id)
        ]
        unresolved_ids = [line.line_id for line in self.unresolved_lines]
        combined = entry_ids + unresolved_ids
        if len(combined) != len(set(combined)):
            raise ValueError("A source line appears more than once")
        if len(self.source_line_ids) != len(set(self.source_line_ids)):
            raise ValueError("A source line id is repeated")
        if set(combined) != set(self.source_line_ids):
            raise ValueError("The package does not account for every source line")

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "certifies_semantic_accuracy": self.certifies_semantic_accuracy,
            "entries": [
                {
                    "title_line_id": entry.title_line_id,
                    "title_text": entry.title_text,
                    "number_line_id": entry.number_line_id,
                    "number_text": entry.number_text,
                    "evidence": list(entry.evidence),
                }
                for entry in self.entries
            ],
            "unresolved_lines": [
                {"line_id": line.line_id, "text": line.text}
                for line in self.unresolved_lines
            ],
            "source_line_ids": list(self.source_line_ids),
        }


def build_contents_package(review: StrategyReview) -> ContentsPackage:
    """Turn one confirmed contents review into entries and unresolved lines.

    The PDF page number is not read. Any other strategy is refused.
    """
    if not isinstance(review, StrategyReview):
        raise TypeError("A contents package is built from a strategy review")
    if review.strategy != CONTENTS or not review.confirmed:
        raise ValueError("A contents package requires a confirmed contents review")

    by_id = {line.line_id: line for line in review.source_lines}
    unresolved_ids = set(review.unresolved_line_ids)
    used: list[str] = []
    entries: list[ContentsEntry] = []
    for item in review.relationships:
        if item.relationship_type != CONTENTS_TITLE_HAS_PAGE_NUMBER:
            raise ValueError("A contents relationship must link a title to a destination number")
        if len(item.related_line_ids) != 1:
            raise ValueError("A contents entry has one destination-number line")
        title_id = item.source_line_id
        number_id = item.related_line_ids[0]
        if title_id not in by_id or number_id not in by_id:
            raise ValueError("A contents relationship cites a missing source line")
        if title_id in unresolved_ids or number_id in unresolved_ids:
            raise ValueError("A paired contents line is also unresolved")
        if title_id in used or number_id in used:
            raise ValueError("A source line is used by more than one contents entry")
        title = by_id[title_id]
        number = by_id[number_id]
        entries.append(
            ContentsEntry(
                title_line_id=title.line_id,
                title_text=title.text,
                number_line_id=number.line_id,
                number_text=number.text,
                evidence=tuple(item.evidence),
            )
        )
        used.extend((title_id, number_id))

    unresolved: list[ContentsLine] = []
    for line in review.source_lines:
        if line.line_id in unresolved_ids:
            unresolved.append(ContentsLine(line.line_id, line.text))
            continue
        if line.line_id not in used:
            raise ValueError("A source line is neither a contents entry nor unresolved")

    return ContentsPackage(
        status=REVIEW_REQUIRED,
        entries=tuple(entries),
        unresolved_lines=tuple(unresolved),
        source_line_ids=tuple(line.line_id for line in review.source_lines),
    )

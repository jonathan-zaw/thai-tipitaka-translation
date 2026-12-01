"""Relate lines on four known non-sutta layouts.

The input is a ``PageLayout`` from the text-layer reader. This module
does not open a PDF, run OCR, classify a page, detect sutta structure,
or call a translation model. It does not modify the layout record.

A relationship is recorded only when a row pattern repeats and the text
matches that pattern. A shared row by itself is not enough. A dotted
abbreviation that fills its own row can take the description lines on
the following row when those lines sit in the description columns. An
index term can take locator-only rows that follow it immediately,
including locators that use an em dash. A single line that already
contains both a headword and a locator keeps that line intact and
records the locator text beside it, including a character the text
layer did not print as a digit. A description that ends in a
hyphen can take the next line. A committee name can take the rest of
the name on the same row, a parenthetical name on the next row, and a
degree or role printed in a repeated column. Lines that do not meet
the pattern stay unresolved, still listed once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median
from typing import Any, Iterable, Sequence

from page_layout import LayoutLine, PageLayout


CONTENTS = "contents"
INDEX = "index"
ABBREVIATIONS = "abbreviations"
COMMITTEE = "committee"
UNRECOGNIZED = "unrecognized"

MATCHED = "matched"
UNRESOLVED = "unresolved"
SUPPORTED = "supported"
HIGH = "high"

CONTENTS_TITLE_HAS_PAGE_NUMBER = "contents_title_has_page_number"
INDEX_TERM_HAS_LOCATORS = "index_term_has_locators"
ABBREVIATION_HAS_DESCRIPTION = "abbreviation_has_description"
COMMITTEE_MEMBER_HAS_ATTRIBUTE = "committee_member_has_attribute"

SAME_ROW = "same_row"
VERTICAL_OVERLAP = "vertical_overlap"
REPEATED_COLUMN_ALIGNMENT = "repeated_column_alignment"
TEXT_PATTERN = "text_pattern"
FOLLOWING_DESCRIPTION_ROW = "following_description_row"
FOLLOWING_LOCATOR_ROW = "following_locator_row"
FOLLOWING_NAME_ROW = "following_name_row"
INLINE_LOCATOR = "inline_locator"

_MIN_REPEATED_ROWS = 4
_COLUMN_GAP = 24.0
_COLUMN_TOLERANCE = 40.0

_PAGE_NUMBER_RE = re.compile(r"^\[?[๐-๙0-9]{1,4}\]?$")
_LOCATOR_RE = re.compile(r"^[๐-๙0-9][๐-๙0-9/\-–, \u2010-\u2015]*$")
_PERSON_LINE_RE = re.compile(
    r"^(?:[๐-๙0-9]{1,3}\.?\s*)?(?:พระ|นาย|นาง|น\.ส\.|ดร\.|ผศ\.|ร\.ท\.|คุณ)"
)
_HYPHEN_END_RE = re.compile(r"[-–—]\s*$")
_LOCATOR_SLASH_RE = re.compile(r"[๐-๙0-9]\s*/\s*[๐-๙0-9]")
_INLINE_LOCATOR_CHARS_RE = re.compile(r"[๐-๙0-9/\-–, \u2010-\u2015]")
_THAI_LETTER_RE = re.compile(r"[ก-ฮ]")
_DEGREE_RE = re.compile(r"ป\.ธ\.|พธ\.|น\.ธ\.|Ph\.D|D\.Litt|M\.A\.|M\.Ed|ศศ\.บ|น\.บ|บัณฑิต")
_ROLE_RE = re.compile(r"กรรมการ|บรรณาธิการ|บรรณกร|ประธาน|เลขานุการ")
_ITEM_NUMBER_RE = re.compile(r"^[๐-๙0-9]{1,3}\.?$")
_MEMBER_NUMBER_RE = re.compile(r"^[๐-๙0-9]{1,3}\.$")
_PARENTHETICAL_RE = re.compile(r"^\(.+\)$")


@dataclass(frozen=True)
class SourceLineRecord:
    """One layout line, unchanged, with whether a relationship uses it."""

    line_id: str
    text: str
    status: str


@dataclass(frozen=True)
class LayoutRelationship:
    """A supported link between existing layout lines."""

    relationship_type: str
    source_line_id: str
    related_line_ids: tuple[str, ...]
    evidence: tuple[str, ...]
    confidence: str
    inline_related_texts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.evidence:
            raise ValueError("A relationship needs recorded evidence")
        if self.confidence != HIGH:
            raise ValueError("Supported relationships use categorical confidence 'high'")
        if not self.related_line_ids and not self.inline_related_texts:
            raise ValueError("A relationship needs a related line")
        if self.source_line_id in self.related_line_ids:
            raise ValueError("A relationship cannot relate a line to itself")


@dataclass(frozen=True)
class PageColumnMeasure:
    """Column edges measured on one source page, in that page's points.

    A missing edge means the page did not repeat that column. The drawing
    then keeps its own widths. Nothing here is a translation.
    """

    page_width: float
    name_x: float | None
    degree_x: float | None
    role_x: float | None
    right_x: float
    page_number_on_right: bool | None


@dataclass(frozen=True)
class PageRelationships:
    """Relationship analysis for one layout record.

    ``source_lines`` lists every layout line once, in text-layer order.
    ``pattern`` is the repeated layout that was recognized, or
    ``unrecognized`` when none of the four patterns is strong enough.
    """

    pattern: str
    source_lines: tuple[SourceLineRecord, ...]
    relationships: tuple[LayoutRelationship, ...]
    continuation_line_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern,
            "source_lines": [
                {"line_id": line.line_id, "text": line.text, "status": line.status}
                for line in self.source_lines
            ],
            "continuation_line_ids": list(self.continuation_line_ids),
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
        }


def analyze_page_relationships(layout: PageLayout) -> PageRelationships:
    """Find supported relationships on one existing layout record.

    The same record produces the same result. The layout is not modified.
    """
    pattern = _detect_pattern(layout)
    if pattern == CONTENTS:
        relationships = _contents_relationships(layout)
    elif pattern == INDEX:
        relationships = _index_relationships(layout)
    elif pattern == ABBREVIATIONS:
        relationships = _abbreviation_relationships(layout)
    elif pattern == COMMITTEE:
        relationships = _committee_relationships(layout)
    else:
        relationships = ()
    continuation = _opening_locator_ids(layout) if pattern == INDEX else ()
    return _assemble(layout, pattern, relationships, continuation)


def _detect_pattern(layout: PageLayout) -> str:
    if _committee_rows(layout) >= _MIN_REPEATED_ROWS:
        return COMMITTEE
    if _abbreviation_rows(layout) >= _MIN_REPEATED_ROWS:
        return ABBREVIATIONS
    if _index_rows(layout) >= _MIN_REPEATED_ROWS:
        return INDEX
    numbers = _page_number_column(layout)
    if len(_partnered(layout, numbers)) >= _MIN_REPEATED_ROWS:
        return CONTENTS
    return UNRECOGNIZED


def _contents_relationships(layout: PageLayout) -> tuple[LayoutRelationship, ...]:
    found: list[LayoutRelationship] = []
    for number in _partnered(layout, _page_number_column(layout)):
        titles = _other_lines(layout, number)
        if len(titles) != 1 or _is_page_number(titles[0].text):
            continue
        title = titles[0]
        if not _boxes_overlap_vertically(title.bbox, number.bbox):
            continue
        if title.bbox[2] > number.bbox[0]:
            continue
        found.append(
            _relationship(
                CONTENTS_TITLE_HAS_PAGE_NUMBER,
                title,
                (number,),
                (SAME_ROW, VERTICAL_OVERLAP, REPEATED_COLUMN_ALIGNMENT, TEXT_PATTERN),
            )
        )
    return _sorted_relationships(layout, found)


def _index_relationships(layout: PageLayout) -> tuple[LayoutRelationship, ...]:
    rows = _rows(layout)
    found: list[LayoutRelationship] = []
    term_at: dict[int, int] = {}
    for row_index, row in rows.items():
        relationship = _index_row(row)
        if relationship is None:
            continue
        term_at[row_index] = len(found)
        found.append(relationship)
    extras: dict[int, list[LayoutLine]] = {}
    active: int | None = None
    active_row: int | None = None
    for row_index in sorted(rows):
        if row_index in term_at:
            active = term_at[row_index]
            active_row = row_index
            continue
        row = rows[row_index]
        follows = active is not None and active_row is not None and row_index == active_row + 1
        if not follows or not row or not all(_is_locator(line.text) for line in row):
            active = None
            continue
        extras.setdefault(active, []).extend(sorted(row, key=lambda line: (line.column_index, line.bbox[0])))
        active_row = row_index
    if extras:
        found = [_with_extra_locators(item, extras.get(index)) for index, item in enumerate(found)]
    return _sorted_relationships(layout, found)


def _index_row(row: Sequence[LayoutLine]) -> LayoutRelationship | None:
    locators = [line for line in row if _is_locator(line.text)]
    terms = [line for line in row if line not in locators]
    if len(terms) == 1 and locators:
        term = terms[0]
        if any(locator.bbox[0] < term.bbox[2] for locator in locators):
            return None
        if any(not _boxes_overlap_vertically(term.bbox, locator.bbox) for locator in locators):
            return None
        return _relationship(
            INDEX_TERM_HAS_LOCATORS,
            term,
            tuple(sorted(locators, key=lambda line: line.column_index)),
            (SAME_ROW, VERTICAL_OVERLAP, TEXT_PATTERN),
        )
    if len(row) == 1:
        return _inline_index_relationship(row[0])
    return None


def _inline_index_relationship(line: LayoutLine) -> LayoutRelationship | None:
    """Record a locator that the text layer printed inside the headword line.

    The source line stays one line. The locator text is copied from that
    line and is not corrected.
    """
    locator = _inline_locator_text(line)
    if locator is None:
        return None
    return LayoutRelationship(
        relationship_type=INDEX_TERM_HAS_LOCATORS,
        source_line_id=line.line_id,
        related_line_ids=(),
        evidence=(TEXT_PATTERN, INLINE_LOCATOR),
        confidence=HIGH,
        inline_related_texts=(locator,),
    )


def _inline_locator_text(line: LayoutLine) -> str | None:
    if len(line.words) < 2:
        return None
    locator = line.words[-1].text
    if not line.text.endswith(locator) or not _is_inline_locator_word(locator):
        return None
    head = line.text[: -len(locator)].strip()
    if not head or not _THAI_LETTER_RE.search(head) or _is_locator(head) or "/" in head:
        return None
    return locator


def _with_extra_locators(
    item: LayoutRelationship,
    extra: Sequence[LayoutLine] | None,
) -> LayoutRelationship:
    if not extra:
        return item
    return LayoutRelationship(
        relationship_type=item.relationship_type,
        source_line_id=item.source_line_id,
        related_line_ids=item.related_line_ids + tuple(line.line_id for line in extra),
        evidence=tuple(dict.fromkeys((*item.evidence, FOLLOWING_LOCATOR_ROW))),
        confidence=HIGH,
        inline_related_texts=item.inline_related_texts,
    )


def _abbreviation_relationships(layout: PageLayout) -> tuple[LayoutRelationship, ...]:
    rows = _rows(layout)
    token_xs = _abbreviation_token_xs(rows)
    found: list[LayoutRelationship] = []
    for row in rows.values():
        relationship = _same_row_abbreviation(row, token_xs)
        if relationship is not None:
            found.append(relationship)
    found.extend(_continued_abbreviations(rows, found, layout))
    found = _hyphenated_description_continuations(rows, found, layout)
    return _sorted_relationships(layout, found)


def _same_row_abbreviation(
    row: Sequence[LayoutLine],
    token_xs: Sequence[float],
) -> LayoutRelationship | None:
    if len(row) < 2:
        return None
    ordered = sorted(row, key=lambda line: (line.column_index, line.bbox[0]))
    abbreviation = ordered[0]
    descriptions = ordered[1:]
    if not _is_abbreviation_source(abbreviation.text, abbreviation, token_xs):
        return None
    if any(not _boxes_overlap_vertically(abbreviation.bbox, item.bbox) for item in descriptions):
        return None
    if any(item.bbox[0] < abbreviation.bbox[2] for item in descriptions):
        return None
    return _relationship(
        ABBREVIATION_HAS_DESCRIPTION,
        abbreviation,
        tuple(descriptions),
        (SAME_ROW, VERTICAL_OVERLAP, REPEATED_COLUMN_ALIGNMENT, TEXT_PATTERN),
    )


def _continued_abbreviations(
    rows: dict[int, list[LayoutLine]],
    same_row: list[LayoutRelationship],
    layout: PageLayout,
) -> list[LayoutRelationship]:
    """Attach the next row when a dotted token has no description beside it.

    The description row must sit in the description columns already used by
    the same-row entries. A heading or a new token stays unresolved.
    """
    by_id = {line.line_id: line for line in layout.lines}
    linked = {item.source_line_id for item in same_row}
    description_xs: list[float] = []
    token_lines: list[LayoutLine] = []
    for item in same_row:
        token_lines.append(by_id[item.source_line_id])
        for related in item.related_line_ids:
            linked.add(related)
            description_xs.append(by_id[related].bbox[0])
    token_median = _median_x(token_lines)
    if token_median is None or not description_xs:
        return []
    found: list[LayoutRelationship] = []
    for row_index, row in rows.items():
        if len(row) != 1 or row[0].line_id in linked:
            continue
        token = row[0]
        if not _is_dotted_token(token.text) or abs(token.bbox[0] - token_median) > _COLUMN_TOLERANCE:
            continue
        following = rows.get(row_index + 1)
        if not following or any(line.line_id in linked for line in following):
            continue
        if _row_starts_a_token(following, token_median):
            continue
        if not _is_next_row(token, following):
            continue
        if not all(_near_description_column(line, description_xs) for line in following):
            continue
        ordered = tuple(sorted(following, key=lambda line: (line.column_index, line.bbox[0])))
        found.append(
            _relationship(
                ABBREVIATION_HAS_DESCRIPTION,
                token,
                ordered,
                (FOLLOWING_DESCRIPTION_ROW, REPEATED_COLUMN_ALIGNMENT, TEXT_PATTERN),
            )
        )
    return found


def _hyphenated_description_continuations(
    rows: dict[int, list[LayoutLine]],
    relationships: list[LayoutRelationship],
    layout: PageLayout,
) -> list[LayoutRelationship]:
    """A description that ends in a hyphen continues on the next row."""
    by_id = {line.line_id: line for line in layout.lines}
    linked = {
        line_id
        for item in relationships
        for line_id in (item.source_line_id, *item.related_line_ids)
    }
    extras: dict[int, LayoutLine] = {}
    for index, item in enumerate(relationships):
        token = by_id[item.source_line_id]
        descriptions = [by_id[line_id] for line_id in item.related_line_ids]
        if not any(_HYPHEN_END_RE.search(line.text) for line in descriptions):
            continue
        following = rows.get(token.row_index + 1)
        if following is None or len(following) != 1:
            continue
        line = following[0]
        if line.line_id in linked or line.bbox[0] < token.bbox[2]:
            continue
        if _is_dotted_token(line.text) or _is_abbreviation_token(line.text):
            continue
        if not _is_next_row(token, following):
            continue
        extras[index] = line
        linked.add(line.line_id)
    if not extras:
        return relationships
    rebuilt: list[LayoutRelationship] = []
    for index, item in enumerate(relationships):
        extra = extras.get(index)
        if extra is None:
            rebuilt.append(item)
            continue
        rebuilt.append(
            LayoutRelationship(
                relationship_type=item.relationship_type,
                source_line_id=item.source_line_id,
                related_line_ids=item.related_line_ids + (extra.line_id,),
                evidence=tuple(dict.fromkeys((*item.evidence, FOLLOWING_DESCRIPTION_ROW))),
                confidence=HIGH,
                inline_related_texts=item.inline_related_texts,
            )
        )
    return rebuilt


def _committee_relationships(layout: PageLayout) -> tuple[LayoutRelationship, ...]:
    degree_anchors = _column_anchors(line for line in layout.lines if _attribute_kind(line.text) == "degree")
    role_anchors = _column_anchors(line for line in layout.lines if _attribute_kind(line.text) == "role")
    found: list[LayoutRelationship] = []
    for row in _rows(layout).values():
        name = _member_name(row)
        if name is None:
            continue
        for attribute in row:
            if attribute.line_id == name.line_id:
                continue
            kind = _attribute_kind(attribute.text)
            if kind is None:
                continue
            anchors = degree_anchors if kind == "degree" else role_anchors
            if not _near_column(attribute.bbox[0], anchors):
                continue
            if not _boxes_overlap_vertically(name.bbox, attribute.bbox):
                continue
            found.append(
                _relationship(
                    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
                    name,
                    (attribute,),
                    (SAME_ROW, VERTICAL_OVERLAP, REPEATED_COLUMN_ALIGNMENT, TEXT_PATTERN),
                )
            )
        for part in _name_parts(row, name):
            found.append(
                _relationship(
                    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
                    name,
                    (part,),
                    (SAME_ROW, VERTICAL_OVERLAP, REPEATED_COLUMN_ALIGNMENT),
                )
            )
        for number in _member_numbers(row, name):
            found.append(
                _relationship(
                    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
                    name,
                    (number,),
                    (SAME_ROW, VERTICAL_OVERLAP, TEXT_PATTERN),
                )
            )
    found.extend(_continued_names(_rows(layout), degree_anchors, role_anchors))
    return _sorted_relationships(layout, found)


def _name_parts(row: Sequence[LayoutLine], name: LayoutLine) -> tuple[LayoutLine, ...]:
    """The rest of a name printed between the given name and the degree or role."""
    attribute_xs = [line.bbox[0] for line in row if _attribute_kind(line.text)]
    if not attribute_xs:
        return ()
    right_limit = min(attribute_xs)
    parts = [
        line
        for line in row
        if line.line_id != name.line_id
        and _attribute_kind(line.text) is None
        and not _ITEM_NUMBER_RE.match(_stripped(line.text))
        and not _PARENTHETICAL_RE.match(_stripped(line.text))
        and name.bbox[2] <= line.bbox[0] < right_limit
    ]
    return tuple(sorted(parts, key=lambda line: (line.column_index, line.bbox[0])))


def _continued_names(
    rows: dict[int, list[LayoutLine]],
    degree_anchors: Sequence[float],
    role_anchors: Sequence[float],
) -> list[LayoutRelationship]:
    """A parenthetical name, or a degree and role, on the next row belongs to the member above it."""
    names: dict[int, LayoutLine] = {}
    for row_index, row in rows.items():
        name = _member_name(row)
        if name is not None:
            names[row_index] = name
    found: list[LayoutRelationship] = []
    last_name: LayoutLine | None = None
    last_row: int | None = None
    for row_index in sorted(rows):
        if row_index in names:
            last_name = names[row_index]
            last_row = row_index
            continue
        row = rows[row_index]
        if last_name is None or last_row is None:
            continue
        if row and all(_MEMBER_NUMBER_RE.match(_stripped(line.text)) for line in row):
            if row_index - last_row <= 2:
                for line in sorted(row, key=lambda item: (item.column_index, item.bbox[0])):
                    found.append(
                        _relationship(
                            COMMITTEE_MEMBER_HAS_ATTRIBUTE,
                            last_name,
                            (line,),
                            (FOLLOWING_NAME_ROW, TEXT_PATTERN),
                        )
                    )
                last_row = row_index
            continue
        if all(_ITEM_NUMBER_RE.match(_stripped(line.text)) for line in row):
            continue
        if row and all(_attribute_kind(line.text) for line in row):
            if row_index - last_row > 2 or not all(
                _near_attribute_column(line, degree_anchors, role_anchors) for line in row
            ):
                last_name = None
                continue
            for line in sorted(row, key=lambda item: (item.column_index, item.bbox[0])):
                found.append(
                    _relationship(
                        COMMITTEE_MEMBER_HAS_ATTRIBUTE,
                        last_name,
                        (line,),
                        (FOLLOWING_NAME_ROW, REPEATED_COLUMN_ALIGNMENT, TEXT_PATTERN),
                    )
                )
            last_row = row_index
            continue
        if not row or not all(_PARENTHETICAL_RE.match(_stripped(line.text)) for line in row):
            last_name = None
            continue
        if row_index - last_row > 2:
            last_name = None
            continue
        if any(abs(line.bbox[0] - last_name.bbox[0]) > _COLUMN_TOLERANCE for line in row):
            last_name = None
            continue
        for line in sorted(row, key=lambda item: (item.column_index, item.bbox[0])):
            found.append(
                _relationship(
                    COMMITTEE_MEMBER_HAS_ATTRIBUTE,
                    last_name,
                    (line,),
                    (FOLLOWING_NAME_ROW, REPEATED_COLUMN_ALIGNMENT, TEXT_PATTERN),
                )
            )
        last_row = row_index
    return found


def _member_numbers(row: Sequence[LayoutLine], name: LayoutLine) -> tuple[LayoutLine, ...]:
    """A printed member number on the same row, to the left of the name."""
    numbers = [
        line
        for line in row
        if line.line_id != name.line_id and _MEMBER_NUMBER_RE.match(_stripped(line.text)) and line.bbox[2] <= name.bbox[0] + 1
    ]
    return tuple(sorted(numbers, key=lambda line: (line.column_index, line.bbox[0])))


def _opening_locator_ids(layout: PageLayout) -> tuple[str, ...]:
    """Locator rows at the top of an index page continue the previous page's term."""
    rows = _rows(layout)
    found: list[str] = []
    started = False
    for row_index in sorted(rows):
        row = rows[row_index]
        if not started:
            if (
                len(row) == 1
                and _PAGE_NUMBER_RE.match(_stripped(row[0].text))
                and not _is_locator(row[0].text)
            ):
                continue
            if not row or not all(_is_locator(line.text) for line in row):
                return ()
            started = True
        if not all(_is_locator(line.text) for line in row):
            break
        found.extend(line.line_id for line in sorted(row, key=lambda line: (line.column_index, line.bbox[0])))
    return tuple(found)


def last_index_term(layout: PageLayout) -> str | None:
    """The last index headword on this page, for the locators that continue onto the next page."""
    result = analyze_page_relationships(layout)
    if result.pattern != INDEX or not result.relationships:
        return None
    order = {line.line_id: line.reading_order for line in layout.lines}
    item = max(result.relationships, key=lambda rel: order[rel.source_line_id])
    return next(line.text.strip() for line in layout.lines if line.line_id == item.source_line_id)


def _assemble(
    layout: PageLayout,
    pattern: str,
    relationships: tuple[LayoutRelationship, ...],
    continuation_line_ids: tuple[str, ...] = (),
) -> PageRelationships:
    known = {line.line_id: line for line in layout.lines}
    linked: set[str] = set()
    for item in relationships:
        if item.source_line_id not in known:
            raise ValueError(f"Relationship source {item.source_line_id} is not a layout line")
        for related in item.related_line_ids:
            if related not in known:
                raise ValueError(f"Relationship target {related} is not a layout line")
        linked.add(item.source_line_id)
        linked.update(item.related_line_ids)
    source_lines = tuple(
        SourceLineRecord(
            line_id=line.line_id,
            text=line.text,
            status=MATCHED if line.line_id in linked else UNRESOLVED,
        )
        for line in layout.lines_in_source_order()
    )
    known_ids = {line.line_id for line in source_lines}
    continuation = tuple(line_id for line_id in continuation_line_ids if line_id in known_ids and line_id not in linked)
    return PageRelationships(
        pattern=pattern,
        source_lines=source_lines,
        relationships=relationships,
        continuation_line_ids=continuation,
    )


def _committee_rows(layout: PageLayout) -> int:
    return sum(1 for row in _rows(layout).values() if _member_name(row) and _row_attributes(row))


def _abbreviation_rows(layout: PageLayout) -> int:
    count = 0
    for row in _rows(layout).values():
        if len(row) < 2:
            continue
        leftmost = min(row, key=lambda line: (line.column_index, line.bbox[0]))
        if _is_abbreviation_token(leftmost.text):
            count += 1
    return count


def _index_rows(layout: PageLayout) -> int:
    count = 0
    for row in _rows(layout).values():
        locators = [line for line in row if _is_locator(line.text)]
        terms = [line for line in row if line not in locators]
        if len(terms) == 1 and locators:
            count += 1
    return count


def _page_number_column(layout: PageLayout) -> tuple[LayoutLine, ...]:
    candidates = [line for line in layout.lines if _is_page_number(line.text)]
    if not candidates:
        return ()
    ordered = sorted(candidates, key=lambda line: (line.bbox[0], line.line_id))
    groups: list[list[LayoutLine]] = []
    current: list[LayoutLine] = []
    for line in ordered:
        if current and line.bbox[0] - current[-1].bbox[0] > _COLUMN_GAP:
            groups.append(current)
            current = []
        current.append(line)
    if current:
        groups.append(current)
    largest = max(groups, key=len)
    if len(largest) < _MIN_REPEATED_ROWS:
        return ()
    return tuple(largest)


def _partnered(layout: PageLayout, numbers: Sequence[LayoutLine]) -> tuple[LayoutLine, ...]:
    return tuple(number for number in numbers if len(_other_lines(layout, number)) == 1)


def _member_name(row: Sequence[LayoutLine]) -> LayoutLine | None:
    candidates = [
        line
        for line in row
        if _attribute_kind(line.text) is None
        and not _ITEM_NUMBER_RE.match(_stripped(line.text))
        and not _PARENTHETICAL_RE.match(_stripped(line.text))
    ]
    if not candidates or not _row_attributes(row):
        return None
    return min(candidates, key=lambda line: (line.column_index, line.bbox[0]))


def _row_attributes(row: Sequence[LayoutLine]) -> tuple[LayoutLine, ...]:
    return tuple(line for line in row if _attribute_kind(line.text) is not None)


def _attribute_kind(text: str) -> str | None:
    stripped = _stripped(text)
    if _PERSON_LINE_RE.match(stripped):
        return None
    if _DEGREE_RE.search(stripped):
        return "degree"
    if _ROLE_RE.search(stripped):
        return "role"
    return None


def measure_page_columns(layout: PageLayout) -> PageColumnMeasure:
    """Read the name, degree, and role columns from the page's own boxes.

    The same layout produces the same edges. A page number in the top
    half of the right side is recorded as a right-hand page number.
    """
    if not isinstance(layout, PageLayout):
        raise TypeError("Column positions are read from a page layout")
    name_xs = [
        name.bbox[0]
        for row in _rows(layout).values()
        for name in (_member_name(row),)
        if name is not None
    ]
    degrees = _column_anchors(line for line in layout.lines if _attribute_kind(line.text) == "degree")
    roles = _column_anchors(line for line in layout.lines if _attribute_kind(line.text) == "role")
    name_x = float(median(name_xs)) if name_xs else None
    degree_x = min(degrees) if degrees else None
    role_x = max(roles) if roles else None
    right_x = layout.page_width - name_x if name_x is not None else layout.page_width
    return PageColumnMeasure(
        page_width=layout.page_width,
        name_x=name_x,
        degree_x=degree_x,
        role_x=role_x,
        right_x=right_x,
        page_number_on_right=_page_number_on_right_side(layout),
    )


def _page_number_on_right_side(layout: PageLayout) -> bool | None:
    numbers = [line for line in layout.lines if _is_page_number(line.text) and line.bbox[1] < layout.page_height / 2]
    if not numbers:
        return None
    top = min(numbers, key=lambda line: (line.bbox[1], line.bbox[0]))
    center = (top.bbox[0] + top.bbox[2]) / 2
    return center > layout.page_width / 2


def _column_anchors(lines: Iterable[LayoutLine]) -> tuple[float, ...]:
    values = sorted(line.bbox[0] for line in lines)
    if not values:
        return ()
    groups: list[list[float]] = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] > _COLUMN_TOLERANCE:
            groups.append([value])
        else:
            groups[-1].append(value)
    repeated = [group for group in groups if len(group) >= 2]
    return tuple(float(median(group)) for group in (repeated or groups))


def _near_column(value: float, anchors: Sequence[float]) -> bool:
    return any(abs(value - anchor) <= _COLUMN_TOLERANCE for anchor in anchors)


def _near_attribute_column(
    line: LayoutLine,
    degree_anchors: Sequence[float],
    role_anchors: Sequence[float],
) -> bool:
    kind = _attribute_kind(line.text)
    if kind == "degree":
        return _near_column(line.bbox[0], degree_anchors)
    if kind == "role":
        return _near_column(line.bbox[0], role_anchors)
    return False


def _is_page_number(text: str) -> bool:
    return _PAGE_NUMBER_RE.match(_stripped(text)) is not None


def _is_locator(text: str) -> bool:
    stripped = _stripped(text).rstrip(",")
    return _LOCATOR_RE.match(stripped) is not None and _LOCATOR_SLASH_RE.search(stripped) is not None


def _is_inline_locator_word(text: str) -> bool:
    """A locator word, including one damaged character left in the text layer."""
    stripped = _stripped(text).rstrip(",")
    if _is_locator(stripped):
        return True
    if not stripped or stripped[0] not in "๐๑๒๓๔๕๖๗๘๙0123456789":
        return False
    if _LOCATOR_SLASH_RE.search(stripped) is None:
        return False
    return len(_INLINE_LOCATOR_CHARS_RE.sub("", stripped)) <= 1


def _is_abbreviation_token(text: str) -> bool:
    stripped = _stripped(text)
    return "." in stripped and " " not in stripped and 1 <= len(stripped) <= 24


def _is_dotted_token(text: str) -> bool:
    """A dotted abbreviation, including one too long to share its row."""
    stripped = _stripped(text)
    return "." in stripped and " " not in stripped and 1 <= len(stripped) <= 80


def _is_abbreviation_source(
    text: str,
    line: LayoutLine,
    token_xs: Sequence[float],
) -> bool:
    """A same-row abbreviation, including a qualifier or a column token without a dot."""
    if _is_abbreviation_token(text) or _qualified_abbreviation(text):
        return True
    return _is_plain_column_token(text, line, token_xs)


def _qualified_abbreviation(text: str) -> bool:
    stripped = _stripped(text)
    head, separator, tail = stripped.partition(" ")
    if not separator or "." not in head or " " in head or " " in tail:
        return False
    if tail.startswith("(") and tail.endswith(")"):
        return True
    return "." not in tail and 1 <= len(tail) <= 16


def _is_plain_column_token(text: str, line: LayoutLine, token_xs: Sequence[float]) -> bool:
    stripped = _stripped(text)
    if not token_xs or "." in stripped or " " in stripped:
        return False
    if not 2 <= len(stripped) <= 24:
        return False
    return any(abs(line.bbox[0] - anchor) <= _COLUMN_TOLERANCE for anchor in token_xs)


def _abbreviation_token_xs(rows: dict[int, list[LayoutLine]]) -> tuple[float, ...]:
    xs: list[float] = []
    for row in rows.values():
        if len(row) < 2:
            continue
        leftmost = min(row, key=lambda line: (line.column_index, line.bbox[0]))
        if _is_abbreviation_token(leftmost.text):
            xs.append(leftmost.bbox[0])
    return tuple(xs)


def _row_starts_a_token(row: Sequence[LayoutLine], token_median: float) -> bool:
    leftmost = min(row, key=lambda line: (line.column_index, line.bbox[0]))
    return _is_dotted_token(leftmost.text) and abs(leftmost.bbox[0] - token_median) <= _COLUMN_TOLERANCE


def _is_next_row(token: LayoutLine, following: Sequence[LayoutLine]) -> bool:
    token_height = token.bbox[3] - token.bbox[1]
    next_top = min(line.bbox[1] for line in following)
    if next_top < token.bbox[1]:
        return False
    return next_top - token.bbox[3] <= max(token_height, 1.0) * 1.5


def _near_description_column(line: LayoutLine, description_xs: Sequence[float]) -> bool:
    return any(abs(line.bbox[0] - anchor) <= _COLUMN_TOLERANCE for anchor in description_xs)


def _rows(layout: PageLayout) -> dict[int, list[LayoutLine]]:
    rows: dict[int, list[LayoutLine]] = {}
    for line in layout.lines:
        rows.setdefault(line.row_index, []).append(line)
    return rows


def _other_lines(layout: PageLayout, line: LayoutLine) -> tuple[LayoutLine, ...]:
    return tuple(
        other
        for other in layout.lines
        if other.row_index == line.row_index and other.line_id != line.line_id
    )


def _boxes_overlap_vertically(
    box: tuple[float, float, float, float],
    other: tuple[float, float, float, float],
) -> bool:
    return min(box[3], other[3]) - max(box[1], other[1]) > 0


def _median_x(lines: Iterable[LayoutLine]) -> float | None:
    values = sorted(line.bbox[0] for line in lines)
    if not values:
        return None
    return float(median(values))


def _relationship(
    relationship_type: str,
    source: LayoutLine,
    related: tuple[LayoutLine, ...],
    evidence: tuple[str, ...],
) -> LayoutRelationship:
    return LayoutRelationship(
        relationship_type=relationship_type,
        source_line_id=source.line_id,
        related_line_ids=tuple(line.line_id for line in related),
        evidence=evidence,
        confidence=HIGH,
    )


def _sorted_relationships(
    layout: PageLayout,
    relationships: list[LayoutRelationship],
) -> tuple[LayoutRelationship, ...]:
    order = {line.line_id: line.reading_order for line in layout.lines}
    return tuple(
        sorted(
            relationships,
            key=lambda item: (
                order[item.source_line_id],
                item.relationship_type,
                tuple(order[line_id] for line_id in item.related_line_ids),
            ),
        )
    )


def _stripped(text: str) -> str:
    return text.strip()

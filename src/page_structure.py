"""Detect the printed structure of one extracted Thai page.

The input is the extracted page string as stored by the PDF extractor:
one string, split on its own line breaks, including trailing spaces.
Neighboring pages are used only to confirm that a bracket continues
across the boundary. Their text is never copied into this page.

A paragraph marker that shares a line with the text it marks is its own
element. Its text is the ``[N]`` span. The following element is the
remainder of that line plus any continuation lines, so the marker stays
tied to the paragraph or numbered item that follows it.

This module does not translate, choose references, or know any PDF page
number. Optional line boxes are the source page's own geometry. They
are not inferred from a PDF page number. When the boxes do not match
the extracted lines, geometry is not used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence


THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

RUNNING_HEADER_MARK = "พระสุตตันตปิฎก"
HEADER_CONTINUATION_RE = re.compile(r"^ทีฆนิกาย(?:\s+\S+){0,4}$")
# Letters and vowels only. Thai digits sit at U+0E50 and must not count
# as the start of a footnote word, or a broken citation such as "๑๘๙ /๑๖๐"
# looks like a jammed footnote number.
THAI_LETTER = r"[\u0E01-\u0E3A\u0E3F-\u0E4E]"
LONE_NUMBER_RE = re.compile(r"^[๐-๙]{1,4}$")
MARKER_PREFIX_RE = re.compile(r"^\[([๐-๙]+)\](.*)$", re.DOTALL)
ITEM_RE = re.compile(r"^\s*([๐-๙]{1,3})\.\s+\S")
FOOTNOTE_RE = re.compile(rf"^([๐-๙]{{1,2}})\s+({THAI_LETTER}.*)$")
FOOTNOTE_JAMMED_RE = re.compile(rf"^([๐-๙]{{1,2}})({THAI_LETTER}.*)$")
# ที วิ ม ขุ อง สํ are the nikaya abbreviations this edition prints before the dot
# in a commentary citation, as in (ที.สี.อ. …) and (ขุ.อุ.อ. ๓๗/๒๓๐).
GLOSS_RE = re.compile(r"หมายถึง|คำว่า|อีกนัยหนึ่ง|\((?:ที|วิ|ม|ขุ|อง|สํ)\.")
# An editorial cross-reference, not a sentence that happens to contain
# the words. It names a location with ใน, or a view and an item number.
_CROSS_REFERENCE_RE = re.compile(
    rf"^(?:([๐-๙]{{1,2}})\s+)?"
    rf"(?:ความเต็มเหมือนใน{THAI_LETTER}|ความเต็มเหมือน{THAI_LETTER}+ ข้อ)"
)
SENTENCE_END_RE = re.compile(r"[”’'\"]$")
# A doctrine name and its count, such as อธิจจสมุปปันนวาทะ ๒.
# The count keeps an index entry that is only the name from matching.
_DOCTRINE_TITLE_RE = re.compile(rf"^{THAI_LETTER}+วาทะ\s+[๐-๙]+\s*$")

KINDS = (
    "running_header",
    "printed_page_number",
    "heading",
    "paragraph",
    "paragraph_marker",
    "numbered_item",
    "footnote",
    "opening_fragment",
    "closing_fragment",
)

# A heading longer than a wrapped tail but shorter than a full text line.
MAX_HEADING_LENGTH = 55
MAX_FOOTNOTE_NUMBER = 40
# The loop starts on the next line and stops before index + this value, so 4
# reaches a citation on the third line under the number. Page 225 prints
# (ขุ.อุ.อ. ๓๗/๒๓๐) there. A window of 3 stops one line short.
GLOSS_LOOKAHEAD = 4


@dataclass(frozen=True)
class PageElement:
    """One structural span. ``text`` is an exact slice of the target page."""

    element_id: str
    kind: str
    order: int
    text: str
    number: str | None
    occurrence: int
    confidence: str
    reason: str


@dataclass(frozen=True)
class PageStructure:
    pdf_page: int | None
    elements: tuple[PageElement, ...]
    warnings: tuple[dict[str, str], ...]
    detection_status: str


def analyze_structure(
    thai: str,
    previous_thai: str | None = None,
    next_thai: str | None = None,
    *,
    pdf_page: int | None = None,
    line_boxes: Sequence[tuple[str, tuple[float, float, float, float]]] | None = None,
    page_width: float | None = None,
) -> PageStructure:
    """Return the printed elements of one page, in reading order.

    ``pdf_page`` is stored and is not used to choose a rule.
    ``line_boxes`` are ``(text, bbox)`` in the same order as the
    non-empty extracted lines. A centered, inset line can be a heading
    when the text alone would call it a paragraph. Mismatched boxes
    are ignored.
    """
    lines = thai.splitlines(keepends=True)
    boxes, body_left, header_bottom = _geometry(lines, line_boxes, page_width)
    drafts: list[dict[str, object]] = []
    warnings: list[dict[str, str]] = []
    carried = ""
    index = 0
    while index < len(lines):
        raw = lines[index]
        body, ending = _split_ending(raw)
        if not body.strip():
            carried += raw
            index += 1
            continue
        consumed, pending = _classify_line(
            body,
            ending,
            index,
            lines,
            previous_thai,
            next_thai,
            box=boxes.get(index),
            page_width=page_width,
            body_left=body_left,
            header_bottom=header_bottom,
        )
        if carried:
            consumed[0]["text"] = carried + str(consumed[0]["text"])
            carried = ""
        _note_marker_target(drafts, consumed[0])
        drafts.append(consumed[0])
        index += 1
        if pending:
            rest_body, rest_ending = pending
            more, pending_again = _classify_line(
                rest_body,
                rest_ending,
                index - 1,
                lines,
                previous_thai,
                next_thai,
                from_remainder=True,
            )
            if pending_again:
                raise RuntimeError("A line remainder produced another remainder.")
            _note_marker_target(drafts, more[0])
            drafts.append(more[0])
        index = _absorb_continuations(
            drafts[-1],
            index,
            lines,
            previous_thai,
            next_thai,
            boxes,
            page_width,
            body_left,
            header_bottom,
        )
    if carried and drafts:
        drafts[-1]["text"] = str(drafts[-1]["text"]) + carried
        carried = ""
    elif carried:
        drafts.append(
            _draft(
                "paragraph",
                carried,
                None,
                "high",
                "Whitespace only. No printed element was detected.",
            )
        )

    elements = _finish(drafts)
    for element in elements:
        if element.confidence == "low":
            warnings.append(
                {
                    "code": "low_confidence_element",
                    "message": (
                        f"{element.element_id} ({element.kind}) is low confidence: "
                        f"{element.reason}"
                    ),
                }
            )
    if any(element.confidence == "low" for element in elements):
        status = "review_required"
    else:
        status = "detected"
    return PageStructure(
        pdf_page=pdf_page,
        elements=elements,
        warnings=tuple(warnings),
        detection_status=status,
    )


def _note_marker_target(drafts: list[dict[str, object]], draft: dict[str, object]) -> None:
    """Say which element a paragraph marker marks, without copying text."""
    if not drafts or drafts[-1]["kind"] != "paragraph_marker":
        return
    if draft["kind"] not in {"paragraph", "numbered_item"}:
        return
    draft["reason"] = "Text marked by the preceding paragraph marker."


def _absorb_continuations(
    draft: dict[str, object],
    index: int,
    lines: list[str],
    previous_thai: str | None,
    next_thai: str | None,
    boxes: dict[int, tuple[float, float, float, float]] | None = None,
    page_width: float | None = None,
    body_left: float | None = None,
    header_bottom: float | None = None,
) -> int:
    """Pull wrapped lines into the element they continue.

    A numbered item keeps every following line until the next printed
    element. A footnote does the same, so a citation broken onto the next
    line stays in the note. A paragraph stops at the next element and also
    stops when its own line ends a sentence, so the next sentence can be
    its own paragraph.
    """
    kind = draft["kind"]
    if kind not in {"paragraph", "numbered_item", "footnote"}:
        return index
    while index < len(lines):
        raw = lines[index]
        body, _ending = _split_ending(raw)
        if not body.strip():
            draft["text"] = str(draft["text"]) + raw
            index += 1
            continue
        if kind == "paragraph" and SENTENCE_END_RE.search(str(draft["text"]).strip()):
            break
        stripped = body.strip()
        if kind == "footnote" and _paired_count_continuation(str(draft["text"]), stripped):
            draft["text"] = str(draft["text"]) + raw
            index += 1
            continue
        if kind == "footnote" and _footnote_start(stripped) and _gloss_nearby(index, lines, stripped):
            break
        if kind == "footnote" and _cross_reference_number(stripped) is not None:
            break
        # A cross-reference is one note. The next numbered line is the next note,
        # even when that line does not itself match the gloss pattern.
        if (
            kind == "footnote"
            and _cross_reference_number(_first_line(str(draft["text"]))) is not None
            and _footnote_start(stripped)
        ):
            break
        if (
            kind == "footnote"
            and draft["number"] is None
            and _cross_reference_number(_first_line(str(draft["text"]))) is not None
            and LONE_NUMBER_RE.match(stripped)
            and _repeats_attached_marker(stripped, index, lines)
        ):
            draft["text"] = str(draft["text"]) + raw
            draft["number"] = str(int(_arabic(stripped)))
            index += 1
            continue
        probe, pending = _classify_line(
            body,
            "",
            index,
            lines,
            previous_thai,
            next_thai,
            box=None if boxes is None else boxes.get(index),
            page_width=page_width,
            body_left=body_left,
            header_bottom=header_bottom,
        )
        if pending is not None:
            break
        continued = probe[0]["kind"] == "paragraph" or (
            kind == "footnote" and probe[0]["kind"] == "footnote" and probe[0]["number"] is None
        )
        if not continued:
            break
        draft["text"] = str(draft["text"]) + raw
        index += 1
    return index


def _finish(drafts: list[dict[str, object]]) -> tuple[PageElement, ...]:
    seen: dict[tuple[str, str], int] = {}
    elements: list[PageElement] = []
    for draft in drafts:
        kind = str(draft["kind"])
        text = str(draft["text"])
        key = (kind, text.strip())
        seen[key] = seen.get(key, 0) + 1
        order = len(elements) + 1
        elements.append(
            PageElement(
                element_id=f"e{order}",
                kind=kind,
                order=order,
                text=text,
                number=None if draft["number"] is None else str(draft["number"]),
                occurrence=seen[key],
                confidence=str(draft["confidence"]),
                reason=str(draft["reason"]),
            )
        )
    return tuple(elements)


def _classify_line(
    body: str,
    ending: str,
    index: int,
    lines: list[str],
    previous_thai: str | None,
    next_thai: str | None,
    *,
    from_remainder: bool = False,
    box: tuple[float, float, float, float] | None = None,
    page_width: float | None = None,
    body_left: float | None = None,
    header_bottom: float | None = None,
) -> tuple[list[dict[str, object]], tuple[str, str] | None]:
    """Classify one line. A returned remainder is parsed as its own span."""
    stripped = body.strip()
    line_count = len(lines)

    if not from_remainder and _is_running_header(stripped):
        return [
            _draft(
                "running_header",
                body + ending,
                None,
                "high",
                "Line is the edition running header.",
            )
        ], None

    if (
        not from_remainder
        and index + 1 < line_count
        and stripped == RUNNING_HEADER_MARK
    ):
        nxt = _strip_line(lines[index + 1])
        if HEADER_CONTINUATION_RE.match(nxt):
            return [
                _draft(
                    "running_header",
                    body + ending,
                    None,
                    "high",
                    "Line is the first line of a split running header.",
                )
            ], None

    if not from_remainder and index > 0 and _is_header_continuation(index, lines):
        return [
            _draft(
                "running_header",
                body + ending,
                None,
                "high",
                "Line continues the running header from the previous line.",
            )
        ], None

    fragment = _fragment_kind(stripped, index, line_count, from_remainder)
    if fragment is not None:
        return [
            _draft(
                fragment,
                body + ending,
                None,
                "high",
                _fragment_reason(fragment, stripped, previous_thai, next_thai),
            )
        ], None

    if not from_remainder and LONE_NUMBER_RE.match(stripped):
        kind, confidence, reason = _lone_numeral_role(index, lines)
        return [
            _draft(kind, body + ending, _arabic(stripped), confidence, reason)
        ], None

    footnote = _footnote_start(stripped)
    if footnote is not None and _gloss_nearby(index if not from_remainder else index, lines, stripped):
        # A remainder has no following physical lines of its own; the
        # gloss must be on this piece. _gloss_nearby handles that.
        if from_remainder and not GLOSS_RE.search(stripped):
            pass
        else:
            return [
                _draft(
                    "footnote",
                    body + ending,
                    footnote,
                    "high",
                    "Numbered gloss at the foot of the page. A list item uses a period and is not a footnote.",
                )
            ], None

    if not from_remainder and _is_detached_gloss(index, lines):
        return [
            _draft(
                "footnote",
                body + ending,
                None,
                "low",
                "Gloss or commentary citation with no number on the same line.",
            )
        ], None

    cross_number = _cross_reference_number(stripped)
    if cross_number is not None:
        return [
            _draft(
                "footnote",
                body + ending,
                cross_number or None,
                "high",
                "Editorial cross-reference on its own line. It is a footnote whether or not its number is printed on that line.",
            )
        ], None

    marker = MARKER_PREFIX_RE.match(body)
    if marker and _is_paragraph_marker(marker.group(1), marker.group(2)):
        number = _arabic(marker.group(1))
        mark = f"[{marker.group(1)}]"
        rest = marker.group(2)
        reason = (
            "Bracket paragraph marker. The following element is the text it marks."
        )
        if rest.strip():
            return [_draft("paragraph_marker", mark, number, "high", reason)], (rest, ending)
        return [_draft("paragraph_marker", body + ending, number, "high", reason)], None

    item = ITEM_RE.match(body)
    if item:
        number = _arabic(item.group(1))
        return [
            _draft(
                "numbered_item",
                body + ending,
                number,
                "high",
                "Line opens a numbered list item. The number is followed by a period.",
            )
        ], None

    heading = _heading_role(stripped, index, lines, from_remainder)
    if heading is not None:
        confidence, reason = heading
        return [_draft("heading", body + ending, None, confidence, reason)], None

    if not from_remainder and _geometry_says_heading(box, page_width, body_left, header_bottom):
        return [
            _draft(
                "heading",
                body + ending,
                None,
                "high",
                "The line is centered and inset from the body margin.",
            )
        ], None
    return [
        _draft(
            "paragraph",
            body + ending,
            None,
            "high",
            "Body text that is not another printed element.",
        )
    ], None


def _is_paragraph_marker(number: str, rest: str) -> bool:
    """``[N]`` is a paragraph marker. ``[๑. พรหมชาล`` is a title fragment."""
    if not number or not LONE_NUMBER_RE.match(number):
        return False
    if "]" in rest[:1]:
        return False
    return True


def _fragment_kind(
    stripped: str,
    index: int,
    line_count: int,
    from_remainder: bool,
) -> str | None:
    if from_remainder or not stripped:
        return None
    marker = MARKER_PREFIX_RE.match(stripped)
    if marker and _is_paragraph_marker(marker.group(1), marker.group(2)):
        return None
    opened = "[" in stripped
    closed = "]" in stripped
    if opened == closed:
        return None
    at_top = index <= 3
    at_bottom = index >= max(0, line_count - 8)
    if at_top:
        return "opening_fragment"
    if at_bottom:
        return "closing_fragment"
    return None


def _fragment_reason(
    kind: str,
    stripped: str,
    previous_thai: str | None,
    next_thai: str | None,
) -> str:
    place = "start" if kind == "opening_fragment" else "end"
    reason = f"Unbalanced bracket at the {place} of the page."
    if (
        stripped.endswith("]")
        and "[" not in stripped
        and _neighbor_has_open_bracket(previous_thai)
    ):
        reason += " The previous page has an unclosed opening bracket."
    if (
        stripped.startswith("[")
        and "]" not in stripped
        and _neighbor_starts_with_close(next_thai)
    ):
        reason += " The next page begins with the closing half of a bracket."
    return reason


def _neighbor_has_open_bracket(previous_thai: str | None) -> bool:
    if not previous_thai:
        return False
    for line in previous_thai.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and "]" not in stripped:
            return True
    return False


def _neighbor_starts_with_close(next_thai: str | None) -> bool:
    if not next_thai:
        return False
    for line in next_thai.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return stripped.endswith("]") and "[" not in stripped
    return False


def _lone_numeral_role(index: int, lines: list[str]) -> tuple[str, str, str]:
    previous = _strip_line(lines[index - 1]) if index else ""
    following = _strip_line(lines[index + 1]) if index + 1 < len(lines) else ""
    at_start = index <= 3
    at_end = index == len(lines) - 1
    if _is_detached_gloss_line(previous) or (
        GLOSS_RE.search(previous) and not _footnote_start(previous)
    ):
        return (
            "footnote",
            "low",
            "Lone numeral after a gloss that has no number of its own. It is not treated as a page number.",
        )
    if at_end and (_footnote_start(previous) or GLOSS_RE.search(previous)):
        return (
            "printed_page_number",
            "low",
            "Lone numeral after a footnote block. It may be the printed page number or a detached note.",
        )
    if at_start:
        return (
            "printed_page_number",
            "high",
            "Lone numeral in the opening furniture.",
        )
    own = _strip_line(lines[index])
    own_number = str(int(_arabic(own))) if own else ""
    elsewhere = "\n".join(_strip_line(line) for cursor, line in enumerate(lines) if cursor != index)
    if own_number and own_number in _attached_footnote_numbers(elsewhere):
        return (
            "footnote",
            "low",
            "Lone numeral that repeats a footnote marker already attached to a word. It is the note's number, not a page number.",
        )
    if _is_bracket_fragment(following):
        return (
            "printed_page_number",
            "high",
            "Lone numeral immediately before a bracket fragment.",
        )
    if _footnote_start(following) or _is_detached_gloss_line(following):
        return (
            "printed_page_number",
            "high",
            "Lone numeral immediately before the footnote block.",
        )
    if at_end:
        return (
            "printed_page_number",
            "high",
            "Lone numeral at the end of the page, after body text.",
        )
    return (
        "printed_page_number",
        "low",
        "Lone numeral outside the opening furniture and the end of the page.",
    )


def _attached_footnote_numbers(text: str) -> set[str]:
    """Digits printed on a word, such as ฯลฯ๑, กามาวจร๑, or (ผัสสะ)๑.

    A citation such as ๘๖/๑๑๑ does not count. The digit there follows
    another digit or a slash, not a letter or a closing parenthesis.
    """
    found: set[str] = set()
    for match in re.finditer(rf"{THAI_LETTER}ฯ?([๐-๙]{{1,2}})(?![๐-๙.])", text):
        found.add(str(int(_arabic(match.group(1)))))
    for match in re.finditer(r"ฯ([๐-๙]{1,2})(?![๐-๙.])", text):
        found.add(str(int(_arabic(match.group(1)))))
    # The marker can follow a closing parenthesis, as in (ผัสสะ)๑.
    for match in re.finditer(r"[)\]]([๐-๙]{1,2})(?![๐-๙.])", text):
        found.add(str(int(_arabic(match.group(1)))))
    return found


def _cross_reference_number(stripped: str) -> str | None:
    """The note's Arabic number, or "" when this line is an unnumbered cross-reference.

    None when the line is not that formula. A sentence that merely
    contains ความเต็มเหมือน does not match, because the line has to
    start with the formula and then name a location or an item.
    """
    match = _CROSS_REFERENCE_RE.match(stripped)
    if not match:
        return None
    raw = match.group(1)
    if not raw:
        return ""
    number = int(_arabic(raw))
    if number < 1 or number > MAX_FOOTNOTE_NUMBER:
        return ""
    return _arabic(raw)


def _first_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _repeats_attached_marker(stripped: str, index: int, lines: list[str]) -> bool:
    """True when this lone numeral repeats a marker printed on another line."""
    if not LONE_NUMBER_RE.match(stripped):
        return False
    own_number = str(int(_arabic(stripped)))
    elsewhere = "\n".join(
        _strip_line(line) for cursor, line in enumerate(lines) if cursor != index
    )
    return own_number in _attached_footnote_numbers(elsewhere)


def _paired_count_continuation(note: str, next_line: str) -> bool:
    """``๒ ชาติบ้าง`` finishes the previous note's ``๑ ชาติบ้าง``.

    The digit is the next count in one gloss, not a new footnote number.
    The word after the digit has to be the same word the note already counted.
    """
    match = re.match(rf"^([๐-๙]{{1,2}})\s+(\S+บ้าง)(?:\s|$)", next_line.strip())
    if match is None:
        return False
    number = int(_arabic(match.group(1)))
    if number < 2 or number > 9:
        return False
    previous = "๐๑๒๓๔๕๖๗๘๙"[number - 1]
    word = match.group(2)
    return f"{previous} {word}" in note or f"{previous}{word}" in note


def _footnote_start(stripped: str) -> str | None:
    """A footnote number is a small integer, a space or a jammed letter, then Thai.

    ``๑.`` is a list item. ``๑๘๙ /๑๖๐`` is a citation continued onto the
    next line, because the text after the digits is not a Thai word.
    """
    match = FOOTNOTE_RE.match(stripped) or FOOTNOTE_JAMMED_RE.match(stripped)
    if not match:
        return None
    number = int(_arabic(match.group(1)))
    if number < 1 or number > MAX_FOOTNOTE_NUMBER:
        return None
    return _arabic(match.group(1))


def _gloss_nearby(index: int, lines: list[str], stripped: str) -> bool:
    if GLOSS_RE.search(stripped):
        return True
    # Jammed footnotes in this edition carry the gloss on the same line.
    if FOOTNOTE_JAMMED_RE.match(stripped) and not FOOTNOTE_RE.match(stripped):
        return False
    last = min(len(lines), index + GLOSS_LOOKAHEAD)
    for cursor in range(index + 1, last):
        text = _strip_line(lines[cursor])
        if (
            _footnote_start(text)
            or ITEM_RE.match(text)
            or text.startswith("[")
            or LONE_NUMBER_RE.match(text)
        ):
            break
        if GLOSS_RE.search(text):
            return True
    return False


def _is_detached_gloss(index: int, lines: list[str]) -> bool:
    stripped = _strip_line(lines[index])
    if not _is_detached_gloss_line(stripped):
        return False
    # A citation in the body is not a footnote. The detached form sits
    # in the closing lines, with only a numeral or nothing after it.
    if index < len(lines) - 4:
        return False
    for cursor in range(index + 1, len(lines)):
        text = _strip_line(lines[cursor])
        if not text:
            continue
        if LONE_NUMBER_RE.match(text):
            continue
        return False
    return True


def _is_detached_gloss_line(stripped: str) -> bool:
    if not stripped or _footnote_start(stripped) or ITEM_RE.match(stripped):
        return False
    return GLOSS_RE.search(stripped) is not None


def _heading_role(
    stripped: str,
    index: int,
    lines: list[str],
    from_remainder: bool,
) -> tuple[str, str] | None:
    if from_remainder or not stripped or len(stripped) > MAX_HEADING_LENGTH:
        return None
    if SENTENCE_END_RE.search(stripped):
        return None
    if _DOCTRINE_TITLE_RE.match(stripped):
        return (
            "high",
            "Line is a doctrine name and a count, so it is a section heading.",
        )
    if stripped.endswith("จบ"):
        return (
            "high",
            "Short line closes a section.",
        )
    previous = _strip_line(lines[index - 1]) if index else ""
    following = _strip_line(lines[index + 1]) if index + 1 < len(lines) else ""
    if (
        _DOCTRINE_TITLE_RE.match(previous)
        and MARKER_PREFIX_RE.match(following)
        and len(stripped) <= MAX_HEADING_LENGTH
    ):
        return (
            "high",
            "Short line between a doctrine title and a paragraph marker.",
        )
    if previous.endswith("จบ") and len(stripped) <= 30:
        return (
            "high",
            "Short line follows a section-closing heading.",
        )
    if LONE_NUMBER_RE.match(following) and index <= 4:
        return (
            "high",
            "Short line between the opening furniture and the printed page number.",
        )
    next_is_marker = MARKER_PREFIX_RE.match(following) is not None
    if next_is_marker and (
        SENTENCE_END_RE.search(previous)
        or previous.endswith("จบ")
        or index <= 4
        or previous.endswith("]")
    ):
        return (
            "high",
            "Short line between a completed sentence and a paragraph marker.",
        )
    # A wrapped list line such as "แก่เวลา" has no space. A short label
    # such as "มูลเหตุที่ ๒" does. Lines ending in คือ/ว่า are still wraps.
    if (
        next_is_marker
        and len(stripped) <= 22
        and " " in stripped
        and not stripped.endswith(("คือ", "ว่า", "และ", "หรือ", "แต่"))
    ):
        return (
            "low",
            "Short line before a paragraph marker. It may be a heading or a wrapped ending.",
        )
    if (
        len(stripped) <= 24
        and SENTENCE_END_RE.search(previous)
        and not next_is_marker
        and not ITEM_RE.match(following)
        and not _footnote_start(following)
        and not LONE_NUMBER_RE.match(following)
    ):
        return (
            "low",
            "Short line after a completed sentence. It may be a heading or the next sentence.",
        )
    return None


def _geometry(
    lines: list[str],
    line_boxes: Sequence[tuple[str, tuple[float, float, float, float]]] | None,
    page_width: float | None,
) -> tuple[dict[int, tuple[float, float, float, float]], float | None, float | None]:
    """Match boxes to extracted lines. A mismatch yields no geometry."""
    if not line_boxes or not page_width:
        return {}, None, None
    extracted = [(index, _strip_line(raw)) for index, raw in enumerate(lines) if _strip_line(raw)]
    supplied = [(text.strip(), bbox) for text, bbox in line_boxes if text.strip()]
    if len(extracted) != len(supplied):
        return {}, None, None
    if any(left != right for (_, left), (right, _) in zip(extracted, supplied)):
        return {}, None, None
    boxes = {index: bbox for (index, _), (_, bbox) in zip(extracted, supplied)}
    wide = sorted(bbox[0] for bbox in boxes.values() if (bbox[2] - bbox[0]) >= page_width * 0.55)
    if not wide:
        return {}, None, None
    body_left = wide[len(wide) // 2]
    header_bottom = min(bbox[1] for bbox in boxes.values()) + 10
    return boxes, body_left, header_bottom


def _geometry_says_heading(
    box: tuple[float, float, float, float] | None,
    page_width: float | None,
    body_left: float | None,
    header_bottom: float | None,
) -> bool:
    """A centered line inset from the body margin is a heading.

    A short left-aligned wrap of a paragraph fails the inset test.
    The header row fails the vertical test. A full-width line fails
    the width test.
    """
    if box is None or not page_width or body_left is None or header_bottom is None:
        return False
    x0, y0, x1, _y1 = box
    if y0 <= header_bottom:
        return False
    if (x1 - x0) > page_width * 0.7:
        return False
    if x0 < body_left + page_width * 0.1:
        return False
    midpoint = (x0 + x1) / 2
    return abs(midpoint - page_width / 2) <= page_width * 0.06


def _is_running_header(stripped: str) -> bool:
    if "[" in stripped or "]" in stripped:
        return False
    if not stripped.startswith(RUNNING_HEADER_MARK):
        return False
    return len(stripped) <= 80


def _is_header_continuation(index: int, lines: list[str]) -> bool:
    previous = _strip_line(lines[index - 1])
    current = _strip_line(lines[index])
    return previous == RUNNING_HEADER_MARK and HEADER_CONTINUATION_RE.match(current) is not None


def _is_bracket_fragment(stripped: str) -> bool:
    if not stripped or LONE_NUMBER_RE.match(stripped):
        return False
    opened = "[" in stripped
    closed = "]" in stripped
    if opened == closed:
        return False
    if MARKER_PREFIX_RE.match(stripped):
        return False
    return True


def _draft(
    kind: str,
    text: str,
    number: str | None,
    confidence: str,
    reason: str,
) -> dict[str, object]:
    return {
        "kind": kind,
        "text": text,
        "number": number,
        "confidence": confidence,
        "reason": reason,
    }


def _split_ending(raw: str) -> tuple[str, str]:
    if raw.endswith("\r\n"):
        return raw[:-2], "\r\n"
    if raw.endswith("\n") or raw.endswith("\r"):
        return raw[:-1], raw[-1]
    return raw, ""


def _strip_line(raw: str) -> str:
    return _split_ending(raw)[0].strip()


def _arabic(number: str) -> str:
    return str(int(number.translate(THAI_DIGITS)))

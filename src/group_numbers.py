"""Put the centered group numbers of a numbered-list page back where they print.

On a page of numbered Dhamma groups the source prints a centered number
(``๑๑``) above each group, then the group's own items ``๑.`` ``๒.`` ... The
draft often moves those numbers to the top of the page, or loses them, so the
page writer draws them as destination numbers or drops them.

The original page is the evidence. Its words have positions, so the centered
digits and the lines that start an item list at ``๑.`` can be read in page
order whatever the order of the text layer. A draft is repaired only when it
has as many lists starting at ``1.`` as the source page has, and each number
is copied from the source digits (or, when the text layer missed it, from the
draft's own run of consecutive numbers). Nothing else in the draft changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from column_pages import source_lines
from translation_pdf import THAI_DIGITS

_BARE = re.compile(r"^\d{1,4}$")
_RUN_START = re.compile(r"^1\.\s")
_ITEM = re.compile(r"^\d+(?:[–-]\d+)?\.\s")
_THAI_BARE = re.compile(r"^[๐-๙0-9]{1,4}$")
_THAI_RUN_START = re.compile(r"^[๑1]\.")
HEADER_FRACTION = 0.12
CENTER_BAND = (0.30, 0.70)


@dataclass(frozen=True)
class SourceEvents:
    folio: int | None
    events: tuple[tuple[str, int | None], ...]  # ("NUM", value), ("RUN", None) or ("LINE", None)


def source_events(pdf_path: Path, pdf_page: int) -> SourceEvents:
    import pymupdf

    (width, height), lines = source_lines(pdf_path, pdf_page)
    folio = None
    events: list[tuple[str, int | None]] = []
    for line in sorted(lines, key=lambda l: l.y_bottom):
        text = " ".join(line.cells)
        if line.y_bottom < height * HEADER_FRACTION:
            digits = [cell for cell in line.cells if _THAI_BARE.match(cell)]
            if digits and folio is None:
                folio = int(digits[0].translate(THAI_DIGITS))
            continue
        if len(line.cells) == 1 and _THAI_BARE.match(line.cells[0]) and width * CENTER_BAND[0] <= line.x[0] <= width * CENTER_BAND[1]:
            events.append(("NUM", int(line.cells[0].translate(THAI_DIGITS))))
        elif _THAI_RUN_START.match(text.split()[0]):
            events.append(("RUN", None))
        else:
            events.append(("LINE", None))
    return SourceEvents(folio, tuple(events))


def regroup(english: str, source: SourceEvents, reviewed: dict | None = None) -> tuple[str, str | None]:
    """The repaired draft and None, or the draft unchanged and the reason it was left."""
    text, reason, _, _ = regroup_plan(english, source, reviewed)
    return text, reason


def regroup_plan(english: str, source: SourceEvents, reviewed: dict | None = None) -> tuple[str, str | None, list[tuple[int, str]], str]:
    """Like ``regroup``, with the numbers placed, the first line under each, and the draft without them."""
    lines = [line for line in english.splitlines()]
    kept = [(i, line.strip()) for i, line in enumerate(lines) if line.strip()]
    texts = [line for _, line in kept]
    runs = [i for i, line in enumerate(texts) if _RUN_START.match(line)]
    source_runs = [position for position, event in enumerate(source.events) if event[0] == "RUN"]
    if not runs:
        return english, "the draft has no list that starts at 1.", [], english
    if len(runs) != len(source_runs):
        return english, f"{len(runs)} lists start at 1. in the draft but {len(source_runs)} in the source", [], english
    # the number and the lines between it and its list, read from the source
    wanted: list[tuple[int | None, int]] = []
    for position in source_runs:
        number, between = None, 0
        for back in range(1, 4):
            if position - back < 0:
                break
            kind, value = source.events[position - back]
            if kind == "NUM":
                number, between = value, back - 1
                break
            if kind == "RUN":
                break
        wanted.append((number, between))
    if reviewed is not None:
        if len(reviewed["numbers"]) != len(runs):
            return english, f"{len(reviewed['numbers'])} reviewed numbers for {len(runs)} lists", [], english
        wanted = list(zip(reviewed["numbers"], reviewed["above"]))
    bare = [(i, int(line)) for i, line in enumerate(texts) if _BARE.match(line)]
    draft_values = {value for _, value in bare}
    numbers = [number for number, _ in wanted]
    if all(number is None for number in numbers):
        return english, "no group number was read from the source page", [], english
    for index, number in enumerate(numbers):
        if number is None and index > 0 and numbers[index - 1] is not None and numbers[index - 1] + 1 in draft_values:
            numbers[index] = numbers[index - 1] + 1
    if any(number is None for number in numbers):
        return english, "a group number is missing from the source and not in the draft", [], english
    insertions: dict[int, list[str]] = {}
    for run, number, (_, between) in zip(runs, numbers, wanted):
        above = 0
        while above < between and run - above - 1 >= 0 and not _ITEM.match(texts[run - above - 1]) and not _BARE.match(texts[run - above - 1]):
            above += 1
        at = run - above  # the source has this many lines between the number and the list; the draft may merge them
        if at < 0:
            return english, f"no place above list {run}", [], english
        insertions.setdefault(at, []).append(str(number))
    # every bare copy of a group number in the draft is a stray one, whether hoisted or scattered
    consumed = {value for kind, value in source.events if kind == "NUM"} | set(numbers)
    drop: set[int] = set()
    folio_kept = False
    for i, value in bare:
        if source.folio is not None and value == source.folio and source.folio not in consumed:
            if folio_kept:
                drop.add(i)
            else:
                drop.add(i)  # the folio is written once, first
                folio_kept = True
        elif value in consumed:
            drop.add(i)
    out: list[str] = []
    plain: list[str] = []
    if source.folio is not None and source.folio in draft_values:
        out.append(str(source.folio))
        plain.append(str(source.folio))
    for i, line in enumerate(texts):
        out.extend(insertions.get(i, []))
        if i not in drop:
            out.append(line)
            plain.append(line)
    placed = [(int(number), texts[at]) for at, group in sorted(insertions.items()) for number in group]
    return "\n".join(out), None, placed, "\n".join(plain)


def group_blocks(english: str, source: SourceEvents, thai: str = "", reviewed: dict | None = None):
    """Blocks of the repaired page, or None and the reason: header, centered numbers, items, notes.

    A bracketed ``[14]`` that repeats a group number is dropped when the source page prints
    no bracketed marker at all: the draft invented it. The page writer is not used for the
    body, because it joins a heading onto the item above it.
    """
    from translation_pdf import (
        PdfBlock,
        _glossary_line,
        _is_header_fragment,
        _opening_blocks,
        _peel_footnotes,
        _split_title_and_corner,
    )

    repaired, reason, placed, _ = regroup_plan(english, source, reviewed)
    if reason:
        return None, reason
    numbers = [number for number, _ in placed]
    invented = {f"[{number}]" for number in numbers} if not re.search(r"\[\s*[๐-๙0-9]+\s*\]", thai.replace("[๑๐.", "").replace("[10.", "")) else set()
    lines = [line.strip() for line in repaired.splitlines() if line.strip()]
    lines = [_glossary_line(line) for line in lines]
    lines = [piece for line in lines for piece in _split_title_and_corner(line)]
    cleaned = []
    for line in lines:
        mark = next((m for m in invented if line == m or line.startswith(m + " ")), None)
        if mark is not None:
            line = line[len(mark) :].strip()
        if line:
            cleaned.append(line)
    body, notes = _peel_footnotes(cleaned)
    opening: list[str] = []
    index = 0
    if body and _BARE.match(body[0]):
        opening.append(body[0])
        index = 1
    while index < len(body) and len(opening) < 3 and len(body[index]) <= 45 and not body[index][:1].isdigit() and not body[index].endswith((".", "?", ":", "!", ")")) and not _ITEM.match(body[index]):
        opening.append(body[index])
        index += 1
    rest = body[index:]
    late = [line for line in rest if _is_header_fragment(line)]
    rest = [line for line in rest if not _is_header_fragment(line)]
    blocks: list = []
    expected = list(numbers)
    for line in rest:
        if expected and _BARE.match(line) and int(line) == expected[0]:
            blocks.append(PdfBlock("heading", line))
            expected.pop(0)
        elif _ITEM.match(line):
            blocks.append(PdfBlock("item", line))
        elif blocks and blocks[-1].kind == "heading":
            blocks.append(PdfBlock("marker", line))
        else:
            blocks.append(PdfBlock("paragraph", line))
    if expected:
        return None, f"a group number was not found in the draft lines: {expected}"
    return _opening_blocks(opening + late) + tuple(blocks) + notes, None

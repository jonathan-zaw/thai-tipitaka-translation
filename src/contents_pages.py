"""Draw a Volume 11 contents page the way the printed page is arranged.

The Thai text layer of a contents page lists a title and then its destination
number, so the order of the source lines is the evidence for the pairing:

* a line made only of digits is a destination number and belongs to the
  oldest title that has none yet;
* ``[๑]`` right after a front-matter title is that title's destination;
* ``[๖๒]`` first or last on the page is the page's own number;
* ``๓. จักกวัตติสูตร`` followed by a title, not a number, is a sutta heading.

The English draft has the same titles in the same order, but the model often
moved the numbers to the top of the page, split ``6.`` from its title, or left
a number out. Numbers are therefore taken only from the Thai. A page is drawn
only when the Thai title lines and the English title lines are equal in number;
otherwise ``contents_blocks`` returns the reason and draws nothing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from translation_pdf import THAI_DIGITS, PdfBlock, write_contents_blocks_pdf

_NUMBER = re.compile(r"^[๐-๙0-9]+$")
_RANGE_PREFIX = re.compile(r"^[๐-๙]+-[๐-๙]+\.\s*\S")  # a run of suttas, such as ๗-๑๓. ทุติยฌานสุตตาทิสัตตกะ
_FOLIO = re.compile(r"^\[\s*([๐-๙0-9รต]+)\s*\]$")  # the scan reads the digits ๔ and ๓ as ร and ต
_BARE_PREFIX = re.compile(r"^[๐-๙0-9]+\.$")  # a list number the scan put on a line of its own
_TRAILING_FOLIO = re.compile(r"\s*\[\s*\d+\s*\]$")
_HEADING = re.compile(r"^[๐-๙0-9]+\.\s*\S*(?:สูตร|วรรค|สังยุต|ปัณณาสก์)\s*$")
_SUBTITLE_START = re.compile(r"^(?:ว่าด้วย|หมวด|เรื่อง(?!ที่)|ภาษิต)")  # "เรื่องที่ ๒" (story 2) is a wrapped tail, not a subtitle
_STORY_ENDINGS = ("วัตถุ", "คาถา", "ชาดก")
_extra_endings: tuple[str, ...] = ()  # title endings and subtitle starts a volume's reviewed settings add (volumeN_contents.json)
_extra_starts: tuple[str, ...] = ()
_extra_headings: tuple[str, ...] = ()  # title endings of a volume's unnumbered group headings (volumeN_contents.json "heading_endings")


def _is_heading_title(text: str) -> bool:
    return bool(_HEADING.match(text) or _NIPATA.match(text) or (_extra_headings and text.rstrip().endswith(_extra_headings)))


def _subtitle_start(line: str):
    return _SUBTITLE_START.match(line) or (line.startswith(_extra_starts) if _extra_starts else False)
_NIPATA = re.compile(r"^(?:[๐-๙]+\.\s*)?(?:\S*นิบาต|ธรรมบท|อุทาน|อิติวุตตกะ|ขุททกปาฐะ|วิมานวัตถุ|เปตวัตถุ|เถรคาถา|เถรีคาถา|อิตถีวิมาน|ปุริสวิมาน)\s*$")  # an unnumbered nipāta title, such as ทุกนิบาต  # the scan sometimes drops the space after the full stop
_CHAPTER = re.compile(r"^[๐-๙0-9]+\.\s*\S*วรรค\s*$")
_SUPERSCRIPT_ONLY = re.compile(r"^[⁰¹²³⁴⁵⁶⁷⁸⁹]+$")
_ENGLISH_NUMBER = re.compile(r"^\d+\.$")
_NUMBERED_PREFIX = re.compile(r"^[๐-๙]+(?:-[๐-๙]+)?\.\s")

CORRECTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "corrections" / "volume11_contents.json"


def _reviewed(path: Path | None = None) -> dict:
    path = CORRECTIONS_PATH if path is None else path
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


@dataclass(frozen=True)
class ContentsRow:
    thai: str
    english: str
    kind: str  # "title", "heading" or "entry"
    number: str


def _western(number: str) -> str:
    return number.translate(THAI_DIGITS).replace("ร", "4").replace("ต", "3")


def _english_titles(english: str) -> list[str]:
    lines = [line.strip() for line in english.splitlines() if line.strip()]
    kept = [
        line
        for line in lines
        if not (re.fullmatch(r"\d+", line) or re.fullmatch(r"\[\s*\d+\s*\]", line) or _SUPERSCRIPT_ONLY.match(line))
    ]
    kept = [_TRAILING_FOLIO.sub("", line) or line for line in kept]
    merged: list[str] = []
    index = 0
    while index < len(kept):
        if _ENGLISH_NUMBER.match(kept[index]) and index + 1 < len(kept):
            merged.append(f"{kept[index]} {kept[index + 1]}")
            index += 2
        else:
            merged.append(kept[index])
            index += 1
    return merged


_HEADING_COLON = re.compile(r"^(\d+(?:[–-]\d+)?\.\s+(?:[^:]*(?:[Ss]utta|vagga)|\S+(?:\s\S+){0,2})):\s+(\S.*)$")


_HEADING_STORY = re.compile(r"^(\d+\.\s+\S+)\s+(The [Ss]tory of\b.*)$")  # a vatthu title and its "The story of…" subtitle with no colon


_HEADING_UNNUMBERED = re.compile(r"^([^\s:]+): (On\b.*)$")  # "Index: On …" for an unnumbered title


def _split_heading(title: str) -> list[str]:
    """``1. Mūlapariyāyasutta: On the Ground`` is a heading and its subtitle on one line."""
    match = _HEADING_COLON.match(title) or _HEADING_STORY.match(title) or _HEADING_UNNUMBERED.match(title)
    return [match.group(1), match.group(2)] if match else [title]


_INLINE_NUMBER = re.compile(r"^(.*\S)\s{2,}([๐-๙0-9]+)$")


def _split_inline_number(line: str) -> list[str]:
    """``๑. วาตสูตร`` and its page, set on one line with a wide gap, are a title and a number."""
    match = _INLINE_NUMBER.match(line)
    return [match.group(1), match.group(2)] if match else [line]


def _joined_prefixes(lines: list[str]) -> list[str]:
    out: list[str] = []
    index = 0
    while index < len(lines):
        if _BARE_PREFIX.match(lines[index]) and index + 1 < len(lines):
            out.append(f"{lines[index]} {lines[index + 1]}")
            index += 2
        else:
            out.append(lines[index])
            index += 1
    return out


def contents_rows(thai: str, english: str, *, first_page: bool = False, pdf_page: int | None = None, corrections: Path | None = None) -> tuple[list[ContentsRow], str | None, str | None]:
    """Rows, the page's own folio, and the reason a page is refused (None when drawn)."""
    for fix in _reviewed(corrections).get("thai_fixes", []):  # a scan misreading, corrected from the page image
        if fix["pdf_page"] == pdf_page:
            thai = thai.replace(fix["old"], fix["new"])
    global _extra_endings, _extra_starts, _extra_headings
    _extra_headings = tuple(_reviewed(corrections).get("heading_endings", ()))
    _extra_endings = tuple(_reviewed(corrections).get("title_endings", ()))
    _extra_starts = tuple(_reviewed(corrections).get("subtitle_starts", ()))
    lines = [line.strip() for line in thai.splitlines() if line.strip()]
    folio: str | None = None
    if lines and _FOLIO.match(lines[0]) and not first_page:
        folio = _western(_FOLIO.match(lines[0]).group(1))
        lines = lines[1:]
    elif lines and _FOLIO.match(lines[-1]) and not first_page:
        folio = _western(_FOLIO.match(lines[-1]).group(1))
        lines = lines[:-1]
    lines = [re.sub(r"(?<=[๐-๙])[ึ-ฺ็-๎](?=[๐-๙])", "", line) for line in lines]  # a vowel mark the scan put inside a page number
    lines = [re.sub(r"(?<=[๐-๙])['’`´](?=[๐-๙])", "", line) for line in lines]  # a speck in a page number, as in ๓๙'๒
    lines = [re.sub(r"(?<=[๐-๙]) (?=[๐-๙])", "", line) if re.fullmatch(r"[๐-๙]+(?: [๐-๙]+)+", line) else line for line in lines]  # a page number the scan split by a space, as ๕๔ ๕
    lines = [line for line in lines if not re.fullmatch(r"\([๐-๙]+\)", line)]  # a footnote mark the scan set on the row of a title
    lines = _joined_prefixes(lines)
    lines = [piece for line in lines for piece in _split_inline_number(line)]
    if folio is None and not first_page:
        at = next((i for i in range(1, len(lines)) if _FOLIO.match(lines[i]) and _NUMBER.match(lines[i - 1])), None)
        if at is not None:  # the scan placed the page's own number between two entries
            folio = _western(_FOLIO.match(lines[at]).group(1))
            lines = lines[:at] + lines[at + 1 :]
    if folio is None and not first_page and len(lines) > 2 and _FOLIO.match(lines[-2]) and _NIPATA.match(lines[-1]):
        folio = _western(_FOLIO.match(lines[-2]).group(1))  # the page's number, then the title of the book that starts on the next page
        lines = lines[:-2] + lines[-1:]
    english_titles = _english_titles(english)
    split_titles = [piece for title in english_titles for piece in _split_heading(title)]
    reviewed = _reviewed(corrections)
    forced = next((r["numbers"] for r in reviewed.get("page_numbers", []) if r["pdf_page"] == pdf_page), None)
    refusal = "no reading of the Thai lines was tried"
    for merge, wrap in ((False, False), (True, False), (False, True), (True, True)):
        result = _parse(lines, first_page, merge, wrap)
        if isinstance(result, str):
            refusal = result
            continue
        titles, pending = result
        if len(titles) == len(english_titles):
            break
        if len(titles) == len(split_titles):
            english_titles = split_titles  # the model joined "heading: subtitle" onto one line
            break
        refusal = f"{len(titles)} Thai title lines but {len(english_titles)} English title lines"
    else:
        return [], folio, refusal
    if forced is not None:
        entries = [item for item in titles if item[1] in {"entry", "head_row"} and not str(item[2] or "").startswith("[")]
        if len(entries) != len(forced):
            return [], folio, f"{len(forced)} reviewed numbers for {len(entries)} entries"
        for item, number in zip(entries, forced):
            item[2] = number
    for fix in reviewed.get("number_fixes", []):
        if fix["pdf_page"] != pdf_page:
            continue
        for item in titles:
            if item[0] == fix["thai_title"] and item[2] == fix["ocr"]:
                item[2] = fix["correct"]
    rows = [ContentsRow(thai_line, text, kind, number or "") for (thai_line, kind, number), text in zip(titles, english_titles)]
    if pdf_page in reviewed.get("entries_as_heads", []):  # a page whose titles the Thai prints in bold with no subtitle (the title rows of a sutta list)
        rows = [ContentsRow(r.thai, r.english, "head_row", r.number) if r.kind == "entry" and not r.thai.startswith("คณะ") else r for r in rows]
    unnumbered = [row for row in rows if row.kind in {"entry", "head_row"} and not row.number]
    if unnumbered:
        return [], folio, f"{len(unnumbered)} entries have no number: {unnumbered[0].thai!r}"
    return rows, folio, None


def _is_subentry(text: str) -> bool:
    """A numbered line of a list inside a sutta, not a sutta heading (``๖. ปาสาทิกสูตร``)."""
    return bool(_NUMBERED_PREFIX.match(text)) and not text.rstrip().endswith("สูตร")


_COUNT_TAIL = re.compile(r"^[๐-๙]+\s+(?:ประการ|จำพวก|ประเภท|ขั้น)$")
_WRAPPED_ENDINGS = ("และ",)
_SMALL_NUMBER = re.compile(r"^[๑-๙]\s*$")


def _parse(lines: list[str], first_page: bool, merge: bool, wrap_before_number: bool = False):
    """``wrap_before_number`` also joins a wrapped subtitle line that is followed by the entry's page."""
    titles: list[list] = []  # [thai, kind, number or None]
    pending: list[list] = []
    for index, line in enumerate(lines):
        if _NUMBER.match(line):
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if len(pending) == 1 and titles and pending[0] is titles[-1] and _SMALL_NUMBER.match(line) and _NUMBER.match(following):
                # "... กับเวทนา ๓" then the page number: the small number ends the title
                titles[-1][0] = f"{titles[-1][0]} {line}"
                continue
            if not pending and titles and titles[-1][1] == "subtitle" and titles[-1][2] is None:
                # a subtitle that carries its own page number is a numbered row
                titles[-1][1], titles[-1][2] = "entry", _western(line)
                continue
            if not pending:
                return f"a number {line} has no title before it"
            pending.pop(0)[2] = _western(line)
            continue
        if titles and titles[-1][1] == "entry" and titles[-1][2] is None and (_COUNT_TAIL.match(line) or titles[-1][0].endswith(_WRAPPED_ENDINGS)):
            titles[-1][0] = f"{titles[-1][0]} {line}"  # a title wrapped onto a second line
            continue
        folio_match = _FOLIO.match(line)
        if folio_match:
            if not titles or titles[-1][2] is not None or titles[-1][1] == "heading":
                return f"a folio {line} does not follow a title"
            titles[-1][2] = f"[{_western(folio_match.group(1))}]"
            if pending and pending[-1] is titles[-1]:
                pending.pop()
            continue
        if merge and titles and titles[-1][1] == "entry" and _is_subentry(titles[-1][0]) and not _NUMBERED_PREFIX.match(line):
            titles[-1][0] = f"{titles[-1][0]} {line}"
            continue
        if titles and titles[-1][1] == "entry" and titles[-1][2] is None and _CHAPTER.match(titles[-1][0]):
            # a chapter heading is followed by its unnumbered subtitle
            titles[-1][1] = "heading"
            if titles[-1] in pending:
                pending.remove(titles[-1])
            titles.append([line, "subtitle", None])
            continue
        if titles and titles[-1][1] == "entry" and titles[-1][2] is not None and (_HEADING.match(titles[-1][0]) or (_subtitle_start(line) and not (index + 1 < len(lines) and _NUMBER.match(lines[index + 1])))):
            # a sutta heading that carries its start page: the next line is its unnumbered subtitle
            titles[-1][1] = "head_row"
        if titles and titles[-1][1] == "head_row" and not titles[-1][2].startswith("["):
            titles.append([line, "subtitle", None])
            continue
        if titles and titles[-1][2] is None and titles[-1][1] == "entry" and (_HEADING.match(titles[-1][0]) or titles[-1][0].rstrip().endswith("สูตร") or _RANGE_PREFIX.match(titles[-1][0]) or titles[-1][0].rstrip().endswith("ปัญหา")) and line.startswith("ว่าด้วย"):
            # a sutta heading whose number the text layer prints later is still a heading row with a subtitle
            titles[-1][1] = "head_row"
            titles.append([line, "subtitle", None])
            continue
        if titles and titles[-1][2] is None and titles[-1][1] == "entry" and _is_heading_title(titles[-1][0]):
            # a numbered title followed by another title, not by a number, is a sutta heading
            titles[-1][1] = "heading"
            pending.remove(titles[-1])
        if (
            titles
            and titles[-1][1] == "subtitle"
            and titles[-1][0].startswith("ว่าด้วย")
            and not _NUMBERED_PREFIX.match(line)
            and not line.startswith(("ว่าด้วย", "หมวด"))
            and not _NIPATA.match(line)
            and (index + 1 == len(lines) or _NUMBERED_PREFIX.match(lines[index + 1]) or (wrap_before_number and _NUMBER.match(lines[index + 1])) or all(not _NUMBERED_PREFIX.match(rest) and not _NUMBER.match(rest) for rest in lines[index + 1 :]) or (not _NUMBER.match(lines[index + 1]) and not _subtitle_start(lines[index + 1]) and not _FOLIO.match(lines[index + 1])))
        ):
            titles[-1][0] = f"{titles[-1][0]} {line}"  # a subtitle wrapped onto a second line
            continue
        if titles and titles[-1][1] == "subtitle" and (line.startswith("ว่าด้วย") or (_extra_starts and line.startswith(_extra_starts))):
            titles.append([line, "subtitle", None])  # a second subtitle under one heading, such as the kind of practice
            continue
        if titles and titles[-1][1] == "entry" and titles[-1][2] is None and titles[-1][0].rstrip().endswith(_STORY_ENDINGS + _extra_endings) and _subtitle_start(line):
            # a story or jātaka title and its "เรื่อง…" or "ว่าด้วย…" subtitle: the page number printed after both belongs to the title
            titles[-1][1] = "head_row"
            titles.append([line, "subtitle", None])
            continue
        entry = [line, "entry", None]
        titles.append(entry)
        if first_page and len(titles) == 1 and "สารบัญ" in line:
            entry[1] = "title"
            continue
        pending.append(entry)
    if titles and titles[-1][2] is None and titles[-1][1] == "entry" and _is_heading_title(titles[-1][0]):
        titles[-1][1] = "heading"
    for item in titles:
        if item[1] == "heading" and item[2] is not None:
            item[1] = "entry"
    if titles and titles[-1][1] == "entry" and titles[-1][2] is not None and _HEADING.match(titles[-1][0]):
        titles[-1][1] = "head_row"
    return titles, pending


def contents_blocks(thai: str, english: str, *, first_page: bool = False, pdf_page: int | None = None, corrections: Path | None = None) -> tuple[tuple[PdfBlock, ...] | None, str | None]:
    rows, folio, reason = contents_rows(thai, english, first_page=first_page, pdf_page=pdf_page, corrections=corrections)
    if reason:
        return None, reason
    blocks: list[PdfBlock] = []
    if folio:
        blocks.append(PdfBlock("page_number", f"[{folio}]"))
    sutta_list = any(row.kind == "head_row" for row in rows)
    for row in rows:
        if row.kind in {"title", "heading"}:
            blocks.append(PdfBlock("heading", row.english))
        elif row.kind == "head_row":
            blocks.append(PdfBlock("contents_head", f"{row.english}\n{row.number}"))
        elif row.kind == "subtitle" and blocks and blocks[-1].kind == "heading":
            blocks.append(PdfBlock("chapter_subtitle", row.english))  # set like the chapter, centered at any length
        elif row.kind == "subtitle":
            blocks.append(PdfBlock("contents_gloss", row.english))
        else:
            blocks.append(PdfBlock("contents_item" if sutta_list else "contents_row", f"{row.english}\n{row.number}"))
    return tuple(blocks), None


def write_contents_page(path: Path, thai: str, english: str, *, first_page: bool = False, pdf_page: int | None = None, corrections: Path | None = None) -> str | None:
    """Draw the page and return None, or return why it was refused and write nothing."""
    blocks, reason = contents_blocks(thai, english, first_page=first_page, pdf_page=pdf_page, corrections=corrections)
    if blocks is None:
        return reason
    write_contents_blocks_pdf(path, blocks)
    return None

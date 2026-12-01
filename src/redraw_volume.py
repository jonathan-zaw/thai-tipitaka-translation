"""Draw every page of a prepared volume with the layout rules, then merge the volume PDF.

The batch run writes one PDF per page through the generic router. For a volume with no
reference English that router keeps Thai on front-matter and index pages. This command
redraws each page from its stored draft:

* a scripture page with centered group numbers is drawn by ``group_numbers`` from the
  positions on the source page, otherwise by the scripture writer;
* a contents page is drawn by ``contents_pages``;
* an abbreviation table with one English line per cell is drawn by ``column_pages``;
* every other page is drawn in English only.

A page keeps its old PDF when a new one cannot be written, and every replaced PDF is saved
first under ``<volume folder>_retry/before_redraw``. Reviewed corrections in
``data/corrections/volume<N>_drafts.json`` are applied to the stored drafts first, each
only where the old text occurs exactly once. Nothing here calls a model.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Sequence

import pymupdf

from column_pages import cell_plan, dotted_plan, index_plan, source_lines, write_column_page
from contents_pages import write_contents_page
from group_numbers import group_blocks, source_events
from page_layout import PROJECT_ROOT
from prepare_volume import VOLUMES
from scripture_audit import apply_corrections, load_corrections
from translation_pdf import write_columns_pdf, write_contents_blocks_pdf, write_translation_pdf

PAGE_WIDTH, PAGE_HEIGHT = 595, 842


# Volume 15 is verse: its short lines are verse lines, not headings. Earlier volumes keep the old rule.
SPARSE_HEADING_FROM = 15


def _load(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def apply_draft_corrections(volume: int, root: Path, backup: Path, corrections: Path | None = None) -> list[str]:
    corrections = PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_drafts.json" if corrections is None else corrections
    records = _load(corrections, {}).get("corrections", [])
    notes: list[str] = []
    for correction in load_corrections(records):
        path = root / "drafts" / f"page_{correction.pdf_page:04d}.json"
        draft = json.loads(path.read_text(encoding="utf-8"))
        if any(c.get("old") == correction.old for c in draft.get("correction_record", [])):
            continue  # already applied
        fixed, refused = apply_corrections(draft["text"], [correction])
        if refused:
            notes.append(refused[0])
            continue
        (backup / "drafts").mkdir(parents=True, exist_ok=True)
        if not (backup / "drafts" / path.name).exists():
            shutil.copy2(path, backup / "drafts" / path.name)
        draft["text"] = fixed
        draft["correction_record"] = draft.get("correction_record", []) + [vars(correction)]
        path.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
        notes.append(f"page {correction.pdf_page}: corrected {correction.defect!r}")
    return notes


_THAI_HEADER_TITLE = re.compile(r"^[๐-๙]+\.\s")
_ENGLISH_HEADER_TITLE = re.compile(r"^\d+\.\s.{0,100}(?:vagga|sutta|saṃyutta|niddesa|kathā)\w*$", re.I)


_MERGED_HEADER = re.compile(r"^(Saṃyut[a-zṃ]*\])\s+(\d+\.\s.+?)(?:\s+(\d{1,3}))?$")


def split_merged_header(english: str, thai: str) -> str:
    """A draft that wrote the corner fragment, the title and the folio as one line is three lines.

    The header row reads corner fragment, title, folio. Only the line is cut apart, no word changes.
    """
    thai_lines = [line.strip() for line in thai.splitlines() if line.strip()]
    if not any(line.startswith("สังยุต]") for line in thai_lines):  # the text layer may put the header line anywhere
        return english
    lines = english.splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    match = _MERGED_HEADER.match(lines[first].strip()) if first is not None else None
    if match is None:
        return english
    pieces = [match.group(1), match.group(2)] + ([match.group(3)] if match.group(3) else [])
    return "\n".join(lines[:first] + pieces + lines[first + 1 :])


def order_header_row(english: str, thai: str) -> str:
    """A draft that wrote the corner fragment, the folio and then the title has the header row out of order.

    The header row reads corner fragment, title, folio. Only two lines swap places, no word changes.
    """
    thai_lines = [line.strip() for line in thai.splitlines() if line.strip()]
    # the Thai header row is a corner fragment ending in a bracket (สังยุต], ปัณณาสก์]), a numbered title, then the folio
    # (the scan may print the folio and the title in either order)
    thai_row = thai_lines[1:3]
    if not (
        len(thai_lines) >= 3
        and thai_lines[0].endswith("]")
        and any(re.match(r"^[๐-๙]+\.", line) for line in thai_row)
        and any(re.fullmatch(r"[๐-๙]{1,3}", line) for line in thai_row)
    ):
        return english
    lines = english.splitlines()
    idx = [i for i, line in enumerate(lines) if line.strip()][:3]
    if len(idx) < 3:
        return english
    fragment, folio, title = (lines[i].strip() for i in idx)
    if not (re.fullmatch(r"[^\W\d_][\w\-. ]*\]", fragment) and re.fullmatch(r"\d{1,3}", folio) and _ENGLISH_HEADER_TITLE.match(title)):
        return english
    if not re.match(r"^\d+\.\s.+\s\d+\.\s", title):  # a header title names the vagga and the sutta
        return english
    lines[idx[1]], lines[idx[2]] = lines[idx[2]], lines[idx[1]]
    return "\n".join(lines)


def adjust_contents_categories(category: dict[int, str], contents: list[int], first_contents: int | None) -> None:
    """Pages the classifier took for front matter or unknown, inside or just after the contents, are tried as contents.

    A single page between two contents pages is contents. The pages that follow the last contents
    page, up to the next page of another kind, are the end of the list. The contents writer refuses a
    page that is not a list, and that page is then drawn as plain text as before.
    """
    if first_contents is None:
        return
    run = sorted(page for page in contents if page >= first_contents)
    for before, after in zip(run, run[1:]):
        if after - before == 2 and category.get(before + 1, "").startswith(("front matter", "other")):
            category[before + 1] = "table of contents"
    page = run[-1] + 1 if run else None
    while page is not None and category.get(page, "").startswith(("front matter", "other")):
        category[page] = "table of contents"
        page += 1


def opening_page_blocks(english: str, thai: str):
    """The first text page of a book: its title lines are headings, the story starts at the first marker.

    The Thai prints the work title, the homage and the saṃyutta, vagga and sutta titles above the first
    paragraph marker. Those lines are bold and centered; the rest of the page is laid out as usual.
    Returns None when the page is not that page.
    """
    thai_lines = [line.strip() for line in thai.splitlines() if line.strip()]
    if len(thai_lines) < 3 or not thai_lines[0].startswith("พระสุตตันตปิฎก") or not thai_lines[2].startswith("ขอนอบน้อม"):
        return None
    lines = english.splitlines()
    marker = next((i for i, line in enumerate(lines) if re.match(r"^\s*\[\d+\]", line)), None)
    if marker is None or marker < 3:
        return None
    from translation_pdf import PdfBlock, layout_blocks

    heads = [PdfBlock("heading", line.strip()) for line in lines[:marker] if line.strip()]
    first = []
    after = marker
    if re.fullmatch(r"\s*\[\d+\]\s*", lines[marker]) and marker + 1 < len(lines):
        first = [PdfBlock("paragraph", f"{lines[marker].strip()} {lines[marker + 1].strip()}")]  # the Thai prints the marker with its line
        after = marker + 2
    # a page header and folio are put above the text so that its first lines are not taken for the page title (and dropped)
    rest = layout_blocks("Page header\n1\n" + "\n".join(lines[after:]), "", keep_paragraphs=True, strict_headings=True)
    return tuple(heads) + tuple(first) + tuple(block for block in rest if not (block.kind == "title" and block.text == "Page header") and not (block.kind == "page_number" and block.text == "1"))


def lift_trailing_header(english: str, thai: str) -> str:
    """Move a page title that the draft left after the story up to the running header.

    On a right-hand page the Thai prints ``สังยุต]``, the vagga and sutta title, and the folio on
    the header row, but the text layer lists them last. A draft that keeps that order ends with the
    title, so it would be drawn as a body line. Draft text is only reordered, never changed.
    """
    thai_lines = [line.strip() for line in thai.splitlines() if line.strip()]
    if len(thai_lines) < 3 or not thai_lines[-3].startswith("สังยุต") or not _THAI_HEADER_TITLE.match(thai_lines[-2]) or not thai_lines[-1].isdigit() and not re.fullmatch(r"[๐-๙]+", thai_lines[-1]):
        return english
    lines = english.splitlines()
    indexes = [i for i, line in enumerate(lines) if line.strip()]
    body_end = len(indexes)
    while body_end and lines[indexes[body_end - 1]].lstrip()[:1] in "¹²³⁴⁵⁶⁷⁸⁹⁰":  # footnotes stay last
        body_end -= 1
    if body_end < 3 or not _ENGLISH_HEADER_TITLE.match(lines[indexes[body_end - 1]].strip()):
        return english
    if any(_ENGLISH_HEADER_TITLE.match(lines[i].strip()) for i in indexes[:2]):
        return english
    title = lines[indexes[body_end - 1]]
    del lines[indexes[body_end - 1]]
    lines.insert(indexes[0] + 1, title.strip())  # the header row reads corner fragment, title, folio
    return "\n".join(lines).rstrip() + "\n"


_KHUDDAKA_BOOKS = {"ขุททกปาฐะ": "Khuddakapāṭha", "ธรรมบท": "Dhammapada", "อุทาน": "Udāna", "อิติวุตตกะ": "Itivuttaka", "สุตตนิบาต": "Suttanipāta", "วิมานวัตถุ": "Vimānavatthu", "เปตวัตถุ": "Petavatthu", "เถรคาถา": "Theragāthā", "เถรีคาถา": "Therīgāthā", "อปทาน": "Apadāna", "พุทธวงศ์": "Buddhavaṃsa", "จริยาปิฎก": "Cariyāpiṭaka"}
_THAI_BOOK_HEADER = re.compile(r"^พระสุตตันตปิฎก\s+[ขธ]ุททกนิกาย\s+(ขุททกปาฐะ|ธรรมบท|อุทาน|อิติวุตตกะ|สุตตนิบาต|วิมานวัตถุ|เปตวัตถุ|เถรคาถา|เถรีคาถา|อปทาน|พุทธวงศ์|จริยาปิฎก)\s*$")


def shorten_running_header(english: str, thai: str, header: str) -> str:
    """A running header too long for one line is set as the Thai prints it: the nikāya and the book of the page.

    The draft repeats the volume title (five books joined by hyphens). The Thai header names only the book
    the page belongs to, so the line is replaced by ``Sutta Piṭaka Khuddakanikāya`` and that book. Only that
    header line changes.
    """
    lines = english.splitlines()
    at = next((i for i, line in enumerate(lines[:6]) if line.strip().startswith(header)), None)
    if at is None or len(header) < 60:
        return english
    rest = lines[at].strip()[len(header):].strip()  # the corner fragment the draft left on the same line
    book = next((_KHUDDAKA_BOOKS[m.group(1)] for line in thai.splitlines() if (m := _THAI_BOOK_HEADER.match(line.strip()))), None)
    lines[at] = "Sutta Piṭaka Khuddakanikāya" + (f" {book}" if book else "")
    if rest:
        lines.insert(at + 1, rest)
    return "\n".join(lines)


_STORY_TITLE = re.compile(r"^\d+\.\s+\S.*\(\d{3}\)\s*$")


def restore_header_title(english: str) -> str:
    """Put a story title back in the header row when the draft left it as the last line of the page.

    The header row of a Jātaka page is ``nipāta]``, the story title and the folio. The text layer sometimes prints
    the title after the verses, and the draft follows it, with the folio (and a speaker line) in its place. The title
    is moved up beside the folio and any speaker line that stands in the header region goes down before the first verse.
    """
    lines = [line for line in english.split("\n") if line.strip()]
    if len(lines) < 6 or not _STORY_TITLE.match(lines[-1].strip()):
        return english
    count = 0
    while count < len(lines) - 1 and count < 5 and (re.match(r"^[Nn]ipāta\]?$", lines[count].strip()) or re.fullmatch(r"\s*\d{1,4}\s*", lines[count]) or lines[count].strip().startswith("(")):
        count += 1
    head = lines[:count]
    if not any(re.match(r"^[Nn]ipāta\]?$", line.strip()) for line in head):
        return english
    title = lines[-1].strip()
    body = lines[count:-1]
    if any(_STORY_TITLE.match(line.strip()) for line in head):
        return "\n".join(head + body)  # the title is already in the header row
    nipata = next(line for line in head if re.match(r"^[Nn]ipāta\]?$", line.strip()))
    folios = [line for line in head if re.fullmatch(r"\s*\d{1,4}\s*", line)]
    speakers = [line for line in head if line.strip().startswith("(")]
    header = [nipata, title] + folios[:1]
    body = [line for n, line in enumerate(body) if not (n <= 3 and line in speakers)]  # the speaker line the draft printed twice
    return "\n".join(header + speakers + body)


_BARE_MARKER = re.compile(r"^\s*\[\d+\]\s*$")
_THAI_MARKER = re.compile(r"^\[[๐-๙o\d\s]+\]$")


def _range_markers(english: str) -> str:
    """Several bare verse numbers in a row, followed by one block of translation, become one range: [104–106].

    Used when the draft joined the stanzas of those numbers into one block, so each number cannot be placed
    before its own lines without re-translating. Nothing is invented: the block stands under the numbers it covers.
    """
    lines = english.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if _BARE_MARKER.match(lines[i]):
            j = i
            run = []
            while j < len(lines) and (_BARE_MARKER.match(lines[j]) or not lines[j].strip()):
                if lines[j].strip():
                    run.append(lines[j].strip())
                j += 1
            if len(run) >= 2:
                out.append(f"{run[0][:-1]}-{run[-1][1:]}")
            else:
                out.extend(run)
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def _proportional_sizes(verse: list[str], counts: list[int]) -> list[int]:
    """Stanza sizes (in English lines) that follow the Thai line counts in proportion, cutting after a line that ends a clause."""
    n, k = len(verse), len(counts)
    total = sum(counts)
    targets = [sum(counts[: i + 1]) / total * n for i in range(k - 1)]
    INF = 1e9
    # best[i][j]: least cost with the first i cuts made and the i-th cut after line j
    best = [[INF] * (n + 1) for _ in range(k)]
    back = [[0] * (n + 1) for _ in range(k)]
    for i in range(k - 1):
        for j in range(i + 1, n - (k - 2 - i)):
            last = verse[j - 1].rstrip()
            cost = abs(j - targets[i]) + (0.0 if last.endswith((".", "!", "?", "”")) else 0.7 if last.endswith(";") else 4.0 if last.endswith(":") else 2.0)
            if i == 0:
                best[i][j] = cost
            else:
                for q in range(i, j):
                    c = best[i - 1][q] + cost
                    if c < best[i][j]:
                        best[i][j], back[i][j] = c, q
    j = min(range(n + 1), key=lambda x: best[k - 2][x]) if k > 1 else n
    cuts = []
    for i in range(k - 2, -1, -1):
        cuts.append(j)
        j = back[i][j]
    cuts = cuts[::-1] + [n]
    return [b - a for a, b in zip([0] + cuts, cuts)]


def place_lumped_markers(english: str, pdf_path: Path, page: int) -> str:
    """Put verse numbers back before their stanzas when the scan (and so the draft) gathered them together.

    The Thai text layer lists the numbers of a page one after another, but the page itself has each number
    at the left of its stanza's first line. The source positions give how many Thai lines each stanza has.
    The numbers are placed only when the draft's verse lines can be paired with those stanzas without a guess:
    the same number of lines as the Thai (a line-for-line verse translation) or one line per stanza.
    """
    lines = [line for line in english.split("\n") if line.strip()]  # a blank line between two bare numbers still leaves them gathered
    start = next((i for i in range(len(lines) - 1) if _BARE_MARKER.match(lines[i]) and _BARE_MARKER.match(lines[i + 1])), None)
    if start is None:
        return english
    end = start
    while end < len(lines) and (_BARE_MARKER.match(lines[end]) or not lines[end].strip()):
        end += 1
    markers = [lines[i].strip() for i in range(start, end) if _BARE_MARKER.match(lines[i])]
    body = lines[end:]
    if any(_BARE_MARKER.match(line) for line in body):
        return _range_markers(english)  # more than one gathered run on the page: each run stands over its own block
    note = next((n for n, line in enumerate(body) if re.match(r"^\s*[¹²³⁴⁵⁶⁷⁸⁹]", line)), len(body))
    verse = [line for line in body[:note] if line.strip()]
    rest = body[note:]
    from column_pages import source_lines

    _size, source = source_lines(pdf_path, page)
    at = [n for n, line in enumerate(source) if _THAI_MARKER.match(line.cells[0].strip())]
    if len(at) > len(markers):
        at = at[-len(markers):]  # the numbers before the gathered ones already stand where they belong
    if len(at) != len(markers):
        return _range_markers(english)
    counts = [b - a for a, b in zip(at, at[1:] + [len(source)])]
    if sum(counts) == len(verse):
        sizes = counts
    elif len(verse) == len(markers):
        sizes = [1] * len(markers)
    elif len(verse) > len(markers):
        sizes = _proportional_sizes(verse, counts)  # the draft joins or splits some lines: cut where a sentence ends, close to the Thai proportions
    else:
        return _range_markers(english)
    out = lines[:start]
    cursor = 0
    for marker, size in zip(markers, sizes):
        out.append(marker)
        out += verse[cursor : cursor + size]
        cursor += size
    return "\n".join(out + rest)


def geometry_thai(pdf_path: Path, page: int) -> str:
    """The Thai lines of a page in the order they stand on it: a title, its page number, its subtitle.

    Used for the contents pages whose text layer prints a subtitle before its title or the page numbers apart.
    A page number (or the folio) is its own line; the other cells of one source line are joined by a space.
    """
    _size, lines = source_lines(pdf_path, page)
    out: list[str] = []
    for line in lines:
        current: list[str] = []
        for cell in line.cells:
            if re.fullmatch(r"[๐-๙]+|\[[๐-๙ ]+\]", cell):
                if current:
                    out.append(" ".join(current))
                    current = []
                out.append(cell)
            else:
                current.append(cell)
        if current:
            out.append(" ".join(current))
    fixed: list[str] = []
    for line in out:
        line = re.sub(r"^([๐-๙]+)\s+\.", r"\1.", line)  # a number printed as "๔ ." is "๔."
        if re.fullmatch(r"[๐-๙]+\.", line):
            # the number of a row stands on a line of its own: it belongs to the unnumbered title just above it
            at = next((i for i in range(len(fixed) - 1, max(len(fixed) - 3, -1), -1) if fixed[i] and not re.match(r"[๐-๙]", fixed[i]) and not fixed[i].startswith("[")), None)
            if at is not None:
                fixed[at] = f"{line} {fixed[at]}"
                continue
        fixed.append(line)
    return "\n".join(fixed)


_THAI_HEADER_TITLE_TWO = re.compile(r"^[๐-๙]+\.\s+\S.*\s[๐-๙]+(?:[-–][๐-๙]+)?\.\s+\S")


def explicit_header(english: str, thai: str):
    """The header row (corner fragment, title, folio) of a page whose Thai header is ``วรรค]`` and a title of two numbered parts.

    The draft lists these three lines in any order, or merges the title and folio, and may translate the title.
    Returns (fragment, title, folio) read from the first lines of the draft, or None.
    """
    thai_lines = [line.strip() for line in thai.splitlines() if line.strip()][:6]
    single = len(thai_lines) >= 2 and (
        (thai_lines[0].startswith("วรรค]") and re.match(r"^[๐-๙]+\.\s", thai_lines[1]) is not None)
        or (re.match(r"^[๐-๙]+\.\s", thai_lines[0]) is not None and "วรรค]" in thai)
    )
    title_folio = len(thai_lines) >= 2 and re.match(r"^[๐-๙]+\.\s", thai_lines[0]) is not None and re.fullmatch(r"[๐-๙]{1,4}", thai_lines[1]) is not None  # a numbered title and the folio, no corner fragment
    if not single and not title_folio and not any(_THAI_HEADER_TITLE_TWO.match(line) for line in thai_lines):
        return None
    english_lines = [line.strip() for line in english.splitlines() if line.strip()][:5]
    fragment = title = folio = ""
    for line in english_lines:
        if not fragment and re.fullmatch(r"[A-Za-z][A-Za-zāīūṃṇṭḍṅñḷś ]{0,20}\]", line):
            fragment = "vagga]" if any(t.startswith("วรรค]") for t in thai_lines) else line
        elif not folio and re.fullmatch(r"\d{1,3}", line):
            folio = line
        elif not title and (re.match(r"^\d+\.\s.+\s\d+(?:[–-]\d+)?\.\s.+$", line) or ((single and fragment or title_folio) and re.match(r"^\d+\.\s.{3,80}$", line))):
            merged = re.match(r"^(.*\S)\s(\d{1,3})$", line)
            if merged and not folio and re.search(r"\d+\.\s", merged.group(1)):
                title, folio = merged.group(1), merged.group(2)
            else:
                title = line
    if not title:
        return None
    return fragment, title, folio


def reorder_pair_columns(english: str) -> str:
    """Two column titles, then the left cells "Pair 1: …" to "Pair N: …", a closing line, then the N right cells.

    The Thai prints a two-column table (left column down, then right). The draft lists both titles first and the
    right cells after the closing line, so the table cannot be found. Lines are reordered, never changed: the left
    title, the left cells, the right title, the right cells, and then the closing line.
    """
    lines = english.split("\n")
    for i in range(len(lines) - 4):
        if not (0 < len(lines[i]) < 60 and 0 < len(lines[i + 1]) < 60 and not lines[i].endswith((".", ":")) and not lines[i + 1].endswith((".", ":"))):
            continue
        pairs = []
        j = i + 2
        while j < len(lines) and re.match(rf"^Pair {len(pairs) + 1}:", lines[j]):
            pairs.append(lines[j])
            j += 1
        if len(pairs) < 2:
            continue
        note = []
        if j < len(lines) and lines[j].strip() and not lines[j].endswith("?") and lines[j].rstrip().endswith(":"):
            note = [lines[j]]
            j += 1
        right = lines[j : j + len(pairs)]
        if len(right) < len(pairs) or any(not cell.strip() or len(cell) > 80 for cell in right):
            continue
        return "\n".join(lines[:i] + [lines[i]] + pairs + [lines[i + 1]] + right + note + lines[j + len(pairs) :])
    return english


def folio_alone_on_top(pdf_path: Path, page: int) -> str | None:
    """The page's folio (``[๑๐๙]`` as 109) when it is the only text in the top band of the Thai page, else None."""
    with pymupdf.open(pdf_path) as doc:
        sheet = doc[page - 1]
        band = []
        for block in sheet.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"]).strip()
                if text and line["bbox"][3] < 0.11 * sheet.rect.height:
                    band.append(text)
    if len(band) == 1 and re.fullmatch(r"\[\s*[๐-๙]+\s*\]", band[0]):
        return band[0].strip("[] ").translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    return None


def folio_only_header(english: str, thai: str, folio_number: str | None = None):
    """A page whose Thai opens with its folio and then an ``อุทเทสที่ N`` / ``นิทเทสที่ N`` heading has no running header.

    The draft lists the heading right after the folio, so it would be read as the header title. Returns
    ("", "", folio) so that only the folio is the header and the heading is a body heading, or None.
    """
    if folio_number is not None and re.search(rf"(?m)^\[{folio_number}\]\s*$", english):  # the Thai top band holds the folio alone
        return ("", "", f"[{folio_number}]")
    thai_lines = [line.strip() for line in thai.splitlines() if line.strip()][:3]
    if len(thai_lines) < 2 or not re.fullmatch(r"\[\s*[๐-๙]+\s*\]", thai_lines[0]):
        return None
    english_lines = [line.strip() for line in english.splitlines() if line.strip()][:2]
    first = english_lines[0] if english_lines else ""
    if not re.fullmatch(r"\[\d+\]", first):
        return None
    continuation = len(english_lines) > 1 and english_lines[1][:1].islower() and not thai_lines[1].endswith("]")  # the page opens with the end of a sentence from the page before
    return ("", "", first) if thai_lines[1].startswith(("อุทเทสที่", "นิทเทสที่")) or continuation else None


def page_figures(volume: int, page: int, pdf_path: Path, root: Path) -> list[tuple[str, float, float]]:
    """The pictures (a map) printed on a page the reviewed settings name, cropped from the source as they are.

    Each is the image embedded in the source page other than the full-page scan: (file, width on the sheet in points,
    height over width). Nothing is redrawn.
    """
    if page not in _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json", {}).get("figure_pages", []):
        return []
    found: list[tuple[str, float, float]] = []
    with pymupdf.open(pdf_path) as doc:
        source = doc[page - 1]
        for number, info in enumerate(source.get_image_info(xrefs=True)):
            box = pymupdf.Rect(info["bbox"])
            if box.width > 0.9 * source.rect.width and box.height > 0.9 * source.rect.height:
                continue  # the scan of the whole page
            image = doc.extract_image(info["xref"])
            target = root / "figures" / f"page_{page:04d}_{number}.{image['ext']}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(image["image"])
            found.append((str(target), box.width * PAGE_WIDTH / source.rect.width, box.height / box.width))
    return found


def _is_rotated_table(pdf_path: Path, page: int) -> bool:
    """A page the Thai prints sideways (page rotation) that holds a numbered table of theras."""
    with pymupdf.open(pdf_path) as doc:
        if doc[page - 1].rotation not in (90, 270):
            return False
    import rotated_tables

    return len(rotated_tables.parse_page(pdf_path, page)[2]) >= 8


def _diagram_for(volume: int, page: int):
    return next((d for d in _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json", {}).get("diagrams", []) if d["pdf_page"] == page), None)


def draw_diagram(target: Path, spec: dict, pdf_path: Path, page: int) -> None:
    """Draw a boxed tree diagram (reviewed ``diagrams``) on the written page.

    Each box stands where the Thai label stands on the source page, holds the reviewed English label, and the boxes
    are joined as a tree: a parent's line drops to a bar and then to each child; several parents join a child the same way.
    """
    from translation_pdf import bold_font_path, font_path_for

    with pymupdf.open(pdf_path) as source:
        src = source[page - 1]
        scale = PAGE_WIDTH / src.rect.width
        labels = {}
        for block in src.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"]).strip()
                labels.setdefault(text, pymupdf.Rect(line["bbox"]))
    font_file = font_path_for("ā")
    font = pymupdf.Font(fontfile=str(font_file))
    size, height = 10.5, 24.0
    boxes: dict[str, pymupdf.Rect] = {}
    for key, (thai, english) in spec["nodes"].items():
        rect = labels[thai]
        centre = pymupdf.Point((rect.x0 + rect.x1) / 2 * scale, (rect.y0 + rect.y1) / 2 * scale)
        width = max(font.text_length(english, fontsize=size) + 20, 56.0)
        boxes[key] = pymupdf.Rect(centre.x - width / 2, centre.y - height / 2, centre.x + width / 2, centre.y + height / 2)
    doc = pymupdf.open(target)
    sheet = doc[0]
    sheet.insert_font(fontname="dia", fontfile=str(font_file))
    for parents, children in spec["edges"]:  # a single box under a single box stands exactly below it
        if isinstance(parents, str) and isinstance(children, str):
            above, below = boxes[parents], boxes[children]
            shift = (above.x0 + above.x1) / 2 - (below.x0 + below.x1) / 2
            boxes[children] = pymupdf.Rect(below.x0 + shift, below.y0, below.x1 + shift, below.y1)
    anchor = sheet.search_for(spec["anchor"]) if spec.get("anchor") else []
    if anchor:  # the diagram stands right under its title, as on the Thai page
        dy = anchor[-1].y1 + 14 - min(rect.y0 for rect in boxes.values())
        boxes = {key: pymupdf.Rect(rect.x0, rect.y0 + dy, rect.x1, rect.y1 + dy) for key, rect in boxes.items()}
    for key, rect in boxes.items():
        sheet.draw_rect(rect, width=0.8)
        english = spec["nodes"][key][1]
        left = rect.x0 + (rect.width - font.text_length(english, fontsize=size)) / 2
        sheet.insert_text(pymupdf.Point(left, rect.y0 + height / 2 + size * 0.33), english, fontname="dia", fontsize=size)
    for parents, children in spec["edges"]:
        parents = [parents] if isinstance(parents, str) else parents
        children = [children] if isinstance(children, str) else children
        top = max(boxes[k].y1 for k in parents)
        bottom = min(boxes[k].y0 for k in children)
        bar = (top + bottom) / 2
        for k in parents:
            sheet.draw_line(pymupdf.Point((boxes[k].x0 + boxes[k].x1) / 2, boxes[k].y1), pymupdf.Point((boxes[k].x0 + boxes[k].x1) / 2, bar), width=0.8)
        for k in children:
            sheet.draw_line(pymupdf.Point((boxes[k].x0 + boxes[k].x1) / 2, bar), pymupdf.Point((boxes[k].x0 + boxes[k].x1) / 2, boxes[k].y0), width=0.8)
        xs = [(boxes[k].x0 + boxes[k].x1) / 2 for k in parents + children]
        if max(xs) - min(xs) > 0.5:
            sheet.draw_line(pymupdf.Point(min(xs), bar), pymupdf.Point(max(xs), bar), width=0.8)
    temp = target.with_suffix(".dia.pdf")
    doc.save(temp, garbage=3, deflate=True)
    doc.close()
    os.replace(temp, target)


def redraw_page(page: int, volume: int, pdf_path: Path, root: Path, thai: str, english: str, category: str, first_contents: int | None, target: Path) -> str:
    """Write one page to ``target`` and return which writer drew it (a reviewed diagram is drawn on it afterwards)."""
    diagram = _diagram_for(volume, page)
    if diagram:  # the labels of the diagram are drawn in their boxes, so their lines leave the text
        drop = set(diagram.get("drop", ()))
        english = "\n".join(line for line in english.split("\n") if line.strip() not in drop)
    writer = _redraw_page_inner(page, volume, pdf_path, root, thai, english, category, first_contents, target)
    if diagram:
        draw_diagram(target, diagram, pdf_path, page)
    return writer


def _redraw_page_inner(page: int, volume: int, pdf_path: Path, root: Path, thai: str, english: str, category: str, first_contents: int | None, target: Path) -> str:
    """Write one page to ``target`` and return which writer drew it."""
    table_settings = _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json", {})
    if page in table_settings.get("buddha_table_pages", []):
        import buddha_tables

        title, buddhas, rows, note, problems = buddha_tables.parse_page(english)
        if problems or not buddhas or len(rows) != 22 or any(len(v) != len(buddhas) for v in rows.values()):
            raise ValueError("buddha table: " + "; ".join(problems[:3] or ["rows do not match the Buddhas"]))
        numbers = [int(b.split(".")[0]) for b in buddhas]
        if numbers != list(range(numbers[0], numbers[0] + len(numbers))):  # the draft repeated a number: they count up by one
            buddhas = [f"{numbers[0] + i}. {b.split('. ', 1)[1]}" for i, b in enumerate(buddhas)]
        stars = tuple((x["row"], x["col"]) for x in table_settings.get("buddha_table_stars", []) if x["pdf_page"] == page)
        buddha_tables.write_page(target, title, buddhas, rows, note, stars)
        return "buddha table"
    if _is_rotated_table(pdf_path, page):
        import rotated_tables

        title, subtitle, headers, rows, notes, problems = rotated_tables.build_page(pdf_path, page, english)
        if problems:
            raise ValueError("rotated table: " + "; ".join(problems[:3]))
        rotated_tables.write_table_page(target, title, subtitle, headers, rows, notes)
        return "rotated table"
    english = re.sub(r"(?m)^Vagga\]", "vagga]", english)
    if "วรรค]" in thai:
        english = re.sub(r"(?m)^(?:Chapter|chapter|Division|division|Section)\]$", "vagga]", english)  # the corner fragment of the running header
    english = reorder_pair_columns(english)  # the running header ends a compound name; the draft capitalised it on some pages
    if category == "canonical scripture":
        english = re.sub(r"(?m)^(\[(\d+)\]\s*\n)\2\.\s+", r"\1", english)  # the draft repeated the verse number at the start of its first line
        english = restore_header_title(english)
        english = place_lumped_markers(english, pdf_path, page)
    english = shorten_running_header(english, thai, VOLUMES[volume][2])
    english = lift_trailing_header(order_header_row(split_merged_header(english, thai), thai), thai)
    corrections = PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json"
    reviewed_groups = next((r for r in _load(corrections, {}).get("group_numbers", []) if r["pdf_page"] == page), None)
    reviewed_cells = _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_cells.json", {}).get("pages", {}).get(str(page))
    if reviewed_cells and category == "canonical scripture":  # a table on a scripture page, set from its reviewed cells
        if write_column_page(target, pdf_path, page, english, planner=lambda path, number, text: cell_plan(path, number, text, reviewed_cells)) is None:
            return "cell table"
    if category == "canonical scripture":
        events = source_events(pdf_path, page)
        if any(kind == "NUM" for kind, _ in events.events) or reviewed_groups:
            blocks, _ = group_blocks(english, events, thai, reviewed_groups)
            if blocks:
                write_contents_blocks_pdf(target, blocks)
                return "group numbers"
        opening = opening_page_blocks(english, thai)
        if opening is not None:
            write_contents_blocks_pdf(target, opening)
            return "opening page"
        lean = volume >= SPARSE_HEADING_FROM  # verse volumes: a short line is not a heading unless the Thai prints one
        from grid_lists import source_rows

        write_translation_pdf(target, english, thai, keep_paragraphs=lean, strict_headings=lean, grid_rows=source_rows(pdf_path, page), grid_source=(pdf_path, page), figures=page_figures(volume, page, pdf_path, root), header=explicit_header(english, thai) or folio_only_header(english, thai, folio_alone_on_top(pdf_path, page)))
        return "scripture"
    if category == "table of contents":
        if page in _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json", {}).get("geometry_pages", []):
            thai = geometry_thai(pdf_path, page)  # reviewed: the text layer of this page is out of order
        if write_contents_page(target, thai, english, first_page=(page == first_contents), pdf_page=page, corrections=corrections) is None:
            return "contents"
    if category == "index / reference material" or str(page) in _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_cells.json", {}).get("pages", {}):
        cells = _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_cells.json", {}).get("pages", {}).get(str(page), {})
        if write_column_page(target, pdf_path, page, english, planner=lambda path, number, text: cell_plan(path, number, text, cells)) is None:
            return "cell table"
        if write_column_page(target, pdf_path, page, english) is None:
            return "column table"
        splits = _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_cells.json", {}).get("index_splits", {}).get(str(page), {})
        if write_column_page(target, pdf_path, page, english, planner=lambda path, number, text: index_plan(path, number, text, splits)) is None:
            return "index table"
    if write_column_page(target, pdf_path, page, english, planner=dotted_plan) is None:
        return "outline"
    try:
        # The Thai itself is never drawn here. Only its closing lines (those ending in จบ) are passed,
        # so that an English closing line on the page is set as the heading it is in the book.
        closings = "\n".join(line for line in thai.splitlines() if line.strip().endswith(("จบ", "จบบริบูรณ์")) or re.fullmatch(r"[๐-๙]+\.\s*\S*(?:นิทเทส|กถา|วาร)\s*", line.strip()))  # and a numbered niddesa title, which the Thai prints as a heading
        from grid_lists import source_rows

        write_translation_pdf(target, english, closings, keep_paragraphs=category.startswith("front matter"), grid_rows=source_rows(pdf_path, page), grid_source=(pdf_path, page), figures=page_figures(volume, page, pdf_path, root), header=explicit_header(english, thai) or folio_only_header(english, thai, folio_alone_on_top(pdf_path, page)))
    except ValueError as error:
        if "does not fit" not in str(error):
            raise
        write_columns_pdf(target, english)
        return "columns"
    return "plain"


def merge_volume(root: Path, volume: int, pages: int) -> Path:
    merged = pymupdf.open()
    for page in range(1, pages + 1):
        piece = root / "pdf" / f"page_{page:04d}.pdf"
        if piece.exists():
            merged.insert_pdf(pymupdf.open(piece))
        else:
            merged.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    merged.subset_fonts()
    out = root / f"volume_{volume}.pdf"
    temp = root / "merge.tmp"
    merged.save(temp, garbage=4, deflate=True, deflate_fonts=True, clean=True)
    os.replace(temp, out)
    return out


def page_context(volume: int):
    """Thai text, page categories and first contents page of a volume, with the contents list completed."""
    pdf_path, root, _header, _canonical = VOLUMES[volume]
    extracted = {int(i["page"]): i["text"] for i in json.loads((root / "extracted_pages.json").read_text(encoding="utf-8"))}
    category = {int(i["pdf_page"]): i["category"] for i in json.loads((root / "page_classification.json").read_text(encoding="utf-8"))["results"]}
    contents = [p for p, name in category.items() if name == "table of contents"]
    # the contents begin at the page titled สารบัญ; an earlier page the classifier took for contents is not it
    first_contents = next((page for page in sorted(contents) if extracted[page].strip().startswith("สารบัญ")), min(contents) if contents else None)
    adjust_contents_categories(category, contents, first_contents)
    # pages after the contents that the classifier did not take for scripture, though they are (reviewed)
    for page in _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json", {}).get("scripture_pages", []):
        category[int(page)] = "canonical scripture"
    for page in _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json", {}).get("contents_pages", []):
        category[int(page)] = "table of contents"  # pages the classifier took for front matter that are contents
    reviewed_first = _load(PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json", {}).get("first_contents_page")
    if reviewed_first is not None:  # the title สารบัญ may sit at the end of the text layer, so the page cannot be found by its start
        first_contents = int(reviewed_first)
    return extracted, category, first_contents


def redraw_pages(volume: int, pages, scratch: Path) -> list[int]:
    """Redraw some pages from their drafts and merge the volume again.

    Returns the pages that could not be drawn because the source PDF is not in data/input. Their old
    page PDFs stay, and a full redraw will draw them once the PDF is back.
    """
    pdf_path, root, _header, _canonical = VOLUMES[volume]
    extracted, category, first_contents = page_context(volume)
    scratch.mkdir(parents=True, exist_ok=True)
    total = len(extracted)  # a new volume has no merged PDF yet
    pending: list[int] = []
    done = 0
    for page in sorted(set(pages)):
        draft = json.loads((root / "drafts" / f"page_{page:04d}.json").read_text(encoding="utf-8"))
        english = draft.get("text") or ""
        if not english.strip():
            continue
        temp = scratch / f"redraw_{volume}_{page}.pdf"
        try:
            redraw_page(page, volume, pdf_path, root, extracted[page], english, category[page], first_contents, temp)
        except Exception as error:
            if "no such file" not in str(error).lower():
                raise
            pending.append(page)
            continue
        shutil.copy2(temp, root / "pdf" / f"page_{page:04d}.pdf")
        temp.unlink(missing_ok=True)
        done += 1
    if done:
        merge_volume(root, volume, total)
    return pending


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    volume = int(args[0])
    pdf_path, root, _header, _canonical = VOLUMES[volume]
    backup = root.parent / f"{root.name}_retry" / "before_redraw"
    notes = apply_draft_corrections(volume, root, backup)
    extracted, category, first_contents = page_context(volume)
    used: dict[str, list[int]] = {}
    failed: list[tuple[int, str]] = []
    (backup / "pdf").mkdir(parents=True, exist_ok=True)
    for path in sorted((root / "drafts").glob("page_*.json")):
        draft = json.loads(path.read_text(encoding="utf-8"))
        page = int(draft["pdf_page"])
        english = draft.get("text") or ""
        if not english.strip():
            failed.append((page, "no draft text"))
            continue
        target = root / "pdf" / f"page_{page:04d}.pdf"
        temp = target.with_suffix(".new.pdf")
        try:
            writer = redraw_page(page, volume, pdf_path, root, extracted[page], english, category[page], first_contents, temp)
        except Exception as error:  # a page that cannot be written keeps its old PDF
            temp.unlink(missing_ok=True)
            failed.append((page, str(error)[:80]))
            continue
        if target.exists() and not (backup / "pdf" / target.name).exists():
            shutil.copy2(target, backup / "pdf" / target.name)
        os.replace(temp, target)
        used.setdefault(writer, []).append(page)
    merged = merge_volume(root, volume, len(extracted))
    print(json.dumps({"corrections": notes, "pages_by_writer": {k: len(v) for k, v in used.items()}, "failed": failed, "merged": str(merged)}, ensure_ascii=False, indent=1))
    try:  # the structural checks of src/book_qa.py, as a reminder of what a person still has to look at
        from book_qa import run as qa_run

        report = qa_run(volume)
        counts = {check: len(items) for check, items in sorted(report.findings.items())}
        print(f"book_qa: {sum(len(v) for v in report.repairs.values())} certain repairs waiting on {len(report.repairs)} pages; findings {counts}; see data/review/qa_volume{volume}.md")
    except Exception as error:  # the redraw itself is done
        print(f"book_qa could not run: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

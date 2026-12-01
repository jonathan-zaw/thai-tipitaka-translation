"""Numbered lists that the Thai page prints side by side, set side by side in the English.

The Thai text layer lists such items one after another, so the English draft does too. The
measured positions of the Thai lines say which numbered items share a row. Each row is then
matched to the English items by count and by consecutive numbers, never by line order alone;
when the counts or the numbers disagree the page is left as the writer would have drawn it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

_THAI_NUMBER = re.compile(r"(?:คือ\s+)?(?<![๐-๙\dก-ฮ])[๐-๙ตถ]{1,3}(?:\s*[-–]\s*[๐-๙]{1,3})?\s*[.,]\s*(?=[^\s๐-๙]|$)")  # the scan reads the digit ๓ as ต
_ENGLISH_NUMBER = re.compile(r"^(\d{1,3})(?:\s*[–-]\s*\d{1,3})?\.\s+\S")
_HEAD_END = ("คือ",)
_HEAD_COUNT = re.compile(r"มี\s*[๐-๙]+\s*(?:สูตร|วรรค)")  # a list heading whose closing word the scan misread


@dataclass(frozen=True)
class Row:
    """One printed row of numbered items: how many, an optional label, and whether it heads a list."""

    items: int
    label: str
    head: bool
    x0: float


def _body_lines(doc, page: int):
    """Every text line of a page with its box. (Footnotes are not told apart: the attempts to do so, by size or
    by the separator rule, lost body items on list pages more often than they helped.)"""
    found = []
    top = 0.11 * doc[page - 1].rect.height  # the running header, which carries section numbers of its own
    for block in doc[page - 1].get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text and line["bbox"][3] > top:
                found.append((tuple(line["bbox"]), text))
    return found


def _lines(pdf_path: Path, page: int):
    doc = pymupdf.open(pdf_path)
    try:
        return _body_lines(doc, page)
    finally:
        doc.close()


def source_rows(pdf_path: Path, page: int) -> list[Row] | None:
    """The numbered rows of a Thai page, top to bottom. None when the page cannot be read."""
    try:
        lines = _lines(pdf_path, page)
    except Exception:
        return None
    lines.sort(key=lambda item: (item[0][1], item[0][0]))
    clusters: list[list] = []
    for bbox, text in lines:
        centre = (bbox[1] + bbox[3]) / 2
        if clusters and abs(clusters[-1][0] - centre) <= 0.5 * (bbox[3] - bbox[1]):
            clusters[-1][1].append((bbox, text))
        else:
            clusters.append([centre, [(bbox, text)]])
    rows: list[Row] = []
    for _centre, members in clusters:
        members.sort(key=lambda item: item[0][0])
        numbered = [(bbox, text) for bbox, text in members if _THAI_NUMBER.match(text)]
        if not numbered:
            continue
        items = sum(len(_THAI_NUMBER.findall(text)) for _bbox, text in numbered)
        label = " ".join(text for bbox, text in members if not _THAI_NUMBER.match(text) and bbox[0] < numbered[0][0][0])
        head = items == 1 and (numbered[0][1].rstrip().endswith(_HEAD_END) or bool(_HEAD_COUNT.search(numbered[0][1])))
        rows.append(Row(items, label, head, numbered[0][0][0]))
    return rows


def arrange(blocks, rows: list[Row] | None):
    """The blocks with side-by-side items merged into grid blocks, or the same blocks when nothing matches."""
    from translation_pdf import PdfBlock

    if not rows or not any(row.items >= 2 or row.head or row.label for row in rows):
        return blocks
    numbered = [i for i, block in enumerate(blocks) if block.kind == "item" and _ENGLISH_NUMBER.match(block.text)]
    if len(numbered) != sum(row.items for row in rows):
        return blocks
    out = list(blocks)
    replace: dict[int, object] = {}
    drop: set[int] = set()
    position = 0
    previous_label: int | None = None  # index of the labelled block rows may be stacked under
    previous_x = 0.0
    for row in rows:
        at = numbered[position : position + row.items]
        position += row.items
        if row.items >= 2:
            spans = [tuple(int(n) for n in re.findall(r"\d+", _ENGLISH_NUMBER.match(blocks[i].text).group(0))) for i in at]
            # an entry such as ``7–13.`` runs to its last number; the next entry follows it
            # the cells of a row follow one another (1, 2) or are the same item of two parallel columns (1, 1)
            if any(spans[k + 1][0] not in (spans[k][-1] + 1, spans[k][0]) for k in range(len(spans) - 1)):
                return blocks
            replace[at[0]] = PdfBlock("grid", "\t".join(blocks[i].text for i in at))
            drop.update(at[1:])
            previous_label = None
        elif row.head:
            replace[at[0]] = PdfBlock("subhead", blocks[at[0]].text)
            previous_label = None
        elif row.label:
            first = at[0]
            before = blocks[first - 1] if first else None
            if before is None or before.kind not in {"paragraph", "heading"} or len(before.text) > 40 or first - 1 in replace:
                previous_label = None
                continue
            replace[first - 1] = PdfBlock("labelled", "\t".join((before.text, blocks[first].text)))
            drop.add(first)
            previous_label = first - 1
            previous_x = row.x0
        elif previous_label is not None and abs(row.x0 - previous_x) <= 4:
            replace[previous_label] = PdfBlock("labelled", replace[previous_label].text + "\t" + blocks[at[0]].text)
            drop.add(at[0])
        else:
            previous_label = None
            replace[at[0]] = PdfBlock("grid", blocks[at[0]].text)  # a lone item of a side-by-side list keeps the list's indent
    arranged = [replace.get(i, block) for i, block in enumerate(blocks) if i not in drop]
    for i in range(len(arranged) - 1):
        line = arranged[i]
        # a short unnumbered line that introduces a list, as ``Peyyāla has 2 items:``, is centered as the Thai prints it
        if line.kind == "paragraph" and len(line.text) <= 50 and not line.text.endswith(".") and arranged[i + 1].kind in {"subhead", "grid"}:
            arranged[i] = PdfBlock("subhead", line.text)
    # the two column titles of a table of parallel items sit over its first row, as the Thai prints them
    k = 0
    while k < len(arranged) - 2:
        a, b, c = arranged[k : k + 3]
        if a.kind == "heading" and b.kind == "heading" and c.kind == "grid" and c.text.count("\t") == 1 and len(a.text) < 90 and len(b.text) < 90:
            arranged[k : k + 2] = [PdfBlock("grid_bold", a.text + "\t" + b.text)]
        k += 1
    return tuple(arranged)




def _thai_number(text: str) -> int | None:
    match = _THAI_NUMBER.match(text)
    if match is None:
        return None
    digits = re.sub(r"[^๐-๙ต]", "", match.group(0)).replace("ต", "๓").translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    return int(digits) if digits else None


def _reorder_items(blocks, pdf_path: Path, page: int):
    """Numbered English items put in the order the Thai page prints them.

    The text layer reads a two-column list down the left column and then down the right (1, 3, 5 ... 2, 4, 6),
    and a spread of two printed pages row by row, so the draft follows that order. The English items match the
    Thai numbered lines one for one, with the same number on each. The Thai line positions then give the order:
    left printed page before right, rows top to bottom, left to right within a row. The slots the items
    occupy do not move; only the items are placed in them again.
    """
    try:
        doc = pymupdf.open(pdf_path)
        rect = doc[page - 1].rect
        width = rect.width if rect.width > rect.height else 2 * rect.width  # halves matter only on a spread of two printed pages
        found = []
        for bbox, text in _body_lines(doc, page):
            if _THAI_NUMBER.match(text):
                if len(_THAI_NUMBER.findall(text)) > 1:
                    return blocks
                found.append((tuple(bbox), _thai_number(text)))
        doc.close()
    except Exception:
        return blocks
    from translation_pdf import PdfBlock

    # a bold run such as ``7–13. Dutiyajjhānasuttādi`` is a list entry like the others
    blocks = tuple(PdfBlock("item", b.text) if b.kind == "heading" and _ENGLISH_NUMBER.match(b.text) and not re.search(r"(?i)(niddesa|kathā|vāra)$|^\d+(?:[–-]\d+)?\.\s+(?:Explanation|Exposition|Discussion|Treatise|Section) (?:of|on)\b", b.text.strip()) else b for b in blocks)
    slots = [i for i, block in enumerate(blocks) if block.kind == "item" and _ENGLISH_NUMBER.match(block.text)]
    if len(slots) != len(found) or len(slots) < 4:
        return blocks
    english = [int(_ENGLISH_NUMBER.match(blocks[i].text).group(1)) for i in slots]
    if sum(1 for e, (_b, t) in zip(english, found) if t == e) < 0.8 * len(slots):
        return blocks
    keyed = []
    for index, (bbox, _n) in enumerate(found):
        keyed.append(((bbox[0] + bbox[2]) / 2 >= width / 2, (bbox[1] + bbox[3]) / 2, bbox[0], index))
    # rows within a half share a height to within half a line
    order = []
    for half in (False, True):
        part = sorted((k for k in keyed if k[0] == half), key=lambda k: (k[1], k[2]))
        rows: list[list] = []
        for k in part:
            height = max(1.0, found[k[3]][0][3] - found[k[3]][0][1])
            if rows and abs(rows[-1][0] - k[1]) <= 0.5 * height:
                rows[-1][1].append(k)
            else:
                rows.append([k[1], [k]])
        for _y, members in rows:
            order.extend(m[3] for m in sorted(members, key=lambda m: m[2]))
    if order == list(range(len(order))):
        return blocks
    out = list(blocks)
    for slot, source in zip(slots, order):
        out[slot] = blocks[slots[source]]
    return tuple(out)


def reorder_items(blocks, pdf_path: Path, page: int):
    """``_reorder_items``, then the page's own number put back at the top when the text layer left it mid-page."""
    out = _reorder_items(blocks, pdf_path, page)
    if out is blocks:
        return blocks
    try:
        doc = pymupdf.open(pdf_path)
        height = doc[page - 1].rect.height
        folio = None
        for block in doc[page - 1].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"]).strip()
                if re.fullmatch(r"\[\s*[๐-๙]{1,3}\s*\]", text) and line["bbox"][3] < 0.2 * height:
                    folio = text
        doc.close()
    except Exception:
        return out
    if folio is None:
        return out
    number = folio.strip("[] ").translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    at = next((i for i, b in enumerate(out) if b.kind == "marker" and b.text.strip("[] ") == number), None)
    if at is None or at == 0:
        return out
    from translation_pdf import PdfBlock

    return (PdfBlock("page_number", out[at].text),) + out[:at] + out[at + 1 :]


def pair_table_rows(pdf_path: Path, page: int):
    """The longest two-column table of short, unnumbered cells on the Thai page.

    Returns (rows, column_major): the number of rows (0 when none) and whether the text layer prints the
    left column down and then the right column, instead of cell after cell along each row.
    """
    try:
        doc = pymupdf.open(pdf_path)
        width = doc[page - 1].rect.width
        lines = _body_lines(doc, page)
        doc.close()
    except Exception:
        return 0, False
    text_order = {id(item): n for n, item in enumerate(lines)}
    ordered = sorted(lines, key=lambda item: (item[0][1], item[0][0]))
    clusters: list[list] = []
    for item in ordered:
        bbox = item[0]
        centre = (bbox[1] + bbox[3]) / 2
        if clusters and abs(clusters[-1][0] - centre) <= 0.5 * (bbox[3] - bbox[1]):
            clusters[-1][1].append(item)
        else:
            clusters.append([centre, [item]])
    best, run, best_run = 0, [], []
    for _centre, members in clusters:
        members.sort(key=lambda item: item[0][0])
        two = (
            len(members) == 2
            and all((item[0][2] - item[0][0]) < 0.45 * width for item in members)
            and members[1][0][0] - members[0][0][2] > 12
            and not any(_THAI_NUMBER.match(item[1]) for item in members)
        )
        if two:
            run.append(members)
            if len(run) > best:
                best, best_run = len(run), list(run)
        else:
            run = []
    if best < 4:
        return 0, False
    # row-major: the two cells of a row are neighbours in the text layer; column-major: they are a whole column apart
    gaps = [abs(text_order[id(row[0])] - text_order[id(row[1])]) for row in best_run]
    return best, sum(1 for g in gaps if g > 1) > len(gaps) / 2


def pair_table(blocks, found):
    """A run of exactly ``2 * rows`` short blocks, which the text layer prints cell after cell, becomes the table's rows."""
    from translation_pdf import PdfBlock

    rows, column_major = found
    if rows <= 0:
        return blocks
    short = [b.kind in {"heading", "paragraph", "item"} and len(b.text) < 120 and "\n" not in b.text for b in blocks]
    i = 0
    while i < len(blocks):
        if not short[i]:
            i += 1
            continue
        j = i
        while j < len(blocks) and short[j]:
            j += 1
        start = i
        located = False
        if j - i > 2 * rows and column_major:
            # the table sits inside a longer run of short lines: its two column titles end in a colon
            fits = [o for o in range(i, j - 2 * rows + 1) if blocks[o].text.rstrip().endswith(":") and blocks[o + rows].text.rstrip().endswith(":")]
            if len(fits) == 1:
                start = fits[0]
                located = True
            elif not fits:  # the two column titles are headings, one at the start of each column
                headed = [o for o in range(i, j - 2 * rows + 1) if blocks[o].kind == "heading" and blocks[o + rows].kind == "heading" and not any(b.kind == "heading" for b in blocks[o + 1 : o + rows])]
                if len(headed) == 1:
                    start = headed[0]
                    located = True
        if j - start >= 2 * rows and (start != i or located or j - i == 2 * rows):
            i = start
            j = start + 2 * rows
            out = list(blocks[:i])
            for k in range(rows):
                if column_major:
                    left, right = blocks[i + k], blocks[i + rows + k]
                else:
                    left, right = blocks[i + 2 * k], blocks[i + 2 * k + 1]
                out.append(PdfBlock("grid_bold" if k == 0 and left.kind == "heading" and right.kind == "heading" else "grid", left.text + "\t" + right.text))
            return tuple(out) + tuple(blocks[j:])
        i = j
    return blocks


def lift_folio(blocks, pdf_path: Path, page: int):
    """The page's own number, printed alone at the top of the Thai page, drawn in the header row.

    A first marker such as ``[29]`` is a body marker when the page opens with numbered text, so it would be set
    in bold at the head of the text. When the Thai page prints that same number alone in its top margin the
    marker is the folio.
    """
    from translation_pdf import PdfBlock

    if any(b.kind == "page_number" for b in blocks):
        return blocks
    try:
        doc = pymupdf.open(pdf_path)
        height = doc[page - 1].rect.height
        folio = None
        for block in doc[page - 1].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"]).strip()
                if re.fullmatch(r"\[\s*[๐-๙]{1,3}\s*\]", text) and line["bbox"][3] < 0.2 * height:
                    folio = text
        doc.close()
    except Exception:
        return blocks
    if folio is None:
        return blocks
    number = folio.strip("[] ").translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    for at, b in enumerate(blocks[:3]):
        if b.kind == "marker" and b.text.strip("[] ") == number:
            return (PdfBlock("page_number", b.text),) + tuple(blocks[:at]) + tuple(blocks[at + 1 :])
    return blocks

"""Draw an abbreviation page in the columns of the printed page.

The source page is a table. Each row has an abbreviation, then up to three
more cells, and a few centered headings split the table. The Thai text layer
gives every word with its position, so the cells of a row are the runs of
words separated by a wide gap. The English draft has one line per row with the
cells run together, and the model kept the rows in order.

A row is drawn in columns only when the English row can be split into exactly
as many cells as the Thai row: one English word for each Thai word, with
``Piṭaka`` kept with the word before it (the Thai writes ``อภิธมฺมปิฏก`` as one word).
A parenthetical such as ``(Abhinava)`` is drawn on a second line under its cell, as the page prints it. A page whose rows or headings do not match in number is refused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from translation_pdf import PDF_REPLACEMENTS, _dropped_characters, bold_font_path, font_path_for

CELL_GAP = 20.0
LINE_TOLERANCE = 5.0
GAP = 16.0
HEADING_MIN_X = 190.0
CELL_HEADING_MIN_X = 150.0  # a lone cell this far right of the abbreviation column is a heading
FOLIO = re.compile(r"^\[[\s๐-๙0-9]+\]$")  # the scan sometimes puts a space inside the brackets


@dataclass(frozen=True)
class SourceLine:
    x: tuple[float, ...]
    y_bottom: float
    cells: tuple[str, ...]
    word_counts: tuple[int, ...]
    y_cells: tuple[float, ...] = ()


def source_lines(pdf_path: Path, pdf_page: int, gap: float = CELL_GAP) -> tuple[tuple[float, float], list[SourceLine]]:
    """The page size and the lines of the source page, top to bottom."""
    page = pymupdf.open(pdf_path)[pdf_page - 1]
    words = sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list] = []
    for word in words:
        centre = (word[1] + word[3]) / 2
        if lines and abs(centre - lines[-1][0]) <= LINE_TOLERANCE:
            lines[-1][1].append(word)
        else:
            lines.append([centre, [word]])
    result: list[SourceLine] = []
    for _, members in lines:
        members.sort(key=lambda w: w[0])
        cells: list[list] = [[members[0]]]
        for word in members[1:]:
            if word[0] - cells[-1][-1][2] > gap or word[4].startswith("(") or cells[-1][0][4].startswith("("):
                cells.append([word])
            else:
                cells[-1].append(word)
        result.append(
            SourceLine(
                x=tuple(cell[0][0] for cell in cells),
                y_bottom=max(w[3] for w in members),
                cells=tuple(" ".join(w[4] for w in cell) for cell in cells),
                word_counts=tuple(len(cell) for cell in cells),
                y_cells=tuple(max(w[3] for w in cell) for cell in cells),
            )
        )
    return (page.rect.width, page.rect.height), result


def split_english_row(line: str, word_counts: tuple[int, ...]) -> tuple[str, ...] | None:
    """One English word per Thai word, or None when the line does not fit."""
    tokens: list[str] = []
    for token in line.split():
        if tokens and token == "Piṭaka":
            tokens[-1] = f"{tokens[-1]} {token}"
        else:
            tokens.append(token)
    if len(tokens) != sum(word_counts):
        return None
    cells, index = [], 0
    for count in word_counts:
        cells.append(" ".join(tokens[index : index + count]))
        index += count
    return tuple(cells)


def column_plan(pdf_path: Path, pdf_page: int, english: str):
    """Rows to draw as (x, y, text) per cell, headings, the folio, and a refusal reason."""
    size, lines = source_lines(pdf_path, pdf_page)
    english_lines = [line.strip() for line in english.splitlines() if line.strip()]
    folio = next((line for line in english_lines if re.fullmatch(r"\[\d+\]", line)), None)
    english_lines = [line for line in english_lines if line != folio]
    # every row starts with an abbreviation that has a full stop; a heading does not
    headings_en = [line for line in english_lines if "." not in line.split()[0]]
    rows_en = [line for line in english_lines if line not in headings_en]
    thai_folio = next((l for l in lines if len(l.cells) == 1 and FOLIO.match(l.cells[0])), None)
    body = [l for l in lines if l is not thai_folio]
    headings_th = [l for l in body if len(l.cells) == 1 and l.x[0] > HEADING_MIN_X]
    rows_th = [l for l in body if l not in headings_th]
    # a line that starts with "(...)" continues the cell above it, and may hold more cells of that row
    merged: list[tuple[SourceLine, list[SourceLine]]] = []
    for line in rows_th:
        if merged and line.cells[0].startswith("("):
            merged[-1][1].append(line)
        else:
            merged.append((line, []))
    if len(headings_th) != len(headings_en):
        return None, f"{len(headings_th)} Thai headings but {len(headings_en)} English headings"
    if len(merged) != len(rows_en):
        return None, f"{len(merged)} Thai rows but {len(rows_en)} English rows"
    scale_x, scale_y = 595 / size[0], 842 / size[1]
    drawn: list[tuple[str, float, float, str]] = []
    for (line, extra), text in zip(merged, rows_en):
        cells = [(x, y, th, n) for x, y, th, n in zip(line.x, line.y_cells, line.cells, line.word_counts)]
        under: list[tuple[float, float]] = []
        for follow in extra:
            under.append((follow.x[0], follow.y_cells[0]))
            cells += [(x, y, th, n) for x, y, th, n in zip(follow.x[1:], follow.y_cells[1:], follow.cells[1:], follow.word_counts[1:])]
        cells.sort(key=lambda c: c[0])
        split = split_english_row(text, tuple(c[3] for c in cells))
        if split is None:
            return None, f"row {text!r} has {len(text.split())} words but the Thai row has {sum(c[3] for c in cells)}"
        previous_x = previous_y = 0.0
        for (x, y, th, _n), cell in zip(cells, split):
            if th.startswith("("):
                drawn.append(("under", previous_x * scale_x, previous_y * scale_y, cell))
            else:
                drawn.append(("cell", x * scale_x, y * scale_y, cell))
                previous_x, previous_y = x, y
    for line, text in zip(headings_th, headings_en):
        drawn.append(("heading", 0.0, line.y_bottom * scale_y, text))
    if thai_folio is not None and folio is not None:
        drawn.append(("folio", thai_folio.x[0] * scale_x, thai_folio.y_bottom * scale_y, folio))
    return drawn, None



_LOCATOR_TH = re.compile(r"^[๐-๙0-9][๐-๙0-9,\-–—•\s]*/+\s*[๐-๙0-9,][๐-๙0-9/,\-–—•\s.]*$")  # volume/page locators such as ๕๔/๒๘๙ or ๑๓๗-๑๔๐/๗๔-๗๕
_LOCATOR_BODY = r"\d[\d\-–—/]*(?:,\s*\d[\d\-–—/]*)*[,.]?"  # spaces only after a comma, so "Matters 3 89/458" is the term "Matters 3"
_TERM_THEN_LOCATOR = re.compile(rf"^(.*?\S)\s+({_LOCATOR_BODY})$")
_LOCATOR_EN = re.compile(rf"^{_LOCATOR_BODY}$")
_WESTERN = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def _locator_key(text: str) -> str:
    return re.sub(r"/{2,}", "/", re.sub(r"-{2,}", "-", re.sub(r"[\s•]", "", text.translate(_WESTERN).replace("–", "-").replace("—", "-")))).rstrip(",.")  # the scan sometimes doubles a hyphen


def index_plan(pdf_path: Path, pdf_page: int, english: str, splits: dict[str, list[str]] | None = None):
    """An index page: each term at its place with its locators, and the group headings between them.

    The Thai locators are numbers, so every English locator must read the same digits as the Thai one
    at the same place; the terms are then paired in order. Anything else is refused.
    """
    size, lines = source_lines(pdf_path, pdf_page)
    thai_folio = next((l for l in lines if len(l.cells) == 1 and FOLIO.match(l.cells[0])), None)
    bare_folio = None
    if thai_folio is None and lines and len(lines[0].cells) == 1 and re.fullmatch(r"[๐-๙o]\s?[๐-๙o]{0,3}\s?[๐-๙o]?", lines[0].cells[0]):
        thai_folio = lines[0]  # the folio printed without brackets at the top of an index page (the scan may read ๐ as o)
        bare_folio = lines[0].cells[0].translate(_WESTERN).replace("o", "0").replace(" ", "")
    items_th: list[tuple[str, float, float, str]] = []  # kind, x, y, thai
    loc_xs = sorted(x for line in lines for x, cell in zip(line.x, line.cells) if _LOCATOR_TH.match(cell))
    loc_x = loc_xs[len(loc_xs) // 2] if loc_xs else 300.0
    for line in lines:
        if line is thai_folio:
            continue
        if len(line.cells) == 1 and line.x[0] > HEADING_MIN_X and not _LOCATOR_TH.match(line.cells[0]):
            items_th.append(("heading", 0.0, line.y_bottom, line.cells[0]))
            continue
        for x, y, cell in zip(line.x, line.y_cells, line.cells):
            cell = re.sub(r"(?<=[๐-๙,])['’`´](?=[๐-๙])", "", cell)  # a speck the scan put inside a locator
            if splits and cell in splits and splits[cell] == [""]:
                continue  # the rest of a locator the scan cut in two, read together with the cell before it
            if splits and cell in splits and len(splits[cell]) == 1:
                cell = splits[cell][0]  # a reviewed reading of one cell (locators the scan ran together without a comma)
            if splits and cell in splits:  # two locators the scan ran together, one for this row and one for the next
                rows = [b.y_bottom - a.y_bottom for a, b in zip(lines, lines[1:]) if b.y_bottom > a.y_bottom]
                step = sorted(rows)[len(rows) // 2] if rows else 21.0
                items_th += [("loc", x, y + n * step, piece) for n, piece in enumerate(splits[cell])]
                continue
            glued = None if _LOCATOR_TH.match(cell) else re.match(r"^([^๐-๙0-9]*[ก-๙][^๐-๙0-9]*?)\s+([๐-๙][๐-๙,\-–—•\s.]*/\s*[๐-๙].*)$", cell)
            if glued and _LOCATOR_TH.match(glued.group(2)):  # a term and its locators the scan set in one cell
                items_th += [("term", x, y, glued.group(1).strip()), ("loc", x + 120.0 if len(glued.group(2)) > 30 else max(loc_x, x + 120.0), y, glued.group(2))]
                continue
            bare = re.fullmatch(r"[๐-๙]{4,6}", cell) is not None and x > loc_x - 60  # a locator printed without its slash
            items_th.append(("loc" if _LOCATOR_TH.match(cell) or bare else "term", x, y, cell))
    english_lines = [line.strip() for line in english.splitlines() if line.strip()]
    english_lines = [part for line in english_lines for part in (re.split(r"(?<=\d) (?=[^\W\d_])", line) if len(re.findall(r"\d (?=[^\W\d_])", line)) >= 4 and "/" in line else [line])]  # terms and locators run together on one line
    english_lines = [piece.strip().rstrip(".") if len(line.split("; ")) >= 4 else piece for line in english_lines for piece in (line.split("; ") if len(line.split("; ")) >= 4 else [line])]  # a page the draft ran together as "term loc; term loc; ..."
    joined: list[str] = []
    for text in english_lines:  # a locator the scan wrapped ("192/" then "196", or "147-" then "151/619") is one locator
        if joined and joined[-1].endswith(("/", "-", "–")) and re.fullmatch(r"\d[\d,\s\-–/.]*", text):
            joined[-1] += text
        else:
            joined.append(text)
    english_lines = joined
    folio = next((line for line in english_lines if re.fullmatch(r"\[\d+\]", line)), None) or bare_folio
    items_en: list[tuple[str, str]] = []
    for line in english_lines:
        if line == folio or re.fullmatch(r"\d{1,4}", line) and len(items_en) == 0:
            continue  # the folio, written with or without brackets
        if _LOCATOR_LINE.match(line) and "/" in line:
            items_en.append(("loc", line))
            continue
        both = _TERM_THEN_LOCATOR.match(line)
        if both and ("/" in both.group(2) or re.fullmatch(r"\d{4,6}", both.group(2))):
            items_en += [("text", both.group(1)), ("loc", both.group(2))]
        else:
            items_en.append(("text", line))
    if sum(1 for k, *_ in items_th if k == "loc") < 3:
        return None, "fewer than three locators, so this is not an index page"
    if [("loc" if k == "loc" else "text") for k, *_ in items_th] != [k for k, _ in items_en]:
        return _index_plan_by_terms(items_th, items_en, thai_folio, folio, size)
    scale_x, scale_y = 595 / size[0], 842 / size[1]
    drawn: list[tuple[str, float, float, str]] = []
    for (kind, x, y, thai), (_, text) in zip(items_th, items_en):
        if kind == "loc":
            if _locator_key(thai) != _locator_key(text):  # the draft broke a long locator list at other places than the Thai
                return _index_plan_by_terms(items_th, items_en, thai_folio, folio, size)
            drawn.append(("cell", x * scale_x, y * scale_y, text.replace("—", "-")))
        elif kind == "heading":
            drawn.append(("heading", 0.0, y * scale_y, text))
        else:
            drawn.append(("cell", x * scale_x, y * scale_y, text))
    if thai_folio is not None and folio is not None:
        drawn.append(("folio", thai_folio.x[0] * scale_x, thai_folio.y_bottom * scale_y, folio))
    return drawn, None



_LOCATOR_LINE = re.compile(r"^[\d\-–—/,.\s]+$")


def _index_plan_by_terms(items_th, items_en, thai_folio, folio, size):
    """Terms in the draft follow the Thai terms in order, but its locators may not stand beside them.

    The locators are numbers, so each one is drawn from the Thai cell beside its term with the digits
    written in Western figures. The draft's locators are only a check: they must hold the same numbers.
    """
    terms_th = [item for item in items_th if item[0] != "loc"]
    terms_en = [text for kind, text in items_en if kind == "text"]
    if len(terms_th) != len(terms_en):
        return None, f"{len(terms_th)} Thai terms but {len(terms_en)} English terms"
    thai_numbers = sorted(t for kind, _x, _y, cell in items_th if kind == "loc" for t in _locator_key(cell).split(",") if t)
    english_numbers = sorted(t for kind, text in items_en if kind == "loc" for t in _locator_key(text).split(",") if t)
    if thai_numbers != english_numbers:
        from collections import Counter

        only_thai = sorted((Counter(thai_numbers) - Counter(english_numbers)).elements())
        only_english = sorted((Counter(english_numbers) - Counter(thai_numbers)).elements())
        return None, f"the draft's locators are not the Thai page's locators (Thai only {only_thai[:6]}, English only {only_english[:6]})"
    scale_x, scale_y = 595 / size[0], 842 / size[1]
    texts = iter(terms_en)
    drawn: list[tuple[str, float, float, str]] = []
    for kind, x, y, cell in items_th:
        if kind == "loc":
            drawn.append(("cell", x * scale_x, y * scale_y, ", ".join(cell.translate(_WESTERN).replace("–", "-").replace("—", "-").replace("•", "").replace(" ", "").split(","))))
        elif kind == "heading":
            drawn.append(("heading", 0.0, y * scale_y, next(texts)))
        else:
            drawn.append(("cell", x * scale_x, y * scale_y, next(texts)))
    if thai_folio is not None and folio is not None:
        drawn.append(("folio", thai_folio.x[0] * scale_x, thai_folio.y_bottom * scale_y, folio))
    return drawn, None



_DOTTED_TH = re.compile(r"^([๐-๙]+(?:\.[๐-๙]+)+|[๐-๙]+\.)\s*(.*)$")
_DOTTED_EN = re.compile(r"^(\d+(?:\.\d+)+|\d+\.)\s+(.*)$")
_TITLE_THEN_DESCRIPTION = re.compile(r"^(\S+)\s+((?:Verses|Verse|Chapter|The Verses|The Chapter)\b.*)$")


def dotted_plan(pdf_path: Path, pdf_page: int, english: str):
    """An outline: each numbered title (1.6.7 …) at its place with its description beside or below it.

    The dotted numbers read the same in Thai and English, so every Thai entry is paired with the English
    entry that has the same number; each description is set in the column the Thai uses. Anything else is refused.
    """
    size, lines = source_lines(pdf_path, pdf_page)
    thai_folio = next((l for l in lines if len(l.cells) == 1 and FOLIO.match(l.cells[0])), None)
    entries: list[dict] = []
    for line in lines:
        if line is thai_folio:
            continue
        match = _DOTTED_TH.match(line.cells[0])
        if match:
            number = match.group(1).translate(_WESTERN)
            entries.append({"number": number, "x": line.x[0], "y": line.y_cells[0], "y_bottom": line.y_bottom, "desc_x": line.x[1] if len(line.cells) > 1 else None, "second_cell": len(line.cells) > 1, "has_title_text": bool(match.group(2))})
        elif entries:
            if entries[-1]["desc_x"] is None:
                entries[-1]["desc_x"] = line.x[0]
        else:
            return None, "text before the first entry"  # a page that opens with a paragraph is not an outline
    columned = [e for e in entries if not e["number"].endswith(".")]  # entries of a true outline have their description in a second column
    if len(entries) < 5 or len(columned) < 4 or sum(1 for e in columned if e["second_cell"]) < 0.6 * len(columned):
        return None, "not an outline page"
    english_lines = [line.strip() for line in english.splitlines() if line.strip()]
    folio = next((line for line in english_lines if re.fullmatch(r"\[\d+\]", line)), None)
    groups: list[list] = []  # [number, title line, description lines]
    for line in english_lines:
        found = _DOTTED_EN.match(line)
        if found:
            groups.append([found.group(1), found.group(2), []])
        elif groups and line != folio:
            groups[-1][2].append(line)
        elif not groups and line != folio and not re.fullmatch(r"\d{1,4}", line):
            return None, "English text before the first entry"
    import difflib

    thai_numbers = [e["number"] for e in entries]
    english_numbers = [g[0] for g in groups]
    if sorted(english_numbers) == sorted(thai_numbers) and english_numbers != thai_numbers:
        pool = list(groups)  # the draft lists the entries in another order than the page; pair them by number
        groups = [pool.pop(next(i for i, g in enumerate(pool) if g[0] == n)) for n in thai_numbers]
        english_numbers = thai_numbers
    paired: list[tuple[dict, list]] = []
    extra: list[tuple[int, list]] = []  # entries the draft has and the Thai text layer lost: placed between their neighbours
    if len(groups) == len(entries):
        # the scan misreads a digit now and then (๘ for ๔), so equal counts with most numbers agreeing pair in order
        if sum(1 for a, b in zip(thai_numbers, english_numbers) if a == b) < 0.75 * len(entries):
            return None, f"{len(entries)} Thai numbers and {len(groups)} English numbers do not match in order"
        paired = list(zip(entries, groups))
    else:
        matcher = difflib.SequenceMatcher(None, thai_numbers, english_numbers, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                paired += [(entries[i1 + k], groups[j1 + k]) for k in range(i2 - i1)]
            elif tag == "insert":
                extra += [(len(paired), groups[j]) for j in range(j1, j2)]
            elif tag == "replace" and i2 - i1 == j2 - j1:  # a digit the scan misread
                paired += [(entries[i1 + k], groups[j1 + k]) for k in range(i2 - i1)]
            else:
                return None, f"{len(entries)} Thai numbers and {len(groups)} English numbers do not match in order"
    placed: list[tuple[dict, list]] = []
    for position, group in extra:
        before = paired[position - 1][0] if position > 0 else None
        after = paired[position][0] if position < len(paired) else None
        if before is None or after is None:
            return None, "an entry the Thai page lost is at the edge of the page"
        placed.append(({"number": group[0], "x": after["x"] if len(group[0].split(".")) > 2 else before["x"] - (3.0 if len(group[0].split(".")) <= 2 else 0), "y": (before["y"] + after["y"]) / 2, "y_bottom": (before["y_bottom"] + after["y_bottom"]) / 2, "desc_x": after["desc_x"], "second_cell": after.get("second_cell", False) and len(group[0].split(".")) > 2, "has_title_text": True}, group))
    entries_groups = sorted(paired + placed, key=lambda item: item[0]["y"])
    entries = [e for e, _g in entries_groups]
    groups = [g for _e, g in entries_groups]
    scale_x, scale_y = 595 / size[0], 842 / size[1]
    known_x = sorted(e["desc_x"] for e in entries if e["desc_x"] is not None and e["desc_x"] > e["x"] + 40)
    page_desc_x = known_x[len(known_x) // 2] if known_x else None
    drawn: list[tuple[str, float, float, str]] = []
    for index, (entry, (number, title, description)) in enumerate(zip(entries, groups)):
        if entry["desc_x"] is None and page_desc_x is not None and (len(number.split(".")) > 2 or entry.get("second_cell")):
            entry["desc_x"] = page_desc_x  # title and description ran together in one Thai cell; the description goes in the usual column
        tokens = title.replace(": ", " ", 1).split() if re.match(r"^\S+: ", title) else title.split()
        is_heading = (len([part for part in number.split(".") if part]) <= 2 and not entry.get("second_cell") and (not tokens or "vagga" in tokens[0].lower() or not title)) or number.endswith(".")
        if len(tokens) > 1 and not is_heading:
            # the Pali title is one word (a footnote mark may follow it); anything after it is the start of the description
            keep = 2 if re.fullmatch(r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+", tokens[1]) else 1
            title, rest = " ".join(tokens[:keep]), " ".join(tokens[keep:])
            if rest:
                description = [rest] + description
        title = title.rstrip(":")
        text = f"{number} {title}"
        x, y = entry["x"] * scale_x, entry["y"] * scale_y
        if is_heading:  # a chapter heading, set bold and followed by its subtitle
            drawn.append(("bold", x, y, text))
            if description:
                drawn.append(("bold", x, y + 13.0, " ".join(description)))
            continue
        drawn.append(("cell", x, y, text))
        if description:
            desc_x = (entry["desc_x"] if entry["desc_x"] is not None else entry["x"]) * scale_x
            if abs(desc_x - x) < 8:  # the description starts under the title in this outline
                desc_x, top = x + 18.0, y + 14.0
            else:
                top = y
            drawn.append(("paragraph", desc_x, top, " ".join(description)))
    if thai_folio is not None and folio is not None:
        drawn.append(("folio", thai_folio.x[0] * scale_x, thai_folio.y_bottom * scale_y, folio))
    return drawn, None


def write_column_page(path: Path, pdf_path: Path, pdf_page: int, english: str, planner=None) -> str | None:
    """Draw the page at the largest size where no cell touches its neighbour, or say why not."""
    reason = "no size was tried"
    for size in (11.0, 10.5, 10.0, 9.5, 9.0, 8.5):
        reason = _write_column_page(path, pdf_path, pdf_page, english, size, planner or column_plan)
        if reason is None or not reason.startswith(("cells overlap", "a cell runs", "a paragraph does not fit", "a heading does not fit")):
            return reason
    return reason


def _write_column_page(path: Path, pdf_path: Path, pdf_page: int, english: str, size: float, planner) -> str | None:
    drawn, reason = planner(pdf_path, pdf_page, english)
    if drawn is None:
        return reason
    shown = "\n".join(item[3] for item in drawn)
    font_path = font_path_for(shown)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="body", fontfile=str(font_path))
    page.insert_font(fontname="bold", fontfile=str(bold_font_path(font_path)))
    body = pymupdf.Font(fontfile=str(font_path))
    bold = pymupdf.Font(fontfile=str(bold_font_path(font_path)))
    cells_by_row: dict[float, list[list]] = {}

    def row_key(y: float) -> float:
        """Cells whose baselines differ by a few points are in the same printed row."""
        return next((key for key in cells_by_row if abs(key - y) <= 4.0), round(y, 1))

    # a cell wider than the room before the next cell in its row is set on two lines
    room: dict[int, float] = {}
    cell_items = sorted((item for item in drawn if item[0] == "cell"), key=lambda item: (round(item[2] / 8), item[1]))
    for index, (_k, x, y, _t) in enumerate(cell_items):
        following = [other[1] for other in cell_items[index + 1 :] if abs(other[2] - y) <= 4.0 and other[1] > x]
        room[id(cell_items[index])] = (min(following) - GAP - x) if following else (595 - 30 - x)
    for kind, x, y, text in drawn:
        if kind == "heading":
            width = bold.text_length(text, fontsize=size + 1)
            page.insert_text(pymupdf.Point((595 - width) / 2, y), text, fontname="bold", fontsize=size + 1)
        elif kind == "folio":
            page.insert_text(pymupdf.Point(x, y), text, fontname="body", fontsize=size)
        elif kind == "bold":
            if bold.text_length(text, fontsize=size) > 595 - 40 - x:  # a long heading wraps inside the margins
                if page.insert_textbox(pymupdf.Rect(x, y - size, 595 - 40, y + size * 1.3 * 4), text, fontname="bold", fontsize=size) < 0:
                    doc.close()
                    return "a heading does not fit its box"
            else:
                page.insert_text(pymupdf.Point(x, y), text, fontname="bold", fontsize=size)
        elif kind == "paragraph":
            below = [item[2] for item in drawn if item[2] > y + size and item[0] != "folio"]  # the next thing on the page bounds the paragraph
            bottom = max(y + size * 1.3 * 6, (min(below) - size * 1.5) if below else 800.0)
            box = pymupdf.Rect(x, y - size, 595 - x if 595 - x > x + 60 else 595 - 40, bottom)  # a paragraph in the right-hand column runs to the margin
            if page.insert_textbox(box, text, fontname="body", fontsize=size, align=pymupdf.TEXT_ALIGN_JUSTIFY) < 0:
                doc.close()
                return "a paragraph does not fit its box"
        elif kind == "cell":
            available = room.get(id(next((item for item in cell_items if item[1] == x and item[2] == y and item[3] == text), None)), 1e9)
            lines = [text]
            if body.text_length(text, fontsize=size) > available and " " in text:
                words, lines, current = text.split(), [], ""
                for word in words:
                    trial = f"{current} {word}".strip()
                    if current and body.text_length(trial, fontsize=size) > available:
                        lines.append(current)
                        current = word
                    else:
                        current = trial
                lines.append(current)
                if len(lines) > 2 or any(body.text_length(line, fontsize=size) > available for line in lines):
                    lines = [text]
            cells_by_row.setdefault(row_key(y), []).append([x, max(body.text_length(line, fontsize=size) for line in lines), text])
            for number, line in enumerate(lines):
                page.insert_text(pymupdf.Point(x, y + number * (size + 1)), line, fontname="body", fontsize=size)
    for kind, x, y, text in drawn:
        if kind != "under":
            continue
        row = sorted(cells_by_row[row_key(y)])
        index = next(i for i, cell in enumerate(row) if cell[0] == x)
        inline_end = x + row[index][1] + body.text_length(" " + text, fontsize=size)
        following = row[index + 1][0] if index + 1 < len(row) else 595 - 40
        if inline_end + GAP <= following:
            page.insert_text(pymupdf.Point(x + row[index][1] + body.text_length(" ", fontsize=size), y), text, fontname="body", fontsize=size)
            row[index][1] += body.text_length(" " + text, fontsize=size)
        else:
            page.insert_text(pymupdf.Point(x, y + size + 1), text, fontname="body", fontsize=size)
    for kind, px, py, _text in drawn:
        if kind != "paragraph":
            continue
        for cx, cw, ctext in (cell for row_y, cells in cells_by_row.items() if abs(row_y - py) <= 4.0 for cell in cells):
            if cx < px and cx + cw + GAP > px:
                doc.close()
                return f"cells overlap in the row at y={py}: {ctext!r}"
    for y, cells in cells_by_row.items():
        cells.sort()
        for (x0, w0, _), (x1, _, text1) in zip(cells, cells[1:]):
            if x0 + w0 + GAP > x1:
                doc.close()
                return f"cells overlap in the row at y={y}: {text1!r}"
        last_x, last_w, _ = cells[-1]
        if last_x + last_w > 595 - 40:
            doc.close()
            return f"a cell runs past the right margin in the row at y={y}"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc.save(destination)
    doc.close()
    saved = pymupdf.open(destination)
    extracted = "".join(p.get_text() for p in saved)
    saved.close()
    dropped = _dropped_characters(shown.translate(PDF_REPLACEMENTS), extracted)
    if dropped:
        destination.unlink(missing_ok=True)
        return f"the PDF font dropped characters {dropped!r}"
    return None


CELL_TABLE_GAP = 9.0
CELL_PAIR_MINIMUM = 0.75
CELL_COVERED_MINIMUM = 0.75
CELL_CHECKED_SHARE = 0.9


def cell_plan(pdf_path: Path, pdf_page: int, english: str, reviewed: dict[str, str] | None = None):
    """Try the wider cell gap first, then the narrower one. The first reading that fits is used.

    ``reviewed`` gives the English for source cells the draft left out (Thai cell text -> English).
    Such a cell is drawn with that text and does not use up a line of the draft.
    """
    reason = "no reading was tried"
    readings = []
    for gap in (CELL_GAP, CELL_TABLE_GAP, 6.0):
        drawn, reason = _cell_plan(pdf_path, pdf_page, english, gap, reviewed or {})
        if drawn is not None:
            if not reviewed:
                return drawn, None
            # a gap that fuses an abbreviation with its neighbour would leave a reviewed cell unused
            used = sum(1 for cell in drawn if cell[3] in reviewed.values())
            readings.append((used, -len(readings), drawn))
    if readings:
        return max(readings)[2], None
    return None, reason


def _cell_plan(pdf_path: Path, pdf_page: int, english: str, gap: float, reviewed: dict[str, str] | None = None):
    """A table whose draft has one English line per source cell (an abbreviation table).

    Source cells in page order are paired with the draft lines in order. The pairing is
    accepted only when the counts are equal and the Pali cells, which a romanizer can
    read, agree with their English line in nearly every row. Otherwise nothing is drawn.
    """
    import difflib
    import unicodedata

    from translation_pdf import romanize_thai_name

    def fold(text: str) -> str:
        decomposed = unicodedata.normalize("NFD", text.lower())
        return "".join(c for c in decomposed if c.isalpha() and not unicodedata.combining(c))

    size, lines = source_lines(pdf_path, pdf_page, gap=gap)
    english_lines = [line.strip() for line in english.splitlines() if line.strip()]
    thai_folio = next((l for l in lines if len(l.cells) == 1 and FOLIO.match(l.cells[0])), None)
    folio = next((line for line in english_lines if re.fullmatch(r"\[\d+\]", line)), None)
    english_lines = [line for line in english_lines if line != folio]
    cells: list[tuple[str, float, float, str]] = []  # kind, x, y, thai
    rows: list[int] = []  # the source line of each cell, for a reviewed key such as "ทุกข์@14"
    for row, line in enumerate(lines):
        if line is thai_folio:
            continue
        heading = len(line.cells) == 1 and line.x[0] > CELL_HEADING_MIN_X
        for x, y, thai in zip(line.x, line.y_cells, line.cells):
            if thai.startswith("(") and cells and cells[-1][0] == "cell" and (rows[-1] == row or abs(cells[-1][1] - x) <= 40):
                kind, px, py, ptext = cells[-1]
                cells[-1] = (kind, px, py, f"{ptext} {thai}")  # the English line keeps "(Abhinava)" with its cell
                continue
            cells.append(("heading" if heading else "cell", x, y, thai))
            rows.append(row)
    reviewed = reviewed or {}

    def reviewed_text(index: int) -> str | None:
        thai = cells[index][3]
        return reviewed.get(f"{thai}@{rows[index]}", reviewed.get(thai))

    # a draft line made only of words given for reviewed cells is those cells, so it is not paired again
    known = {word for text in reviewed.values() for word in text.split()}
    english_lines = [line for line in english_lines if not reviewed or not all(word in known for word in line.split())]
    pending = [cell for index, cell in enumerate(cells) if reviewed_text(index) is None]
    if reviewed and not pending:
        english_lines = []  # every cell has its reviewed English, so no draft line is paired
    if pending and len(pending) != len(english_lines):
        return None, f"{len(pending)} source cells but {len(english_lines)} English lines"
    checked = passed = 0
    for (kind, x, y, thai), text in zip(pending, english_lines):
        if kind == "cell" and any(mark in thai for mark in "ฺ") or (kind == "cell" and len(thai) > 6 and "." not in thai):
            checked += 1
            stem = thai
            for suffix in ("อฏฺฐกถา", "อฏฐกถา", "ฏีกา", "ปาลิ"):
                stem = stem.replace(suffix, "")
            a, b = fold(romanize_thai_name(stem or thai)), fold(text)
            matcher = difflib.SequenceMatcher(None, a, b)
            covered = sum(block.size for block in matcher.get_matching_blocks()) / max(1, min(len(a), len(b)))
            # a cell may be translated ("Commentary on the Mahāvagga") instead of only romanized
            if matcher.ratio() >= CELL_PAIR_MINIMUM or covered >= CELL_COVERED_MINIMUM:
                passed += 1
    if any(cell[0] == "cell" for cell in pending) and (checked < 3 or passed / checked < CELL_CHECKED_SHARE):
        return None, f"only {passed} of {checked} Pali cells agree with their English line"
    scale_x, scale_y = 595 / size[0], 842 / size[1]
    lines_left = iter(english_lines)
    drawn = []
    for index, (kind, x, y, thai) in enumerate(cells):
        text = reviewed_text(index)
        if text is None:
            text = next(lines_left)
        if text.startswith("**"):  # a reviewed heading, set bold and centered
            kind, text = "heading", text[2:]
        elif text.startswith("|^"):  # a reviewed cell the text layer set between rows: it stands on the row of the cell two before it
            kind, text = "cell", text[2:]
            y = cells[index - 2][2]
        elif text.startswith("|"):  # a reviewed cell that is not a heading, though it stands alone in its row
            kind, text = "cell", text[1:]
        elif text.startswith("¶"):  # a reviewed paragraph, set from this line; the lines after it are empty
            if not text[1:]:
                continue
            kind, text = "paragraph", text[1:]
        drawn.append((kind, x * scale_x, y * scale_y, text))
    if thai_folio is not None and folio is not None:
        drawn.append(("folio", thai_folio.x[0] * scale_x, thai_folio.y_bottom * scale_y, folio))
    return drawn, None

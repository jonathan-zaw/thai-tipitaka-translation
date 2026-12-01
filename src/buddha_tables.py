"""The summary table of the Buddhavaṃsa: one column per Buddha, 22 rows of facts about each.

The draft gives the rows in one of three forms (a line with the values joined by dashes, a label followed by one line per
value, or a paragraph of ``label: value, value, value``). All three are read into the same rows and set as a table.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

ROW_LABELS = [
    "Name of the kappa", "Number of kappas that have passed", "Capital city", "Father", "Mother", "Palaces for the three seasons",
    "Chief queen", "Son", "Period of reigning", "Vehicle used for the Great Renunciation", "Period of practising austerities", "Bodhi tree",
    "Chief male disciple on the right", "Chief male disciple on the left", "Attendant", "Chief female disciple on the right",
    "Chief female disciple on the left", "Height of the physical body", "Lifespan", "Height of the cetiya enshrining the relics",
    "Person who received the prophecy", "Period of fulfilling the perfections",
]
DASHES = {"—", "–", "-", "--", "—-", "—–"}
HEAD = re.compile(r"^(\d{1,2})\.\s+([A-ZĀĪŪṬḌṆṄÑḶṂ][^\d]*?)\s*$")


def _clean(value: str) -> str:
    value = value.strip().strip(".").strip()
    if not value or value in DASHES or set(value) <= set("—–-? "):
        return "-"
    return re.sub(r"\bkappas\b", "aeons", re.sub(r"\bkappa\b", "aeon", value)) if re.search(r"\d", value) else value


def parse_page(draft: str):
    """(title, buddhas, rows {number: [values]}, note, problems)."""
    lines = [line.strip() for line in draft.splitlines() if line.strip()]
    lines = [line for line in lines if not re.fullmatch(r"\d{1,3}", line)]
    note = ""
    if lines and lines[0].lower().startswith("this means"):
        note = " ".join(lines[:2]).replace("This means: ", "").replace("This means:", "").strip()
        lines = lines[2:]
    title = ""
    if lines and lines[0].lower().startswith("table showing"):
        title = lines[0]
        lines = lines[1:]
    text = " ".join(lines)
    problems: list[str] = []
    rows: dict[int, list[str]] = {}
    buddhas: list[str] = []
    first_row_line = next((i for i, line in enumerate(lines) if re.match(r"^1\.\s+(?:Name of|The name of|Kappa)", line, re.I)), None)
    if first_row_line is None:  # a paragraph: "label: value, value, value."
        head = re.search(r"Names? of the Buddhas?:?\s*((?:\d{1,2}\.\s+[^.,]+,?\s*)+)\.", text)
        buddhas = [f"{m.group(1)}. {m.group(2).strip()}" for m in re.finditer(r"(\d{1,2})\.\s+([A-ZĀĪŪṬḌṆṄÑḶṂ][^,.\d]+)", head.group(1))] if head else []
        body = text[head.end():].strip() if head else text
        for piece in re.split(r"(?<=[.!?])\s+(?=\d{1,2}\.\s+[A-Z])", body):
            m = re.match(r"^(\d{1,2})\.\s+([^:]+):\s*(.*?)\.?$", piece.strip())
            if not m:
                problems.append(f"unread row {piece[:40]!r}")
                continue
            rows[int(m.group(1))] = [_clean(v) for v in re.split(r";\s*" if int(m.group(1)) == 6 else r",\s+", m.group(3))]
        return title, buddhas, rows, note, problems
    first_row = next((i for i, line in enumerate(lines) if re.match(r"^1\.\s+(?:Name of|The name of|Kappa)", line, re.I)), None)
    if first_row is None:
        return title, buddhas, rows, note, ["no first row"]
    for line in lines[:first_row]:
        m = HEAD.match(line)
        if m:
            buddhas.append(f"{m.group(1)}. {m.group(2)}")
    index = 0
    for line in lines[first_row:]:
        m = re.match(r"^(\d{1,2})\.\s+(.*)$", line)
        if m and re.search(r"[A-Za-z]", m.group(2)) and (index == 0 or len(rows.get(index, [])) >= len(buddhas) or "—" in m.group(2) or ":" in m.group(2) or not rows.get(index)):
            index += 1
            rest = m.group(2)
            if "—" in rest:
                label, _, values = rest.partition("—")
                pieces = [x.strip() for x in re.split(r"\s+—\s+|\s+—(?=\s)", "— " + values.strip(" :")) if x.strip()]
                rows[index] = _merge_commas(pieces, len(buddhas), label)
                continue
            if ":" in rest and rest.partition(":")[2].strip():
                values = rest.partition(":")[2].strip()
                rows[index] = _merge_commas([x for x in re.split(r"\s+—\s+|\s*;\s*", values.lstrip("— ")) if x.strip()], len(buddhas), "")
                continue
            rows[index] = []
            continue
        if index:
            rows.setdefault(index, []).append(line.strip())
    for number, values in list(rows.items()):  # rows given as one line per value: lists of palaces and label ends
        merged: list[str] = []
        for value in values:
            if merged and merged[-1].endswith(","):
                merged[-1] = f"{merged[-1]} {value}"
            else:
                merged.append(value)
        merged = [_clean(v) for v in merged]
        if len(merged) > len(buddhas) and merged and merged[0][:1].islower():
            merged = merged[1:]
        rows[number] = merged
    return title, buddhas, rows, note, problems


def _merge_commas(pieces: list[str], count: int, label: str) -> list[str]:
    """Values joined by dashes: a piece that ends in a comma continues in the next (a list of palaces); a lowercase
    piece at the start is the end of the label ("Period of practicing — austerities —")."""
    merged: list[str] = []
    for piece in pieces:
        if merged and merged[-1].endswith(","):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    values = [_clean(v) for v in merged]
    if len(values) > count and values and values[0][:1].islower():
        values = values[1:]
    return values


def write_page(target: Path, title: str, buddhas: list[str], rows: dict[int, list[str]], note: str, stars: tuple = ()) -> None:
    """The table on an upright sheet with borders: Buddhas across, the 22 facts down."""
    from translation_pdf import _place, _text_height, bold_font_path, unicode_font_path

    font_file = unicode_font_path()
    count = len(buddhas)
    left, label_width = 50.0, 140.0
    value_width = (495.0 - label_width) / max(count, 1)
    widths = [label_width] + [value_width] * count
    edges = [left]
    for width in widths:
        edges.append(edges[-1] + width)
    for size in (10.0, 9.5, 9.0, 8.5, 8.0, 7.5):
        doc = pymupdf.open()
        sheet = doc.new_page(width=595, height=842)
        sheet.insert_font(fontname="body", fontfile=str(font_file))
        sheet.insert_font(fontname="bold", fontfile=str(bold_font_path(font_file)))
        y = 50.0
        if title:
            _place(sheet, pymupdf.Rect(50, y, 545, y + 20), title, "bold", 14, 1)
            y += 36
        top = y
        sheet.draw_line(pymupdf.Point(edges[0], top), pymupdf.Point(edges[-1], top), width=0.8)

        def draw_row(cells, fonts, y):
            height = max([_text_height(t, w - 8, size, f, str(font_file)) if t else 0 for t, w, f in zip(cells, widths, fonts)] + [size + 4]) + 8
            for index, (text, font) in enumerate(zip(cells, fonts)):
                _place(sheet, pymupdf.Rect(edges[index] + 4, y + 4, edges[index + 1] - 4, y + height - 2), text, font, size, 0)
            sheet.draw_line(pymupdf.Point(edges[0], y + height), pymupdf.Point(edges[-1], y + height), width=0.6)
            return height

        y += draw_row(["Names of the Buddhas"] + buddhas, ["bold"] * (count + 1), y)
        for number in range(1, 23):
            values = list(rows.get(number, []))
            for row, col in stars:
                if row == number and col < len(values):
                    values[col] = values[col] + " *"
            values += ["-"] * (count - len(values))
            y += draw_row([f"{number}. {ROW_LABELS[number - 1]}"] + values[:count], ["bold"] + ["body"] * count, y)
        for x in edges:
            sheet.draw_line(pymupdf.Point(x, top), pymupdf.Point(x, y), width=0.6)
        if note:
            y += 10
            _place(sheet, pymupdf.Rect(50, y, 545, y + 40), "* This means: " + note, "body", size, 0)
            y += 30
        if y <= 800:
            target.parent.mkdir(parents=True, exist_ok=True)
            doc.save(target)
            doc.close()
            return
        doc.close()
    raise ValueError("The table does not fit on the sheet.")

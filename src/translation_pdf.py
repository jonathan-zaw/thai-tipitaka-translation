"""Write an English translation page to PDF without dropping letters.

The built-in PDF fonts, including Helvetica, have no glyphs for letters
such as ā, ū, ṅ, and ḷ, or for curly quotation marks. Inserting text
with those fonts stores a question mark instead. This module embeds a
Unicode font and checks the saved page before keeping it.

The page follows the printed book's arrangement. A title page centers
its opening lines. A later page puts the printed page number, the
running header, and a title fragment on one header row. The body fills
the width of the page. A section title is centered. A contents list
keeps each title on the left and its destination number on the right.
Footnotes sit at the bottom, under a short rule. English may take more
lines than the Thai, or fewer. The line breaks are not copied.

Abbreviations, the subject index, committee lists, front matter, and
blank pages are drawn by ``classified_pdf.py``. That module chooses the
layout from the classifier category and the relationship strategy.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from buddhist_terminology import BUDDHIST_TERMINOLOGY
from contents_glossary import contents_glossary
from pali_romanizer import CONSONANTS, VIRAMA, VOWEL_AFTER, VOWEL_BEFORE


FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
)

PAGE_WIDTH = 595
PAGE_HEIGHT = 842
MARGIN_LEFT = 50
MARGIN_RIGHT = 545
MARGIN_TOP = 48
MARGIN_BOTTOM = 792

SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹"
THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_DIGITS = r"0-9๐-๙"
_MARKER_RE = re.compile(rf"^\[([{_DIGITS}]+)\]\s*(.*)$")
_ITEM_RE = re.compile(rf"^([{_DIGITS}]+)\.\s+(\S.*)$")
_CATALOGUE_RE = re.compile(rf"^\(([{_DIGITS}]+)\)\s+\S")
_OUTLINE_RE = re.compile(rf"^[{_DIGITS}]{{1,2}}\.[{_DIGITS}]{{1,2}}\s+\S")
_PAGE_RE = re.compile(rf"^[{_DIGITS}]{{1,4}}$")
_BRACKETED_PAGE_RE = re.compile(rf"^\[\s*([{_DIGITS}]{{1,4}})\s*\]$")
_FRAGMENT_RE = re.compile(r"^[\[\]]|\]$")
# A finished sentence continues its paragraph. A shorter line after a
# marker, item, or heading is a title of its own.
MAX_CLOSING_HEADING = 60


THAI_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def unicode_font_path() -> Path:
    """Return the first installed font that can draw translation English."""
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    raise FileNotFoundError(
        "No Unicode font found for a translation PDF. "
        "Install Times New Roman, Arial Unicode, Liberation, or DejaVu."
    )


def font_path_for(text: str) -> Path:
    """Use a Thai-capable font when the page still contains Thai letters."""
    if any("\u0e00" <= char <= "\u0e7f" for char in text):
        for candidate in THAI_FONT_CANDIDATES:
            path = Path(candidate)
            if path.is_file():
                return path
    return unicode_font_path()


def bold_font_path(regular: Path) -> Path:
    """Bold companion of the body font, or the body font when none is installed."""
    candidate = regular.with_name(f"{regular.stem} Bold{regular.suffix}")
    if candidate.is_file():
        return candidate
    return regular


PDF_REPLACEMENTS = str.maketrans({"±": "+/-"})

# Times New Roman draws ¹ ² ³ but has no glyph for ⁰ or ⁴ to ⁹, so a footnote
# marker such as ⁵ prints as an empty box. Each missing marker is laid out as a
# spacer sign of about the same width, then redrawn from a font that has it.
SUPERSCRIPT_SPACERS = {"⁰": "˙", "⁴": "˒", "⁵": "˓", "⁶": "˔", "⁷": "˕", "⁸": "˖", "⁹": "˯"}
SUPERSCRIPT_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _must_keep(char: str) -> bool:
    """Letters such as ā and ṅ, and quotation marks. Signs such as ± are not included."""
    if char in "“”‘’—–":
        return True
    if not unicodedata.category(char).startswith("L"):
        return False
    return not (0x0E00 <= ord(char) <= 0x0E7F)


def _dropped_characters(source: str, extracted: str) -> str:
    """Letters the PDF lost, plus any new question marks."""
    missing = [char for char in sorted(set(source)) if _must_keep(char) and char not in extracted]
    if extracted.count("?") > source.count("?"):
        missing.append("?")
    return "".join(missing)


@dataclass(frozen=True)
class PdfBlock:
    """One block of the English page, in reading order."""

    kind: str
    text: str


def layout_blocks(text: str, source_thai: str = "", source_layout=None, keep_paragraphs: bool = False, strict_headings: bool = False) -> tuple[PdfBlock, ...]:
    """Turn translation lines into the printed page's blocks.

    A paragraph marker glued to the next numbered item is split, so
    ``[10] 8. ...`` becomes a marker and then the item. A marker that
    opens a prose paragraph stays at the start of that paragraph. Lines
    that continue a paragraph are joined to it. A Thai scrap left inside
    an English word is replaced from the matching word on the Thai page.
    """
    lines = [line.strip().translate(THAI_DIGITS) for line in text.splitlines() if line.strip()]
    lines = [_glossary_line(line) for line in lines]
    lines = [piece for line in lines for piece in _split_title_and_corner(line)]
    if source_thai:
        lines = [_repair_thai_runs(line, source_thai) for line in lines]
    lines = _drop_untranslated_echoes(lines)
    lines = [line for line in lines if not _mostly_thai(line)]
    if not lines:
        return ()
    lines = _join_opening_continuation(lines)
    if source_layout is not None:
        chart = _chart_blocks(lines, source_layout)
        if chart is not None:
            return chart
        paired = _column_index_blocks(lines, source_layout)
        if paired is not None:
            return paired
    restored = _restore_contents_order(lines, source_thai)
    if restored is not None:
        lines = restored
    body_lines, notes = _peel_footnotes(lines)
    indexed = _expand_collapsed_index(body_lines)
    if _is_index_page(indexed):
        return _index_blocks(indexed) + notes
    counted = _counted_index_blocks(body_lines)
    if counted is not None:
        return counted + notes
    if _is_contents_list(body_lines):
        return _contents_blocks(body_lines) + notes
    if not _has_structure(body_lines):
        return _plain_blocks(body_lines) + notes
    # A preface often prints its page number last. Lift that one number
    # into the header before the body is chosen, on any page.
    # A bare folio, such as 99, is already the page number. A bracket
    # on that page is a paragraph marker, so it is not lifted as well.
    has_folio = any(_PAGE_RE.match(line) for line in body_lines)
    corner = None if has_folio else _sole_corner_index(body_lines)
    corner_line = None
    # A number printed last is still the page number. A number printed
    # first already starts the header, so it stays where it is.
    if corner not in (None, 0):
        corner_line = body_lines[corner]
        body_lines = body_lines[:corner] + body_lines[corner + 1 :]
    body_at = _body_start(body_lines)
    opening_lines = list(body_lines[:body_at])
    if corner_line is not None:
        opening_lines.append(corner_line)
    rest = list(body_lines[body_at:])
    if has_folio:
        rescued = [line for line in opening_lines if _BRACKETED_PAGE_RE.match(line)]
        opening_lines = [line for line in opening_lines if line not in rescued]
        for line in reversed(rescued):
            if rest and (rest[0] == line or rest[0].startswith(f"{line} ")):
                continue
            rest.insert(0, line)
    # The text layer often emits the corner fragment after the story.
    # It still belongs on the header row, on the side opposite the page number.
    late = [line for line in rest if _is_header_fragment(line)]
    rest = [line for line in rest if not _is_header_fragment(line)]
    opening = _opening_blocks(opening_lines + late)
    note_numbers = _superscript_numbers(lines)
    catalogued = _catalogue_blocks(rest)
    roster = None if catalogued is not None else _join_roster(rest)
    if catalogued is not None and sum(block.kind == "catalogue_row" for block in catalogued) >= 4:
        body = catalogued
    elif roster is not None:
        body = _body_blocks(roster, source_thai, note_numbers, keep_paragraphs, strict_headings)
    else:
        body = _body_blocks(rest, source_thai, note_numbers, keep_paragraphs, strict_headings)
    opening, body = _release_long_header(opening, body)
    return opening + body + notes


def _join_opening_continuation(lines: list[str]) -> list[str]:
    """A short first line followed by a lowercase line is the end of a sentence from the page before.

    The text layer breaks such a sentence where the source line has a wide gap, and the page
    writer would otherwise read the short first line as a centered title.
    """
    start = 0
    while start < len(lines) and (_PAGE_RE.match(lines[start]) or _BRACKETED_PAGE_RE.match(lines[start])):
        start += 1
    if start + 1 >= len(lines):
        return lines
    first, second = lines[start], lines[start + 1]
    if (
        len(first) <= 40
        and not first.endswith((".", "?", "!", ":", "]", ")"))
        and not _ITEM_RE.match(first)
        and not _MARKER_RE.match(first)
        and second[:1].isalpha()
        and second[:1].islower()
    ):
        joined, end = f"{first} {second}", start + 2
        while end < len(lines) and not joined.endswith((".", "?", "!", ":")) and lines[end][:1].isalpha() and lines[end][:1].islower():
            joined, end = f"{joined} {lines[end]}", end + 1
        return lines[:start] + [joined] + lines[end:]
    return lines


def write_contents_relationship_pdf(path: Path, rows: tuple[tuple[str, str], ...]) -> None:
    """Draw contents rows whose numbers already come from the source.

    Each row is a title and the destination printed beside that title.
    Digits are not rewritten. A row with an empty number has no destination.
    A second sheet is not written.
    """
    blocks = tuple(
        PdfBlock("contents_row", f"{title.replace(chr(10), ' ')}\n{number}")
        for title, number in rows
    )
    shown = "\n".join(f"{title}\n{number}" for title, number in rows)
    font_path = font_path_for(shown)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = _render_document(blocks, font_path)
    doc.save(destination)
    doc.close()
    saved = pymupdf.open(destination)
    extracted = "".join(page.get_text() for page in saved)
    saved.close()
    dropped = _dropped_characters(shown.translate(PDF_REPLACEMENTS), extracted)
    if dropped:
        destination.unlink(missing_ok=True)
        raise ValueError(f"The PDF font dropped characters {dropped!r}. The file was not kept.")


def write_columns_pdf(path: Path, text: str, columns: int = 2) -> None:
    """A long list that does not fit one column: the lines flow down several columns.

    Used when ``write_translation_pdf`` cannot fit a page. Each line keeps its own row;
    nothing is joined or dropped.
    """
    lines = [line.strip().translate(THAI_DIGITS) for line in text.splitlines() if line.strip()]
    font_path = font_path_for(text)
    gap = 14
    width = (MARGIN_RIGHT - MARGIN_LEFT - gap * (columns - 1)) / columns
    for size in (10, 9, 8, 7, 6):
        doc = pymupdf.open()
        page = _new_page(doc, font_path)
        column, y, fitted = 0, MARGIN_TOP, True
        for line in lines:
            height = max(size + 3, _text_height(line, width, size, "body", str(font_path)))
            if y + height > MARGIN_BOTTOM:
                column, y = column + 1, MARGIN_TOP
                if column >= columns:
                    fitted = False
                    break
            x = MARGIN_LEFT + column * (width + gap)
            page.insert_textbox(pymupdf.Rect(x, y, x + width, y + height), line, fontname="body", fontsize=size)
            y += height + 1
        if fitted:
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            doc.save(destination)
            doc.close()
            saved = pymupdf.open(destination)
            extracted = "".join(p.get_text() for p in saved)
            saved.close()
            dropped = _dropped_characters(text.translate(THAI_DIGITS).translate(PDF_REPLACEMENTS), extracted)
            if dropped:
                destination.unlink(missing_ok=True)
                raise ValueError(f"The PDF font dropped characters {dropped!r}. The file was not kept.")
            return
        doc.close()
    raise ValueError("This list does not fit two columns.")


def write_contents_blocks_pdf(path: Path, blocks: tuple[PdfBlock, ...]) -> None:
    """Draw a contents page from ready blocks: a heading, rows, a page number.

    A heading is bold and centered, a row has its title on the left and its
    destination on the right, and the page number sits in the top corner.
    Nothing is kept unless every special letter survived.
    """
    shown = "\n".join(block.text for block in blocks)
    font_path = font_path_for(shown)
    spacers = _superscript_spacers(shown, font_path)
    if spacers:
        blocks = tuple(PdfBlock(block.kind, block.text.translate(spacers)) for block in blocks)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = _render_document(blocks, font_path)
    if spacers:
        _redraw_superscripts(doc, {SUPERSCRIPT_SPACERS[chr(mark)]: chr(mark) for mark in spacers})
    doc.save(destination)
    doc.close()
    saved = pymupdf.open(destination)
    extracted = "".join(page.get_text() for page in saved)
    saved.close()
    dropped = _dropped_characters(shown.translate(PDF_REPLACEMENTS), extracted)
    if dropped:
        destination.unlink(missing_ok=True)
        raise ValueError(f"The PDF font dropped characters {dropped!r}. The file was not kept.")


def write_translation_pdf(path: Path, text: str, source_thai: str = "", source_layout=None, keep_paragraphs: bool = False, strict_headings: bool = False, grid_rows=None, grid_source=None, figures=(), header=None) -> None:
    """Write one English page and keep it only if every special letter survived."""
    font_path = font_path_for(text)
    text = text.translate(PDF_REPLACEMENTS)
    if header:  # (fragment, title, folio) found by the caller from the Thai header row; those lines are set as the header, not read from the draft
        text = "0\n" + _without_header_lines(text, header)  # a stand-in folio, so the first body lines are not read as a header
    blocks = layout_blocks(text, source_thai, source_layout, keep_paragraphs, strict_headings)
    if header:
        fragment, title, folio = header
        row = [PdfBlock(kind, value) for kind, value in (("fragment", fragment), ("numbered_title", title), ("page_number", folio)) if value]
        rest = []
        leading = True
        for block in blocks:
            if block.kind == "page_number" and block.text == "0":
                continue
            if leading and block.kind in {"title", "numbered_title"}:
                block = PdfBlock("paragraph" if block.text[:1].islower() else "heading", block.text)  # the header row is set above, so a title the layout found is body text
            elif block.kind not in {"title", "numbered_title", "fragment", "page_number"}:
                leading = False
            rest.append(block)
        blocks = tuple(row) + tuple(rest)
    if grid_rows:
        from grid_lists import arrange, reorder_items

        if grid_source is not None:
            blocks = reorder_items(blocks, *grid_source)
        blocks = arrange(blocks, grid_rows)
    if grid_source is not None:
        from grid_lists import pair_table, pair_table_rows

        blocks = pair_table(blocks, pair_table_rows(*grid_source))
        from grid_lists import lift_folio

        blocks = lift_folio(blocks, *grid_source)
    blocks = tuple(
        PdfBlock("heading", block.text)
        if block.kind in {"item", "grid"}
        and "\t" not in block.text
        and i + 1 < len(blocks)
        and (_is_pali_title_above_section(block.text, blocks[i + 1].text, source_thai) or (i > 0 and blocks[i - 1].kind not in {"item", "grid"} and _thai_prints_same_title(block.text, source_thai)))
        else block
        for i, block in enumerate(blocks)
    )
    if figures:  # a picture the Thai page prints (a map): the cropped source image stands where the Thai has it, above the text
        at = next((i for i, block in enumerate(blocks) if block.kind not in {"title", "numbered_title", "page_number", "fragment"}), len(blocks))
        blocks = blocks[:at] + tuple(PdfBlock("figure", f"{image}\t{width}\t{aspect}") for image, width, aspect in figures) + blocks[at:]
    spacers = _superscript_spacers(text, font_path)
    if spacers:
        blocks = tuple(PdfBlock(block.kind, block.text.translate(spacers)) if block.kind != "figure" else block for block in blocks)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = _render_document(blocks, font_path)
    if spacers:
        _redraw_superscripts(doc, {SUPERSCRIPT_SPACERS[chr(mark)]: chr(mark) for mark in spacers})
    doc.save(destination)
    doc.close()

    saved = pymupdf.open(destination)
    extracted = "".join(page.get_text() for page in saved)
    saved.close()
    dropped = _dropped_characters(text, extracted)
    if dropped:
        destination.unlink(missing_ok=True)
        raise ValueError(
            f"The PDF font dropped characters {dropped!r}. The file was not kept."
        )


def _without_header_lines(text: str, header: tuple[str, str, str]) -> str:
    """Drop the header lines (fragment, title, folio, or title and folio on one line) from the first lines of the draft."""
    fragment, title, folio = header
    drop = {fragment, title, folio, f"{title} {folio}", f"{folio} {title}"} - {""}
    lines = text.splitlines()
    seen = 0
    out: list[str] = []
    for line in lines:
        if line.strip() and seen < 20:
            seen += 1
            if line.strip() in drop and (seen <= 6 or line.strip() == folio):
                continue
        out.append(line)
    return "\n".join(out)


def _superscript_spacers(text: str, font_path: Path) -> dict[int, str]:
    """Spacer signs for the superscript digits this page uses and its font lacks.

    Empty when the font draws them, when no fallback font is installed, or when
    the page already holds a spacer sign of its own.
    """
    font = pymupdf.Font(fontfile=str(font_path))
    missing = {mark: spacer for mark, spacer in SUPERSCRIPT_SPACERS.items() if mark in text and not font.has_glyph(ord(mark))}
    if not missing or _superscript_font() is None:
        return {}
    if any(spacer in text for spacer in SUPERSCRIPT_SPACERS.values()):
        return {}
    return {ord(mark): spacer for mark, spacer in missing.items()}


def _superscript_font() -> Path | None:
    for candidate in SUPERSCRIPT_FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            font = pymupdf.Font(fontfile=str(path))
            if all(font.has_glyph(ord(mark)) for mark in SUPERSCRIPT_SPACERS):
                return path
    return None


def _redraw_superscripts(doc: pymupdf.Document, spacer_to_mark: dict[str, str]) -> None:
    """Replace each spacer sign with its superscript digit, same size and place."""
    font_path = _superscript_font()
    assert font_path is not None
    for page in doc:
        found = []
        for block in page.get_text("rawdict")["blocks"]:
            for line in block.get("lines", ()):
                for span in line["spans"]:
                    for char in span["chars"]:
                        if char["c"] in spacer_to_mark:
                            found.append((char, span["size"], span["color"]))
        if not found:
            continue
        for char, _size, _color in found:
            box = pymupdf.Rect(char["bbox"])
            page.add_redact_annot(pymupdf.Rect(box.x0 + 0.5, box.y0, box.x1 - 0.5, box.y1))
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        page.insert_font(fontname="supfont", fontfile=str(font_path))
        for char, size, color in found:
            rgb = (((color >> 16) & 255) / 255, ((color >> 8) & 255) / 255, (color & 255) / 255)
            page.insert_text(pymupdf.Point(*char["origin"]), spacer_to_mark[char["c"]], fontname="supfont", fontsize=size, color=rgb)


def _peel_footnotes(lines: list[str]) -> tuple[list[str], tuple[PdfBlock, ...]]:
    """Gather footnotes. A corner fragment after the note stays in the body.

    The extracted order often prints the header fragment after the
    footnote. Joining every following line into the note would draw
    that fragment on the footnote rule.
    """
    start = next((index for index, line in enumerate(lines) if line[:1] in SUPERSCRIPT), None)
    if start is None:
        return lines, ()
    notes: list[PdfBlock] = []
    lifted: list[str] = []
    for line in lines[start:]:
        if _is_header_fragment(line):
            lifted.append(line)
            continue
        if line[:1] in SUPERSCRIPT or not notes:
            notes.append(PdfBlock("footnote", line))
        else:
            previous = notes[-1]
            notes[-1] = PdfBlock("footnote", f"{previous.text} {line}")
    return lines[:start] + lifted, _in_number_order(notes)


def _in_number_order(notes: list[PdfBlock]) -> tuple[PdfBlock, ...]:
    """Footnotes in ascending order. The text layer can list ⁴ ⁵ before ¹ ² ³."""
    numbers = []
    for note in notes:
        digits = re.match(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", note.text)
        if digits is None:
            return tuple(notes)
        numbers.append(int("".join(str(SUPERSCRIPT.index(char)) for char in digits.group())))
    if len(set(numbers)) != len(numbers):
        return tuple(notes)
    return tuple(note for _, note in sorted(zip(numbers, notes), key=lambda pair: pair[0]))


def _superscript_numbers(lines: list[str]) -> set[str]:
    """Arabic values of superscripts already printed on the page."""
    return {str(SUPERSCRIPT.index(char)) for line in lines for char in line if char in SUPERSCRIPT}


def _drop_untranslated_echoes(lines: list[str]) -> list[str]:
    """Drop a Thai line that repeats the marker of the English line after it.

    The printed page has one paragraph. A model sometimes copies the Thai
    opening and then translates it. The copy is not a second paragraph.
    """
    kept: list[str] = []
    for index, line in enumerate(lines):
        marker = _MARKER_RE.match(line)
        nxt = _MARKER_RE.match(lines[index + 1]) if index + 1 < len(lines) else None
        if (
            marker
            and nxt
            and marker.group(1) == nxt.group(1)
            and _mostly_thai(marker.group(2))
            and not _mostly_thai(nxt.group(2))
        ):
            continue
        kept.append(line)
    return kept


def _glossary_line(line: str) -> str:
    """A line that is exactly one configured term is printed in that English."""
    for thai, english in contents_glossary():
        if line == thai:
            return english
    return line


def _mostly_thai(text: str) -> bool:
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    if not letters:
        return False
    thai = sum(1 for char in letters if "\u0e00" <= char <= "\u0e7f")
    return thai / len(letters) >= 0.5


_THAI_RUN = re.compile(r"[A-Za-z\u0100-\u024f]*[\u0e01-\u0e3a\u0e40-\u0e4e]+")
_HAN_AKAT = "\u0e31"
_THAI_SKIP = set("\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e46")
_DANGLING_WORDS = {
    "a", "an", "the", "of", "in", "on", "to", "for", "and", "or", "by",
    "with", "from", "as", "that", "which",
}
_QUOTE_TAILS = "\"'”’»"


def finish_broken_sentences(pages: list[str]) -> list[str]:
    """Complete a page that stops mid-sentence with the next page's opening.

    The next entry must be the following printed page. An empty entry is a
    page with no English, and nothing is borrowed from it. The borrowed
    words are removed from the next page so the sentence is not printed twice.
    """
    finished = [page for page in pages]
    for index in range(len(finished) - 1):
        if not finished[index].strip() or not finished[index + 1].strip():
            continue
        current, following = _borrow_sentence(finished[index], finished[index + 1])
        if current is None:
            continue
        finished[index] = current
        finished[index + 1] = following
    return finished


def _borrow_sentence(current: str, following: str) -> tuple[str | None, str]:
    current_lines = current.splitlines()
    filled = [line.strip().translate(THAI_DIGITS) for line in current_lines if line.strip()]
    if _is_contents_list(filled):
        return None, following
    prose_at = _last_prose_index(current_lines)
    if prose_at is None or not _unfinished_prose(current_lines[prose_at]):
        return None, following
    following_lines = following.splitlines()
    continuation_at = _first_prose_index(following_lines)
    if continuation_at is None:
        return None, following
    taken, rest = _first_sentence(following_lines[continuation_at].strip())
    if not taken:
        return None, following
    current_lines[prose_at] = _without_ellipsis(current_lines[prose_at]) + " " + taken
    if rest:
        following_lines[continuation_at] = rest
    else:
        del following_lines[continuation_at]
    return "\n".join(current_lines), "\n".join(following_lines)


def _last_prose_index(lines: list[str]) -> int | None:
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip() and not _skippable_tail(lines[index]):
            return index
    return None


def _first_prose_index(lines: list[str]) -> int | None:
    for index, line in enumerate(lines):
        if line.strip() and not _leading_chrome(line):
            return index
    return None


def _skippable_tail(line: str) -> bool:
    text = line.strip().translate(THAI_DIGITS)
    if not text or text[:1] in SUPERSCRIPT:
        return True
    if _PAGE_RE.match(text):
        return True
    if _FRAGMENT_RE.search(text) and len(text) <= 40:
        return True
    if text.endswith(",") or text[:1].islower():
        return False
    words = re.findall(r"[A-Za-z\u0100-\u024f]+", text)
    if words and words[-1].lower() in _DANGLING_WORDS:
        return False
    return bool(_is_running_header_piece(text) and len(text) <= 80)


def _leading_chrome(line: str) -> bool:
    text = line.strip().translate(THAI_DIGITS)
    if not text or _mostly_thai(text):
        return True
    if _PAGE_RE.match(text):
        return True
    if _FRAGMENT_RE.search(text) and len(text) <= 40:
        return True
    if _ITEM_RE.match(text):
        return True
    return bool(_is_running_header_piece(text))


def _unfinished_prose(line: str) -> bool:
    text = _sentence_core(line)
    if not text:
        return False
    if text.endswith("...") or text.endswith("…"):
        return True
    if text.endswith((".", "?", "!")):
        return False
    if text.endswith(",") or text[:1].islower():
        return True
    words = re.findall(r"[A-Za-z\u0100-\u024f]+", text)
    if words and words[-1].lower() in _DANGLING_WORDS:
        return True
    return len(text) > 80 and not _is_running_header_piece(text)


def _without_ellipsis(line: str) -> str:
    """Drop a trailing ``and...`` so the next page's words can finish the list."""
    text = line.rstrip()
    if text.endswith("..."):
        text = text[:-3].rstrip()
    elif text.endswith("…"):
        text = text[:-1].rstrip()
    else:
        return text
    if text.lower().endswith(" and"):
        text = text[:-4].rstrip()
    return text


def _sentence_core(line: str) -> str:
    text = line.strip().translate(THAI_DIGITS)
    while text and (text[-1] in SUPERSCRIPT or text[-1] in _QUOTE_TAILS):
        text = text[:-1].rstrip()
    return text


def _first_sentence(text: str) -> tuple[str, str]:
    """Split after the first real sentence ending. A short abbreviation is kept."""
    index = 0
    while index < len(text):
        char = text[index]
        if char in ".?!":
            word = _word_before(text, index)
            if char == "." and len(word) < 3:
                index += 1
                continue
            end = index + 1
            while end < len(text) and text[end] in _QUOTE_TAILS:
                end += 1
            if end >= len(text) or text[end].isspace():
                return text[:end].strip(), text[end:].strip()
        index += 1
    return text.strip(), ""


def _word_before(text: str, index: int) -> str:
    end = index
    while end > 0 and text[end - 1].isalpha():
        end -= 1
    return text[end:index]


def _repair_thai_runs(line: str, source: str) -> str:
    """Replace a Thai scrap in an English line with the Roman form of its source word."""
    if _mostly_thai(line) or not any("\u0e00" <= char <= "\u0e7f" for char in line):
        return line

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        run = "".join(char for char in token if "\u0e00" <= char <= "\u0e7f")
        word = _thai_word_containing(source, run)
        roman = romanize_thai_name(word)
        if not roman:
            return token
        latin = token[: len(token) - len(run)]
        folded = roman.lower()
        if latin and folded.startswith(latin.lower()):
            return latin + roman[len(latin):]
        shared = 0
        for left, right in zip(latin.lower(), folded):
            if left != right:
                break
            shared += 1
        if latin and shared < 3:
            return token
        if latin[:1].isupper() or not latin:
            return roman[:1].upper() + roman[1:]
        return roman

    return _THAI_RUN.sub(replace, line)


def _thai_word_containing(source: str, run: str) -> str:
    start = source.find(run)
    if start < 0:
        return ""
    left = start
    right = start + len(run)
    while left > 0 and "\u0e00" <= source[left - 1] <= "\u0e7f":
        left -= 1
    while right < len(source) and "\u0e00" <= source[right] <= "\u0e7f":
        right += 1
    return source[left:right].strip()


def romanize_thai_name(text: str) -> str:
    """Romanize one Thai-script name.

    Mai han-akat, the mark ั, takes the next consonant as the syllable coda,
    so เกสกัมพล becomes kesakambala.
    """
    if not text:
        return ""
    out: list[str] = []
    chars = list(text)
    index = 0
    length = len(chars)
    while index < length:
        char = chars[index]
        if char in _THAI_SKIP or char.isspace():
            if char.isspace():
                out.append(" ")
            index += 1
            continue
        if char in VOWEL_BEFORE:
            vowel = VOWEL_BEFORE[char]
            index += 1
            if index < length and chars[index] in CONSONANTS:
                consonant = CONSONANTS[chars[index]]
                index += 1
                closed = _closed_syllable(chars, index)
                if closed is not None:
                    coda, index = closed
                    out.append(consonant + vowel + coda)
                    continue
                out.append(consonant + vowel + _vowel_marks(chars, index)[0])
                index = _vowel_marks(chars, index)[1]
            else:
                out.append(vowel)
            continue
        if char in CONSONANTS:
            consonant = CONSONANTS[char]
            index += 1
            if index < length and chars[index] == VIRAMA:
                out.append(consonant)
                index += 1
                continue
            closed = _closed_syllable(chars, index)
            if closed is not None:
                coda, index = closed
                out.append(consonant + "a" + coda)
                continue
            marks, index = _vowel_marks(chars, index)
            out.append(consonant + ("a" if not marks else "") + marks)
            continue
        index += 1
    return "".join(out)


def _closed_syllable(chars: list[str], index: int) -> tuple[str, int] | None:
    if (
        index + 1 < len(chars)
        and chars[index] == _HAN_AKAT
        and chars[index + 1] in CONSONANTS
    ):
        return CONSONANTS[chars[index + 1]], index + 2
    return None


def _vowel_marks(chars: list[str], index: int) -> tuple[str, int]:
    marks = ""
    while index < len(chars) and chars[index] in VOWEL_AFTER:
        mark = VOWEL_AFTER[chars[index]]
        marks = mark if marks in {"", "a"} and mark in "āiīuū" else marks + mark
        index += 1
    return marks, index


def _join_roster(lines: list[str]) -> list[str] | None:
    """One person on a committee list is one entry, not a stack of headings.

    The name is numbered. The lines under it are the degree and the office,
    each too short to be its own paragraph. A prose item is a sentence, so
    a long line keeps the normal body.
    """
    indexes = [index for index, line in enumerate(lines) if _ITEM_RE.match(line)]
    if len(indexes) < 4 or indexes[0] != 0:
        return None
    numbered = set(indexes)
    if any(len(line) > 70 or line.endswith(":") or _MARKER_RE.match(line) for index, line in enumerate(lines) if index not in numbered):
        return None
    if any(re.search(r"(?:sutta|vagga|saṃyutta)\b", lines[index], re.I) for index in indexes):
        return None  # a list of sutta or vagga titles, with the text under each, is not a committee roster
    joined: list[str] = []
    current = ""
    for line in lines:
        if _ITEM_RE.match(line):
            if current:
                joined.append(current)
            current = line
            continue
        current = f"{current} — {line}" if current else line
    if current:
        joined.append(current)
    return joined


def _plain_blocks(lines: list[str]) -> tuple[PdfBlock, ...]:
    """A short opening title is centered. The paragraphs under it fill the page."""
    if lines and _plain_title(lines[0]):
        return (PdfBlock("heading", lines[0]),) + tuple(PdfBlock("paragraph", line) for line in lines[1:])
    return tuple(PdfBlock("paragraph", line) for line in lines)


def _plain_title(line: str) -> bool:
    """A title such as Preface, not the first sentence of the page."""
    if len(line) > 60 or line[:1].islower():
        return False
    return not line.endswith((".", "?", "!", ",", ";", ":"))


def _has_structure(lines: list[str]) -> bool:
    return any(
        _PAGE_RE.match(line) or _MARKER_RE.match(line) or _ITEM_RE.match(line) or line[:1] in "[ ]"
        for line in lines
    )


_PAIR_LABEL = re.compile(r"^(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth) pair$")


def _body_start(lines: list[str]) -> int:
    """Index of the first body line.

    The running header is one short title, one printed page number, and a
    title fragment. The next short title is a section heading in the body.
    A sentence after the page number is body text.
    """
    seen_page_number = False
    seen_title = False
    has_folio = any(_PAGE_RE.match(line) for line in lines)
    label = next((index for index, line in enumerate(lines) if _PAIR_LABEL.match(line)), None)
    if label is not None and label <= 2:
        return label  # the label of a pair of items is body text, not a running header
    if not has_folio:
        numbered = [index for index, line in enumerate(lines) if _ITEM_RE.match(line)]
        # lines of running prose above the first item are body text, not a header
        if len(numbered) >= 4 and not any(_is_body_prose(line) and not _ITEM_RE.match(line) for line in lines[: numbered[0]]):
            return numbered[0]
    corner = None if has_folio else _sole_corner_index(lines)
    for index, line in enumerate(lines):
        if _PAGE_RE.match(line) or (corner is not None and index == corner):
            seen_page_number = True
            continue
        # A paragraph marker printed before the folio is not the header.
        # The folio still belongs on the header row.
        if has_folio and not seen_page_number and _BRACKETED_PAGE_RE.match(line):
            continue
        if _is_header_fragment(line):
            continue
        if _MARKER_RE.match(line):
            return index
        if _CATALOGUE_RE.match(line) or _OUTLINE_RE.match(line):
            return index
        if re.match(r"^Sutta \d+ On\b", line):
            return index  # a numbered sutta title in a list of them, never the running header
        if seen_page_number and not _is_running_header_piece(line):
            return index
        if _is_running_header_piece(line):
            if seen_title and seen_page_number:
                return index
            seen_title = True
            continue
        if not seen_page_number and _ITEM_RE.match(line) and line.endswith((".", "?", "!")):
            return index
        # A sentence is body text even when the printed page number is
        # still ahead. A short title before that sentence stays in the header.
        if _is_body_prose(line):
            return index
    return len(lines)


def _is_body_prose(line: str) -> bool:
    """A sentence or a long list entry, not a short title-page line.

    A homage such as "Homage to the Blessed One, the Arahant..." stays
    with the series title. A doctrine line or a paragraph does not.
    """
    if _MARKER_RE.match(line) or _PAGE_RE.match(line) or _is_header_fragment(line):
        return False
    if len(line) > 80:
        return True
    return bool(_ITEM_RE.match(line) and len(line.split()) >= 8)


def _split_title_and_corner(line: str) -> tuple[str, ...]:
    """Separate a running title from a corner fragment printed on the same line.

    The corner opens with a bracket and a section number and has no closing
    bracket. The title stays in the center of the header. The fragment stays
    on the side opposite the printed page number.
    """
    match = re.match(
        rf"^(?P<title>\S.*?)\s+(?P<fragment>\[[{_DIGITS}]{{1,3}}[a-z]?\.\s+[^\[\]]+)$",
        line,
    )
    if match is None:
        return (line,)
    title = match.group("title").strip()
    fragment = match.group("fragment").strip()
    if len(title) > 90 or len(fragment) > 40:
        return (line,)
    if title[:1].islower() or title.endswith((".", "?", "!", ",", ";", ":")):
        return (line,)
    return (title, fragment)


def _is_header_fragment(line: str) -> bool:
    """A corner title such as ``[1. Brahmajāla`` or ``Sutta]``.

    A closed marker such as ``[54]`` is a paragraph number, not the corner.
    """
    if _MARKER_RE.match(line) or _ITEM_RE.match(line) or _PAGE_RE.match(line):
        return False
    if len(line) > 40 or line.endswith((".", "?", "!")):
        return False
    return ("[" in line) != ("]" in line)


def _is_running_header_piece(line: str) -> bool:
    """A fragment or a short title that belongs on the header row."""
    if _MARKER_RE.match(line) or _ITEM_RE.match(line) or _PAGE_RE.match(line):
        return False
    if _CATALOGUE_RE.match(line) or _OUTLINE_RE.match(line):
        return False
    if _FRAGMENT_RE.search(line):
        return True
    if line[:1].islower() or len(line) > 90 or line.endswith((".", "?", "!", ":")):
        return False
    return True


def _destination_number(line: str, following: str = "") -> str | None:
    """A contents locator.

    A bare number such as 43 is a destination. A bracket such as [1] is a
    destination only when it does not introduce the next numbered item or a
    prose sentence. ``[16]`` before ``6. The ascetic...`` is a paragraph
    marker, and so is ``[6]`` before ``Bhikkhus, even if others...``.
    """
    if _PAGE_RE.match(line):
        return line
    marker = _MARKER_RE.match(line)
    if marker and not marker.group(2) and not _ITEM_RE.match(following) and not _opens_prose(following):
        return f"[{marker.group(1)}]"
    return None


def _opens_prose(line: str) -> bool:
    """A sentence that a paragraph marker introduces.

    A contents title such as ``About impossible things`` is not a sentence.
    """
    if not line or _ITEM_RE.match(line) or _MARKER_RE.match(line) or _PAGE_RE.match(line):
        return False
    if line[:1] in "\"'“”‘’":
        return True
    if any(mark in line for mark in ",;:"):
        return True
    return line.endswith((".", "?", "!")) and len(line.split()) >= 6


_LOCATOR_TOKEN_RE = re.compile(r"^\d+(?:-\d+)?/\d+(?:-\d+)?$")


def _locator_text(line: str) -> str:
    return line.replace("–", "-").replace("—", "-").strip().strip(",")


def _is_locator_line(line: str) -> bool:
    """A subject-index locator line, such as ``196/146, 235/176-178``."""
    text = _locator_text(line)
    if "/" not in text or not re.fullmatch(r"[\d][\d\s,./\-]+", text):
        return False
    parts = [part.strip() for part in text.split(",") if part.strip()]
    return bool(parts) and all(_LOCATOR_TOKEN_RE.fullmatch(part) for part in parts)


def _split_index_entry(line: str) -> tuple[str, str] | None:
    """A term and its locators printed on the same line."""
    if _is_locator_line(line) or _PAGE_RE.match(line):
        return None
    match = re.search(r"\d+(?:-\d+)?/\d+", line)
    if match is None or match.start() == 0:
        return None
    term = line[: match.start()].strip()
    locators = line[match.start() :].strip()
    if not term or term[:1].isdigit() or not _is_locator_line(locators):
        return None
    return term, locators


_LOCATOR_RUN_RE = re.compile(
    r"\d+(?:-\d+)?/\d+(?:-\d+)?(?:\s*[,;]\s*\d+(?:-\d+)?/\d+(?:-\d+)?)*"
)


def _collapsed_index_pieces(line: str) -> list[str] | None:
    """Several index entries printed as one line, back into one entry each.

    A citation inside a sentence is left alone. The gaps between locator
    runs have to be short terms.
    """
    text = line.replace("–", "-").replace("—", "-").strip()
    if text.count("/") < 4 or ". " in text or "(Trans" in text or text[:1] in "¹²³⁴⁵⁶⁷⁸⁹⁰":
        return None
    matches = list(_LOCATOR_RUN_RE.finditer(text))
    if len(matches) < 2:
        return None
    pieces: list[str] = []
    cursor = 0
    for match in matches:
        term = text[cursor : match.start()].strip(" ;,")
        if not term or term[:1].isdigit() or len(term) > 60 or not any(char.isalpha() for char in term):
            return None
        pieces.append(f"{term} {match.group().strip()}")
        cursor = match.end()
    tail = text[cursor:].strip(" ;,.")
    if tail:
        if len(tail) > 60 or not any(char.isalpha() for char in tail):
            return None
        pieces.append(tail)
    return pieces


def _expand_collapsed_index(lines: list[str]) -> list[str]:
    expanded: list[str] = []
    for line in lines:
        pieces = _collapsed_index_pieces(line)
        expanded.extend(pieces if pieces is not None else [line])
    return expanded


_COUNTED_INDEX_RE = re.compile(r"^(?P<term>.+?):\s*(?P<count>\d+)\s*\((?P<locs>[^)]+)\)$")


def _counted_index_blocks(lines: list[str]) -> tuple[PdfBlock, ...] | None:
    """An index line such as ``Foundations of mindfulness: 4 (165/111)``.

    The term stays on the left. The count and the locators stay on the right.
    """
    blocks: list[PdfBlock] = []
    rows = 0
    for line in lines:
        if _PAGE_RE.match(line) or _BRACKETED_PAGE_RE.match(line):
            blocks.append(PdfBlock("page_number", line))
            continue
        match = _COUNTED_INDEX_RE.match(line)
        if match is None or not re.search(r"\d+/\d+", match.group("locs")):
            if "/" in line or len(line) > 80 or ". " in line:
                return None
            blocks.append(PdfBlock("heading", line))
            continue
        locators = f"{match.group('count')} ({match.group('locs').strip()})"
        blocks.append(PdfBlock("index_row", f"{match.group('term').strip()}\n{locators}"))
        rows += 1
    if rows < 4:
        return None
    return tuple(blocks)


# Index headwords the saved draft left in Thai. The wording is the
# English this volume already uses for the same word.
_INDEX_HEADWORDS = {
    "พระพรหม": "Brahmā",
    "พระพลานามัย": "full strength",
    "พระพุทธ": "the Buddha",
    "พระพุทธจักษุ": "the Buddha-eye",
    "พระพุทธเจ้า": "the Buddha",
    "พระพุทธพจน์": "the Buddha's word",
    "พระพุทธสรีระ": "the Buddha's body",
    "พระโพธิสัตว์": "the Bodhisatta",
    "พระภารทวาชะ": "Bhāradvāja",
    "พระภาษิต": "the Buddha's utterance",
    "พระภิยโยสะ": "Bhiyyosa",
    "พระมหากษัตริย์": "a great king",
    "พระมหากัสสปเถระ": "the venerable Mahākassapa",
    "พระมหากัสสปะ": "Mahākassapa",
    "พระมหาวีระ": "the great hero",
    "พระมุนี": "the Sage",
    "พระโมคคัลลานะ": "Moggallāna",
    "พระรัตนตรัย": "the Triple Gem",
    "พระราชกุมาร": "a royal prince",
}


def _index_headword(thai: str) -> str | None:
    text = thai.strip()
    for source, english in contents_glossary():
        if text == source:
            return english
    return _INDEX_HEADWORDS.get(text)


def _layout_index_pairs(layout) -> tuple[tuple[str, str], str | None] | None:
    """Terms on the left and locators on the right, one row at a time.

    The text layer often reads the whole left column before the right
    column. The boxes still share a row.
    """
    kept = [line for line in layout.lines if (line.text or "").strip()]
    folio = None
    terms = []
    locators = []
    for line in kept:
        text = line.text.strip().translate(THAI_DIGITS)
        if _PAGE_RE.match(text) or _BRACKETED_PAGE_RE.match(text):
            folio = text
            continue
        if "/" in text and re.search(r"\d/\d", text):
            locators.append(line)
            continue
        if line.bbox[0] < 180 and any(char.isalpha() for char in text):
            terms.append(line)
    if len(terms) < 4 or len(locators) < 4:
        return None
    term_x = sorted(line.bbox[0] for line in terms)[len(terms) // 2]
    locator_x = sorted(line.bbox[0] for line in locators)[len(locators) // 2]
    if locator_x < term_x + 40:
        return None
    terms.sort(key=lambda line: line.bbox[1])
    pairs: list[tuple[str, str]] = []
    for index, term in enumerate(terms):
        top = term.bbox[1] - 4
        bottom = terms[index + 1].bbox[1] - 4 if index + 1 < len(terms) else 10_000
        owned = [
            line.text.strip().translate(THAI_DIGITS).replace("–", "-").replace("—", "-")
            for line in locators
            if top <= line.bbox[1] < bottom
        ]
        if not owned:
            return None
        pairs.append((term.text.strip(), " ".join(owned)))
    return tuple(pairs), folio


def _column_index_blocks(lines: list[str], layout) -> tuple[PdfBlock, ...] | None:
    """Put each English term back on the locator row it has in the source."""
    found = _layout_index_pairs(layout)
    if found is None:
        return None
    pairs, folio = found
    english_terms: list[str] = []
    english_folio = None
    for line in lines:
        if _PAGE_RE.match(line) or _BRACKETED_PAGE_RE.match(line):
            english_folio = line
            continue
        if re.search(r"\d/\d", line):
            continue
        english_terms.append(line)
    if len(english_terms) == len(pairs):
        labels = english_terms
    else:
        labels = []
        for thai, _locators in pairs:
            label = _index_headword(thai)
            if not label:
                return None
            labels.append(label)
    blocks: list[PdfBlock] = []
    page_number = english_folio or folio
    if page_number:
        blocks.append(PdfBlock("page_number", page_number))
    for label, (_thai, locators) in zip(labels, pairs):
        blocks.append(PdfBlock("index_row", f"{label}\n{locators}"))
    return tuple(blocks)


def _drop_leading_count(lines: list[str]) -> list[str]:
    """A chart sometimes repeats 1, 2, 3 above the table. The table keeps its own."""
    index = 0
    expected = 1
    while index < len(lines) and lines[index] == str(expected):
        index += 1
        expected += 1
    if index >= 4:
        return lines[index:]
    return lines


def _chart_header_band(layout) -> list | None:
    lines = [line for line in layout.lines if (line.text or "").strip()]
    title_y = None
    for line in lines:
        if "แผนภูมิ" in line.text and len(line.text.strip()) <= 48:
            title_y = line.bbox[1]
    if title_y is None:
        return None
    below = sorted((line for line in lines if line.bbox[1] > title_y + 8), key=lambda line: line.bbox[1])
    if not below:
        return None
    bands: list[list] = [[below[0]]]
    for line in below[1:]:
        if abs(line.bbox[1] - bands[-1][0].bbox[1]) <= 8:
            bands[-1].append(line)
        else:
            bands.append([line])
    for band in bands:
        short = [line for line in band if len(line.text.strip()) <= 40]
        if len(short) >= 3:
            return sorted(short, key=lambda line: line.bbox[0])
    return None


def _compress_header(lines: list[str], columns: int) -> list[str] | None:
    if len(lines) < columns:
        return None
    kept = list(lines)
    while len(kept) > columns:
        join_at = next((index for index, line in enumerate(kept[:-1]) if line.endswith(" of")), None)
        if join_at is None:
            singles = [index for index, line in enumerate(kept[:-1]) if len(line.split()) == 1]
            if not singles:
                return None
            join_at = singles[-1]
        kept[join_at] = f"{kept[join_at]} {kept[join_at + 1]}"
        del kept[join_at + 1]
    return kept


def _pack_chart_group(group: list[str], columns: int) -> list[str] | None:
    if len(group) < columns:
        return None
    cells = list(group[:columns])
    for extra in group[columns:]:
        folded = extra.casefold()
        bare = extra.replace(",", "").replace(" ", "").lstrip("-")
        if extra.startswith("-") or bare.isdigit() or folded == "participants":
            cells[-2] = f"{cells[-2]} {extra}".strip()
        elif any(word in folded for word in ("year", "life", "people", "era")):
            cells[-1] = f"{cells[-1]} {extra}".strip()
        elif columns > 3:
            cells[3] = f"{cells[3]} {extra}".strip()
        else:
            cells[-1] = f"{cells[-1]} {extra}".strip()
    return cells


def _chart_rows(table: list[str], columns: int) -> list[list[str]] | None:
    if columns >= 3 and len(table) >= columns and len(table) % columns == 0:
        return [table[start : start + columns] for start in range(0, len(table), columns)]
    header_end = next((index for index, line in enumerate(table) if re.fullmatch(r"\d{1,2}", line)), None)
    if header_end is None:
        return None
    header = _compress_header(table[:header_end], columns)
    if header is None:
        return None
    groups: list[list[str]] = []
    current: list[str] = []
    for line in table[header_end:]:
        if re.fullmatch(r"\d{1,2}", line) and current:
            groups.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        groups.append(current)
    if len(groups) < 2:
        return None
    rows = [header]
    for group in groups:
        packed = _pack_chart_group(group, columns)
        if packed is None:
            return None
        rows.append(packed)
    return rows


def _chart_blocks(lines: list[str], layout) -> tuple[PdfBlock, ...] | None:
    """A แผนภูมิ page: the introduction, then one table."""
    header = _chart_header_band(layout)
    if header is None:
        return None
    columns = len(header)
    body = _drop_leading_count(lines)
    title_at = next((index for index, line in enumerate(body) if line.casefold().startswith("chart")), None)
    if title_at is None:
        return None
    rows = _chart_rows(body[title_at + 1 :], columns)
    if rows is None:
        return None
    blocks: list[PdfBlock] = []
    for line in body[:title_at]:
        if _PAGE_RE.match(line) or _BRACKETED_PAGE_RE.match(line):
            blocks.append(PdfBlock("page_number", line))
        else:
            blocks.append(PdfBlock("chart_prose", line))
    blocks.append(PdfBlock("chart_title", body[title_at]))
    blocks.extend(PdfBlock("chart_row", "\t".join(row)) for row in rows)
    return tuple(blocks)


def _is_index_page(lines: list[str]) -> bool:
    """Several term-and-locator rows, not a sentence that mentions one locator."""
    found = 0
    for line in lines:
        if _is_locator_line(line) or _split_index_entry(line) is not None:
            found += 1
    return found >= 4


def _index_blocks(lines: list[str]) -> tuple[PdfBlock, ...]:
    """One row keeps the term on the left and the locators on the right.

    A following line that is only locators continues the same term.
    """
    blocks: list[PdfBlock] = []
    term: str | None = None
    locators: list[str] = []

    def flush() -> None:
        nonlocal term, locators
        if term is None:
            return
        blocks.append(PdfBlock("index_row", f"{term}\n{' '.join(locators)}"))
        term = None
        locators = []

    for line in lines:
        if _PAGE_RE.match(line):
            flush()
            blocks.append(PdfBlock("page_number", line))
            continue
        if _is_locator_line(line):
            if term is None and blocks and blocks[-1].kind == "index_row":
                previous, previous_locators = blocks[-1].text.split("\n", 1)
                blocks[-1] = PdfBlock("index_row", f"{previous}\n{previous_locators} {line}".rstrip())
            else:
                locators.append(line)
            continue
        split = _split_index_entry(line)
        if split is not None:
            flush()
            term, first = split
            locators = [first]
            continue
        flush()
        term = line
        locators = []
    flush()
    return tuple(blocks)


def _join_section_labels(lines: list[str]) -> list[str]:
    """A section number left on its own line belongs to the title under it."""
    joined: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if (
            re.fullmatch(rf"[{_DIGITS}]+\.", line)
            and following
            and not _PAGE_RE.match(following)
            and not re.fullmatch(rf"[{_DIGITS}]+\.", following)
        ):
            joined.append(f"{line} {following}")
            index += 2
            continue
        joined.append(line)
        index += 1
    return joined


def _contents_shape(text: str) -> list[int] | None:
    """How many destination numbers each title owns, in printed order.

    A title followed by another title owns none. The page is a contents
    list only when at least four titles own a number.
    """
    raw = [line.strip().translate(THAI_DIGITS) for line in text.splitlines() if line.strip()]
    lines = _join_section_labels(raw)
    shape: list[int] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if _PAGE_RE.match(line) or _BRACKETED_PAGE_RE.match(line):
            index += 1
            continue
        owned = 0
        index += 1
        while index < len(lines) and _PAGE_RE.match(lines[index]):
            owned += 1
            index += 1
        shape.append(owned)
    if sum(1 for count in shape if count) < 4:
        return None
    return shape


def _restore_contents_order(lines: list[str], source_thai: str) -> list[str] | None:
    """Put each contents title back with the numbers that follow it in the source.

    The English keeps its own wording and its own number order. Only the
    row shape comes from the source page, so a list of numbers followed
    by a list of titles is paired again.
    """
    if not source_thai:
        return None
    shape = _contents_shape(source_thai)
    if shape is None:
        return None
    prepared = _join_section_labels(lines)
    titles: list[str] = []
    numbers: list[str] = []
    folios: list[str] = []
    for line in prepared:
        if _BRACKETED_PAGE_RE.match(line):
            folios.append(line)
            continue
        if _PAGE_RE.match(line):
            numbers.append(line)
            continue
        titles.append(line)
    if len(titles) != len(shape) or len(numbers) != sum(shape):
        return None
    restored: list[str] = []
    cursor = 0
    for title, count in zip(titles, shape):
        restored.append(title)
        restored.extend(numbers[cursor : cursor + count])
        cursor += count
    restored.extend(folios)
    return restored


def _are_verse_numbers(lines: list[str]) -> bool:
    """Bracketed numbers that count up by one are the verse numbers of a page, not contents destinations."""
    numbers = [int(match.group(1)) for line in lines if (match := _BRACKETED_PAGE_RE.match(line))]
    if len(numbers) < 4:
        return False
    steps = sum(1 for a, b in zip(numbers, numbers[1:]) if b == a + 1)
    return steps >= 0.7 * (len(numbers) - 1)


def _is_contents_list(lines: list[str]) -> bool:
    """A contents page pairs several titles with destination numbers."""
    if _are_verse_numbers(lines):
        return False
    pairs = 0
    for index, line in enumerate(lines[:-1]):
        after = lines[index + 2] if index + 2 < len(lines) else ""
        if _destination_number(line) is None and _destination_number(lines[index + 1], after) is not None:
            pairs += 1
    return pairs >= 4


def _is_gloss(line: str) -> bool:
    """A contents explanation sits under its title and does not own the number."""
    return " = " in line


def _contents_blocks(lines: list[str]) -> tuple[PdfBlock, ...]:
    """One row keeps its title and its destination number together.

    A gloss such as ``Akiriyavāda = ...`` belongs to the title above it.
    The destination number stays on that title. A single leftover bracket,
    such as [63], is the printed page number. It is not another entry.
    """
    blocks: list[PdfBlock] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        marker = _MARKER_RE.match(line)
        glosses: list[str] = []
        cursor = index + 1
        while cursor < len(lines) and _is_gloss(lines[cursor]):
            glosses.append(lines[cursor])
            cursor += 1
        if glosses and cursor < len(lines):
            after = lines[cursor + 1] if cursor + 1 < len(lines) else ""
            destination = _destination_number(lines[cursor], after)
            if destination is not None and _destination_number(line) is None:
                blocks.append(PdfBlock("contents_row", f"{line}\n{destination}"))
                blocks.extend(PdfBlock("contents_gloss", gloss) for gloss in glosses)
                index = cursor + 1
                continue
        following = lines[index + 1] if index + 1 < len(lines) else ""
        after = lines[index + 2] if index + 2 < len(lines) else ""
        destination = _destination_number(following, after)
        if destination is not None and _destination_number(line) is None:
            owned = [destination]
            index += 2
            while index < len(lines) and _PAGE_RE.match(lines[index]):
                owned.append(lines[index])
                index += 1
            blocks.append(PdfBlock("contents_row", f"{line}\n{' '.join(owned)}"))
            continue
        if marker and not marker.group(2):
            blocks.append(PdfBlock("marker", f"[{marker.group(1)}]"))
            index += 1
            continue
        blocks.append(PdfBlock("heading", line))
        index += 1
    markers = [index for index, block in enumerate(blocks) if block.kind == "marker"]
    if len(markers) == 1:
        chosen = markers[0]
        blocks[chosen] = PdfBlock("page_number", blocks[chosen].text)
    return tuple(blocks)


def _sole_corner_index(lines: list[str]) -> int | None:
    """One bracketed numeral on a prose page is the printed page number.

    ``[54]`` before ``9. The ascetic...`` is a paragraph marker. A preface
    prints its number as ``[2]``, sometimes with a space inside the brackets.
    """
    found: list[int] = []
    for index, line in enumerate(lines):
        if not _BRACKETED_PAGE_RE.match(line):
            continue
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if _ITEM_RE.match(following):
            continue
        found.append(index)
    if len(found) == 1:
        return found[0]
    return None


def _opening_blocks(lines: list[str]) -> tuple[PdfBlock, ...]:
    blocks: list[PdfBlock] = []
    bare = [line for line in lines if _PAGE_RE.match(line)]
    # The printed folio is one number. A shorter digit beside it is a
    # footnote callout, and a repeated folio is still one number.
    chosen_folio = max(bare, key=len) if bare else None
    kept_folio = False
    for line in lines:
        bracketed = _BRACKETED_PAGE_RE.match(line)
        if bracketed:
            blocks.append(PdfBlock("page_number", f"[{bracketed.group(1)}]"))
            continue
        if _PAGE_RE.match(line):
            if chosen_folio is not None and (line != chosen_folio or kept_folio):
                continue
            kept_folio = True
            kind = "page_number"
        elif _ITEM_RE.match(line):
            kind = "numbered_title"
        elif _FRAGMENT_RE.search(line):
            if not any(unicodedata.category(char).startswith("L") for char in line):
                continue
            kind = "fragment"
        else:
            kind = "title"
        blocks.append(PdfBlock(kind, line))
    return tuple(blocks)


def _release_long_header(
    opening: tuple[PdfBlock, ...],
    body: tuple[PdfBlock, ...],
) -> tuple[tuple[PdfBlock, ...], tuple[PdfBlock, ...]]:
    """A long list is not the running header.

    A header is one title, the page number, and a corner fragment.
    Eight or more short lines beside that number are the body of the
    page: an abbreviation catalogue, or a formula printed line by line.
    """
    if not any(block.kind == "page_number" for block in opening):
        return opening, body
    names = [block for block in opening if block.kind in {"title", "numbered_title"}]
    if len(names) < 8:
        return opening, body
    kept = tuple(block for block in opening if block.kind not in {"title", "numbered_title"})
    lines = [block.text for block in names]
    catalogued = _catalogue_blocks(lines)
    released = catalogued if catalogued is not None else tuple(PdfBlock("item", line) for line in lines)
    return kept, released + tuple(body)


def _abbreviation_line(line: str) -> bool:
    """A scripture siglum such as ``Khu.Buddha.A.`` or ``Dī.Sī.Ṭīkā``."""
    head = line.split("(", 1)[0].strip()
    if not head or " " in head or "." not in head or len(line) > 40:
        return False
    return not any(word in line for word in ("Commentary", "Subcommentary", "Piṭaka", "Pitaka"))


def _section_banner(line: str, following: str, row: list[str]) -> bool:
    """A centred group title, not the last field of the row above it."""
    if not _abbreviation_line(following):
        return False
    if "Piṭaka" in line or "Pitaka" in line:
        return True
    if not row:
        return False
    return ("Commentary" in row[-1] or "Subcommentary" in row[-1]) and (
        "Commentary" in line or "Subcommentary" in line
    )


def _catalogue_blocks(lines: list[str]) -> tuple[PdfBlock, ...] | None:
    """One row keeps the siglum on the left and the names on the right.

    A group title such as ``Vinaya Piṭaka Subcommentary`` stays on its
    own line. Fewer than four sigla is not this catalogue.
    """
    if sum(1 for line in lines if _abbreviation_line(line)) < 4:
        return None
    blocks: list[PdfBlock] = []
    last_row: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if _abbreviation_line(line):
            fields = [line]
            index += 1
            while index < len(lines) and not _abbreviation_line(lines[index]):
                nxt = lines[index + 1] if index + 1 < len(lines) else ""
                if _section_banner(lines[index], nxt, fields):
                    break
                fields.append(lines[index])
                index += 1
            blocks.append(PdfBlock("catalogue_row", "\n".join(fields)))
            last_row = fields
            continue
        if _section_banner(line, following, last_row):
            blocks.append(PdfBlock("heading", line))
            last_row = []
            index += 1
            continue
        blocks.append(PdfBlock("item", line))
        last_row = []
        index += 1
    return tuple(blocks)


def _completes_comma_line(line: str, following: str) -> bool:
    """A clause that stops at a comma belongs with the next short line.

    ``With the cessation of name-and-form,`` and ``consciousness ceases.``
    are one sentence. A title that only contains a comma does not end on one.
    """
    if not line.endswith(",") or not following:
        return False
    if _MARKER_RE.match(following) or _ITEM_RE.match(following) or _PAGE_RE.match(following):
        return False
    words = following.split()
    if len(words) > 18:
        return False
    if following[:1].islower():
        return True
    core = following.rstrip("\"'”’»").rstrip()
    return core.endswith((".", "?", "!")) and len(words) <= 12


def _verse_line_after_marker(following: str, source_thai: str) -> bool:
    """A verse marker takes the line printed beside it, even a short one that has no punctuation.

    Only a numbered item, another marker, a page number or a title the Thai prints as one is left alone.
    """
    if not following or _ITEM_RE.match(following) or _MARKER_RE.match(following) or _PAGE_RE.match(following):
        return False
    return not _is_title_line(following, source_thai)


def _body_blocks(
    lines: list[str],
    source_thai: str = "",
    note_numbers: set[str] | None = None,
    keep_paragraphs: bool = False,
    strict_headings: bool = False,
) -> tuple[PdfBlock, ...]:
    """``keep_paragraphs`` keeps each finished draft line as its own paragraph.

    A draft line that ends a sentence is a printed paragraph or list line, so the next
    line starts a new one. Only a line that stops mid-sentence is joined to the next.
    ``strict_headings`` keeps a short line as a paragraph unless it is a closing notice or the
    translation of a Thai ``ว่าด้วย`` or ``หมวด`` subtitle that the page prints. Verse lines and
    sentences with no end mark are not headings.
    """
    blocks: list[PdfBlock] = []
    repeated_notes = note_numbers or set()
    # a page of numbered verse (three or more [N] and mostly short lines) keeps each draft line as a line of its own, as the Thai prints it
    verse_mode = strict_headings and sum(1 for line in lines if _MARKER_RE.match(line)) >= 3 and sum(1 for line in lines if len(line) < 80) >= 0.7 * len(lines)
    index = 0
    while index < len(lines):
        line = lines[index]
        if _PAGE_RE.match(line) and line in repeated_notes:
            index += 1
            continue
        glued = _glued_marker_item(line)
        if glued is not None:
            marker, item = glued
            blocks.append(PdfBlock("marker", marker))
            blocks.append(PdfBlock("item", item))
            index += 1
            continue
        marker = _MARKER_RE.match(line)
        if marker and not marker.group(2):
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if _opens_prose(following) or (strict_headings and _verse_line_after_marker(following, source_thai)):
                blocks.append(PdfBlock("paragraph", f"[{marker.group(1)}] {following}"))
                index += 2
                continue
            blocks.append(PdfBlock("marker", f"[{marker.group(1)}]"))
            index += 1
            continue
        if marker:
            blocks.append(PdfBlock("paragraph", line))
            index += 1
            continue
        neighbours = (lines[index - 1] if index else "", lines[index + 1] if index + 1 < len(lines) else "")
        # a title in a run of titles is a list entry, as in the summary at the end of a vagga
        if strict_headings and _is_title_line(line, source_thai) and not any(_ENGLISH_TITLE.match(n.strip()) for n in neighbours):
            blocks.append(PdfBlock("heading", line))
            index += 1
            continue
        if strict_headings and _is_translated_title(line, lines[index + 1] if index + 1 < len(lines) else "", source_thai):
            blocks.append(PdfBlock("heading", line))
            index += 1
            continue
        if _ITEM_RE.match(line) or _CATALOGUE_RE.match(line) or re.match(r"^Pair \d+:", line):
            blocks.append(PdfBlock("item", line))
            index += 1
            continue
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if _completes_comma_line(line, following):
            blocks.append(PdfBlock("paragraph", f"{line} {following}"))
            index += 2
            continue
        if _is_heading(line, blocks[-1] if blocks else None, source_thai) and (not strict_headings or _strict_heading(line, source_thai, following)):
            blocks.append(PdfBlock("heading", line))
            index += 1
            continue
        if blocks and blocks[-1].kind == "item" and not _continues_item(blocks[-1].text, line):
            blocks.append(PdfBlock("paragraph", line))
            index += 1
            continue
        if keep_paragraphs and blocks and blocks[-1].kind == "paragraph" and _ends_sentence(blocks[-1].text) and not line[:1].islower():
            blocks.append(PdfBlock("paragraph", line))
            index += 1
            continue
        if verse_mode and blocks and blocks[-1].kind == "paragraph":
            blocks.append(PdfBlock("paragraph", line))
            index += 1
            continue
        if blocks and blocks[-1].kind in {"paragraph", "item"}:
            previous = blocks[-1]
            blocks[-1] = PdfBlock(previous.kind, f"{previous.text} {line}")
            index += 1
            continue
        blocks.append(PdfBlock("paragraph", line))
        index += 1
    return tuple(blocks)


_SENTENCE_END = (".", "?", "!", ":", ";", "”", "’", "\"", ")", "]", "…")


_SUPERSCRIPTS = "¹²³⁴⁵⁶⁷⁸⁹⁰"
_SUMMARY_INTRO = re.compile(r"^(?:A|The) (?:summary|list|collection|collective summary) of\b.*:$", re.I)
_SUBTITLE_OPENINGS = re.compile(r"^(On|Discourse on|About|Concerning|The Discourse|Division|Section|Chapter|Group|Explanation of|Exposition of|Showing)\b")


def _ends_sentence(text: str) -> bool:
    """A line ends a sentence even when a footnote mark follows the full stop."""
    return text.rstrip().rstrip(_SUPERSCRIPTS).endswith(_SENTENCE_END)


_ENGLISH_TITLE = re.compile(r"^\d+\.\s+(?:[^\s\d]\S*\s+){0,3}\S*(?:sutta|vagga|saṃyutta|samyutta|niddesa|kathā|vāra|buddhavaṃsa)\w*\s*$", re.I)
_THAI_TITLE = re.compile(r"^[๐-๙0-9]+\.\s*\S*(?:สูตร|วรรค|สังยุต|นิทเทส|กถา|วาร|พุทธวงศ์)\s*$")


_TRANSLATED_TITLE = re.compile(r"^\d+(?:[–-]\d+)?\.\s+(?:Explanation|Exposition|Discussion|Treatise|Section) (?:of|on)\b[^.:;]*$")


def _is_translated_title(line: str, following: str, source_thai: str) -> bool:
    """A numbered title the draft translated (not kept in Pali), set above its subtitle as the Thai prints it."""
    return bool(_TRANSLATED_TITLE.match(line.strip()) and _SUBTITLE_OPENINGS.match(following) and any(_THAI_TITLE.match(raw.strip()) for raw in source_thai.splitlines()))


_SECTION_START = re.compile(r"^\d+\.\d+(?:\.\d+)*\s")


def _is_pali_title_above_section(line: str, following: str, source_thai: str) -> bool:
    """A numbered niddesa or kathā title the Thai prints bold above its first numbered section (1.1 ...)."""
    return bool(
        _ENGLISH_TITLE.match(line.strip())
        and re.search(r"(?i)(niddesa|kathā|vāra|buddhavaṃsa)$", line.strip())
        and _SECTION_START.match(following.strip())
        and any(_THAI_TITLE.match(raw.strip()) for raw in source_thai.splitlines())
    )


def _thai_prints_same_title(line: str, source_thai: str) -> bool:
    """A numbered niddesa, kathā or vāra title standing alone on the Thai page with the same number: the Thai prints it as a heading."""
    english = _ENGLISH_TITLE.match(line.strip())
    if not english or not re.search(r"(?i)(niddesa|kathā|vāra|buddhavaṃsa)$", line.strip()):
        return False
    number = line.strip().split(".", 1)[0]
    return any(_THAI_TITLE.match(raw.strip()) and raw.strip().split(".", 1)[0].translate(THAI_DIGITS) == number for raw in source_thai.splitlines())


def _is_title_line(line: str, source_thai: str) -> bool:
    """A numbered sutta or vagga title that the Thai page prints on a line of its own."""
    return bool(_ENGLISH_TITLE.match(line.strip())) and any(_THAI_TITLE.match(raw.strip()) for raw in source_thai.splitlines())


def _strict_heading(line: str, source_thai: str, following: str = "") -> bool:
    """A short line is a heading only when the Thai page prints a matching heading."""
    if following[:1].islower():
        return False
    if _is_structural_notice(line, source_thai):
        return True
    if _SUMMARY_INTRO.match(line) and any(raw.strip().startswith("รวม") for raw in source_thai.splitlines()):
        return True
    if re.fullmatch(r"The \w+(?:-\w+)? Exposition", line.strip()) and any(raw.strip().startswith("อุทเทสที่") for raw in source_thai.splitlines()):
        return True  # the Thai prints "อุทเทสที่ N" as a heading line of its own
    has_subtitle = any(raw.strip().startswith(("ว่าด้วย", "หมวด", "แสดง")) for raw in source_thai.splitlines())
    if has_subtitle and re.match(r"^\d+(?:[–-]\d+)?\.\s", line) and re.search(r"(?i)(niddesa|kathā|vāra|buddhavaṃsa)$", line.strip()) and _SUBTITLE_OPENINGS.match(following):
        return True  # a numbered Pali title with its subtitle below, as the Thai prints them (bold, centered)
    return has_subtitle and bool(_SUBTITLE_OPENINGS.match(line)) and not line.rstrip().endswith(_SUPERSCRIPTS)


def _continues_item(item: str, line: str) -> bool:
    """A source line that finishes the numbered entry above it.

    A new sentence after a finished entry, such as the next group in a
    catalogue, starts its own paragraph.
    """
    if line[:1].islower():
        return True
    if _PAIR_LABEL.match(line):
        return False
    if line.endswith(":") and _ITEM_RE.match(item) and len(item) <= 60:
        return False  # a line that introduces a list is not the end of a short title above it
    if item.endswith((".", "?", "!", ":")):
        return False
    if line.rstrip().endswith(".") and len(item.split()) <= 4:
        return False  # a finished sentence after a short list entry is a line of its own
    return len(line.split()) < 6


def _glued_marker_item(line: str) -> tuple[str, str] | None:
    marker = _MARKER_RE.match(line)
    if marker is None or not _ITEM_RE.match(marker.group(2)):
        return None
    return f"[{marker.group(1)}]", marker.group(2)


MAX_CLOSING_NOTICE = 100
_CLOSING_WORDS = re.compile(r"(?i)sutta|vagga|saṃyutta|nipāta|discourse|chapter|section|division|recitation|explanation of|exposition of|niddesa|kathā|treatise")
_CLOSING_SENTENCE = re.compile(r"(?i)\b(said|says|that|when|which|because|if|then)\b")  # a sentence about a closing, not the closing line
_CLOSING_END = re.compile(r"(?i)(\b(ends|ended|finished|concluded|completed|complete)\W*$|^end of\b)")


def _thai_prints_closing(source_thai: str) -> bool:
    return any(line.strip().endswith(("จบ", "จบบริบูรณ์")) for line in source_thai.splitlines())


def _is_structural_notice(line: str, source_thai: str = "") -> bool:
    """A section-closing line, including a recitation section that is finished.

    A short formula such as "is finished" is enough on its own. When the
    Thai source has a heading that ends in จบ, a short English line that
    carries that heading's glossary words is the same notice.
    """
    text = line.strip()
    if text and text[:1].isupper() and len(text) <= MAX_CLOSING_NOTICE and _thai_prints_closing(source_thai):
        # the Thai page prints a bold closing line ("... สูตรที่ ๔ จบ"), so an English closing line may keep its commas
        if _CLOSING_WORDS.search(text) and _CLOSING_END.search(text) and not _CLOSING_SENTENCE.search(text):
            return True
    if not text or text[:1].islower() or len(text) > MAX_CLOSING_HEADING:
        return False
    if any(mark in text for mark in ",;:"):
        return False
    folded = text.casefold().rstrip(" .!?")
    if folded.endswith(("finished", "closed", "ended")):
        return True
    if not source_thai:
        return False
    for raw in source_thai.splitlines():
        stripped = raw.strip()
        if not stripped.endswith("จบ"):
            continue
        for thai, english in BUDDHIST_TERMINOLOGY:
            if len(thai) < 4 or thai not in stripped:
                continue
            words = [word for word in re.findall(r"[a-z]+", english.casefold()) if len(word) >= 6]
            if words and all(word in folded for word in words):
                return True
    return False


def _is_heading(line: str, previous: PdfBlock | None, source_thai: str = "") -> bool:
    """A short title inside the body, not a sentence of the paragraph.

    A title may contain a comma. A semicolon or a colon still marks a
    sentence. A structural notice stays separate even when it is a
    finished sentence after a paragraph.
    """
    if _is_structural_notice(line, source_thai):
        return True
    if ";" in line or ":" in line:
        return False
    if "," in line and (line.endswith((".", "?", "!")) or line[:1].islower() or len(line) > 90):
        return False
    if len(line) > 90 or line[:1].islower():
        return False
    if _PAGE_RE.match(line) or _MARKER_RE.match(line) or _ITEM_RE.match(line) or _CATALOGUE_RE.match(line):
        return False
    # A closing quote does not make a finished sentence into a title.
    core = line.rstrip("\"'”’»").rstrip()
    if core.endswith((".", "?", "!")):
        if previous is None or previous.kind == "paragraph":
            return False
        return len(core) <= MAX_CLOSING_HEADING
    return True


SHEET_SIZES = (11, 10, 9, 8, 7, 6, 5, 4)


def _render_document(blocks: tuple[PdfBlock, ...], font_path: Path) -> pymupdf.Document:
    """One source page is one sheet. The page number is not consulted.

    A page that has never been stored uses the same sizes as a page
    already in the book. Smaller type is tried. A second sheet is not written.
    """
    # tighten the spacing before making the type smaller: the Thai page prints a long list at its
    # usual size in a single column, so the English should not fall to 7 point to make room
    attempts = [(size, False) for size in SHEET_SIZES if size >= 9]
    attempts += [(size, True) for size in SHEET_SIZES if size >= 8]
    attempts += [(size, False) for size in SHEET_SIZES if size < 9]
    saved = dict(_SPACING)
    try:
        for size, compact in attempts:
            _SPACING.update(COMPACT_SPACING if compact else {"leading": _LEADING, "gaps": 1.0})
            doc = pymupdf.open()
            fitted = _render_at(doc, blocks, font_path, size)
            if fitted and doc.page_count == 1:
                return doc
            doc.close()
    finally:
        _SPACING.update(saved)
    raise ValueError("This page does not fit on one sheet.")


def _render_at(doc: pymupdf.Document, blocks: tuple[PdfBlock, ...], font_path: Path, size: float) -> bool:
    if any(block.kind == "chart_row" for block in blocks):
        return _render_chart(doc, blocks, font_path, size)
    if any(block.kind in {"contents_row", "index_row", "contents_head", "contents_item"} for block in blocks):
        return _render_contents(doc, blocks, font_path, size)
    opening = [block for block in blocks if block.kind in {"title", "numbered_title", "page_number", "fragment"}]
    body = [block for block in blocks if block.kind in {"marker", "paragraph", "item", "heading", "catalogue_row", "grid", "grid_bold", "subhead", "labelled", "figure"}]
    notes = [block for block in blocks if block.kind == "footnote"]
    page = _new_page(doc, font_path)
    if any(block.kind == "page_number" for block in opening):
        y = _draw_header(page, opening, size, font_path)
    else:
        y = _draw_titles(page, opening, size)
    if y < 0:
        return False
    note_size = max(8, size - 2)
    note_height = _notes_height(notes, note_size, font_path) if notes else 0
    limit = MARGIN_BOTTOM - (note_height + 18 if notes else 0)
    y, fitted = _draw_body(doc, page, body, y, limit, size, font_path)
    if not fitted:
        return False
    if notes and not _draw_notes(doc[-1], notes, note_size, y, font_path):
        return False
    return True


def _render_chart(
    doc: pymupdf.Document,
    blocks: tuple[PdfBlock, ...],
    font_path: Path,
    size: float,
) -> bool:
    """One chart on one sheet: prose first, then a grid of cells."""
    page = _new_page(doc, font_path)
    y = MARGIN_TOP
    limit = MARGIN_BOTTOM
    for block in blocks:
        if block.kind != "page_number":
            continue
        number = block.text.strip("[]")
        height = max(size + 6, _text_height(block.text, 110, size, "body", str(font_path)))
        if _page_number_on_right(number):
            box = pymupdf.Rect(430, y, MARGIN_RIGHT, y + height)
            corner = 2
        else:
            box = pymupdf.Rect(MARGIN_LEFT, y, 120, y + height)
            corner = 0
        _place(page, box, block.text, "body", size, corner)
        y += height + 6
    header_row = True
    for block in blocks:
        if block.kind == "page_number":
            continue
        if block.kind == "chart_title":
            if y + size + 8 > limit:
                return False
            bottom = _flow_block(page, block.text, y, limit, "bold", size + 1, 1, font_path)
            if bottom < 0:
                return False
            y = bottom + 6
            continue
        if block.kind == "chart_prose":
            if y + size + 4 > limit:
                return False
            bottom = _flow_block(page, block.text, y, limit, "body", size, 0, font_path)
            if bottom < 0:
                return False
            y = bottom + 4
            continue
        if block.kind != "chart_row":
            continue
        cells = block.text.split("\t")
        width = (MARGIN_RIGHT - MARGIN_LEFT) / max(len(cells), 1)
        font = "bold" if header_row else "body"
        row_height = size + 3
        for cell in cells:
            row_height = max(row_height, _text_height(cell or " ", width - 3, size - 0.5, font, str(font_path)))
        if y + row_height > limit:
            return False
        for index, cell in enumerate(cells):
            left = MARGIN_LEFT + index * width
            _place(
                page,
                pymupdf.Rect(left + 1, y, left + width - 2, y + row_height),
                cell,
                font,
                size - 0.5,
                0,
            )
        y += row_height + 1
        header_row = False
    return True


def _render_contents(
    doc: pymupdf.Document,
    blocks: tuple[PdfBlock, ...],
    font_path: Path,
    size: float,
) -> bool:
    """Titles on the left and destination numbers on the right, across the page.

    The printed page number sits in the top corner, as in the book.
    An odd number is on the right. An even number is on the left.
    """
    page = _new_page(doc, font_path)
    y = MARGIN_TOP
    limit = MARGIN_BOTTOM
    for block in blocks:
        if block.kind != "page_number":
            continue
        number = block.text.strip("[]")
        height = max(size + 8, _text_height(block.text, 110, size, "body", str(font_path)))
        if _page_number_on_right(number):
            box = pymupdf.Rect(430, y, MARGIN_RIGHT, y + height)
            corner = 2
        else:
            box = pymupdf.Rect(MARGIN_LEFT, y, 120, y + height)
            corner = 0
        if _place(page, box, block.text, "body", size, corner) < 0:
            baseline = y + height * 0.8
            x = MARGIN_RIGHT - 40 if corner == 2 else MARGIN_LEFT
            page.insert_text(pymupdf.Point(x, baseline), block.text, fontname="body", fontsize=size)
        y += height + 8
    for block in blocks:
        if block.kind == "page_number":
            continue
        if block.kind == "index_row":
            term, locators = block.text.split("\n", 1)
            left_edge = MARGIN_LEFT
            right_edge = 312
            row_height = max(
                size + 4,
                _text_height(term or " ", right_edge - 12 - left_edge, size, "body", str(font_path)),
                _text_height(locators or " ", MARGIN_RIGHT - right_edge, size, "body", str(font_path)),
            )
            if y + row_height > limit:
                return False
            _place(
                page,
                pymupdf.Rect(left_edge, y, right_edge - 12, y + row_height),
                term,
                "body",
                size,
                0,
            )
            _place(
                page,
                pymupdf.Rect(right_edge, y, MARGIN_RIGHT, y + row_height),
                locators,
                "body",
                size,
                0,
            )
            y += row_height + 3
            continue
        if block.kind == "contents_row":
            title, number = block.text.split("\n", 1)
            left = MARGIN_LEFT + 18 if " = " in title else MARGIN_LEFT
            row_height = max(
                size + 4,
                _text_height(title, 470 - left, size, "body", str(font_path)),
            )
            if y + row_height > limit:
                return False
            _place(
                page,
                pymupdf.Rect(left, y, 470, y + row_height),
                title,
                "body",
                size,
                0,
            )
            _place(
                page,
                pymupdf.Rect(470, y, MARGIN_RIGHT, y + row_height),
                number,
                "body",
                size,
                2,
            )
            y += row_height + 2
            continue
        if block.kind in {"contents_head", "contents_item"}:
            title, number = block.text.split("\n", 1)
            left = MARGIN_LEFT + (36 if block.kind == "contents_item" else 0)
            font = "bold" if block.kind == "contents_head" else "body"
            row_height = max(size + 4, _text_height(title, 470 - left, size, font, str(font_path)))
            if y + row_height > limit:
                return False
            if block.kind == "contents_head":
                y += 6
            _place(page, pymupdf.Rect(left, y, 470, y + row_height), title, font, size, 0)
            _place(page, pymupdf.Rect(470, y, MARGIN_RIGHT, y + row_height), number, font, size, 2)
            y += row_height + 2
            continue
        if block.kind == "contents_gloss":
            left = MARGIN_LEFT + 18
            row_height = max(
                size + 4,
                _text_height(block.text, MARGIN_RIGHT - left, size, "body", str(font_path)),
            )
            if y + row_height > limit:
                return False
            _place(
                page,
                pymupdf.Rect(left, y, MARGIN_RIGHT, y + row_height),
                block.text,
                "body",
                size,
                0,
            )
            y += row_height + 2
            continue
        font = "bold" if block.kind in {"heading", "chapter_subtitle"} else "body"
        align = 1 if block.kind == "chapter_subtitle" or (block.kind == "heading" and _contents_heading_centered(block.text)) else 0
        if y + size + 8 > limit:
            return False
        bottom = _flow_block(page, block.text, y, limit, font, size, align)
        if bottom < 0:
            return False
        y = bottom + 8
    return True


def _new_page(doc: pymupdf.Document, font_path: Path) -> pymupdf.Page:
    page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    page.insert_font(fontname="body", fontfile=str(font_path))
    page.insert_font(fontname="bold", fontfile=str(bold_font_path(font_path)))
    return page


def _contents_heading_centered(text: str) -> bool:
    """A section title sits in the middle. An entry name stays on the left."""
    if _ITEM_RE.match(text):
        return True
    return "=" not in text and len(text.split()) <= 4


def _wrapping_align(text: str, size: float, font_path: Path) -> int:
    """A paragraph that wraps fills the line. A short line stays on the left."""
    font = pymupdf.Font(fontfile=str(font_path))
    if font.text_length(text, fontsize=size) <= (MARGIN_RIGHT - MARGIN_LEFT):
        return 0
    return 3


def _page_number_on_right(number: str) -> bool:
    """An odd printed page number sits on the right, as in the book."""
    shown = number.translate(THAI_DIGITS)
    digits = "".join(char for char in shown if char.isdigit())
    return bool(digits) and int(digits) % 2 == 1


def _draw_header(page: pymupdf.Page, opening: list[PdfBlock], size: float, font_path: Path) -> float:
    """Running header in the center. The page number and title fragment swap sides.

    An even printed number is on the left and the fragment on the right.
    An odd printed number is on the right and the fragment on the left.
    """
    number = " ".join(block.text for block in opening if block.kind == "page_number")
    titles = "\n".join(block.text for block in opening if block.kind in {"title", "numbered_title"})
    fragment = "\n".join(block.text for block in opening if block.kind == "fragment")
    header_size = max(8, size - 1)
    if _page_number_on_right(number):
        number_box = (434, MARGIN_RIGHT, 2)
        fragment_box = (MARGIN_LEFT, 160, 0)
    else:
        number_box = (MARGIN_LEFT, 88, 0)
        fragment_box = (434, MARGIN_RIGHT, 2)
    columns = (
        (number, number_box[0], number_box[1], "bold", number_box[2]),
        (titles, 165, 430, "bold", 1),
        (fragment, fragment_box[0], fragment_box[1], "body", fragment_box[2]),
    )
    height = header_size + 6
    for text, x0, x1, font, _align in columns:
        if text:
            height = max(height, _text_height(text, x1 - x0, header_size, font, str(font_path)))
    bottom = MARGIN_TOP + height
    for text, x0, x1, font, align in columns:
        if text:
            _place(page, pymupdf.Rect(x0, MARGIN_TOP, x1, bottom + 2), text, font, header_size, align)
    return bottom + 14


def _series_title(block: PdfBlock) -> bool:
    """A title-page line above the homage. A sentence is the homage, not the series title."""
    return block.kind == "title" and not block.text.endswith((".", "?", "!"))


def _draw_titles(page: pymupdf.Page, opening: list[PdfBlock], size: float) -> float:
    series_end = 0
    while series_end < len(opening) and _series_title(opening[series_end]):
        series_end += 1
    y = MARGIN_TOP + 8
    y = _draw_title_lines(page, opening[:series_end], y, size, first_is_large=True)
    if y < 0:
        return -1
    if series_end and series_end < len(opening):
        y = _draw_title_rule(page, y)
    y = _draw_title_lines(page, opening[series_end:], y, size, first_is_large=series_end == 0)
    if y < 0:
        return -1
    return y + 8


def _draw_title_lines(
    page: pymupdf.Page,
    blocks: list[PdfBlock],
    y: float,
    size: float,
    *,
    first_is_large: bool,
) -> float:
    for index, block in enumerate(blocks):
        if first_is_large and index == 0:
            font, font_size = "bold", size + 5
        elif block.kind == "numbered_title":
            font, font_size = "bold", size + 2
        else:
            font, font_size = "body", size
        bottom = _flow_block(page, block.text, y, MARGIN_BOTTOM, font, font_size, 1)
        if bottom < 0:
            return -1
        y = bottom + 6
    return y


def _draw_title_rule(page: pymupdf.Page, y: float) -> float:
    """Short centered rule under the series title, as on the opening page of the book."""
    y += 2
    center = PAGE_WIDTH / 2
    page.draw_line(pymupdf.Point(center - 36, y), pymupdf.Point(center + 36, y), width=0.9)
    return y + 12


def _draw_catalogue_row(
    page: pymupdf.Page,
    text: str,
    y: float,
    limit: float,
    size: float,
    font_path: Path,
) -> float:
    """Siglum on the left. The names that belong to it stay on the right."""
    fields = [field for field in text.split("\n") if field]
    if not fields:
        return y
    abbrev = fields[0]
    rest = "  ".join(fields[1:])
    split_at = 172
    row_height = max(
        size + 4,
        _text_height(abbrev, split_at - 8 - MARGIN_LEFT, size, "body", str(font_path)),
        _text_height(rest or " ", MARGIN_RIGHT - split_at, size, "body", str(font_path)),
    )
    if y + row_height > limit:
        return -1
    _place(
        page,
        pymupdf.Rect(MARGIN_LEFT, y, split_at - 8, y + row_height),
        abbrev,
        "body",
        size,
        0,
    )
    if rest:
        _place(
            page,
            pymupdf.Rect(split_at, y, MARGIN_RIGHT, y + row_height),
            rest,
            "body",
            size,
            0,
        )
    return y + row_height


def _draw_grid(page: pymupdf.Page, block: PdfBlock, y: float, limit: float, size: float, font_path: Path) -> float:
    """Items that the Thai prints side by side, or a label with the items stacked beside it."""
    cells = block.text.split("\t")
    indent = 24
    width = MARGIN_RIGHT - MARGIN_LEFT - indent
    if block.kind == "labelled":
        label, items = cells[0], cells[1:]
        label_width, gutter = 96, 12
        item_width = width - label_width - gutter
        top = y
        _place(page, pymupdf.Rect(MARGIN_LEFT + indent, top, MARGIN_LEFT + indent + label_width, limit), label, "body", size, 0)
        for item in items:
            height = max(size + 4, _text_height(item, item_width, size, "body", str(font_path)))
            if top + height > limit:
                return -1
            _place(page, pymupdf.Rect(MARGIN_LEFT + indent + label_width + gutter, top, MARGIN_RIGHT, top + height), item, "body", size, 0)
            top += height + 1
        return top
    column = width / len(cells)
    height = max(max(size + 4, _text_height(cell, column - 8, size, "bold" if block.kind == "grid_bold" else "body", str(font_path))) for cell in cells)
    if y + height > limit:
        return -1
    for number, cell in enumerate(cells):
        left = MARGIN_LEFT + indent + number * column
        _place(page, pymupdf.Rect(left, y, left + column - 8, y + height), cell, "bold" if block.kind == "grid_bold" else "body", size, 0)
    return y + height


def _draw_body(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    body: list[PdfBlock],
    y: float,
    limit: float,
    size: float,
    font_path: Path,
) -> tuple[float, bool]:
    for block in body:
        if block.kind == "figure":
            image, width, aspect = block.text.split("\t")
            width = min(float(width), MARGIN_RIGHT - MARGIN_LEFT)
            height = width * float(aspect)
            if y + height > limit:
                return y, False
            left = (MARGIN_LEFT + MARGIN_RIGHT - width) / 2
            page.insert_image(pymupdf.Rect(left, y + 4, left + width, y + 4 + height), filename=image)
            y += height + 12
            continue
        if block.kind == "catalogue_row":
            bottom = _draw_catalogue_row(page, block.text, y, limit, size, font_path)
            if bottom < 0:
                return y, False
            y = bottom + 3
            continue
        if block.kind in {"grid", "grid_bold", "labelled"}:
            y += 4 * _SPACING["gaps"]
            bottom = _draw_grid(page, block, y, limit, size, font_path)
            if bottom < 0:
                return y, False
            y = bottom
            continue
        if block.kind == "subhead":
            font, font_size, align, gap = "body", size, 1, 8
        elif block.kind == "marker":
            font, font_size, align, gap = "bold", size, 0, 8
        elif block.kind == "heading":
            # the Thai prints a list of sutta titles bold and flush left, not centered
            font, font_size, align, gap = "bold", size, 0 if re.match(r"^(?:Sutta \d+ On\b|\d+\.\d+(?:\.\d+)* |The \w+(?:-\w+)? Exposition$)", block.text) else 1, 10
        elif block.kind == "item":
            font, font_size, align, gap = "body", size, _wrapping_align(block.text, size, font_path), 6
        else:
            font, font_size, align, gap = "body", size, _wrapping_align(block.text, size, font_path), 4
        y += gap * _SPACING["gaps"]
        if y > limit - (font_size + 4):
            return y, False
        bottom = _flow_block(page, block.text, y, limit, font, font_size, align, font_path)
        if bottom < 0:
            return y, False
        y = bottom
    return y, True


def _draw_notes(
    page: pymupdf.Page,
    notes: list[PdfBlock],
    size: float,
    body_bottom: float,
    font_path: Path,
) -> bool:
    """Draw the notes on this sheet. A note that does not fit fails this size."""
    height = _notes_height(notes, size, font_path)
    pinned = MARGIN_BOTTOM - height
    top = pinned if pinned > body_bottom + 14 else body_bottom + 10
    page.draw_line(pymupdf.Point(MARGIN_LEFT, top), pymupdf.Point(MARGIN_LEFT + 120, top), width=0.6)
    y = top + 4
    for note in notes:
        bottom = _flow_justified(page, note.text, y, PAGE_HEIGHT - 36, "body", size, font_path)
        if bottom < 0:
            return False
        y = bottom + 2
    return True


def _notes_height(notes: list[PdfBlock], size: float, font_path: Path) -> float:
    """Height of the footnote block, using the same line breaks as the page."""
    if not notes:
        return 0
    return sum(_justified_height(note.text, size, font_path) + 2 for note in notes)


def _measure_text(text: str, size: float, font_file: str) -> float:
    return _text_height(text, MARGIN_RIGHT - MARGIN_LEFT, size, "body", font_file)


def _text_height(text: str, width: float, size: float, font: str, font_file: str | None = None) -> float:
    """Height insert_textbox needs for this text at this width."""
    scratch = pymupdf.open()
    sheet = scratch.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    regular = font_file or str(unicode_font_path())
    sheet.insert_font(fontname="body", fontfile=regular)
    sheet.insert_font(fontname="bold", fontfile=str(bold_font_path(Path(regular))))
    rect = pymupdf.Rect(0, 0, width, PAGE_HEIGHT)
    spare = sheet.insert_textbox(rect, text, fontname=font, fontsize=size)
    scratch.close()
    if spare < 0:
        return PAGE_HEIGHT
    return rect.height - spare


_LEADING = 1.45
_SPACING = {"leading": _LEADING, "gaps": 1.0}  # compact mode tightens both before the type is made smaller
COMPACT_SPACING = {"leading": 1.2, "gaps": 0.3}


def _flow_block(
    page: pymupdf.Page,
    text: str,
    top: float,
    limit: float,
    font: str,
    size: float,
    align: int,
    font_path: Path | None = None,
) -> float:
    """Place text. Return the next y, or -1 when the block does not fit."""
    if align == 3:
        return _flow_justified(page, text, top, limit, font, size, font_path or unicode_font_path())
    rect = pymupdf.Rect(MARGIN_LEFT, top, MARGIN_RIGHT, limit)
    spare = _place(page, rect, text, font, size, align)
    if spare < 0:
        return -1
    return limit - spare


def _flow_justified(
    page: pymupdf.Page,
    text: str,
    top: float,
    limit: float,
    fontname: str,
    size: float,
    font_path: Path,
) -> float:
    """Fill each full line to the right margin. The last line stays on the left."""
    font = pymupdf.Font(fontfile=str(font_path))
    width = MARGIN_RIGHT - MARGIN_LEFT
    lines: list[tuple[list[str], bool]] = []
    for paragraph in text.split("\n"):
        if not paragraph.strip():
            continue
        wrapped = _wrap_words(paragraph, width, size, font)
        lines.extend((words, index == len(wrapped) - 1) for index, words in enumerate(wrapped))
    if not lines:
        return top
    leading = size * _SPACING["leading"]
    if top + leading * len(lines) > limit + 0.5:
        return -1
    space = font.text_length(" ", fontsize=size)
    baseline = top + font.ascender * size
    for words, last in lines:
        widths = [font.text_length(word, fontsize=size) for word in words]
        if last or len(words) == 1:
            page.insert_text(
                pymupdf.Point(MARGIN_LEFT, baseline),
                " ".join(words),
                fontname=fontname,
                fontsize=size,
            )
        else:
            gap = (width - sum(widths)) / (len(words) - 1)
            x = MARGIN_LEFT
            for word, word_width in zip(words, widths):
                page.insert_text(pymupdf.Point(x, baseline), word, fontname=fontname, fontsize=size)
                x += word_width + gap
        baseline += leading
    return top + leading * len(lines)


def _justified_height(text: str, size: float, font_path: Path) -> float:
    font = pymupdf.Font(fontfile=str(font_path))
    width = MARGIN_RIGHT - MARGIN_LEFT
    count = 0
    for paragraph in text.split("\n"):
        if paragraph.strip():
            count += len(_wrap_words(paragraph, width, size, font))
    return count * size * _SPACING["leading"]


def _wrap_words(text: str, width: float, size: float, font: pymupdf.Font) -> list[list[str]]:
    """Break a paragraph into lines that fit the measure."""
    words = text.split()
    lines: list[list[str]] = []
    current: list[str] = []
    for word in words:
        trial = current + [word]
        if current and _span_width(trial, size, font) > width:
            lines.append(current)
            current = [word]
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def _span_width(words: list[str], size: float, font: pymupdf.Font) -> float:
    space = font.text_length(" ", fontsize=size)
    return sum(font.text_length(word, fontsize=size) for word in words) + space * (len(words) - 1)


def _place(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    font: str,
    size: float,
    align: int,
) -> float:
    if not text:
        return rect.height
    return page.insert_textbox(rect, text, fontname=font, fontsize=size, align=align)

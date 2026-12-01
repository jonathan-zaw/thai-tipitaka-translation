"""Inspect one rendered English PDF. No model is called and no file is written.

The four categories stay separate. A passing layout check does not show
that the English means what the Thai means, and it does not show that a
source relationship was copied.

Word boxes are compared with the page rectangle. Table cells and other
intentional columns can have neighboring regions; those regions are not
treated as overlapping text. A word pair counts only when the boxes
themselves cross by more than two points in both directions.

Both PDF writers already refuse a second sheet, and both delete a file
when ``_dropped_characters`` finds a letter missing from the text they
drew. This module does not rerun that letter check against the full
draft. A draft can contain lines the writer does not draw.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pymupdf

from translation_pdf import _dropped_characters


_TOKEN = re.compile(r"[A-Za-zĀ-ž0-9]{4,}")
_LINK_STATUS = frozenset({"linked", "missing", "ambiguous", "preserved"})
_CHECK_ORDER = (
    ("page_boundaries", "layout"),
    ("word_overlap", "layout"),
    ("page_area", "layout"),
    ("clipped_text", "layout"),
    ("font_replacement_marks", "source_completeness"),
    ("writer_font_gate", "source_completeness"),
    ("submitted_tokens", "source_completeness"),
    ("extracted_words", "source_completeness"),
    ("thai_letters", "source_completeness"),
    ("source_elements", "source_completeness"),
    ("duplicate_content", "source_completeness"),
    ("translation_links", "linking"),
    ("relationship_geometry", "linking"),
    ("semantic_translation_accuracy", "semantic"),
)
_OVERLAP_SLACK = 2.0
_EDGE_SLACK = 1.0


@dataclass(frozen=True)
class CheckResult:
    """One check. ``unsupported`` means the PDF could not answer it."""

    name: str
    category: str
    status: str
    detail: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"passed", "failed", "unsupported", "reported"}:
            raise ValueError(f"Unknown check status {self.status!r}")
        if self.category not in {"layout", "source_completeness", "linking", "semantic"}:
            raise ValueError(f"Unknown check category {self.category!r}")
        if self.category == "semantic" and self.status != "unsupported":
            raise ValueError("Semantic accuracy stays unsupported")


@dataclass(frozen=True)
class PageValidation:
    """Checks for one rendered page. Semantic accuracy stays unsupported."""

    checks: tuple[CheckResult, ...]
    certifies_semantic_accuracy: bool = False

    def __post_init__(self) -> None:
        if self.certifies_semantic_accuracy:
            raise ValueError("Layout validation does not certify semantic accuracy")
        expected = [name for name, _category in _CHECK_ORDER]
        found = [item.name for item in self.checks]
        if found != expected:
            raise ValueError(f"Layout validation checks are {found}, expected {expected}")
        for item, (name, category) in zip(self.checks, _CHECK_ORDER):
            if item.category != category:
                raise ValueError(f"{name} belongs to {category}")

    def check(self, name: str) -> CheckResult:
        for item in self.checks:
            if item.name == name:
                return item
        raise KeyError(name)

    def in_category(self, category: str) -> tuple[CheckResult, ...]:
        return tuple(item for item in self.checks if item.category == category)


def validate_rendered_page(
    path: Path | None,
    *,
    english: str,
    links: Sequence[Any] | None = None,
    link_flags: Sequence[Any] | None = None,
    route_name: str | None = None,
    copies_source_relationships: bool | None = None,
    write_error: str | None = None,
    contents_pairs: Sequence[tuple[str, str]] | None = None,
) -> PageValidation:
    """Read a temporary PDF and report each check. The file is not changed."""
    sheet = _read_sheet(path) if path is not None and Path(path).is_file() else None
    link_statuses = _link_statuses(links)
    flag_codes = _flag_codes(link_flags) if link_flags is not None else None
    checks = (
        _page_boundaries(sheet),
        _word_overlap(sheet),
        _page_area(sheet, write_error),
        _clipped_text(),
        _font_marks(sheet, english, write_error),
        _writer_font_gate(sheet, write_error),
        _submitted_tokens(sheet, english),
        _extracted_words(sheet, english),
        _thai_letters(sheet),
        _source_elements(),
        _duplicate_content(),
        _translation_links(link_statuses, flag_codes, route_name, copies_source_relationships),
        _relationship_geometry(sheet, contents_pairs),
        _semantic(),
    )
    return PageValidation(checks)


def _read_sheet(path: Path) -> dict[str, Any]:
    document = pymupdf.open(path)
    try:
        pages = []
        for page in document:
            rect = page.rect
            words = [
                (float(word[0]), float(word[1]), float(word[2]), float(word[3]), str(word[4]))
                for word in page.get_text("words")
                if str(word[4]).strip()
            ]
            pages.append(
                {
                    "rect": (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                    "words": words,
                    "text": page.get_text().replace("\xa0", " "),
                }
            )
        return {"pages": pages, "page_count": document.page_count}
    finally:
        document.close()


def _page_boundaries(sheet: dict[str, Any] | None) -> CheckResult:
    if sheet is None:
        return _result(
            "page_boundaries",
            "layout",
            "unsupported",
            "No PDF was supplied, so word boxes were not compared with the page.",
        )
    outside: list[str] = []
    for page in sheet["pages"]:
        x0, y0, x1, y1 = page["rect"]
        for word in page["words"]:
            if (
                word[0] < x0 - _EDGE_SLACK
                or word[1] < y0 - _EDGE_SLACK
                or word[2] > x1 + _EDGE_SLACK
                or word[3] > y1 + _EDGE_SLACK
            ):
                outside.append(word[4])
    if outside:
        return _result(
            "page_boundaries",
            "layout",
            "failed",
            "At least one word box extends past the page rectangle.",
            _cap(outside),
        )
    return _result(
        "page_boundaries",
        "layout",
        "passed",
        "Every extracted word box stays inside its page rectangle.",
    )


def _word_overlap(sheet: dict[str, Any] | None) -> CheckResult:
    if sheet is None:
        return _result(
            "word_overlap",
            "layout",
            "unsupported",
            "No PDF was supplied, so word boxes were not compared.",
        )
    hits: list[str] = []
    for page in sheet["pages"]:
        boxes = sorted(page["words"], key=lambda word: (word[1], word[0]))
        for index, left in enumerate(boxes):
            for right in boxes[index + 1 : index + 12]:
                if right[1] >= left[3] - 0.5:
                    break
                width = min(left[2], right[2]) - max(left[0], right[0])
                height = min(left[3], right[3]) - max(left[1], right[1])
                if width > _OVERLAP_SLACK and height > _OVERLAP_SLACK:
                    hits.append(f"{left[4]} | {right[4]}")
    if hits:
        return _result(
            "word_overlap",
            "layout",
            "failed",
            "Word boxes cross. Neighboring table cells are not compared.",
            _cap(hits),
        )
    return _result(
        "word_overlap",
        "layout",
        "passed",
        "No word boxes cross by more than two points. "
        "Neighboring table cells and other column regions are not treated as overlap.",
    )


def _page_area(sheet: dict[str, Any] | None, write_error: str | None) -> CheckResult:
    if write_error and "does not fit" in write_error:
        return _result(
            "page_area",
            "layout",
            "failed",
            "The writer refused the page because it does not fit on one sheet.",
            (write_error,),
        )
    if sheet is None:
        return _result(
            "page_area",
            "layout",
            "unsupported",
            "No PDF was supplied, and the writer did not report that the page exceeds one sheet.",
        )
    count = sheet["page_count"]
    if count != 1:
        return _result(
            "page_area",
            "layout",
            "failed",
            "The PDF has more or fewer than one page.",
            (str(count),),
        )
    return _result(
        "page_area",
        "layout",
        "passed",
        "The PDF is one sheet. A page that cannot fit is refused instead of being given a second sheet.",
    )


def _clipped_text() -> CheckResult:
    return _result(
        "clipped_text",
        "layout",
        "unsupported",
        "The saved PDF does not record insert_textbox overflow. "
        "The classified writer discards that return value, and the chart writer does too. "
        "Tokens missing from the sheet are listed separately and are not judged to be clipping.",
    )


def _font_marks(sheet: dict[str, Any] | None, english: str, write_error: str | None) -> CheckResult:
    if write_error and "dropped characters" in write_error:
        return _result(
            "font_replacement_marks",
            "source_completeness",
            "failed",
            "The writer reported that the font dropped characters.",
            (write_error,),
        )
    if sheet is None:
        return _result(
            "font_replacement_marks",
            "source_completeness",
            "unsupported",
            "No PDF was supplied, so replacement marks were not counted.",
        )
    extracted = "".join(page["text"] for page in sheet["pages"])
    dropped = _dropped_characters(english, extracted)
    if "?" in dropped:
        return _result(
            "font_replacement_marks",
            "source_completeness",
            "failed",
            "The sheet has more question marks than the submitted English. "
            "Other letters returned by the font check are not treated as font loss here, "
            "because the writer may omit lines.",
            ("?",),
        )
    return _result(
        "font_replacement_marks",
        "source_completeness",
        "passed",
        "The sheet does not add question marks. "
        "Letters that the writer omitted are not counted as font loss.",
    )


def _writer_font_gate(sheet: dict[str, Any] | None, write_error: str | None) -> CheckResult:
    if write_error and "dropped characters" in write_error:
        return _result(
            "writer_font_gate",
            "source_completeness",
            "failed",
            "The writer deleted the PDF after its own font check.",
            (write_error,),
        )
    if sheet is None:
        return _result(
            "writer_font_gate",
            "source_completeness",
            "unsupported",
            "No PDF was kept, so the writer's font gate did not accept a file.",
        )
    return _result(
        "writer_font_gate",
        "source_completeness",
        "reported",
        "A PDF was kept, so the writer did not report dropped characters for the text it drew. "
        "This check does not compare the full draft with the sheet.",
    )


def _submitted_tokens(sheet: dict[str, Any] | None, english: str) -> CheckResult:
    if sheet is None:
        return _result(
            "submitted_tokens",
            "source_completeness",
            "unsupported",
            "No PDF was supplied, so submitted tokens were not looked up.",
        )
    extracted = "".join(page["text"] for page in sheet["pages"])
    missing = [token for token in dict.fromkeys(_TOKEN.findall(english)) if token not in extracted]
    if missing:
        return _result(
            "submitted_tokens",
            "source_completeness",
            "reported",
            "Some submitted tokens of four or more characters are absent. "
            "The writer may omit Thai lines, echoes, and ambiguous fields. "
            "Absence is not judged to be a missing source element.",
            _cap(missing, 20),
        )
    return _result(
        "submitted_tokens",
        "source_completeness",
        "passed",
        "Every submitted Latin token of four or more characters is in the PDF. "
        "This does not show that the English covers the Thai source.",
    )


def _extracted_words(sheet: dict[str, Any] | None, english: str) -> CheckResult:
    if sheet is None:
        return _result(
            "extracted_words",
            "source_completeness",
            "unsupported",
            "No PDF was supplied.",
        )
    count = sum(len(page["words"]) for page in sheet["pages"])
    if english.strip() and count == 0:
        return _result(
            "extracted_words",
            "source_completeness",
            "failed",
            "The submitted English is not empty, and the PDF has no extracted words.",
        )
    return _result(
        "extracted_words",
        "source_completeness",
        "passed",
        f"The PDF has {count} extracted words.",
        (str(count),),
    )


def _thai_letters(sheet: dict[str, Any] | None) -> CheckResult:
    if sheet is None:
        return _result(
            "thai_letters",
            "source_completeness",
            "unsupported",
            "No PDF was supplied, so Thai letters were not counted.",
        )
    extracted = "".join(page["text"] for page in sheet["pages"])
    count = sum(1 for char in extracted if 0x0E00 <= ord(char) <= 0x0E7F)
    if count:
        return _result(
            "thai_letters",
            "source_completeness",
            "reported",
            "Thai letters were extracted. They are listed as evidence, not as a translation verdict.",
            (str(count),),
        )
    return _result(
        "thai_letters",
        "source_completeness",
        "passed",
        "No Thai letters were extracted. This does not show that the English is complete.",
    )


def _source_elements() -> CheckResult:
    return _result(
        "source_elements",
        "source_completeness",
        "unsupported",
        "Source element identifiers are not stored on the English PDF. "
        "A missing Thai element cannot be detected from the sheet.",
    )


def _duplicate_content() -> CheckResult:
    return _result(
        "duplicate_content",
        "source_completeness",
        "unsupported",
        "Repeated wording is not treated as a duplicate source element. "
        "The current writer drops some repeated folios before drawing. "
        "This check does not search the PDF for duplicates.",
    )


def _translation_links(
    statuses: tuple[str, ...] | None,
    flag_codes: tuple[str, ...] | None,
    route_name: str | None,
    copies_source_relationships: bool | None,
) -> CheckResult:
    if statuses is None:
        return _result(
            "translation_links",
            "linking",
            "unsupported",
            "No translation-to-source link record was supplied.",
        )
    if not statuses:
        route = route_name or "this route"
        return _result(
            "translation_links",
            "linking",
            "unsupported",
            f"{route} recorded no translation-to-source links. "
            "Scripture, contents, and unconfirmed pages are in this case. "
            "The PDF was not used to invent links.",
        )
    counts = {status: statuses.count(status) for status in ("linked", "missing", "ambiguous", "preserved")}
    evidence = [f"{status}={count}" for status, count in counts.items()]
    if flag_codes is not None:
        evidence.append(f"flags={len(flag_codes)}")
    copied = "copies source relationships" if copies_source_relationships else "does not copy source relationships"
    return _result(
        "translation_links",
        "linking",
        "reported",
        "The route recorded these link statuses. "
        f"The page {copied}. "
        "The counts do not show that the English is right, and missing or ambiguous links stay open.",
        tuple(evidence),
    )


def _relationship_geometry(
    sheet: dict[str, Any] | None,
    pairs: Sequence[tuple[str, str]] | None,
) -> CheckResult:
    if pairs is None:
        return _result(
            "relationship_geometry",
            "linking",
            "unsupported",
            "Word positions do not identify a source element. "
            "Contents title-to-destination pairs were not supplied, "
            "and chart column membership is not reconstructed.",
        )
    if sheet is None:
        return _result(
            "relationship_geometry",
            "linking",
            "unsupported",
            "Contents pairs were supplied, but no PDF was available to check them.",
        )
    words = [word for page in sheet["pages"] for word in page["words"]]
    lines = _word_lines(words)
    used: set[int] = set()
    missing: list[str] = []
    for title, number in pairs:
        if not number:
            continue
        found = False
        for index, line in enumerate(lines):
            if index in used:
                continue
            if _line_has_contents_pair(line, title, number):
                used.add(index)
                found = True
                break
        if not found:
            missing.append(f"{title} | {number}")
    if missing:
        return _result(
            "relationship_geometry",
            "linking",
            "failed",
            "A supplied contents title is not on the same row as its source destination number. "
            "This does not judge the English.",
            _cap(missing),
        )
    return _result(
        "relationship_geometry",
        "linking",
        "passed",
        "Each supplied contents title shares a row with its source destination number. "
        "This does not show that the English means what the Thai means.",
    )


def _word_lines(words: Sequence[tuple[float, float, float, float, str]]) -> list[list[tuple[float, float, float, float, str]]]:
    lines: list[list[tuple[float, float, float, float, str]]] = []
    for word in sorted(words, key=lambda item: (item[1], item[0])):
        if lines and word[1] < lines[-1][0][3] - 0.5:
            lines[-1].append(word)
        else:
            lines.append([word])
    for line in lines:
        line.sort(key=lambda item: item[0])
    return lines


def _line_has_contents_pair(
    line: Sequence[tuple[float, float, float, float, str]],
    title: str,
    number: str,
) -> bool:
    texts = [word[4] for word in line]
    start = 0
    last = None
    for token in title.split():
        try:
            found = texts.index(token, start)
        except ValueError:
            return False
        last = found
        start = found + 1
    for index, text in enumerate(texts):
        if text == number and (last is None or index > last):
            return True
    return False


def _semantic() -> CheckResult:
    return _result(
        "semantic_translation_accuracy",
        "semantic",
        "unsupported",
        "Not validated. Layout, token, and link checks do not show that the English means what the Thai means.",
    )


def _link_statuses(links: Sequence[Any] | None) -> tuple[str, ...] | None:
    if links is None:
        return None
    statuses = []
    for link in links:
        status = getattr(link, "status", None)
        if status not in _LINK_STATUS:
            raise ValueError(f"A link needs a known status, got {status!r}")
        statuses.append(status)
    return tuple(statuses)


def _flag_codes(flags: Sequence[Any]) -> tuple[str, ...]:
    codes = []
    for flag in flags:
        code = getattr(flag, "code", None)
        if not code:
            raise ValueError("A link flag needs a code")
        codes.append(str(code))
    return tuple(codes)


def _result(
    name: str,
    category: str,
    status: str,
    detail: str,
    evidence: Sequence[str] = (),
) -> CheckResult:
    return CheckResult(name, category, status, detail, tuple(evidence))


def _cap(items: Sequence[str], limit: int = 12) -> tuple[str, ...]:
    shown = list(items[:limit])
    extra = len(items) - len(shown)
    if extra:
        shown.append(f"{extra} more")
    return tuple(shown)

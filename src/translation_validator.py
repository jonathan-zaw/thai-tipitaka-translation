"""Compare a translation draft with a detected page structure.

PASS means the configured structural checks matched. It does not certify
that the English says what the Thai says. Missing list numbers, extra list numbers, list numbers out of source
order, leftover Thai letters, an added ellipsis, a missing opening
fragment, a duplicated footnote number, a heading or section notice
drawn into the previous paragraph, a header fragment drawn in a
footnote, a paragraph or numbered item opened as a quotation the page
does not print, a parenthetical gloss replaced by a different word, an
item reference called a section, a philosophical sentence that drops
one of its claims, a paragraph marker repeated as a list number, a
running header or page number the Thai page does not print, and a
stock phrase replaced by a different claim can fail a draft. A missing frozen term, a missing
question mark, an added intensifier, a quotation mark inside a sentence,
or an uncertain change of grammatical number can only mark the draft for
review. None of these checks prove that a translation is faithful.

The draft uses Arabic numerals. A paragraph marker is ``[6]``. A numbered
item is a line ``6. ...``. A footnote is a line ``6 ...`` and is never
accepted from a line ``6. ...``. A printed page number is a line whose
only token is ``6``. A hierarchical label such as ``2.1.`` is not one of
those forms.

This module does not call a model, read the network, or write files.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from buddhist_terminology import BUDDHIST_TERMINOLOGY
from page_structure import PageElement, PageStructure, _attached_footnote_numbers


PASS = "PASS"
REVIEW_REQUIRED = "REVIEW_REQUIRED"
FAILED = "FAILED"
STATUSES = (PASS, REVIEW_REQUIRED, FAILED)

STRUCTURED = "structured"
PROSE = "prose"

_STATUS_RANK = {PASS: 0, REVIEW_REQUIRED: 1, FAILED: 2}

# A label such as 2.1 or 2.1.1. A list item 6. does not match.
_HIERARCHICAL_RE = re.compile(r"(?m)(?:^|\s)(\d+\.\d+(?:\.\d+)*)(?:\.|\s|$)")
_OUTLINE_HEAD_RE = re.compile(r"(?m)(?:^|\s)(\d+)\.(?!\d)")
_ELLIPSIS_RE = re.compile(r"\.{2,}|…")
_MARKER_RE = re.compile(r"\[(\d+)\]")
_WESTERN_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_ITEM_LINE_RE = re.compile(r"^(\d+)\.\s+\S")
_GLUED_ITEM_RE = re.compile(r"^\[[0-9]+\]\s+(\d+)\.\s+\S")
# A question cue in the Thai. Bare หรือ is "or" as often as it is a question.
_QUESTION_RE = re.compile(r"ไหม|หรือไม่|อย่างไร|อะไร|ใคร|ทำไม|เท่าไร|ที่ไหน|\?")
# Shorter glossary entries are too common to treat a missing English word as a finding.
_TERMINOLOGY_MIN_THAI = 8


@dataclass(frozen=True)
class DraftBlock:
    """One translated span, addressed by the source ``element_id``."""

    element_id: str
    text: str


@dataclass(frozen=True)
class TranslationDraft:
    """A model draft.

    ``form="structured"`` means ``blocks`` has one span per source element.
    ``form="prose"`` means ``text`` is free-form and element boundaries are
    not claimed. When ``form`` is omitted, blocks select structured form.
    """

    text: str = ""
    blocks: tuple[DraftBlock, ...] | None = None
    form: str | None = None


@dataclass(frozen=True)
class CompletionMetadata:
    """Facts about the model call, supplied by the caller."""

    truncated: bool = False
    repeated_loop: bool = False
    error: str | None = None


@dataclass(frozen=True)
class TranslationFormat:
    """Which printed tokens the English is required to keep.

    Page numbers are checked only when ``require_page_number`` is true.
    """

    require_page_number: bool = True


@dataclass(frozen=True)
class ValidationCheck:
    code: str
    status: str
    element_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class ValidationResult:
    """Structural result. ``certifies_semantic_accuracy`` is always false."""

    status: str
    checks: tuple[ValidationCheck, ...]
    warnings: tuple[dict[str, str], ...]
    certifies_semantic_accuracy: bool = False


def validate_translation(
    structure: PageStructure,
    draft: TranslationDraft | str,
    *,
    completion: CompletionMetadata | None = None,
    translation_format: TranslationFormat | None = None,
) -> ValidationResult:
    """Check one draft against one detected page. Nothing is written."""
    normalized = _as_draft(draft)
    form = _resolved_form(normalized)
    layout = translation_format if translation_format is not None else TranslationFormat()
    checks: list[ValidationCheck] = []
    warnings: list[dict[str, str]] = [dict(item) for item in structure.warnings]

    checks.extend(_completion_checks(completion))
    if form == STRUCTURED and normalized.blocks is None:
        checks.append(
            _check(
                "structured_draft",
                FAILED,
                (),
                "The draft is marked structured but has no element blocks.",
            )
        )
        return _result(structure, checks, warnings)

    blocks = _blocks_by_id(normalized.blocks or ())
    source = "\n".join(element.text for element in structure.elements)
    if form == STRUCTURED:
        checks.extend(_duplicate_and_extra_blocks(structure, normalized.blocks or ()))
        for element in structure.elements:
            checks.append(_structured_element(structure, element, blocks.get(element.element_id), layout))
        numbered_text = "\n".join(block.text for block in normalized.blocks or ())
    else:
        checks.extend(_prose_checks(structure, normalized.text, layout))
        numbered_text = normalized.text

    checks.extend(
        _unsupported_numbering(
            structure,
            numbered_text,
            blocks if form == STRUCTURED else {},
            source,
        )
    )
    leftover = lines_with_thai_letters(numbered_text)
    if leftover:
        checks.append(
            _check(
                "untranslated_thai",
                FAILED,
                (),
                "The draft still contains Thai text: " + " | ".join(leftover[:3]),
            )
        )
    retained_digits = lines_with_thai_digits(numbered_text)
    if retained_digits:
        checks.append(
            _check(
                "thai_digits_retained",
                FAILED,
                (),
                "The draft still contains Thai digits: " + " | ".join(retained_digits[:3]),
            )
        )
    checks.extend(_duplicated_markers(structure, numbered_text))
    checks.extend(_incorrect_item_numbers(structure, numbered_text, source))
    checks.extend(_item_order(structure, numbered_text))
    checks.extend(_unwanted_ellipsis(numbered_text, source))
    checks.extend(_duplicate_footnote_markers(structure, numbered_text))
    if form != STRUCTURED:
        checks.extend(_terminology_checks(source, numbered_text))
        checks.extend(_missing_questions(source, numbered_text))
        checks.extend(_collapsed_existence_claims(source, numbered_text))
        checks.extend(_meaning_checks(source, numbered_text))
        checks.extend(_rendering_checks(numbered_text, source))
    if structure.detection_status == "review_required":
        warnings.append(
            {
                "code": "source_review_required",
                "message": (
                    "The structure detector marked this page review_required. "
                    "A clean draft cannot be promoted to PASS."
                ),
            }
        )
    return _result(structure, checks, warnings)


_THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"


def lines_with_thai_letters(text: str) -> tuple[str, ...]:
    """Lines that still contain a Thai letter.

    A Thai digit is not a letter. One letter is enough, on every page.
    """
    found: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(_thai_letter(char) for char in stripped):
            found.append(stripped)
    return tuple(found)


def lines_with_thai_digits(text: str) -> tuple[str, ...]:
    """Lines that still contain a Thai digit.

    A Thai digit in English prose is an unconverted numeral. It is not a Thai word.
    """
    found: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(char in _THAI_DIGITS for char in stripped):
            found.append(stripped)
    return tuple(found)


def _thai_letter(char: str) -> bool:
    return "\u0e00" <= char <= "\u0e7f" and unicodedata.category(char).startswith("L")


def _as_draft(draft: TranslationDraft | str) -> TranslationDraft:
    if isinstance(draft, str):
        return TranslationDraft(text=draft, form=PROSE)
    return draft


def _resolved_form(draft: TranslationDraft) -> str:
    if draft.form in {STRUCTURED, PROSE}:
        return str(draft.form)
    if draft.blocks is not None:
        return STRUCTURED
    return PROSE


def _result(
    structure: PageStructure,
    checks: list[ValidationCheck],
    warnings: list[dict[str, str]],
) -> ValidationResult:
    rank = max((_STATUS_RANK[check.status] for check in checks), default=0)
    if structure.detection_status == "review_required":
        rank = max(rank, _STATUS_RANK[REVIEW_REQUIRED])
    status = next(name for name, value in _STATUS_RANK.items() if value == rank)
    return ValidationResult(
        status=status,
        checks=tuple(checks),
        warnings=tuple(warnings),
        certifies_semantic_accuracy=False,
    )


def _check(code: str, status: str, element_ids: tuple[str, ...], reason: str) -> ValidationCheck:
    return ValidationCheck(code=code, status=status, element_ids=element_ids, reason=reason)


def _completion_checks(completion: CompletionMetadata | None) -> list[ValidationCheck]:
    if completion is None:
        return []
    checks: list[ValidationCheck] = []
    if completion.error:
        checks.append(
            _check(
                "model_error",
                FAILED,
                (),
                f"The model call failed: {completion.error}",
            )
        )
    if completion.truncated:
        checks.append(
            _check(
                "truncated",
                FAILED,
                (),
                "The model output was truncated before the draft was complete.",
            )
        )
    if completion.repeated_loop:
        checks.append(
            _check(
                "repeated_output",
                FAILED,
                (),
                "The model output ended in a repeated loop.",
            )
        )
    return checks


def _blocks_by_id(blocks: tuple[DraftBlock, ...]) -> dict[str, list[DraftBlock]]:
    found: dict[str, list[DraftBlock]] = {}
    for block in blocks:
        found.setdefault(block.element_id, []).append(block)
    return found


def _duplicate_and_extra_blocks(
    structure: PageStructure,
    blocks: tuple[DraftBlock, ...],
) -> list[ValidationCheck]:
    known = {element.element_id for element in structure.elements}
    checks: list[ValidationCheck] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    unexpected: list[str] = []
    for block in blocks:
        if block.element_id in seen:
            duplicates.append(block.element_id)
        seen.add(block.element_id)
        if block.element_id not in known:
            unexpected.append(block.element_id)
    if duplicates:
        checks.append(
            _check(
                "duplicate_block",
                FAILED,
                tuple(dict.fromkeys(duplicates)),
                "The structured draft repeats an element id.",
            )
        )
    if unexpected:
        checks.append(
            _check(
                "unexpected_element",
                FAILED,
                tuple(dict.fromkeys(unexpected)),
                "The structured draft names element ids that are not on this page.",
            )
        )
    return checks


def _structured_element(
    structure: PageStructure,
    element: PageElement,
    found: list[DraftBlock] | None,
    layout: TranslationFormat,
) -> ValidationCheck:
    if element.kind == "printed_page_number" and not layout.require_page_number:
        return _check(
            "printed_page_number",
            PASS,
            (element.element_id,),
            "The translation format does not require the printed page number.",
        )
    if element.confidence != "high":
        return _check(
            element.kind,
            REVIEW_REQUIRED,
            (element.element_id,),
            "This source element is low confidence, so its reading is not a required fact.",
        )
    if not found or not found[0].text.strip():
        return _check(
            element.kind,
            FAILED,
            (element.element_id,),
            f"The structured draft has no text for high-confidence {element.kind}.",
        )
    text = found[0].text
    if element.kind == "paragraph_marker":
        return _marker_check(element, text)
    if element.kind == "numbered_item":
        return _item_check(element, text)
    if element.kind == "footnote":
        return _footnote_check(element, text)
    if element.kind == "printed_page_number":
        return _page_number_check(element, text, structure)
    if element.kind in {"opening_fragment", "closing_fragment"}:
        return _fragment_check(element, text)
    if element.kind == "heading":
        return _check(
            "heading",
            PASS,
            (element.element_id,),
            "The heading occurrence has its own block. The English wording is not certified.",
        )
    return _check(
        element.kind,
        PASS,
        (element.element_id,),
        f"The high-confidence {element.kind} has a block. The English wording is not certified.",
    )


def _prose_checks(
    structure: PageStructure,
    text: str,
    layout: TranslationFormat,
) -> list[ValidationCheck]:
    checks: list[ValidationCheck] = []
    unmapped: list[str] = []
    for element in structure.elements:
        if element.confidence != "high":
            checks.append(
                _check(
                    element.kind,
                    REVIEW_REQUIRED,
                    (element.element_id,),
                    "This source element is low confidence and is not verified in free-form prose.",
                )
            )
            continue
        if element.kind == "paragraph_marker":
            continue
        if element.kind == "numbered_item":
            continue
        if element.kind == "footnote":
            continue
        if element.kind == "printed_page_number":
            if layout.require_page_number:
                checks.append(_page_number_check(element, text, structure))
            continue
        if element.kind in {"opening_fragment", "closing_fragment"}:
            checks.append(_prose_fragment(element, text))
            continue
        unmapped.append(element.element_id)
    checks.extend(_prose_markers(structure, text))
    checks.extend(_prose_items(structure, text))
    checks.extend(_prose_footnotes(structure, text))
    if unmapped:
        checks.append(
            _check(
                "prose_unmapped",
                REVIEW_REQUIRED,
                tuple(unmapped),
                "Free-form prose does not show which English span is which heading, header, or paragraph.",
            )
        )
    return checks


def _prose_markers(structure: PageStructure, text: str) -> list[ValidationCheck]:
    grouped: dict[str, list[PageElement]] = {}
    for element in structure.elements:
        if element.kind == "paragraph_marker" and element.confidence == "high" and element.number:
            grouped.setdefault(element.number, []).append(element)
    checks: list[ValidationCheck] = []
    for number, elements in grouped.items():
        found = len(re.findall(rf"\[{re.escape(number)}\]", text))
        ids = tuple(element.element_id for element in elements)
        if found < len(elements):
            checks.append(
                _check(
                    "paragraph_marker",
                    FAILED,
                    ids,
                    f"Expected {len(elements)} occurrence(s) of [{number}] in the prose and found {found}.",
                )
            )
        else:
            checks.append(
                _check(
                    "paragraph_marker",
                    PASS,
                    ids,
                    f"[{number}] appears {found} time(s) in the prose.",
                )
            )
    return checks


def _prose_items(structure: PageStructure, text: str) -> list[ValidationCheck]:
    return _prose_numbered(structure, text, "numbered_item", _item_line_count, "numbered item")


def _prose_footnotes(structure: PageStructure, text: str) -> list[ValidationCheck]:
    return _prose_numbered(structure, text, "footnote", _footnote_line_count, "footnote")


_KIND_COUNT_WORDS = {
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
}


def _is_kind_count(element: PageElement) -> bool:
    """``๒ อย่าง`` continues a sentence as 'two kinds'. It is not footnote 2.

    A gloss footnote names a word and then explains it. A count of kinds
    has อย่าง as its first word.
    """
    if element.kind != "footnote" or not element.number:
        return False
    text = element.text.translate(_WESTERN_DIGITS).lstrip()
    return re.match(rf"{re.escape(element.number)}\s+อย่าง(?=\s|$)", text) is not None


def _renders_kind_count(text: str, number: str) -> bool:
    word = _KIND_COUNT_WORDS.get(number)
    if word and re.search(rf"\b{word}\b", text, re.IGNORECASE):
        return True
    return re.search(rf"(?<!\d){re.escape(number)}(?!\d)", text) is not None


def _prose_numbered(
    structure: PageStructure,
    text: str,
    kind: str,
    counter,
    label: str,
) -> list[ValidationCheck]:
    grouped: dict[str, list[PageElement]] = {}
    unnumbered: list[PageElement] = []
    for element in structure.elements:
        if element.kind != kind or element.confidence != "high":
            continue
        if not element.number:
            unnumbered.append(element)
            continue
        grouped.setdefault(element.number, []).append(element)
    checks: list[ValidationCheck] = []
    for element in unnumbered:
        checks.append(
            _check(
                kind,
                REVIEW_REQUIRED,
                (element.element_id,),
                f"This {label} has no stable number to find in free-form prose.",
            )
        )
    for number, elements in grouped.items():
        ids = tuple(element.element_id for element in elements)
        if kind == "footnote" and all(_is_kind_count(element) for element in elements):
            if _renders_kind_count(text, number):
                checks.append(
                    _check(
                        kind,
                        PASS,
                        ids,
                        f"{number} อย่าง is a count of kinds, and the English keeps that number. "
                        "It is not a footnote line.",
                    )
                )
            else:
                checks.append(
                    _check(
                        kind,
                        FAILED,
                        ids,
                        f"The Thai counts {number} kinds. The English does not keep that number. "
                        "This check does not prove the translation is faithful.",
                    )
                )
            continue
        found = counter(text, number)
        if found < len(elements):
            checks.append(
                _check(
                    kind,
                    FAILED,
                    ids,
                    f"Expected {len(elements)} {label} line(s) numbered {number} and found {found}. "
                    "A numbered list line does not count as a footnote.",
                )
            )
        else:
            checks.append(
                _check(
                    kind,
                    PASS,
                    ids,
                    f"Found {found} {label} line(s) numbered {number}.",
                )
            )
    return checks


def _marker_check(element: PageElement, text: str) -> ValidationCheck:
    token = f"[{element.number}]"
    if element.number and token in text:
        return _check(
            "paragraph_marker",
            PASS,
            (element.element_id,),
            f"The block contains {token}.",
        )
    return _check(
        "paragraph_marker",
        FAILED,
        (element.element_id,),
        f"The block does not contain the paragraph marker {token}.",
    )


def _item_check(element: PageElement, text: str) -> ValidationCheck:
    if element.number and _item_line_count(text, element.number):
        return _check(
            "numbered_item",
            PASS,
            (element.element_id,),
            f"The block contains list line {element.number}.",
        )
    return _check(
        "numbered_item",
        FAILED,
        (element.element_id,),
        f"The block does not contain list line {element.number}.",
    )


def _footnote_check(element: PageElement, text: str) -> ValidationCheck:
    if not element.number:
        return _check(
            "footnote",
            REVIEW_REQUIRED,
            (element.element_id,),
            "This footnote has no stable number.",
        )
    if _footnote_line_count(text, element.number):
        return _check(
            "footnote",
            PASS,
            (element.element_id,),
            f"The block contains footnote line {element.number}.",
        )
    if _item_line_count(text, element.number):
        return _check(
            "footnote",
            FAILED,
            (element.element_id,),
            f"The block numbers {element.number} as a list item. A list item does not satisfy the footnote.",
        )
    return _check(
        "footnote",
        FAILED,
        (element.element_id,),
        f"The block does not contain footnote line {element.number}.",
    )


def _page_number_check(
    element: PageElement,
    text: str,
    structure: PageStructure,
) -> ValidationCheck:
    if _repeats_attached_footnote(structure, element):
        return _check(
            "printed_page_number",
            PASS,
            (element.element_id,),
            f"The lone numeral {element.number} repeats a footnote marker attached to a word. "
            "It is not required as a second page number.",
        )
    if element.number and _has_lone_number(text, element.number):
        return _check(
            "printed_page_number",
            PASS,
            (element.element_id,),
            f"The draft has a line whose only token is {element.number}.",
        )
    return _check(
        "printed_page_number",
        FAILED,
        (element.element_id,),
        f"The draft has no line whose only token is the page number {element.number}.",
    )


def _fragment_check(element: PageElement, text: str) -> ValidationCheck:
    bracket = _fragment_bracket(element.text)
    if bracket and bracket not in text:
        return _check(
            element.kind,
            FAILED,
            (element.element_id,),
            f"The fragment block omits the printed bracket {bracket}.",
        )
    return _check(
        element.kind,
        PASS,
        (element.element_id,),
        "The fragment has its own block and keeps its printed bracket. The wording is not certified.",
    )


def _prose_fragment(element: PageElement, text: str) -> ValidationCheck:
    bracket = _fragment_bracket(element.text)
    visible = _without_paragraph_markers(text)
    if bracket and bracket not in visible:
        return _check(
            element.kind,
            FAILED,
            (element.element_id,),
            f"The prose omits the fragment bracket {bracket}. "
            "A paragraph marker such as [6] does not supply it. "
            "This check does not prove the translation is faithful.",
        )
    return _check(
        element.kind,
        REVIEW_REQUIRED,
        (element.element_id,),
        "The fragment bracket is present outside the paragraph markers. The wording is not certified.",
    )


def _unsupported_numbering(
    structure: PageStructure,
    text: str,
    blocks: dict[str, list[DraftBlock]],
    source: str = "",
) -> list[ValidationCheck]:
    western = source.translate(_WESTERN_DIGITS)
    printed = set(_HIERARCHICAL_RE.findall(western))
    labels = sorted(set(_HIERARCHICAL_RE.findall(text)) - printed)
    printed_markers = set(re.findall(r"\[\s*(\d+)\s*\]", western))
    extra_markers = sorted(
        {
            number
            for number in _MARKER_RE.findall(text)
            if number not in _numbers(structure, "paragraph_marker")
            and number not in printed_markers
        }
    )
    if not labels and not extra_markers:
        return []
    ids: list[str] = []
    for element_id, found in blocks.items():
        blob = "\n".join(block.text for block in found)
        if any(label in blob for label in labels) or any(f"[{number}]" in blob for number in extra_markers):
            ids.append(element_id)
    parts: list[str] = []
    if labels:
        parts.append("hierarchical numbering " + ", ".join(labels))
    if extra_markers:
        parts.append("paragraph markers " + ", ".join(f"[{number}]" for number in extra_markers))
    return [
        _check(
            "unsupported_numbering",
            FAILED,
            tuple(ids),
            "The draft introduces " + " and ".join(parts) + ", which this page's structure does not have.",
        )
    ]


def heading_is_between(text: str, heading: str, after: str, before: str) -> bool:
    """True when ``heading`` sits after ``after`` and before ``before``.

    A heading that is present once can still be in the wrong place.
    Counting it does not answer this.
    """
    heading_at = text.find(heading)
    after_at = text.find(after)
    before_at = text.find(before)
    return heading_at != -1 and after_at != -1 and before_at != -1 and after_at < heading_at < before_at


def item_numbers_in_order(text: str) -> tuple[str, ...]:
    """List numbers in the order their lines appear, including a marker glued on."""
    found: list[str] = []
    for line in _lines(text):
        match = _ITEM_LINE_RE.match(line) or _GLUED_ITEM_RE.match(line)
        if match:
            found.append(match.group(1))
    return tuple(found)


def _without_paragraph_markers(text: str) -> str:
    return _MARKER_RE.sub("", text)


def _source_text(structure: PageStructure, skip: PageElement | None = None) -> str:
    return "".join(
        element.text
        for element in structure.elements
        if skip is None or element.element_id != skip.element_id
    )


def _repeats_attached_footnote(structure: PageStructure, element: PageElement) -> bool:
    if element.kind != "printed_page_number" or not element.number:
        return False
    opening = next(
        (
            item
            for item in structure.elements
            if item.kind == "printed_page_number" and item.order < element.order
        ),
        None,
    )
    if opening is None or opening.number == element.number:
        return False
    return element.number in _attached_footnote_numbers(_source_text(structure, element))


def _duplicate_footnote_markers(structure: PageStructure, text: str) -> list[ValidationCheck]:
    """Fail a standalone digit that repeats a footnote already marked with a superscript."""
    superscripts = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    problems: list[str] = []
    for element in structure.elements:
        if not _repeats_attached_footnote(structure, element) or not element.number:
            continue
        if not _has_lone_number(text, element.number):
            continue
        mark = element.number.translate(superscripts)
        if mark in text or _footnote_line_count(text, element.number):
            problems.append(element.number)
    if not problems:
        return []
    numbers = ", ".join(dict.fromkeys(problems))
    return [
        _check(
            "duplicate_footnote_marker",
            FAILED,
            (),
            f"The draft prints footnote number {numbers} both as a standalone line and as a footnote marker. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _collapsed_existence_claims(source: str, draft: str) -> list[ValidationCheck]:
    """The clause บัดนี้ก็ไม่มี is a present claim, not a participle of the past one.

    Both clauses have to stay. A sentence can contain every word of one
    clause and still drop the other.
    """
    if "ไม่ได้มีแล้ว" not in source or "บัดนี้ก็ไม่มี" not in source:
        return []
    folded = draft.casefold()
    past = "did not exist" in folded or "didn't exist" in folded
    present = bool(re.search(r"now\b.{0,40}\b(?:do|does) not exist", folded))
    collapsed = "not having existed" in folded or "having not existed" in folded
    if past and present and not collapsed:
        return []
    return [
        _check(
            "collapsed_claim",
            FAILED,
            (),
            "The Thai states two claims: formerly I did not exist, and now I do not exist either. "
            "The English does not keep the present claim as its own statement. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _item_order(structure: PageStructure, text: str) -> list[ValidationCheck]:
    """Fail when numbered items appear in a different order from the source."""
    expected = [
        element.number
        for element in structure.elements
        if element.kind == "numbered_item" and element.number
    ]
    found = [number for number in item_numbers_in_order(text) if number in expected]
    present = [number for number in expected if number in found]
    if found == present:
        return []
    return [
        _check(
            "item_order",
            FAILED,
            (),
            "The numbered items are not in the source order: "
            + ", ".join(found)
            + ". This check does not prove the translation is faithful.",
        )
    ]


def _duplicated_markers(structure: PageStructure, text: str) -> list[ValidationCheck]:
    """Fail a paragraph marker that is printed again as a list line.

    ``[148]`` is one printed token. A following line ``148.`` is a second
    token the page did not print. A real numbered item such as ``61.``
    is a different number and is not this finding.
    """
    markers = _numbers(structure, "paragraph_marker")
    items = _numbers(structure, "numbered_item")
    found = [
        number
        for number in _list_line_numbers(text)
        if number in markers and number not in items
    ]
    if not found:
        return []
    numbers = ", ".join(dict.fromkeys(found))
    return [
        _check(
            "duplicated_marker",
            FAILED,
            (),
            f"The paragraph marker {numbers} is also printed as a list number. "
            "The page prints that number once, as [N]. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _incorrect_item_numbers(
    structure: PageStructure,
    text: str,
    source: str = "",
) -> list[ValidationCheck]:
    """Fail a list number that this page does not print as a numbered item.

    An outline head such as ``๗.ชาลิยสูตร`` is printed even when the
    structure detector did not store it as its own numbered item.
    ``๑.๑`` is a hierarchical label, not an outline head ``1``.
    """
    expected = _numbers(structure, "numbered_item")
    markers = _numbers(structure, "paragraph_marker")
    printed = set(_OUTLINE_HEAD_RE.findall(source.translate(_WESTERN_DIGITS)))
    found = [
        number
        for number in _list_line_numbers(text)
        if number not in expected and number not in markers and number not in printed
    ]
    if not found:
        return []
    numbers = ", ".join(dict.fromkeys(found))
    return [
        _check(
            "incorrect_number",
            FAILED,
            (),
            f"The draft numbers list items {numbers}, which are not numbered items on this page. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _unwanted_ellipsis(text: str, source: str = "") -> list[ValidationCheck]:
    """Fail an ellipsis the Thai page does not print.

    A preface quotation can already contain ``...``. That mark is not
    one the draft added. Two dots are the same mark on these pages.
    """
    if len(_ELLIPSIS_RE.findall(text)) <= len(_ELLIPSIS_RE.findall(source)):
        return []
    return [
        _check(
            "unwanted_ellipsis",
            FAILED,
            (),
            "The draft adds an ellipsis. Write the Thai out, or stop at the page boundary without one. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _terminology_checks(source: str, draft: str) -> list[ValidationCheck]:
    """Review a frozen term when its English form is absent.

    Longer Thai phrases are removed first, so a shorter phrase inside them
    is not required again. A hit only says the frozen word is missing.
    """
    remaining = source
    missing: list[str] = []
    folded = draft.casefold()
    for thai, english in BUDDHIST_TERMINOLOGY:
        if len(thai) < _TERMINOLOGY_MIN_THAI or thai not in remaining:
            continue
        remaining = remaining.replace(thai, "\u0000")
        if not _term_rendered(english, folded):
            missing.append(f"{thai} = {english}")
    if not missing:
        return []
    shown = "; ".join(missing[:5])
    extra = f" ({len(missing) - 5} more)" if len(missing) > 5 else ""
    return [
        _check(
            "terminology",
            REVIEW_REQUIRED,
            (),
            "The frozen English is missing for: "
            + shown
            + extra
            + ". This check does not prove the translation is faithful.",
        )
    ]


def _term_rendered(english: str, folded_draft: str) -> bool:
    """True when the draft uses the glossary form or its parenthetical gloss.

    ``passing away (move)`` is also satisfied by ``pass away (move)``,
    because the sentence may inflect the head word. The gloss in
    parentheses still has to be the glossary gloss.
    """
    if english.casefold() in folded_draft:
        return True
    match = re.fullmatch(r".+ \(([^)]+)\)", english.strip())
    return bool(match and f"({match.group(1).casefold()})" in folded_draft)


def _meaning_checks(source: str, draft: str) -> list[ValidationCheck]:
    """Source-aware wording checks. They do not certify a translation."""
    checks: list[ValidationCheck] = []
    checks.extend(_parenthetical_gloss(source, draft))
    checks.extend(_item_labels(source, draft))
    checks.extend(_reality_phrase(source, draft))
    checks.extend(_born_again(source, draft))
    checks.extend(_material_food(source, draft))
    checks.extend(_address_number(source, draft))
    checks.extend(_shared_verb(source, draft))
    checks.extend(_being_number(source, draft))
    checks.extend(_intensifier(source, draft))
    checks.extend(_unsupported_quotes(source, draft))
    checks.extend(_extra_double_quotes(source, draft))
    checks.extend(_page_boundary(source, draft))
    checks.extend(_dropped_aggregates(source, draft))
    checks.extend(_evasive_doctrine(source, draft))
    checks.extend(_contact_cause(source, draft))
    checks.extend(_feeling_word(source, draft))
    checks.extend(_supreme_dhamma(source, draft))
    checks.extend(_round_wording(source, draft))
    checks.extend(_split_fragment(source, draft))
    checks.extend(_cessation_word(source, draft))
    checks.extend(_silent_subject(source, draft))
    checks.extend(_added_header(source, draft))
    checks.extend(_added_page_number(source, draft))
    return checks


def _parenthetical_gloss(source: str, draft: str) -> list[ValidationCheck]:
    if not re.search(r"จุติ\s*\(เคลื่อน\)", source):
        return []
    if re.search(r"\([^)]*\bfall\b[^)]*\)", draft, re.IGNORECASE):
        return [
            _check(
                "parenthetical_gloss",
                FAILED,
                (),
                "The parenthetical gloss เคลื่อน means move. The English parenthesis says fall. "
                "This check does not prove the translation is faithful.",
            )
        ]
    if not re.search(r"\([^)]*\bmove\b[^)]*\)", draft, re.IGNORECASE):
        return [
            _check(
                "parenthetical_gloss",
                REVIEW_REQUIRED,
                (),
                "The source glosses จุติ with เคลื่อน (move). The English has no parenthesis that says move. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _item_labels(source: str, draft: str) -> list[ValidationCheck]:
    numbers = [str(int(number.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")))) for number in re.findall(r"ข้อ\s*([๐-๙0-9]+)", source)]
    if not numbers:
        return []
    mislabeled = [
        number
        for number in dict.fromkeys(numbers)
        if re.search(rf"\bsections?\s+{re.escape(number)}\b", draft, re.IGNORECASE)
    ]
    if not mislabeled:
        return []
    listed = ", ".join(mislabeled)
    return [
        _check(
            "item_label",
            FAILED,
            (),
            f"ข้อ followed by {listed} refers to numbered items. The English calls them sections. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _reality_phrase(source: str, draft: str) -> list[ValidationCheck]:
    if "ถูกต้องตามความเป็นจริง" not in source:
        return []
    if re.search(r"\brightly speak(?:ing)?\b", draft, re.IGNORECASE):
        return [
            _check(
                "reality_phrase",
                FAILED,
                (),
                "ถูกต้องตามความเป็นจริง qualifies the statement as agreeing with reality. "
                "Rightly speaking qualifies the act of speaking. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _born_again(source: str, draft: str) -> list[ValidationCheck]:
    if "ไม่เกิดอีก" not in source:
        return []
    if re.search(r"non-becoming|does not exist again|non-existence\b.{0,40}\bagain", draft, re.IGNORECASE):
        return [
            _check(
                "born_again",
                FAILED,
                (),
                "ไม่เกิดอีก means not being born again. The English says non-becoming, non-existence, "
                "or not existing again. This check does not prove the translation is faithful.",
            )
        ]
    return []


def _material_food(source: str, draft: str) -> list[ValidationCheck]:
    # กากข้าวเป็นอาหาร (eating rice refuse) contains the phrase but is a different food.
    if "ข้าวเป็นอาหาร" not in source.replace("กากข้าวเป็นอาหาร", ""):
        return []
    if re.search(r"\bboiled rice\b", draft, re.IGNORECASE):
        return [
            _check(
                "material_food",
                FAILED,
                (),
                "ข้าวเป็นอาหาร means material food. Boiled rice narrows it. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _address_number(source: str, draft: str) -> list[ValidationCheck]:
    if "ท่านผู้เจริญ" not in source:
        return []
    if source.count("ท่านผู้เจริญ") == source.count("ท่านผู้เจริญนี้"):
        return []
    singular = re.search(r"คนนั้น|คนหนึ่ง|บางคน", source) is not None
    plural = re.search(r"\bsirs\b", draft, re.IGNORECASE) is not None
    if singular and plural:
        return [
            _check(
                "address_number",
                FAILED,
                (),
                "ท่านผู้เจริญ addresses one person here. The English address is plural. "
                "This check does not prove the translation is faithful.",
            )
        ]
    without_shared = re.sub(r"\b(?:venerable|good)\s+sirs?\b", "", draft, flags=re.IGNORECASE)
    if re.search(r"\bsirs?\b", without_shared, re.IGNORECASE):
        return [
            _check(
                "address_form",
                REVIEW_REQUIRED,
                (),
                "ท่านผู้เจริญ is the vocative venerable sir, singular or plural to match the addressee. "
                "The English uses a different form of address. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _shared_verb(source: str, draft: str) -> list[ValidationCheck]:
    if "เพราะล่วง" not in source:
        return []
    if re.search(r"\bovercoming\b", draft, re.IGNORECASE):
        return [
            _check(
                "shared_verb",
                FAILED,
                (),
                "เพราะล่วง before a perception or a base is transcending. Overcoming changes that verb. "
                "This check does not prove the translation is faithful.",
            )
        ]
    if "transcending" not in draft.casefold():
        return [
            _check(
                "shared_verb",
                REVIEW_REQUIRED,
                (),
                "เพราะล่วง before a perception or a base is rendered transcending elsewhere. "
                "The English does not use that verb. This check does not prove the translation is faithful.",
            )
        ]
    return []


def _being_number(source: str, draft: str) -> list[ValidationCheck]:
    if "ของสัตว์" not in source:
        return []
    if re.search(r"\ba being\b", draft, re.IGNORECASE) and not re.search(r"\bbeings\b", draft, re.IGNORECASE):
        return [
            _check(
                "grammatical_number",
                REVIEW_REQUIRED,
                (),
                "ของสัตว์ in this generic statement is plural or generic. The English says a being and not beings. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _intensifier(source: str, draft: str) -> list[ValidationCheck]:
    if not re.search(r"\bquite\b", draft, re.IGNORECASE):
        return []
    if re.search(r"ค่อนข้าง|ทีเดียว|จริงๆ|จริง ๆ|โดยแท้|เหลือเกิน", source):
        return []
    return [
        _check(
            "intensifier",
            REVIEW_REQUIRED,
            (),
            "The English says quite, and the Thai has no word found for that intensifier. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _unsupported_quotes(source: str, draft: str) -> list[ValidationCheck]:
    """Flag quotation marks the Thai page does not print.

    A paragraph or numbered item opened as a quotation is a layout claim
    the source does not make, so that fails. A mark inside a sentence may
    be English punctuation for speech the Thai introduces with ว่า and no
    printed quotes, so that stays for a person to judge.
    """
    if any(char in source for char in "\"“”‘’"):
        return []
    wrapped = False
    for raw in draft.splitlines():
        line = raw.strip()
        if re.match(r"^(?:\[\d+\]\s*)?[\"“‘']", line):
            wrapped = True
        elif re.match(r"^\d+\.\s*(?:\(\d+\)\s*)?[\"“‘']", line):
            wrapped = True
    if wrapped:
        return [
            _check(
                "unsupported_quotes",
                FAILED,
                (),
                "A paragraph or numbered item is opened as a quotation. "
                "The Thai page does not print those marks. "
                "This check does not prove the translation is faithful.",
            )
        ]
    incidental = any(char in draft for char in "\"“”‘’") or bool(
        re.search(r"(^|\s)'[A-Z]", draft) or re.search(r"[A-Za-z]'(\s|$)", draft)
    )
    if incidental:
        return [
            _check(
                "unsupported_quotes",
                REVIEW_REQUIRED,
                (),
                "The Thai page prints no quotation marks. The English uses some inside a sentence. "
                "A person must decide whether they only mark speech. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _dropped_aggregates(source: str, draft: str) -> list[ValidationCheck]:
    if "กำหนดขันธ์" not in source:
        return []
    if "aggregate" in draft.casefold():
        return []
    return [
        _check(
            "dropped_aggregates",
            FAILED,
            (),
            "กำหนดขันธ์ names the aggregates of a time. The English drops the aggregates. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _evasive_doctrine(source: str, draft: str) -> list[ValidationCheck]:
    """Fail the substitutes that replace วาทะหลบเลี่ยงไม่แน่นอน.

    A contents gloss such as ลัทธิที่หลบเลี่ยงไม่แน่นอน is a different
    phrase and is not this check. Evasive and indeterminate passes.
    """
    if "วาทะหลบเลี่ยงไม่แน่นอน" not in source and "กล่าวหลบเลี่ยงไม่แน่นอน" not in source:
        return []
    if re.search(r"equivocat|indefinite|\buncertain", draft, re.IGNORECASE):
        return [
            _check(
                "evasive_doctrine",
                FAILED,
                (),
                "หลบเลี่ยงไม่แน่นอน means evasive and indeterminate. "
                "The English says equivocation, uncertainty, or indefinite. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _contact_cause(source: str, draft: str) -> list[ValidationCheck]:
    if "เพราะผัสสะเป็นเหตุ" not in source:
        return []
    if re.search(r"contact is the condition", draft, re.IGNORECASE):
        return [
            _check(
                "contact_cause",
                FAILED,
                (),
                "เพราะผัสสะเป็นเหตุ means contact is the cause. The English calls that contact a condition. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _feeling_word(source: str, draft: str) -> list[ValidationCheck]:
    if "รู้สึกได้" not in source:
        return []
    if re.search(r"\banything\b", draft, re.IGNORECASE):
        return [
            _check(
                "feeling_word",
                FAILED,
                (),
                "รู้สึกได้ after contact means experience feeling. The English says anything. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _supreme_dhamma(source: str, draft: str) -> list[ValidationCheck]:
    if "บรมธรรม" not in source:
        return []
    if re.search(r"supreme state", draft, re.IGNORECASE):
        return [
            _check(
                "supreme_dhamma",
                FAILED,
                (),
                "บรมธรรม means the supreme Dhamma. The English says the supreme state. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _round_wording(source: str, draft: str) -> list[ValidationCheck]:
    if "ไม่มีวัฏฏะ" not in source:
        return []
    if re.search(r"free from the round|being free from", draft, re.IGNORECASE):
        return [
            _check(
                "round_wording",
                FAILED,
                (),
                "ไม่มีวัฏฏะ means there is no round of rebirth. "
                "Being free from the round is a different claim. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _split_fragment(source: str, draft: str) -> list[ValidationCheck]:
    """นี้ that completes เพียงเท่านี้ is not itself a question."""
    if not re.search(r"(?m)^\s*นี้\s*เพราะเหตุไร", source):
        return []
    if re.search(r"\bthis\s*\?", draft, re.IGNORECASE):
        return [
            _check(
                "split_fragment",
                FAILED,
                (),
                "นี้ here finishes 'this' from the previous page. The question is เพราะเหตุไร, "
                "For what reason. The English puts the question mark on this. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _cessation_word(source: str, draft: str) -> list[ValidationCheck]:
    if "ความดับ" not in source or "จุติ" in source:
        return []
    # ความเสื่อมไป is arising-and-passing-away. That English is not จุติ,
    # and it is not a substitute for ความดับ when cessation is also translated.
    if "ความเสื่อม" in source and re.search(r"\bcessation\b", draft, re.IGNORECASE):
        return []
    if re.search(r"\bpass(?:ing)? away\b", draft, re.IGNORECASE):
        return [
            _check(
                "cessation_word",
                FAILED,
                (),
                "ความดับ means cessation. Passing away translates จุติ, which this page does not use for that word. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _silent_subject(source: str, draft: str) -> list[ValidationCheck]:
    if "ท้าวเธอ" not in source or "ทรงนิ่ง" not in source:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", draft)
    for sentence in sentences:
        if not re.search(r"remained silent|was silent|kept silent", sentence, re.IGNORECASE):
            continue
        names_the_king = re.search(r"king|majesty|ajātasattu|ajatasattu", sentence, re.IGNORECASE)
        names_the_minister = re.search(r"\bminister\b", sentence, re.IGNORECASE)
        if names_the_minister and not names_the_king:
            return [
                _check(
                    "silent_subject",
                    FAILED,
                    (),
                    "ท้าวเธอทรงนิ่ง means the king remained silent. "
                    "The English gives that silence to the minister. "
                    "This check does not prove the translation is faithful.",
                )
            ]
    return []


def _added_header(source: str, draft: str) -> list[ValidationCheck]:
    if "พระสุตตันตปิฎก" in source:
        return []
    if re.search(r"Sutta\s+Pi[tṭ]aka", draft):
        return [
            _check(
                "added_header",
                FAILED,
                (),
                "The English adds a Sutta Piṭaka running header. This Thai page does not print that header. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return []


def _added_page_number(source: str, draft: str) -> list[ValidationCheck]:
    """Fail a lone numeral the Thai page does not print as its own line."""
    digits = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
    allowed: set[str] = set()
    for line in source.splitlines():
        token = line.strip().translate(digits)
        if re.fullmatch(r"\d{1,4}", token):
            allowed.add(str(int(token)))
    extra = [
        str(int(line.strip()))
        for line in draft.splitlines()
        if re.fullmatch(r"\d{1,4}", line.strip()) and str(int(line.strip())) not in allowed
    ]
    if not extra:
        return []
    numbers = ", ".join(dict.fromkeys(extra))
    return [
        _check(
            "added_page_number",
            FAILED,
            (),
            f"The English has a line whose only token is {numbers}. "
            "This Thai page does not print that number on a line of its own. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _extra_double_quotes(source: str, draft: str) -> list[ValidationCheck]:
    """Review double quotes added around a page that prints only a single quote."""
    if any(char in source for char in "“”\""):
        return []
    if not any(char in source for char in "‘’'"):
        return []
    if not any(char in draft for char in "“”\""):
        return []
    return [
        _check(
            "extra_quotes",
            REVIEW_REQUIRED,
            (),
            "The Thai page prints a single quotation mark and no double quotation mark. "
            "The English adds double quotation marks. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _list_line_numbers(text: str) -> list[str]:
    found: list[str] = []
    for line in _lines(text):
        match = _ITEM_LINE_RE.match(line) or _GLUED_ITEM_RE.match(line)
        if match:
            found.append(match.group(1))
    return found


def _page_boundary(source: str, draft: str) -> list[ValidationCheck]:
    """Review a draft that stops where the Thai stops inside a sentence.

    Thai prose often has no full stop, so a missing period is not itself
    an error. A trailing แต่, และ, or หรือ is. Finishing that sentence
    fails. Stopping with it is left for a person to confirm.
    """
    body = []
    for raw in source.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"[๐-๙]{1,4}", line):
            continue
        if re.match(r"^[๐-๙]{1,2}(\s|[\u0E01-\u0E3A\u0E3F-\u0E4E])", line):
            continue
        if ("[" in line) != ("]" in line):
            continue
        body.append(line)
    if not body:
        return []
    tail = body[-1]
    if not tail.endswith(("แต่", "และ", "หรือ")):
        return []
    prose = []
    for raw in draft.splitlines():
        line = raw.strip()
        if not line or line[:1] in "⁰¹²³⁴⁵⁶⁷⁸⁹":
            continue
        if re.fullmatch(r"\d{1,4}", line) or re.match(r"^\d{1,2}\s+\S", line):
            continue
        if ("[" in line) != ("]" in line):
            continue
        prose.append(line)
    if not prose:
        return []
    ending = prose[-1]
    if ending.endswith((".", "?", "!")):
        return [
            _check(
                "page_boundary",
                FAILED,
                (),
                "The Thai stops at a conjunction. The English finishes the sentence on this page. "
                "This check does not prove the translation is faithful.",
            )
        ]
    return [
        _check(
            "page_boundary",
            REVIEW_REQUIRED,
            (),
            "The draft stops inside a sentence, as the Thai does. Confirm the stop is the same word. "
            "This check does not prove the translation is faithful.",
        )
    ]


def _rendering_checks(text: str, source_thai: str) -> list[ValidationCheck]:
    """Compare laid-out blocks with the draft's own lines.

    These checks report a heading, a section notice, or a header
    fragment that the renderer joined to the wrong region. They do not
    certify the wording.
    """
    from translation_pdf import layout_blocks

    blocks = layout_blocks(text, source_thai)
    checks: list[ValidationCheck] = []
    for block in blocks:
        if block.kind != "footnote":
            continue
        opened = "[" in block.text
        closed = "]" in block.text
        if opened != closed:
            checks.append(
                _check(
                    "header_in_footnote",
                    FAILED,
                    (),
                    "A header fragment is inside a footnote. "
                    "This check does not prove the translation is faithful.",
                )
            )
            break
    lines = _lines(text)
    for line in lines:
        if not _separate_title_line(line):
            continue
        merged = [
            block
            for block in blocks
            if block.kind == "paragraph" and line in block.text and block.text.strip() != line
        ]
        if merged:
            code = "notice_appended" if _closing_notice(line) else "heading_merged"
            checks.append(
                _check(
                    code,
                    FAILED,
                    (),
                    "A heading or section notice shares a block with ordinary paragraph text. "
                    "This check does not prove the translation is faithful.",
                )
            )
            break
    return checks


def _separate_title_line(line: str) -> bool:
    text = line.strip()
    if _closing_notice(text):
        return True
    if re.match(r"^\[\d+\]", text):
        return False
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+$", "", text).rstrip()
    text = text.rstrip("\"“”‘’'").rstrip()
    if not text or text[:1].islower() or len(text) > 90:
        return False
    if any(mark in text for mark in ";:"):
        return False
    if text.endswith((".", "?", "!", ",")):
        return False
    return "," in text


def _closing_notice(line: str) -> bool:
    text = line.strip()
    if not text or text[:1].islower() or len(text) > 60 or any(mark in text for mark in ",;:"):
        return False
    return text.casefold().rstrip(" .!?").endswith(("finished", "closed", "ended"))


def _missing_questions(source: str, draft: str) -> list[ValidationCheck]:
    expected = len(_QUESTION_RE.findall(source))
    found = draft.count("?")
    if expected <= found:
        return []
    return [
        _check(
            "missing_question",
            REVIEW_REQUIRED,
            (),
            f"The Thai has {expected} question cue(s) and the English has {found} question mark(s). "
            "This check does not prove the translation is faithful.",
        )
    ]


def _numbers(structure: PageStructure, kind: str) -> set[str]:
    return {element.number for element in structure.elements if element.kind == kind and element.number}


def _item_line_count(text: str, number: str) -> int:
    """Count a list line, including one printed on the same line as its marker.

    ``[12] 2. ...`` still contains item 2. A line that does not contain
    that item number does not count.
    """
    own_line = re.compile(rf"^{re.escape(number)}\.\s+\S")
    glued = re.compile(rf"^\[[0-9๐-๙]+\]\s+{re.escape(number)}\.\s+\S")
    return sum(1 for line in _lines(text) if own_line.match(line) or glued.match(line))


def _footnote_line_count(text: str, number: str) -> int:
    item = re.compile(rf"^{re.escape(number)}\.\s")
    superscript = number.translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    note = re.compile(rf"^(?:{re.escape(number)}|{re.escape(superscript)})\s+\S")
    count = 0
    for line in _lines(text):
        if item.match(line):
            continue
        if note.match(line):
            count += 1
    return count


def _has_lone_number(text: str, number: str) -> bool:
    return any(line.strip() == number for line in text.splitlines()) or text.strip() == number


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()] or ([text.strip()] if text.strip() else [])


def _fragment_bracket(text: str) -> str | None:
    stripped = text.strip()
    opened = "[" in stripped
    closed = "]" in stripped
    if closed and not opened:
        return "]"
    if opened and not closed:
        return "["
    return None

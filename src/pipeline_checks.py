"""Deterministic checks for one workflow record.

These checks do not establish that the English means what the Thai means.
They do not use a model. Semantic questions stay with the review stage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from translation_validator import lines_with_thai_letters


PASSED = "passed"
FAILED = "failed"
NOT_APPLICABLE = "not_applicable"

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_NUMBER_WORDS = {
    "0": "zero",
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
_DIGIT_RE = re.compile(r"\d+")
_FOOTNOTE_RE = re.compile(r"\[\d+\]")
_UNRESOLVED_RE = re.compile(r"⟦unresolved:.*?⟧")
_LIMIT = "This check does not establish semantic completeness or faithfulness."


@dataclass(frozen=True)
class ValidationCheck:
    """One mechanical check."""

    code: str
    status: str
    detail: str
    limitation: str
    mechanically_verifiable: bool


@dataclass(frozen=True)
class ValidationReport:
    """Validation kept apart from review findings."""

    status: str
    checks: tuple[ValidationCheck, ...]
    establishes_semantic_completeness: bool = False

    def __post_init__(self) -> None:
        if self.establishes_semantic_completeness:
            raise ValueError("Validation does not establish semantic completeness")


def validate_extra_page(
    *,
    source_text: str,
    english: str,
    document_id: str,
    page_id: str,
    expected_document_id: str,
    expected_page_id: str,
    unresolved_terms: tuple[str, ...],
    authoritative_terms: tuple[tuple[str, str], ...] = (),
    exact_tokens: tuple[str, ...] = (),
    glossary_stable: bool = True,
    revision_numbers: tuple[int, ...] = (),
    issue_ids: tuple[str, ...] = (),
    referenced_issue_ids: tuple[str, ...] = (),
) -> ValidationReport:
    """Check an extra-page proposal. Meaning is not decided here."""
    checks = [
        _page_association(document_id, page_id, expected_document_id, expected_page_id),
        _empty(english),
        _thai_letters(english),
        _line_count(source_text, english),
        _duplicate_lines(english),
        _digits(source_text, english),
        _footnotes(source_text, english),
        _exact_tokens(english, exact_tokens),
        _approved_spellings(source_text, english, authoritative_terms),
        _unresolved(unresolved_terms, english),
        _glossary(glossary_stable),
        _revisions(revision_numbers),
        _references(issue_ids, referenced_issue_ids),
        ValidationCheck(
            code="names_and_doctrine",
            status=NOT_APPLICABLE,
            detail="Names, negation, and doctrinal claims are not decided by character or token checks.",
            limitation=_LIMIT,
            mechanically_verifiable=False,
        ),
    ]
    status = FAILED if any(item.status == FAILED for item in checks) else PASSED
    return ValidationReport(status=status, checks=tuple(checks))


def validate_scripture_copy(
    *,
    document_id: str,
    page_id: str,
    expected_document_id: str,
    expected_page_id: str,
    model_called: bool,
    database_modified: bool,
    english: str,
    segments: tuple[tuple[str, str], ...],
) -> ValidationReport:
    """Check that a scripture proposal is still the supplied database copy."""
    expected = "\n".join(f"{segment_id}: {text}" for segment_id, text in segments)
    checks = [
        _page_association(document_id, page_id, expected_document_id, expected_page_id),
        ValidationCheck(
            code="scripture_database_copy",
            status=PASSED if english == expected and not model_called and not database_modified else FAILED,
            detail="Scripture English must remain the supplied database text.",
            limitation="This check confirms the copy. It does not re-translate the page.",
            mechanically_verifiable=True,
        ),
        ValidationCheck(
            code="line_alignment",
            status=NOT_APPLICABLE,
            detail="Database English is copied by segment id and is not a line-aligned model draft.",
            limitation=_LIMIT,
            mechanically_verifiable=False,
        ),
    ]
    status = FAILED if any(item.status == FAILED for item in checks) else PASSED
    return ValidationReport(status=status, checks=tuple(checks))


def _page_association(document_id: str, page_id: str, expected_document_id: str, expected_page_id: str) -> ValidationCheck:
    ok = document_id == expected_document_id and page_id == expected_page_id and bool(page_id)
    return ValidationCheck(
        "page_association",
        PASSED if ok else FAILED,
        "The proposal document and page ids match the source page.",
        "Ids associate records. They do not prove the translation.",
        True,
    )


def _empty(english: str) -> ValidationCheck:
    return ValidationCheck(
        "empty_translation",
        FAILED if not english.strip() else PASSED,
        "The English proposal is empty." if not english.strip() else "The English proposal has text.",
        _LIMIT,
        True,
    )


def _thai_letters(english: str) -> ValidationCheck:
    visible = _UNRESOLVED_RE.sub("", english)
    found = lines_with_thai_letters(visible)
    return ValidationCheck(
        "thai_letters_in_english",
        FAILED if found else PASSED,
        "Thai letters remain in the English outside unresolved markers." if found else "No Thai letters in the English outside unresolved markers.",
        "A Thai digit is not a letter. Text inside an unresolved marker is reported by the unresolved-terminology check.",
        True,
    )


def _line_count(source_text: str, english: str) -> ValidationCheck:
    source_lines = _lines(source_text)
    english_lines = _lines(english)
    ok = len(source_lines) == len(english_lines)
    return ValidationCheck(
        "line_count_differs",
        PASSED if ok else FAILED,
        f"Source lines: {len(source_lines)}. English lines: {len(english_lines)}.",
        "Equal line counts are not semantic completeness. A translator may still have dropped a clause inside a line.",
        True,
    )


def _duplicate_lines(english: str) -> ValidationCheck:
    lines = _lines(english)
    duplicated = len(lines) != len(set(lines)) and len(lines) > 1
    return ValidationCheck(
        "duplicate_english_lines",
        FAILED if duplicated else PASSED,
        "A non-empty English line is repeated." if duplicated else "No repeated English line.",
        "A repeated line may be a real refrain. This check only reports the repetition.",
        True,
    )


def _digits(source_text: str, english: str) -> ValidationCheck:
    missing = []
    lowered = english.lower()
    for number in _numbers(source_text):
        word = _NUMBER_WORDS.get(number)
        if number in english or (word is not None and re.search(rf"\b{word}\b", lowered)):
            continue
        missing.append(number)
    return ValidationCheck(
        "digit_token_absent",
        FAILED if missing else PASSED,
        "Source numbers absent from the English: " + ", ".join(missing) if missing else "Source number tokens are present as digits or basic number words.",
        "A present digit does not show that it modifies the right noun. Numbers above ten need digits. This is not semantic completeness.",
        True,
    )


def _footnotes(source_text: str, english: str) -> ValidationCheck:
    source = _FOOTNOTE_RE.findall(source_text)
    translated = _FOOTNOTE_RE.findall(english)
    ok = len(translated) >= len(source)
    return ValidationCheck(
        "footnote_markers",
        PASSED if ok else FAILED,
        f"Source footnote markers: {len(source)}. English footnote markers: {len(translated)}.",
        "Marker counts are not a reading of the note.",
        True,
    )


def _exact_tokens(english: str, tokens: tuple[str, ...]) -> ValidationCheck:
    if not tokens:
        return ValidationCheck(
            "exact_tokens",
            NOT_APPLICABLE,
            "No exact tokens were supplied with the page.",
            "Absent metadata is not a claim that every name was checked.",
            False,
        )
    missing = [token for token in tokens if token not in english]
    return ValidationCheck(
        "exact_tokens",
        FAILED if missing else PASSED,
        "Missing exact tokens: " + ", ".join(missing) if missing else "Supplied exact tokens are present.",
        "This copies caller-supplied tokens. It does not identify names on its own.",
        True,
    )


def _approved_spellings(
    source_text: str,
    english: str,
    terms: tuple[tuple[str, str], ...],
) -> ValidationCheck:
    missing = [english_term for thai, english_term in terms if thai in source_text and english_term not in english]
    return ValidationCheck(
        "approved_spelling_absent",
        FAILED if missing else PASSED,
        "Approved spellings not found in the English: " + "; ".join(missing) if missing else "Approved spellings that occur in the source are present as substrings.",
        "Substring presence does not show that the spelling is appropriate in context.",
        True,
    )


def _unresolved(terms: tuple[str, ...], english: str) -> ValidationCheck:
    markers = [term for term in terms if term]
    inline = "⟦unresolved:" in english
    present = bool(markers) or inline
    return ValidationCheck(
        "unresolved_terminology",
        FAILED if present else PASSED,
        "Unresolved terminology remains." if present else "No unresolved terminology was recorded.",
        "Leaving a term unresolved is safer than inventing English. It still withholds acceptance.",
        True,
    )


def _glossary(stable: bool) -> ValidationCheck:
    return ValidationCheck(
        "unauthorized_glossary_addition",
        PASSED if stable else FAILED,
        "The trusted store did not change during the run." if stable else "The trusted store changed during the run.",
        "This compares stored rows. It does not approve new terminology.",
        True,
    )


def _revisions(numbers: tuple[int, ...]) -> ValidationCheck:
    duplicated = len(numbers) != len(set(numbers))
    return ValidationCheck(
        "duplicate_revision",
        FAILED if duplicated else PASSED,
        "Revision numbers are not unique." if duplicated else "Revision numbers are unique.",
        "Unique numbers do not prove the correction is right.",
        True,
    )


def _references(issue_ids: tuple[str, ...], referenced: tuple[str, ...]) -> ValidationCheck:
    known = set(issue_ids)
    broken = [issue_id for issue_id in referenced if issue_id not in known]
    return ValidationCheck(
        "broken_issue_reference",
        FAILED if broken else PASSED,
        "Correction records point at unknown issues: " + ", ".join(broken) if broken else "Correction records point at recorded issues.",
        "A valid id does not prove the finding.",
        True,
    )


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _numbers(text: str) -> list[str]:
    converted = text.translate(_THAI_DIGITS)
    return _DIGIT_RE.findall(converted)

"""One Gemini experiment for a confirmed contents page.

``run_page_67`` selects PDF page 67. ``run_contents_page`` can select
another confirmed contents page, such as PDF page 65. The contents
package and prompt builders do not select a page. Nothing here calls
Gemini unless ``send`` is true, and a failed generation is not retried.

The experimental PDF is drawn by this module. It does not call the
sutta PDF renderer.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pymupdf

from contents_glossary import ContentsGlossary, contents_glossary
from contents_package import ContentsPackage, build_contents_package
from contents_prompt import (
    ENTRIES_HEADING,
    UNRESOLVED_HEADING,
    ContentsPrompt,
    build_contents_prompt,
)
from gemini_flash_lite_experiment import (
    INPUT_USD_PER_MILLION,
    MAX_OUTPUT_TOKENS,
    MODEL_ID,
    OUTPUT_USD_PER_MILLION,
    UrllibGeminiClient,
    estimate_cost,
)
from lean_prompt import LeanPrompt, build_generate_body
from translation_validator import lines_with_thai_digits, lines_with_thai_letters
from page_context import load_context_sources
from page_layout import DEFAULT_PDF_PATH, build_page_layout
from page_relationships import CONTENTS, analyze_page_relationships
from page_strategy import StrategyReview, select_page_strategy
from translation_pdf import font_path_for


PAGE = 67
EXPERIMENT_ROOT = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "output"
    / "experiments"
    / "contents_gemini_flash_lite"
)
# Prior single-page Flash-Lite estimates are about one cent. Above this
# approximate total the runner stops before any request.
ESTIMATE_LIMIT_USD = 0.10

PROTECTED_PATHS = (
    Path(__file__).resolve().parent.parent / "data" / "output" / "request_json_files" / "page_0077.json",
    Path(__file__).resolve().parent.parent / "data" / "output" / "translation_json_files" / "page_0077.json",
    Path(__file__).resolve().parent.parent / "data" / "output" / "translation_text_files" / "page_0077.txt",
    Path(__file__).resolve().parent.parent / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
    Path(__file__).resolve().parent.parent / "data" / "output" / "extracted_pages.json",
)

_REVIEW_TERMS = (
    "ลัทธิ",
    "วาทะ",
    "ศีล",
    "พระสูตร",
    "นิพพาน",
    "กรรม",
    "มูลเหตุ",
)


@dataclass(frozen=True)
class PreparedContentsExperiment:
    page_dir: Path
    package: ContentsPackage
    prompt: ContentsPrompt
    estimate: dict[str, Any]
    request_body: dict[str, Any]
    pdf_page: int = PAGE


@dataclass(frozen=True)
class ContentsExperimentResult:
    status: str
    page_dir: Path
    called_model: bool
    pdf_path: Path | None


def run_page_67(
    *,
    send: bool = False,
    client: Any = None,
    experiment_root: Path = EXPERIMENT_ROOT,
) -> ContentsExperimentResult:
    """Prepare page 67 and, when ``send`` is true, make one generation call."""
    return run_contents_page(PAGE, send=send, client=client, experiment_root=experiment_root)


def run_contents_page(
    pdf_page: int,
    *,
    send: bool = False,
    client: Any = None,
    experiment_root: Path = EXPERIMENT_ROOT,
) -> ContentsExperimentResult:
    """Prepare one confirmed contents page and, when ``send`` is true, call Gemini once."""
    prepared = prepare_contents_page(pdf_page, experiment_root=experiment_root)
    return execute_prepared(prepared, send=send, client=client)


def prepare_page_67(*, experiment_root: Path = EXPERIMENT_ROOT) -> PreparedContentsExperiment:
    """Build the page 67 contents package and prompt. This does not call Gemini."""
    return prepare_contents_page(PAGE, experiment_root=experiment_root)


def prepare_contents_page(
    pdf_page: int,
    *,
    experiment_root: Path = EXPERIMENT_ROOT,
) -> PreparedContentsExperiment:
    """Build one contents package and prompt. This does not call Gemini."""
    page_dir = experiment_root / f"page_{pdf_page:04d}"
    _require_fresh_directory(page_dir)
    review, package, prompt = _build_contents_page(pdf_page)
    if not isinstance(review, StrategyReview) or review.strategy != CONTENTS or not review.confirmed:
        raise RuntimeError(f"PDF page {pdf_page} is not a confirmed contents page. Gemini was not called.")
    thai_characters = sum(len(entry.title_text) + len(entry.number_text) for entry in package.entries)
    thai_characters += sum(len(line.text) for line in package.unresolved_lines)
    estimate = estimate_cost(len(prompt.system_prompt) + len(prompt.user_prompt), thai_characters)
    request_body = build_generate_body(
        LeanPrompt(
            pdf_page=pdf_page,
            system_prompt=prompt.system_prompt,
            user_prompt=prompt.user_prompt,
            source_thai="",
            approved_reference_ids=(),
            glossary=(),
            output_form="contents",
            neighbor_text_included=False,
        ),
        MAX_OUTPUT_TOKENS,
    )
    page_dir.mkdir(parents=True, exist_ok=True)
    _write_new(page_dir / "contents_package.json", package.as_dict())
    _write_text(page_dir / "contents_system_prompt.txt", prompt.system_prompt)
    _write_text(page_dir / "contents_user_prompt.txt", prompt.user_prompt)
    _write_new(
        page_dir / "experiment_metadata.json",
        _metadata(
            status="prepared",
            called_model=False,
            estimate=estimate,
            request_body=request_body,
            usage=None,
            cost=None,
            error=None,
            pdf_page=pdf_page,
        ),
    )
    return PreparedContentsExperiment(page_dir, package, prompt, estimate, request_body, pdf_page)


def execute_prepared(
    prepared: PreparedContentsExperiment,
    *,
    send: bool = False,
    client: Any = None,
) -> ContentsExperimentResult:
    """Send one prepared request, or return before any client call."""
    page_dir = prepared.page_dir
    if (page_dir / "gemini_response.txt").exists():
        raise FileExistsError(f"Refusing to overwrite {page_dir / 'gemini_response.txt'}")
    if not send:
        return ContentsExperimentResult("not_sent", page_dir, False, None)
    if prepared.estimate["estimated_total_usd"] > ESTIMATE_LIMIT_USD:
        _write_new(
            page_dir / "evaluation_report.json",
            {
                "status": "not_sent",
                "certifies_semantic_accuracy": False,
                "reason": "The approximate estimate is above the single-page experiment limit.",
                "estimate": prepared.estimate,
            },
        )
        return ContentsExperimentResult("estimate_above_limit", page_dir, False, None)
    if client is None and not _key_configured():
        _write_new(
            page_dir / "evaluation_report.json",
            {
                "status": "not_sent",
                "certifies_semantic_accuracy": False,
                "reason": "GEMINI_API_KEY is not set.",
            },
        )
        return ContentsExperimentResult("missing_api_key", page_dir, False, None)

    caller = client if client is not None else UrllibGeminiClient()
    try:
        response = caller.generate(prepared.request_body)
    except Exception as exc:
        message = _redact(str(exc))
        _write_text(page_dir / "gemini_response.txt", "")
        evaluation = _failed_evaluation(prepared.package, message)
        _write_new(page_dir / "evaluation_report.json", evaluation)
        _replace_metadata(
            page_dir,
            _metadata(
                status="failed",
                called_model=True,
                estimate=prepared.estimate,
                request_body=prepared.request_body,
                usage=None,
                cost=None,
                error=message,
                evaluation=evaluation,
                pdf_page=prepared.pdf_page,
            ),
        )
        return ContentsExperimentResult("failed", page_dir, True, None)

    text, usage, finish_reason, error = _read_response(response)
    _write_text(page_dir / "gemini_response.txt", text)
    evaluation = evaluate_contents_response(prepared.package, text, finish_reason, error)
    cost = _cost_from_usage(usage)
    _write_new(page_dir / "evaluation_report.json", evaluation)
    _replace_metadata(
        page_dir,
        _metadata(
            status="completed" if not error else "failed",
            called_model=True,
            estimate=prepared.estimate,
            request_body=prepared.request_body,
            usage=usage,
            cost=cost,
            error=error,
            finish_reason=finish_reason,
            evaluation=evaluation,
            pdf_page=prepared.pdf_page,
        ),
    )
    pdf_path = page_dir / f"page_{prepared.pdf_page:04d}_translation.pdf"
    render_contents_experiment_pdf(prepared.package, text, evaluation, pdf_path)
    return ContentsExperimentResult(
        "completed" if not error else "failed",
        page_dir,
        True,
        pdf_path,
    )


def evaluate_contents_response(
    package: ContentsPackage,
    response_text: str,
    finish_reason: str | None = None,
    error: str | None = None,
    glossary: ContentsGlossary | None = None,
) -> dict[str, Any]:
    """Check structure in the raw response. This does not call a model.

    ``programmatic_checks_passed`` means the reply kept the source lines,
    their order, and the destination strings. Western digits and English
    ordinals in the english line are not structural errors. The check
    does not approve the English. ``status`` stays ``review_required``.
    """
    parsed = _parse_response(response_text)
    approved_glossary = contents_glossary(glossary)
    expected_numbers = [entry.number_text.strip() for entry in package.entries]
    parsed_entries = parsed["entries"]
    parsed_numbers = [item["number"] for item in parsed_entries]
    unresolved_texts = [line.text.strip() for line in package.unresolved_lines]
    unresolved_present = {
        text: text in response_text for text in unresolved_texts
    }
    promoted = [
        item["title"].strip()
        for item in parsed_entries
        if item["title"].strip() in unresolved_texts
    ]
    unresolved_folios = [
        text for text in unresolved_texts if text.startswith("[") and text.endswith("]")
    ]
    folio_as_destination = [number for number in parsed_numbers if number in unresolved_folios]
    unknown_numbers = [number for number in parsed_numbers if number not in expected_numbers]
    expected_counts: dict[str, int] = {}
    parsed_counts: dict[str, int] = {}
    for number in expected_numbers:
        expected_counts[number] = expected_counts.get(number, 0) + 1
    for number in parsed_numbers:
        parsed_counts[number] = parsed_counts.get(number, 0) + 1
    duplicate_numbers = sorted(
        number
        for number, count in parsed_counts.items()
        if number in expected_counts and count > expected_counts[number]
    )
    missing_numbers = _missing_destination_numbers(expected_numbers, parsed_counts)
    mismatches = _destination_mismatches(expected_numbers, parsed_numbers)
    source_field_mismatches = _source_field_mismatches(package, parsed)
    invented_entries = _invented_entries(package, parsed)
    numbers_match = parsed["followed_format"] and parsed_numbers == expected_numbers and not mismatches
    accounted = len(package.source_line_ids) == len(package.entries) * 2 + len(package.unresolved_lines)
    terms = _review_terms(package)
    copied_thai = _english_lines_that_copy_thai(package, parsed_entries)
    untranslated_thai = _untranslated_thai_fragments(parsed)
    retained_digits = _retained_thai_digits(parsed)
    converted_digits, omitted_digits = _thai_digit_problems(package, parsed)
    gloss_warnings = _inconsistent_gloss_warnings(package, parsed_entries, approved_glossary)
    unverified = _semantically_unverified(package, parsed, approved_glossary)
    provenance = _glossary_provenance(package, response_text, approved_glossary)
    checks_passed = bool(
        numbers_match
        and not folio_as_destination
        and not promoted
        and not unknown_numbers
        and not missing_numbers
        and not mismatches
        and not duplicate_numbers
        and not source_field_mismatches
        and not invented_entries
        and all(unresolved_present.values())
        and accounted
        and not copied_thai
        and not untranslated_thai
        and not omitted_digits
        and not error
    )
    return {
        "status": "review_required",
        "certifies_semantic_accuracy": False,
        "package_status": package.status,
        "finish_reason": finish_reason,
        "error": error,
        "followed_requested_format": parsed["followed_format"],
        "structured_output_requested": False,
        "response_repaired": False,
        "confirmed_entry_count": len(package.entries),
        "parsed_entry_count": len(parsed_entries),
        "unresolved_line_count": len(package.unresolved_lines),
        "destination_numbers_match": numbers_match,
        "expected_destination_numbers": expected_numbers,
        "parsed_destination_numbers": parsed_numbers,
        "unknown_destination_numbers": unknown_numbers,
        "missing_destination_numbers": missing_numbers,
        "destination_number_mismatches": mismatches,
        "source_field_mismatches": source_field_mismatches,
        "invented_entries": invented_entries,
        "duplicate_destination_numbers": duplicate_numbers,
        "folio_used_as_destination": folio_as_destination,
        "unresolved_headings_promoted_to_entries": promoted,
        "unresolved_source_text_present": unresolved_present,
        "all_unresolved_source_text_present": all(unresolved_present.values()),
        "source_lines_accounted_in_package": accounted,
        "english_lines_that_copy_the_thai": copied_thai,
        "untranslated_thai": untranslated_thai,
        "thai_digits_retained": retained_digits,
        "english_numerals": converted_digits,
        "thai_digits_omitted": omitted_digits,
        "inconsistent_gloss_warnings": gloss_warnings,
        "semantically_unverified_entries": unverified,
        "glossary_term_provenance": provenance,
        "programmatic_checks_passed": checks_passed,
        "translation_quality": {
            "judgment": "human_review_required",
            "certifies_semantic_accuracy": False,
            "note": (
                "Structural checks do not show that the English says what the Thai says. "
                "Buddhist terms in the source need a human reader."
            ),
            "terms_requiring_human_review": terms,
            "entries_whose_parsed_title_is_still_thai": copied_thai,
            "inconsistent_gloss_warnings": gloss_warnings,
            "semantically_unverified_entries": unverified,
            "glossary_term_provenance": provenance,
        },
    }


def render_contents_experiment_pdf(
    package: ContentsPackage,
    response_text: str,
    evaluation: Mapping[str, Any],
    path: Path,
) -> None:
    """Draw Thai entries beside the raw response's English, without a new API call.

    A destination that does not match the source is labeled as an error.
    Rendering this PDF does not certify the English.
    """
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    parsed = _parse_response(response_text)
    font = font_path_for("\n".join(entry.title_text for entry in package.entries))
    doc = pymupdf.open()
    cursor = _PageCursor(doc, font)
    cursor.paragraph(
        "EXPERIMENTAL TRANSLATION — human review required\n"
        "This PDF does not certify that the English is semantically accurate.\n"
        "Destination numbers are the original contents numbers, not a printed folio.",
        bold=True,
    )
    for block in _structural_blocks(evaluation):
        cursor.paragraph(block)
    cursor.paragraph("Confirmed contents entries")
    for index, entry in enumerate(package.entries, start=1):
        cursor.paragraph(_entry_review_text(index, entry, parsed, evaluation))
    cursor.paragraph(
        "Unresolved lines\n"
        "These lines have no confirmed destination number. None was guessed."
    )
    for line in package.unresolved_lines:
        cursor.paragraph(_unresolved_review_text(line, parsed))
    if not evaluation.get("followed_requested_format"):
        cursor.paragraph(
            "Unparsed model response\n"
            "The response did not follow the requested entry format, so English lines "
            "were not paired with Thai entries.\n\n"
            + response_text
        )
    if doc.page_count < 1:
        doc.close()
        raise RuntimeError("The experimental PDF has no pages.")
    doc.subset_fonts()
    doc.save(path, garbage=4, deflate=True)
    doc.close()
    saved = pymupdf.open(path)
    try:
        if saved.page_count < 1:
            raise RuntimeError("The saved experimental PDF has no pages.")
        extracted = "".join(page.get_text() for page in saved)
    finally:
        saved.close()
    if "EXPERIMENTAL TRANSLATION" not in extracted:
        raise RuntimeError("The experimental PDF is missing its review label.")
    for entry in package.entries:
        if entry.title_text.strip() not in extracted:
            raise RuntimeError("The experimental PDF dropped a Thai title.")
        if entry.number_text.strip() not in extracted:
            raise RuntimeError("The experimental PDF dropped a destination number.")
    for line in package.unresolved_lines:
        if line.text.strip() not in extracted:
            raise RuntimeError("The experimental PDF dropped an unresolved line.")


class _PageCursor:
    def __init__(self, doc: pymupdf.Document, font: Path) -> None:
        self.doc = doc
        self.font = font
        self.page = doc.new_page(width=595, height=842)
        self.page.insert_font(fontname="body", fontfile=str(font))
        self.y = 48

    def paragraph(self, text: str, bold: bool = False) -> None:
        size = 11 if bold else 10
        if self.y > 760:
            self._new_page()
        spare = self._place(text, size)
        if spare >= 0:
            return
        if self.y == 48:
            raise RuntimeError("A PDF block does not fit on an empty page.")
        self._new_page()
        if self._place(text, size) < 0:
            raise RuntimeError("A PDF block does not fit on an empty page.")

    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=595, height=842)
        self.page.insert_font(fontname="body", fontfile=str(self.font))
        self.y = 48

    def _place(self, text: str, size: float) -> float:
        rect = pymupdf.Rect(48, self.y, 547, 800)
        spare = self.page.insert_textbox(rect, text, fontname="body", fontsize=size)
        if spare >= 0:
            self.y += max((800 - self.y) - spare, size + 8) + 8
        return spare


def _build_page_67() -> tuple[StrategyReview, ContentsPackage, ContentsPrompt]:
    return _build_contents_page(PAGE)


def _build_contents_page(pdf_page: int) -> tuple[StrategyReview, ContentsPackage, ContentsPrompt]:
    sources = load_context_sources()
    layout = build_page_layout(pdf_page)
    relationships = analyze_page_relationships(layout)
    classification = sources.classification_by_page[pdf_page]
    text = sources.extracted_by_page[pdf_page]
    review = select_page_strategy(pdf_page, text, None, classification, relationships)
    if not isinstance(review, StrategyReview):
        raise RuntimeError(f"PDF page {pdf_page} returned a sutta package. Gemini was not called.")
    package = build_contents_package(review)
    return review, package, build_contents_prompt(package)


def _missing_destination_numbers(expected: list[str], parsed_counts: Mapping[str, int]) -> list[str]:
    """Expected numbers that the reply does not repeat often enough."""
    remaining = dict(parsed_counts)
    missing: list[str] = []
    for number in expected:
        left = remaining.get(number, 0)
        if left:
            remaining[number] = left - 1
        else:
            missing.append(number)
    return missing


def _destination_mismatches(expected: list[str], parsed: list[str]) -> list[dict[str, Any]]:
    """Positional differences. A longer or shorter string is not a match."""
    mismatches: list[dict[str, Any]] = []
    for index, (wanted, got) in enumerate(zip(expected, parsed), start=1):
        if wanted != got:
            mismatches.append({"index": index, "expected": wanted, "parsed": got})
    if len(parsed) > len(expected):
        for index, got in enumerate(parsed[len(expected) :], start=len(expected) + 1):
            mismatches.append({"index": index, "expected": "", "parsed": got})
    elif len(expected) > len(parsed):
        for index, wanted in enumerate(expected[len(parsed) :], start=len(parsed) + 1):
            mismatches.append({"index": index, "expected": wanted, "parsed": ""})
    return mismatches


def _source_field_mismatches(package: ContentsPackage, parsed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Thai fields that do not repeat the source title at the same position.

    A well-formed reply with a replaced, missing, or reordered title fails here.
    An unparsed reply is reported through the format flag instead.
    """
    if not parsed["followed_format"]:
        return []
    rows = list(parsed["entries"])
    mismatches: list[dict[str, Any]] = []
    for index, entry in enumerate(package.entries):
        got = rows[index].get("thai", "").strip() if index < len(rows) else ""
        expected = entry.title_text.strip()
        if got != expected:
            mismatches.append({"index": index + 1, "expected": expected, "parsed": got})
    return mismatches


def _invented_entries(package: ContentsPackage, parsed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows that are not source lines, or rows past the end of the source."""
    if not parsed["followed_format"]:
        return []
    known = {entry.title_text.strip() for entry in package.entries}
    known.update(line.text.strip() for line in package.unresolved_lines)
    invented: list[dict[str, Any]] = []
    for index, item in enumerate(parsed["entries"]):
        thai = item.get("thai", "").strip()
        beyond_source = index >= len(package.entries)
        if beyond_source or (thai and thai not in known):
            invented.append(
                {
                    "index": index + 1,
                    "thai": thai,
                    "number": item.get("number", ""),
                }
            )
    return invented


def _semantically_unverified(
    package: ContentsPackage,
    parsed: Mapping[str, Any],
    glossary: ContentsGlossary = (),
) -> list[dict[str, str]]:
    """Gloss lines and listed technical terms have no trusted sentence reference.

    A line whose whole Thai text is a glossary entry, and whose English matches
    that entry, is not listed. The returned English is quoted for review.
    This does not supply a replacement.
    """
    rows = list(parsed["entries"])
    notes: list[dict[str, str]] = []
    for index, entry in enumerate(package.entries):
        thai = entry.title_text.strip()
        english = ""
        if index < len(rows) and rows[index].get("thai", "").strip() == thai:
            english = rows[index].get("english", "").strip()
        else:
            for item in rows:
                if item.get("thai", "").strip() == thai:
                    english = item.get("english", "").strip()
                    break
        if _full_line_glossary(thai, english, glossary):
            continue
        if "=" not in thai and not any(term in thai for term in _REVIEW_TERMS):
            continue
        notes.append(
            {
                "thai": thai,
                "english": english,
                "reason": "No trusted reference certifies this English.",
            }
        )
    for line in package.unresolved_lines:
        thai = line.text.strip()
        english = ""
        for item in parsed.get("unresolved") or []:
            if item.get("thai", "").strip() == thai:
                english = item.get("english", "").strip()
                break
        if _full_line_glossary(thai, english, glossary):
            continue
        if "=" not in thai and not any(term in thai for term in _REVIEW_TERMS):
            continue
        notes.append(
            {
                "thai": thai,
                "english": english,
                "reason": "No trusted reference certifies this English.",
            }
        )
    return notes


def _glossary_provenance(
    package: ContentsPackage,
    response_text: str,
    glossary: ContentsGlossary,
) -> list[dict[str, Any]]:
    """Approved glossary words that occur in the source. They do not certify a sentence."""
    blob = "\n".join(entry.title_text for entry in package.entries)
    blob += "\n" + "\n".join(line.text for line in package.unresolved_lines)
    lowered = response_text.lower()
    found: list[dict[str, Any]] = []
    for thai, english in glossary:
        if thai not in blob:
            continue
        found.append(
            {
                "thai": thai,
                "approved_english": english,
                "provenance": "contents_glossary",
                "approved_english_in_response": english.lower() in lowered,
                "certifies_sentence_meaning": False,
            }
        )
    return found


_NOT_ALIGNED = "Not aligned. The model response did not follow the requested entry format."


def _entry_review_text(
    index: int,
    entry: Any,
    parsed: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> str:
    expected_number = entry.number_text.strip()
    thai = entry.title_text.strip()
    rows = list(parsed["entries"])
    if not parsed["followed_format"] or index - 1 >= len(rows):
        english = _NOT_ALIGNED
        parsed_number = ""
        parsed_thai = ""
    else:
        item = rows[index - 1]
        english = item.get("english") or item.get("title") or ""
        parsed_number = item.get("number", "").strip()
        parsed_thai = item.get("thai", "").strip()
    lines = [f"{index}. Thai: {thai}", f"English: {english}"]
    if parsed["followed_format"] and parsed_thai != thai:
        lines.append("Source field error: the model thai field does not match this source line.")
        lines.append(f"Model thai field: {parsed_thai or '(missing)'}")
    if not parsed["followed_format"] or index - 1 >= len(rows):
        lines.append(f"Expected destination page number: {expected_number}")
        return "\n".join(lines)
    if parsed_number == expected_number and parsed_thai == thai:
        lines.append(f"Destination page number: {expected_number}")
        lines.append("Alignment: the destination matches this source entry. The English is not certified.")
        return "\n".join(lines)
    lines.append(f"Expected destination page number: {expected_number}")
    lines.append(f"Model destination page number: {parsed_number or '(missing)'}")
    lines.append("Destination error: the model destination does not match the source.")
    return "\n".join(lines)


def _unresolved_review_text(line: Any, parsed: Mapping[str, Any]) -> str:
    thai = line.text.strip()
    english = ""
    for item in parsed.get("unresolved", []):
        if item.get("thai", "").strip() == thai:
            english = item.get("english", "").strip()
            break
    if not english:
        english = "(no English line parsed)"
    return f"Thai: {thai}\nEnglish: {english}\nNo destination number."


def _structural_blocks(evaluation: Mapping[str, Any]) -> list[str]:
    """Short review blocks. One block is one PDF paragraph."""
    blocks = [
        "Semantic status: review_required. This PDF does not certify that the English is semantically accurate.",
    ]
    if evaluation.get("programmatic_checks_passed"):
        blocks.append("Structural validation: no structural error was detected. That is not semantic approval.")
    else:
        blocks.append("Structural validation: failed.")
        for item in evaluation.get("destination_number_mismatches") or []:
            expected = item.get("expected") or "(missing)"
            parsed = item.get("parsed") or "(missing)"
            blocks.append(
                f"Entry {item.get('index')}: expected destination {expected}, model returned {parsed}."
            )
        for item in evaluation.get("source_field_mismatches") or []:
            blocks.append(f"Entry {item.get('index')}: the thai field does not match the source.")
        for item in evaluation.get("thai_digits_omitted") or []:
            blocks.append(
                f"Thai digits {item.get('thai_digits')} are missing from the English line."
            )
        for copied in evaluation.get("english_lines_that_copy_the_thai") or []:
            blocks.append(f"English line copies the Thai source: {copied}")
        for item in evaluation.get("invented_entries") or []:
            blocks.append(f"Invented entry {item.get('index')}: {item.get('thai')}.")
        promoted = evaluation.get("unresolved_headings_promoted_to_entries") or []
        if promoted:
            blocks.append("Unresolved headings promoted to entries: " + ", ".join(promoted))
        folios = evaluation.get("folio_used_as_destination") or []
        if folios:
            blocks.append("An unresolved bracketed folio was used as a destination: " + ", ".join(folios))
        if not evaluation.get("followed_requested_format", True):
            blocks.append("The response did not follow the requested entry format.")
    warnings = evaluation.get("inconsistent_gloss_warnings") or []
    if warnings:
        blocks.append("Terminology warnings: similar Thai glosses received inconsistent English.")
        for warning in warnings:
            thai_lines = " | ".join(warning.get("thai_lines") or [])
            english_lines = " | ".join(warning.get("english_lines") or [])
            blocks.append(f"Thai: {thai_lines}\nEnglish: {english_lines}")
    else:
        blocks.append("Terminology warnings: none.")
    provenance = evaluation.get("glossary_term_provenance") or []
    if provenance:
        rendered = []
        for item in provenance:
            presence = "present in the response" if item["approved_english_in_response"] else "absent from the response"
            rendered.append(
                f"{item['thai']} = {item['approved_english']} "
                f"(contents glossary; {presence}; does not certify the sentence)"
            )
        blocks.append("Glossary provenance:\n" + "\n".join(rendered))
    unverified = evaluation.get("semantically_unverified_entries") or []
    if unverified:
        blocks.append("Semantically unverified lines. No trusted reference certifies this English.")
        for item in unverified:
            text = f"Thai: {item.get('thai', '')}"
            if item.get("english"):
                text += f"\nEnglish: {item['english']}"
            blocks.append(text)
    return blocks


def _parse_response(response_text: str) -> dict[str, Any]:
    if ENTRIES_HEADING not in response_text or UNRESOLVED_HEADING not in response_text:
        return {"followed_format": False, "entries": [], "unresolved": []}
    entries_at = response_text.rfind(ENTRIES_HEADING)
    entries_text, _, unresolved_text = response_text[entries_at:].partition(UNRESOLVED_HEADING)
    entries = _parse_labeled_lines(entries_text, require_destination=True)
    unresolved = _parse_labeled_lines(unresolved_text, require_destination=False)
    followed = bool(entries) or "(no confirmed contents entries)" in entries_text
    return {"followed_format": followed, "entries": entries, "unresolved": unresolved}


def _parse_labeled_lines(text: str, *, require_destination: bool) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    thai: str | None = None
    english: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("thai:"):
            thai = line[len("thai:") :].strip()
            english = None
        elif line.startswith("english:"):
            english = line[len("english:") :].strip()
            if not require_destination and thai is not None:
                rows.append({"thai": thai, "english": english})
                thai = None
                english = None
        elif line.startswith("destination page number:") and english is not None and require_destination:
            rows.append(
                {
                    "thai": thai or "",
                    "english": english,
                    "title": english,
                    "number": line[len("destination page number:") :].strip(),
                }
            )
            thai = None
            english = None
    return rows


def _english_lines_that_copy_thai(
    package: ContentsPackage,
    entries: list[dict[str, str]],
) -> list[str]:
    """English fields that repeat the Thai source. A transliteration is not a copy."""
    if len(entries) != len(package.entries):
        return []
    copied: list[str] = []
    for item, entry in zip(entries, package.entries):
        english = item.get("english", "").strip()
        if english and english == entry.title_text.strip():
            copied.append(english)
    return copied


def _untranslated_thai_fragments(parsed: Mapping[str, Any]) -> list[str]:
    """English fields that still contain a Thai letter.

    A destination number is a separate field and is not scanned.
    A Thai digit is reported by ``_retained_thai_digits`` and does not,
    by itself, overturn a contents reply whose titles and destinations match.
    """
    return _english_matching(parsed, lines_with_thai_letters)


def _retained_thai_digits(parsed: Mapping[str, Any]) -> list[str]:
    """English fields that still contain a Thai digit. Destinations are not scanned."""
    return _english_matching(parsed, lines_with_thai_digits)


def _english_matching(parsed: Mapping[str, Any], detector) -> list[str]:
    found: list[str] = []
    rows = list(parsed.get("entries") or []) + list(parsed.get("unresolved") or [])
    for item in rows:
        english = str(item.get("english", "")).strip()
        if english and detector(english):
            found.append(english)
    return found


_THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"
_WESTERN_DIGITS = "0123456789"
_DIGIT_MAP = str.maketrans(_THAI_DIGITS, _WESTERN_DIGITS)
_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_ORDINALS = ("zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
_TEENS = (
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _thai_digit_problems(
    package: ContentsPackage,
    parsed: Mapping[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """English numerals are recorded. A missing number is an omission.

    A Western digit, an English number word, or an English ordinal is an
    English numeral. It is not a structural error. A Thai digit run that
    appears in none of those forms is omitted.
    """
    sources = [entry.title_text for entry in package.entries]
    sources.extend(line.text for line in package.unresolved_lines)
    parsed_rows = list(parsed["entries"]) + list(parsed.get("unresolved", ()))
    converted: list[dict[str, str]] = []
    omitted: list[dict[str, str]] = []
    for source, english in _match_english(sources, parsed_rows):
        for run in re.findall(f"[{_THAI_DIGITS}]+", source):
            rendered = _converted_number(run, english)
            if rendered is not None:
                converted.append(
                    {
                        "source_text": source.strip(),
                        "english": english.strip(),
                        "thai_digits": run,
                        "rendered_as": rendered,
                    }
                )
            elif not _thai_digit_run_present(run, english):
                omitted.append(
                    {
                        "source_text": source.strip(),
                        "english": english.strip(),
                        "thai_digits": run,
                    }
                )
    return converted, omitted


def _thai_digit_run_present(run: str, english: str) -> bool:
    pattern = rf"(?<![{_THAI_DIGITS}]){re.escape(run)}(?![{_THAI_DIGITS}])"
    return re.search(pattern, english) is not None


def _match_english(sources: list[str], parsed_rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Pair each source line with the English in the same position when the counts agree.

    A replaced Thai field would otherwise hide a converted digit. When the
    counts differ, pair a row only with the source text it still quotes.
    """
    if len(sources) == len(parsed_rows):
        return [(source, item.get("english", "")) for source, item in zip(sources, parsed_rows)]
    remaining = list(parsed_rows)
    matched: list[tuple[str, str]] = []
    for source in sources:
        for index, item in enumerate(remaining):
            if item.get("thai", "").strip() != source.strip():
                continue
            matched.append((source, item.get("english", "")))
            remaining.pop(index)
            break
    return matched


def _converted_number(thai_digits: str, english: str) -> str | None:
    western = thai_digits.translate(_DIGIT_MAP)
    for phrase in _number_phrases(western):
        if _contains_phrase(english, phrase, digits=phrase.isdigit()):
            return phrase
    return None


def _number_phrases(western: str) -> list[str]:
    phrases = [western]
    if not western.isdigit():
        return phrases
    value = int(western)
    if len(western) == 1:
        phrases.extend((_ONES[value], _ORDINALS[value]))
        return phrases
    if len(western) != 2 or western.startswith("0"):
        return phrases
    if value < 20:
        phrases.append(_TEENS[value - 10])
        return phrases
    tens, ones = divmod(value, 10)
    if ones == 0:
        phrases.append(_TENS[tens])
        return phrases
    phrases.append(f"{_TENS[tens]}-{_ONES[ones]}")
    phrases.append(f"{_TENS[tens]} {_ONES[ones]}")
    return phrases


def _contains_phrase(text: str, phrase: str, *, digits: bool) -> bool:
    if digits:
        pattern = rf"(?<!\d){re.escape(phrase)}(?!\d)"
    else:
        pattern = rf"(?<![A-Za-z]){re.escape(phrase)}(?:fold)?(?![A-Za-z])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _inconsistent_gloss_warnings(
    package: ContentsPackage,
    entries: list[dict[str, str]],
    glossary: ContentsGlossary,
) -> list[dict[str, list[str]]]:
    """Flag similar glosses whose English differs.

    Spacing or punctuation does not make two Thai lines the same translation.
    A warning is withheld only when each full line has its own glossary entry
    and the English matches that entry.
    """
    english_by_source = _match_english(
        [entry.title_text for entry in package.entries],
        entries,
    )
    groups: dict[str, list[tuple[str, str]]] = {}
    for thai, english in english_by_source:
        groups.setdefault(_gloss_key(thai), []).append((thai.strip(), english.strip()))
    warnings: list[dict[str, list[str]]] = []
    for items in groups.values():
        if len(items) < 2:
            continue
        if all(_full_line_glossary(thai, english, glossary) for thai, english in items):
            continue
        english_keys = {_gloss_key(english) for _, english in items}
        if len(english_keys) < 2:
            continue
        warnings.append(
            {
                "thai_lines": [thai for thai, _english in items],
                "english_lines": [english for _thai, english in items],
            }
        )
    return warnings


def _full_line_glossary(thai: str, english: str, glossary: ContentsGlossary) -> bool:
    """True when the whole source line is a glossary entry and the English matches it."""
    for term, rendering in glossary:
        if term.strip() == thai.strip() and _gloss_key(rendering) == _gloss_key(english):
            return True
    return False


def _gloss_key(text: str) -> str:
    _name, separator, gloss = text.partition("=")
    chosen = gloss if separator else text
    return "".join(chosen.split())


def _review_terms(package: ContentsPackage) -> list[str]:
    found: list[str] = []
    blob = "\n".join(entry.title_text for entry in package.entries)
    blob += "\n" + "\n".join(line.text for line in package.unresolved_lines)
    for term in _REVIEW_TERMS:
        if term in blob and term not in found:
            found.append(term)
    return found


def _failed_evaluation(package: ContentsPackage, message: str) -> dict[str, Any]:
    report = evaluate_contents_response(package, "", None, message)
    report["programmatic_checks_passed"] = False
    return report


def _cost_from_usage(usage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(usage, Mapping):
        return None
    prompt = usage.get("promptTokenCount")
    output = usage.get("candidatesTokenCount")
    thoughts = usage.get("thoughtsTokenCount") or 0
    if not isinstance(prompt, int) or not isinstance(output, int) or not isinstance(thoughts, int):
        return None
    input_usd = prompt * INPUT_USD_PER_MILLION / 1_000_000
    output_usd = (output + thoughts) * OUTPUT_USD_PER_MILLION / 1_000_000
    return {
        "reliable_invoice": False,
        "basis": "Project standard rates applied to token counts returned by the API.",
        "prompt_token_count": prompt,
        "candidates_token_count": output,
        "thoughts_token_count": thoughts,
        "input_usd": round(input_usd, 6),
        "output_usd": round(output_usd, 6),
        "total_usd": round(input_usd + output_usd, 6),
    }


def _metadata(
    *,
    status: str,
    called_model: bool,
    estimate: Mapping[str, Any],
    request_body: Mapping[str, Any],
    usage: Mapping[str, Any] | None,
    cost: dict[str, Any] | None,
    error: str | None,
    finish_reason: str | None = None,
    evaluation: Mapping[str, Any] | None = None,
    pdf_page: int = PAGE,
) -> dict[str, Any]:
    generation = request_body.get("generationConfig")
    return {
        "pdf_page": pdf_page,
        "source_pdf": str(DEFAULT_PDF_PATH),
        "model": MODEL_ID,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "generation_settings": generation,
        "api_called": called_model,
        "status": status,
        "finish_reason": finish_reason,
        "error": error,
        "usage": None if usage is None else dict(usage),
        "estimated_cost": dict(estimate),
        "actual_cost": cost,
        "evaluation_status": None if evaluation is None else evaluation.get("status"),
        "certifies_semantic_accuracy": False,
    }


def _read_response(
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, Any] | None, str | None, str | None]:
    usage = payload.get("usageMetadata")
    usage_record = dict(usage) if isinstance(usage, Mapping) else None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return "", usage_record, None, "The response has no candidates."
    candidate = candidates[0]
    if not isinstance(candidate, Mapping):
        return "", usage_record, None, "The first candidate is not an object."
    finish = candidate.get("finishReason")
    finish_reason = finish if isinstance(finish, str) else None
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, Mapping) else None
    if not isinstance(parts, list):
        return "", usage_record, finish_reason, "The candidate has no content parts."
    texts = [
        part.get("text")
        for part in parts
        if isinstance(part, Mapping) and part.get("thought") is not True and isinstance(part.get("text"), str)
    ]
    return "".join(texts), usage_record, finish_reason, None


def _key_configured() -> bool:
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return True
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return False
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        if name.strip() == "GEMINI_API_KEY" and value.strip().strip('"').strip("'"):
            return True
    return False


def _redact(text: str) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return text.replace(key, "[redacted]")
    return text


def _require_fresh_directory(page_dir: Path) -> None:
    if page_dir.exists() and any(page_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {page_dir}")
    resolved = page_dir.resolve()
    for protected in PROTECTED_PATHS:
        if resolved == protected.resolve():
            raise ValueError(f"Refusing to write {protected}")


def _write_text(path: Path, text: str) -> None:
    _write_exclusive(path, _redact(text) + ("\n" if text else ""))


def _write_new(path: Path, payload: Any) -> None:
    _write_exclusive(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _replace_metadata(page_dir: Path, payload: dict[str, Any]) -> None:
    path = page_dir / "experiment_metadata.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_exclusive(path: Path, text: str) -> None:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite {path}") from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)

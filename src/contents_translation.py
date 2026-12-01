"""English for one confirmed table-of-contents page.

Each title is an approved rendering of that whole line. A Thai digit
inside a title stays in that English line. It is not rewritten as a
Western digit or as an ordinal such as first. A destination number is
copied. A page is complete only when every line has a rendering, the
title digits are still the printed digits, and the structural checks
pass. This module does not call a model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from classified_pdf import render_classified_page
from contents_gemini_experiment import evaluate_contents_response
from contents_glossary import DEFAULT_CONTENTS_GLOSSARY, ContentsGlossary, contents_glossary
from contents_package import ContentsPackage, build_contents_package
from contents_prompt import ENTRIES_HEADING, UNRESOLVED_HEADING
from page_context import load_context_sources
from page_layout import build_page_layout
from page_relationships import CONTENTS, analyze_page_relationships
from page_strategy import select_page_strategy


_THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"
_DIGIT_RUN = re.compile(f"[{_THAI_DIGITS}]+")

# The whole printed line, then its English. Title digits are the printed digits.
CONTENTS_LINES: tuple[tuple[str, str], ...] = (
    ("สารบัญ", "Table of Contents"),
    ("๑. พรหมชาลสูตร", "๑. the Brahmajāla Sutta"),
    ("คำปรารภ", "Preface"),
    ("บทนำ", "Introduction"),
    ("อักษรย่อชื่อคัมภีร์", "Abbreviations of scripture names"),
    (
        "เรื่องสุปปิยปริพาชกกับพรหมทัตมาณพ",
        "The story of the wanderer Suppiya and the student Brahmadatta",
    ),
    (
        "วิธีปฏิบัติเมื่อมีคนติเตียนหรือยกย่องพระรัตนตรัย",
        "How to conduct oneself when someone criticizes or praises the Triple Gem",
    ),
    ("จูฬศีล", "the shorter section on virtue"),
    ("มัชฌิมศีล", "the intermediate section on virtue"),
    ("มหาศีล", "the longer section on virtue"),
    ("ทิฏฐิ ๖๒", "the ๖๒ views"),
    ("ปุพพันตกัปปิกวาทะ ๑๘", "the ๑๘ theories concerning the past"),
    ("สัสสตวาทะ ๔", "the ๔ eternalist theories"),
    ("มูลเหตุที่ ๑", "ground ๑"),
    ("มูลเหตุที่ ๒", "ground ๒"),
    ("มูลเหตุที่ ๓", "ground ๓"),
    ("มูลเหตุที่ ๔", "ground ๔"),
    ("สรุปสัสสตวาทะ", "summary of the eternalist theories"),
    ("เอกัจจสัสสตวาทะ ๔", "the ๔ partial-eternalist theories"),
    ("สรุปเอกัจจสัสสตวาทะ", "summary of the partial-eternalist theories"),
)


@dataclass(frozen=True)
class ContentsTranslation:
    """One contents page after the local English pass.

    ``complete_english_page`` is true only when every line has an approved
    rendering, title digits were not rewritten, and the structural checks
    passed. ``certifies_semantic_accuracy`` stays false.
    """

    pdf_page: int | None
    reply: str
    page_text: str
    uncovered: tuple[str, ...]
    rewritten_digits: tuple[dict[str, str], ...]
    report: dict[str, Any]
    complete_english_page: bool
    render_status: str | None = None
    translation_complete: bool = False
    certifies_semantic_accuracy: bool = False

    def __post_init__(self) -> None:
        if self.certifies_semantic_accuracy:
            raise ValueError("A contents translation does not certify semantic accuracy")
        if self.complete_english_page and (self.uncovered or self.rewritten_digits):
            raise ValueError("A complete contents page keeps every title and its digits")
        if self.translation_complete and not self.complete_english_page:
            raise ValueError("Only a complete English page is marked translation_complete")


def translate_contents_page(
    pdf_page: int,
    destination: Path | None = None,
    lines: ContentsGlossary | None = None,
) -> ContentsTranslation:
    """Translate one confirmed contents page and check the reply.

    ``destination`` is written only when the page is complete. No model is called.
    """
    sources = load_context_sources()
    layout = build_page_layout(pdf_page)
    relationships = analyze_page_relationships(layout)
    classification = sources.classification_by_page.get(pdf_page)
    review = select_page_strategy(
        pdf_page,
        sources.extracted_by_page.get(pdf_page),
        None,
        classification,
        relationships,
    )
    if not hasattr(review, "strategy") or review.strategy != CONTENTS or not review.confirmed:
        return _refused(pdf_page, "This page is not a confirmed contents page.")
    package = build_contents_package(review)
    result = translate_contents_package(package, pdf_page=pdf_page, lines=lines)
    if destination is None or not result.complete_english_page:
        return result
    category = None if classification is None else classification.get("category")
    rendered = render_classified_page(
        pdf_page=pdf_page,
        category=category if isinstance(category, str) else None,
        strategy=review.strategy,
        confirmed=review.confirmed,
        english=result.page_text,
        destination=Path(destination),
    )
    return ContentsTranslation(
        pdf_page=pdf_page,
        reply=result.reply,
        page_text=result.page_text,
        uncovered=result.uncovered,
        rewritten_digits=result.rewritten_digits,
        report=result.report,
        complete_english_page=result.complete_english_page and rendered.translation_complete,
        render_status=rendered.status,
        translation_complete=rendered.translation_complete,
    )


def translate_contents_package(
    package: ContentsPackage,
    pdf_page: int | None = None,
    lines: ContentsGlossary | None = None,
) -> ContentsTranslation:
    """Build and check the English reply for one confirmed contents package."""
    if not isinstance(package, ContentsPackage):
        raise TypeError("A contents translation starts from a contents package")
    approved = contents_glossary(lines if lines is not None else CONTENTS_LINES)
    reply, page_text, uncovered, rewritten = _reply(package, approved)
    glossary = _evaluation_glossary(approved)
    report = evaluate_contents_response(package, reply, glossary=glossary)
    complete = _complete(report, uncovered, rewritten)
    return ContentsTranslation(
        pdf_page=pdf_page,
        reply=reply,
        page_text=page_text,
        uncovered=uncovered,
        rewritten_digits=rewritten,
        report=report,
        complete_english_page=complete,
    )


def title_digits_rewritten(source: str, english: str) -> tuple[str, ...]:
    """Thai digit runs from a title that the English line no longer contains."""
    return tuple(run for run in _DIGIT_RUN.findall(source) if run not in english)


def _reply(
    package: ContentsPackage,
    lines: ContentsGlossary,
) -> tuple[str, str, tuple[str, ...], tuple[dict[str, str], ...]]:
    renderings = {thai.strip(): english for thai, english in lines}
    uncovered: list[str] = []
    rewritten: list[dict[str, str]] = []
    reply = [ENTRIES_HEADING]
    page = []
    if not package.entries:
        reply.append("(no confirmed contents entries)")
    for entry in package.entries:
        thai = entry.title_text.strip()
        english = renderings.get(thai)
        reply.append(f"thai: {thai}")
        if english is None:
            uncovered.append(thai)
            reply.append("english:")
            page.append(thai)
        else:
            reply.append(f"english: {english}")
            page.append(f"{english}    {entry.number_text.strip()}")
            for run in title_digits_rewritten(thai, english):
                rewritten.append({"thai": thai, "english": english, "thai_digits": run})
        reply.append(f"destination page number: {entry.number_text.strip()}")
    reply.append(UNRESOLVED_HEADING)
    if not package.unresolved_lines:
        reply.append("(no unresolved lines)")
    for line in package.unresolved_lines:
        thai = line.text.strip()
        english = renderings.get(thai)
        reply.append(f"thai: {thai}")
        if english is None:
            uncovered.append(thai)
            reply.append("english:")
            page.append(thai)
        else:
            reply.append(f"english: {english}")
            page.append(english)
            for run in title_digits_rewritten(thai, english):
                rewritten.append({"thai": thai, "english": english, "thai_digits": run})
    return "\n".join(reply), "\n".join(page), tuple(dict.fromkeys(uncovered)), tuple(rewritten)


def _evaluation_glossary(lines: ContentsGlossary) -> ContentsGlossary:
    """Approved contents words plus the whole-line renderings used for this page."""
    combined = list(DEFAULT_CONTENTS_GLOSSARY)
    known = {thai for thai, _english in combined}
    for thai, english in lines:
        if thai not in known:
            combined.append((thai, english))
    return contents_glossary(tuple(combined))


def _complete(
    report: dict[str, Any],
    uncovered: tuple[str, ...],
    rewritten: tuple[dict[str, str], ...],
) -> bool:
    return bool(
        not uncovered
        and not rewritten
        and report.get("programmatic_checks_passed")
        and report.get("destination_numbers_match")
        and not report.get("thai_digits_omitted")
        and not report.get("semantically_unverified_entries")
        and not report.get("inconsistent_gloss_warnings")
        and not report.get("untranslated_thai")
        and report.get("certifies_semantic_accuracy") is False
    )


def _refused(pdf_page: int | None, reason: str) -> ContentsTranslation:
    return ContentsTranslation(
        pdf_page=pdf_page,
        reply="",
        page_text="",
        uncovered=(reason,),
        rewritten_digits=(),
        report={},
        complete_english_page=False,
    )

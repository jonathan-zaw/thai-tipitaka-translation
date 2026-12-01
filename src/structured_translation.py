"""English for one confirmed subject index or committee page.

The reply is built from approved renderings. A locator is copied. A
personal name is copied. A degree stays unresolved. A page is complete
only when every index term and every Thai role has a rendering and the
structural checks pass. This module does not call a model, and it does
not certify that a human has approved the wording.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from classified_pdf import render_classified_page
from nonscripture_package import NonScripturePackage, build_nonscripture_package
from nonscripture_prompt import ENTRIES, UNRESOLVED_HEADING
from nonscripture_review import (
    _ROLE_MARKERS,
    attribute_class,
    evaluate_nonscripture_response,
)
from page_context import load_context_sources
from page_layout import build_page_layout
from page_relationships import CONTENTS, INDEX, COMMITTEE, analyze_page_relationships
from page_strategy import select_page_strategy
from translation_validator import lines_with_thai_digits, lines_with_thai_letters


_THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"
_DIGIT_MAP = str.maketrans(_THAI_DIGITS, "0123456789")

# Longer phrases come before the words they contain. Each rendering is the
# English for that index term, not a guess at a surrounding sentence.
INDEX_TERMS: tuple[tuple[str, str], ...] = (
    ("กบิลพัสดุ์", "Kapilavatthu"),
    ("กรณียกิจ", "what should be done"),
    ("กรรมกร", "a worker"),
    ("กรรมชั่ว", "bad kamma"),
    ("กรรมดี", "good kamma"),
    ("กรรมวาที", "a proponent of kamma"),
    ("กรรม", "kamma"),
    ("กระบวนทัพ", "a battle array"),
    ("กรุณาจิต", "a compassionate mind"),
    ("กล่าวติเตียน", "criticizing"),
    ("กล่าวเท็จ", "speaking falsely"),
    ("กล่าวยกย่อง", "praising"),
    ("กล่าวหลบเลี่ยง", "speaking evasively"),
    ("กษัตริย์", "a king"),
    ("กองทัพ", "an army"),
    ("กรุง", "the city"),
    ("นาง", "a lady"),
    ("ดรรชนี", "Index"),
)

# The heading already names the committee, so the role line stays short.
COMMITTEE_ROLES: tuple[tuple[str, str], ...] = (
    ("กรรมการและผู้ช่วยเลขานุการ", "Member and Assistant Secretary"),
    ("กรรมการและเลขานุการ", "Member and Secretary"),
    ("บรรณาธิการและผู้ช่วยเลขานุการ", "Editor and Assistant Secretary"),
    ("บรรณาธิการและเลขานุการ", "Editor and Secretary"),
    ("บรรณกรและเลขานุการ", "Compiler and Secretary"),
    ("รองประธานบรรณาธิการ", "Vice-Chair of the Editors"),
    ("รองประธานกรรมการ", "Vice-Chair"),
    ("ประธานบรรณาธิการ", "Chair of the Editors"),
    ("ประธานกรรมการ", "Chair"),
    ("ประธานบรรณกร", "Chair of the Compilers"),
    ("บรรณาธิการ", "Editor"),
    ("บรรณกร", "Compiler"),
    ("กรรมการ", "Member"),
    ("ประธาน", "Chair"),
    ("อภิธรรมบัณฑิต", "Abhidhamma graduate"),
)

COMMITTEE_HEADINGS: tuple[tuple[str, str], ...] = (
    ("คณะกรรมการที่ปรึกษาการแปลพระไตรปิฎก", "Advisory Committee for the Translation of the Tipitaka"),
    ("คณะกรรมการตรวจสำนวนการแปลพระไตรปิฎก", "Committee for Checking the Wording of the Tipitaka Translation"),
    ("คณะกรรมการแปลพระไตรปิฎก", "Tipitaka Translation Committee"),
    ("คณะบรรณาธิการพระไตรปิฎก", "Editorial Committee of the Tipitaka"),
    ("คณะบรรณกรพระสุตตันตปิฎก", "Compilation Committee of the Sutta Piṭaka"),
    ("ทีฆนิกาย", "Dīghanikāya"),
    ("สีลขันธวรรค", "Sīlakkhandhavagga"),
    ("ดรรชนี", "Index"),
)


@dataclass(frozen=True)
class StructuredTranslation:
    """One index or committee page after the local English pass.

    ``complete_english_page`` is true only when every required English
    field was filled from an approved rendering and the structural checks
    passed. ``certifies_semantic_accuracy`` stays false.
    """

    pdf_page: int | None
    page_kind: str
    reply: str
    uncovered: tuple[str, ...]
    trapped_roles: tuple[str, ...]
    report: dict[str, Any]
    complete_english_page: bool
    render_status: str | None = None
    translation_complete: bool = False
    certifies_semantic_accuracy: bool = False

    def __post_init__(self) -> None:
        if self.certifies_semantic_accuracy:
            raise ValueError("A structured translation does not certify semantic accuracy")
        if self.complete_english_page and self.uncovered:
            raise ValueError("A complete page cannot leave a term or a role uncovered")
        if self.complete_english_page and self.trapped_roles:
            raise ValueError("A complete page cannot leave a role inside another field")
        if self.translation_complete and not self.complete_english_page:
            raise ValueError("Only a complete English page is marked translation_complete")


def translate_structured_page(
    pdf_page: int,
    destination: Path | None = None,
) -> StructuredTranslation:
    """Translate one confirmed index or committee page and check the reply.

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
    if not hasattr(review, "strategy") or (review.strategy == CONTENTS and review.confirmed):
        return _refused(pdf_page, "This page is not a confirmed index or committee page.")
    if review.strategy not in {INDEX, COMMITTEE} or not review.confirmed:
        return _refused(pdf_page, "This page is not a confirmed index or committee page.")
    package = build_nonscripture_package(review)
    result = translate_package(package, pdf_page=pdf_page)
    if destination is None or not result.complete_english_page:
        return result
    category = None if classification is None else classification.get("category")
    rendered = render_classified_page(
        pdf_page=pdf_page,
        category=category if isinstance(category, str) else None,
        strategy=review.strategy,
        confirmed=review.confirmed,
        english=result.reply,
        package=package,
        relationships=tuple(review.relationships),
        destination=Path(destination),
        source_layout=layout,
    )
    return StructuredTranslation(
        pdf_page=pdf_page,
        page_kind=result.page_kind,
        reply=result.reply,
        uncovered=result.uncovered,
        trapped_roles=result.trapped_roles,
        report=result.report,
        complete_english_page=result.complete_english_page and rendered.translation_complete,
        render_status=rendered.status,
        translation_complete=rendered.translation_complete,
    )


def translate_package(
    package: NonScripturePackage,
    pdf_page: int | None = None,
) -> StructuredTranslation:
    """Build and check the English reply for one confirmed package."""
    if not isinstance(package, NonScripturePackage):
        raise TypeError("A structured translation starts from a non-scripture package")
    if package.kind not in {INDEX, COMMITTEE} or not package.confirmed:
        return _refused(pdf_page, "This page is not a confirmed index or committee page.")
    reply, uncovered = _reply(package)
    trapped = _trapped_roles(package)
    report = evaluate_nonscripture_response(package, reply)
    complete = _complete(report, uncovered, trapped)
    return StructuredTranslation(
        pdf_page=pdf_page,
        page_kind=package.kind,
        reply=reply,
        uncovered=uncovered,
        trapped_roles=trapped,
        report=report,
        complete_english_page=complete,
    )


def cover_thai(text: str, glossary: tuple[tuple[str, str], ...]) -> str | None:
    """Replace every Thai span with an approved rendering.

    Thai digits become Western digits. A Thai letter with no rendering
    returns None. The result is not a translation of a larger sentence.
    """
    stripped = text.strip()
    if not stripped:
        return None
    exact = {thai: english for thai, english in glossary}
    if stripped in exact:
        rendered = exact[stripped]
        if lines_with_thai_letters(rendered) or lines_with_thai_digits(rendered):
            return None
        return rendered
    keys = sorted(glossary, key=lambda item: len(item[0]), reverse=True)
    parts: list[str] = []
    index = 0
    while index < len(stripped):
        char = stripped[index]
        if char in _THAI_DIGITS:
            end = index + 1
            while end < len(stripped) and stripped[end] in _THAI_DIGITS:
                end += 1
            parts.append(stripped[index:end].translate(_DIGIT_MAP))
            index = end
            continue
        if "\u0e00" <= char <= "\u0e7f":
            matched: tuple[str, str] | None = None
            for thai, english in keys:
                if stripped.startswith(thai, index):
                    matched = (thai, english)
                    break
            if matched is None:
                return None
            parts.append(matched[1])
            index += len(matched[0])
            continue
        parts.append(char)
        index += 1
    rendered = re.sub(r" {2,}", " ", "".join(parts)).strip()
    if not rendered or lines_with_thai_letters(rendered) or lines_with_thai_digits(rendered):
        return None
    return rendered


def _reply(package: NonScripturePackage) -> tuple[str, tuple[str, ...]]:
    uncovered: list[str] = []
    lines = [ENTRIES[package.kind]]
    if not package.entries:
        lines.append("(no confirmed entries)")
    for entry in package.entries:
        lines.append(f"thai: {entry.source_text.strip()}")
        if package.kind == INDEX:
            english = cover_thai(entry.source_text, INDEX_TERMS)
            if english is None:
                uncovered.append(entry.source_text.strip())
                lines.append("english:")
            else:
                lines.append(f"english: {english}")
            for locator in entry.related_texts:
                lines.append(f"locator: {locator.strip()}")
        else:
            lines.append(f"english: {entry.source_text.strip()}")
            for attribute in entry.related_texts:
                lines.append(f"attribute: {attribute.strip()}")
                role = _role_english(attribute)
                if not role:
                    if role is None:
                        uncovered.append(attribute.strip())
                    lines.append("role english:")
                else:
                    lines.append(f"role english: {role}")
    lines.append(UNRESOLVED_HEADING)
    if not package.unresolved_lines:
        lines.append("(no unresolved lines)")
    glossary = INDEX_TERMS if package.kind == INDEX else COMMITTEE_HEADINGS
    for line in package.unresolved_lines:
        if line.line_id in package.continuation_line_ids:
            lines.append(f"locator: {line.text.strip()}")
            continue
        lines.append(f"thai: {line.text.strip()}")
        english = cover_thai(line.text, glossary)
        if english is None:
            uncovered.append(line.text.strip())
            lines.append("english:")
        else:
            lines.append(f"english: {english}")
    return "\n".join(lines), tuple(dict.fromkeys(uncovered))


def _role_english(attribute: str) -> str | None:
    """English for a Thai role. An empty string keeps a name or a degree."""
    if attribute_class(attribute) != "role_prose":
        return ""
    return dict(COMMITTEE_ROLES).get(attribute.strip())


def _trapped_roles(package: NonScripturePackage) -> tuple[str, ...]:
    """A role word printed inside a degree or another non-role field."""
    if package.kind != COMMITTEE:
        return ()
    trapped: list[str] = []
    for entry in package.entries:
        for attribute in entry.related_texts:
            text = attribute.strip()
            if attribute_class(text) == "role_prose":
                continue
            if any(marker in text for marker in _ROLE_MARKERS):
                trapped.append(text)
    return tuple(dict.fromkeys(trapped))


def _complete(report: dict[str, Any], uncovered: tuple[str, ...], trapped: tuple[str, ...]) -> bool:
    return bool(
        not uncovered
        and not trapped
        and report.get("programmatic_checks_passed")
        and report.get("translation_completeness") == "complete"
        and report.get("structural_validity") == "passed"
        and report.get("certifies_semantic_accuracy") is False
    )


def _refused(pdf_page: int | None, reason: str) -> StructuredTranslation:
    return StructuredTranslation(
        pdf_page=pdf_page,
        page_kind="",
        reply="",
        uncovered=(reason,),
        trapped_roles=(),
        report={},
        complete_english_page=False,
    )

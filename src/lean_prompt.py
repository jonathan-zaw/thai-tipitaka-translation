"""Lean translation prompt for one assembled page.

The Thai source is fenced once. Each approved reference contributes its
display English and its id. Pali, original English, element text, and
neighboring pages stay out of the prompt. Those exclusions are recorded
on the prompt object for the experiment log.

This module does not call a model or write a file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from buddhist_terminology import contextual_translation_rules
from translation_package import TranslationPackage
from translation_prompt import configured_glossary


FENCE_THAI = "THAI"
SILAKKHANDHA_HEADER = "Sutta Piṭaka Dīghanikāya Sīlakkhandhavagga"
MAHAVAGGA_HEADER = "Sutta Piṭaka Dīghanikāya Mahāvagga"


@dataclass(frozen=True)
class LeanPrompt:
    """The text that would be sent, plus the ids that were allowed in."""

    pdf_page: int | None
    system_prompt: str
    user_prompt: str
    source_thai: str
    approved_reference_ids: tuple[str, ...]
    glossary: tuple[tuple[str, str], ...]
    output_form: str
    neighbor_text_included: bool


_HONORIFIC_PREFIXES = ("ท่านพระ", "พระ")
_HONORIFIC_SUFFIXES = ("ทั้งหลาย", "ข้า")
_MIN_VARIANT = 4
_EXEMPLAR_SUFFIXES = (("สูตร", 3), ("วรรค", 1))  # a page that names a sutta or vagga sees a few listed ones
_CORE_PATH = Path(__file__).resolve().parents[1] / "data" / "glossary_core.json"


def relevant_glossary(
    glossary: tuple[tuple[str, str], ...],
    source_thai: str,
    core: frozenset[str] | None = None,
) -> tuple[tuple[str, str], ...]:
    """The glossary entries that can matter on this page, in the glossary's own order.

    An entry is kept when its Thai term is on the page, when the term without its honorific
    (พระธรรมวินัย for ธรรมวินัย) is, when it is one of the common ``core`` terms, or when it is
    one of the first few sutta or vagga names and the page names a sutta or a vagga. Those
    last entries show how such a name is spelled. Spaces and line breaks are ignored, so a
    term the scan wrapped onto a second line is found. A kept entry is kept as written.
    """
    compact = _compact(source_thai)
    core = frozenset() if core is None else core
    exemplars = {
        suffix: [thai for thai, _ in glossary if _compact(thai).endswith(suffix) and thai != suffix][:count]
        for suffix, count in _EXEMPLAR_SUFFIXES
    }
    wanted = {thai for suffix, terms in exemplars.items() if suffix in compact for thai in terms}
    kept = []
    for thai, english in glossary:
        term = _compact(thai)
        if term in compact or thai in core or thai in wanted or _variant_on_page(term, compact):
            kept.append((thai, english))
    return tuple(kept)


def _variant_on_page(term: str, compact: str) -> bool:
    for prefix in _HONORIFIC_PREFIXES:
        if term.startswith(prefix):
            term = term[len(prefix) :]
            break
    for suffix in _HONORIFIC_SUFFIXES:
        if term.endswith(suffix):
            term = term[: -len(suffix)]
            break
    return len(term) >= _MIN_VARIANT and term in compact


def core_terms() -> frozenset[str]:
    """The common terms that are sent on every page, from ``data/glossary_core.json``."""
    try:
        return frozenset(json.loads(_CORE_PATH.read_text(encoding="utf-8"))["terms"])
    except (OSError, KeyError, ValueError):
        return frozenset()


def _compact(text: str) -> str:
    return "".join(text.split())


def build_lean_prompt(
    package: TranslationPackage,
    *,
    running_header_english: str = SILAKKHANDHA_HEADER,
    only_relevant_glossary: bool = False,
) -> LeanPrompt:
    """Render one package. The same package renders the same text.

    The running-header line defaults to the Sīlakkhandhavagga book.
    Another book passes its own English header. ``only_relevant_glossary`` sends the
    glossary entries whose Thai term is on this page and no others.
    """
    glossary = configured_glossary()
    if only_relevant_glossary:
        glossary = relevant_glossary(glossary, package.source_thai, core_terms())
    references = package.supporting_references
    return LeanPrompt(
        pdf_page=package.pdf_page,
        system_prompt=_system_prompt(),
        user_prompt=_user_prompt(package, glossary, running_header_english, only_relevant_glossary),
        source_thai=package.source_thai,
        approved_reference_ids=tuple(reference.id for reference in references),
        glossary=glossary,
        output_form="prose",
        neighbor_text_included=False,
    )


def build_generate_body(prompt: LeanPrompt, max_output_tokens: int = 4096) -> dict:
    """REST body for one standard generateContent call.

    ``thinkingLevel`` is ``minimal`` because Gemini 3.5 Flash-Lite rejects
    ``thinkingBudget: 0`` and does not offer a full thinking-off switch.
    Sampling parameters are omitted because that model ignores them.
    """
    return {
        "contents": [
            {"role": "user", "parts": [{"text": prompt.user_prompt}]},
        ],
        "systemInstruction": {"parts": [{"text": prompt.system_prompt}]},
        "generationConfig": {
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {
                "thinkingLevel": "minimal",
                "includeThoughts": False,
            },
        },
    }


def _system_prompt() -> str:
    return "\n".join(
        (
            "You translate one printed page of the Thai Mahachulalongkorn Tipitaka into English.",
            "The fenced Thai in the user message is the only text to translate.",
            "Approved English references support terminology. They are not the source.",
            "Follow the Thai when a reference disagrees with it.",
            "Do not copy a reference in place of the Thai.",
            "Translate only meaning supported by the Thai source.",
            "Do not add sentences or notes that the Thai page does not contain.",
            "Do not invent missing content.",
            "If a sentence is split across printed pages, translate only the words on this page and stop.",
            "Do not finish a sentence with words that belong on the next page.",
            "Do not move a heading away from its place in the Thai.",
            "Do not shorten a list or a repetition that the Thai writes out.",
            "Do not omit a numbered item, a question, or one part of a repeated refusal.",
            "Do not add an ellipsis. When the Thai prints ฯลฯ, write \"and so on\" once and do not add another ellipsis.",
            "Use the glossary forms in the user message for the same term on every page.",
            "Return English only, in the shape the user message requires.",
            "Copying the Thai sentences is not a translation.",
        )
    )


def _user_prompt(
    package: TranslationPackage,
    glossary: tuple[tuple[str, str], ...],
    running_header_english: str,
    only_relevant_glossary: bool = False,
) -> str:
    return "\n\n".join(
        (
            f"pdf_page: {package.pdf_page}",
            _source_section(package.source_thai),
            _layout_section(package),
            _reference_section(package),
            _rules(glossary, running_header_english, only_relevant_glossary),
            _output_section(),
        )
    )


def _source_section(thai: str) -> str:
    return "\n".join(
        (
            "Thai source. Translate this text and nothing else.",
            f"----- BEGIN {FENCE_THAI} -----",
            thai,
            f"----- END {FENCE_THAI} -----",
        )
    )


def _reference_section(package: TranslationPackage) -> str:
    if not package.supporting_references:
        return "Approved English references: none. Do not invent reference ids or English."
    lines = [
        "Approved English references. Use them for terminology only.",
        "Do not add their sentences when the Thai does not contain that passage.",
    ]
    for reference in package.supporting_references:
        lines.append(f"[{reference.id}]")
        lines.append(reference.display_english or "")
    return "\n".join(lines)


def _rules(glossary: tuple[tuple[str, str], ...], running_header_english: str, only_relevant_glossary: bool = False) -> str:
    lines = [
        "Numbering and footnotes:",
        "Use Arabic numerals.",
        "Follow the layout order. Take the words from the Thai source.",
        "Translate only meaning supported by the Thai source.",
        "Do not add explanatory words or phrases that are absent from the source, even when they seem culturally or contextually reasonable.",
        "Do not use square brackets to insert implied words, explanations, clarifications, or interpretations unless the source itself contains those brackets.",
        'มื้อเดียว means "one meal." Do not expand it to "one meal [a day]" unless the source explicitly contains that addition.',
        "A Thai footnote marker such as ๑ attached to a word is a footnote reference, not explanatory text. Render it as a superscript such as ¹.",
        "A paragraph marker whose number is N is its own line [N], even when the Thai prints it on the same line as the next item.",
        'The numbered item that follows is the next line and begins with "N. ".',
        "A footnote number attached to a body word is a superscript of that Arabic number. Do not glue the digit to the English word.",
        "Each footnote is its own line at the end and begins with that same superscript, then the whole note, including any citation printed in that Thai footnote.",
        "Do not write that footnote line as \"N. \".",
        "Keep each citation on its own footnote. Do not move it to another note, do not put it on a line by itself, and do not attach it to the printed page number.",
        "A printed page number N is one line whose only token is N. Print it only in the opening block, including when the extracted Thai places that numeral after the footnotes. Do not print it again.",
        "Keep a printed [ or ] on a title fragment.",
        "Keep each heading on its own line.",
        "When the Thai page prints a running header that begins with พระสุตตันตปิฎก, "
        f"translate that whole header as one line: {running_header_english}.",
        "Do not shorten that header. Do not render the Sutta collection title as Apostle, and do not cut it down to Palika.",
        "If that header is not printed on this page, do not add it.",
        "If a sentence is split across printed pages, translate only the words on this page and stop.",
        "If the Thai page stops in the middle of a sentence, stop there too.",
        "Do not finish a sentence with words that belong on the next page.",
        "Do not move a heading above or below the passage it belongs to in the Thai.",
        "Do not shorten a list or a repetition that the Thai writes out.",
        "Do not omit a numbered item, a question, or one part of a repeated refusal.",
        "Do not repeat a question that the Thai prints only once.",
        "Do not add an ellipsis, and do not end with the words and... to stand in for the next page.",
        "When the Thai prints ฯลฯ, write \"and so on\" once and do not add another ellipsis.",
        *contextual_translation_rules(),
    ]
    if not glossary:
        if only_relevant_glossary:
            # no listed term is on this page; the page says nothing about a glossary being absent
            return "\n".join(lines)
        lines.append("No project glossary is configured. Do not invent glossary rules.")
        return "\n".join(lines)
    lines.append("Glossary:")
    lines.extend(f"{thai} = {english}" for thai, english in glossary)
    return "\n".join(lines)


_OPENING_KINDS = frozenset(
    {"running_header", "opening_fragment", "closing_fragment", "printed_page_number"}
)
_BODY_KINDS = frozenset({"paragraph", "paragraph_marker", "numbered_item"})
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def layout_groups(package: TranslationPackage) -> tuple[tuple, tuple, tuple]:
    """Split detected elements into opening, body, and footnotes.

    A printed page number found after the body still belongs to the opening.
    A heading before the first body element stays in the opening. A later
    heading stays in the body. Element text is not copied.
    """
    structure = package.structure
    if structure is None:
        return (), (), ()
    elements = structure.elements
    first_body = next((index for index, element in enumerate(elements) if element.kind in _BODY_KINDS or element.kind == "footnote"), len(elements))
    opening: list = []
    body: list = []
    notes: list = []
    deferred_page_numbers: list = []
    for index, element in enumerate(elements):
        if element.kind == "footnote":
            notes.append(element)
        elif element.kind == "printed_page_number" and index >= first_body:
            deferred_page_numbers.append(element)
        elif index < first_body or element.kind in _OPENING_KINDS:
            opening.append(element)
        else:
            body.append(element)
    opening.extend(deferred_page_numbers)
    return tuple(opening), tuple(body), tuple(notes)


def _layout_section(package: TranslationPackage) -> str:
    opening, body, notes = layout_groups(package)
    if not opening and not body and not notes:
        return "Layout: no page structure was supplied. Follow the Thai line breaks."
    lines = [
        "Layout. These lines are the detected elements. Their Thai is only in the source above.",
        "Translate every heading and every fragment into English. Do not copy Thai script into the English page.",
        "Keep a printed [ or ] on a fragment together with the English of the words beside it.",
        "Print the opening block, then the body, then the footnotes.",
    ]
    lines.append("Opening, each on its own line:")
    lines.extend(_layout_line(element) for element in opening)
    lines.append("Body, in this order. A paragraph marker does not share a line with the next item:")
    lines.extend(_layout_line(element) for element in body) if body else lines.append("- none")
    lines.append("Footnotes at the end:")
    lines.extend(_layout_line(element) for element in notes) if notes else lines.append("- none")
    return "\n".join(lines)


def _layout_line(element) -> str:
    if element.kind == "paragraph_marker" and element.number:
        detail = f"[{element.number}]"
    elif element.kind == "numbered_item" and element.number:
        detail = f"{element.number}."
    elif element.kind == "footnote" and element.number:
        detail = element.number.translate(_SUPERSCRIPT)
    elif element.kind == "printed_page_number" and element.number:
        detail = element.number
    else:
        detail = element.kind
    confidence = "" if element.confidence == "high" else f", {element.confidence} confidence"
    if element.kind == "printed_page_number":
        return f"- printed_page_number {detail}{confidence}, once in this opening block"
    if detail == element.kind:
        return f"- {element.kind}{confidence}"
    return f"- {element.kind} {detail}{confidence}"


def _output_section() -> str:
    return "\n".join(
        (
            "Output:",
            "Write the English translation of this page and nothing else.",
            "The sentences must be English. Do not leave a Thai sentence or a Thai heading in the reply.",
            "Do not use JSON.",
            "Do not include reference ids.",
            "Do not explain the translation.",
        )
    )

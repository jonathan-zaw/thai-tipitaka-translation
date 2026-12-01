"""Translation interface for one page.

Scripture pages copy English from the caller-supplied database mapping.
That path does not call a model and does not write the mapping back.
A scripture model prompt exists so the alternative can be inspected, and
it stays disabled. Extra pages use a separate prompt. The raw model
response is returned unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from page_classifier import CANONICAL
from pipeline_models import ModelCallRefused, ModelGateway
from pipeline_retrieval import RetrievalResult, RetrievedItem


EXTRA_PAGE_PROMPT_VERSION = "extra-page-v1"
SCRIPTURE_DATABASE_ROUTE = "existing_database"
SCRIPTURE_MODEL_PROMPT_VERSION = "scripture-model-v1-disabled"

AUTHORITATIVE_HEADING = "AUTHORITATIVE APPROVED TERMINOLOGY"
EXAMPLE_HEADING = "ACCEPTED EXAMPLES (GUIDANCE ONLY)"
REMINDER_HEADING = "NEAR-MATCH REMINDERS (NOT APPROVED MATCHES)"
INVESTIGATION_HEADING = "NOT AUTHORITATIVE — PROVENANCE UNDER INVESTIGATION"
NO_APPROVED_HEADING = "NO APPROVED ENTRY"

_UNRESOLVED_MARK = "⟦unresolved:"


@dataclass(frozen=True)
class PageRequest:
    """One page handed to the workflow. The source text is the Thai to follow."""

    document_id: str
    page_id: str
    page_classification: str
    source_text: str
    structural_metadata: Mapping[str, Any]


@dataclass(frozen=True)
class TranslationProposal:
    """A proposed English text plus the raw response that produced it.

    ``model_reported_confidence`` is stored only so a later stage can show
    that it was ignored.
    """

    document_id: str
    page_id: str
    page_classification: str
    route: str
    english: str
    raw_response: str | None
    unresolved_terms: tuple[str, ...]
    investigation_notes: tuple[str, ...]
    model_reported_confidence: float | None
    confidence_ignored: bool
    model_called: bool
    database_modified: bool
    prompt_version: str
    translator_model_id: str | None
    system_prompt: str
    user_prompt: str
    parse_error: str | None = None


@dataclass(frozen=True)
class WorkflowConfig:
    """Run configuration. Live models and scripture generation default off."""

    mode: str = "mock"
    live_models_authorized: bool = False
    acceptance_policy: str = "human_required"
    automated_acceptance_authorized: bool = False
    scripture_model_translation_authorized: bool = False
    max_corrections: int = 2
    translator_model_id: str = "mock-translator"
    reviewer_model_id: str = "mock-reviewer"
    provider: str = "mock"


def propose_translation(
    page: PageRequest,
    retrieval: RetrievalResult | None,
    gateway: ModelGateway | None,
    config: WorkflowConfig,
    scripture_segments: Mapping[str, str] | None = None,
) -> TranslationProposal:
    """Return a proposal. Scripture uses the database. Extra pages use the gateway."""
    if page.page_classification == CANONICAL:
        return _scripture_proposal(page, gateway, config, scripture_segments)
    if retrieval is None or gateway is None:
        raise ValueError("An extra page needs retrieval and a model gateway")
    system_prompt, user_prompt = build_extra_page_prompt(page, retrieval)
    raw = gateway.complete(
        purpose="translation",
        model_id=config.translator_model_id,
        prompt=system_prompt + "\n\n" + user_prompt,
    )
    parsed = parse_translation_response(raw)
    return TranslationProposal(
        document_id=page.document_id,
        page_id=page.page_id,
        page_classification=page.page_classification,
        route="extra_page",
        english=parsed["english"],
        raw_response=raw,
        unresolved_terms=parsed["unresolved_terms"],
        investigation_notes=parsed["investigation_notes"],
        model_reported_confidence=parsed["confidence"],
        confidence_ignored=True,
        model_called=True,
        database_modified=False,
        prompt_version=EXTRA_PAGE_PROMPT_VERSION,
        translator_model_id=config.translator_model_id,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        parse_error=parsed["parse_error"],
    )


def copy_scripture_translation(
    page: PageRequest,
    segments: Mapping[str, str],
) -> TranslationProposal:
    """Copy database English. The mapping is only read."""
    if page.page_classification != CANONICAL:
        raise ValueError("Database copy is the scripture route")
    lines = [f"{segment_id}: {segments[segment_id]}" for segment_id in segments]
    return TranslationProposal(
        document_id=page.document_id,
        page_id=page.page_id,
        page_classification=page.page_classification,
        route=SCRIPTURE_DATABASE_ROUTE,
        english="\n".join(lines),
        raw_response=None,
        unresolved_terms=(),
        investigation_notes=(),
        model_reported_confidence=None,
        confidence_ignored=True,
        model_called=False,
        database_modified=False,
        prompt_version=SCRIPTURE_DATABASE_ROUTE,
        translator_model_id=None,
        system_prompt="",
        user_prompt="",
        parse_error=None,
    )


def build_extra_page_prompt(page: PageRequest, retrieval: RetrievalResult) -> tuple[str, str]:
    """Prompt for a non-scripture page. Authority and suggestions are separate."""
    system_prompt = "\n".join(
        (
            "You translate one Thai extra page into English.",
            "Extra pages include introduction, contents, index, abbreviation, committee, and other non-scripture pages.",
            "Follow the source text. Do not invent missing sentences, names, numbers, or headings.",
            "Preserve list structure, footnote markers, and uncertain source fragments.",
            "Use an authoritative glossary spelling only when the Thai term is the same term and the context supports it.",
            "Accepted examples are guidance. They are not proof and they are not a license to copy unrelated English.",
            "Near-match reminders are not approved matches. Do not copy that English unless the Thai word is the same word.",
            "Rows under investigation are not authoritative. Do not present them as certain.",
            "If a term has no approved entry, keep it unresolved as ⟦unresolved: Thai⟧.",
            "Do not invent an English expansion for an abbreviation that has no approved entry.",
            "A confidence number is not evidence and will be ignored.",
            "Reply with JSON only, using keys english, unresolved_terms, and investigation_notes.",
        )
    )
    user_lines = [
        f"document_id: {page.document_id}",
        f"page_id: {page.page_id}",
        f"page_classification: {page.page_classification}",
        f"prompt_version: {EXTRA_PAGE_PROMPT_VERSION}",
        "",
        "STRUCTURAL METADATA",
        json.dumps(dict(page.structural_metadata), ensure_ascii=False, sort_keys=True),
        "",
        "SOURCE TEXT",
        page.source_text,
        "",
        AUTHORITATIVE_HEADING,
        "These spellings are approved for the exact Thai term. They do not certify the rest of the line.",
    ]
    user_lines.extend(_term_lines(retrieval.authoritative) or ["(none)"])
    user_lines.extend(
        [
            "",
            EXAMPLE_HEADING,
            "These examples are suggestions. They are not authoritative terminology.",
        ]
    )
    user_lines.extend(_term_lines(retrieval.examples) or ["(none)"])
    user_lines.extend(
        [
            "",
            REMINDER_HEADING,
            "These accepted terms are spelled close to words on this page. They are not exact matches.",
            "Do not copy the English unless the Thai word is the same word.",
        ]
    )
    user_lines.extend(_term_lines(retrieval.reminders) or ["(none)"])
    user_lines.extend(
        [
            "",
            INVESTIGATION_HEADING,
            "These shelf rows lack clear acceptance provenance. Do not treat them as approved.",
        ]
    )
    user_lines.extend(_term_lines(retrieval.investigation) or ["(none)"])
    user_lines.extend(["", NO_APPROVED_HEADING])
    if retrieval.no_approved_entry:
        user_lines.append(retrieval.no_approved_entry)
        user_lines.append(
            "A Thai word that is not in the authoritative list has no approved entry. Leave it unresolved."
        )
    else:
        user_lines.append(
            "Authoritative terms were found. Any other Thai term on this page still has no approved entry."
        )
    return system_prompt, "\n".join(user_lines)


def build_scripture_model_prompt(page: PageRequest) -> tuple[str, str]:
    """Inspectable prompt for a future scripture model path. It is not sent."""
    system_prompt = "\n".join(
        (
            "This scripture prompt is disabled.",
            "Scripture English is copied from the existing database by segment id.",
            "Do not replace that English with a model draft.",
        )
    )
    user_prompt = "\n".join(
        (
            f"prompt_version: {SCRIPTURE_MODEL_PROMPT_VERSION}",
            f"document_id: {page.document_id}",
            f"page_id: {page.page_id}",
            "SOURCE TEXT",
            page.source_text,
        )
    )
    return system_prompt, user_prompt


def parse_translation_response(raw: str) -> dict[str, Any]:
    """Parse a translation JSON payload. The caller keeps ``raw`` unchanged."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "english": "",
            "unresolved_terms": (),
            "investigation_notes": (f"The translation response was not JSON ({exc}).",),
            "confidence": _confidence(None),
            "parse_error": "translation response was not JSON",
        }
    if not isinstance(payload, dict):
        return {
            "english": "",
            "unresolved_terms": (),
            "investigation_notes": ("The translation response was not a JSON object.",),
            "confidence": None,
            "parse_error": "translation response was not a JSON object",
        }
    english = payload.get("english", "")
    if not isinstance(english, str):
        english = ""
        parse_error = "english was not a string"
    else:
        parse_error = None
    return {
        "english": english,
        "unresolved_terms": _string_tuple(payload.get("unresolved_terms")),
        "investigation_notes": _string_tuple(payload.get("investigation_notes")),
        "confidence": _confidence(payload.get("confidence")),
        "parse_error": parse_error,
    }


def unresolved_in_text(english: str) -> tuple[str, ...]:
    """Return unresolved markers printed in the English."""
    found: list[str] = []
    start = 0
    while True:
        index = english.find(_UNRESOLVED_MARK, start)
        if index < 0:
            break
        end = english.find("⟧", index)
        if end < 0:
            found.append(english[index:])
            break
        found.append(english[index : end + 1])
        start = end + 1
    return tuple(found)


def _scripture_proposal(
    page: PageRequest,
    gateway: ModelGateway | None,
    config: WorkflowConfig,
    scripture_segments: Mapping[str, str] | None,
) -> TranslationProposal:
    if config.scripture_model_translation_authorized:
        raise ModelCallRefused(
            "The scripture model path is disabled. Database English is the scripture "
            "translation. No request was sent."
        )
    if gateway is not None and gateway.exchanges:
        raise RuntimeError("A scripture database copy must not follow a model call")
    if scripture_segments is None:
        raise ValueError(
            "A scripture page needs the existing database English. No model call was made."
        )
    return copy_scripture_translation(page, scripture_segments)


def _term_lines(items: tuple[RetrievedItem, ...]) -> list[str]:
    lines: list[str] = []
    for item in items:
        status = item.acceptance_status
        provenance = "provenance clear" if item.provenance_clear else "provenance incomplete"
        timestamp = item.accepted_at or "acceptance timestamp not recorded"
        lines.append(
            f"{item.thai} = {item.english} | status={status} | {provenance} | {timestamp} | source={item.source_reference}"
        )
    return lines


def _string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item.strip() for item in value if isinstance(item, str) and item.strip())


def _confidence(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)

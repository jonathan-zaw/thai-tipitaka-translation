"""Independent review of a proposed translation.

The reviewer prompt asks for evidence against the source. Fluency and
model confidence are not treated as accuracy. A finding without an
excerpt is kept as evidence-missing and is not given an invented excerpt.
Deterministic code does not decide negation, doctrine, or unsupported
additions; those stay with the reviewer, which may return uncertain.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pipeline_models import ModelGateway
from pipeline_retrieval import RetrievalResult
from pipeline_translation import PageRequest, TranslationProposal


REVIEW_PROMPT_VERSION = "review-v1"

COMPLETENESS = "completeness"
FAITHFULNESS = "faithfulness"
TERMINOLOGY = "terminology"
STRUCTURE = "structure"
ENGLISH = "english"
UNCERTAINTY = "uncertainty"
CATEGORIES = frozenset({COMPLETENESS, FAITHFULNESS, TERMINOLOGY, STRUCTURE, ENGLISH, UNCERTAINTY})

SEVERE = "severe"
MODERATE = "moderate"
MINOR = "minor"
UNCERTAIN_SEVERITY = "uncertain"
SEVERITIES = frozenset({SEVERE, MODERATE, MINOR, UNCERTAIN_SEVERITY})
BLOCKING_SEVERITIES = frozenset({SEVERE, MODERATE})

SEMANTIC_LIMITATIONS = (
    "Deterministic code does not decide negation, doctrinal meaning, names, or whether added English is unsupported.",
    "Those questions belong to the review stage. The reviewer may return uncertain.",
    "A mock review is not a live reading of Thai and does not establish translation accuracy.",
    "Model-reported confidence is ignored.",
)


@dataclass(frozen=True)
class ReviewFinding:
    """One review finding. Missing excerpts are flagged, not filled in."""

    issue_id: str
    category: str
    source_excerpt: str
    english_excerpt: str
    explanation: str
    severity: str
    support_refs: tuple[str, ...]
    mechanically_verifiable: bool
    requires_linguistic_interpretation: bool
    proposed_correction: str | None
    evidence_missing: bool


@dataclass(frozen=True)
class ReviewResult:
    """The review stage's record. Raw text is the model response."""

    raw_response: str
    findings: tuple[ReviewFinding, ...]
    uncertain: bool
    model_reported_confidence: float | None
    confidence_ignored: bool
    reviewer_model_id: str
    same_model_as_translator: bool
    prompt_version: str
    semantic_limitations: tuple[str, ...]
    parse_error: str | None


def request_review(
    page: PageRequest,
    proposal: TranslationProposal,
    retrieval: RetrievalResult | None,
    gateway: ModelGateway,
    *,
    reviewer_model_id: str,
    translator_model_id: str | None,
) -> ReviewResult:
    """Ask the configured reviewer and parse the raw response."""
    prompt = build_review_prompt(page, proposal, retrieval, reviewer_model_id, translator_model_id)
    raw = gateway.complete(purpose="review", model_id=reviewer_model_id, prompt=prompt)
    return parse_review_response(
        raw,
        reviewer_model_id=reviewer_model_id,
        translator_model_id=translator_model_id,
    )


def build_review_prompt(
    page: PageRequest,
    proposal: TranslationProposal,
    retrieval: RetrievalResult | None,
    reviewer_model_id: str,
    translator_model_id: str | None,
) -> str:
    """Build a review prompt that separates authority from suggestion."""
    same_model = reviewer_model_id == translator_model_id
    lines = [
        "You review one English proposal against its Thai source.",
        "Do not judge the proposal by fluent English, by the translator's explanation, or by a confidence number.",
        "Model confidence is not evidence and will be ignored.",
        "Compare the source and the English. Look for missing or added material, changed negation, changed names or numbers,",
        "terminology that disagrees with authoritative entries, near-match substitutions, and structural changes.",
        "If you cannot reliably interpret a passage, set uncertain to true. Do not invent an excerpt or an explanation.",
        "Every substantive finding needs issue_id, category, source_excerpt, english_excerpt, explanation, and severity.",
        "category is one of completeness, faithfulness, terminology, structure, english, uncertainty.",
        "severity is one of severe, moderate, minor, uncertain.",
        "Set mechanically_verifiable true only when the problem is a countable mismatch such as a missing digit or a missing line.",
        "Otherwise set requires_linguistic_interpretation true.",
        "proposed_correction may be null when you cannot justify one.",
        f"prompt_version: {REVIEW_PROMPT_VERSION}",
        f"reviewer_model_id: {reviewer_model_id}",
        f"translator_model_id: {translator_model_id or 'none'}",
        f"same_model_for_translation_and_review: {str(same_model).lower()}",
        "",
        "AUTHORITATIVE TERMINOLOGY",
        "Use these only as approved spellings of the same Thai term. They do not prove the sentence.",
    ]
    if retrieval is None or not retrieval.authoritative:
        lines.append("No approved entry was found.")
    else:
        for item in retrieval.authoritative:
            lines.append(f"{item.thai} = {item.english} | source={item.source_reference}")
    lines.extend(
        [
            "",
            "SUGGESTIONS AND REMINDERS",
            "Examples, near matches, and investigation rows are not authoritative.",
        ]
    )
    if retrieval is not None:
        for item in retrieval.examples + retrieval.reminders + retrieval.investigation:
            lines.append(
                f"{item.role}: {item.thai} = {item.english} | status={item.acceptance_status}"
            )
    lines.extend(
        [
            "",
            "SOURCE TEXT",
            page.source_text,
            "",
            "<<<CURRENT ENGLISH>>>",
            proposal.english,
            "<<<END CURRENT ENGLISH>>>",
            "",
            "Reply with JSON only: findings, uncertain, and optional confidence.",
        ]
    )
    return "\n".join(lines)


def parse_review_response(
    raw: str,
    *,
    reviewer_model_id: str,
    translator_model_id: str | None,
) -> ReviewResult:
    """Parse review JSON. Incomplete evidence is marked, not repaired."""
    same_model = reviewer_model_id == translator_model_id
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return _uncertain_result(
            raw,
            reviewer_model_id,
            same_model,
            f"The review response was not JSON ({exc}).",
        )
    if not isinstance(payload, dict):
        return _uncertain_result(
            raw,
            reviewer_model_id,
            same_model,
            "The review response was not a JSON object.",
        )
    findings_payload = payload.get("findings", [])
    if not isinstance(findings_payload, list):
        return _uncertain_result(
            raw,
            reviewer_model_id,
            same_model,
            "The review findings were not a list.",
        )
    findings = tuple(_finding(item, index) for index, item in enumerate(findings_payload, start=1))
    uncertain = bool(payload.get("uncertain")) or any(item.evidence_missing for item in findings)
    if any(item.category == UNCERTAINTY or item.severity == UNCERTAIN_SEVERITY for item in findings):
        uncertain = True
    return ReviewResult(
        raw_response=raw,
        findings=findings,
        uncertain=uncertain,
        model_reported_confidence=_confidence(payload.get("confidence")),
        confidence_ignored=True,
        reviewer_model_id=reviewer_model_id,
        same_model_as_translator=same_model,
        prompt_version=REVIEW_PROMPT_VERSION,
        semantic_limitations=SEMANTIC_LIMITATIONS,
        parse_error=None,
    )


def blocking_findings(findings: tuple[ReviewFinding, ...]) -> tuple[ReviewFinding, ...]:
    """Severe and moderate findings, including those with missing evidence."""
    return tuple(item for item in findings if item.severity in BLOCKING_SEVERITIES or item.evidence_missing)


def _finding(item: Any, index: int) -> ReviewFinding:
    if not isinstance(item, dict):
        return _missing(index, "The finding was not an object.")
    category = item.get("category")
    severity = item.get("severity")
    if category not in CATEGORIES or severity not in SEVERITIES:
        return _missing(index, "The finding category or severity is not one of the review categories.")
    source_excerpt = item.get("source_excerpt")
    english_excerpt = item.get("english_excerpt")
    explanation = item.get("explanation")
    substantive = severity in {SEVERE, MODERATE, MINOR}
    missing = substantive and (
        not isinstance(source_excerpt, str)
        or not source_excerpt.strip()
        or not isinstance(english_excerpt, str)
        or not english_excerpt.strip()
        or not isinstance(explanation, str)
        or not explanation.strip()
    )
    proposed = item.get("proposed_correction")
    if proposed is not None and not isinstance(proposed, str):
        proposed = None
    support = item.get("support_refs", [])
    refs = tuple(ref for ref in support if isinstance(ref, str)) if isinstance(support, list) else ()
    reported = item.get("issue_id")
    issue_id = reported if isinstance(reported, str) and reported.strip() else f"issue-{index}"
    mechanical = item.get("mechanically_verifiable") is True and not missing
    linguistic = item.get("requires_linguistic_interpretation") is True or not mechanical
    return ReviewFinding(
        issue_id=issue_id,
        category=category if not missing else category,
        source_excerpt=source_excerpt.strip() if isinstance(source_excerpt, str) else "",
        english_excerpt=english_excerpt.strip() if isinstance(english_excerpt, str) else "",
        explanation=explanation.strip() if isinstance(explanation, str) else "",
        severity=severity,
        support_refs=refs,
        mechanically_verifiable=mechanical,
        requires_linguistic_interpretation=linguistic,
        proposed_correction=proposed.strip() if isinstance(proposed, str) and proposed.strip() else None,
        evidence_missing=missing,
    )


def _missing(index: int, explanation: str) -> ReviewFinding:
    return ReviewFinding(
        issue_id=f"issue-{index}",
        category=UNCERTAINTY,
        source_excerpt="",
        english_excerpt="",
        explanation=explanation,
        severity=UNCERTAIN_SEVERITY,
        support_refs=(),
        mechanically_verifiable=False,
        requires_linguistic_interpretation=True,
        proposed_correction=None,
        evidence_missing=True,
    )


def _uncertain_result(raw: str, reviewer_model_id: str, same_model: bool, explanation: str) -> ReviewResult:
    finding = ReviewFinding(
        issue_id="issue-1",
        category=UNCERTAINTY,
        source_excerpt="",
        english_excerpt="",
        explanation=explanation,
        severity=UNCERTAIN_SEVERITY,
        support_refs=(),
        mechanically_verifiable=False,
        requires_linguistic_interpretation=True,
        proposed_correction=None,
        evidence_missing=True,
    )
    return ReviewResult(
        raw_response=raw,
        findings=(finding,),
        uncertain=True,
        model_reported_confidence=None,
        confidence_ignored=True,
        reviewer_model_id=reviewer_model_id,
        same_model_as_translator=same_model,
        prompt_version=REVIEW_PROMPT_VERSION,
        semantic_limitations=SEMANTIC_LIMITATIONS,
        parse_error=explanation,
    )


def _confidence(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)

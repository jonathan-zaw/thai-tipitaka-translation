"""Targeted correction. One finding, one smaller passage, one new revision.

The original translation and its raw response are not rewritten. A
correction that would replace the whole page, or that drops an unresolved
marker, is refused. The caller enforces the retry bound.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from pipeline_models import ModelGateway
from pipeline_retrieval import RetrievalResult
from pipeline_review import ReviewFinding


CORRECTION_PROMPT_VERSION = "correction-v1"
_UNRESOLVED_MARK = "⟦unresolved:"


class CorrectionRefused(ValueError):
    """The correction cannot be applied without a broader rewrite."""


@dataclass(frozen=True)
class CorrectionResult:
    """A new revision. ``raw_response`` is the correction call, not the original."""

    english: str
    raw_response: str
    issue_id: str
    source_excerpt: str
    english_excerpt: str
    prompt_version: str


def choose_finding(
    findings: tuple[ReviewFinding, ...],
    source_text: str,
    english: str,
) -> ReviewFinding | None:
    """Pick the smallest finding that can be spliced into the current English."""
    candidates: list[ReviewFinding] = []
    for finding in findings:
        if finding.severity not in {"severe", "moderate"} or finding.evidence_missing:
            continue
        try:
            _assert_target(source_text, english, finding)
        except CorrectionRefused:
            continue
        candidates.append(finding)
    if not candidates:
        return None
    return min(candidates, key=lambda item: (len(item.source_excerpt), item.issue_id))


def build_correction_prompt(
    *,
    source_excerpt: str,
    english_excerpt: str,
    finding: ReviewFinding,
    retrieval: RetrievalResult | None,
) -> str:
    """Ask for a replacement of one excerpt. The rest of the page is not the task."""
    lines = [
        "Correct one reported problem in a translation.",
        "Change only the English excerpt so that it addresses the finding.",
        "Do not translate the rest of the page. Do not drop unresolved markers.",
        "Do not invent names, numbers, or sentences that the source excerpt does not support.",
        "Authoritative terminology below is approved only for the same Thai term.",
        "Suggestions are not authoritative.",
        "A confidence number is not evidence and will be ignored.",
        f"prompt_version: {CORRECTION_PROMPT_VERSION}",
        f"issue_id: {finding.issue_id}",
        f"category: {finding.category}",
        f"severity: {finding.severity}",
        f"explanation: {finding.explanation}",
        "",
        "<<<SOURCE EXCERPT>>>",
        source_excerpt,
        "<<<END SOURCE EXCERPT>>>",
        "",
        "<<<ENGLISH EXCERPT>>>",
        english_excerpt,
        "<<<END ENGLISH EXCERPT>>>",
        "",
        "AUTHORITATIVE TERMS IN THIS PASSAGE",
    ]
    terms = []
    if retrieval is not None:
        terms = [item for item in retrieval.authoritative if item.thai in source_excerpt]
    if terms:
        lines.extend(f"{item.thai} = {item.english}" for item in terms)
    else:
        lines.append("No approved entry was found.")
    lines.extend(
        [
            "",
            "Reply with JSON only, using the key replacement for the English excerpt.",
        ]
    )
    return "\n".join(lines)


def apply_correction(
    *,
    source_text: str,
    english: str,
    finding: ReviewFinding,
    retrieval: RetrievalResult | None,
    gateway: ModelGateway,
    model_id: str,
) -> CorrectionResult:
    """Call the corrector and splice one replacement into a new English string."""
    source_excerpt = _assert_target(source_text, english, finding)
    prompt = build_correction_prompt(
        source_excerpt=source_excerpt,
        english_excerpt=finding.english_excerpt,
        finding=finding,
        retrieval=retrieval,
    )
    raw = gateway.complete(purpose="correction", model_id=model_id, prompt=prompt)
    replacement = parse_correction_response(raw)
    updated = _splice(english, finding.english_excerpt, replacement)
    return CorrectionResult(
        english=updated,
        raw_response=raw,
        issue_id=finding.issue_id,
        source_excerpt=source_excerpt,
        english_excerpt=finding.english_excerpt,
        prompt_version=CORRECTION_PROMPT_VERSION,
    )


def parse_correction_response(raw: str) -> str:
    """Read the replacement string. Any confidence field is ignored."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CorrectionRefused("The correction response was not JSON") from exc
    if not isinstance(payload, dict):
        raise CorrectionRefused("The correction response was not a JSON object")
    replacement = payload.get("replacement")
    if not isinstance(replacement, str) or not replacement.strip():
        raise CorrectionRefused("The correction did not return a replacement excerpt")
    return replacement


def same_problem(addressed: ReviewFinding, findings: tuple[ReviewFinding, ...]) -> bool:
    """True when the finding just corrected is still present."""
    key = (addressed.category, addressed.source_excerpt)
    return any((item.category, item.source_excerpt) == key and item.severity in {"severe", "moderate"} for item in findings)


def new_blocking_issue(
    previous: tuple[ReviewFinding, ...],
    current: tuple[ReviewFinding, ...],
) -> bool:
    """True when a blocking finding was not in the previous review."""
    known = {(item.category, item.source_excerpt) for item in previous}
    return any(
        item.severity in {"severe", "moderate"} and (item.category, item.source_excerpt) not in known
        for item in current
    )


def _assert_target(source_text: str, english: str, finding: ReviewFinding) -> str:
    source_excerpt = finding.source_excerpt.strip()
    english_excerpt = finding.english_excerpt.strip()
    if not source_excerpt or source_excerpt not in source_text:
        raise CorrectionRefused("The finding does not identify a source passage that is in the page")
    if source_excerpt == source_text.strip():
        raise CorrectionRefused("The finding covers the whole source. The page will not be regenerated.")
    if not english_excerpt or english_excerpt not in english or english.count(english_excerpt) != 1:
        raise CorrectionRefused("The English excerpt is missing or not unique, so it cannot be replaced")
    if english_excerpt == english.strip():
        raise CorrectionRefused("The correction targets the whole English text. Automatic full-page rewrite is not allowed.")
    return source_excerpt


def _splice(english: str, excerpt: str, replacement: str) -> str:
    updated = english.replace(excerpt, replacement, 1)
    if english.count(_UNRESOLVED_MARK) > updated.count(_UNRESOLVED_MARK):
        raise CorrectionRefused("The correction dropped an unresolved marker")
    return updated

"""Auditable translation workflow.

The run retrieves shelf evidence, proposes English, reviews it, and may
apply a bounded targeted correction. The dry-run uses the mock gateway.
A live Gemini call happens only through ``pipeline_live`` after an
explicit authorization flag. This module does not write the scripture
database and does not add glossary entries.

Scripture pages copy caller-supplied database English. Extra pages use
the mock or the refused live gateway. Acceptance follows the existing
human-approval requirement unless automated acceptance is explicitly
authorized. Automated acceptance does not claim scholarly accuracy.

Vector search is not added. Near matches use the existing extra-page
shelf character comparison, and only as reminders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from collection_batch import PROJECT_ROOT, PROTECTED_PATHS
from page_classifier import CANONICAL
from pipeline_acceptance import (
    ACCEPTED,
    AI_REVIEWED,
    Decision,
    ReviewState,
    decide,
    transition_history,
)
from pipeline_gemini import GeminiCallError, redact_known_secrets
from pipeline_models import BudgetExhausted, ModelGateway
from pipeline_review import SEMANTIC_LIMITATIONS, ReviewFinding, ReviewResult, blocking_findings, request_review
from pipeline_checks import validate_extra_page, validate_scripture_copy
from pipeline_correction import (
    CorrectionRefused,
    apply_correction,
    choose_finding,
    new_blocking_issue,
    same_problem,
)
from pipeline_knowledge import (
    ACCEPTED as GLOSSARY_ACCEPTED,
    TERMINOLOGY,
    TrustedKnowledge,
    volume9_trusted_knowledge,
)
from pipeline_retrieval import RetrievalResult, retrieve
from pipeline_translation import (
    SCRIPTURE_DATABASE_ROUTE,
    PageRequest,
    TranslationProposal,
    WorkflowConfig,
    propose_translation,
    unresolved_in_text,
)


WORKFLOW_VERSION = "1"
DRY_RUN_DIR = PROJECT_ROOT / "data" / "output" / "pipeline_dry_run"
LIVE_DIR = PROJECT_ROOT / "data" / "output" / "pipeline_live"

Handler = Callable[[str, str, str], str]

_SAFE_PAGE = re.compile(r"[^A-Za-z0-9_.-]+")
_PRESERVE = (
    "src/extra_page_shelf.py",
    "src/contents_glossary.py",
    "src/page_classifier.py",
    "src/translation_validator.py",
    "src/bilara_mapper.py",
    "src/bilara_volumes.py",
    "src/volume9_dataset.py",
    "data/output/v9_english/volume9_freeze.json",
)


def run_page(
    page: PageRequest,
    knowledge: TrustedKnowledge,
    gateway: ModelGateway | None,
    config: WorkflowConfig,
    *,
    scripture_segments: Mapping[str, str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one page and return an audit record. Optional write refuses protected paths."""
    started = _now()
    before = knowledge.fingerprint()
    retrieval = None if page.page_classification == CANONICAL else retrieve(knowledge, page.source_text)
    try:
        proposal = propose_translation(page, retrieval, gateway, config, scripture_segments)
    except (GeminiCallError, BudgetExhausted) as exc:
        record = _transport_failure_record(page, knowledge, config, gateway, before, started, exc)
        if output_dir is not None:
            record["audit_path"] = str(write_audit(record, output_dir))
        return record
    record = _assemble(
        page,
        knowledge,
        proposal,
        retrieval,
        gateway,
        config,
        before,
        started,
        scripture_segments=None if scripture_segments is None else tuple(scripture_segments.items()),
    )
    if output_dir is not None:
        record["audit_path"] = str(write_audit(record, output_dir))
    return record


def write_audit(record: Mapping[str, Any], directory: Path) -> Path:
    """Write one new audit file. An existing file is left in place."""
    assert_output_allowed(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = record.get("audit_name") or record["page_id"]
    filename = _SAFE_PAGE.sub("_", str(name)) + ".json"
    path = directory / filename
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    text = redact_known_secrets(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    path.write_text(text, encoding="utf-8")
    return path


def assert_output_allowed(directory: Path) -> None:
    """Refuse protected artifacts, Volume 9 outputs, and the real English folder."""
    resolved = directory.resolve()
    root = PROJECT_ROOT.resolve()
    output = root / "data" / "output"
    allowed_dirs = (DRY_RUN_DIR.resolve(), LIVE_DIR.resolve())
    if resolved == output:
        raise ValueError("Refusing to write the data/output directory")
    blocked = [
        output / "v9_english",
        output / "english",
        output / "experiments",
        output / "gemini_tests",
        output / "context_tests",
        output / "request_json_files",
        output / "translation_json_files",
        output / "translation_text_files",
        output / "translation_pdf_files",
        root / "data" / "bilara",
    ]
    for item in blocked:
        item = item.resolve()
        if resolved == item or item in resolved.parents or resolved in item.parents:
            raise ValueError(f"Refusing to write {directory} because it overlaps {item}")
    for protected in PROTECTED_PATHS:
        item = protected.resolve()
        if resolved == item or item in resolved.parents or resolved in item.parents:
            raise ValueError(f"Refusing to write {directory} because it overlaps {protected}")
    if resolved == output or output in resolved.parents:
        if not any(resolved == item or item in resolved.parents for item in allowed_dirs):
            raise ValueError(
                "Workflow audits under data/output must use "
                "data/output/pipeline_dry_run or data/output/pipeline_live"
            )


def run_dry_run(output_dir: Path) -> dict[str, Any]:
    """Run the synthetic success and failure cases. No live model is configured."""
    before = _preservation_hashes()
    clean = run_page(
        _clean_page(),
        _fixture_knowledge(),
        ModelGateway(mode="mock", handler=_clean_handler),
        WorkflowConfig(),
        output_dir=output_dir,
    )
    uncertain = run_page(
        _uncertain_page(),
        TrustedKnowledge(),
        ModelGateway(mode="mock", handler=_uncertain_handler),
        WorkflowConfig(),
        output_dir=output_dir,
    )
    persistent = run_page(
        _persistent_page(),
        _fixture_knowledge(),
        ModelGateway(mode="mock", handler=_persistent_handler),
        WorkflowConfig(max_corrections=2),
        output_dir=output_dir,
    )
    after = _preservation_hashes()
    summary = {
        "workflow_version": WORKFLOW_VERSION,
        "live_model_called": False,
        "network_requested": False,
        "proves_translation_accuracy": False,
        "clean_page_status": clean["status"],
        "clean_page_reason": clean["status_reason"],
        "uncertain_page_status": uncertain["status"],
        "persistent_page_status": persistent["status"],
        "persistent_stopped_reason": persistent["stopped_reason"],
        "original_raw_responses_preserved": _raw_preserved(clean) and _raw_preserved(persistent),
        "preservation_unchanged": before == after,
        "retrieval_probes": _retrieval_probes(),
        "records": [clean["page_id"], uncertain["page_id"], persistent["page_id"]],
    }
    path = write_audit({**summary, "page_id": "summary"}, output_dir)
    summary["summary_path"] = str(path)
    return summary


def _assemble(
    page: PageRequest,
    knowledge: TrustedKnowledge,
    proposal: TranslationProposal,
    retrieval: RetrievalResult | None,
    gateway: ModelGateway | None,
    config: WorkflowConfig,
    before: tuple[tuple[str, str, str, bool], ...],
    started: str,
    scripture_segments: tuple[tuple[str, str], ...] | None = None,
) -> dict[str, Any]:
    revisions = [
        {
            "revision": 0,
            "kind": "translation",
            "english": proposal.english,
            "raw_response": proposal.raw_response,
            "issue_id": None,
        }
    ]
    raw_responses: list[dict[str, Any]] = []
    if proposal.raw_response is not None:
        raw_responses.append({"purpose": "translation", "revision": 0, "body": proposal.raw_response})
    reviews: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    corrections: list[dict[str, Any]] = []
    stopped = ""
    addressed: ReviewFinding | None = None
    previous: tuple[ReviewFinding, ...] = ()
    current = proposal
    attempt = 0
    scripture = proposal.route == SCRIPTURE_DATABASE_ROUTE

    while True:
        unresolved = _unresolved_terms(current)
        referenced = tuple(item["issue_id"] for item in corrections)
        issue_ids = tuple(finding["issue_id"] for review in reviews for finding in review["findings"])
        validation = _validate(
            page,
            current,
            retrieval,
            unresolved,
            before == knowledge.fingerprint(),
            tuple(item["revision"] for item in revisions),
            issue_ids,
            referenced,
            scripture_segments=scripture_segments or (),
        )
        if gateway is None:
            raise ValueError("Review needs a model gateway. No network request was sent.")
        validations.append(_validation_dict(validation))
        try:
            review = request_review(
                page,
                current,
                retrieval,
                gateway,
                reviewer_model_id=config.reviewer_model_id,
                translator_model_id=config.translator_model_id,
            )
        except (GeminiCallError, BudgetExhausted) as exc:
            reviews.append(_failed_review(config, exc))
            raw_responses.append(
                {"purpose": "review", "revision": revisions[-1]["revision"], "body": str(exc)}
            )
            stopped = f"The review call failed ({getattr(exc, 'kind', 'budget')}). Automatic correction stopped."
            break
        reviews.append(_review_dict(review))
        raw_responses.append({"purpose": "review", "revision": revisions[-1]["revision"], "body": review.raw_response})
        blocking = blocking_findings(review.findings)
        if scripture:
            if review.uncertain or blocking or validation.status != "passed":
                stopped = (
                    "Scripture database English was not rewritten. "
                    "Review or validation did not clear it."
                )
            break
        if review.uncertain:
            stopped = "The reviewer is uncertain."
            break
        if addressed is not None and same_problem(addressed, review.findings):
            stopped = "The same problem persisted after correction."
            break
        if previous and new_blocking_issue(previous, review.findings):
            stopped = "The correction introduced a new blocking issue."
            break
        if not blocking and validation.status == "passed":
            break
        if not blocking:
            stopped = "Deterministic validation failed and no targeted review finding could be corrected."
            break
        if attempt >= config.max_corrections:
            stopped = "The correction retry limit was reached."
            break
        finding = choose_finding(review.findings, page.source_text, current.english)
        if finding is None:
            stopped = "No smaller source passage could be corrected without rewriting the page."
            break
        try:
            corrected = apply_correction(
                source_text=page.source_text,
                english=current.english,
                finding=finding,
                retrieval=retrieval,
                gateway=gateway,
                model_id=config.translator_model_id,
            )
        except CorrectionRefused as exc:
            stopped = str(exc)
            break
        except (GeminiCallError, BudgetExhausted) as exc:
            stopped = f"The correction call failed ({getattr(exc, 'kind', 'budget')}). Automatic correction stopped."
            break
        revisions.append(
            {
                "revision": len(revisions),
                "kind": "correction",
                "english": corrected.english,
                "raw_response": corrected.raw_response,
                "issue_id": corrected.issue_id,
            }
        )
        raw_responses.append(
            {
                "purpose": "correction",
                "revision": revisions[-1]["revision"],
                "body": corrected.raw_response,
            }
        )
        corrections.append(
            {
                "issue_id": corrected.issue_id,
                "source_excerpt": corrected.source_excerpt,
                "english_excerpt": corrected.english_excerpt,
                "prompt_version": corrected.prompt_version,
            }
        )
        current = replace(current, english=corrected.english)
        addressed = finding
        previous = review.findings
        attempt += 1

    glossary_stable = before == knowledge.fingerprint()
    if not glossary_stable:
        raise RuntimeError("The workflow changed the trusted store")
    state = ReviewState(
        validation_passed=validations[-1]["status"] == "passed",
        review_completed=True,
        uncertain=reviews[-1]["uncertain"],
        blocking_findings=sum(
            1
            for finding in reviews[-1]["findings"]
            if finding["severity"] in {"severe", "moderate"} or finding["evidence_missing"]
        ),
        unresolved_terms=len(_unresolved_terms(current)),
        stopped_reason=stopped,
        model_reported_confidence=current.model_reported_confidence,
    )
    decision = decide(
        state,
        policy=config.acceptance_policy,
        automated_acceptance_authorized=config.automated_acceptance_authorized,
    )
    if scripture and decision.status == ACCEPTED:
        decision = _withhold_scripture(decision)
    history = list(transition_history(decision))
    return {
        "workflow_version": WORKFLOW_VERSION,
        "document_id": page.document_id,
        "page_id": page.page_id,
        "page_classification": page.page_classification,
        "source_sha256": hashlib.sha256(page.source_text.encode("utf-8")).hexdigest(),
        "source_text": page.source_text,
        "structural_metadata": dict(page.structural_metadata),
        "route": proposal.route,
        "retrieval": None if retrieval is None else _retrieval_dict(retrieval),
        "model": {
            "provider": config.provider,
            "mode": config.mode,
            "translator_model_id": config.translator_model_id,
            "reviewer_model_id": config.reviewer_model_id,
            "same_model_for_translation_and_review": reviews[-1]["same_model_as_translator"],
            "prompt_version": proposal.prompt_version,
            "review_prompt_version": reviews[-1]["prompt_version"],
            "live_models_authorized": config.live_models_authorized,
            "live_call_attempted": bool(gateway is not None and gateway.mode == "live" and gateway.call_log),
            "network_requested": False if gateway is None else gateway.network_requested,
            "same_model_is_not_independent_review": reviews[-1]["same_model_as_translator"],
        },
        "call_log": [] if gateway is None else list(gateway.call_log),
        "raw_responses": raw_responses,
        "revisions": revisions,
        "review_findings": reviews[-1]["findings"],
        "review_history": reviews,
        "validation_results": validations[-1],
        "validation_history": validations,
        "correction_history": corrections,
        "retry_count": attempt,
        "stopped_reason": stopped,
        "status": decision.status,
        "status_reason": decision.reason,
        "status_history": history,
        "acceptance": _acceptance_dict(decision),
        "gates": [_gate_dict(gate) for gate in decision.gates],
        "model_reported_confidence": current.model_reported_confidence,
        "confidence_used_as_evidence": False,
        "knowledge_mutated": False,
        "database_modified": proposal.database_modified,
        "certifies_scholarly_accuracy": False,
        "certifies_semantic_accuracy": False,
        "semantic_limitations": reviews[-1]["semantic_limitations"],
        "started_at": started,
        "finished_at": _now(),
    }


def _validate(
    page: PageRequest,
    proposal: TranslationProposal,
    retrieval: RetrievalResult | None,
    unresolved: tuple[str, ...],
    glossary_stable: bool,
    revision_numbers: tuple[int, ...],
    issue_ids: tuple[str, ...],
    referenced: tuple[str, ...],
    scripture_segments: tuple[tuple[str, str], ...] = (),
):
    tokens = page.structural_metadata.get("exact_tokens", ())
    exact_tokens = tuple(tokens) if isinstance(tokens, (tuple, list)) else ()
    if proposal.route == SCRIPTURE_DATABASE_ROUTE:
        return validate_scripture_copy(
            document_id=proposal.document_id,
            page_id=proposal.page_id,
            expected_document_id=page.document_id,
            expected_page_id=page.page_id,
            model_called=proposal.model_called,
            database_modified=proposal.database_modified,
            english=proposal.english,
            segments=scripture_segments,
        )
    terms = ()
    if retrieval is not None:
        terms = tuple((item.thai, item.english) for item in retrieval.authoritative)
    return validate_extra_page(
        source_text=page.source_text,
        english=proposal.english,
        document_id=proposal.document_id,
        page_id=proposal.page_id,
        expected_document_id=page.document_id,
        expected_page_id=page.page_id,
        unresolved_terms=unresolved,
        authoritative_terms=terms,
        exact_tokens=exact_tokens,
        glossary_stable=glossary_stable,
        revision_numbers=revision_numbers,
        issue_ids=issue_ids,
        referenced_issue_ids=referenced,
    )


def _unresolved_terms(proposal: TranslationProposal) -> tuple[str, ...]:
    return tuple(dict.fromkeys(proposal.unresolved_terms + unresolved_in_text(proposal.english)))


def _transport_failure_record(
    page: PageRequest,
    knowledge: TrustedKnowledge,
    config: WorkflowConfig,
    gateway: ModelGateway | None,
    before: tuple[tuple[str, str, str, bool], ...],
    started: str,
    exc: BaseException,
) -> dict[str, Any]:
    """Record a transport failure. No English is invented and nothing is accepted."""
    if knowledge.fingerprint() != before:
        raise RuntimeError("The workflow changed the trusted store")
    reason = str(exc)
    decision = decide(
        ReviewState(
            validation_passed=False,
            review_completed=False,
            uncertain=True,
            blocking_findings=0,
            unresolved_terms=0,
            stopped_reason=reason,
        ),
        policy=config.acceptance_policy,
        automated_acceptance_authorized=False,
    )
    return {
        "workflow_version": WORKFLOW_VERSION,
        "document_id": page.document_id,
        "page_id": page.page_id,
        "page_classification": page.page_classification,
        "source_sha256": hashlib.sha256(page.source_text.encode("utf-8")).hexdigest(),
        "source_text": page.source_text,
        "route": "transport_failure",
        "raw_responses": [],
        "revisions": [],
        "review_findings": [],
        "review_history": [],
        "validation_results": {"status": "failed", "establishes_semantic_completeness": False, "checks": []},
        "validation_history": [],
        "correction_history": [],
        "retry_count": 0,
        "stopped_reason": reason,
        "status": decision.status,
        "status_reason": decision.reason,
        "status_history": list(transition_history(decision)),
        "acceptance": _acceptance_dict(decision),
        "call_log": [] if gateway is None else list(gateway.call_log),
        "model": {
            "provider": config.provider,
            "mode": config.mode,
            "translator_model_id": config.translator_model_id,
            "reviewer_model_id": config.reviewer_model_id,
            "same_model_for_translation_and_review": config.translator_model_id == config.reviewer_model_id,
            "live_models_authorized": config.live_models_authorized,
            "live_call_attempted": bool(gateway is not None and gateway.mode == "live" and gateway.call_log),
            "network_requested": False if gateway is None else gateway.network_requested,
        },
        "knowledge_mutated": False,
        "database_modified": False,
        "certifies_scholarly_accuracy": False,
        "certifies_semantic_accuracy": False,
        "confidence_used_as_evidence": False,
        "started_at": started,
        "finished_at": _now(),
    }


def _failed_review(config: WorkflowConfig, exc: BaseException) -> dict[str, Any]:
    return {
        "raw_response": str(exc),
        "findings": [],
        "uncertain": True,
        "model_reported_confidence": None,
        "confidence_ignored": True,
        "reviewer_model_id": config.reviewer_model_id,
        "same_model_as_translator": config.reviewer_model_id == config.translator_model_id,
        "prompt_version": "review-v1",
        "semantic_limitations": list(SEMANTIC_LIMITATIONS),
        "parse_error": str(exc),
    }


def _withhold_scripture(decision: Decision) -> Decision:
    return Decision(
        status=AI_REVIEWED,
        reason=(
            "This workflow does not approve scripture database translations. "
            "The existing database text was left as it was."
        ),
        gates=decision.gates,
        acceptance_basis=None,
        certifies_scholarly_accuracy=False,
        certifies_semantic_accuracy=False,
        human_approval="absent",
        policy=decision.policy,
        via_policy=False,
    )


def _fixture_knowledge() -> TrustedKnowledge:
    knowledge = TrustedKnowledge()
    knowledge.add_glossary(
        "ภิกษุ",
        "bhikkhu",
        entry_type=TERMINOLOGY,
        source_reference="synthetic acceptance record for the dry-run fixture",
        acceptance_status=GLOSSARY_ACCEPTED,
        accepted=True,
        accepted_at="2026-01-01T00:00:00+00:00",
        context_notes="Synthetic fixture. This is not a scholarly acceptance of a Tipitaka page.",
        provenance_clear=True,
    )
    knowledge.add_example(
        "คำนำของหนังสือ",
        "introduction to the book",
        source_page="synthetic-example",
        document_type="front_matter",
        acceptance_status=GLOSSARY_ACCEPTED,
        accepted=True,
        terminology_refs=(),
        structure_notes="One short heading. Not a translated page.",
        accepted_at="2026-01-01T00:00:00+00:00",
        provenance_clear=True,
        source_reference="synthetic example acceptance for the dry-run fixture",
    )
    return knowledge


def _clean_page() -> PageRequest:
    return PageRequest(
        document_id="synthetic-fixture",
        page_id="clean-1",
        page_classification="front matter / preface / editorial material",
        source_text="คำนำของหนังสือ\nภิกษุ ๓ รูปอยู่ในสวน",
        structural_metadata={"headings": ["คำนำของหนังสือ"], "exact_tokens": []},
    )


def _uncertain_page() -> PageRequest:
    return PageRequest(
        document_id="synthetic-fixture",
        page_id="uncertain-1",
        page_classification="front matter / preface / editorial material",
        source_text="ไม่ไป",
        structural_metadata={},
    )


def _persistent_page() -> PageRequest:
    return PageRequest(
        document_id="synthetic-fixture",
        page_id="persistent-1",
        page_classification="front matter / preface / editorial material",
        source_text="คำนำของหนังสือ\nภิกษุ ๓ รูปอยู่ในสวน",
        structural_metadata={"headings": ["คำนำของหนังสือ"], "exact_tokens": []},
    )


def _clean_handler(purpose: str, model_id: str, prompt: str) -> str:
    del model_id
    if purpose == "translation":
        return json.dumps(
            {
                "english": "Introduction to the book.\nThe count was left out.",
                "unresolved_terms": [],
                "investigation_notes": [],
                "confidence": 0.99,
            },
            ensure_ascii=False,
        )
    if purpose == "review":
        english = _between(prompt, "<<<CURRENT ENGLISH>>>", "<<<END CURRENT ENGLISH>>>")
        if re.search(r"\bthree\b", english, re.IGNORECASE) or "3" in english:
            return json.dumps({"findings": [], "uncertain": False, "confidence": 0.99})
        return json.dumps(
            {
                "findings": [
                    {
                        "issue_id": "issue-count",
                        "category": "completeness",
                        "source_excerpt": "ภิกษุ ๓ รูปอยู่ในสวน",
                        "english_excerpt": "The count was left out.",
                        "explanation": "The source line gives a count of three. The English line does not.",
                        "severity": "severe",
                        "support_refs": ["synthetic fixture"],
                        "mechanically_verifiable": True,
                        "requires_linguistic_interpretation": False,
                        "proposed_correction": "Three bhikkhus are in the grove.",
                    }
                ],
                "uncertain": False,
                "confidence": 0.99,
            },
            ensure_ascii=False,
        )
    if purpose == "correction":
        return json.dumps({"replacement": "Three bhikkhus are in the grove.", "confidence": 0.99})
    raise ValueError(f"Unexpected purpose {purpose}")


def _uncertain_handler(purpose: str, model_id: str, prompt: str) -> str:
    del model_id, prompt
    if purpose == "translation":
        return json.dumps(
            {
                "english": "He goes.",
                "unresolved_terms": [],
                "investigation_notes": ["The negation could not be read with confidence."],
                "confidence": 0.99,
            },
            ensure_ascii=False,
        )
    if purpose == "review":
        return json.dumps(
            {
                "findings": [
                    {
                        "issue_id": "issue-negation",
                        "category": "uncertainty",
                        "source_excerpt": "ไม่ไป",
                        "english_excerpt": "He goes.",
                        "explanation": "The reviewer cannot reliably interpret the negation in this source.",
                        "severity": "uncertain",
                        "support_refs": [],
                        "mechanically_verifiable": False,
                        "requires_linguistic_interpretation": True,
                        "proposed_correction": None,
                    }
                ],
                "uncertain": True,
                "confidence": 0.2,
            },
            ensure_ascii=False,
        )
    raise ValueError("The uncertain case must not request a correction")


def _persistent_handler(purpose: str, model_id: str, prompt: str) -> str:
    if purpose == "translation":
        return _clean_handler("translation", model_id, prompt)
    if purpose == "review":
        english = _between(prompt, "<<<CURRENT ENGLISH>>>", "<<<END CURRENT ENGLISH>>>")
        second = [line.strip() for line in english.splitlines() if line.strip()][-1]
        if re.search(r"\bthree\b", english, re.IGNORECASE) or "3" in english:
            return json.dumps({"findings": [], "uncertain": False})
        return json.dumps(
            {
                "findings": [
                    {
                        "issue_id": "issue-count",
                        "category": "completeness",
                        "source_excerpt": "ภิกษุ ๓ รูปอยู่ในสวน",
                        "english_excerpt": second,
                        "explanation": "The source line gives a count of three. The English line does not.",
                        "severity": "severe",
                        "support_refs": ["synthetic fixture"],
                        "mechanically_verifiable": True,
                        "requires_linguistic_interpretation": False,
                        "proposed_correction": "Three bhikkhus are in the grove.",
                    }
                ],
                "uncertain": False,
            },
            ensure_ascii=False,
        )
    if purpose == "correction":
        return json.dumps({"replacement": "A group remains."})
    raise ValueError(f"Unexpected purpose {purpose}")


def _retrieval_probes() -> dict[str, Any]:
    knowledge = volume9_trusted_knowledge()
    knowledge.add_glossary(
        "ดัชนีร่าง",
        "draft index",
        entry_type=TERMINOLOGY,
        source_reference="unit fixture",
        acceptance_status="draft",
        accepted=False,
        provenance_clear=False,
        investigation_reason="This row is an unaccepted draft.",
    )
    exact = knowledge.lookup("มูลเหตุที่")
    near = knowledge.lookup("ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ")
    different = knowledge.lookup("คณะกรรมการ")
    draft = knowledge.lookup("ดัชนีร่าง")
    return {
        "exact_approved": exact.approved_match,
        "exact_english": None if exact.authoritative is None else exact.authoritative.english,
        "exact_accepted_at": None if exact.authoritative is None else exact.authoritative.accepted_at,
        "near_approved_match": near.approved_match,
        "near_statement": near.statement,
        "near_is_reminder": bool(near.reminders) and all(item.match == "similar" for item in near.reminders),
        "different_statement": different.statement,
        "draft_approved_match": draft.approved_match,
        "draft_reminders": len(draft.reminders),
    }


def _raw_preserved(record: Mapping[str, Any]) -> bool:
    original = record["revisions"][0]["raw_response"]
    return any(item["purpose"] == "translation" and item["body"] == original for item in record["raw_responses"])


def _preservation_hashes() -> dict[str, str | None]:
    hashes: dict[str, str | None] = {}
    for relative in _PRESERVE:
        path = PROJECT_ROOT / relative
        if not path.is_file():
            hashes[relative] = None
            continue
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _between(text: str, start: str, end: str) -> str:
    left = text.find(start)
    right = text.find(end, left + len(start))
    if left < 0 or right < 0:
        return ""
    return text[left + len(start) : right]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _retrieval_dict(retrieval: RetrievalResult) -> dict[str, Any]:
    return {
        "authoritative": [_item_dict(item) for item in retrieval.authoritative],
        "examples": [_item_dict(item) for item in retrieval.examples],
        "reminders": [_item_dict(item) for item in retrieval.reminders],
        "investigation": [_item_dict(item) for item in retrieval.investigation],
        "no_approved_entry": retrieval.no_approved_entry,
        "certifies_sentence_meaning": False,
    }


def _item_dict(item: Any) -> dict[str, Any]:
    return {
        "thai": item.thai,
        "english": item.english,
        "role": item.role,
        "match": item.match,
        "acceptance_status": item.acceptance_status,
        "source_reference": item.source_reference,
        "authoritative": item.authoritative,
        "investigation_required": item.investigation_required,
        "provenance_clear": item.provenance_clear,
        "accepted_at": item.accepted_at,
        "entry_type": item.entry_type,
        "semantic_similarity_used": item.semantic_similarity_used,
        "certifies_sentence_meaning": False,
    }


def _review_dict(review: ReviewResult) -> dict[str, Any]:
    return {
        "raw_response": review.raw_response,
        "findings": [
            {
                "issue_id": item.issue_id,
                "category": item.category,
                "source_excerpt": item.source_excerpt,
                "english_excerpt": item.english_excerpt,
                "explanation": item.explanation,
                "severity": item.severity,
                "support_refs": list(item.support_refs),
                "mechanically_verifiable": item.mechanically_verifiable,
                "requires_linguistic_interpretation": item.requires_linguistic_interpretation,
                "proposed_correction": item.proposed_correction,
                "evidence_missing": item.evidence_missing,
            }
            for item in review.findings
        ],
        "uncertain": review.uncertain,
        "model_reported_confidence": review.model_reported_confidence,
        "confidence_ignored": True,
        "reviewer_model_id": review.reviewer_model_id,
        "same_model_as_translator": review.same_model_as_translator,
        "prompt_version": review.prompt_version,
        "semantic_limitations": list(review.semantic_limitations),
        "parse_error": review.parse_error,
    }


def _validation_dict(report: Any) -> dict[str, Any]:
    return {
        "status": report.status,
        "establishes_semantic_completeness": False,
        "checks": [
            {
                "code": item.code,
                "status": item.status,
                "detail": item.detail,
                "limitation": item.limitation,
                "mechanically_verifiable": item.mechanically_verifiable,
            }
            for item in report.checks
        ],
    }


def _acceptance_dict(decision: Decision) -> dict[str, Any]:
    return {
        "basis": decision.acceptance_basis,
        "policy": decision.policy,
        "human_approval": decision.human_approval,
        "certifies_scholarly_accuracy": False,
        "certifies_semantic_accuracy": False,
    }


def _gate_dict(gate: Any) -> dict[str, Any]:
    return {"code": gate.code, "passed": gate.passed, "detail": gate.detail}


def main(argv: list[str] | None = None) -> int:
    """Dry-run stays local. live-run calls Gemini only with --authorize-live."""
    parser = argparse.ArgumentParser(description="Run the translation workflow.")
    parser.add_argument("command", choices=("dry-run", "live-plan", "live-run"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pages", default="")
    parser.add_argument("--authorize-live", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-calls", type=int, default=6)
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--max-corrections", type=int, default=2)
    parser.add_argument("--translator-model", default=None)
    parser.add_argument("--reviewer-model", default=None)
    parser.add_argument("--extracted", type=Path, default=None)
    parser.add_argument("--classification", type=Path, default=None)
    parser.add_argument("--document-id", default="volume-9")
    args = parser.parse_args(argv)
    if args.command != "dry-run":
        from pipeline_live import run_live_command

        return run_live_command(args)
    summary = run_dry_run(args.output or DRY_RUN_DIR)
    print(json.dumps({key: summary[key] for key in (
        "clean_page_status",
        "uncertain_page_status",
        "persistent_page_status",
        "network_requested",
        "proves_translation_accuracy",
        "preservation_unchanged",
        "summary_path",
    )}, ensure_ascii=False, indent=2))
    ok = (
        summary["clean_page_status"] == AI_REVIEWED
        and summary["uncertain_page_status"] == "needs_review"
        and summary["persistent_page_status"] == "needs_review"
        and summary["network_requested"] is False
        and summary["preservation_unchanged"] is True
        and summary["proves_translation_accuracy"] is False
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

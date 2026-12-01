"""Controlled live-test runner.

A live run needs ``mode=live``, ``live_models_authorized=True``, and
``authorize=True`` on this function. A configured API key is not any of
those. Missing authorization raises before a transport is constructed.

The runner accepts explicit page ids. It refuses an empty selection, a
whole-book token, a page range, and a selection that covers the catalog.
It does not approve translations and it does not edit the trusted shelf.
Scripture pages are recorded without a model call.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from page_classifier import CANONICAL
from pipeline_gemini import DEFAULT_MODEL_ID
from pipeline_knowledge import TrustedKnowledge
from pipeline_models import LIVE, BudgetExhausted, ModelCallRefused, ModelGateway
from pipeline_translation import PageRequest, WorkflowConfig
from translation_workflow import LIVE_DIR, run_page, write_audit


_WHOLE_BOOK = frozenset(
    {
        "all",
        "*",
        "book",
        "volume",
        "volume9",
        "volume-9",
        "volume_9",
        "everything",
    }
)
_RANGE = re.compile(r"^\d+\s*-\s*\d+$")
_SAFE_PAGE = re.compile(r"[^A-Za-z0-9_.-]+")


class LiveScopeRefused(ValueError):
    """The requested pages are not a narrow live test."""


def calls_per_extra_page(max_corrections: int) -> int:
    """Worst case: translation, review, then each correction plus its review."""
    if max_corrections < 0:
        raise ValueError("max_corrections cannot be negative")
    return 2 + max_corrections * 2


def normalize_page_ids(page_ids: Sequence[str]) -> tuple[str, ...]:
    """Return the selected ids or refuse an empty, ranged, or whole-book request."""
    if isinstance(page_ids, str):
        raise LiveScopeRefused("Page ids must be a list. A single string is not a selection.")
    cleaned: list[str] = []
    for item in page_ids:
        text = str(item).strip()
        if not text:
            raise LiveScopeRefused("A page id is empty.")
        if text.lower() in _WHOLE_BOOK:
            raise LiveScopeRefused("The live test interface does not translate the whole book.")
        if _RANGE.fullmatch(text):
            raise LiveScopeRefused("A page range is not an explicit page selection.")
        cleaned.append(text)
    if not cleaned:
        raise LiveScopeRefused("Select at least one page.")
    if len(cleaned) != len(set(cleaned)):
        raise LiveScopeRefused("A page id was repeated.")
    return tuple(cleaned)


def plan_live_pages(
    page_ids: Sequence[str],
    *,
    max_pages: int = 1,
    max_corrections: int = 2,
    max_calls: int | None = None,
    scripture_ids: Sequence[str] = (),
    catalog_size: int | None = None,
    output_dir: Path | None = None,
    translator_model_id: str = DEFAULT_MODEL_ID,
    reviewer_model_id: str = DEFAULT_MODEL_ID,
    force: bool = False,
) -> dict[str, Any]:
    """Describe a live test. This function does not construct a client."""
    if max_pages < 1:
        raise LiveScopeRefused("max_pages must be at least 1.")
    selected = normalize_page_ids(page_ids)
    if len(selected) > max_pages:
        raise LiveScopeRefused(
            f"This live test allows {max_pages} page(s). {len(selected)} were selected."
        )
    if catalog_size is not None and catalog_size > 1 and len(selected) >= catalog_size:
        raise LiveScopeRefused(
            "The selection covers the whole catalog. The live test will not run it."
        )
    already = []
    if output_dir is not None:
        already = [item for item in selected if audit_path(output_dir, item).is_file()]
    scripture = set(scripture_ids)
    chargeable = selected if force else tuple(item for item in selected if item not in set(already))
    per_page = calls_per_extra_page(max_corrections)
    estimated = sum(0 if item in scripture else per_page for item in chargeable)
    if max_calls is not None and estimated > max_calls:
        raise BudgetExhausted(
            f"The estimated {estimated} calls exceed the budget of {max_calls}. No request was sent."
        )
    same_model = translator_model_id == reviewer_model_id
    return {
        "pages": list(selected),
        "translator_model_id": translator_model_id,
        "reviewer_model_id": reviewer_model_id,
        "same_model_for_translation_and_review": same_model,
        "same_model_note": (
            "These calls use the same model id. Different prompts do not make the review independent."
            if same_model
            else "The translator and reviewer model ids differ. That still does not prove an independent reading."
        ),
        "estimated_calls": estimated,
        "max_calls": max_calls,
        "max_corrections": max_corrections,
        "already_audited": already,
        "pages_to_call": [item for item in chargeable if item not in scripture],
        "network_requested": False,
        "proves_translation_accuracy": False,
    }


def execute_live_run(
    pages: Sequence[PageRequest],
    knowledge: TrustedKnowledge,
    config: WorkflowConfig,
    output_dir: Path,
    *,
    authorize: bool,
    transport: Any = None,
    force: bool = False,
    max_pages: int = 1,
    max_calls: int | None = None,
    catalog_size: int | None = None,
) -> dict[str, Any]:
    """Run the authorized pages. The trusted shelf is not modified.

    ``transport=None`` builds the real Gemini client only after the scope
    checks pass and at least one extra page still needs a call. Tests pass
    a fake transport and never reach that branch.
    """
    if not authorize or config.mode != LIVE or not config.live_models_authorized:
        raise ModelCallRefused(
            "Live execution needs --authorize-live, mode=live, and live_models_authorized. "
            "No network request was sent."
        )
    before = knowledge.fingerprint()
    scripture_ids = tuple(page.page_id for page in pages if page.page_classification == CANONICAL)
    plan = plan_live_pages(
        [page.page_id for page in pages],
        max_pages=max_pages,
        max_corrections=config.max_corrections,
        max_calls=max_calls,
        scripture_ids=scripture_ids,
        catalog_size=catalog_size,
        output_dir=output_dir,
        translator_model_id=config.translator_model_id,
        reviewer_model_id=config.reviewer_model_id,
        force=force,
    )
    safe = replace(
        config,
        mode=LIVE,
        live_models_authorized=True,
        acceptance_policy="human_required",
        automated_acceptance_authorized=False,
        scripture_model_translation_authorized=False,
        provider="gemini",
    )
    pending = []
    records: list[dict[str, Any]] = []
    for page in pages:
        path = audit_path(output_dir, page.page_id)
        if path.is_file() and not force:
            records.append(
                {
                    "page_id": page.page_id,
                    "status": "skipped_existing",
                    "model_called": False,
                    "audit_path": str(path),
                    "network_requested": False,
                }
            )
            continue
        pending.append(page)
    needs_model = any(page.page_classification != CANONICAL for page in pending)
    gateway = None
    if needs_model:
        if transport is None:
            transport = _authorized_gemini_transport()
        gateway = ModelGateway(
            mode=LIVE,
            live_models_authorized=True,
            transport=transport,
            max_calls=max_calls,
        )
    for page in pending:
        path = audit_path(output_dir, page.page_id)
        audit_name = next_audit_name(output_dir, page.page_id) if path.is_file() else page.page_id
        if page.page_classification == CANONICAL:
            record = _scripture_hold(page, safe)
        else:
            if gateway is None:
                raise ModelCallRefused("No transport is available. No network request was sent.")
            record = run_page(page, knowledge, gateway, safe, output_dir=None)
        record["audit_name"] = audit_name
        record["audit_path"] = str(write_audit(record, output_dir))
        records.append(record)
    if knowledge.fingerprint() != before:
        raise RuntimeError("The live run changed the trusted store")
    return {
        "plan": plan,
        "records": records,
        "network_requested": bool(gateway is not None and gateway.network_requested),
        "call_log": [] if gateway is None else list(gateway.call_log),
        "knowledge_mutated": False,
        "approved": False,
        "proves_translation_accuracy": False,
    }


def load_selected_pages(
    page_ids: Sequence[str],
    extracted_path: Path,
    classification_path: Path,
    *,
    document_id: str,
) -> tuple[tuple[PageRequest, ...], int]:
    """Load only the named pages. Returns those pages and the catalog size."""
    selected = normalize_page_ids(page_ids)
    extracted = json.loads(extracted_path.read_text(encoding="utf-8"))
    classification = json.loads(classification_path.read_text(encoding="utf-8"))
    if not isinstance(extracted, list):
        raise LiveScopeRefused("Extracted pages must be a list.")
    by_page: dict[int, str] = {}
    for item in extracted:
        if isinstance(item, Mapping) and "page" in item:
            by_page[int(item["page"])] = str(item.get("text") or "")
    results = classification.get("results", []) if isinstance(classification, Mapping) else []
    categories = {
        int(item["pdf_page"]): str(item["category"])
        for item in results
        if isinstance(item, Mapping) and "pdf_page" in item
    }
    pages: list[PageRequest] = []
    for page_id in selected:
        if not page_id.isdigit():
            raise LiveScopeRefused(f"Page id {page_id} is not a PDF page number in this loader.")
        number = int(page_id)
        if number not in by_page:
            raise LiveScopeRefused(f"Page {page_id} is not in the extracted pages.")
        pages.append(
            PageRequest(
                document_id=document_id,
                page_id=page_id,
                page_classification=categories.get(number, "other / unknown"),
                source_text=by_page[number],
                structural_metadata={"pdf_page": number},
            )
        )
    return tuple(pages), len(by_page)


def resolve_model_ids(translator: str | None, reviewer: str | None) -> tuple[str, str]:
    """Use explicit ids, then environment ids, then the repository default."""
    translator_id = (translator or os.environ.get("GEMINI_TRANSLATOR_MODEL", "")).strip() or DEFAULT_MODEL_ID
    reviewer_id = (reviewer or os.environ.get("GEMINI_REVIEWER_MODEL", "")).strip() or translator_id
    return translator_id, reviewer_id


def audit_path(directory: Path, page_id: str) -> Path:
    return directory / (_SAFE_PAGE.sub("_", str(page_id)) + ".json")


def next_audit_name(directory: Path, page_id: str) -> str:
    """A new file name. The original audit stays where it is."""
    index = 1
    while audit_path(directory, f"{page_id}_rerun_{index}").exists():
        index += 1
    return f"{page_id}_rerun_{index}"


def run_live_command(args: Any) -> int:
    """CLI for live-plan and live-run. A refused scope does not build a client."""
    try:
        return _run_live_command(args)
    except (LiveScopeRefused, BudgetExhausted, ModelCallRefused) as exc:
        message = str(exc)
        if "No request was sent" not in message and "No network request was sent" not in message:
            message = f"{message} No request was sent."
        print(message)
        return 2


def _run_live_command(args: Any) -> int:
    """live-plan never builds a client. live-run builds one only with --authorize-live."""
    translator_id, reviewer_id = resolve_model_ids(args.translator_model, args.reviewer_model)
    page_ids = [item.strip() for item in str(args.pages).split(",") if item.strip()]
    output = args.output or LIVE_DIR
    if args.command == "live-plan":
        scripture_ids: tuple[str, ...] = ()
        catalog_size = None
        if args.classification is not None and args.extracted is not None:
            pages, catalog_size = load_selected_pages(
                page_ids,
                args.extracted,
                args.classification,
                document_id=args.document_id,
            )
            scripture_ids = tuple(page.page_id for page in pages if page.page_classification == CANONICAL)
        plan = plan_live_pages(
            page_ids,
            max_pages=args.max_pages,
            max_corrections=args.max_corrections,
            max_calls=args.max_calls,
            scripture_ids=scripture_ids,
            catalog_size=catalog_size,
            output_dir=output if output.exists() else None,
            translator_model_id=translator_id,
            reviewer_model_id=reviewer_id,
            force=args.force,
        )
        plan["api_key_present"] = _api_key_present()
        plan["authorize_live"] = False
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if not args.authorize_live:
        print("Live run refused. Pass --authorize-live after choosing one page. No request was sent.")
        return 2
    if args.extracted is None or args.classification is None:
        print("Live run needs --extracted and --classification. No request was sent.")
        return 2
    pages, catalog_size = load_selected_pages(
        page_ids,
        args.extracted,
        args.classification,
        document_id=args.document_id,
    )
    config = WorkflowConfig(
        mode=LIVE,
        live_models_authorized=True,
        acceptance_policy="human_required",
        automated_acceptance_authorized=False,
        translator_model_id=translator_id,
        reviewer_model_id=reviewer_id,
        provider="gemini",
        max_corrections=args.max_corrections,
    )
    summary = execute_live_run(
        pages,
        TrustedKnowledge(),
        config,
        output,
        authorize=True,
        force=args.force,
        max_pages=args.max_pages,
        max_calls=args.max_calls,
        catalog_size=catalog_size,
    )
    print(
        json.dumps(
            {
                "pages": [record.get("page_id") for record in summary["records"]],
                "statuses": [record.get("status") for record in summary["records"]],
                "network_requested": summary["network_requested"],
                "approved": False,
                "proves_translation_accuracy": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _scripture_hold(page: PageRequest, config: WorkflowConfig) -> dict[str, Any]:
    return {
        "workflow_version": "1",
        "document_id": page.document_id,
        "page_id": page.page_id,
        "page_classification": page.page_classification,
        "route": "existing_database",
        "status": "needs_review",
        "status_reason": (
            "Scripture English stays in the existing database. "
            "This live test did not copy it and did not call a model."
        ),
        "model_called": False,
        "database_modified": False,
        "revisions": [],
        "raw_responses": [],
        "call_log": [],
        "acceptance": {
            "basis": None,
            "policy": "human_required",
            "human_approval": "absent",
            "certifies_scholarly_accuracy": False,
            "certifies_semantic_accuracy": False,
        },
        "model": {
            "provider": config.provider,
            "mode": config.mode,
            "translator_model_id": config.translator_model_id,
            "reviewer_model_id": config.reviewer_model_id,
            "live_call_attempted": False,
            "network_requested": False,
        },
        "knowledge_mutated": False,
        "certifies_scholarly_accuracy": False,
        "certifies_semantic_accuracy": False,
        "confidence_used_as_evidence": False,
    }


def _authorized_gemini_transport() -> Any:
    """Build the real client. Called only after authorization and scope checks."""
    from pipeline_gemini import GeminiRestClient, GeminiTransport, require_api_key

    require_api_key()
    return GeminiTransport(GeminiRestClient(retry_pause=1))


def _api_key_present() -> bool:
    from pipeline_gemini import _read_api_key

    return bool(_read_api_key())

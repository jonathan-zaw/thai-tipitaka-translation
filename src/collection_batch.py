"""Inventory local PDFs and prepare non-scripture reviews without a model call.

The batch writes only under the directory the caller supplies. It refuses
protected artifacts. An existing page directory is left as it is, so a
second run resumes. Canonical scripture pages are recorded and are not
sent through this translator.

Running this module does not extract ``extracted_pages.json`` again and
does not start a 25-book translation job. ``validate`` reads a prepared
package and an existing reply. It does not call a model.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pymupdf

from contents_package import ContentsEntry, ContentsLine, ContentsPackage, build_contents_package
from contents_prompt import build_contents_prompt
from extra_page_shelf import ExtraPageShelf, volume9_extra_page_shelf
from nonscripture_package import (
    NonScriptureEntry,
    NonScripturePackage,
    ReviewLine,
    build_nonscripture_package,
)
from nonscripture_prompt import build_nonscripture_prompt
from page_classifier import CANONICAL
from page_strategy import StrategyReview


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOLUME_9_PDF_NAME = "9.พระสุตตันตปิฎก (สุตตันต. ๑).pdf"
COLLECTION_NOTE = (
    "The project objective names 25 books. This repository has no catalogue "
    "of the other 24 filenames, so only PDFs found on disk are inspected."
)
PROTECTED_PATHS = (
    PROJECT_ROOT / "data" / "output" / "request_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_json_files" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "translation_text_files" / "page_0077.txt",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files" / "page_0077.pdf",
    PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
    PROJECT_ROOT / "data" / "output" / "gemini_tests",
    PROJECT_ROOT / "data" / "output" / "experiments" / "contents_gemini_flash_lite",
    PROJECT_ROOT / "data" / "output" / "experiments" / "contents_current_validator_audit",
)


def inventory_pdfs(directory: Path, expected_names: Sequence[str] = ()) -> dict[str, Any]:
    """List PDFs in one directory and sample each file's embedded text layer."""
    directory = Path(directory)
    found = sorted(path for path in directory.glob("*.pdf") if path.is_file()) if directory.is_dir() else []
    present = {path.name for path in found}
    return {
        "directory": str(directory),
        "collection_note": COLLECTION_NOTE,
        "pdfs_present": [inspect_pdf(path) for path in found],
        "expected_names_supplied": list(expected_names),
        "expected_missing": [name for name in expected_names if name not in present],
        "model_called": False,
        "certifies_semantic_accuracy": False,
    }


def inspect_pdf(path: Path) -> dict[str, Any]:
    """Read page count and a text sample. The file is not rewritten."""
    path = Path(path)
    document = pymupdf.open(path)
    try:
        count = document.page_count
        indexes = _sample_indexes(count)
        samples = []
        for index in indexes:
            text = document[index].get_text() or ""
            samples.append({"pdf_page": index + 1, "characters": len(text.strip())})
    finally:
        document.close()
    return {
        "path": str(path),
        "file_name": path.name,
        "page_count": count,
        "sampled_pages": samples,
        "has_embedded_text": any(item["characters"] > 0 for item in samples),
        "is_volume_9_candidate": path.name == VOLUME_9_PDF_NAME,
    }


def plan_from_classification(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Copy stored categories into a processing plan. Ranges are not re-derived."""
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("A classification payload needs a results list")
    pages = []
    for item in results:
        if not isinstance(item, Mapping) or "pdf_page" not in item or "category" not in item:
            raise ValueError("Each classification result needs a pdf page and a category")
        category = item["category"]
        pipeline = "canonical_sutta" if category == CANONICAL else "nonscripture_review"
        pages.append(
            {
                "pdf_page": item["pdf_page"],
                "category": category,
                "pipeline": pipeline,
                "action": "record_only" if pipeline == "canonical_sutta" else "prepare_review",
            }
        )
    return {
        "pdf_pages": payload.get("pdf_pages"),
        "counts": payload.get("counts"),
        "pages": pages,
        "model_called": False,
        "certifies_semantic_accuracy": False,
        "note": "Canonical pages stay on the existing sutta workflow. This plan does not translate them.",
    }


def write_review_page(
    pdf_page: int,
    review: StrategyReview,
    output_dir: Path,
) -> dict[str, Any]:
    """Write one review package and prompt, or skip a directory that already has files."""
    assert_output_allowed(output_dir)
    page_dir = Path(output_dir) / f"page_{pdf_page:04d}"
    if page_dir.exists() and any(page_dir.iterdir()):
        return {
            "pdf_page": pdf_page,
            "status": "skipped_existing",
            "pipeline": "nonscripture_review",
            "model_called": False,
            "certifies_semantic_accuracy": False,
        }
    page_dir.mkdir(parents=True, exist_ok=True)
    kind, package_payload, system_prompt, user_prompt = _artifacts(review)
    _write_exclusive(page_dir / "package.json", json.dumps(package_payload, ensure_ascii=False, indent=2) + "\n")
    _write_exclusive(page_dir / "system_prompt.txt", system_prompt + "\n")
    _write_exclusive(page_dir / "user_prompt.txt", user_prompt + "\n")
    record = {
        "pdf_page": pdf_page,
        "status": "prepared",
        "pipeline": "contents_review" if kind == "contents" else "nonscripture_review",
        "page_kind": kind,
        "model_called": False,
        "certifies_semantic_accuracy": False,
    }
    _write_exclusive(page_dir / "page_record.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def write_canonical_marker(pdf_page: int, output_dir: Path, category: str) -> dict[str, Any]:
    """Record a canonical page without building or translating a sutta package."""
    assert_output_allowed(output_dir)
    page_dir = Path(output_dir) / f"page_{pdf_page:04d}"
    if page_dir.exists() and any(page_dir.iterdir()):
        return {
            "pdf_page": pdf_page,
            "status": "skipped_existing",
            "pipeline": "canonical_sutta",
            "model_called": False,
            "certifies_semantic_accuracy": False,
        }
    page_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "pdf_page": pdf_page,
        "status": "canonical_not_modified",
        "pipeline": "canonical_sutta",
        "category": category,
        "model_called": False,
        "certifies_semantic_accuracy": False,
        "note": "The canonical sutta workflow was not called.",
    }
    _write_exclusive(page_dir / "page_record.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def run_plan(
    plan: Mapping[str, Any],
    output_dir: Path,
    review_loader: Callable[[int], StrategyReview],
) -> dict[str, Any]:
    """Prepare every planned page. One page error does not stop the others."""
    assert_output_allowed(output_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pages: list[dict[str, Any]] = []
    for item in plan["pages"]:
        pdf_page = int(item["pdf_page"])
        try:
            if item["pipeline"] == "canonical_sutta":
                pages.append(write_canonical_marker(pdf_page, output_dir, str(item["category"])))
            else:
                pages.append(write_review_page(pdf_page, review_loader(pdf_page), output_dir))
        except Exception as exc:
            pages.append(
                {
                    "pdf_page": pdf_page,
                    "status": "error",
                    "pipeline": item["pipeline"],
                    "message": str(exc),
                    "model_called": False,
                    "certifies_semantic_accuracy": False,
                }
            )
    report = {
        "status": "review_required",
        "model_called": False,
        "certifies_semantic_accuracy": False,
        "prepared": sum(1 for item in pages if item["status"] == "prepared"),
        "skipped_existing": sum(1 for item in pages if item["status"] == "skipped_existing"),
        "canonical_not_modified": sum(1 for item in pages if item["status"] == "canonical_not_modified"),
        "errors": sum(1 for item in pages if item["status"] == "error"),
        "pages": pages,
    }
    report_path = output_dir / "batch_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def assert_output_allowed(output_dir: Path) -> None:
    """Refuse an output directory that would touch a protected artifact."""
    resolved = Path(output_dir).resolve()
    for protected in PROTECTED_PATHS:
        pres = protected.resolve()
        if resolved == pres or pres in resolved.parents or resolved in pres.parents:
            raise ValueError(f"Refusing to write {output_dir} because it overlaps {protected}")


def _artifacts(
    review: StrategyReview,
    shelf: ExtraPageShelf | None = None,
) -> tuple[str, dict[str, Any], str, str]:
    """Build one extra-page package and prompt for the current book.

    The volume 9 shelf is used when the caller does not pass one. Canonical
    pages do not reach this function.
    """
    if not isinstance(review, StrategyReview):
        raise TypeError("A review page is built from a strategy review")
    selected_shelf = volume9_extra_page_shelf() if shelf is None else shelf
    if review.strategy == "contents" and review.confirmed:
        package = build_contents_package(review)
        prompt = build_contents_prompt(package, shelf=selected_shelf)
        return "contents", package.as_dict(), prompt.system_prompt, prompt.user_prompt
    package: NonScripturePackage = build_nonscripture_package(review)
    system_prompt, user_prompt = build_nonscripture_prompt(package, shelf=selected_shelf)
    return package.kind, package.as_dict(), system_prompt, user_prompt


def _sample_indexes(page_count: int) -> list[int]:
    if page_count <= 0:
        return []
    candidates = [0, 1, page_count // 2, page_count - 1]
    return sorted({index for index in candidates if 0 <= index < page_count})


def _write_exclusive(path: Path, text: str) -> None:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite {path}") from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def prepare_pages(pages: Sequence[int], output_dir: Path) -> dict[str, Any]:
    """Prepare explicit pages into a new directory. Canonical pages are not translated.

    The caller names every page. This does not walk the whole book.
    """
    from page_context import load_context_sources
    from page_layout import build_page_layout
    from page_relationships import analyze_page_relationships, last_index_term
    from page_strategy import select_page_strategy

    assert_output_allowed(output_dir)
    sources = load_context_sources()
    plan_pages: list[dict[str, Any]] = []
    reviews: dict[int, StrategyReview] = {}
    for pdf_page in pages:
        classification = sources.classification_by_page[int(pdf_page)]
        category = classification["category"]
        if category == CANONICAL:
            plan_pages.append(
                {"pdf_page": int(pdf_page), "category": category, "pipeline": "canonical_sutta"}
            )
            continue
        layout = build_page_layout(int(pdf_page))
        relationships = analyze_page_relationships(layout)
        previous_term = None
        if relationships.continuation_line_ids and int(pdf_page) > 1:
            previous_term = last_index_term(build_page_layout(int(pdf_page) - 1))
        review = select_page_strategy(
            int(pdf_page),
            sources.extracted_by_page[int(pdf_page)],
            None,
            classification,
            relationships,
            previous_index_term=previous_term,
        )
        if not isinstance(review, StrategyReview):
            plan_pages.append(
                {"pdf_page": int(pdf_page), "category": category, "pipeline": "canonical_sutta"}
            )
            continue
        reviews[int(pdf_page)] = review
        plan_pages.append(
            {"pdf_page": int(pdf_page), "category": category, "pipeline": "nonscripture_review"}
        )
    return run_plan({"pages": plan_pages}, output_dir, lambda pdf_page: reviews[pdf_page])


def validate_reply(package_path: Path, reply_path: Path, output_dir: Path) -> dict[str, Any]:
    """Evaluate one existing reply and save the report. No model is called.

    Contents pages also receive the existing review PDF. Other page kinds
    save ``evaluation_report.json`` only. A missing or unreadable input is
    recorded as not approved. Structural failure stays ``review_required``.
    """
    assert_output_allowed(output_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "evaluation_report.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite {report_path}")

    package, reply_text, rejection = _load_validation_inputs(package_path, reply_path)
    if rejection is not None or package is None or reply_text is None:
        report = _rejected_report(rejection or "The reply could not be evaluated.", package_path, reply_path)
    else:
        report = _evaluate_loaded_reply(package, reply_text, output_dir)
        report["command_result"] = "evaluated"
        report["model_called"] = False
        report["package_path"] = str(package_path)
        report["reply_path"] = str(reply_path)
    if report.get("certifies_semantic_accuracy") or report.get("status") != "review_required":
        raise RuntimeError("Validation refused to record semantic approval.")
    _write_exclusive(report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def _load_validation_inputs(
    package_path: Path,
    reply_path: Path,
) -> tuple[ContentsPackage | NonScripturePackage | None, str | None, str | None]:
    package_path = Path(package_path)
    reply_path = Path(reply_path)
    if not package_path.is_file():
        return None, None, "The package file is missing."
    if not reply_path.is_file():
        return None, None, "The reply file is missing."
    try:
        payload = json.loads(package_path.read_text(encoding="utf-8"))
        package = _package_from_mapping(payload)
        reply_text = reply_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return None, None, f"The package or reply could not be read: {exc}"
    return package, reply_text, None


def _package_from_mapping(payload: Mapping[str, Any]) -> ContentsPackage | NonScripturePackage:
    if not isinstance(payload, Mapping):
        raise TypeError("A package file must contain a JSON object")
    if "kind" in payload:
        return NonScripturePackage(
            kind=str(payload["kind"]),
            status=str(payload["status"]),
            confirmed=bool(payload["confirmed"]),
            entries=tuple(
                NonScriptureEntry(
                    kind=str(item["kind"]),
                    source_line_id=str(item["source_line_id"]),
                    source_text=str(item["source_text"]),
                    related_line_ids=tuple(item["related_line_ids"]),
                    related_texts=tuple(item["related_texts"]),
                    evidence=tuple(item["evidence"]),
                )
                for item in payload["entries"]
            ),
            unresolved_lines=tuple(
                ReviewLine(str(item["line_id"]), str(item["text"])) for item in payload["unresolved_lines"]
            ),
            source_line_ids=tuple(str(item) for item in payload["source_line_ids"]),
            notes=tuple(str(item) for item in payload.get("notes", ())),
            human_review_phrases=tuple(str(item) for item in payload.get("human_review_phrases", ())),
            certifies_semantic_accuracy=bool(payload.get("certifies_semantic_accuracy", False)),
        )
    return ContentsPackage(
        status=str(payload["status"]),
        entries=tuple(
            ContentsEntry(
                title_line_id=str(item["title_line_id"]),
                title_text=str(item["title_text"]),
                number_line_id=str(item["number_line_id"]),
                number_text=str(item["number_text"]),
                evidence=tuple(item["evidence"]),
            )
            for item in payload["entries"]
        ),
        unresolved_lines=tuple(
            ContentsLine(str(item["line_id"]), str(item["text"])) for item in payload["unresolved_lines"]
        ),
        source_line_ids=tuple(str(item) for item in payload["source_line_ids"]),
        certifies_semantic_accuracy=bool(payload.get("certifies_semantic_accuracy", False)),
    )


def _evaluate_loaded_reply(
    package: ContentsPackage | NonScripturePackage,
    reply_text: str,
    output_dir: Path,
) -> dict[str, Any]:
    if isinstance(package, ContentsPackage):
        from contents_gemini_experiment import evaluate_contents_response, render_contents_experiment_pdf

        report = dict(evaluate_contents_response(package, reply_text))
        pdf_path = output_dir / "review.pdf"
        try:
            render_contents_experiment_pdf(package, reply_text, report, pdf_path)
        except Exception as exc:
            report["review_pdf"] = None
            report["review_pdf_error"] = str(exc)
            return report
        report["review_pdf"] = pdf_path.name
        return report

    from nonscripture_review import evaluate_nonscripture_response

    report = dict(evaluate_nonscripture_response(package, reply_text))
    report["review_pdf"] = None
    return report


def _rejected_report(message: str, package_path: Path, reply_path: Path) -> dict[str, Any]:
    return {
        "status": "review_required",
        "certifies_semantic_accuracy": False,
        "programmatic_checks_passed": False,
        "followed_requested_format": False,
        "structural_validity": "failed",
        "translation_completeness": "incomplete",
        "semantic_accuracy": "uncertified",
        "human_approval": "absent",
        "model_called": False,
        "command_result": "input_rejected",
        "error": message,
        "review_pdf": None,
        "package_path": str(package_path),
        "reply_path": str(reply_path),
    }


def main(argv: list[str] | None = None) -> int:
    """Inventory, plan, prepare, or validate a saved reply. No model is called."""
    parser = argparse.ArgumentParser(description="Inspect local Tipitaka PDFs without translating them.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory = subparsers.add_parser("inventory")
    inventory.add_argument("directory", type=Path)
    plan = subparsers.add_parser("plan")
    plan.add_argument("classification", type=Path)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--pages", required=True, help="Comma-separated PDF page numbers")
    validate = subparsers.add_parser("validate")
    validate.add_argument("--package", type=Path, required=True)
    validate.add_argument("--reply", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "inventory":
        payload = inventory_pdfs(args.directory)
    elif args.command == "plan":
        full = plan_from_classification(json.loads(args.classification.read_text(encoding="utf-8")))
        payload = {
            "pdf_pages": full.get("pdf_pages"),
            "counts": full.get("counts"),
            "planned_pages": len(full["pages"]),
            "canonical_pages": sum(1 for item in full["pages"] if item["pipeline"] == "canonical_sutta"),
            "nonscripture_pages": sum(1 for item in full["pages"] if item["pipeline"] == "nonscripture_review"),
            "model_called": False,
            "certifies_semantic_accuracy": False,
            "note": full["note"] + " This command prints the summary only and writes nothing.",
        }
    elif args.command == "prepare":
        pages = [int(item) for item in args.pages.split(",") if item.strip()]
        payload = prepare_pages(pages, args.output)
    else:
        payload = validate_reply(args.package, args.reply, args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if payload.get("command_result") == "input_rejected" else 0


if __name__ == "__main__":
    raise SystemExit(main())

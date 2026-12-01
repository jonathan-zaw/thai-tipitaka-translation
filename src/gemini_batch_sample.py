"""One Gemini 3.8 Flash batch for PDF pages 102–111.

The lean prompt and the frozen glossary are unchanged. ``thinkingLevel``
is ``low`` because this model rejects ``minimal``. Files are written only
under ``data/output/english`` after the batch returns, and an existing
page file is left as it is. The default batch is pages 102–111.
An explicit page list may include scripture page 77. The old page 77
experiment directory stays blocked.

Nothing here calls Gemini unless ``send`` is true.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from gemini_flash_lite_experiment import (
    ENGLISH_ROOT,
    EXTRACTED_PAGES_PATH,
    _draft_payload,
    _english_targets,
    _load_page_text,
    _package_payload,
    _read_response,
    _redact,
    _redact_value,
    _reject_duplicate_source,
    _require_safe_directory,
    _sample_problem,
    _secret,
    _validation_payload,
    _write_new,
)
from lean_prompt import MAHAVAGGA_HEADER, LeanPrompt, build_generate_body, build_lean_prompt
from page_context import OUTPUT_DIR, build_page_context, load_context_sources
from page_layout import DEFAULT_PDF_PATH, PROJECT_ROOT
from page_pdf_route import RouteRecord, load_classification_by_page, write_routed_page
from translation_package import TranslationPackage, assemble_translation_package
from translation_validator import (
    CompletionMetadata,
    TranslationDraft,
    validate_translation,
)


PAGES = tuple(range(102, 112))
MODEL_ID = "gemini-3.8-flash"
BATCH_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL_ID}:batchGenerateContent"
)
JOB_PATH = ENGLISH_ROOT / "batch_pages_102_111.json"
MAX_OUTPUT_TOKENS = 4096
# Batch price is half the Gemini 3.8 Flash standard rate through 2026.
INPUT_USD_PER_MILLION = 0.375
OUTPUT_USD_PER_MILLION = 1.875
# The saved page 77 call: 6997 prompt characters, 2094 prompt tokens.
CHARACTERS_PER_TOKEN = 6997 / 2094
# Inline batch requests must stay under the 20 MB request limit.
INLINE_BATCH_LIMIT = 15_000_000
VOLUME_10_ROOT = OUTPUT_DIR / "volume10"
VOLUME_10_PDF = PROJECT_ROOT / "data" / "input" / "10.พระสุตตันตปิฎก (สุตตันต. ๒).pdf"
BOOK_9_CLASSIFICATION = OUTPUT_DIR / "page_classification.json"


def build_batch_request(prompt: LeanPrompt, max_output_tokens: int = MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    """One generateContent body with thinking set for Gemini 3.8 Flash."""
    body = build_generate_body(prompt, max_output_tokens)
    body["generationConfig"]["thinkingConfig"]["thinkingLevel"] = "low"
    return body


def prepare_pages(
    pages: tuple[int, ...] = PAGES,
    *,
    english_root: Path = ENGLISH_ROOT,
    extracted_pages_path: Path = EXTRACTED_PAGES_PATH,
    sources: Any = None,
    running_header: str | None = None,
    refuse_existing: bool = True,
    pdf_path: Path | None = None,
    classification_path: Path | None = None,
    only_relevant_glossary: bool = False,
) -> list[dict[str, Any]]:
    """Build the packages in memory. Nothing is written or sent."""
    loaded = sources if sources is not None else load_context_sources()
    page_text = _page_texts(extracted_pages_path)
    source_pdf = DEFAULT_PDF_PATH if pdf_path is None else Path(pdf_path)
    classes = load_classification_by_page(
        BOOK_9_CLASSIFICATION if classification_path is None else Path(classification_path)
    )
    prepared: list[dict[str, Any]] = []
    for page in pages:
        _require_batch_page(page, pages)
        targets = _english_targets(english_root, page)
        _require_safe_directory(targets["packages"].parent)
        if refuse_existing:
            for path in targets.values():
                if path.exists():
                    raise FileExistsError(f"Refusing to overwrite {path}")
        thai = page_text.get(page)
        if thai is None:
            raise FileNotFoundError(f"Extracted PDF page {page} is missing.")
        package = assemble_translation_package(page, thai, build_page_context(page, sources=loaded))
        if running_header is None:
            prompt = build_lean_prompt(package, only_relevant_glossary=only_relevant_glossary)
        else:
            prompt = build_lean_prompt(package, running_header_english=running_header, only_relevant_glossary=only_relevant_glossary)
        _reject_duplicate_source(prompt)
        request = build_batch_request(prompt)
        if request["generationConfig"]["thinkingConfig"]["thinkingLevel"] != "low":
            raise ValueError("Gemini 3.8 Flash was given a thinking level other than low.")
        prepared.append(
            {
                "page": page,
                "thai": thai,
                "package": package,
                "prompt": prompt,
                "request": request,
                "targets": targets,
                "render_context": {
                    "pdf_path": source_pdf,
                    "extracted_pages_path": extracted_pages_path,
                    "classification": classes.get(page),
                    "previous_thai": page_text.get(page - 1),
                    "next_thai": page_text.get(page + 1),
                },
            }
        )
    return prepared


def batch_payload(prepared: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "batch": {
            "display_name": f"tipitaka-pages-{prepared[0]['page']}-{prepared[-1]['page']}",
            "input_config": {
                "requests": {
                    "requests": [
                        {
                            "request": item["request"],
                            "metadata": {"key": str(item["page"])},
                        }
                        for item in prepared
                    ]
                }
            },
        }
    }


def inline_items(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return inline batch responses from either the operation or the job object."""
    containers: list[Any] = [payload]
    for key in ("response", "dest", "metadata"):
        found = payload.get(key)
        if isinstance(found, Mapping):
            containers.append(found)
    for container in containers:
        inline = container.get("inlinedResponses") or container.get("inlined_responses")
        if isinstance(inline, Mapping):
            nested = inline.get("inlinedResponses") or inline.get("inlined_responses")
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, Mapping)]
        if isinstance(inline, list):
            return [item for item in inline if isinstance(item, Mapping)]
    return []


def job_state(payload: Mapping[str, Any]) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping) and isinstance(metadata.get("state"), str):
        return str(metadata["state"])
    if isinstance(payload.get("state"), str):
        return str(payload["state"])
    if payload.get("done") is True:
        return "JOB_STATE_FAILED" if payload.get("error") and not inline_items(payload) else "JOB_STATE_SUCCEEDED"
    return "JOB_STATE_RUNNING"


def submit_batch(prepared: list[dict[str, Any]]) -> dict[str, Any]:
    raw = _post_json(BATCH_URL, batch_payload(prepared))
    name = raw.get("name")
    if not isinstance(name, str) or not name.startswith("batches/"):
        raise RuntimeError("The batch response did not include a batch name.")
    return raw


def poll_batch(name: str, *, attempts: int = 40, pause_seconds: float = 20) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/{name}"
    last: dict[str, Any] = {}
    for _attempt in range(attempts):
        last = _get_json(url)
        state = job_state(last)
        print(f"batch {name}: {state}", flush=True)
        if state in {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
            "BATCH_STATE_SUCCEEDED",
            "BATCH_STATE_FAILED",
            "BATCH_STATE_CANCELLED",
            "BATCH_STATE_EXPIRED",
        }:
            return last
        time.sleep(pause_seconds)
    return last


def write_batch_pages(prepared: list[dict[str, Any]], operation: Mapping[str, Any]) -> list[str]:
    """Write the six English files for each returned page. Existing files stay."""
    by_page = _responses_by_page(prepared, operation)
    statuses: list[str] = []
    for item in prepared:
        page = int(item["page"])
        targets: dict[str, Path] = item["targets"]
        package: TranslationPackage = item["package"]
        prompt: LeanPrompt = item["prompt"]
        for path in targets.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        if targets["pdf"].exists():
            statuses.append(f"{page}: already written")
            continue
        if targets["drafts"].exists():
            statuses.append(
                _write_saved_pdf(page, targets, package.source_thai, item["render_context"])
            )
            continue
        _write_new(targets["packages"], _package_payload(package))
        _write_new(targets["prompts"], _prompt_payload(prompt))
        found = by_page.get(page)
        if found is None:
            _write_missing(page, targets, "The batch returned no response for this page.")
            statuses.append(f"{page}: missing")
            continue
        if found.get("error"):
            _write_missing(page, targets, _redact(json.dumps(found["error"], ensure_ascii=False)))
            statuses.append(f"{page}: error")
            continue
        response = found.get("response")
        if not isinstance(response, Mapping):
            _write_missing(page, targets, "The batch item has no generateContent response.")
            statuses.append(f"{page}: empty")
            continue
        stored = _redact_value(response, _secret())
        text, usage, finish_reason, error = _read_response(stored)
        problem = error or ""
        if not problem:
            problem = _sample_problem(item["thai"], text, finish_reason) or ""
        try:
            _write_kept(
                page,
                targets,
                package,
                text,
                usage,
                finish_reason,
                stored,
                problem,
                item["render_context"],
            )
        except ValueError as exc:
            statuses.append(f"{page}: pdf not written: {exc}")
            continue
        statuses.append(f"{page}: {'failed' if problem else 'structural_review'}")
    return statuses


def run_batch(*, send: bool, attempts: int = 40, pause_seconds: float = 20) -> list[str]:
    """Prepare pages 102–111. Send and write only when ``send`` is true."""
    if JOB_PATH.exists():
        record = json.loads(JOB_PATH.read_text(encoding="utf-8"))
        if record.get("written"):
            return [f"already written: {record.get('name')}"]
        if not send:
            return [f"batch waiting: {record.get('name')}"]
        operation = poll_batch(str(record["name"]), attempts=attempts, pause_seconds=pause_seconds)
        return _finish(record, operation)
    prepared = prepare_pages()
    if not send:
        return [f"prepared {item['page']}" for item in prepared]
    created = submit_batch(prepared)
    record = {
        "name": created["name"],
        "model": MODEL_ID,
        "pages": list(PAGES),
        "thinkingLevel": "low",
        "batch": True,
        "written": False,
    }
    _write_job(record)
    operation = poll_batch(created["name"], attempts=attempts, pause_seconds=pause_seconds)
    return _finish(record, operation)


def _finish(
    record: Mapping[str, Any],
    operation: Mapping[str, Any],
    job_path: Path = JOB_PATH,
    *,
    english_root: Path = ENGLISH_ROOT,
    extracted_pages_path: Path = EXTRACTED_PAGES_PATH,
    sources: Any = None,
    running_header: str | None = None,
    pdf_path: Path | None = None,
    classification_path: Path | None = None,
) -> list[str]:
    state = job_state(operation)
    if state not in {"JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED"}:
        updated = dict(record)
        updated["state"] = state
        _write_job(updated, job_path)
        return [f"batch not finished: {record.get('name')} {state}"]
    if not inline_items(operation):
        updated = dict(record)
        updated["state"] = state
        updated["response_keys"] = sorted(str(key) for key in operation)
        _write_job(updated, job_path)
        return [f"batch succeeded without inline responses: {record.get('name')}"]
    pages = tuple(int(page) for page in record.get("pages", PAGES))
    header = running_header if running_header is not None else record.get("running_header")
    prepared = prepare_pages(
        pages,
        english_root=english_root,
        extracted_pages_path=extracted_pages_path,
        sources=sources,
        running_header=header if isinstance(header, str) else None,
        refuse_existing=False,
        pdf_path=pdf_path,
        classification_path=classification_path,
        # the prompts saved with the answers are the ones that were sent
        only_relevant_glossary=bool(record.get("only_relevant_glossary", False)),
    )
    statuses = write_batch_pages(prepared, operation)
    updated = dict(record)
    updated["state"] = state
    updated["written"] = True
    _write_job(updated, job_path)
    return statuses


def _responses_by_page(
    prepared: list[dict[str, Any]],
    operation: Mapping[str, Any],
) -> dict[int, Mapping[str, Any]]:
    items = inline_items(operation)
    found: dict[int, Mapping[str, Any]] = {}
    for index, item in enumerate(items):
        metadata = item.get("metadata")
        key = metadata.get("key") if isinstance(metadata, Mapping) else None
        if isinstance(key, str) and key.isdigit():
            found[int(key)] = item
        elif index < len(prepared):
            found[int(prepared[index]["page"])] = item
    return found


def _write_kept(
    page: int,
    targets: dict[str, Path],
    package: TranslationPackage,
    text: str,
    usage: dict[str, Any] | None,
    finish_reason: str | None,
    stored: Mapping[str, Any],
    problem: str,
    render_context: Mapping[str, Any],
) -> None:
    _write_new(
        targets["responses"],
        {
            "model": MODEL_ID,
            "batch": True,
            "finish_reason": finish_reason,
            "usage": usage,
            "response": stored,
            "called_model": True,
            "sample_problem": problem or None,
        },
    )
    draft = TranslationDraft(text=text.strip(), form="prose") if text.strip() else None
    _write_new(targets["drafts"], _draft_payload(page, draft, problem or None))
    if package.structure is None or draft is None:
        _write_new(
            targets["checks"],
            {
                "status": "FAILED",
                "certifies_semantic_accuracy": False,
                "prose_validation": True,
                "reason": problem or "The model response has no translation text.",
                "checks": [],
                "warnings": [],
            },
        )
        return
    validation = validate_translation(
        package.structure,
        draft,
        completion=CompletionMetadata(truncated=finish_reason == "MAX_TOKENS"),
    )
    payload = _validation_payload(validation)
    if problem and payload["status"] != "FAILED":
        payload["checks"].append(
            {
                "code": "sample_problem",
                "status": "FAILED",
                "element_ids": [],
                "reason": problem,
            }
        )
        payload["status"] = "FAILED"
    _write_new(targets["checks"], payload)
    try:
        _draw_page_pdf(page, targets["pdf"], draft.text, package.source_thai, render_context)
    except ValueError as exc:
        raise ValueError(f"PDF page {page}: {exc}") from None


def _write_saved_pdf(
    page: int,
    targets: dict[str, Path],
    source_thai: str,
    render_context: Mapping[str, Any],
) -> str:
    """Draw a PDF for a page whose draft is already stored."""
    draft = json.loads(targets["drafts"].read_text(encoding="utf-8"))
    text = draft.get("text") or ""
    if not str(text).strip():
        return f"{page}: pdf not written: the saved draft has no text"
    try:
        _draw_page_pdf(page, targets["pdf"], str(text), source_thai, render_context)
    except ValueError as exc:
        return f"{page}: pdf not written: {exc}"
    return f"{page}: structural_review"


def _draw_page_pdf(
    page: int,
    destination: Path,
    english: str,
    source_thai: str,
    render_context: Mapping[str, Any],
) -> RouteRecord:
    """Draw one batch page through the page route.

    Scripture keeps the current writer. A confirmed paired page links the
    saved draft first. An imprint front-matter page uses the front-matter
    renderer and stays unconfirmed. A volume-title page uses that renderer
    for its centered stacks and stays unconfirmed.
    """
    classification = render_context.get("classification")
    record = write_routed_page(
        destination,
        english,
        pdf_page=page,
        source_thai=source_thai,
        pdf_path=Path(render_context["pdf_path"]),
        extracted_pages_path=Path(render_context["extracted_pages_path"]),
        classification=classification if isinstance(classification, Mapping) else None,
        previous_thai=render_context.get("previous_thai"),
        next_thai=render_context.get("next_thai"),
    )
    if isinstance(render_context, dict):
        render_context["route_record"] = record
    return record


def _write_missing(page: int, targets: dict[str, Path], message: str) -> None:
    _write_new(
        targets["responses"],
        {"model": MODEL_ID, "batch": True, "called_model": True, "error": message},
    )
    _write_new(targets["drafts"], _draft_payload(page, None, message))
    _write_new(
        targets["checks"],
        {
            "status": "FAILED",
            "certifies_semantic_accuracy": False,
            "prose_validation": True,
            "reason": message,
            "checks": [],
            "warnings": [],
        },
    )


def _prompt_payload(prompt: LeanPrompt) -> dict[str, Any]:
    message_characters = len(prompt.system_prompt) + len(prompt.user_prompt)
    input_tokens = int(round(message_characters / CHARACTERS_PER_TOKEN))
    return {
        "pdf_page": prompt.pdf_page,
        "model": MODEL_ID,
        "endpoint": BATCH_URL,
        "pricing": "batch",
        "batch": True,
        "thinking": {
            "thinkingLevel": "low",
            "includeThoughts": False,
            "note": "Gemini 3.8 Flash rejects thinkingLevel minimal. low is the lowest supported level.",
        },
        "output_form": prompt.output_form,
        "approved_reference_ids": list(prompt.approved_reference_ids),
        "glossary": [{"thai": thai, "english": english} for thai, english in prompt.glossary],
        "neighbor_text_included": prompt.neighbor_text_included,
        "system_prompt": prompt.system_prompt,
        "user_prompt": prompt.user_prompt,
        "estimate": {
            "approximate": True,
            "input_tokens": input_tokens,
            "input_usd_per_million": INPUT_USD_PER_MILLION,
            "output_usd_per_million": OUTPUT_USD_PER_MILLION,
            "input_usd": input_tokens * INPUT_USD_PER_MILLION / 1_000_000,
        },
        "request": build_batch_request(prompt),
    }


def _require_batch_page(page: int, allowed: tuple[int, ...] = PAGES) -> None:
    if page not in allowed:
        span = f"{allowed[0]}–{allowed[-1]}" if allowed else "none"
        raise ValueError(f"This batch accepts PDF pages {span} only.")


def _write_job(record: Mapping[str, Any], path: Path = JOB_PATH) -> None:
    _require_safe_directory(path.parent)
    text = json.dumps(_redact_value(dict(record), _secret()), ensure_ascii=False, indent=2)
    path.write_text(_redact(text) + "\n", encoding="utf-8")


def _page_texts(path: Path) -> dict[int, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} does not contain a page list.")
    return {int(page["page"]): page.get("text") or "" for page in payload}


def _batch_settings(book: int) -> dict[str, Any]:
    """Paths and header for one book. Book 9 keeps the existing English folder."""
    if book in (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33):
        from types import SimpleNamespace

        from prepare_volume import VOLUMES

        pdf, root, header, _canonical = VOLUMES[book]
        return {
            "english_root": root,
            "extracted_pages_path": root / "extracted_pages.json",
            # No Bilara file is installed for these volumes, so the catalogue has no documents.
            "sources": load_context_sources(
                extracted_path=root / "extracted_pages.json",
                classification_path=root / "page_classification.json",
                alignment_path=root / "page_alignment.json",
                thai_pali_path=root / "thai_pali_alignment.json",
                mapping_path=root / "bilara_mapping.json",
                volume=SimpleNamespace(documents=()),
            ),
            "running_header": header,
            "pdf_path": pdf,
            "classification_path": root / "page_classification.json",
            # Volumes 11 onward send the glossary terms that can matter on the page: the terms on it,
            # their honorific-free variants, a few common terms and a few sutta names. Sending only
            # the terms on the page drifted in a 10-page test, so those extras are part of the rule.
            "only_relevant_glossary": True,
        }
    if book == 10:
        return {
            "english_root": VOLUME_10_ROOT,
            "extracted_pages_path": VOLUME_10_ROOT / "extracted_pages.json",
            "sources": load_context_sources(
                extracted_path=VOLUME_10_ROOT / "extracted_pages.json",
                classification_path=VOLUME_10_ROOT / "page_classification.json",
                alignment_path=VOLUME_10_ROOT / "page_alignment.json",
                thai_pali_path=VOLUME_10_ROOT / "thai_pali_alignment.json",
                mapping_path=VOLUME_10_ROOT / "bilara_mapping.json",
                volume=_volume_10(),
            ),
            "running_header": MAHAVAGGA_HEADER,
            "pdf_path": VOLUME_10_PDF,
            "classification_path": VOLUME_10_ROOT / "page_classification.json",
        }
    return {
        "english_root": ENGLISH_ROOT,
        "extracted_pages_path": EXTRACTED_PAGES_PATH,
        "sources": None,
        "running_header": None,
        "pdf_path": DEFAULT_PDF_PATH,
        "classification_path": BOOK_9_CLASSIFICATION,
    }


def _volume_10():
    from volume10_candidate import get_volume_10

    return get_volume_10()


def inline_chunks(prepared: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split a book into inline batches that stay under the request limit."""
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for item in prepared:
        item_size = len(json.dumps(item["request"], ensure_ascii=False).encode("utf-8")) + 64
        if current and size + item_size > INLINE_BATCH_LIMIT:
            chunks.append(current)
            current = [item]
            size = item_size
        else:
            current.append(item)
            size += item_size
    if current:
        chunks.append(current)
    return chunks


def run_page_batch(
    pages: tuple[int, ...],
    job_path: Path,
    *,
    send: bool,
    attempts: int = 40,
    pause_seconds: float = 20,
    english_root: Path = ENGLISH_ROOT,
    extracted_pages_path: Path = EXTRACTED_PAGES_PATH,
    sources: Any = None,
    running_header: str | None = None,
    pdf_path: Path | None = None,
    classification_path: Path | None = None,
) -> list[str]:
    """Run one Gemini 3.8 Flash batch for an explicit page range.

    The 102–111 job file is left alone. An existing page file is not overwritten.
    Scripture page 77 may be included. Its English files are
    ``page_0077.json`` under the six English folders. The old experiment
    directory is still refused by the output guard.
    """
    if job_path.resolve() == JOB_PATH.resolve() and pages != PAGES:
        raise ValueError("A new page range needs its own job file.")
    if job_path.exists():
        record = json.loads(job_path.read_text(encoding="utf-8"))
        if record.get("written"):
            return [f"already written: {record.get('name')}"]
        if not send:
            return [f"batch waiting: {record.get('name')}"]
        operation = poll_batch(str(record["name"]), attempts=attempts, pause_seconds=pause_seconds)
        return _finish(
            record,
            operation,
            job_path,
            english_root=english_root,
            extracted_pages_path=extracted_pages_path,
            sources=sources,
            running_header=running_header,
            pdf_path=pdf_path,
            classification_path=classification_path,
        )
    prepared = prepare_pages(
        pages,
        english_root=english_root,
        extracted_pages_path=extracted_pages_path,
        sources=sources,
        running_header=running_header,
        pdf_path=pdf_path,
        classification_path=classification_path,
    )
    if not send:
        return [f"prepared {item['page']}" for item in prepared]
    created = submit_batch(prepared)
    record = {
        "name": created["name"],
        "model": MODEL_ID,
        "pages": list(pages),
        "thinkingLevel": "low",
        "batch": True,
        "written": False,
        "english_root": str(english_root),
        "running_header": running_header,
    }
    _write_job(record, job_path)
    operation = poll_batch(created["name"], attempts=attempts, pause_seconds=pause_seconds)
    return _finish(
        record,
        operation,
        job_path,
        english_root=english_root,
        extracted_pages_path=extracted_pages_path,
        sources=sources,
        running_header=running_header,
        pdf_path=pdf_path,
        classification_path=classification_path,
    )


def _post_json(url: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    return _request_json(url, payload)


def _get_json(url: str) -> dict[str, Any]:
    return _request_json(url, None)


def _request_json(url: str, payload: Mapping[str, Any] | None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": _api_key(),
        },
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            parsed = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(_redact(f"HTTP {exc.code}: {detail[:500]}")) from None
    if not isinstance(parsed, dict):
        raise RuntimeError("The batch response was not an object.")
    return parsed


def _api_key() -> str:
    from gemini_flash_lite_experiment import _api_key as read_key

    return read_key()


def _poll_jobs(
    jobs: list[tuple[Path, dict[str, Any]]],
    *,
    attempts: int,
    pause_seconds: float,
) -> list[str]:
    """Poll every submitted job. Finished jobs are written once."""
    pending = list(jobs)
    lines: list[str] = []
    for _attempt in range(attempts):
        if not pending:
            break
        still: list[tuple[Path, dict[str, Any]]] = []
        for job_path, settings in pending:
            record = json.loads(job_path.read_text(encoding="utf-8"))
            if record.get("written"):
                lines.append(f"already written: {record.get('name')}")
                continue
            operation = _get_json(f"https://generativelanguage.googleapis.com/v1beta/{record['name']}")
            state = job_state(operation)
            print(f"batch {record['name']}: {state}", flush=True)
            if state in {"JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED"}:
                lines.extend(
                    _finish(
                        record,
                        operation,
                        job_path,
                        english_root=settings["english_root"],
                        extracted_pages_path=settings["extracted_pages_path"],
                        sources=settings["sources"],
                        running_header=settings["running_header"],
                        pdf_path=settings["pdf_path"],
                        classification_path=settings["classification_path"],
                    )
                )
                continue
            if state in {
                "JOB_STATE_FAILED",
                "JOB_STATE_CANCELLED",
                "JOB_STATE_EXPIRED",
                "BATCH_STATE_FAILED",
                "BATCH_STATE_CANCELLED",
                "BATCH_STATE_EXPIRED",
            }:
                lines.append(f"batch not finished: {record.get('name')} {state}")
                continue
            still.append((job_path, settings))
        pending = still
        if pending:
            time.sleep(pause_seconds)
    for job_path, _settings in pending:
        record = json.loads(job_path.read_text(encoding="utf-8"))
        lines.append(f"batch not finished: {record.get('name')} JOB_STATE_RUNNING")
    return lines


def run_book_batches(
    pages: tuple[int, ...],
    *,
    send: bool,
    book: int,
    settings: dict[str, Any] | None = None,
    attempts: int = 480,
    pause_seconds: float = 30,
) -> list[str]:
    """Prepare one book and, when asked, send it as inline Gemini batches."""
    settings = _batch_settings(book) if settings is None else settings
    if send:
        existing = sorted(settings["english_root"].glob("batch_pages_*.json"))
        if existing:
            return _poll_jobs([(path, settings) for path in existing], attempts=attempts, pause_seconds=pause_seconds)
    prepared = prepare_pages(pages, **settings)
    if not send:
        return [f"prepared {item['page']}" for item in prepared]
    submitted: list[tuple[Path, dict[str, Any]]] = []
    for chunk in inline_chunks(prepared):
        first, last = int(chunk[0]["page"]), int(chunk[-1]["page"])
        job_path = settings["english_root"] / f"batch_pages_{first}_{last}.json"
        if job_path.exists():
            record = json.loads(job_path.read_text(encoding="utf-8"))
            submitted.append((job_path, settings))
            print(f"batch already submitted: {record.get('name')}", flush=True)
            continue
        created = submit_batch(chunk)
        record = {
            "name": created["name"],
            "model": MODEL_ID,
            "pages": [int(item["page"]) for item in chunk],
            "thinkingLevel": "low",
            "batch": True,
            "written": False,
            "book": book,
            "english_root": str(settings["english_root"]),
            "running_header": settings["running_header"],
            "only_relevant_glossary": bool(settings.get("only_relevant_glossary", False)),
        }
        _write_job(record, job_path)
        submitted.append((job_path, settings))
        print(f"submitted {record['name']} pages {first}-{last}", flush=True)
    return _poll_jobs(submitted, attempts=attempts, pause_seconds=pause_seconds)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Translate PDF pages with one Gemini 3.8 Flash batch.")
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--pages", help="Inclusive range, such as 112-122. The default remains 102-111.")
    parser.add_argument(
        "--book",
        type=int,
        default=9,
        help="9 writes data/output/english. 10 writes data/output/volume10. 11 writes data/output/volume11. 12 writes data/output/volume12. 13 writes data/output/volume13. 14 writes data/output/volume14. 15 writes data/output/volume15. 16 writes data/output/volume16. 17 writes data/output/volume17. 18 writes data/output/volume18. 19 writes data/output/volume19. 20 writes data/output/volume20. 21 writes data/output/volume21. 22 writes data/output/volume22. 23 writes data/output/volume23. 24 writes data/output/volume24. 25 writes data/output/volume25. 26 writes data/output/volume26. 27 writes data/output/volume27. 28 writes data/output/volume28. 29 writes data/output/volume29. 30 writes data/output/volume30. 31 writes data/output/volume31. 32 writes data/output/volume32. 33 writes data/output/volume33.",
    )
    args = parser.parse_args()
    if args.book in (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33):
        settings = _batch_settings(args.book)
        texts = _page_texts(settings["extracted_pages_path"])
        chosen = tuple(page for page, text in sorted(texts.items()) if text.strip())
        if args.pages:
            start_text, end_text = args.pages.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise SystemExit("--pages end must be greater than or equal to start")
            chosen = tuple(page for page in chosen if start <= page <= end)
        skipped = sorted(set(texts) - set(chosen))
        if skipped and not args.pages:
            print(f"skipping blank pages: {skipped}", flush=True)
        lines = run_book_batches(chosen, send=args.send, book=args.book, settings=settings)
    elif args.pages:
        start_text, end_text = args.pages.split("-", 1)
        start, end = int(start_text), int(end_text)
        if end < start:
            raise SystemExit("--pages end must be greater than or equal to start")
        chosen = tuple(range(start, end + 1))
        job_path = ENGLISH_ROOT / f"batch_pages_{start}_{end}.json"
        lines = run_page_batch(chosen, job_path, send=args.send)
    else:
        lines = run_batch(send=args.send)
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

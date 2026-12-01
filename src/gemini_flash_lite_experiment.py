"""Dry-run and optional Gemini call for the lean Flash-Lite pages.

The original run is pages 78, 79, and 80. Pages 81–91 use the same
prompt and the same output folder. Page 77 stays excluded.

The model id is ``gemini-3.5-flash-lite``, the Gemini 3.5 Flash-Lite id
in Google's published model table. This repository has no Gemini SDK and
no model setting. The saved Gemini test used ``gemini-3.8-flash``, which
is a different model.

Plain English is requested. The structured JSON parser is not used, and
its contract is left unchanged. The existing validator then runs in
prose form. Prose checks can confirm paragraph markers, numbered items,
footnotes, and a lone page number. Headings, running headers, and body
paragraphs stay unmapped, so a complete page is ``REVIEW_REQUIRED``.
That status does not certify that the English says what the Thai says.

Nothing in this module calls Gemini unless ``send`` is true. The API key
is read only on that path and is never written.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from lean_prompt import LeanPrompt, build_generate_body, build_lean_prompt
from translation_pdf import write_translation_pdf
from page_context import build_page_context
from page_structure import PageElement, PageStructure
from translation_package import TranslationPackage, assemble_translation_package
from translation_validator import (
    PROSE,
    CompletionMetadata,
    TranslationDraft,
    lines_with_thai_letters,
    validate_translation,
)


PAGES = (78, 79, 80)
ALLOWED_PAGES = (5, 6, 67, 75, 76, *range(78, 92))
MODEL_ID = "gemini-3.5-flash-lite"
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL_ID}:generateContent"
)
PRICING = "standard"
INPUT_USD_PER_MILLION = 0.30
OUTPUT_USD_PER_MILLION = 2.50
MAX_OUTPUT_TOKENS = 4096

# The saved gemini-3.8-flash page 77 call used 8248 message characters
# and 3346 prompt tokens, and 1575 Thai characters produced 541 output
# tokens. Flash-Lite tokenization can differ. Thinking tokens are not
# in this estimate.
OBSERVED_MESSAGE_CHARACTERS = 8248
OBSERVED_PROMPT_TOKENS = 3346
OBSERVED_THAI_CHARACTERS = 1575
OBSERVED_OUTPUT_TOKENS = 541

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
EXPERIMENT_ROOT = OUTPUT_DIR / "experiments" / "gemini_flash_lite_lean"
ENGLISH_ROOT = OUTPUT_DIR / "english"
SAMPLE_PAGES = tuple(range(92, 102))
EXTRACTED_PAGES_PATH = OUTPUT_DIR / "extracted_pages.json"

BLOCKED_OUTPUT_ROOTS = (
    OUTPUT_DIR / "request_json_files",
    OUTPUT_DIR / "translation_json_files",
    OUTPUT_DIR / "translation_text_files",
    OUTPUT_DIR / "translation_pdf_files",
    OUTPUT_DIR / "gemini_tests",
    OUTPUT_DIR / "context_tests",
    OUTPUT_DIR / "experiments" / "page_0077",
)
PAGE_FILES = (
    "package.json",
    "prompt.json",
    "response.json",
    "draft.json",
    "validation.json",
)


class GeminiClient(Protocol):
    """One generateContent call. A test double must not touch the network."""

    def generate(self, body: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the parsed JSON response."""


@dataclass(frozen=True)
class ExperimentResult:
    status: str
    page_dir: Path | None
    called_model: bool


def estimate_cost(message_characters: int, thai_characters: int) -> dict[str, Any]:
    """Approximate standard-tier cost. Thinking tokens are excluded."""
    input_tokens = _scale(message_characters, OBSERVED_PROMPT_TOKENS, OBSERVED_MESSAGE_CHARACTERS)
    output_tokens = _scale(thai_characters, OBSERVED_OUTPUT_TOKENS, OBSERVED_THAI_CHARACTERS)
    input_usd = input_tokens * INPUT_USD_PER_MILLION / 1_000_000
    output_usd = output_tokens * OUTPUT_USD_PER_MILLION / 1_000_000
    return {
        "approximate": True,
        "exact_tokenizer": False,
        "basis": (
            "Scaled from the saved gemini-3.8-flash page 77 call "
            f"({OBSERVED_MESSAGE_CHARACTERS} characters, {OBSERVED_PROMPT_TOKENS} prompt tokens; "
            f"{OBSERVED_THAI_CHARACTERS} Thai characters, {OBSERVED_OUTPUT_TOKENS} output tokens)."
        ),
        "message_characters": message_characters,
        "thai_characters": thai_characters,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "estimated_input_usd": round(input_usd, 6),
        "estimated_output_usd": round(output_usd, 6),
        "estimated_total_usd": round(input_usd + output_usd, 6),
        "input_usd_per_million": INPUT_USD_PER_MILLION,
        "output_usd_per_million": OUTPUT_USD_PER_MILLION,
        "pricing": PRICING,
        "thinking_tokens_included": False,
    }


def prepare_page(
    page: int,
    *,
    experiment_root: Path = EXPERIMENT_ROOT,
    extracted_pages_path: Path = EXTRACTED_PAGES_PATH,
) -> ExperimentResult:
    """Write package.json and prompt.json. Does not call Gemini."""
    _require_page(page)
    page_dir = _page_dir(experiment_root, page)
    _require_safe_directory(page_dir)
    thai = _load_page_text(extracted_pages_path, page)
    if thai is None:
        raise FileNotFoundError(f"Extracted PDF page {page} is missing.")
    context = build_page_context(page)
    package = assemble_translation_package(page, thai, context)
    prompt = build_lean_prompt(package)
    _reject_duplicate_source(prompt)
    estimate = estimate_cost(
        len(prompt.system_prompt) + len(prompt.user_prompt),
        len(prompt.source_thai),
    )
    page_dir.mkdir(parents=True, exist_ok=True)
    _write_new(page_dir / "package.json", _package_payload(package))
    _write_new(page_dir / "prompt.json", _prompt_payload(prompt, estimate))
    return ExperimentResult("prepared", page_dir, False)


def execute_page(
    page: int,
    client: GeminiClient | None = None,
    *,
    send: bool = False,
    experiment_root: Path = EXPERIMENT_ROOT,
) -> ExperimentResult:
    """Validate a mocked or live response into the existing page directory.

    ``send`` false returns before any client call. ``send`` true uses
    ``client`` when one is supplied, otherwise the urllib client.
    """
    _require_page(page)
    page_dir = _page_dir(experiment_root, page)
    _require_safe_directory(page_dir)
    for name in ("response.json", "draft.json", "validation.json"):
        if (page_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite {page_dir / name}")
    prompt_path = page_dir / "prompt.json"
    package_path = page_dir / "package.json"
    if not prompt_path.is_file() or not package_path.is_file():
        raise FileNotFoundError(f"Page {page} has no prepared package and prompt.")
    if not send:
        return ExperimentResult("not_sent", page_dir, False)

    prepared = json.loads(prompt_path.read_text(encoding="utf-8"))
    body = prepared.get("request")
    if not isinstance(body, dict):
        raise ValueError(f"Page {page} prompt.json has no request object.")
    caller = client if client is not None else UrllibGeminiClient()
    try:
        response = caller.generate(body)
    except Exception as exc:
        redacted = _redact(str(exc))
        _write_new(
            page_dir / "response.json",
            {"model": MODEL_ID, "error": redacted, "called_model": True},
        )
        _write_failure(page_dir, page, redacted)
        return ExperimentResult("failed", page_dir, True)

    stored = _redact_value(response, _secret())
    text, usage, finish_reason, error = _read_response(stored)
    _write_new(
        page_dir / "response.json",
        {
            "model": MODEL_ID,
            "finish_reason": finish_reason,
            "usage": usage,
            "response": stored,
            "called_model": True,
        },
    )
    if error or not text.strip():
        message = error or "The model response has no translation text."
        _write_failure(page_dir, page, message, truncated=finish_reason == "MAX_TOKENS")
        return ExperimentResult("failed", page_dir, True)

    draft = TranslationDraft(text=text.strip(), form=PROSE)
    _write_new(page_dir / "draft.json", _draft_payload(page, draft, None))
    structure = _structure_from_disk(package_path)
    completion = CompletionMetadata(truncated=finish_reason == "MAX_TOKENS")
    validation = validate_translation(structure, draft, completion=completion)
    payload = _validation_payload(validation)
    _write_new(page_dir / "validation.json", payload)
    if finish_reason == "MAX_TOKENS" or payload["status"] == "FAILED":
        status = "failed"
    elif payload["status"] == "REVIEW_REQUIRED":
        status = "structural_review"
    else:
        status = str(payload["status"]).lower()
    return ExperimentResult(status, page_dir, True)


class UrllibGeminiClient:
    """Standard generateContent client. Constructing it does not connect."""

    def generate(self, body: Mapping[str, Any]) -> Mapping[str, Any]:
        key = _api_key()
        request = urllib.request.Request(
            API_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            detail = detail.replace(key, "[redacted]")
            raise RuntimeError(f"Gemini HTTP {exc.code}: {detail[:500]}") from None
        return json.loads(raw.replace(key, "[redacted]"))


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, value = stripped.split("=", 1)
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip('"').strip("'")
                break
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return key


def _read_response(
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, Any] | None, str | None, str | None]:
    usage = payload.get("usageMetadata")
    usage_record = dict(usage) if isinstance(usage, Mapping) else None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        prompt_feedback = payload.get("promptFeedback")
        reason = ""
        if isinstance(prompt_feedback, Mapping):
            reason = str(prompt_feedback.get("blockReason") or "")
        return "", usage_record, None, reason or "The response has no candidates."
    candidate = candidates[0]
    if not isinstance(candidate, Mapping):
        return "", usage_record, None, "The first candidate is not an object."
    finish = candidate.get("finishReason")
    finish_reason = finish if isinstance(finish, str) else None
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, Mapping) else None
    if not isinstance(parts, list):
        return "", usage_record, finish_reason, "The candidate has no content parts."
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping) or part.get("thought") is True:
            continue
        text = part.get("text")
        if isinstance(text, str):
            texts.append(text)
    return "".join(texts), usage_record, finish_reason, None


def _structure_from_disk(path: Path) -> PageStructure:
    """Use the structure saved at prepare time, including neighbor-aware fragments."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    structure = payload.get("structure")
    if not isinstance(structure, Mapping):
        raise ValueError(f"{path} has no page structure.")
    elements: list[PageElement] = []
    for record in structure.get("elements") or []:
        if not isinstance(record, Mapping):
            continue
        elements.append(
            PageElement(
                element_id=str(record.get("element_id") or ""),
                kind=str(record.get("kind") or ""),
                order=int(record.get("order") or 0),
                text=str(record.get("text") or ""),
                number=record.get("number") if isinstance(record.get("number"), str) else None,
                occurrence=int(record.get("occurrence") or 0),
                confidence=str(record.get("confidence") or ""),
                reason=str(record.get("reason") or ""),
            )
        )
    warnings = structure.get("warnings") or []
    return PageStructure(
        pdf_page=payload.get("pdf_page") if isinstance(payload.get("pdf_page"), int) else None,
        elements=tuple(elements),
        warnings=tuple(dict(warning) for warning in warnings if isinstance(warning, Mapping)),
        detection_status=str(structure.get("detection_status") or ""),
    )


def _package_payload(package: TranslationPackage) -> dict[str, Any]:
    structure = package.structure
    separated = package.separated_context
    return {
        "pdf_page": package.pdf_page,
        "status": package.status,
        "reference_support": package.reference_support,
        "mapping_status": package.mapping_status,
        "source_thai": package.source_thai,
        "conditions": [
            {"severity": condition.severity, "code": condition.code, "message": condition.message}
            for condition in package.conditions
        ],
        "structure": None
        if structure is None
        else {
            "detection_status": structure.detection_status,
            "warnings": [dict(warning) for warning in structure.warnings],
            "elements": [
                {
                    "element_id": element.element_id,
                    "kind": element.kind,
                    "order": element.order,
                    "number": element.number,
                    "occurrence": element.occurrence,
                    "confidence": element.confidence,
                    "reason": element.reason,
                    "text": element.text,
                }
                for element in structure.elements
            ],
        },
        "supporting_references": [
            {
                "id": reference.id,
                "display_english": reference.display_english,
                "removed_numbering": reference.removed_numbering,
            }
            for reference in package.supporting_references
        ],
        "context_only_reference_ids": []
        if separated is None
        else list(separated.context_only_reference_ids),
        "withheld_reference_ids": [] if separated is None else list(separated.withheld_reference_ids),
        "unresolved_reference_ids": []
        if separated is None
        else [str(record.get("id")) for record in separated.unresolved_references],
        "context_warnings": [] if separated is None else [dict(warning) for warning in separated.warnings],
        "neighbor_text_included_in_prompt": False,
        "neighbor_exclusion_reason": (
            "Each target page already contains the fragment printed on it. "
            "Neighboring pages were used by the structure detector and were not copied into the prompt."
        ),
        "omitted_from_prompt": [
            "siam_pali",
            "bilara_pali",
            "original_english",
            "element_text_repetition",
            "neighbor_thai",
        ],
    }


def _prompt_payload(prompt: LeanPrompt, estimate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "pdf_page": prompt.pdf_page,
        "model": MODEL_ID,
        "model_id_source": (
            "Google's published Gemini 3.5 Flash-Lite model id is gemini-3.5-flash-lite. "
            "This repository has no Gemini SDK configuration. "
            "The saved test model gemini-3.8-flash is not Flash-Lite."
        ),
        "endpoint": API_URL,
        "pricing": PRICING,
        "batch": False,
        "thinking": {
            "thinkingLevel": "minimal",
            "includeThoughts": False,
            "fully_disabled": False,
            "note": (
                "Gemini 3.5 Flash-Lite has no thinking-off switch and rejects thinkingBudget 0. "
                "minimal is the documented default and the closest setting. "
                "It can still emit a small number of thinking tokens on a complex page."
            ),
        },
        "output_form": prompt.output_form,
        "structured_parser_used": False,
        "validation_note": (
            "The draft is prose. The structured JSON parser is not used. "
            "Prose validation checks numbered structure and leaves headings, headers, "
            "and paragraphs unmapped, so a complete page remains REVIEW_REQUIRED. "
            "That result does not certify semantic accuracy."
        ),
        "approved_reference_ids": list(prompt.approved_reference_ids),
        "glossary": [{"thai": thai, "english": english} for thai, english in prompt.glossary],
        "neighbor_text_included": prompt.neighbor_text_included,
        "system_prompt": prompt.system_prompt,
        "user_prompt": prompt.user_prompt,
        "estimate": dict(estimate),
        "request": build_generate_body(prompt, MAX_OUTPUT_TOKENS),
    }


def _draft_payload(page: int, draft: TranslationDraft | None, error: str | None) -> dict[str, Any]:
    return {
        "pdf_page": page,
        "form": None if draft is None else draft.form,
        "text": None if draft is None else draft.text,
        "blocks": None,
        "error": error,
        "accepted_translation": False,
        "structured_parser_used": False,
        "note": (
            "Plain English is not split into element blocks. "
            "Structural checks are the validator's prose checks and do not certify semantic accuracy."
        ),
    }


def _validation_payload(result: Any) -> dict[str, Any]:
    return {
        "status": result.status,
        "certifies_semantic_accuracy": result.certifies_semantic_accuracy,
        "prose_validation": True,
        "note": (
            "REVIEW_REQUIRED is expected for prose because headings, headers, and paragraphs "
            "are not bound to element ids. This report does not prove the translation is accurate."
        ),
        "checks": [
            {
                "code": check.code,
                "status": check.status,
                "element_ids": list(check.element_ids),
                "reason": check.reason,
            }
            for check in result.checks
        ],
        "warnings": [dict(warning) for warning in result.warnings],
    }


def _write_failure(page_dir: Path, page: int, message: str, truncated: bool = False) -> None:
    _write_new(page_dir / "draft.json", _draft_payload(page, None, message))
    _write_new(
        page_dir / "validation.json",
        {
            "status": "FAILED" if truncated or message else "not_run",
            "certifies_semantic_accuracy": False,
            "prose_validation": True,
            "reason": message,
            "checks": [
                {
                    "code": "truncated" if truncated else "model_error",
                    "status": "FAILED",
                    "element_ids": [],
                    "reason": message,
                }
            ],
            "warnings": [],
        },
    )


def _reject_duplicate_source(prompt: LeanPrompt) -> None:
    if not prompt.source_thai:
        return
    combined = prompt.system_prompt + "\n" + prompt.user_prompt
    if combined.count(prompt.source_thai) != 1:
        raise ValueError("The Thai source is not present exactly once.")
    if prompt.source_thai in prompt.system_prompt:
        raise ValueError("The Thai source was copied into the system prompt.")


def _require_page(page: int) -> None:
    if page not in ALLOWED_PAGES:
        raise ValueError(f"This experiment accepts PDF pages {ALLOWED_PAGES} only.")


def _page_dir(root: Path, page: int) -> Path:
    return root / f"page_{page:04d}"


def _require_safe_directory(page_dir: Path) -> None:
    resolved = page_dir.resolve()
    for root in BLOCKED_OUTPUT_ROOTS:
        blocked = root.resolve()
        if resolved == blocked or _is_inside(resolved, blocked):
            raise ValueError(f"Refusing to write under {root}")
    if resolved.name == "page_0077" or "page_0077" in resolved.parts:
        raise ValueError("Refusing to write a page 77 artifact.")


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _write_new(path: Path, payload: Any) -> None:
    _require_safe_directory(path.parent)
    text = json.dumps(_redact_value(payload, _secret()), ensure_ascii=False, indent=2)
    text = _redact(text) + "\n"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite {path}") from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def _secret() -> str:
    """Return the API key for redaction. An empty string means no key is available."""
    try:
        return _api_key()
    except RuntimeError:
        return ""


def _redact(text: str) -> str:
    key = _secret()
    if key:
        text = text.replace(key, "[redacted]")
    return text


def _redact_value(value: Any, secret: str) -> Any:
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, list):
        return [_redact_value(item, secret) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _redact_value(item, secret) for key, item in value.items()}
    return value


def _load_page_text(path: Path, page: int) -> str | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return None
    for record in payload:
        if isinstance(record, Mapping) and int(record.get("page", -1)) == page:
            text = record.get("text")
            return text if isinstance(text, str) else None
    return None


def _scale(amount: int, observed_tokens: int, observed_amount: int) -> int:
    if observed_amount <= 0:
        return 0
    return int(round(amount * observed_tokens / observed_amount))


def publish_sutta_sample(
    pages: tuple[int, ...] = SAMPLE_PAGES,
    client: GeminiClient | None = None,
    *,
    send: bool = False,
    english_root: Path = ENGLISH_ROOT,
    extracted_pages_path: Path = EXTRACTED_PAGES_PATH,
) -> list[ExperimentResult]:
    """Translate a short sutta sample into the English type folders.

    A structural failure, an ellipsis, or a rejected running header gets
    one new call. Page 77 is refused. An existing page file is left as it is.
    """
    results: list[ExperimentResult] = []
    for page in pages:
        if page == 77 or page not in SAMPLE_PAGES:
            raise ValueError(f"This sample accepts PDF pages {SAMPLE_PAGES} only.")
        result = _publish_one(
            page,
            client,
            send=send,
            english_root=english_root,
            extracted_pages_path=extracted_pages_path,
        )
        results.append(result)
    return results


def _publish_one(
    page: int,
    client: GeminiClient | None,
    *,
    send: bool,
    english_root: Path,
    extracted_pages_path: Path,
) -> ExperimentResult:
    targets = _english_targets(english_root, page)
    _require_safe_directory(targets["packages"].parent)
    for path in targets.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    thai = _load_page_text(extracted_pages_path, page)
    if thai is None:
        raise FileNotFoundError(f"Extracted PDF page {page} is missing.")
    package = assemble_translation_package(page, thai, build_page_context(page))
    prompt = build_lean_prompt(package)
    _reject_duplicate_source(prompt)
    estimate = estimate_cost(len(prompt.system_prompt) + len(prompt.user_prompt), len(prompt.source_thai))
    for path in targets.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _write_new(targets["packages"], _package_payload(package))
    _write_new(targets["prompts"], _prompt_payload(prompt, estimate))
    if not send:
        return ExperimentResult("prepared", targets["packages"].parent, False)

    caller = client if client is not None else UrllibGeminiClient()
    body = build_generate_body(prompt, MAX_OUTPUT_TOKENS)
    kept_text = ""
    kept_usage = None
    kept_finish = None
    kept_stored: Mapping[str, Any] | None = None
    kept_error = "The model response has no translation text."
    for _attempt in range(2):
        try:
            response = caller.generate(body)
        except Exception as exc:
            kept_error = _redact(str(exc))
            continue
        stored = _redact_value(response, _secret())
        text, usage, finish_reason, error = _read_response(stored)
        kept_text, kept_usage, kept_finish, kept_stored = text, usage, finish_reason, stored
        if error or not text.strip():
            kept_error = error or "The model response has no translation text."
            continue
        problem = _sample_problem(thai, text, finish_reason)
        if problem is None and package.structure is not None:
            validation = validate_translation(
                package.structure,
                TranslationDraft(text=text.strip(), form=PROSE),
                completion=CompletionMetadata(truncated=finish_reason == "MAX_TOKENS"),
            )
            if validation.status == "FAILED":
                problem = next(
                    (check.reason for check in validation.checks if check.status == "FAILED"),
                    "A structural check failed.",
                )
        if problem is None:
            kept_error = ""
            break
        kept_error = problem
    _write_kept_sample(
        page,
        targets,
        package,
        kept_text,
        kept_usage,
        kept_finish,
        kept_stored,
        kept_error,
    )
    status = "failed" if kept_error else "structural_review"
    return ExperimentResult(status, targets["pdf"], True)


def _ellipses(text: str) -> int:
    return len(re.findall(r"\.\.\.|…", text))


def _thai_ellipses(thai: str) -> int:
    """Ellipses the Thai page prints itself, such as the repeat marks of a Saṃyutta page."""
    return len(re.findall(r"\.{2,}|…|\.\s\.\s\.|ฯลฯ", thai))


def _sample_problem(thai: str, text: str, finish_reason: str | None) -> str | None:
    if finish_reason == "MAX_TOKENS":
        return "The model output was truncated before the draft was complete."
    if _ellipses(text) > _thai_ellipses(thai):
        return "The draft adds an ellipsis. A page that stops mid-sentence should stop without one."
    if "พระสุตตันตปิฎก" in thai and "Sutta Pi" not in text:
        return "The running header is not Sutta Piṭaka."
    if "Apostle" in text or "Palika" in text:
        return "The running header used a rejected wording."
    if lines_with_thai_letters(text):
        return "The draft still contains Thai letters."
    return None


def _write_kept_sample(
    page: int,
    targets: dict[str, Path],
    package: TranslationPackage,
    text: str,
    usage: dict[str, Any] | None,
    finish_reason: str | None,
    stored: Mapping[str, Any] | None,
    problem: str,
) -> None:
    _write_new(
        targets["responses"],
        {
            "model": MODEL_ID,
            "finish_reason": finish_reason,
            "usage": usage,
            "response": stored,
            "called_model": True,
            "sample_problem": problem or None,
        },
    )
    draft = TranslationDraft(text=text.strip(), form=PROSE) if text.strip() else None
    _write_new(
        targets["drafts"],
        _draft_payload(page, draft, problem or None),
    )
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
    if draft is not None:
        write_translation_pdf(targets["pdf"], draft.text)


def _english_targets(root: Path, page: int) -> dict[str, Path]:
    name = f"page_{page:04d}"
    return {
        "packages": root / "packages" / f"{name}.json",
        "prompts": root / "prompts" / f"{name}.json",
        "responses": root / "responses" / f"{name}.json",
        "drafts": root / "drafts" / f"{name}.json",
        "checks": root / "checks" / f"{name}.json",
        "pdf": root / "pdf" / f"{name}.pdf",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the Flash-Lite lean experiment. A paid call requires --send."
    )
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--sample", action="store_true", help="Translate sutta pages 92-101 into data/output/english.")
    parser.add_argument("--pages", type=int, nargs="*")
    args = parser.parse_args()
    if args.sample:
        results = publish_sutta_sample(send=args.send)
        for result in results:
            print(f"page {result.page_dir}: {result.status}")
        if args.send:
            print("Ten sutta pages were sent. PDFs are in data/output/english/pdf.")
        else:
            print("No Gemini request was sent.")
        return 0
    chosen = tuple(args.pages) if args.pages else PAGES
    if args.send:
        for page in chosen:
            result = execute_page(page, send=True)
            print(f"page {page}: {result.status}")
        print("Standard generateContent calls were sent. Results stay in the experiment folders.")
        return 0
    total = 0.0
    for page in chosen:
        result = prepare_page(page)
        prompt = json.loads((result.page_dir / "prompt.json").read_text(encoding="utf-8"))
        estimate = prompt["estimate"]
        total += float(estimate["estimated_total_usd"])
        print(
            f"page {page}: {estimate['message_characters']} characters, "
            f"about {estimate['estimated_input_tokens']} input tokens, "
            f"about {estimate['estimated_output_tokens']} output tokens, "
            f"about ${estimate['estimated_total_usd']:.4f}"
        )
    print(f"{len(chosen)} pages, standard tier, about ${total:.4f}")
    print("No Gemini request was sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

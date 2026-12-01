"""Run one isolated Ollama attempt for PDF page 77.

The attempt is written under data/output/experiments/page_0077/.
It does not call the batch translator, and it does not write or delete
the four legacy translation folders.

Token counts are approximate. This module does not include a Qwen tokenizer.
A call is sent only when that estimate, plus the output allowance and a
safety margin, fits inside the configured num_ctx. num_ctx is never raised
automatically.
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import urlparse

from translation_package import ERROR, assemble_translation_package
from translation_prompt import build_translation_prompt, parse_structured_draft
from translation_validator import CompletionMetadata, validate_translation


PAGE = 77
MODEL = "qwen3:8b"
OLLAMA_ORIGIN = "http://127.0.0.1:11434"
DEFAULT_NUM_CTX = 32768
DEFAULT_NUM_PREDICT = 4096

# The saved qwen3:8b page 77 request used 8248 message characters and
# 4114 prompt tokens. 2 characters per token matches that run. It is
# not a measurement from a Qwen tokenizer.
APPROXIMATE_CHARS_PER_TOKEN = 2.0
CHAT_TEMPLATE_ALLOWANCE = 256
CONTEXT_SAFETY_MARGIN = 0.15

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
EXPERIMENT_ROOT = OUTPUT_DIR / "experiments" / "page_0077"
EXTRACTED_PAGES_PATH = OUTPUT_DIR / "extracted_pages.json"
CONTEXT_PATH = OUTPUT_DIR / "context_tests" / "page_0077" / "context.json"
LEGACY_OUTPUT_DIRS = (
    OUTPUT_DIR / "request_json_files",
    OUTPUT_DIR / "translation_json_files",
    OUTPUT_DIR / "translation_text_files",
    OUTPUT_DIR / "translation_pdf_files",
)


class ExperimentClient(Protocol):
    """The only network surface. Tests supply a fake."""

    def list_models(self) -> list[str]:
        """Return local model names. Raise if Ollama cannot be reached."""

    def chat(self, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Send one streaming chat and return the raw events in order."""


@dataclass(frozen=True)
class TokenEstimate:
    """An approximate prompt size. ``exact_tokenizer`` is always false."""

    message_characters: int
    approximate_tokens: int
    chars_per_token: float
    chat_template_allowance: int
    method: str
    exact_tokenizer: bool


@dataclass(frozen=True)
class ExperimentResult:
    status: str
    attempt_dir: Path | None
    called_model: bool
    structural_status: str | None


def estimate_prompt_tokens(message_characters: int) -> TokenEstimate:
    """Estimate prompt tokens from character length. This is approximate."""
    if message_characters < 0:
        raise ValueError("message_characters cannot be negative")
    scaled = math.ceil(message_characters / APPROXIMATE_CHARS_PER_TOKEN)
    return TokenEstimate(
        message_characters=message_characters,
        approximate_tokens=scaled + CHAT_TEMPLATE_ALLOWANCE,
        chars_per_token=APPROXIMATE_CHARS_PER_TOKEN,
        chat_template_allowance=CHAT_TEMPLATE_ALLOWANCE,
        method=(
            "approximate: ceil(message_characters / 2) + 256 chat-template allowance. "
            "The divisor comes from the saved qwen3:8b page 77 run "
            "(8248 characters, 4114 prompt tokens). No Qwen tokenizer is used."
        ),
        exact_tokenizer=False,
    )


def context_budget_allows(estimate: TokenEstimate, num_predict: int, num_ctx: int) -> bool:
    """True when the approximate prompt and the output cap fit under the margin."""
    if num_ctx <= 0 or num_predict <= 0:
        return False
    needed = estimate.approximate_tokens + num_predict
    allowed = math.floor(num_ctx * (1 - CONTEXT_SAFETY_MARGIN))
    return needed <= allowed


def run_page_77_experiment(
    client: ExperimentClient,
    *,
    page: int = PAGE,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    model: str = MODEL,
    experiment_root: Path = EXPERIMENT_ROOT,
    extracted_pages_path: Path = EXTRACTED_PAGES_PATH,
    context_path: Path = CONTEXT_PATH,
    clock: Callable[[], datetime] | None = None,
) -> ExperimentResult:
    """Prepare and, when the budget allows, send one page 77 request.

    ``page`` other than 77 is rejected before any file or network work.
    """
    if page != PAGE:
        return ExperimentResult("rejected_page", None, False, None)
    if _under_legacy(experiment_root):
        return ExperimentResult("rejected_output_path", None, False, None)

    now = clock if clock is not None else _utc_now
    started = now()
    source = _load_page_text(extracted_pages_path, PAGE)
    context = _load_json(context_path)
    package = assemble_translation_package(PAGE, source, context if isinstance(context, dict) else None)
    prompt = build_translation_prompt(package)
    payload = _ollama_payload(prompt.system_prompt, prompt.user_prompt, model, num_ctx, num_predict)
    attempt = _allocate_attempt(experiment_root, _stamp(started))
    _write_json(attempt / "request.json", payload)

    message_characters = len(prompt.system_prompt) + len(prompt.user_prompt)
    estimate = estimate_prompt_tokens(message_characters)
    if package.status == ERROR or package.structure is None or not context_budget_allows(estimate, num_predict, num_ctx):
        reason = _budget_reason(package.status, package.structure is None, estimate, num_predict, num_ctx)
        _finish(
            attempt,
            started,
            now(),
            status="budget_rejected" if package.status != ERROR and package.structure is not None else "not_sent",
            model=model,
            num_ctx=num_ctx,
            num_predict=num_predict,
            estimate=estimate,
            called_model=False,
            structural_status=None,
            errors=[reason],
            usage=None,
        )
        return ExperimentResult(
            "budget_rejected" if package.status != ERROR and package.structure is not None else "not_sent",
            attempt,
            False,
            None,
        )

    try:
        names = client.list_models()
    except (OSError, urllib.error.URLError) as exc:
        _finish(
            attempt,
            started,
            now(),
            status="unreachable",
            model=model,
            num_ctx=num_ctx,
            num_predict=num_predict,
            estimate=estimate,
            called_model=False,
            structural_status=None,
            errors=[f"Ollama is not reachable: {exc}"],
            usage=None,
        )
        return ExperimentResult("unreachable", attempt, False, None)
    if not _model_available(names, model):
        _finish(
            attempt,
            started,
            now(),
            status="model_unavailable",
            model=model,
            num_ctx=num_ctx,
            num_predict=num_predict,
            estimate=estimate,
            called_model=False,
            structural_status=None,
            errors=[f"Local Ollama does not list {model}."],
            usage=None,
        )
        return ExperimentResult("model_unavailable", attempt, False, None)

    try:
        events = client.chat(payload)
    except Exception as exc:
        _finish(
            attempt,
            started,
            now(),
            status="failed",
            model=model,
            num_ctx=num_ctx,
            num_predict=num_predict,
            estimate=estimate,
            called_model=True,
            structural_status=None,
            errors=[f"The model call failed: {exc}"],
            usage=None,
        )
        return ExperimentResult("failed", attempt, True, None)

    content = _content(events)
    _write_json(attempt / "response.json", {"events": events, "content": content})
    done = _done_event(events)
    usage = _usage(done)
    truncated = done.get("done_reason") == "length"
    parsed = parse_structured_draft(content)
    if parsed.draft is None or parsed.error:
        _write_json(
            attempt / "draft.json",
            {"draft": None, "error": parsed.error or "The response did not parse."},
        )
        _write_json(
            attempt / "validation.json",
            {
                "status": "not_run",
                "reason": parsed.error or "The response did not parse.",
                "certifies_semantic_accuracy": False,
            },
        )
        errors = [parsed.error or "The response did not parse."]
        if truncated:
            errors.append("Ollama done_reason is length.")
        _finish(
            attempt,
            started,
            now(),
            status="failed",
            model=model,
            num_ctx=num_ctx,
            num_predict=num_predict,
            estimate=estimate,
            called_model=True,
            structural_status=None,
            errors=errors,
            usage=usage,
        )
        return ExperimentResult("failed", attempt, True, None)

    draft = parsed.draft
    _write_json(
        attempt / "draft.json",
        {
            "pdf_page": PAGE,
            "form": draft.form,
            "blocks": [{"element_id": block.element_id, "text": block.text} for block in draft.blocks or ()],
            "error": None,
            "accepted_translation": False,
        },
    )
    completion = CompletionMetadata(truncated=truncated)
    assert package.structure is not None
    validation = validate_translation(
        package.structure,
        draft,
        completion=completion,
        translation_format=prompt.translation_format,
    )
    _write_json(attempt / "validation.json", _validation_payload(validation))
    structural = validation.status
    status = "structural_pass" if structural == "PASS" and not truncated else "failed"
    errors = []
    if truncated:
        errors.append("Ollama done_reason is length.")
    if structural != "PASS":
        errors.append(f"Structural validation status is {structural}.")
    _finish(
        attempt,
        started,
        now(),
        status=status,
        model=model,
        num_ctx=num_ctx,
        num_predict=num_predict,
        estimate=estimate,
        called_model=True,
        structural_status=structural,
        errors=errors,
        usage=usage,
    )
    return ExperimentResult(status, attempt, True, structural)


class UrllibOllamaClient:
    """Local Ollama chat client. Constructing it does not open a connection."""

    def list_models(self) -> list[str]:
        request = urllib.request.Request(f"{OLLAMA_ORIGIN}/api/tags", method="GET")
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        names: list[str] = []
        for model in payload.get("models") or []:
            name = model.get("name")
            if isinstance(name, str):
                names.append(name)
        return names

    def chat(self, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        request = urllib.request.Request(
            f"{OLLAMA_ORIGIN}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        events: list[dict[str, Any]] = []
        with urllib.request.urlopen(request, timeout=7200) as response:
            for raw in response:
                if not raw.strip():
                    continue
                events.append(json.loads(raw.decode("utf-8")))
                if events[-1].get("done"):
                    break
        return events


def _ollama_payload(
    system_prompt: str,
    user_prompt: str,
    model: str,
    num_ctx: int,
    num_predict: int,
) -> dict[str, Any]:
    return {
        "model": model,
        "stream": True,
        "think": False,
        "options": {
            "temperature": 0,
            "seed": PAGE,
            "top_p": 1,
            "top_k": 1,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }


def _allocate_attempt(root: Path, stamp: str) -> Path:
    """Create a new attempt directory. An existing directory is left as it is."""
    root.mkdir(parents=True, exist_ok=True)
    candidates = [root / stamp]
    candidates.extend(root / f"{stamp}_{index}" for index in range(2, 1000))
    for candidate in candidates:
        try:
            candidate.mkdir(parents=False, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(f"No free attempt directory under {root}")


def _finish(
    attempt: Path,
    started: datetime,
    finished: datetime,
    *,
    status: str,
    model: str,
    num_ctx: int,
    num_predict: int,
    estimate: TokenEstimate,
    called_model: bool,
    structural_status: str | None,
    errors: list[str],
    usage: dict[str, int] | None,
) -> None:
    _write_json(
        attempt / "metadata.json",
        {
            "pdf_page": PAGE,
            "model": model,
            "endpoint": f"{OLLAMA_ORIGIN}/api/chat",
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": 0,
            "seed": PAGE,
            "think": False,
            "status": status,
            "structural_status": structural_status,
            "accepted_translation": False,
            "certifies_semantic_accuracy": False,
            "called_model": called_model,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "duration_seconds": (finished - started).total_seconds(),
            "token_estimate": {
                "approximate": True,
                "exact_tokenizer": estimate.exact_tokenizer,
                "message_characters": estimate.message_characters,
                "approximate_tokens": estimate.approximate_tokens,
                "chars_per_token": estimate.chars_per_token,
                "chat_template_allowance": estimate.chat_template_allowance,
                "method": estimate.method,
                "safety_margin": CONTEXT_SAFETY_MARGIN,
            },
            "token_usage": usage,
            "errors": errors,
        },
    )


def _budget_reason(
    package_status: str,
    missing_structure: bool,
    estimate: TokenEstimate,
    num_predict: int,
    num_ctx: int,
) -> str:
    if package_status == ERROR:
        return "The translation package is not ready. The model was not called."
    if missing_structure:
        return "The page has no structure. The model was not called."
    allowed = math.floor(num_ctx * (1 - CONTEXT_SAFETY_MARGIN))
    needed = estimate.approximate_tokens + num_predict
    return (
        "Approximate prompt tokens plus num_predict do not fit in num_ctx "
        f"with a {CONTEXT_SAFETY_MARGIN:.0%} safety margin "
        f"({needed} needed, {allowed} allowed). The model was not called. "
        "num_ctx was not increased."
    )


def _validation_payload(result: Any) -> dict[str, Any]:
    return {
        "status": result.status,
        "certifies_semantic_accuracy": result.certifies_semantic_accuracy,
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


def _content(events: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for event in events:
        message = event.get("message") or {}
        piece = message.get("content") if isinstance(message, dict) else ""
        if isinstance(piece, str):
            parts.append(piece)
    return "".join(parts)


def _done_event(events: list[dict[str, Any]]) -> dict[str, Any]:
    for event in reversed(events):
        if event.get("done"):
            return event
    return {}


def _usage(event: Mapping[str, Any]) -> dict[str, int] | None:
    usage: dict[str, int] = {}
    for key in ("prompt_eval_count", "eval_count"):
        value = event.get(key)
        if isinstance(value, int):
            usage[key] = value
    return usage or None


def _model_available(names: list[str], model: str) -> bool:
    return any(name == model or name.startswith(model + ":") for name in names)


def _under_legacy(path: Path) -> bool:
    resolved = path.resolve()
    for legacy in LEGACY_OUTPUT_DIRS:
        legacy_resolved = legacy.resolve()
        if resolved == legacy_resolved:
            return True
        try:
            resolved.relative_to(legacy_resolved)
        except ValueError:
            continue
        else:
            return True
    return False


def _load_page_text(path: Path, page: int) -> str | None:
    payload = _load_json(path)
    if not isinstance(payload, list):
        return None
    for record in payload:
        if isinstance(record, dict) and int(record.get("page", -1)) == page:
            text = record.get("text")
            return text if isinstance(text, str) else None
    return None


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _stamp(moment: datetime) -> str:
    return "attempt_" + moment.strftime("%Y%m%dT%H%M%S%fZ")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _cli_origin_is_local() -> bool:
    parsed = urlparse(OLLAMA_ORIGIN)
    return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}


def main() -> int:
    if not _cli_origin_is_local():
        raise SystemExit("Refusing a non-local Ollama origin.")
    parser = argparse.ArgumentParser(description="One isolated Ollama attempt for PDF page 77.")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    result = run_page_77_experiment(
        UrllibOllamaClient(),
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        model=args.model,
    )
    print(f"{result.status} {result.attempt_dir}")
    return 0 if result.status == "structural_pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

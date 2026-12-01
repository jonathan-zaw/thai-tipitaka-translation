"""Gemini generateContent client for an explicitly authorized live run.

This follows the repository's existing REST client: urllib, the
``x-goog-api-key`` header, and a ``generateContent`` JSON body. There is
no Gemini SDK in the dependency list. Importing this module does not
open a socket. ``GeminiRestClient.generate_text`` is the only method
that can, and only when it is called with the default opener.

The API key is read from ``GEMINI_API_KEY`` or the repository ``.env``
at call time. It is not printed, logged, or written into an audit.
A present key does not authorize a call.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = "gemini-3.5-flash-lite"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
MAX_OUTPUT_TOKENS = 4096

_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFETY_FINISH = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)

Opener = Callable[[str, bytes, dict[str, str], float], tuple[int, bytes]]


class GeminiTransportError(RuntimeError):
    """One transport failure. ``retryable`` is false for auth and malformed bodies."""

    def __init__(self, kind: str, retryable: bool, status: int | None, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status = status


class GeminiCallError(RuntimeError):
    """The Gemini call stopped. ``model_id`` is the requested model, never a substitute."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        model_id: str,
        attempts: int,
        retryable: bool,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.model_id = model_id
        self.attempts = attempts
        self.retryable = retryable
        self.status = status


class GeminiRestClient:
    """One model id per call. Retries do not switch models.

    ``uses_network`` is true only for the default urllib opener. A test
    opener keeps it false, so a unit test cannot be mistaken for a live call.
    """

    def __init__(
        self,
        *,
        opener: Opener | None = None,
        timeout: float = 180,
        max_retries: int = 2,
        retry_pause: float = 0,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        self.opener = urllib_opener if opener is None else opener
        self.uses_network = opener is None
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_pause = retry_pause
        self.max_output_tokens = max_output_tokens
        self.last_attempts = 0

    def __repr__(self) -> str:
        return f"GeminiRestClient(max_retries={self.max_retries}, uses_network={self.uses_network})"

    def generate_text(self, *, model_id: str, prompt: str) -> str:
        """Return the model text. The requested ``model_id`` is used on every attempt."""
        endpoint = generate_content_url(model_id)
        key = require_api_key()
        body = build_generate_request(model_id, prompt, max_output_tokens=self.max_output_tokens)
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        attempt = 0
        while True:
            attempt += 1
            self.last_attempts = attempt
            try:
                status, raw = self.opener(endpoint, payload, headers, self.timeout)
            except GeminiTransportError as exc:
                redacted = GeminiTransportError(exc.kind, exc.retryable, exc.status, redact_text(str(exc), key))
                if redacted.retryable and attempt <= self.max_retries:
                    self._pause(attempt)
                    continue
                raise _call_error(redacted, model_id, attempt) from None
            text = redact_text(raw.decode("utf-8", errors="replace"), key)
            if status != 200:
                kind, retryable, message = classify_http_status(status, text)
                if retryable and attempt <= self.max_retries:
                    self._pause(attempt)
                    continue
                raise GeminiCallError(
                    kind,
                    message,
                    model_id=model_id,
                    attempts=attempt,
                    retryable=retryable,
                    status=status,
                )
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise GeminiCallError(
                    "malformed",
                    "The Gemini response was not JSON.",
                    model_id=model_id,
                    attempts=attempt,
                    retryable=False,
                    status=status,
                ) from exc
            extracted, error = extract_response_text(parsed)
            if error or not extracted.strip():
                raise GeminiCallError(
                    "malformed",
                    error or "The Gemini response has no text.",
                    model_id=model_id,
                    attempts=attempt,
                    retryable=False,
                    status=status,
                )
            return extracted

    def _pause(self, attempt: int) -> None:
        if self.retry_pause > 0:
            time.sleep(self.retry_pause * attempt)


class GeminiTransport:
    """Adapter from the workflow gateway to ``GeminiRestClient``."""

    def __init__(self, client: GeminiRestClient) -> None:
        self.client = client

    @property
    def uses_network(self) -> bool:
        return self.client.uses_network

    def __call__(self, purpose: str, model_id: str, prompt: str) -> str:
        del purpose
        text = self.client.generate_text(model_id=model_id, prompt=prompt)
        self.last_attempts = self.client.last_attempts
        return text


def generate_content_url(model_id: str) -> str:
    """Documented generateContent URL. The model id is not replaced later."""
    if not isinstance(model_id, str) or not _MODEL_RE.fullmatch(model_id):
        raise ValueError("The Gemini model id contains unsupported characters")
    return f"{API_ROOT}/{quote(model_id, safe='')}:generateContent"


def build_generate_request(model_id: str, prompt: str, *, max_output_tokens: int = MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    """JSON body for one user message.

    Flash-Lite keeps the repository's ``thinkingLevel: minimal`` setting
    because that model rejects ``thinkingBudget: 0``. Other model ids do
    not receive that setting, and a failure does not switch the model.
    ``responseMimeType`` asks for JSON because the workflow parsers require it.
    """
    generation: dict[str, Any] = {
        "maxOutputTokens": max_output_tokens,
        "responseMimeType": "application/json",
    }
    if "flash-lite" in model_id.lower():
        generation["thinkingConfig"] = {"thinkingLevel": "minimal", "includeThoughts": False}
    return {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": generation,
    }


def extract_response_text(payload: Mapping[str, Any] | Any) -> tuple[str, str | None]:
    """Read candidate text. Thought parts are skipped. An empty candidate is an error."""
    if not isinstance(payload, Mapping):
        return "", "The Gemini response was not an object."
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = payload.get("promptFeedback")
        reason = ""
        if isinstance(feedback, Mapping):
            reason = str(feedback.get("blockReason") or "")
        return "", reason or "The response has no candidates."
    candidate = candidates[0]
    if not isinstance(candidate, Mapping):
        return "", "The first candidate is not an object."
    finish = candidate.get("finishReason")
    if isinstance(finish, str) and finish in _SAFETY_FINISH:
        return "", f"The response finished with {finish}."
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, Mapping) else None
    if not isinstance(parts, list):
        return "", "The candidate has no content parts."
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping) or part.get("thought") is True:
            continue
        text = part.get("text")
        if isinstance(text, str):
            texts.append(text)
    return "".join(texts), None


def classify_http_status(status: int, body: str) -> tuple[str, bool, str]:
    """Map an HTTP status to a kind. The body is not copied into the message."""
    if status in {401, 403} or any(token in body for token in ("API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED")):
        return "auth", False, f"Gemini authentication failed (HTTP {status})."
    if status == 429 or "RESOURCE_EXHAUSTED" in body:
        return "rate_limit", True, f"Gemini rate limit (HTTP {status})."
    if status in {408, 500, 502, 503, 504}:
        return "api", True, f"Gemini temporary API error (HTTP {status})."
    return "api", False, f"Gemini API error (HTTP {status})."


def urllib_opener(url: str, data: bytes, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    """POST one request. HTTP errors return their status. Timeouts are retryable."""
    request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except TimeoutError as exc:
        raise GeminiTransportError("timeout", True, None, "The Gemini request timed out.") from exc
    except urllib.error.URLError as exc:
        if _is_timeout(exc.reason):
            raise GeminiTransportError("timeout", True, None, "The Gemini request timed out.") from exc
        raise GeminiTransportError("api", True, None, "The Gemini connection failed.") from exc


def require_api_key() -> str:
    """Return the configured key. This does not authorize a network call."""
    key = _read_api_key()
    if not key:
        raise GeminiCallError(
            "auth",
            "GEMINI_API_KEY is not set.",
            model_id="",
            attempts=0,
            retryable=False,
            status=None,
        )
    return key


def redact_known_secrets(text: str) -> str:
    """Remove a configured key from text that is about to be stored."""
    key = _read_api_key()
    if not key:
        return text
    return text.replace(key, "[redacted]")


def redact_text(text: str, key: str) -> str:
    if key:
        return text.replace(key, "[redacted]")
    return text


def _read_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        if name.strip() == "GEMINI_API_KEY":
            return value.strip().strip('"').strip("'")
    return ""


def _call_error(exc: GeminiTransportError, model_id: str, attempts: int) -> GeminiCallError:
    return GeminiCallError(
        exc.kind,
        str(exc),
        model_id=model_id,
        attempts=attempts,
        retryable=exc.retryable,
        status=exc.status,
    )


def _is_timeout(reason: object) -> bool:
    import socket

    return isinstance(reason, (TimeoutError, socket.timeout))

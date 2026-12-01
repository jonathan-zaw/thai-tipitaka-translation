"""Model gateway. Mock mode stays local.

Live mode calls a transport only when ``live_models_authorized`` is true
and a transport was attached. An API key is not a transport and is not
authorization. This module does not import an HTTP client. The Gemini
client lives in ``pipeline_gemini`` and is attached by the live runner.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


MOCK = "mock"
LIVE = "live"
MODES = frozenset({MOCK, LIVE})

Handler = Callable[[str, str, str], str]

_SECRET_RE = re.compile(r"(api[_-]?key\s*[:=]|authorization\s*:\s*bearer\s+\S)", re.IGNORECASE)


class ModelCallRefused(RuntimeError):
    """A model call was refused before any network request."""


class BudgetExhausted(RuntimeError):
    """The configured call budget was reached before this request was sent."""


@dataclass(frozen=True)
class ModelExchange:
    """One exchange. ``network_requested`` is true only for a network transport."""

    purpose: str
    model_id: str
    prompt: str
    response: str
    network_requested: bool = False
    attempts: int = 1


class ModelGateway:
    """Execute a configured model call, or refuse it.

    ``mode='live'`` raises whether or not authorization is set. Authorization
    without a network client still stops before a request. That limitation
    is intentional until a live run is explicitly built and authorized.
    """

    def __init__(
        self,
        *,
        mode: str = MOCK,
        live_models_authorized: bool = False,
        handler: Handler | None = None,
        transport: Handler | None = None,
        max_calls: int | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError("Model mode is mock or live")
        if max_calls is not None and max_calls < 1:
            raise ValueError("A call budget must be at least 1")
        self.mode = mode
        self.live_models_authorized = live_models_authorized
        self.handler = handler
        self.transport = transport
        self.max_calls = max_calls
        self.exchanges: list[ModelExchange] = []
        self.call_log: list[dict[str, object]] = []
        self.calls_used = 0
        self.network_requested = False

    def complete(self, *, purpose: str, model_id: str, prompt: str) -> str:
        """Return raw response text. Unauthorized live mode does not call the transport."""
        if not purpose.strip() or not model_id.strip():
            raise ValueError("A model call needs a purpose and a model id")
        if _SECRET_RE.search(prompt):
            raise ModelCallRefused("Refusing a prompt that contains a credential. No request was sent.")
        if self.mode != MOCK:
            return self._live(purpose, model_id, prompt)
        if self.handler is None:
            raise ModelCallRefused("Mock mode has no local handler. No network request was sent.")
        response = self.handler(purpose, model_id, prompt)
        if not isinstance(response, str):
            raise TypeError("A model handler returns the raw response text")
        self._record(purpose, model_id, prompt, response, attempts=1, outcome="ok", error_kind=None)
        return response

    def _live(self, purpose: str, model_id: str, prompt: str) -> str:
        if not self.live_models_authorized:
            raise ModelCallRefused(
                "Live model execution is not authorized. No network request was sent."
            )
        if self.transport is None:
            raise ModelCallRefused(
                "Live mode has no transport attached. No network request was sent."
            )
        if self.max_calls is not None and self.calls_used >= self.max_calls:
            self.call_log.append(
                {
                    "purpose": purpose,
                    "model_id": model_id,
                    "outcome": "budget_exhausted",
                    "error_kind": "budget",
                    "attempts": 0,
                    "network_requested": self.network_requested,
                }
            )
            raise BudgetExhausted(
                f"The call budget of {self.max_calls} was reached. No further request was sent."
            )
        self.calls_used += 1
        if getattr(self.transport, "uses_network", False):
            self.network_requested = True
        try:
            response = self.transport(purpose, model_id, prompt)
        except Exception as exc:
            self._record(
                purpose,
                model_id,
                prompt,
                "",
                attempts=int(getattr(exc, "attempts", 1) or 1),
                outcome="error",
                error_kind=str(getattr(exc, "kind", type(exc).__name__)),
            )
            raise
        if not isinstance(response, str):
            raise TypeError("A model transport returns the raw response text")
        attempts = int(getattr(self.transport, "last_attempts", 1) or 1)
        self._record(purpose, model_id, prompt, response, attempts=attempts, outcome="ok", error_kind=None)
        return response

    def _record(
        self,
        purpose: str,
        model_id: str,
        prompt: str,
        response: str,
        *,
        attempts: int,
        outcome: str,
        error_kind: str | None,
    ) -> None:
        self.exchanges.append(
            ModelExchange(
                purpose=purpose,
                model_id=model_id,
                prompt=prompt,
                response=response,
                network_requested=self.network_requested,
                attempts=attempts,
            )
        )
        self.call_log.append(
            {
                "purpose": purpose,
                "model_id": model_id,
                "outcome": outcome,
                "error_kind": error_kind,
                "attempts": attempts,
                "network_requested": self.network_requested,
            }
        )

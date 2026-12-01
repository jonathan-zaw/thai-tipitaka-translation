"""Mocked Gemini gateway tests. No test opens a socket."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_classifier import CANONICAL  # noqa: E402
from pipeline_gemini import (
    DEFAULT_MODEL_ID,
    GeminiCallError,
    GeminiRestClient,
    GeminiTransport,
    GeminiTransportError,
    build_generate_request,
    generate_content_url,
)
from pipeline_knowledge import TERMINOLOGY, TrustedKnowledge
from pipeline_live import (
    LiveScopeRefused,
    execute_live_run,
    plan_live_pages,
)
from pipeline_models import LIVE, BudgetExhausted, ModelCallRefused, ModelGateway
from pipeline_translation import PageRequest, WorkflowConfig
from translation_workflow import main, run_page


KEY = "unit-test-key-value"
MODEL = "gemini-3.5-flash-lite"
SOURCE = "คำนำของหนังสือ\nภิกษุ ๓ รูป"
ENGLISH = "Introduction to the book.\nThree bhikkhus."


def _candidate(text: str) -> bytes:
    return json.dumps(
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}]}
    ).encode("utf-8")


def _translation_body() -> str:
    return json.dumps(
        {
            "english": ENGLISH,
            "unresolved_terms": [],
            "investigation_notes": [],
            "confidence": 0.99,
        },
        ensure_ascii=False,
    )


def _review_body(findings: list[dict] | None = None, *, uncertain: bool = False) -> str:
    return json.dumps(
        {"findings": findings or [], "uncertain": uncertain, "confidence": 0.99},
        ensure_ascii=False,
    )


def _minor_findings() -> list[dict]:
    return [
        {
            "issue_id": f"issue-{category}",
            "category": category,
            "severity": "minor",
            "source_excerpt": "คำนำของหนังสือ",
            "english_excerpt": "Introduction to the book.",
            "explanation": "A minor note recorded with both excerpts.",
            "support_refs": ["synthetic"],
        }
        for category in ("completeness", "faithfulness", "terminology", "structure", "english")
    ]


class ScriptedTransport:
    """Deterministic transport. ``uses_network`` stays false."""

    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []
        self.uses_network = False
        self.last_attempts = 1

    def __call__(self, purpose: str, model_id: str, prompt: str) -> str:
        del prompt
        self.calls.append((purpose, model_id))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if not isinstance(item, str):
            raise TypeError("scripted response must be text")
        return item


class GuardedTest(unittest.TestCase):
    def setUp(self) -> None:
        self._old_key = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = KEY
        self._urlopen = patch("urllib.request.urlopen", side_effect=AssertionError("urlopen was called"))
        self._urlopen.start()
        self.addCleanup(self._urlopen.stop)

    def tearDown(self) -> None:
        if self._old_key is None:
            os.environ.pop("GEMINI_API_KEY", None)
        else:
            os.environ["GEMINI_API_KEY"] = self._old_key

    def _page(self, page_id: str = "77", classification: str = "front matter / preface / editorial material") -> PageRequest:
        return PageRequest(
            document_id="synthetic-live",
            page_id=page_id,
            page_classification=classification,
            source_text=SOURCE,
            structural_metadata={},
        )

    def _config(self, **kwargs: object) -> WorkflowConfig:
        values: dict[str, object] = {
            "mode": LIVE,
            "live_models_authorized": True,
            "translator_model_id": MODEL,
            "reviewer_model_id": MODEL,
            "provider": "gemini",
            "max_corrections": 0,
            "acceptance_policy": "automated_policy",
            "automated_acceptance_authorized": True,
        }
        values.update(kwargs)
        return WorkflowConfig(**values)  # type: ignore[arg-type]


class ClientTests(GuardedTest):
    def _client(self, opener, max_retries: int = 2) -> GeminiRestClient:
        return GeminiRestClient(opener=opener, max_retries=max_retries, retry_pause=0)

    def test_success_uses_the_requested_model_and_json_mode(self) -> None:
        seen: list[str] = []

        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del timeout
            seen.append(url)
            self.assertEqual(headers["x-goog-api-key"], KEY)
            body = json.loads(data)
            self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
            self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingLevel"], "minimal")
            self.assertNotIn("other-model", url)
            return 200, _candidate(_translation_body())

        text = self._client(opener).generate_text(model_id=MODEL, prompt="translate")
        self.assertEqual(json.loads(text)["english"], ENGLISH)
        self.assertEqual(seen, [generate_content_url(MODEL)])
        self.assertNotIn("thinkingConfig", build_generate_request("gemini-other", "x")["generationConfig"])

    def test_malformed_json_is_not_retried(self) -> None:
        calls = {"n": 0}

        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del url, data, headers, timeout
            calls["n"] += 1
            return 200, b"not-json"

        with self.assertRaises(GeminiCallError) as caught:
            self._client(opener).generate_text(model_id=MODEL, prompt="x")
        self.assertEqual(caught.exception.kind, "malformed")
        self.assertEqual(caught.exception.attempts, 1)
        self.assertEqual(caught.exception.model_id, MODEL)
        self.assertEqual(calls["n"], 1)

    def test_timeout_retries_then_stops_on_the_same_model(self) -> None:
        seen: list[str] = []

        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del data, headers, timeout
            seen.append(url)
            raise GeminiTransportError("timeout", True, None, f"timed out {KEY}")

        with self.assertRaises(GeminiCallError) as caught:
            self._client(opener, max_retries=2).generate_text(model_id=MODEL, prompt="x")
        self.assertEqual(caught.exception.kind, "timeout")
        self.assertEqual(caught.exception.attempts, 3)
        self.assertEqual(caught.exception.model_id, MODEL)
        self.assertNotIn(KEY, str(caught.exception))
        self.assertEqual(seen, [generate_content_url(MODEL)] * 3)

    def test_rate_limit_retries_then_succeeds_without_substituting_a_model(self) -> None:
        seen: list[str] = []

        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del data, headers, timeout
            seen.append(url)
            if len(seen) < 3:
                return 429, b'{"error":"RESOURCE_EXHAUSTED"}'
            return 200, _candidate(_translation_body())

        text = self._client(opener).generate_text(model_id=MODEL, prompt="x")
        self.assertIn("english", text)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(MODEL in url for url in seen))

    def test_rate_limit_exhaustion_stays_on_the_requested_model(self) -> None:
        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del url, data, headers, timeout
            return 429, f"RESOURCE_EXHAUSTED {KEY}".encode()

        with self.assertRaises(GeminiCallError) as caught:
            self._client(opener, max_retries=1).generate_text(model_id=MODEL, prompt="x")
        self.assertEqual(caught.exception.kind, "rate_limit")
        self.assertEqual(caught.exception.attempts, 2)
        self.assertEqual(caught.exception.model_id, MODEL)
        self.assertNotIn(KEY, str(caught.exception))

    def test_authentication_failure_is_not_retried_and_hides_the_key(self) -> None:
        calls = {"n": 0}

        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del url, data, headers, timeout
            calls["n"] += 1
            return 401, f"API_KEY_INVALID {KEY}".encode()

        with self.assertRaises(GeminiCallError) as caught:
            self._client(opener).generate_text(model_id=MODEL, prompt="x")
        self.assertEqual(caught.exception.kind, "auth")
        self.assertEqual(caught.exception.attempts, 1)
        self.assertEqual(calls["n"], 1)
        self.assertNotIn(KEY, str(caught.exception))

    def test_safety_finish_is_rejected(self) -> None:
        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del url, data, headers, timeout
            body = json.dumps(
                {"candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "hidden"}]}}]}
            ).encode()
            return 200, body

        with self.assertRaises(GeminiCallError) as caught:
            self._client(opener).generate_text(model_id=MODEL, prompt="x")
        self.assertEqual(caught.exception.kind, "malformed")
        self.assertNotIn("hidden", str(caught.exception))

    def test_default_client_does_not_call_the_network_when_constructed(self) -> None:
        client = GeminiRestClient()
        self.assertTrue(client.uses_network)
        self.assertNotIn(KEY, repr(client))
        self.assertEqual(DEFAULT_MODEL_ID, MODEL)

    def test_missing_key_fails_before_the_opener(self) -> None:
        os.environ.pop("GEMINI_API_KEY", None)
        calls = {"n": 0}

        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del url, data, headers, timeout
            calls["n"] += 1
            return 200, _candidate("{}")

        with patch("pipeline_gemini._read_api_key", return_value=""):
            with self.assertRaises(GeminiCallError) as caught:
                self._client(opener).generate_text(model_id=MODEL, prompt="x")
        self.assertEqual(caught.exception.kind, "auth")
        self.assertEqual(caught.exception.attempts, 0)
        self.assertEqual(calls["n"], 0)


class GatewayTests(GuardedTest):
    def test_a_configured_key_does_not_authorize_a_call(self) -> None:
        gateway = ModelGateway(mode=LIVE, live_models_authorized=False, transport=ScriptedTransport([_translation_body()]))
        with self.assertRaises(ModelCallRefused):
            gateway.complete(purpose="translation", model_id=MODEL, prompt="hello")
        self.assertFalse(gateway.network_requested)
        self.assertEqual(gateway.call_log, [])

    def test_authorized_live_mode_without_a_transport_does_not_call_out(self) -> None:
        gateway = ModelGateway(mode=LIVE, live_models_authorized=True)
        with self.assertRaises(ModelCallRefused):
            gateway.complete(purpose="translation", model_id=MODEL, prompt="hello")
        self.assertFalse(gateway.network_requested)

    def test_budget_exhaustion_is_recorded_and_does_not_send_the_next_call(self) -> None:
        transport = ScriptedTransport([_translation_body(), _review_body()])
        gateway = ModelGateway(mode=LIVE, live_models_authorized=True, transport=transport, max_calls=1)
        with TemporaryDirectory() as tmp:
            record = run_page(self._page(), TrustedKnowledge(), gateway, self._config(), output_dir=Path(tmp))
        self.assertEqual(record["status"], "needs_review")
        self.assertEqual([item[0] for item in transport.calls], ["translation"])
        self.assertEqual(record["call_log"][-1]["outcome"], "budget_exhausted")
        self.assertNotEqual(record["status"], "accepted")
        self.assertFalse(record["certifies_semantic_accuracy"])


class LiveWorkflowTests(GuardedTest):
    def _run(self, transport: ScriptedTransport, *, page_id: str = "77", max_calls: int = 2) -> dict:
        with TemporaryDirectory() as tmp:
            summary = execute_live_run(
                [self._page(page_id)],
                TrustedKnowledge(),
                self._config(),
                Path(tmp),
                authorize=True,
                transport=transport,
                max_calls=max_calls,
            )
            summary["audit_text"] = Path(summary["records"][0]["audit_path"]).read_text(encoding="utf-8")
            return summary

    def test_successful_translation_and_review_stay_unapproved(self) -> None:
        transport = ScriptedTransport([_translation_body(), _review_body(_minor_findings())])
        summary = self._run(transport)
        record = summary["records"][0]
        self.assertEqual(record["status"], "ai_reviewed")
        self.assertNotEqual(record["status"], "accepted")
        self.assertIsNone(record["acceptance"]["basis"])
        self.assertEqual(record["acceptance"]["human_approval"], "absent")
        self.assertFalse(record["acceptance"]["certifies_scholarly_accuracy"])
        self.assertEqual(record["model"]["prompt_version"], "extra-page-v1")
        self.assertEqual(record["model"]["review_prompt_version"], "review-v1")
        self.assertEqual(record["model"]["translator_model_id"], MODEL)
        self.assertTrue(record["model"]["same_model_is_not_independent_review"])
        categories = {item["category"] for item in record["review_findings"]}
        self.assertEqual(categories, {"completeness", "faithfulness", "terminology", "structure", "english"})
        self.assertEqual(record["revisions"][0]["raw_response"], _translation_body())
        self.assertFalse(summary["network_requested"])
        self.assertFalse(summary["proves_translation_accuracy"])
        self.assertEqual([item[0] for item in transport.calls], ["translation", "review"])

    def test_malformed_translation_json_is_not_invented(self) -> None:
        transport = ScriptedTransport(["this is not json", _review_body(uncertain=True)])
        summary = self._run(transport)
        record = summary["records"][0]
        self.assertEqual(record["status"], "needs_review")
        self.assertEqual(record["revisions"][0]["english"], "")
        self.assertEqual(record["revisions"][0]["raw_response"], "this is not json")
        self.assertNotEqual(record["status"], "accepted")

    def test_missing_source_evidence_stops_correction(self) -> None:
        finding = {
            "issue_id": "issue-faithfulness",
            "category": "faithfulness",
            "severity": "severe",
            "source_excerpt": "",
            "english_excerpt": "",
            "explanation": "",
        }
        transport = ScriptedTransport([_translation_body(), _review_body([finding])])
        summary = self._run(transport, max_calls=6)
        record = summary["records"][0]
        self.assertEqual(record["status"], "needs_review")
        self.assertEqual(record["retry_count"], 0)
        self.assertTrue(record["review_findings"][0]["evidence_missing"])
        self.assertEqual(record["review_findings"][0]["source_excerpt"], "")
        self.assertEqual([item[0] for item in transport.calls], ["translation", "review"])

    def test_translation_model_failure_writes_needs_review_without_english(self) -> None:
        error = GeminiCallError("api", "Gemini temporary API error (HTTP 500).", model_id=MODEL, attempts=3, retryable=False, status=500)
        transport = ScriptedTransport([error])
        summary = self._run(transport)
        record = summary["records"][0]
        self.assertEqual(record["status"], "needs_review")
        self.assertEqual(record["revisions"], [])
        self.assertEqual(record["route"], "transport_failure")
        self.assertEqual(record["call_log"][0]["model_id"], MODEL)
        self.assertEqual(record["call_log"][0]["attempts"], 3)
        self.assertNotEqual(record["status"], "accepted")

    def test_reviewer_failure_preserves_the_translation_and_stops(self) -> None:
        error = GeminiCallError("api", "Gemini temporary API error (HTTP 500).", model_id=MODEL, attempts=1, retryable=False, status=500)
        transport = ScriptedTransport([_translation_body(), error])
        summary = self._run(transport)
        record = summary["records"][0]
        self.assertEqual(record["status"], "needs_review")
        self.assertEqual(record["revisions"][0]["raw_response"], _translation_body())
        self.assertIn("review", record["stopped_reason"])
        self.assertEqual(len(record["correction_history"]), 0)
        self.assertTrue(record["review_history"][-1]["uncertain"])

    def test_retry_exhaustion_is_one_budgeted_call(self) -> None:
        calls = {"n": 0}

        def opener(url: str, data: bytes, headers: dict[str, str], timeout: float):
            del url, data, headers, timeout
            calls["n"] += 1
            raise GeminiTransportError("timeout", True, None, "timed out")

        client = GeminiRestClient(opener=opener, max_retries=2, retry_pause=0)
        transport = GeminiTransport(client)
        with TemporaryDirectory() as tmp:
            record = run_page(
                self._page(),
                TrustedKnowledge(),
                ModelGateway(mode=LIVE, live_models_authorized=True, transport=transport, max_calls=2),
                self._config(),
                output_dir=Path(tmp),
            )
        self.assertEqual(calls["n"], 3)
        self.assertEqual(record["call_log"][0]["attempts"], 3)
        self.assertEqual(record["call_log"][0]["error_kind"], "timeout")
        self.assertEqual(record["status"], "needs_review")
        self.assertEqual(client.last_attempts, 3)

    def test_plan_budget_stops_before_a_transport_call(self) -> None:
        transport = ScriptedTransport([_translation_body()])
        with TemporaryDirectory() as tmp:
            with self.assertRaises(BudgetExhausted):
                execute_live_run(
                    [self._page()],
                    TrustedKnowledge(),
                    self._config(max_corrections=2),
                    Path(tmp),
                    authorize=True,
                    transport=transport,
                    max_calls=5,
                )
        self.assertEqual(transport.calls, [])

    def test_unauthorized_live_invocation_does_not_construct_a_client(self) -> None:
        with patch("pipeline_gemini.GeminiRestClient", side_effect=AssertionError("client constructed")):
            with TemporaryDirectory() as tmp:
                with self.assertRaises(ModelCallRefused):
                    execute_live_run(
                        [self._page()],
                        TrustedKnowledge(),
                        self._config(),
                        Path(tmp),
                        authorize=False,
                        transport=None,
                    )
                with self.assertRaises(ModelCallRefused):
                    execute_live_run(
                        [self._page()],
                        TrustedKnowledge(),
                        self._config(mode="mock", live_models_authorized=False),
                        Path(tmp),
                        authorize=True,
                        transport=None,
                    )
        self.assertEqual(main(["live-run", "--pages", "77"]), 2)
        self.assertEqual(main(["live-plan", "--pages", "all"]), 2)
        self.assertEqual(main(["live-plan", "--pages", "1-406"]), 2)
        self.assertEqual(main(["live-plan", "--pages", "1,2", "--max-pages", "1"]), 2)

    def test_whole_book_and_empty_selections_are_rejected(self) -> None:
        for bad in ([], ["all"], ["*"], ["book"], ["1-406"], ["77", "77"]):
            with self.assertRaises(LiveScopeRefused):
                plan_live_pages(bad)
        with self.assertRaises(LiveScopeRefused):
            plan_live_pages(["1", "2"], catalog_size=2, max_pages=2)
        plan = plan_live_pages(["77"], max_calls=6, translator_model_id=MODEL, reviewer_model_id=MODEL)
        self.assertEqual(plan["pages"], ["77"])
        self.assertEqual(plan["estimated_calls"], 6)
        self.assertTrue(plan["same_model_for_translation_and_review"])
        self.assertIn("not", plan["same_model_note"])
        self.assertFalse(plan["network_requested"])

    def test_duplicate_run_preserves_the_original_audit(self) -> None:
        first = ScriptedTransport([_translation_body(), _review_body()])
        second = ScriptedTransport([_translation_body()])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original = execute_live_run(
                [self._page("77")],
                TrustedKnowledge(),
                self._config(),
                folder,
                authorize=True,
                transport=first,
                max_calls=2,
            )
            original_text = Path(original["records"][0]["audit_path"]).read_text(encoding="utf-8")
            again = execute_live_run(
                [self._page("77")],
                TrustedKnowledge(),
                self._config(),
                folder,
                authorize=True,
                transport=second,
                max_calls=2,
            )
            self.assertEqual(second.calls, [])
            self.assertEqual(again["records"][0]["status"], "skipped_existing")
            self.assertEqual(Path(original["records"][0]["audit_path"]).read_text(encoding="utf-8"), original_text)
            forced = ScriptedTransport([_translation_body(), _review_body()])
            execute_live_run(
                [self._page("77")],
                TrustedKnowledge(),
                self._config(),
                folder,
                authorize=True,
                transport=forced,
                force=True,
                max_calls=2,
            )
            self.assertEqual([item[0] for item in forced.calls], ["translation", "review"])
            self.assertTrue((folder / "77_rerun_1.json").is_file())
            self.assertEqual((folder / "77.json").read_text(encoding="utf-8"), original_text)

    def test_audit_redacts_a_key_and_keeps_the_raw_response_shape(self) -> None:
        leaked = _translation_body().replace("Three bhikkhus.", f"Three bhikkhus. {KEY}")
        transport = ScriptedTransport([leaked, _review_body(uncertain=True)])
        summary = self._run(transport)
        self.assertNotIn(KEY, summary["audit_text"])
        self.assertIn("[redacted]", summary["audit_text"])
        stored = json.loads(summary["audit_text"])
        self.assertIn("[redacted]", stored["revisions"][0]["raw_response"])
        self.assertNotIn(KEY, stored["revisions"][0]["raw_response"])

    def test_unapproved_terminology_is_not_added_to_the_shelf(self) -> None:
        knowledge = TrustedKnowledge()
        knowledge.add_glossary(
            "คำร่าง",
            "draft word",
            entry_type=TERMINOLOGY,
            source_reference="unit fixture",
            acceptance_status="draft",
            accepted=False,
            provenance_clear=False,
            investigation_reason="Unaccepted draft.",
        )
        before = knowledge.fingerprint()
        page = PageRequest(
            document_id="synthetic-live",
            page_id="77",
            page_classification="front matter / preface / editorial material",
            source_text="คำร่าง\nภิกษุ ๓ รูป",
            structural_metadata={},
        )
        transport = ScriptedTransport(
            [
                json.dumps({"english": "A draft word.\nThree bhikkhus.", "unresolved_terms": [], "confidence": 0.99}),
                _review_body(),
            ]
        )
        with TemporaryDirectory() as tmp:
            summary = execute_live_run(
                [page],
                knowledge,
                self._config(),
                Path(tmp),
                authorize=True,
                transport=transport,
                max_calls=2,
            )
        self.assertEqual(knowledge.fingerprint(), before)
        self.assertFalse(knowledge.lookup("คำร่าง").approved_match)
        self.assertEqual(summary["records"][0]["retrieval"]["authoritative"], [])
        self.assertFalse(summary["knowledge_mutated"])
        self.assertNotEqual(summary["records"][0]["status"], "accepted")

    def test_scripture_pages_are_not_sent_to_a_model(self) -> None:
        transport = ScriptedTransport([_translation_body()])
        page = self._page("10", CANONICAL)
        with TemporaryDirectory() as tmp:
            summary = execute_live_run(
                [page],
                TrustedKnowledge(),
                self._config(scripture_model_translation_authorized=True),
                Path(tmp),
                authorize=True,
                transport=transport,
                max_calls=2,
            )
        self.assertEqual(transport.calls, [])
        record = summary["records"][0]
        self.assertFalse(record["model_called"])
        self.assertFalse(record["database_modified"])
        self.assertEqual(record["revisions"], [])
        self.assertEqual(record["status"], "needs_review")
        self.assertEqual(record["route"], "existing_database")
        self.assertFalse(summary["network_requested"])

    def test_live_plan_prints_the_scope_without_calling_out(self) -> None:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            extracted = folder / "extracted.json"
            classification = folder / "classification.json"
            extracted.write_text(
                json.dumps([{"page": 77, "text": SOURCE, "characters": 10}]),
                encoding="utf-8",
            )
            classification.write_text(
                json.dumps({"results": [{"pdf_page": 77, "category": "front matter / preface / editorial material"}]}),
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [
                        "live-plan",
                        "--pages",
                        "77",
                        "--extracted",
                        str(extracted),
                        "--classification",
                        str(classification),
                        "--translator-model",
                        MODEL,
                        "--reviewer-model",
                        "gemini-reviewer-test",
                        "--max-calls",
                        "6",
                        "--output",
                        str(folder / "unused"),
                    ]
                )
        self.assertEqual(code, 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan["pages"], ["77"])
        self.assertEqual(plan["translator_model_id"], MODEL)
        self.assertEqual(plan["reviewer_model_id"], "gemini-reviewer-test")
        self.assertFalse(plan["same_model_for_translation_and_review"])
        self.assertEqual(plan["estimated_calls"], 6)
        self.assertFalse(plan["network_requested"])
        self.assertNotIn(KEY, stdout.getvalue())


class DryRunStillLocalTests(GuardedTest):
    def test_existing_dry_run_command_stays_local(self) -> None:
        with TemporaryDirectory() as tmp:
            code = main(["dry-run", "--output", tmp])
        self.assertEqual(code, 0)

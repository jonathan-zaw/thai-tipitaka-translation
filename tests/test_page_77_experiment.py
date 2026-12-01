"""Isolated page 77 experiment runner.

Clients are fakes. No Ollama call is made and legacy outputs are not written.
"""

from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_structure import PageElement  # noqa: E402
from page_77_experiment import (  # noqa: E402
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    LEGACY_OUTPUT_DIRS,
    context_budget_allows,
    estimate_prompt_tokens,
    run_page_77_experiment,
)
from translation_package import assemble_translation_package  # noqa: E402
from translation_prompt import build_translation_prompt  # noqa: E402


EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
CONTEXT_PATH = PROJECT_ROOT / "data" / "output" / "context_tests" / "page_0077" / "context.json"
FIXED = datetime(2026, 10, 16, 9, 54, tzinfo=timezone.utc)


def _clock() -> datetime:
    return FIXED


def _english(element: PageElement) -> str:
    number = element.number or ""
    if element.kind == "paragraph_marker":
        return f"[{number}]"
    if element.kind == "numbered_item":
        return f"{number}. A numbered item."
    if element.kind == "footnote":
        return f"{number} A footnote gloss." if number else "A footnote gloss."
    if element.kind == "printed_page_number":
        return number
    if element.kind in {"opening_fragment", "closing_fragment"}:
        if "[" in element.text and "]" not in element.text:
            return "[1. Brahmajala"
        if "]" in element.text and "[" not in element.text:
            return "Sutra]"
        return "Fragment"
    if element.kind == "heading":
        return "Section heading"
    return "Body paragraph."


def _draft_json(structure) -> str:
    return json.dumps(
        {
            "pdf_page": 77,
            "form": "structured",
            "blocks": [
                {"element_id": element.element_id, "kind": element.kind, "text": _english(element)}
                for element in structure.elements
            ],
            "uncertainties": [],
        },
        ensure_ascii=False,
    )


class FakeClient:
    def __init__(self, content: str = "{}", *, done_reason: str = "stop", models: list[str] | None = None, explode: bool = False) -> None:
        self.content = content
        self.done_reason = done_reason
        self.models = ["qwen3:8b"] if models is None else models
        self.explode = explode
        self.payloads: list[dict] = []
        self.chats = 0
        self.lists = 0

    def list_models(self) -> list[str]:
        self.lists += 1
        if self.explode:
            raise OSError("connection refused")
        return list(self.models)

    def chat(self, payload: dict) -> list[dict]:
        self.chats += 1
        self.payloads.append(payload)
        split = max(1, len(self.content) // 2)
        return [
            {"message": {"role": "assistant", "content": self.content[:split]}, "done": False},
            {
                "message": {"role": "assistant", "content": self.content[split:]},
                "done": True,
                "done_reason": self.done_reason,
                "prompt_eval_count": 20,
                "eval_count": 5,
            },
        ]


def _snapshot(paths: tuple[Path, ...]) -> dict[Path, tuple[int, int] | None]:
    found: dict[Path, tuple[int, int] | None] = {}
    for path in paths:
        if not path.is_file():
            found[path] = None
            continue
        stat = path.stat()
        found[path] = (stat.st_size, stat.st_mtime_ns)
    return found


class Page77ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not EXTRACTED_PAGES_PATH.is_file() or not CONTEXT_PATH.is_file():
            raise unittest.SkipTest("Missing page 77 fixtures")
        pages = json.loads(EXTRACTED_PAGES_PATH.read_text(encoding="utf-8"))
        text = next(page.get("text") or "" for page in pages if int(page["page"]) == 77)
        context = json.loads(CONTEXT_PATH.read_text(encoding="utf-8"))
        cls.package = assemble_translation_package(77, text, context)
        cls.draft = _draft_json(cls.package.structure)

    def test_the_page_77_prompt_fits_the_configured_budget(self) -> None:
        prompt = build_translation_prompt(self.package)
        characters = len(prompt.system_prompt) + len(prompt.user_prompt)
        estimate = estimate_prompt_tokens(characters)
        # This figure is the character estimate, not a count from a model tokenizer.
        self.assertFalse(estimate.exact_tokenizer)
        self.assertIn("approximate", estimate.method)
        self.assertIn("No Qwen tokenizer", estimate.method)
        self.assertTrue(context_budget_allows(estimate, DEFAULT_NUM_PREDICT, DEFAULT_NUM_CTX))
        allowed = int(DEFAULT_NUM_CTX * 0.85)
        remaining = allowed - (estimate.approximate_tokens + DEFAULT_NUM_PREDICT)
        self.assertGreater(remaining, 0)
        self.assertIn('form "structured"', prompt.user_prompt)

    def test_estimate_is_approximate_and_8192_rejects_the_page_77_prompt(self) -> None:
        estimate = estimate_prompt_tokens(38_314)
        self.assertFalse(estimate.exact_tokenizer)
        self.assertIn("approximate", estimate.method)
        self.assertGreater(estimate.approximate_tokens, 8192)
        self.assertFalse(context_budget_allows(estimate, 4096, 8192))
        self.assertTrue(context_budget_allows(estimate, 4096, 32768))

    def test_context_budget_rejection_does_not_call_the_model(self) -> None:
        client = FakeClient(self.draft)
        with self._isolated() as root:
            before = _snapshot(tuple(LEGACY_OUTPUT_DIRS))
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                result = run_page_77_experiment(
                    client,
                    num_ctx=8192,
                    experiment_root=root,
                    clock=_clock,
                )
            self.assertEqual(result.status, "budget_rejected")
            self.assertEqual(client.chats, 0)
            self.assertEqual(client.lists, 0)
            self.assertFalse((result.attempt_dir / "response.json").exists())
            metadata = json.loads((result.attempt_dir / "metadata.json").read_text(encoding="utf-8"))
            request = json.loads((result.attempt_dir / "request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["options"]["num_ctx"], 8192)
            self.assertEqual(request["options"]["num_predict"], 4096)
            self.assertTrue(metadata["token_estimate"]["approximate"])
            self.assertFalse(metadata["token_estimate"]["exact_tokenizer"])
            self.assertFalse(metadata["called_model"])
            self.assertFalse(metadata["accepted_translation"])
            self.assertIn("not increased", metadata["errors"][0])
            self.assertEqual(_snapshot(tuple(LEGACY_OUTPUT_DIRS)), before)

    def test_unique_attempt_directories_preserve_the_earlier_attempt(self) -> None:
        first_client = FakeClient(self.draft)
        second_client = FakeClient("{")
        with self._isolated() as root:
            stamp = "attempt_20261016T095400000000Z"
            existing = root / stamp
            existing.mkdir(parents=True)
            (existing / "keep.txt").write_text("keep\n", encoding="utf-8")
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                result = run_page_77_experiment(first_client, experiment_root=root, clock=_clock)
            self.assertNotEqual(result.attempt_dir, existing)
            self.assertEqual((existing / "keep.txt").read_text(encoding="utf-8"), "keep\n")
            saved = (result.attempt_dir / "request.json").read_bytes()
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                again = run_page_77_experiment(second_client, experiment_root=root, clock=_clock)
            self.assertNotEqual(again.attempt_dir, result.attempt_dir)
            self.assertEqual((result.attempt_dir / "request.json").read_bytes(), saved)
            self.assertEqual((existing / "keep.txt").read_text(encoding="utf-8"), "keep\n")

    def test_request_matches_the_payload_and_a_fake_success_is_not_accepted(self) -> None:
        client = FakeClient(self.draft)
        legacy = (
            EXTRACTED_PAGES_PATH,
            CONTEXT_PATH,
            *LEGACY_OUTPUT_DIRS,
        )
        with self._isolated() as root:
            before = _snapshot(legacy)
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                result = run_page_77_experiment(client, experiment_root=root, clock=_clock)
            self.assertEqual(result.status, "structural_pass")
            self.assertEqual(result.structural_status, "PASS")
            self.assertEqual(client.chats, 1)
            self.assertEqual(client.lists, 1)
            request = json.loads((result.attempt_dir / "request.json").read_text(encoding="utf-8"))
            self.assertEqual(request, client.payloads[0])
            self.assertEqual(request["model"], "qwen3:8b")
            self.assertEqual(request["options"]["temperature"], 0)
            self.assertEqual(request["options"]["seed"], 77)
            self.assertIs(request["think"], False)
            self.assertIs(request["stream"], True)
            self.assertEqual(request["options"]["num_ctx"], 32768)
            self.assertEqual(request["options"]["num_predict"], 4096)
            response = json.loads((result.attempt_dir / "response.json").read_text(encoding="utf-8"))
            self.assertEqual(response["content"], self.draft)
            self.assertEqual(response["events"][1]["done_reason"], "stop")
            draft = json.loads((result.attempt_dir / "draft.json").read_text(encoding="utf-8"))
            validation = json.loads((result.attempt_dir / "validation.json").read_text(encoding="utf-8"))
            metadata = json.loads((result.attempt_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [block["element_id"] for block in draft["blocks"]],
                [element.element_id for element in self.package.structure.elements],
            )
            self.assertFalse(draft["accepted_translation"])
            self.assertEqual(validation["status"], "PASS")
            self.assertFalse(validation["certifies_semantic_accuracy"])
            self.assertFalse(metadata["accepted_translation"])
            self.assertFalse(metadata["certifies_semantic_accuracy"])
            self.assertEqual(metadata["token_usage"], {"prompt_eval_count": 20, "eval_count": 5})
            self.assertEqual(_snapshot(legacy), before)

    def test_malformed_json_is_kept_and_not_retried(self) -> None:
        client = FakeClient("{not json")
        with self._isolated() as root:
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                result = run_page_77_experiment(client, experiment_root=root, clock=_clock)
            self.assertEqual(result.status, "failed")
            self.assertEqual(client.chats, 1)
            response = json.loads((result.attempt_dir / "response.json").read_text(encoding="utf-8"))
            draft = json.loads((result.attempt_dir / "draft.json").read_text(encoding="utf-8"))
            validation = json.loads((result.attempt_dir / "validation.json").read_text(encoding="utf-8"))
            self.assertEqual(response["content"], "{not json")
            self.assertIsNone(draft["draft"])
            self.assertIn("not complete JSON", draft["error"])
            self.assertEqual(validation["status"], "not_run")

    def test_a_length_stop_fails_validation_and_keeps_the_raw_response(self) -> None:
        client = FakeClient(self.draft, done_reason="length")
        with self._isolated() as root:
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                result = run_page_77_experiment(client, experiment_root=root, clock=_clock)
            self.assertEqual(result.status, "failed")
            self.assertEqual(client.chats, 1)
            response = json.loads((result.attempt_dir / "response.json").read_text(encoding="utf-8"))
            validation = json.loads((result.attempt_dir / "validation.json").read_text(encoding="utf-8"))
            self.assertEqual(response["content"], self.draft)
            self.assertEqual(response["events"][1]["done_reason"], "length")
            self.assertEqual(validation["status"], "FAILED")
            self.assertTrue(any(check["code"] == "truncated" for check in validation["checks"]))

    def test_a_missing_block_fails_structural_validation(self) -> None:
        blocks = [
            {"element_id": element.element_id, "kind": element.kind, "text": _english(element)}
            for element in self.package.structure.elements
            if element.kind != "paragraph_marker"
        ]
        client = FakeClient(json.dumps({"pdf_page": 77, "form": "structured", "blocks": blocks, "uncertainties": []}))
        with self._isolated() as root:
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                result = run_page_77_experiment(client, experiment_root=root, clock=_clock)
            self.assertEqual(result.status, "failed")
            self.assertEqual(result.structural_status, "FAILED")
            self.assertEqual(client.chats, 1)
            self.assertTrue((result.attempt_dir / "response.json").is_file())
            validation = json.loads((result.attempt_dir / "validation.json").read_text(encoding="utf-8"))
            self.assertTrue(any(check["code"] == "paragraph_marker" for check in validation["checks"]))

    def test_only_page_77_is_allowed_and_legacy_roots_are_refused(self) -> None:
        client = FakeClient(self.draft)
        with self._isolated() as root:
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                rejected = run_page_77_experiment(client, page=78, experiment_root=root, clock=_clock)
            self.assertEqual(rejected.status, "rejected_page")
            self.assertIsNone(rejected.attempt_dir)
            self.assertEqual(client.chats, 0)
            self.assertEqual(list(root.glob("*")), [])
            legacy = run_page_77_experiment(
                client,
                experiment_root=LEGACY_OUTPUT_DIRS[0],
                clock=_clock,
            )
            self.assertEqual(legacy.status, "rejected_output_path")
            self.assertEqual(client.chats, 0)

    def test_a_missing_local_model_does_not_send_the_chat(self) -> None:
        client = FakeClient(self.draft, models=["qwen:32b"])
        with self._isolated() as root:
            with patch("page_77_experiment.urllib.request.urlopen", side_effect=AssertionError("network")):
                result = run_page_77_experiment(client, experiment_root=root, clock=_clock)
            self.assertEqual(result.status, "model_unavailable")
            self.assertEqual(client.lists, 1)
            self.assertEqual(client.chats, 0)
            self.assertFalse((result.attempt_dir / "response.json").exists())

    def test_the_runner_source_does_not_call_the_legacy_writer(self) -> None:
        source = (SRC_DIR / "page_77_experiment.py").read_text(encoding="utf-8")
        for token in ("save_page", "discard_translation", "gemini", "write_translation_pdf"):
            self.assertNotIn(token, source)

    def _isolated(self):
        return Isolated(self)


class Isolated:
    def __init__(self, test: unittest.TestCase) -> None:
        self.test = test
        self.directory = None

    def __enter__(self) -> Path:
        import tempfile

        self.directory = tempfile.TemporaryDirectory()
        return Path(self.directory.name)

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.directory.cleanup()

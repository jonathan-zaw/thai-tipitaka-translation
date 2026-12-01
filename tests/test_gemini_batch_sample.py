"""The 102–111 batch request. No Gemini call is made."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemini_batch_sample import (  # noqa: E402
    PAGES,
    build_batch_request,
    inline_items,
    job_state,
)
from lean_prompt import MAHAVAGGA_HEADER, SILAKKHANDHA_HEADER, LeanPrompt, build_lean_prompt  # noqa: E402
from translation_package import TranslationPackage  # noqa: E402


def _prompt() -> LeanPrompt:
    return LeanPrompt(
        pdf_page=102,
        system_prompt="system",
        user_prompt="user",
        source_thai="ไทย",
        approved_reference_ids=(),
        glossary=(("พระผู้มีพระภาค", "the Blessed One"),),
        output_form="prose",
        neighbor_text_included=False,
    )


class GeminiBatchSampleTests(unittest.TestCase):
    def test_pages_are_the_ten_after_101_and_exclude_77(self) -> None:
        self.assertEqual(PAGES, tuple(range(102, 112)))
        self.assertNotIn(77, PAGES)

    def test_the_request_uses_low_thinking(self) -> None:
        body = build_batch_request(_prompt())
        self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingLevel"], "low")
        self.assertFalse(body["generationConfig"]["thinkingConfig"]["includeThoughts"])

    def test_inline_responses_are_read_from_the_operation(self) -> None:
        operation = {
            "name": "batches/abc",
            "done": True,
            "metadata": {"state": "JOB_STATE_SUCCEEDED"},
            "response": {
                "inlinedResponses": {
                    "inlinedResponses": [
                        {"metadata": {"key": "102"}, "response": {"candidates": []}},
                    ]
                }
            },
        }
        self.assertEqual(job_state(operation), "JOB_STATE_SUCCEEDED")
        items = inline_items(operation)
        self.assertEqual(items[0]["metadata"]["key"], "102")

    def test_a_running_job_is_not_treated_as_finished(self) -> None:
        self.assertEqual(job_state({"done": False, "metadata": {"state": "JOB_STATE_RUNNING"}}), "JOB_STATE_RUNNING")

    def test_the_default_header_stays_silakkhandhavagga(self) -> None:
        package = TranslationPackage(
            pdf_page=102,
            status="ready",
            source_thai="ไทย",
            structure=None,
            supporting_references=(),
            reference_support="none",
            mapping_status="unknown",
            separated_context=None,
            conditions=(),
        )
        default = build_lean_prompt(package)
        mahavagga = build_lean_prompt(package, running_header_english=MAHAVAGGA_HEADER)
        self.assertIn(SILAKKHANDHA_HEADER, default.user_prompt)
        self.assertNotIn(MAHAVAGGA_HEADER, default.user_prompt)
        self.assertIn(MAHAVAGGA_HEADER, mahavagga.user_prompt)

"""Workflow tests. Handlers are local. No test calls a translation service."""

from __future__ import annotations

import ast
import inspect
import json
import socket
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from collection_batch import inventory_pdfs  # noqa: E402
from contents_glossary import DEFAULT_CONTENTS_GLOSSARY  # noqa: E402
from extra_page_shelf import volume9_extra_page_shelf  # noqa: E402
from page_classifier import CANONICAL  # noqa: E402
from pipeline_acceptance import (  # noqa: E402
    ACCEPTED,
    AI_REVIEWED,
    AUTOMATED_POLICY,
    DRAFT,
    HUMAN_REQUIRED,
    NEEDS_REVIEW,
    REJECTED,
    InvalidStatusTransition,
    ReviewState,
    assert_transition,
    decide,
    reject,
)
from pipeline_checks import validate_extra_page  # noqa: E402
from pipeline_knowledge import (  # noqa: E402
    DOCTRINE,
    TERMINOLOGY,
    TrustedKnowledge,
    refuse_self_evidence,
    volume9_trusted_knowledge,
)
from pipeline_models import LIVE, MOCK, ModelCallRefused, ModelGateway  # noqa: E402
from pipeline_retrieval import retrieve  # noqa: E402
from pipeline_review import parse_review_response  # noqa: E402
from pipeline_translation import (  # noqa: E402
    AUTHORITATIVE_HEADING,
    EXAMPLE_HEADING,
    PageRequest,
    WorkflowConfig,
    build_extra_page_prompt,
    build_scripture_model_prompt,
)
from translation_workflow import (  # noqa: E402
    assert_output_allowed,
    run_dry_run,
    run_page,
)


def _page(text: str, page_id: str = "p1", classification: str = "front matter / preface / editorial material") -> PageRequest:
    return PageRequest(
        document_id="synthetic-fixture",
        page_id=page_id,
        page_classification=classification,
        source_text=text,
        structural_metadata={},
    )


def _gateway(handler) -> ModelGateway:
    return ModelGateway(mode=MOCK, handler=handler)


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


class ShelfTests(unittest.TestCase):
    def test_exact_and_whitespace_matches_keep_provenance(self) -> None:
        knowledge = volume9_trusted_knowledge()
        exact = knowledge.lookup("มูลเหตุที่")
        self.assertTrue(exact.approved_match)
        self.assertEqual(exact.authoritative.english, "ground")
        self.assertIsNone(exact.authoritative.accepted_at)
        self.assertTrue(exact.authoritative.provenance_clear)
        self.assertEqual(exact.authoritative.acceptance_status, "accepted")
        self.assertIn("dn1:1.31.12", exact.authoritative.source_reference)
        spaced = knowledge.lookup("มูลเหตุ ที่")
        self.assertTrue(spaced.approved_match)
        self.assertEqual(spaced.authoritative.thai, "มูลเหตุที่")

    def test_uncited_shelf_rows_are_flagged_rather_than_treated_as_authoritative(self) -> None:
        knowledge = volume9_trusted_knowledge()
        found = knowledge.lookup("ศีล")
        self.assertFalse(found.approved_match)
        self.assertIn("No approved entry was found", found.statement)
        self.assertTrue(found.investigation)
        self.assertFalse(found.investigation[0].provenance_clear)
        self.assertIsNone(found.investigation[0].accepted_at)
        retrieved = retrieve(knowledge, "ศีล")
        self.assertEqual(retrieved.authoritative, ())
        self.assertEqual(retrieved.investigation[0].english, "virtue")
        self.assertEqual(retrieved.no_approved_entry, "No approved entry was found.")

    def test_one_character_difference_is_only_a_reminder(self) -> None:
        knowledge = volume9_trusted_knowledge()
        found = knowledge.lookup("ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ")
        self.assertFalse(found.approved_match)
        self.assertIn("No approved entry was found", found.statement)
        self.assertEqual(found.reminders[0].match, "similar")
        self.assertTrue(found.reminders[0].semantic_similarity_used)
        self.assertEqual(found.reminders[0].english, "the doctrine of inaction")
        retrieved = retrieve(knowledge, "ลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ")
        self.assertEqual(retrieved.authoritative, ())
        self.assertFalse(retrieved.reminders[0].authoritative)
        self.assertNotEqual(retrieved.reminders[0].match, "exact")

    def test_a_different_word_is_not_matched(self) -> None:
        knowledge = volume9_trusted_knowledge()
        for text in ("คณะกรรมการ", "มูลเหตุ", "ไม่มีใครรู้หรอก"):
            found = knowledge.lookup(text)
            self.assertFalse(found.approved_match)
            self.assertEqual(found.statement, "No approved entry was found.")
            self.assertEqual(found.reminders, ())

    def test_drafts_rejections_and_unaccepted_corrections_stay_out_of_retrieval(self) -> None:
        knowledge = volume9_trusted_knowledge()
        knowledge.add_glossary(
            "ดัชนีร่าง",
            "draft index",
            entry_type=TERMINOLOGY,
            source_reference="a review note",
            acceptance_status="draft",
            accepted=False,
            provenance_clear=False,
            investigation_reason="The draft was never accepted.",
        )
        knowledge.add_glossary(
            "คำที่ปฏิเสธ",
            "rejected word",
            entry_type=TERMINOLOGY,
            source_reference="a review note",
            acceptance_status="rejected",
            accepted=False,
            provenance_clear=False,
            investigation_reason="The entry was rejected.",
        )
        knowledge.add_glossary(
            "คำค้าง",
            "unresolved word",
            entry_type=TERMINOLOGY,
            source_reference="a review note",
            acceptance_status="unresolved",
            accepted=False,
            provenance_clear=False,
            investigation_reason="The entry is unresolved.",
        )
        accepted = knowledge.add_glossary(
            "คำที่ยอม",
            "accepted word",
            entry_type=TERMINOLOGY,
            source_reference="an acceptance record",
            acceptance_status="accepted",
            accepted=True,
            provenance_clear=True,
            accepted_at="2026-01-02T00:00:00+00:00",
        )
        revised = knowledge.revise_glossary(
            accepted.thai,
            english="no longer accepted",
            acceptance_status="rejected",
            accepted=False,
            source_reference="a later rejection record",
            note="rejected after review",
        )
        self.assertEqual(len(revised.revision_history), 2)
        self.assertEqual(revised.revision_history[0].english, "accepted word")
        text = "ดัชนีร่าง คำที่ปฏิเสธ คำค้าง คำที่ยอม"
        self.assertEqual(knowledge.recall(text), ())
        self.assertFalse(knowledge.lookup("ดัชนีร่าง").approved_match)
        self.assertIn("No approved entry was found", knowledge.lookup("คำที่ยอม").statement)

    def test_a_generated_draft_cannot_become_evidence(self) -> None:
        knowledge = TrustedKnowledge()
        with self.assertRaises(ValueError):
            knowledge.add_glossary(
                "คำแปล",
                "translation",
                entry_type=TERMINOLOGY,
                source_reference="gemini draft",
                acceptance_status="accepted",
                accepted=True,
                provenance_clear=True,
            )
        with self.assertRaises(ValueError):
            refuse_self_evidence("model output of this translation")
        with self.assertRaises(ValueError):
            knowledge.add_example(
                "บรรทัด\n" * 12,
                "a page",
                source_page="1",
                document_type="front_matter",
                acceptance_status="accepted",
                accepted=True,
                provenance_clear=True,
            )

    def test_examples_stay_separate_and_match_only_their_wording(self) -> None:
        knowledge = TrustedKnowledge()
        knowledge.add_example(
            "คำปรารภของคณะกรรมการ",
            "preface by the committee",
            source_page="5",
            document_type="front_matter",
            acceptance_status="accepted",
            accepted=True,
            terminology_refs=("คณะกรรมการ",),
            structure_notes="A heading followed by the committee name.",
            provenance_clear=True,
            source_reference="synthetic example acceptance",
        )
        found = retrieve(knowledge, "คำปรารภของคณะกรรมการ")
        self.assertEqual(found.authoritative, ())
        self.assertEqual(found.examples[0].english, "preface by the committee")
        self.assertEqual(found.examples[0].source_page, "5")
        self.assertEqual(found.no_approved_entry, "No approved entry was found.")
        self.assertEqual(retrieve(knowledge, "คำปรารภของคณะกรรมกา").examples, ())
        self.assertEqual(knowledge.glossary_entries, ())
        self.assertEqual(len(knowledge.examples), 1)

    def test_the_legacy_shelf_still_copies_only_the_contents_glossary(self) -> None:
        shelf = volume9_extra_page_shelf()
        self.assertEqual(
            [(entry.thai, entry.english) for entry in shelf.entries],
            list(DEFAULT_CONTENTS_GLOSSARY),
        )
        self.assertEqual(knowledge_terms(volume9_trusted_knowledge()), list(DEFAULT_CONTENTS_GLOSSARY))


class PromptAndScriptureTests(unittest.TestCase):
    def test_the_extra_page_prompt_separates_authority_from_suggestion(self) -> None:
        knowledge = volume9_trusted_knowledge()
        text = "มูลเหตุที่\nลัทธิที่ถือว่าทำแล้วไม่เปนอันทำ"
        retrieval = retrieve(knowledge, text)
        system_prompt, user_prompt = build_extra_page_prompt(_page(text), retrieval)
        self.assertIn(text, user_prompt)
        self.assertIn(AUTHORITATIVE_HEADING, user_prompt)
        self.assertIn("มูลเหตุที่ = ground", user_prompt)
        self.assertIn(EXAMPLE_HEADING, user_prompt)
        self.assertIn("not exact matches", user_prompt)
        self.assertIn("not authoritative", system_prompt.lower())
        authoritative, remainder = user_prompt.split(EXAMPLE_HEADING, 1)
        self.assertNotIn("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ = the doctrine of inaction", authoritative)
        self.assertIn("ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ = the doctrine of inaction", remainder)

    def test_scripture_database_text_is_not_replaced(self) -> None:
        database = {"dn1:1.1": "So I have heard."}
        before = dict(database)
        calls = []

        def handler(purpose, model_id, prompt):
            calls.append(purpose)
            self.assertNotEqual(purpose, "translation")
            self.assertIn("So I have heard.", prompt)
            return _json({"findings": [], "uncertain": False, "confidence": 0.99})

        page = _page("เอวํ เม สุตํ", page_id="sutta-1", classification=CANONICAL)
        record = run_page(page, TrustedKnowledge(), _gateway(handler), WorkflowConfig(), scripture_segments=database)
        self.assertEqual(calls, ["review"])
        self.assertEqual(database, before)
        self.assertIn("So I have heard.", record["revisions"][0]["english"])
        self.assertFalse(record["database_modified"])
        self.assertEqual(record["route"], "existing_database")
        self.assertNotEqual(record["status"], ACCEPTED)
        self.assertEqual(record["status"], AI_REVIEWED)
        self.assertIsNone(record["revisions"][0]["raw_response"])

    def test_an_authorized_scripture_model_path_stops_before_a_call(self) -> None:
        page = _page("เอวํ", classification=CANONICAL)
        gateway = _gateway(lambda *_args: self.fail("handler called"))
        config = WorkflowConfig(scripture_model_translation_authorized=True)
        with self.assertRaises(ModelCallRefused):
            run_page(page, TrustedKnowledge(), gateway, config, scripture_segments={"dn1:1.1": "So I have heard."})
        self.assertEqual(gateway.exchanges, [])
        self.assertFalse(gateway.network_requested)
        system_prompt, _user = build_scripture_model_prompt(page)
        self.assertIn("disabled", system_prompt)

    def test_a_review_finding_does_not_rewrite_the_database_copy(self) -> None:
        database = {"dn1:1.1": "So I have heard."}

        def handler(purpose, model_id, prompt):
            return _json(
                {
                    "findings": [
                        {
                            "issue_id": "issue-1",
                            "category": "faithfulness",
                            "source_excerpt": "เอวํ",
                            "english_excerpt": "So I have heard.",
                            "explanation": "Synthetic disagreement. The database text stays.",
                            "severity": "severe",
                            "mechanically_verifiable": False,
                            "requires_linguistic_interpretation": True,
                        }
                    ],
                    "uncertain": False,
                }
            )

        page = _page("เอวํ เม สุตํ", classification=CANONICAL)
        record = run_page(
            page,
            TrustedKnowledge(),
            _gateway(handler),
            WorkflowConfig(automated_acceptance_authorized=True, acceptance_policy=AUTOMATED_POLICY),
            scripture_segments=database,
        )
        self.assertEqual(record["revisions"][0]["english"], "dn1:1.1: So I have heard.")
        self.assertEqual(len(record["revisions"]), 1)
        self.assertEqual(record["status"], NEEDS_REVIEW)
        self.assertEqual(database["dn1:1.1"], "So I have heard.")


class ReviewAndCorrectionTests(unittest.TestCase):
    def test_the_parser_records_each_requested_issue_category(self) -> None:
        findings = [
            _finding("completeness", "severe", "บรรทัดหนึ่ง", "missing line", "The second sentence is absent."),
            _finding("faithfulness", "severe", "ไม่ไป", "goes", "The negation is reversed."),
            _finding("faithfulness", "moderate", "ภิกษุ ๓", "four bhikkhus", "The number changed."),
            _finding("terminology", "moderate", "ภิกษุ", "monk", "The approved spelling is bhikkhu."),
            _finding("structure", "moderate", "๑.", "", "The list marker is missing.", evidence=False),
            _finding("english", "minor", "คำนำ", "Introduction to the book.", "The register is informal."),
            _finding("uncertainty", "uncertain", "ไม่ไป", "He goes.", "The negation cannot be read reliably."),
        ]
        parsed = parse_review_response(
            _json({"findings": findings, "uncertain": False, "confidence": 0.99}),
            reviewer_model_id="mock-reviewer",
            translator_model_id="mock-reviewer",
        )
        categories = [item.category for item in parsed.findings]
        self.assertEqual(
            categories,
            ["completeness", "faithfulness", "faithfulness", "terminology", "structure", "english", "uncertainty"],
        )
        self.assertTrue(parsed.uncertain)
        self.assertTrue(parsed.findings[4].evidence_missing)
        self.assertEqual(parsed.findings[4].source_excerpt, "")
        self.assertTrue(parsed.confidence_ignored)
        self.assertEqual(parsed.model_reported_confidence, 0.99)
        self.assertTrue(parsed.same_model_as_translator)

    def test_an_uncertain_review_is_not_accepted_and_is_not_rewritten(self) -> None:
        def handler(purpose, model_id, prompt):
            if purpose == "correction":
                raise AssertionError("uncertain review must not be corrected")
            if purpose == "translation":
                return _json({"english": "He goes.", "unresolved_terms": [], "confidence": 0.99})
            return _json(
                {
                    "findings": [
                        _finding(
                            "uncertainty",
                            "uncertain",
                            "ไม่ไป",
                            "He goes.",
                            "The reviewer cannot reliably interpret the negation.",
                        )
                    ],
                    "uncertain": True,
                    "confidence": 0.99,
                }
            )

        record = run_page(_page("ไม่ไป", page_id="uncertain"), TrustedKnowledge(), _gateway(handler), WorkflowConfig())
        self.assertEqual(record["status"], NEEDS_REVIEW)
        self.assertEqual(record["retry_count"], 0)
        self.assertEqual(len(record["revisions"]), 1)
        self.assertIn("uncertain", record["status_reason"].lower())

    def test_a_correction_keeps_the_original_response_and_is_reviewed_again(self) -> None:
        record = _run_clean(WorkflowConfig(reviewer_model_id="mock-translator"))
        self.assertTrue(record["model"]["same_model_for_translation_and_review"])
        self.assertEqual(record["status"], AI_REVIEWED)
        self.assertEqual(record["retry_count"], 1)
        self.assertEqual(len(record["review_history"]), 2)
        self.assertNotEqual(record["revisions"][0]["raw_response"], record["revisions"][1]["raw_response"])
        self.assertIn("The count was left out.", record["revisions"][0]["raw_response"])
        self.assertNotIn("Three bhikkhus", record["revisions"][0]["raw_response"])
        self.assertIn("Three bhikkhus are in the grove.", record["revisions"][1]["english"])
        self.assertEqual(record["acceptance"]["human_approval"], "absent")
        self.assertIsNone(record["acceptance"]["basis"])
        self.assertFalse(record["certifies_scholarly_accuracy"])
        self.assertFalse(record["validation_results"]["establishes_semantic_completeness"])
        self.assertNotEqual(record["validation_history"][0]["status"], record["validation_results"]["status"])

    def test_the_same_problem_stops_the_loop(self) -> None:
        from translation_workflow import _fixture_knowledge, _persistent_handler, _persistent_page

        record = run_page(
            _persistent_page(),
            _fixture_knowledge(),
            _gateway(_persistent_handler),
            WorkflowConfig(max_corrections=2),
        )
        self.assertEqual(record["status"], NEEDS_REVIEW)
        self.assertEqual(record["retry_count"], 1)
        self.assertIn("persisted", record["stopped_reason"])
        self.assertEqual(record["revisions"][0]["raw_response"], record["raw_responses"][0]["body"])
        self.assertLessEqual(record["retry_count"], 2)

    def test_the_retry_limit_stops_a_queue_of_known_issues(self) -> None:
        def handler(purpose, model_id, prompt):
            if purpose == "translation":
                return _json({"english": "Line one BAD-A\nLine two BAD-B", "unresolved_terms": []})
            if purpose == "review":
                english = prompt.split("<<<CURRENT ENGLISH>>>", 1)[1].split("<<<END CURRENT ENGLISH>>>", 1)[0]
                findings = []
                if "BAD-A" in english:
                    findings.append(_finding("completeness", "severe", "AAA", "BAD-A", "The first line is wrong."))
                if "BAD-B" in english:
                    findings.append(_finding("completeness", "severe", "BBB", "BAD-B", "The second line is wrong."))
                return _json({"findings": findings, "uncertain": False})
            excerpt = prompt.split("<<<ENGLISH EXCERPT>>>", 1)[1].split("<<<END ENGLISH EXCERPT>>>", 1)[0]
            replacement = "OK-A" if "BAD-A" in excerpt else "OK-B"
            return _json({"replacement": replacement})

        record = run_page(
            _page("AAA one\nBBB two", page_id="queue"),
            TrustedKnowledge(),
            _gateway(handler),
            WorkflowConfig(max_corrections=1),
        )
        self.assertEqual(record["status"], NEEDS_REVIEW)
        self.assertEqual(record["retry_count"], 1)
        self.assertIn("retry limit", record["stopped_reason"])
        self.assertIn("BAD-A", record["revisions"][0]["english"])
        self.assertNotIn("BAD-A", record["revisions"][1]["english"])
        self.assertIn("BAD-B", record["revisions"][1]["english"])

    def test_a_new_issue_from_a_correction_stops_the_loop(self) -> None:
        def handler(purpose, model_id, prompt):
            if purpose == "translation":
                return _json({"english": "Kept.\nBAD", "unresolved_terms": []})
            if purpose == "review":
                english = prompt.split("<<<CURRENT ENGLISH>>>", 1)[1]
                if "NEW-PROBLEM" in english:
                    return _json(
                        {
                            "findings": [
                                _finding("faithfulness", "severe", "บรรทัดสอง", "NEW-PROBLEM", "The correction added a claim.")
                            ],
                            "uncertain": False,
                        }
                    )
                return _json(
                    {
                        "findings": [_finding("completeness", "severe", "บรรทัดหนึ่ง", "BAD", "The line is incomplete.")],
                        "uncertain": False,
                    }
                )
            return _json({"replacement": "NEW-PROBLEM"})

        record = run_page(
            _page("บรรทัดหนึ่ง\nบรรทัดสอง", page_id="new-issue"),
            TrustedKnowledge(),
            _gateway(handler),
            WorkflowConfig(max_corrections=2),
        )
        self.assertEqual(record["status"], NEEDS_REVIEW)
        self.assertEqual(record["retry_count"], 1)
        self.assertIn("new blocking issue", record["stopped_reason"])

    def test_the_prompt_sent_to_the_handler_contains_the_source_and_the_shelf(self) -> None:
        seen = {}

        def handler(purpose, model_id, prompt):
            seen.setdefault(purpose, prompt)
            if purpose == "translation":
                return _json({"english": "Introduction to the book.\nThree bhikkhus are in the grove.", "unresolved_terms": []})
            return _json({"findings": [], "uncertain": False})

        from translation_workflow import _clean_page, _fixture_knowledge

        record = run_page(_clean_page(), _fixture_knowledge(), _gateway(handler), WorkflowConfig())
        self.assertIn("ภิกษุ ๓ รูปอยู่ในสวน", seen["translation"])
        self.assertIn("bhikkhu", seen["translation"])
        self.assertIn(AUTHORITATIVE_HEADING, seen["translation"])
        self.assertIn("GUIDANCE ONLY", seen["translation"])
        self.assertEqual(record["status"], AI_REVIEWED)
        self.assertFalse(record["knowledge_mutated"])


class AcceptanceTests(unittest.TestCase):
    def test_validation_confidence_and_severe_issues_cannot_accept(self) -> None:
        clean = ReviewState(True, True, False, 0, 0, "")
        validation_only = decide(
            ReviewState(True, False, False, 0, 0, "", model_reported_confidence=0.99),
            policy=AUTOMATED_POLICY,
            automated_acceptance_authorized=True,
        )
        self.assertEqual(validation_only.status, NEEDS_REVIEW)
        confident = decide(clean, policy=HUMAN_REQUIRED, automated_acceptance_authorized=False)
        also_confident = decide(
            ReviewState(True, True, False, 0, 0, "", model_reported_confidence=0.99),
            policy=HUMAN_REQUIRED,
            automated_acceptance_authorized=False,
        )
        self.assertEqual(confident.status, also_confident.status)
        self.assertEqual(confident.status, AI_REVIEWED)
        blocked = decide(
            ReviewState(True, True, False, 1, 0, "", model_reported_confidence=0.99),
            policy=AUTOMATED_POLICY,
            automated_acceptance_authorized=True,
        )
        self.assertEqual(blocked.status, NEEDS_REVIEW)
        uncertain = decide(
            ReviewState(True, True, True, 0, 0, "The reviewer is uncertain."),
            policy=AUTOMATED_POLICY,
            automated_acceptance_authorized=True,
        )
        self.assertEqual(uncertain.status, NEEDS_REVIEW)

    def test_authorized_automated_acceptance_is_auditable_and_not_scholarly_verification(self) -> None:
        denied = _run_clean(WorkflowConfig(acceptance_policy=AUTOMATED_POLICY, automated_acceptance_authorized=False))
        self.assertEqual(denied["status"], AI_REVIEWED)
        accepted = _run_clean(
            WorkflowConfig(acceptance_policy=AUTOMATED_POLICY, automated_acceptance_authorized=True)
        )
        self.assertEqual(accepted["status"], ACCEPTED)
        self.assertEqual(accepted["acceptance"]["basis"], AUTOMATED_POLICY)
        self.assertFalse(accepted["acceptance"]["certifies_scholarly_accuracy"])
        self.assertFalse(accepted["certifies_semantic_accuracy"])
        self.assertEqual(accepted["acceptance"]["human_approval"], "not_a_human_approval")
        self.assertEqual(accepted["status_history"], [DRAFT, AI_REVIEWED, ACCEPTED])
        self.assertIn("not independently verified scholarly accuracy", accepted["status_reason"])
        self.assertTrue(all(gate["code"] != "model_confidence_ignored" or gate["passed"] for gate in accepted["gates"]))

    def test_unauthorized_status_transitions_are_rejected(self) -> None:
        with self.assertRaises(InvalidStatusTransition):
            assert_transition(DRAFT, ACCEPTED)
        with self.assertRaises(InvalidStatusTransition):
            assert_transition(ACCEPTED, REJECTED)
        decision = reject("The proposal contradicts the source.", current=DRAFT)
        self.assertEqual(decision.status, REJECTED)
        with self.assertRaises(InvalidStatusTransition):
            reject("too late", current=ACCEPTED)

    def test_unresolved_terminology_withholds_acceptance(self) -> None:
        def handler(purpose, model_id, prompt):
            if purpose == "translation":
                return _json(
                    {
                        "english": "Introduction ⟦unresolved: ลัทธิ⟧",
                        "unresolved_terms": ["ลัทธิ"],
                        "confidence": 0.99,
                    }
                )
            return _json({"findings": [], "uncertain": False, "confidence": 0.99})

        record = run_page(
            _page("ลัทธิ", page_id="unresolved"),
            TrustedKnowledge(),
            _gateway(handler),
            WorkflowConfig(acceptance_policy=AUTOMATED_POLICY, automated_acceptance_authorized=True),
        )
        self.assertEqual(record["status"], NEEDS_REVIEW)
        self.assertEqual(record["retry_count"], 0)
        codes = {item["code"]: item["status"] for item in record["validation_results"]["checks"]}
        self.assertEqual(codes["unresolved_terminology"], "failed")
        self.assertNotEqual(record["validation_results"], record["review_findings"])


class SafetyTests(unittest.TestCase):
    def test_live_mode_stops_before_a_network_client_exists(self) -> None:
        for authorized in (False, True):
            gateway = ModelGateway(mode=LIVE, live_models_authorized=authorized, handler=lambda *_a: self.fail("handler"))
            with self.assertRaises(ModelCallRefused):
                gateway.complete(purpose="translation", model_id="gemini", prompt="hello")
            self.assertFalse(gateway.network_requested)
            self.assertEqual(gateway.exchanges, [])

    def test_a_credential_in_the_prompt_is_refused(self) -> None:
        gateway = _gateway(lambda *_a: self.fail("handler"))
        with self.assertRaises(ModelCallRefused):
            gateway.complete(purpose="translation", model_id="mock", prompt="api_key=secret")
        self.assertEqual(gateway.exchanges, [])

    def test_protected_and_volume9_outputs_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            assert_output_allowed(PROJECT_ROOT / "data" / "output" / "v9_english")
        with self.assertRaises(ValueError):
            assert_output_allowed(PROJECT_ROOT / "data" / "output" / "english")
        with self.assertRaises(ValueError):
            assert_output_allowed(PROJECT_ROOT / "data" / "output")

    def test_deterministic_checks_do_not_claim_semantic_completeness(self) -> None:
        report = validate_extra_page(
            source_text="บรรทัด [1]\nภิกษุ ๓",
            english="Line",
            document_id="synthetic-fixture",
            page_id="p1",
            expected_document_id="synthetic-fixture",
            expected_page_id="p1",
            unresolved_terms=(),
            authoritative_terms=(("ภิกษุ", "bhikkhu"),),
            exact_tokens=("DN.1",),
            revision_numbers=(0, 0),
            issue_ids=("issue-1",),
            referenced_issue_ids=("missing-issue",),
        )
        self.assertFalse(report.establishes_semantic_completeness)
        codes = {item.code: item.status for item in report.checks}
        self.assertEqual(codes["line_count_differs"], "failed")
        self.assertEqual(codes["digit_token_absent"], "failed")
        self.assertEqual(codes["footnote_markers"], "failed")
        self.assertEqual(codes["approved_spelling_absent"], "failed")
        self.assertEqual(codes["exact_tokens"], "failed")
        self.assertEqual(codes["duplicate_revision"], "failed")
        self.assertEqual(codes["broken_issue_reference"], "failed")
        self.assertEqual(codes["names_and_doctrine"], "not_applicable")
        thai = validate_extra_page(
            source_text="คำ",
            english="คำ",
            document_id="synthetic-fixture",
            page_id="p1",
            expected_document_id="synthetic-fixture",
            expected_page_id="p1",
            unresolved_terms=(),
        )
        codes = {item.code: item.status for item in thai.checks}
        self.assertEqual(codes["thai_letters_in_english"], "failed")
        self.assertEqual(codes["empty_translation"], "passed")

    def test_model_modules_do_not_import_a_network_client(self) -> None:
        for name in ("pipeline_models", "pipeline_translation", "translation_workflow"):
            module = __import__(name)
            source = inspect.getsource(module)
            tree = ast.parse(source)
            imported = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                if isinstance(node, ast.ImportFrom) and node.module:
                    imported.append(node.module)
            for blocked in ("requests", "urllib", "httpx", "google.generativeai", "ollama"):
                self.assertFalse(any(item == blocked or item.startswith(blocked + ".") for item in imported))

    def test_inventory_lists_every_pdf_in_a_directory(self) -> None:
        pymupdf = __import__("pymupdf")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("one.pdf", "two.pdf"):
                document = pymupdf.open()
                document.new_page()
                document.save(folder / name)
                document.close()
            report = inventory_pdfs(folder)
        self.assertEqual(sorted(item["file_name"] for item in report["pdfs_present"]), ["one.pdf", "two.pdf"])
        self.assertFalse(report["model_called"])


class DryRunTests(unittest.TestCase):
    def test_dry_run_corrects_a_planted_error_and_stops_when_uncertain(self) -> None:
        original_socket = socket.socket

        class Guard(original_socket):
            def connect(self, *args, **kwargs):
                raise AssertionError("a socket connection was opened")

            def connect_ex(self, *args, **kwargs):
                raise AssertionError("a socket connection was opened")

        socket.socket = Guard
        try:
            with TemporaryDirectory() as tmp:
                summary = run_dry_run(Path(tmp))
                clean = json.loads((Path(tmp) / "clean-1.json").read_text(encoding="utf-8"))
                uncertain = json.loads((Path(tmp) / "uncertain-1.json").read_text(encoding="utf-8"))
                persistent = json.loads((Path(tmp) / "persistent-1.json").read_text(encoding="utf-8"))
        finally:
            socket.socket = original_socket
        self.assertEqual(summary["clean_page_status"], AI_REVIEWED)
        self.assertEqual(summary["uncertain_page_status"], NEEDS_REVIEW)
        self.assertEqual(summary["persistent_page_status"], NEEDS_REVIEW)
        self.assertFalse(summary["network_requested"])
        self.assertFalse(summary["proves_translation_accuracy"])
        self.assertTrue(summary["preservation_unchanged"])
        self.assertTrue(summary["original_raw_responses_preserved"])
        self.assertTrue(summary["retrieval_probes"]["exact_approved"])
        self.assertFalse(summary["retrieval_probes"]["near_approved_match"])
        self.assertTrue(summary["retrieval_probes"]["near_is_reminder"])
        self.assertFalse(summary["retrieval_probes"]["draft_approved_match"])
        self.assertEqual(summary["retrieval_probes"]["different_statement"], "No approved entry was found.")
        self.assertEqual(clean["review_findings"], [])
        self.assertEqual(clean["correction_history"][0]["issue_id"], "issue-count")
        self.assertTrue(uncertain["review_history"][0]["uncertain"])
        self.assertEqual(uncertain["correction_history"], [])
        self.assertIn("persisted", persistent["stopped_reason"])
        self.assertIn("The count was left out.", persistent["revisions"][0]["raw_response"])


def _run_clean(config: WorkflowConfig) -> dict:
    from translation_workflow import _clean_handler, _clean_page, _fixture_knowledge

    return run_page(_clean_page(), _fixture_knowledge(), _gateway(_clean_handler), config)


def _finding(category: str, severity: str, source: str, english: str, explanation: str, evidence: bool = True) -> dict:
    return {
        "issue_id": f"issue-{category}-{severity}",
        "category": category,
        "source_excerpt": source if evidence else "",
        "english_excerpt": english if evidence else "",
        "explanation": explanation if evidence else "",
        "severity": severity,
        "support_refs": [],
        "mechanically_verifiable": category == "completeness",
        "requires_linguistic_interpretation": category != "completeness",
        "proposed_correction": None,
    }


def knowledge_terms(knowledge: TrustedKnowledge) -> list[tuple[str, str]]:
    return [(entry.thai, entry.english) for entry in knowledge.glossary_entries]


if __name__ == "__main__":
    unittest.main()

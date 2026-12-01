"""Volume 9 scripture audit: marker alignment, reviewed corrections, rendering.

The audit reads the stored Thai pages and the stored drafts and changes
nothing in them. A passing audit shows that markers line up, no paragraph is
far shorter or longer than its page, and no Thai is left in the English. It
does not show that the English is correct. Rendering checks are separate:
they show where the text sits on the page. PDF page numbers start at 1.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pymupdf  # noqa: E402

from layout_validation import validate_rendered_page  # noqa: E402
from scripture_audit import (  # noqa: E402
    Correction,
    apply_corrections,
    audit_page,
    english_markers,
    load_corrections,
    main,
    refuse_output_folder,
    thai_markers,
)
from translation_pdf import write_translation_pdf  # noqa: E402


V9 = PROJECT_ROOT / "data" / "output" / "v9_english"
CORRECTIONS = PROJECT_ROOT / "data" / "corrections" / "volume9_scripture.json"
_EXTRACTED = {
    int(item["page"]): item["text"]
    for item in json.loads((PROJECT_ROOT / "data" / "output" / "extracted_pages.json").read_text(encoding="utf-8"))
}
_SCRIPTURE = sorted(
    int(item["pdf_page"])
    for item in json.loads((PROJECT_ROOT / "data" / "output" / "page_classification.json").read_text(encoding="utf-8"))["results"]
    if item["category"] == "canonical scripture"
)


def _draft(page: int) -> str:
    return json.loads((V9 / "drafts" / f"page_{page:04d}.json").read_text(encoding="utf-8"))["text"]


def _audit(page: int, english: str | None = None):
    return audit_page(page, _EXTRACTED[page], _draft(page) if english is None else english, _EXTRACTED.get(page - 1), _EXTRACTED.get(page + 1))


def _corrections(page: int) -> list[Correction]:
    records = json.loads(CORRECTIONS.read_text(encoding="utf-8"))["corrections"]
    return load_corrections([record for record in records if int(record["pdf_page"]) == page])


class StoredDraftTests(unittest.TestCase):
    def test_the_stored_marker_alignment(self) -> None:
        self.assertEqual(len(_SCRIPTURE), 247)
        audits = {page: _audit(page) for page in _SCRIPTURE}
        mismatched = [page for page, audit in audits.items() if not audit.markers_match]
        # Page 90 prints the marker 35 twice in the draft. Every other page matches in value and order.
        self.assertEqual(mismatched, [90])
        self.assertEqual(sum(len(audit.paragraphs) for audit in audits.values()), 558)
        self.assertEqual([page for page, audit in audits.items() if not audit.thai_markers], [page for page in _SCRIPTURE if not thai_markers(_EXTRACTED[page])])
        # No aligned paragraph is a length outlier, so none is grossly truncated, omitted or duplicated.
        self.assertEqual({page: audit.outliers for page, audit in audits.items() if audit.outliers}, {})
        for audit in audits.values():
            self.assertFalse(audit.certifies_semantic_accuracy)

    def test_ten_of_the_twelve_failed_pages_were_a_stale_ellipsis_check(self) -> None:
        # The batch-time check failed any "..." in a draft. These Thai pages print the same marks.
        stale = (228, 229, 232, 234, 268, 271, 272, 290, 296, 303)
        for page in stale:
            audit = _audit(page)
            self.assertEqual(audit.ellipses[0], audit.ellipses[1], page)
            self.assertGreaterEqual(audit.ellipses[0], 1, page)
            self.assertNotEqual(audit.validator_status, "FAILED", page)
            self.assertEqual(audit.validator_failures, (), page)

    def test_the_two_real_failures_and_the_duplicated_marker(self) -> None:
        self.assertEqual(_audit(239).thai_letters_in_english, 3)
        self.assertTrue(any(failure.startswith("untranslated_thai") for failure in _audit(239).validator_failures))
        self.assertTrue(any(failure.startswith("duplicated_marker") for failure in _audit(245).validator_failures))
        self.assertEqual(english_markers(_draft(90))[:3], ["35", "35", "36"])
        self.assertEqual(thai_markers(_EXTRACTED[90])[:3], ["35", "36", "37"])

    def test_the_audit_does_not_write_or_change_the_drafts(self) -> None:
        paths = [V9 / "drafts" / f"page_{page:04d}.json" for page in (77, 90, 239, 245)]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        for page in (77, 90, 239, 245):
            _audit(page)
        self.assertEqual({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}, before)


class CorrectionTests(unittest.TestCase):
    def test_every_correction_matches_one_place_and_cites_thai_on_its_page(self) -> None:
        records = json.loads(CORRECTIONS.read_text(encoding="utf-8"))["corrections"]
        self.assertEqual(sorted(int(record["pdf_page"]) for record in records), [77, 79, 79, 80, 84, 90, 94, 239, 245])
        cited = {
            77: "“รู้ไม่ได้ พระพุทธเจ้าข้า”",
            90: "[๓๕] ภิกษุทั้งหลาย สมณพราหมณ์เหล่านั้นมีวาทะว่าเที่ยง",
            239: "คำว่า ถือ ในที่นี้",
            245: "[๔๐๒] กัสสปะ",
            79: "(ที.สี.อ. ๑๑/๗๘)",
            80: "(ที.สี.อ. ๑๒/๘๐)",
            84: "ฤกษ์อาวาหมงคล ฤกษ์วิวาหมงคล",
            94: "ความหมั่นประกอบ ความไม่ประมาท",
        }
        for record in records:
            page = int(record["pdf_page"])
            self.assertEqual(_draft(page).count(record["old"]), 1, page)
            self.assertIn(cited[page], _EXTRACTED[page], page)
            self.assertIn(cited[page].strip("“”"), record["thai_evidence"], page)
            self.assertTrue(record["basis"] and record["defect"])

    def test_page_77_the_answer_is_we_cannot_know(self) -> None:
        fixed, refused = apply_corrections(_draft(77), _corrections(77))
        self.assertEqual(refused, [])
        self.assertIn("The bhikkhus replied, “We cannot know, Blessed One.”", fixed)
        self.assertNotIn("They could not", fixed)
        # Only that sentence changed.
        self.assertEqual(fixed.replace("We cannot know", "They could not"), _draft(77))
        # The question it answers is on page 76.
        self.assertIn("พวกเธอจะรู้ได้หรือว่าที่", _EXTRACTED[76].replace("\n", ""))

    def test_corrected_pages_pass_the_audit(self) -> None:
        for page in (77, 79, 80, 84, 90, 94, 239, 245):
            fixed, refused = apply_corrections(_draft(page), _corrections(page))
            self.assertEqual(refused, [], page)
            audit = _audit(page, fixed)
            self.assertNotEqual(audit.validator_status, "FAILED", page)
            self.assertTrue(audit.markers_match, page)
            self.assertEqual(audit.thai_letters_in_english, 0, page)
            self.assertEqual(audit.outliers, (), page)
        fixed_245, _ = apply_corrections(_draft(245), _corrections(245))
        self.assertIn("[402] Kassapa, there are some ascetics", fixed_245)
        self.assertEqual(fixed_245.count("402"), _draft(245).count("402") - 1)
        fixed_239, _ = apply_corrections(_draft(239), _corrections(239))
        self.assertIn("(Thai: thue)", fixed_239)

    def test_the_review_corrections_change_only_what_the_thai_supports(self) -> None:
        # Page 79 and 80: the commentary citation ที.สี.อ. is Dī.Sī.A., with no numeral I.
        fixed_79, refused = apply_corrections(_draft(79), _corrections(79))
        self.assertEqual(refused, [])
        self.assertEqual(fixed_79.count("(Dī.Sī.A. 11/78)"), 2)
        self.assertNotIn("Di.A.", fixed_79)
        self.assertEqual(fixed_79.replace("Dī.Sī.A.", "Di.A."), _draft(79))
        fixed_80, _ = apply_corrections(_draft(80), _corrections(80))
        self.assertIn("(Dī.Sī.A. 12/80)", fixed_80)
        self.assertNotIn(" I 12/80", fixed_80)
        self.assertEqual(fixed_80.replace("(Dī.Sī.A. 12/80)", "(Dī.A. I 12/80)"), _draft(80))
        # Page 84 prints the same Thai list as page 145, which the draft renders as receiving and giving a bride.
        fixed_84, _ = apply_corrections(_draft(84), _corrections(84))
        self.assertIn("setting an auspicious time for receiving a bride, for giving a bride, for laying out bedding", fixed_84)
        self.assertNotIn("moving into a house", fixed_84)
        self.assertIn("ฤกษ์อาวาหมงคล ฤกษ์วิวาหมงคล", _EXTRACTED[84])
        self.assertIn("ฤกษ์อาวาหมงคล ฤกษ์วิวาหมงคล", _EXTRACTED[145].replace("\n", " "))
        self.assertIn("auspicious time for receiving a bride, an auspicious time for giving a bride", _draft(145))
        # Page 94: four effort terms and proper attention are five items; the draft had six.
        fixed_94, _ = apply_corrections(_draft(94), _corrections(94))
        self.assertIn("ardent, endeavoring, devoted, and mindful, and by properly applying thought", fixed_94)
        self.assertNotIn("tireless", fixed_94)
        self.assertEqual(fixed_94.replace("devoted, and mindful", "devoted, tireless, and mindful"), _draft(94))

    def test_a_correction_that_does_not_match_exactly_once_is_refused(self) -> None:
        text = "A B A"
        none = Correction(1, "Z", "Y", "defect", "evidence", "basis")
        twice = Correction(1, "A", "Y", "defect", "evidence", "basis")
        once = Correction(1, "B", "C", "defect", "evidence", "basis")
        fixed, refused = apply_corrections(text, [none, twice, once])
        self.assertEqual(fixed, "A C A")
        self.assertEqual(len(refused), 2)
        self.assertEqual(apply_corrections(text, [Correction(1, "", "Y", "d", "e", "b")])[0], text)

    def test_the_rice_refuse_page_is_no_longer_failed_by_the_food_check(self) -> None:
        fixed, _ = apply_corrections(_draft(239), _corrections(239))
        self.assertEqual(_audit(239, fixed).validator_failures, ())


class CommandTests(unittest.TestCase):
    def test_the_command_writes_corrected_copies_and_a_report_to_a_new_folder(self) -> None:
        paths = [V9 / "drafts" / f"page_{page:04d}.json" for page in (77, 79, 80, 84, 90, 94, 239, 245)]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(main(["--out", folder]), 0)
            report = json.loads((Path(folder) / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report), 247)
            flagged = [
                page
                for page, item in report.items()
                if item["validator_status"] == "FAILED" or not item["markers_match"] or item["outliers"] or item["thai_letters_in_english"]
            ]
            self.assertEqual(flagged, [])
            written = sorted(path.name for path in Path(folder).glob("page_*.json"))
            self.assertEqual(
                written,
                ["page_0077.json", "page_0079.json", "page_0080.json", "page_0084.json", "page_0090.json", "page_0094.json", "page_0239.json", "page_0245.json"],
            )
            record = json.loads((Path(folder) / "page_0077.json").read_text(encoding="utf-8"))
            self.assertFalse(record["accepted_translation"])
            self.assertIn("We cannot know", record["text"])
            self.assertEqual(report["77"]["corrections_applied"], 1)
            self.assertFalse(report["77"]["certifies_semantic_accuracy"])
        self.assertEqual({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}, before)

    def test_the_command_refuses_a_folder_inside_the_production_tree(self) -> None:
        # The production tree here is a stand-in inside a temporary folder, so a failing
        # guard could not write into the real drafts.
        with tempfile.TemporaryDirectory() as folder:
            production = Path(folder) / "data" / "output"
            drafts = production / "drafts"
            drafts.mkdir(parents=True)
            for target in (drafts, production, production / "elsewhere"):
                with self.assertRaises(ValueError):
                    main(["--out", str(target), "--protected-root", str(production)])
            self.assertEqual(list(drafts.iterdir()), [])
            self.assertFalse((production / "elsewhere").exists())
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as other:
            refuse_output_folder(Path(folder) / "new", other)  # outside the protected tree: no error
        with self.assertRaises(ValueError):
            refuse_output_folder(V9 / "drafts", PROJECT_ROOT / "data" / "output")
        self.assertTrue(CORRECTIONS.is_file())


class RenderingTests(unittest.TestCase):
    """Layout results only. They do not say the English is right."""

    def test_corrected_pages_render_to_one_sheet_without_clipping_or_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for page in (77, 79, 80, 84, 90, 94, 239, 245):
                fixed, _ = apply_corrections(_draft(page), _corrections(page))
                path = Path(folder) / f"p{page}.pdf"
                write_translation_pdf(path, fixed, _EXTRACTED[page])
                sheet = pymupdf.open(path)
                self.assertEqual(sheet.page_count, 1, page)
                report = validate_rendered_page(path, english=fixed, route_name="scripture")
                for name in ("page_boundaries", "word_overlap", "page_area", "extracted_words", "thai_letters"):
                    self.assertEqual(report.check(name).status, "passed", (page, name))
                text = "".join(item.get_text() for item in sheet).replace("\xa0", " ")
                if page == 77:
                    self.assertIn("We cannot know, Blessed One.", text)
                if page == 239:
                    self.assertIn("(Thai: thue)", text)
                if page == 245:
                    self.assertIn("[402]", text)
                    self.assertNotIn("402.", text)

    def test_every_stored_scripture_pdf_passes_the_runnable_layout_checks(self) -> None:
        for page in _SCRIPTURE:
            path = V9 / "pdf" / f"page_{page:04d}.pdf"
            sheet = pymupdf.open(path)
            self.assertEqual(sheet.page_count, 1, page)
            report = validate_rendered_page(path, english=_draft(page), route_name="scripture")
            for name in ("page_boundaries", "word_overlap", "page_area", "font_replacement_marks", "submitted_tokens", "extracted_words", "thai_letters"):
                self.assertEqual(report.check(name).status, "passed", (page, name))


if __name__ == "__main__":
    unittest.main()

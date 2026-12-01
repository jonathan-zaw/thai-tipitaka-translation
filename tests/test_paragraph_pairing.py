"""Paragraph pairing prototype: six Volume 9 pages and the policy rules.

The prototype is read-only. It reads the frozen drafts and the source
geometry, calls no model, and is not wired into any renderer. A pairing is
a machine-generated candidate, never an accepted translation. PDF page
numbers start at 1 and are not the printed folios.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
TESTS_DIR = Path(__file__).resolve().parent
for folder in (SRC_DIR, TESTS_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import geometry_parity as parity  # noqa: E402
from classified_pdf import guide_flow_rows, preface_flow_rows  # noqa: E402
from paragraph_pairing import (  # noqa: E402
    MIN_CORRELATION,
    SourceItem,
    contents_items,
    english_lines,
    folio_item,
    pair_contents_page,
    pair_prose_page,
    prose_items,
)


V9 = PROJECT_ROOT / "data" / "output" / "v9_english"


def _draft(page: int) -> list[str]:
    path = V9 / "drafts" / f"page_{page:04d}.json"
    return english_lines(json.loads(path.read_text(encoding="utf-8"))["text"])


def _prose(page: int):
    rows = guide_flow_rows(parity.layout_for(9, page)) or preface_flow_rows(parity.layout_for(9, page))
    items = prose_items(rows)
    return items, pair_prose_page(page, items, folio_item(rows), _draft(page))


def _contents(page: int):
    items = contents_items(parity.layout_for(9, page))
    return items, pair_contents_page(page, items, _draft(page))


def _by_status(result, status: str):
    return [pair for pair in result.pairs if pair.status == status]


def _item(index: int, text: str, hanging: bool = False) -> SourceItem:
    return SourceItem(index, text, "paragraph", hanging)


def _thai(letters: int, lead: str = "") -> str:
    return lead + "กา" * (letters // 2)


def _english(words: int, lead: str = "") -> str:
    return (lead + " " + " ".join(["word"] * words)).strip()


class SixPageTests(unittest.TestCase):
    def test_every_page_keeps_the_candidate_flags(self) -> None:
        for page in (13, 35, 19, 55):
            result = _prose(page)[1]
            self._flags(result)
        for page in (67, 65):
            self._flags(_contents(page)[1])

    def _flags(self, result) -> None:
        self.assertFalse(result.certifies_semantic_accuracy)
        self.assertFalse(result.accepted_translation)
        self.assertFalse(result.model_called)
        # One source item and one English line are never used twice.
        self.assertEqual(len({pair.source_index for pair in result.pairs}), len(result.pairs))
        self.assertEqual(len({pair.english_index for pair in result.pairs}), len(result.pairs))
        for pair in result.pairs:
            self.assertTrue(pair.evidence)
            self.assertEqual(len(pair.fingerprint), 8)
            self.assertIn(pair.status, {"established", "supported"})
        for refusal in result.refusals:
            self.assertTrue(refusal.reason)

    def test_p13_numbered_items_are_established_and_the_first_two_paragraphs_supported(self) -> None:
        items, result = _prose(13)
        self.assertEqual((len(items), result.stats["english_lines"]), (8, 8))
        self.assertEqual(result.refusals, ())
        self.assertTrue(any("folio [๙] matches draft line '[9]'" in note and "start" in note for note in result.notes))
        established = _by_status(result, "established")
        self.assertEqual([pair.source_index for pair in established], [2, 3, 4, 5, 6, 7])
        self.assertEqual([pair.evidence for pair in established], [f"unique anchor {n} on both sides" for n in range(1, 7)])
        supported = _by_status(result, "supported")
        self.assertEqual([pair.source_index for pair in supported], [0, 1])
        for pair in supported:
            self.assertEqual(pair.basis, "count+shape")
            self.assertIn("equal counts (8)", pair.evidence)
        self.assertGreaterEqual(result.stats["correlation"], MIN_CORRELATION)
        self.assertTrue(result.pairs[0].english.startswith("A sutta having all three"))
        self.assertTrue(result.pairs[1].english.startswith("In addition"))
        self.assertTrue(result.pairs[2].english.startswith("1. Sutta"))

    def test_p35_heading_anchor_gap_and_supported_tail(self) -> None:
        items, result = _prose(35)
        self.assertEqual((len(items), result.stats["english_lines"]), (12, 12))
        self.assertEqual(result.refusals, ())
        self.assertTrue(any("folio [๓๑] matches draft line '[31]'" in note and "end" in note for note in result.notes))
        by_index = {pair.source_index: pair for pair in result.pairs}
        self.assertEqual(by_index[0].evidence, "unique anchor 4.4 on both sides")
        self.assertTrue(by_index[0].english.startswith("4.4 Main Essence"))
        for index in (1, 2):
            self.assertEqual((by_index[index].status, by_index[index].basis), ("established", "gap"))
            self.assertIn("gap between anchors 4.4 and 1", by_index[index].evidence)
            self.assertIn("against", by_index[index].evidence)
        self.assertEqual([by_index[n].evidence for n in range(3, 8)], [f"unique anchor {k} on both sides" for k in range(1, 6)])
        self.assertEqual([pair.source_index for pair in _by_status(result, "supported")], [8, 9, 10, 11])

    def test_p19_pairs_hanging_items_only_by_unique_anchor_and_refuses_the_shape_only_tail(self) -> None:
        items, result = _prose(19)
        hanging = {item.index for item in items if item.hanging}
        self.assertTrue(hanging, "the page is a hanging list")
        self.assertEqual(_by_status(result, "supported"), [])
        by_index = {pair.source_index: pair for pair in result.pairs}
        for index in hanging:
            self.assertEqual(by_index[index].basis, "anchor", index)
        refused = {refusal.subject: refusal.reason for refusal in result.refusals}
        self.assertEqual(set(refused), {"v9:p19:s14"})
        self.assertIn("correlate at", refused["v9:p19:s14"])
        self.assertIn(f"below {MIN_CORRELATION}", refused["v9:p19:s14"])
        self.assertEqual(len(result.pairs), 14)
        self.assertLess(result.stats["correlation"], MIN_CORRELATION)
        self.assertEqual(sum(1 for pair in result.pairs if pair.basis == "gap"), 2)

    def test_p55_refuses_whole_page_pairing_because_the_counts_differ(self) -> None:
        items, result = _prose(55)
        self.assertEqual((len(items), result.stats["english_lines"]), (7, 14))
        self.assertEqual([pair.basis for pair in result.pairs], ["anchor"])
        self.assertEqual(result.pairs[0].evidence, "unique anchor 12.5 on both sides")
        self.assertEqual(_by_status(result, "supported"), [])
        self.assertEqual(len(result.refusals), 6)
        for refusal in result.refusals:
            self.assertIn("paragraph counts differ (7 source paragraphs, 14 English lines)", refusal.reason)

    def test_p67_contents_pairs_every_line_and_handles_the_moved_folio(self) -> None:
        items, result = _contents(67)
        self.assertEqual((result.stats["source_numbers"], result.stats["english_numbers"]), (19, 19))
        self.assertEqual(result.refusals, ())
        self.assertEqual(len(result.pairs), 45)
        note = " ".join(result.notes)
        self.assertIn("folio [๖๓] matches draft line '[63]'", note)
        self.assertIn("printed at the end of the draft and at position 0 of the source", note)
        self.assertIn("sequence of 19 destination numbers is identical", note)
        self.assertEqual(sum(1 for pair in result.pairs if pair.basis == "number"), 19)
        evidence = [pair.evidence for pair in result.pairs]
        self.assertEqual(sum("numbered heading" in text for text in evidence), 1)
        self.assertEqual(sum("equals sign" in text for text in evidence), 6)
        by_index = {pair.source_index: pair for pair in result.pairs}
        self.assertEqual(by_index[1].english, "On What Is Impossible")
        self.assertEqual(by_index[11].english, "2. Sāmaññaphala Sutta")
        self.assertEqual(by_index[12].english, "The Story of King Ajātasattu and the Royal Ministers")
        # The two entries that share destination number 45 each keep their own title.
        self.assertEqual(by_index[7].english, "Simile of a Fisherman Casting a Net")
        self.assertEqual(by_index[5].english, "On Non-existence of the Round of Rebirth and Others")
        self.assertEqual(by_index[6].english, "๔๕")
        self.assertEqual(by_index[8].english, "๔๕")

    def test_p65_contents_pairs_entries_and_refuses_the_unordered_heading_block(self) -> None:
        items, result = _contents(65)
        self.assertEqual(len(result.pairs), 37)
        refused = {refusal.subject for refusal in result.refusals}
        self.assertEqual(refused, {f"v9:p65:s{n}" for n in (0, 1, 3, 5, 7, 8)})
        for refusal in result.refusals:
            self.assertIn("6 lines with no numbered heading, equals sign or elimination", refusal.reason)
        self.assertTrue(any("folio [๑] matches draft line '[๑]'" in note for note in result.notes))
        self.assertEqual(sum(1 for pair in result.pairs if pair.basis == "number"), 19)
        by_index = {pair.source_index: pair for pair in result.pairs}
        self.assertEqual(by_index[12].english, "The shorter section on virtue")
        # Entries sharing a destination number keep their own titles.
        self.assertEqual(
            [by_index[n].english for n in (20, 22, 24, 26)],
            ["The doctrine of speculating about the past 18", "The eternalist doctrine 4", "Ground 1", "Ground 2"],
        )

    def test_the_inputs_are_not_modified(self) -> None:
        paths = [V9 / "drafts" / f"page_{p:04d}.json" for p in (13, 35, 19, 55, 65, 67)]
        paths += [V9 / "pdf" / f"page_{p:04d}.pdf" for p in (13, 35, 19, 55, 65, 67)]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        for page in (13, 35, 19, 55):
            _prose(page)
        for page in (65, 67):
            _contents(page)
        self.assertEqual({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}, before)

    def test_only_the_opt_in_renderer_path_imports_the_pairing(self) -> None:
        # The pairing is used by the guide and contents routes behind use_pairing, which is off by default.
        allowed = {"paragraph_pairing.py", "classified_pdf.py", "page_pdf_route.py"}
        for path in SRC_DIR.glob("*.py"):
            if path.name in allowed:
                continue
            self.assertNotIn("paragraph_pairing", path.read_text(encoding="utf-8"), path.name)


class PolicyTests(unittest.TestCase):
    def _page(self, items, english, folio=None):
        return pair_prose_page(1, items, folio, english)

    def test_count_and_shape_alone_never_pair_a_paragraph(self) -> None:
        items = [_item(n, _thai(60 + 10 * n)) for n in range(5)]
        english = [_english(12 + 2 * n) for n in range(5)]
        result = self._page(items, english)
        self.assertEqual(result.pairs, ())
        self.assertEqual(len(result.refusals), 5)
        self.assertTrue(all("no unique numbered anchor" in r.reason for r in result.refusals))
        self.assertGreaterEqual(result.stats["correlation"], MIN_CORRELATION)

    def test_a_repeated_anchor_is_not_unique(self) -> None:
        items = [_item(0, _thai(60, "๑. ")), _item(1, _thai(70, "๑. ")), _item(2, _thai(80, "๒. "))]
        english = [_english(12, "1."), _english(14, "1."), _english(16, "2.")]
        result = self._page(items, english)
        established = _by_status(result, "established")
        self.assertEqual([pair.evidence for pair in established], ["unique anchor 2 on both sides"])
        # The repeated "1." is not an anchor. Its paragraphs are only supported, by count and shape.
        self.assertEqual({pair.source_index for pair in _by_status(result, "supported")}, {0, 1})

    def test_crossing_anchors_are_all_refused(self) -> None:
        items = [_item(0, _thai(60, "๑. ")), _item(1, _thai(70, "๒. ")), _item(2, _thai(80, "๓. "))]
        english = [_english(12, "1."), _english(16, "3."), _english(14, "2.")]
        result = self._page(items, english)
        self.assertEqual(result.pairs, ())
        self.assertTrue(any(r.subject == "anchors" and "cross" in r.reason for r in result.refusals))

    def test_a_gap_with_different_counts_is_refused(self) -> None:
        items = [_item(0, _thai(60, "๑. ")), _item(1, _thai(70)), _item(2, _thai(80, "๒. "))]
        english = [_english(12, "1."), _english(14), _english(15), _english(16, "2.")]
        result = self._page(items, english)
        self.assertEqual([pair.basis for pair in result.pairs], ["anchor", "anchor"])
        reasons = [r.reason for r in result.refusals if r.subject == "v9:p1:s1"]
        self.assertEqual(len(reasons), 1)
        self.assertIn("1 source paragraphs against 2 English lines", reasons[0])

    def test_a_gap_of_two_needs_lengths_that_fix_the_order(self) -> None:
        # Two paragraphs of equal Thai length with equal English length: the order is not fixed.
        items = [_item(0, _thai(60, "๑. ")), _item(1, _thai(100)), _item(2, _thai(100)), _item(3, _thai(60, "๒. "))]
        english = [_english(12, "1."), _english(20), _english(20), _english(12, "2.")]
        result = self._page(items, english)
        self.assertEqual({pair.source_index for pair in result.pairs}, {0, 3})
        self.assertEqual({r.subject for r in result.refusals}, {"v9:p1:s1", "v9:p1:s2"})
        self.assertTrue(all("do not fix their order" in r.reason for r in result.refusals))
        # Clearly different lengths fix it.
        items[1], items[2] = _item(1, _thai(60)), _item(2, _thai(200))
        english = [_english(12, "1."), _english(12), _english(40), _english(12, "2.")]
        fixed = self._page(items, english)
        self.assertEqual({pair.source_index for pair in fixed.pairs}, {0, 1, 2, 3})

    def test_a_hanging_item_without_an_anchor_is_never_paired_by_shape(self) -> None:
        items = [_item(0, _thai(60, "๑. ")), _item(1, _thai(70), hanging=True), _item(2, _thai(80))]
        english = [_english(12, "1."), _english(14), _english(16)]
        result = self._page(items, english)
        paired = {pair.source_index: pair for pair in result.pairs}
        self.assertEqual(paired[0].basis, "anchor")
        self.assertNotIn(1, paired)
        hanging = [r for r in result.refusals if r.subject == "v9:p1:s1"]
        self.assertIn("hanging-list paragraph", hanging[0].reason)
        self.assertEqual(paired[2].status, "supported")

    def test_a_support_run_must_touch_an_established_anchor(self) -> None:
        items = [_item(0, _thai(60, "๑. ")), _item(1, _thai(70)), _item(2, _thai(80)), _item(3, _thai(90))]
        english = [_english(12, "1."), _english(14), _english(16), _english(18)]
        result = self._page(items, english)
        self.assertEqual([pair.status for pair in result.pairs], ["established", "supported", "supported", "supported"])
        # Remove the anchor and nothing is paired.
        bare = self._page([_item(n, _thai(60 + 10 * n)) for n in range(4)], [_english(12 + 2 * n) for n in range(4)])
        self.assertEqual(bare.pairs, ())

    def test_a_length_outlier_withdraws_even_an_anchored_pair(self) -> None:
        items = [_item(n, _thai(120, f"{'๑๒๓๔๕'[n]}. ")) for n in range(5)]
        english = [_english(24, f"{n + 1}.") for n in range(5)]
        english[2] = _english(2, "3.")
        result = self._page(items, english)
        self.assertNotIn(2, {pair.source_index for pair in result.pairs})
        self.assertTrue(any("length outlier" in r.reason and r.subject == "v9:p1:s2" for r in result.refusals))

    def test_a_folio_that_differs_is_refused(self) -> None:
        items = [_item(0, _thai(60, "๑. ")), _item(1, _thai(70, "๒. ")), _item(2, _thai(80, "๓. "))]
        english = ["[9]", _english(12, "1."), _english(14, "2."), _english(16, "3.")]
        result = pair_prose_page(1, items, "[๑๐]", english)
        self.assertTrue(any(r.subject == "folio" for r in result.refusals))
        self.assertEqual(len(result.pairs), 3)

    def test_contents_with_different_number_sequences_are_refused(self) -> None:
        items = [SourceItem(0, "ชื่อ", "text"), SourceItem(1, "๑", "number"), SourceItem(2, "ชื่อ", "text"), SourceItem(3, "๒", "number"), SourceItem(4, "ชื่อ", "text"), SourceItem(5, "๓", "number")]
        same = ["Title", "๑", "Title", "๒", "Title", "๓"]
        self.assertEqual(len(pair_contents_page(1, items, same).pairs), 6)
        changed = ["Title", "๑", "Title", "๒", "Title", "๔"]
        result = pair_contents_page(1, items, changed)
        self.assertEqual(result.pairs, ())
        self.assertEqual([r.subject for r in result.refusals], ["page"])

    def test_a_contents_gap_of_two_lines_without_an_anchor_is_refused(self) -> None:
        items = [SourceItem(0, "ก", "text"), SourceItem(1, "ข", "text"), SourceItem(2, "๑", "number"), SourceItem(3, "ค", "text"), SourceItem(4, "๒", "number"), SourceItem(5, "ง", "text"), SourceItem(6, "๓", "number")]
        english = ["First", "Second", "๑", "Third", "๒", "Fourth", "๓"]
        result = pair_contents_page(1, items, english)
        self.assertEqual({r.subject for r in result.refusals}, {"v9:p1:s0", "v9:p1:s1"})
        self.assertEqual(len(result.pairs), 5)


if __name__ == "__main__":
    unittest.main()

"""Saved drafts linked to source elements. No model call and no saved file is changed.

A link is a structural match. It does not show that the English means
what the Thai says.
"""

from __future__ import annotations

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

from classified_pdf import render_classified_page  # noqa: E402
from contents_package import ContentsEntry, ContentsPackage  # noqa: E402
from draft_renderer_link import (  # noqa: E402
    RendererDraft,
    link_draft_to_renderer,
    link_saved_page,
    link_scripture_draft,
    load_saved_page,
)
from nonscripture_package import NonScriptureEntry, NonScripturePackage, ReviewLine  # noqa: E402
from page_relationships import ABBREVIATIONS, INDEX, TEXT_PATTERN  # noqa: E402
from translation_package import REVIEW_REQUIRED  # noqa: E402


_WATCH = (
    PROJECT_ROOT / "data" / "output" / "volume10" / "drafts" / "page_0509.json",
    PROJECT_ROOT / "data" / "output" / "volume10" / "pdf" / "page_0509.pdf",
    PROJECT_ROOT / "data" / "output" / "volume10" / "drafts" / "page_0071.json",
    PROJECT_ROOT / "data" / "output" / "volume10" / "drafts" / "page_0077.json",
    PROJECT_ROOT / "data" / "output" / "volume10" / "drafts" / "page_0559.json",
    PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts" / "page_0059.json",
    PROJECT_ROOT / "data" / "output" / "volume10" / "drafts" / "page_0085.json",
)


def _stamp(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _entry(line_id: str, text: str, related: tuple[tuple[str, str], ...]) -> NonScriptureEntry:
    return NonScriptureEntry(
        kind=INDEX,
        source_line_id=line_id,
        source_text=text,
        related_line_ids=tuple(item[0] for item in related),
        related_texts=tuple(item[1] for item in related),
        evidence=(TEXT_PATTERN,),
    )


def _index_package(*entries: NonScriptureEntry) -> NonScripturePackage:
    ids: list[str] = []
    for entry in entries:
        ids.append(entry.source_line_id)
        ids.extend(entry.related_line_ids)
    return NonScripturePackage(
        kind=INDEX,
        status=REVIEW_REQUIRED,
        confirmed=True,
        entries=entries,
        unresolved_lines=(),
        source_line_ids=tuple(ids),
        notes=(),
    )


class DraftRendererLinkTests(unittest.TestCase):
    before: dict[Path, tuple[int, int] | None]

    @classmethod
    def setUpClass(cls) -> None:
        cls.before = {path: _stamp(path) for path in _WATCH}
        cls.page_509 = load_saved_page(10, 509)
        cls.page_555 = load_saved_page(10, 555)
        cls.page_559 = load_saved_page(10, 559)
        cls.page_71 = load_saved_page(10, 71)
        cls.page_77 = load_saved_page(10, 77)
        cls.page_13 = load_saved_page(10, 13)
        cls.page_85 = load_saved_page(10, 85)
        cls.page_59 = load_saved_page(9, 59)

    @classmethod
    def tearDownClass(cls) -> None:
        for path, stamp in cls.before.items():
            if _stamp(path) != stamp:
                raise AssertionError(f"The link tests changed {path}")

    def test_a_result_cannot_certify_the_english(self) -> None:
        with self.assertRaises(ValueError):
            RendererDraft(1, "index", (), (), None, certifies_semantic_accuracy=True)

    def test_saved_index_draft_keeps_locators_and_flags_shared_ones(self) -> None:
        linked = link_saved_page(self.page_509)
        self._assert_unverified(linked)
        brahma = self._link(linked, "พระพรหม")
        self.assertEqual(brahma.status, "linked")
        self.assertEqual(brahma.english, "Brahmā")
        locator = next(link for link in linked.links if link.partner_id == brahma.source_id)
        self.assertEqual(locator.status, "preserved")
        self.assertIsNone(locator.english)
        self.assertIn("๒๘๓/๒๑๔", locator.source_text)
        self.assertIn("locator: ๒๘๓/๒๑๔", linked.reply or "")
        for name in ("พระภารทวาชะ", "พระภิยโยสะ"):
            shared = self._link(linked, name)
            self.assertEqual(shared.status, "ambiguous")
            self.assertIsNone(shared.english)
        self.assertTrue(any("Bhāradvāja" in flag.detail for flag in linked.flags))
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "page.pdf"
            rendered = render_classified_page(
                pdf_page=509,
                category=self.page_509.category,
                strategy="index",
                confirmed=True,
                english=linked.reply,
                package=self.page_509.package,
                relationships=self.page_509.relationships,
                destination=destination,
            )
            self.assertFalse(rendered.certifies_semantic_accuracy)
            document = pymupdf.open(destination)
            try:
                text = document[0].get_text()
            finally:
                document.close()
        self.assertIn("Brahmā", text)
        self.assertIn("283/214-215", text)
        self.assertNotIn("Bhāradvāja", text)
        self.assertNotIn("Bhiyyosa", text)

    def test_a_counted_index_links_by_the_locator_not_by_the_heading(self) -> None:
        linked = link_saved_page(self.page_555)
        scents = self._link(linked, "กลิ่น ๒")
        self.assertEqual(scents.status, "linked")
        self.assertEqual(scents.english, "Scents 2")
        locator = next(link for link in linked.links if link.partner_id == scents.source_id)
        self.assertIn("๓๖๕/๒๙๑", locator.source_text)
        self.assertIsNone(locator.english)
        self.assertFalse(any(link.english == "Doctrinal Categories" for link in linked.links))
        self.assertTrue(any(link.status == "missing" and "หมวด" in link.source_text for link in linked.links))

    def test_a_committee_draft_keeps_attributes_and_flags_a_short_block(self) -> None:
        linked = link_saved_page(self.page_559)
        name = self._link(linked, "๑. พระราชวรมุนี")
        self.assertEqual(name.status, "preserved")
        self.assertIsNone(name.english)
        role = next(link for link in linked.links if link.role == "role" and link.partner_id == name.source_id)
        self.assertEqual(role.english, "Chief Editor")
        degree = next(link for link in linked.links if "ป.ธ.๙" in link.source_text and link.partner_id == name.source_id)
        self.assertEqual(degree.status, "preserved")
        self.assertIsNone(degree.english)
        self.assertIn("attribute: ป.ธ.๙,พธ.บ.,Ph.D.", linked.reply or "")
        self.assertNotIn("english: 1. Phra Rājavaramunī", linked.reply or "")
        short = self._link(linked, "๑๒. นายจำนงค์ ทองประเสริฐ")
        self.assertTrue(any(flag.source_id == short.source_id and flag.code == "ambiguous" for flag in linked.flags))
        self.assertFalse(any(link.partner_id == short.source_id and link.english for link in linked.links))

    def test_a_prose_abbreviation_draft_does_not_invent_token_pairs(self) -> None:
        linked = link_saved_page(self.page_71)
        token = self._link(linked, "วิ.มหา.")
        self.assertEqual(token.status, "preserved")
        self.assertIsNone(token.english)
        self.assertIn("english: วิ.มหา.", linked.reply or "")
        self.assertNotIn("Vi.Mahā.", linked.reply or "")
        self.assertNotIn("description english: Vinayapiṭaka", linked.reply or "")
        description = next(link for link in linked.links if link.partner_id == token.source_id)
        self.assertEqual(description.status, "missing")
        self.assertIsNone(description.english)
        self.assertTrue(
            any(
                flag.code == "token_identified" and flag.source_id == token.source_id and "Vi.Mahā." in flag.detail
                for flag in linked.flags
            )
        )
        self.assertFalse(any(flag.code == "ambiguous" and flag.source_id == token.source_id for flag in linked.flags))
        self.assertTrue(
            any(flag.source_id == description.source_id and "preserved unresolved" in flag.detail for flag in linked.flags)
        )
        self.assertEqual(
            {link.status for link in linked.links if link.role == "description"},
            {"missing"},
        )

    def test_a_repeated_abbreviation_token_is_not_given_a_description(self) -> None:
        first = NonScriptureEntry(
            kind=ABBREVIATIONS,
            source_line_id="t1",
            source_text="วิ.มหา.",
            related_line_ids=("d1",),
            related_texts=("วินยปิฏก",),
            evidence=(TEXT_PATTERN,),
        )
        second = NonScriptureEntry(
            kind=ABBREVIATIONS,
            source_line_id="t2",
            source_text="วิ.มหา.",
            related_line_ids=("d2",),
            related_texts=("มหาวิภงฺคปาลิ",),
            evidence=(TEXT_PATTERN,),
        )
        package = NonScripturePackage(
            kind=ABBREVIATIONS,
            status=REVIEW_REQUIRED,
            confirmed=True,
            entries=(first, second),
            unresolved_lines=(),
            source_line_ids=("t1", "d1", "t2", "d2"),
            notes=(),
        )
        linked = link_draft_to_renderer("Vi.Mahā. Vinayapiṭaka\n", package)
        self.assertTrue(all(link.status == "ambiguous" for link in linked.links if link.role == "token"))
        self.assertTrue(all(link.status == "missing" and link.english is None for link in linked.links if link.role == "description"))
        self.assertNotIn("Vinayapiṭaka", linked.reply or "")

    def test_an_absent_abbreviation_token_stays_missing(self) -> None:
        entry = NonScriptureEntry(
            kind=ABBREVIATIONS,
            source_line_id="t1",
            source_text="วิ.มหา.",
            related_line_ids=("d1",),
            related_texts=("วินยปิฏก",),
            evidence=(TEXT_PATTERN,),
        )
        package = NonScripturePackage(
            kind=ABBREVIATIONS,
            status=REVIEW_REQUIRED,
            confirmed=True,
            entries=(entry,),
            unresolved_lines=(),
            source_line_ids=("t1", "d1"),
            notes=(),
        )
        linked = link_draft_to_renderer("Vinayapiṭaka alone\n", package)
        token = self._link(linked, "วิ.มหา.")
        self.assertEqual(token.status, "preserved")
        self.assertTrue(any(flag.code == "missing" and flag.source_id == "t1" for flag in linked.flags))
        self.assertFalse(any(flag.code == "token_identified" for flag in linked.flags))
        self.assertIsNone(self._link(linked, "วินยปิฏก").english)

    def test_a_structured_abbreviation_draft_uses_exact_tokens(self) -> None:
        linked = link_saved_page(self.page_59)
        token = self._link(linked, "วิ.มหา.")
        self.assertEqual(token.status, "preserved")
        description = next(link for link in linked.links if link.partner_id == token.source_id)
        self.assertEqual(description.status, "linked")
        self.assertEqual(description.english, "Vinayapiṭaka")
        self.assertIn("วินยปิฏก", description.source_text)
        self.assertIn("description thai: วินยปิฏก", linked.reply or "")

    def test_separated_contents_lines_keep_the_source_number(self) -> None:
        linked = link_saved_page(self.page_77)
        title = self._link(linked, "คำปรารภ")
        number = next(link for link in linked.links if link.source_id == title.partner_id)
        self.assertEqual(number.role, "destination")
        self.assertEqual(number.source_text.strip(), "[๑]")
        self.assertEqual(number.status, "preserved")
        self.assertEqual(title.status, "missing")
        self.assertIsNone(title.english)
        self.assertIsNone(linked.reply)
        shared = [link for link in linked.links if link.source_text.strip() in {"เทวทูต ๔", "คนชรา"}]
        self.assertEqual({link.status for link in shared}, {"missing"})
        self.assertEqual(
            {
                next(item.source_text.strip() for item in linked.links if item.source_id == link.partner_id)
                for link in shared
            },
            {"๒๒"},
        )
        self.assertFalse(any("more than one title" in flag.detail for flag in linked.flags))
        self.assertNotIn("Preface", linked.reply or "")

    def test_a_named_contents_title_keeps_the_source_number(self) -> None:
        package = ContentsPackage(
            status=REVIEW_REQUIRED,
            entries=(
                ContentsEntry("t1", "คำปรารภ", "n1", "[๑]", ("row",)),
                ContentsEntry("t2", "เทวทูต ๔", "n2", "๒๒", ("row",)),
                ContentsEntry("t3", "คนชรา", "n3", "๒๒", ("row",)),
            ),
            unresolved_lines=(),
            source_line_ids=("t1", "n1", "t2", "n2", "t3", "n3"),
        )
        reply = "\n".join(
            (
                "CONTENTS ENTRIES",
                "thai: คำปรารภ",
                "english: Preface",
                "destination page number: [1]",
                "thai: เทวทูต ๔",
                "english: The four messengers",
                "destination page number: 22",
                "thai: คนชรา",
                "english: An old person",
                "destination page number: ๒๒",
                "UNRESOLVED LINES",
            )
        )
        linked = link_draft_to_renderer(reply, package)
        self.assertEqual(self._link(linked, "คำปรารภ").english, "Preface")
        self.assertEqual(self._link(linked, "เทวทูต ๔").english, "The four messengers")
        self.assertEqual(self._link(linked, "คนชรา").english, "An old person")
        self.assertEqual(linked.reply, "Preface\n[๑]\nThe four messengers\n๒๒\nAn old person\n๒๒")
        self.assertFalse(any(link.status == "ambiguous" and link.role == "title" for link in linked.links))

    def test_a_contents_number_beside_a_draft_line_is_not_a_match(self) -> None:
        package = ContentsPackage(
            status=REVIEW_REQUIRED,
            entries=(ContentsEntry("t1", "คำปรารภ", "n1", "[๑]", ("row",)),),
            unresolved_lines=(),
            source_line_ids=("t1", "n1"),
        )
        linked = link_draft_to_renderer("Preface\n[1]\n", package)
        title = self._link(linked, "คำปรารภ")
        self.assertEqual(title.status, "missing")
        self.assertIsNone(title.english)
        self.assertIsNone(linked.reply)
        self.assertTrue(any(flag.code == "unapplied_draft" and "Preface" in flag.detail for flag in linked.flags))

    def test_a_repeated_contents_title_and_a_wrong_number_stay_unresolved(self) -> None:
        package = ContentsPackage(
            status=REVIEW_REQUIRED,
            entries=(
                ContentsEntry("t1", "คำปรารภ", "n1", "[๑]", ("row",)),
                ContentsEntry("t2", "คำปรารภ", "n2", "[๒]", ("row",)),
                ContentsEntry("t3", "บทนำ", "n3", "[๗]", ("row",)),
            ),
            unresolved_lines=(),
            source_line_ids=("t1", "n1", "t2", "n2", "t3", "n3"),
        )
        reply = "\n".join(
            (
                "CONTENTS ENTRIES",
                "thai: คำปรารภ",
                "english: Preface",
                "destination page number: [1]",
                "thai: บทนำ",
                "english: Introduction",
                "destination page number: 8",
                "UNRESOLVED LINES",
            )
        )
        linked = link_draft_to_renderer(reply, package)
        self.assertTrue(all(link.status == "ambiguous" for link in linked.links if link.source_text.strip() == "คำปรารภ"))
        introduction = self._link(linked, "บทนำ")
        self.assertEqual(introduction.status, "ambiguous")
        self.assertIsNone(introduction.english)
        self.assertTrue(any(flag.code == "identifier_mismatch" and flag.source_id == "t3" for flag in linked.flags))
        number = next(link for link in linked.links if link.source_id == "n3")
        self.assertEqual(number.source_text, "[๗]")
        self.assertIsNone(linked.reply)

    def test_an_unconfirmed_page_is_not_paired(self) -> None:
        linked = link_saved_page(self.page_13)
        self.assertIsNone(linked.reply)
        self.assertEqual(linked.links, ())
        self.assertEqual(linked.flags[0].code, "unconfirmed_layout")

    def test_a_prose_scripture_draft_does_not_claim_element_links(self) -> None:
        linked = link_saved_page(self.page_85)
        self.assertIsNone(linked.reply)
        self.assertTrue(linked.links)
        self.assertTrue(all(link.status == "missing" and link.english is None for link in linked.links))
        self.assertTrue(all(flag.code == "prose_not_linked" for flag in linked.flags if flag.source_id))
        saved = json.loads((PROJECT_ROOT / "data" / "output" / "volume10" / "drafts" / "page_0085.json").read_text())
        self.assertIsNone(saved["blocks"])

    def test_thai_in_an_english_field_is_flagged_and_left_empty(self) -> None:
        package = _index_package(_entry("t1", "พระพรหม", (("l1", "๙/๔"),)))
        linked = link_draft_to_renderer("Brahmā พระ\n9/4\n", package)
        term = self._link(linked, "พระพรหม")
        self.assertIsNone(term.english)
        self.assertEqual(term.status, "missing")
        self.assertTrue(any(flag.code == "unexpected_thai" and flag.source_id == term.source_id for flag in linked.flags))
        self.assertNotIn("Brahmā", linked.reply or "")
        self.assertIn("locator: ๙/๔", linked.reply or "")

    def test_duplicate_locators_and_a_missing_locator_are_flagged(self) -> None:
        shared = _index_package(
            _entry("t1", "พระภารทวาชะ", (("l1", "๙/๔"),)),
            _entry("t2", "พระภิยโยสะ", (("l2", "๙/๔"),)),
        )
        linked = link_draft_to_renderer("Bhāradvāja\n9/4\nBhiyyosa\n9/4\n", shared)
        self.assertTrue(all(link.role != "term" or link.status == "ambiguous" for link in linked.links))
        self.assertNotIn("Bhāradvāja", linked.reply or "")
        missing = _index_package(_entry("t1", "พระพลานามัย", (("l1", "๑๓๒/๗๗"),)))
        linked = link_draft_to_renderer("full strength\n1/1\n", missing)
        self.assertEqual(self._link(linked, "พระพลานามัย").status, "missing")
        self.assertTrue(any(flag.code == "unapplied_draft" for flag in linked.flags))
        self.assertIn("locator: ๑๓๒/๗๗", linked.reply or "")

    def test_western_digits_keep_the_source_contents_number(self) -> None:
        package = ContentsPackage(
            status=REVIEW_REQUIRED,
            entries=(
                ContentsEntry("t1", "คำปรารภ", "n1", "[๑]", ("row",)),
            ),
            unresolved_lines=(),
            source_line_ids=("t1", "n1"),
        )
        reply = "\n".join(
            (
                "CONTENTS ENTRIES",
                "thai: คำปรารภ",
                "english: Preface",
                "destination page number: [1]",
                "UNRESOLVED LINES",
            )
        )
        linked = link_draft_to_renderer(reply, package)
        title = self._link(linked, "คำปรารภ")
        self.assertEqual(title.status, "linked")
        self.assertEqual(title.english, "Preface")
        number = next(link for link in linked.links if link.source_id == "n1")
        self.assertEqual(number.source_text, "[๑]")
        self.assertEqual(number.status, "preserved")
        self.assertEqual(linked.reply, "Preface\n[๑]")

    def test_one_scripture_block_does_not_cover_another_element(self) -> None:
        linked = link_scripture_draft(
            (("e1", "[๑]"), ("e2", "เอวมฺเม สุตํ")),
            "",
            ({"element_id": "e1", "text": "[1]"}, {"element_id": "e9", "text": "extra"}),
            pdf_page=85,
        )
        first = next(link for link in linked.links if link.source_id == "e1")
        second = next(link for link in linked.links if link.source_id == "e2")
        self.assertEqual(first.status, "linked")
        self.assertEqual(first.english, "[1]")
        self.assertEqual(second.status, "missing")
        self.assertIsNone(second.english)
        self.assertTrue(any(flag.code == "unapplied_draft" for flag in linked.flags))

    def _link(self, linked: RendererDraft, source_text: str):
        return next(link for link in linked.links if link.source_text.strip() == source_text)

    def _assert_unverified(self, linked: RendererDraft) -> None:
        self.assertFalse(linked.certifies_semantic_accuracy)
        self.assertFalse(linked.model_called)
        self.assertFalse(linked.files_modified)

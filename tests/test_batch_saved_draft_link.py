"""The batch PDF writer links a saved draft before drawing a paired page.

The linker runs inside the normal route used by ``write_batch_pages``.
Scripture, contents, and unconfirmed pages keep their existing writers.
A page whose PDF is already stored is left as it is. No model is called,
and a written file does not certify the English.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pymupdf  # noqa: E402

from classified_pdf import render_classified_page  # noqa: E402
from draft_renderer_link import link_saved_page  # noqa: E402
from gemini_batch_sample import VOLUME_10_ROOT, write_batch_pages  # noqa: E402
from translation_pdf import write_translation_pdf  # noqa: E402
from page_pdf_route import (  # noqa: E402
    CONFIRMED_ROUTE,
    CURRENT_ROUTE,
    REMAINING_CHECKS,
    SCRIPTURE_ROUTE,
    load_classification_by_page,
)


_BOOK = {
    "pdf_path": PROJECT_ROOT / "data" / "input" / "10.พระสุตตันตปิฎก (สุตตันต. ๒).pdf",
    "extracted_pages_path": VOLUME_10_ROOT / "extracted_pages.json",
    "classification_path": VOLUME_10_ROOT / "page_classification.json",
    "draft_dir": VOLUME_10_ROOT / "drafts",
}
_WATCH = (
    _BOOK["draft_dir"] / "page_0509.json",
    _BOOK["draft_dir"] / "page_0555.json",
    _BOOK["draft_dir"] / "page_0559.json",
    _BOOK["draft_dir"] / "page_0077.json",
    _BOOK["draft_dir"] / "page_0085.json",
    _BOOK["draft_dir"] / "page_0013.json",
    _BOOK["draft_dir"] / "page_0014.json",
    VOLUME_10_ROOT / "pdf" / "page_0509.pdf",
    VOLUME_10_ROOT / "pdf" / "page_0555.pdf",
    VOLUME_10_ROOT / "pdf" / "page_0559.pdf",
    VOLUME_10_ROOT / "page_classification.json",
    PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts" / "page_0059.json",
)


def _stamp(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _pdf_text(path: Path) -> str:
    document = pymupdf.open(path)
    try:
        return "".join(page.get_text() for page in document).replace("\xa0", " ")
    finally:
        document.close()


def _targets(root: Path, page: int) -> dict[str, Path]:
    name = f"page_{page:04d}"
    return {
        "packages": root / "packages" / f"{name}.json",
        "prompts": root / "prompts" / f"{name}.json",
        "responses": root / "responses" / f"{name}.json",
        "drafts": root / "drafts" / f"{name}.json",
        "checks": root / "checks" / f"{name}.json",
        "pdf": root / "pdf" / f"{name}.pdf",
    }


class BatchSavedDraftLinkTests(unittest.TestCase):
    texts: dict[int, str]
    classes: dict[int, dict]
    before: dict[Path, tuple[int, int] | None]

    @classmethod
    def setUpClass(cls) -> None:
        payload = json.loads(_BOOK["extracted_pages_path"].read_text(encoding="utf-8"))
        cls.texts = {int(item["page"]): item.get("text") or "" for item in payload}
        cls.classes = load_classification_by_page(_BOOK["classification_path"])
        cls.before = {path: _stamp(path) for path in _WATCH}

    @classmethod
    def tearDownClass(cls) -> None:
        for path, stamp in cls.before.items():
            if _stamp(path) != stamp:
                raise AssertionError(f"The batch link tests changed {path}")

    def test_the_batch_links_a_saved_draft_before_drawing(self) -> None:
        pages = (509, 555, 559)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = [self._prepared(root, page) for page in pages]
            drafts = {
                page: json.loads(item["targets"]["drafts"].read_text(encoding="utf-8"))["text"]
                for page, item in zip(pages, prepared)
            }
            with (
                patch("draft_renderer_link.link_saved_page", wraps=link_saved_page) as linker,
                patch("page_pdf_route.render_classified_page", wraps=render_classified_page) as renderer,
                patch("gemini_batch_sample._post_json", side_effect=AssertionError("a model was called")),
            ):
                statuses = write_batch_pages(prepared, {})
            self.assertEqual(
                statuses,
                ["509: structural_review", "555: structural_review", "559: structural_review"],
            )
            self.assertEqual([call.args[0].pdf_page for call in linker.call_args_list], list(pages))
            drawn = {call.kwargs["pdf_page"]: call.kwargs["english"] for call in renderer.call_args_list}
            for page, item in zip(pages, prepared):
                saved = next(call.args[0] for call in linker.call_args_list if call.args[0].pdf_page == page)
                self.assertEqual(saved.draft_text, drafts[page])
                self.assertTrue(saved.confirmed)
                self.assertTrue(saved.relationships)
                self.assertIsNotNone(saved.package)
                self.assertNotEqual(drawn[page], drafts[page])
                self.assertIn("ENTRIES", drawn[page])
                record = item["render_context"]["route_record"]
                self.assertEqual(record.route, CONFIRMED_ROUTE)
                self.assertTrue(record.copies_source_relationships)
                self.assertTrue(record.draft_links)
                self.assertFalse(record.certifies_semantic_accuracy)
                self.assertFalse(record.model_called)
                self.assertFalse(record.translation_complete)
                self.assertEqual(record.checks_still_required, REMAINING_CHECKS)
                self.assertIn("incorrect English", record.checks_still_required)
                self.assertIn("one source element", record.note)
            self._assert_page_509(prepared[0], drawn[509])
            self._assert_page_555(prepared[1], drawn[555])
            self._assert_page_559(prepared[2], drawn[559])

    def test_scripture_and_charts_skip_the_linker_and_contents_keeps_numbers(self) -> None:
        pages = (85, 77, 13, 14)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = [self._prepared(root, page) for page in pages]
            drafts = {
                page: json.loads(item["targets"]["drafts"].read_text(encoding="utf-8"))["text"]
                for page, item in zip(pages, prepared)
            }
            with (
                patch("draft_renderer_link.link_saved_page", wraps=link_saved_page) as linker,
                patch("page_pdf_route.render_classified_page", wraps=render_classified_page) as renderer,
                patch("page_pdf_route.write_translation_pdf", wraps=write_translation_pdf) as writer,
            ):
                statuses = write_batch_pages(prepared, {})
            self.assertEqual(
                [call.args[0].pdf_page for call in linker.call_args_list],
                [77],
            )
            self.assertEqual(
                statuses,
                [
                    "85: structural_review",
                    "77: structural_review",
                    "13: structural_review",
                    "14: structural_review",
                ],
            )
            self.assertEqual(list(renderer.call_args_list), [])
            self.assertEqual(
                [call.args[0].name for call in writer.call_args_list],
                ["page_0085.pdf", "page_0013.pdf", "page_0014.pdf"],
            )
            routes = {85: SCRIPTURE_ROUTE, 77: CONFIRMED_ROUTE, 13: CURRENT_ROUTE, 14: CURRENT_ROUTE}
            for page in pages:
                record = prepared[pages.index(page)]["render_context"]["route_record"]
                self.assertEqual(record.route, routes[page])
                self.assertFalse(record.certifies_semantic_accuracy)
                self.assertFalse(record.translation_complete)
                if page == 77:
                    self.assertTrue(record.draft_links)
                    self.assertTrue(record.copies_source_relationships)
                else:
                    self.assertEqual(record.draft_links, ())
            self.assertIn(drafts[85].splitlines()[0], _pdf_text(prepared[0]["targets"]["pdf"]))
            contents = _pdf_text(prepared[pages.index(77)]["targets"]["pdf"])
            self.assertIn("คำปรารภ", contents)
            self.assertIn("[๑]", contents)
            self.assertNotIn("Preface", contents)
            for page in (13, 14):
                sheet = _pdf_text(prepared[pages.index(page)]["targets"]["pdf"])
                self.assertIn("Vipassī", sheet)
                self.assertIn("Chart", sheet)

    def test_an_existing_pdf_is_not_regenerated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = self._prepared(root, 509)
            item["targets"]["pdf"].parent.mkdir(parents=True, exist_ok=True)
            item["targets"]["pdf"].write_bytes(b"already written")
            with patch("draft_renderer_link.link_saved_page", wraps=link_saved_page) as linker:
                statuses = write_batch_pages([item], {})
            linker.assert_not_called()
            self.assertEqual(statuses, ["509: already written"])
            self.assertEqual(item["targets"]["pdf"].read_bytes(), b"already written")
            self.assertNotIn("route_record", item["render_context"])

    def _prepared(self, root: Path, page: int) -> dict:
        targets = _targets(root, page)
        targets["drafts"].parent.mkdir(parents=True, exist_ok=True)
        source = _BOOK["draft_dir"] / f"page_{page:04d}.json"
        targets["drafts"].write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        return {
            "page": page,
            "targets": targets,
            "package": SimpleNamespace(source_thai=self.texts[page]),
            "prompt": SimpleNamespace(),
            "render_context": {
                "pdf_path": _BOOK["pdf_path"],
                "extracted_pages_path": _BOOK["extracted_pages_path"],
                "classification": self.classes[page],
                "previous_thai": self.texts.get(page - 1),
                "next_thai": self.texts.get(page + 1),
            },
        }

    def _assert_page_509(self, item: dict, reply: str) -> None:
        record = item["render_context"]["route_record"]
        brahma = next(link for link in record.draft_links if link.english == "Brahmā")
        self.assertEqual(brahma.status, "linked")
        locator = next(link for link in record.draft_links if link.partner_id == brahma.source_id)
        self.assertEqual(locator.status, "preserved")
        self.assertIsNone(locator.english)
        self.assertIn("๒๘๓/๒๑๔", locator.source_text)
        self.assertIn("english: Brahmā", reply)
        self.assertIn("locator: ๒๘๓/๒๑๔", reply)
        self.assertNotIn("Bhāradvāja", reply)
        for name in ("พระภารทวาชะ", "พระภิยโยสะ"):
            shared = next(link for link in record.draft_links if link.source_text.strip() == name)
            self.assertEqual(shared.status, "ambiguous")
            self.assertIsNone(shared.english)
            self.assertTrue(any(flag.source_id == shared.source_id and flag.code == "ambiguous" for flag in record.draft_flags))
        text = _pdf_text(item["targets"]["pdf"])
        self.assertIn("Brahmā", text)
        self.assertIn("283/214-215", text)
        self.assertNotIn("Bhāradvāja", text)
        self.assertNotIn("Bhiyyosa", text)

    def _assert_page_555(self, item: dict, reply: str) -> None:
        record = item["render_context"]["route_record"]
        scents = next(link for link in record.draft_links if link.source_text.strip() == "กลิ่น ๒")
        self.assertEqual(scents.status, "linked")
        self.assertEqual(scents.english, "Scents 2")
        locator = next(link for link in record.draft_links if link.partner_id == scents.source_id)
        self.assertIn("๓๖๕/๒๙๑", locator.source_text)
        self.assertIsNone(locator.english)
        self.assertFalse(any(link.english == "Doctrinal Categories" for link in record.draft_links))
        self.assertTrue(any(link.status == "missing" and "หมวด" in link.source_text for link in record.draft_links))
        self.assertIn("english: Scents 2", reply)
        self.assertNotIn("Doctrinal Categories", reply)
        text = _pdf_text(item["targets"]["pdf"])
        self.assertIn("Scents 2", text)
        self.assertNotIn("Doctrinal Categories", text)

    def _assert_page_559(self, item: dict, reply: str) -> None:
        record = item["render_context"]["route_record"]
        name = next(link for link in record.draft_links if link.source_text.strip() == "๑. พระราชวรมุนี")
        self.assertEqual(name.status, "preserved")
        self.assertIsNone(name.english)
        role = next(link for link in record.draft_links if link.role == "role" and link.partner_id == name.source_id)
        self.assertEqual(role.english, "Chief Editor")
        degree = next(
            link
            for link in record.draft_links
            if "ป.ธ.๙" in link.source_text and link.partner_id == name.source_id
        )
        self.assertEqual(degree.status, "preserved")
        self.assertIsNone(degree.english)
        member = next(link for link in record.draft_links if link.source_text.strip().startswith("๑๒."))
        self.assertTrue(any(flag.source_id == member.source_id and flag.code == "ambiguous" for flag in record.draft_flags))
        self.assertFalse(any(link.partner_id == member.source_id and link.english for link in record.draft_links))
        self.assertIn("role english: Chief Editor", reply)
        self.assertIn("attribute: ป.ธ.๙,พธ.บ.,Ph.D.", reply)
        self.assertNotIn("english: 1. Phra Rājavaramunī", reply)
        text = _pdf_text(item["targets"]["pdf"])
        self.assertIn("Chief Editor", text)
        self.assertNotIn("1. Phra Rājavaramunī", text)

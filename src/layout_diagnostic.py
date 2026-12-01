"""Read-only report of how representative pages are classified and drawn.

The report uses the stored classification, the current classifier, the
relationship detector, the structure detector, and ``layout_blocks``.
It does not call a model, write a PDF, or modify a translation, a
glossary, or a saved draft.

"Without geometry" is the block list ``layout_blocks`` builds when no
``PageLayout`` is passed. Scripture still uses that call. An unconfirmed
page passes the measured layout into the same writer. An imprint
front-matter page and a volume-title page are drawn from that layout by
the front-matter renderer when the batch writes a PDF. "With geometry" supplies the text-layer
boxes to the same builder. A confirmed non-scripture page is drawn by
``render_classified_page`` when the batch writes a PDF. This report does
not call that renderer.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pymupdf

from classified_pdf import select_render_layout
from dtipitaka_search import PROJECT_ROOT
from page_aligner import load_extracted_pages
from page_classifier import (
    CANONICAL,
    MIN_CANONICAL_TOKEN_HITS,
    classify_extracted_pages,
    load_alignment_results,
)
from page_layout import build_page_layout
from page_relationships import analyze_page_relationships
from page_strategy import select_page_strategy
from page_structure import analyze_structure
from translation_package import TranslationPackage
from translation_pdf import PAGE_HEIGHT, PAGE_WIDTH, layout_blocks
from volume10_candidate import CANONICAL_HIT_MINIMUM


DIAGNOSTIC_DIR = PROJECT_ROOT / "diagnostics"

PROTECTED_PATHS = (
    PROJECT_ROOT / "data" / "input",
    PROJECT_ROOT / "data" / "bilara",
    PROJECT_ROOT / "data" / "output" / "english",
    PROJECT_ROOT / "data" / "output" / "volume10",
    PROJECT_ROOT / "data" / "output" / "v9_english",
    PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
    PROJECT_ROOT / "data" / "output" / "page_classification.json",
    PROJECT_ROOT / "data" / "output" / "page_alignment.json",
    PROJECT_ROOT / "data" / "output" / "experiments",
    PROJECT_ROOT / "data" / "output" / "gemini_tests",
    PROJECT_ROOT / "data" / "output" / "context_tests",
    PROJECT_ROOT / "data" / "output" / "request_json_files",
    PROJECT_ROOT / "data" / "output" / "translation_json_files",
    PROJECT_ROOT / "data" / "output" / "translation_text_files",
    PROJECT_ROOT / "data" / "output" / "translation_pdf_files",
    PROJECT_ROOT / "src",
)

_KIND_ORDER = (
    "page_number",
    "title",
    "numbered_title",
    "fragment",
    "heading",
    "paragraph",
    "marker",
    "item",
    "catalogue_row",
    "chart_title",
    "chart_prose",
    "chart_row",
    "contents_row",
    "contents_gloss",
    "index_row",
    "footnote",
)
# The batch block builder has a matching block for these renderers.
# A committee page has no such block: classified_pdf draws it separately.
_RENDERER_BLOCK = {
    "chart": "chart_row",
    "index": "index_row",
    "contents": "contents_row",
    "contents_unconfirmed": "contents_row",
    "abbreviations": "catalogue_row",
}


@dataclass(frozen=True)
class BookSpec:
    """Existing files for one book. The diagnostic only reads them."""

    book: int
    pdf_path: Path
    extracted_path: Path
    classification_path: Path
    alignment_path: Path
    draft_dir: Path
    pdf_dir: Path
    canonical_volume: int
    use_scripture_run: bool
    canonical_hit_minimum: int


@dataclass(frozen=True)
class Fixture:
    """One representative page. ``sample`` says why it is in the report."""

    book: int
    pdf_page: int
    sample: str


@dataclass(frozen=True)
class PageDiagnostic:
    """Classification and block kinds for one page. No English is stored."""

    book: int
    pdf_page: int
    sample: str
    stored_category: str | None
    stored_reason: str | None
    live_category: str | None
    live_reason: str | None
    relationship_pattern: str | None
    relationship_counts: dict[str, int]
    strategy: str | None
    strategy_confirmed: bool
    strategy_notes: tuple[str, ...]
    classified_renderer: str | None
    structure_status: str | None
    structure_kinds: dict[str, int]
    low_confidence_elements: int
    extracted_lines: int
    layout_lines: int
    extracted_matches_layout_source_order: bool
    reading_order_disagreements: int
    page_width: float | None
    page_height: float | None
    draft_present: bool
    draft_error: str | None
    thai_letters_in_draft: int
    blocks_without_geometry: dict[str, int]
    blocks_with_geometry: dict[str, int]
    thai_letters_without_geometry: int
    thai_letters_with_geometry: int
    geometry_changes_blocks: bool
    batch_misses_renderer_block: bool
    saved_pdf_pages: int | None
    problem: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "book": self.book,
            "pdf_page": self.pdf_page,
            "sample": self.sample,
            "stored_category": self.stored_category,
            "stored_reason": self.stored_reason,
            "live_category": self.live_category,
            "live_reason": self.live_reason,
            "relationship_pattern": self.relationship_pattern,
            "relationship_counts": dict(self.relationship_counts),
            "strategy": self.strategy,
            "strategy_confirmed": self.strategy_confirmed,
            "strategy_notes": list(self.strategy_notes),
            "classified_renderer": self.classified_renderer,
            "structure_status": self.structure_status,
            "structure_kinds": dict(self.structure_kinds),
            "low_confidence_elements": self.low_confidence_elements,
            "extracted_lines": self.extracted_lines,
            "layout_lines": self.layout_lines,
            "extracted_matches_layout_source_order": self.extracted_matches_layout_source_order,
            "reading_order_disagreements": self.reading_order_disagreements,
            "page_width": self.page_width,
            "page_height": self.page_height,
            "draft_present": self.draft_present,
            "draft_error": self.draft_error,
            "thai_letters_in_draft": self.thai_letters_in_draft,
            "blocks_without_geometry": dict(self.blocks_without_geometry),
            "blocks_with_geometry": dict(self.blocks_with_geometry),
            "thai_letters_without_geometry": self.thai_letters_without_geometry,
            "thai_letters_with_geometry": self.thai_letters_with_geometry,
            "geometry_changes_blocks": self.geometry_changes_blocks,
            "batch_misses_renderer_block": self.batch_misses_renderer_block,
            "saved_pdf_pages": self.saved_pdf_pages,
            "problem": self.problem,
        }


@dataclass(frozen=True)
class LayoutReport:
    """The diagnostic. Semantic accuracy stays false."""

    pages: tuple[PageDiagnostic, ...]
    book_counts: tuple[dict[str, Any], ...]
    model_called: bool = False
    certifies_semantic_accuracy: bool = False
    pdf_written: bool = False
    translations_modified: bool = False

    def __post_init__(self) -> None:
        if self.model_called:
            raise ValueError("The layout diagnostic does not call a model")
        if self.certifies_semantic_accuracy:
            raise ValueError("The layout diagnostic does not certify translation accuracy")
        if self.pdf_written:
            raise ValueError("The layout diagnostic does not write a PDF")
        if self.translations_modified:
            raise ValueError("The layout diagnostic does not modify a translation")

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_called": self.model_called,
            "certifies_semantic_accuracy": self.certifies_semantic_accuracy,
            "pdf_written": self.pdf_written,
            "translations_modified": self.translations_modified,
            "limitation": (
                "Block counts compare layout_blocks with and without text-layer boxes. "
                "They do not measure the confirmed non-scripture renderer, and they "
                "do not establish that the English means what the Thai means."
            ),
            "writer": {
                "scripture_passes_source_layout": False,
                "unconfirmed_passes_source_layout": True,
                "confirmed_nonscripture_uses_classified_renderer": True,
                "sheet_width": PAGE_WIDTH,
                "sheet_height": PAGE_HEIGHT,
            },
            "book_counts": [dict(item) for item in self.book_counts],
            "pages": [page.as_dict() for page in self.pages],
        }


def _volume_9() -> BookSpec:
    output = PROJECT_ROOT / "data" / "output"
    return BookSpec(
        book=9,
        pdf_path=PROJECT_ROOT / "data" / "input" / "9.พระสุตตันตปิฎก (สุตตันต. ๑).pdf",
        extracted_path=output / "extracted_pages.json",
        classification_path=output / "page_classification.json",
        alignment_path=output / "page_alignment.json",
        draft_dir=output / "v9_english" / "drafts",
        pdf_dir=output / "v9_english" / "pdf",
        canonical_volume=9,
        use_scripture_run=False,
        canonical_hit_minimum=MIN_CANONICAL_TOKEN_HITS,
    )


def _volume_10() -> BookSpec:
    output = PROJECT_ROOT / "data" / "output" / "volume10"
    return BookSpec(
        book=10,
        pdf_path=PROJECT_ROOT / "data" / "input" / "10.พระสุตตันตปิฎก (สุตตันต. ๒).pdf",
        extracted_path=output / "extracted_pages.json",
        classification_path=output / "page_classification.json",
        alignment_path=output / "page_alignment.json",
        draft_dir=output / "drafts",
        pdf_dir=output / "pdf",
        canonical_volume=10,
        use_scripture_run=True,
        canonical_hit_minimum=CANONICAL_HIT_MINIMUM,
    )


BOOKS = {9: _volume_9(), 10: _volume_10()}

# Representative pages. The sample name is the reason the page is included.
# It is not a classification rule.
FIXTURES: tuple[Fixture, ...] = (
    Fixture(9, 59, "abbreviation list"),
    Fixture(9, 65, "contents"),
    Fixture(9, 77, "scripture"),
    Fixture(9, 323, "index"),
    Fixture(9, 391, "committee list"),
    Fixture(10, 13, "chart"),
    Fixture(10, 14, "chart"),
    Fixture(10, 71, "abbreviation list"),
    Fixture(10, 75, "commentary abbreviations"),
    Fixture(10, 77, "contents"),
    Fixture(10, 78, "contents"),
    Fixture(10, 85, "scripture"),
    Fixture(10, 308, "scripture running header"),
    Fixture(10, 509, "index"),
    Fixture(10, 539, "index"),
    Fixture(10, 555, "counted index"),
    Fixture(10, 559, "committee list"),
    Fixture(10, 561, "committee list"),
)


def assert_report_destination(path: Path) -> None:
    """Refuse a report path that would overlap a translation or source file."""
    resolved = Path(path).resolve()
    for protected in PROTECTED_PATHS:
        pres = protected.resolve()
        if resolved == pres or pres in resolved.parents or resolved in pres.parents:
            raise ValueError(f"Refusing to write {path} because it overlaps {protected}")


def build_layout_report(fixtures: Sequence[Fixture] | None = None) -> LayoutReport:
    """Diagnose the fixture pages. Nothing is written."""
    chosen = tuple(fixtures) if fixtures is not None else FIXTURES
    grouped: dict[int, list[Fixture]] = {}
    for fixture in chosen:
        grouped.setdefault(fixture.book, []).append(fixture)
    pages: list[PageDiagnostic] = []
    book_counts: list[dict[str, Any]] = []
    for book in sorted(grouped):
        spec = BOOKS[book]
        extracted = load_extracted_pages(spec.extracted_path)
        extracted_by_page = {int(page["page"]): page.get("text") or "" for page in extracted}
        stored = _classification_by_page(spec.classification_path)
        alignments = load_alignment_results(spec.alignment_path)
        live_rows = classify_extracted_pages(
            extracted,
            alignments,
            canonical_volume=spec.canonical_volume,
            use_scripture_run=spec.use_scripture_run,
            canonical_hit_minimum=spec.canonical_hit_minimum,
        )
        live = {int(row["pdf_page"]): row for row in live_rows}
        book_counts.append(_book_counts(spec.book, stored, live))
        for fixture in grouped[book]:
            pages.append(
                _diagnose_page(
                    spec,
                    fixture,
                    extracted_by_page,
                    stored.get(fixture.pdf_page),
                    live.get(fixture.pdf_page),
                )
            )
    pages.sort(key=lambda item: (item.book, item.pdf_page))
    return LayoutReport(pages=tuple(pages), book_counts=tuple(book_counts))


def render_layout_report(report: LayoutReport) -> str:
    """Plain-text form of a report. Building the text does not write a file."""
    lines = [
        "LAYOUT DIAGNOSTIC",
        "",
        "This report reads the stored classification and runs the current",
        "classifier, relationship detector, structure detector, and PDF block",
        "builder in memory. It does not call a model, write a PDF, or modify",
        "a translation. A block count does not establish that the English",
        "means what the Thai means.",
        "",
        "The column 'without geometry' is layout_blocks without a PageLayout.",
        "Scripture still uses that call. An unconfirmed page passes the",
        "measured layout into the same writer. An imprint front-matter page",
        "and a volume-title page are drawn from that layout by the",
        "front-matter renderer when the batch writes a PDF. A sutta guide",
        "is drawn there before a preface. A preface is",
        "drawn there too. 'With geometry' is that builder with the",
        "text-layer boxes. A confirmed non-scripture page is drawn by",
        "render_classified_page when the batch writes a PDF. This report",
        "does not call that renderer.",
        f"The English sheet is {PAGE_WIDTH:.0f} by {PAGE_HEIGHT:.0f} points.",
        "The source page size below is the PDF page rectangle.",
        "",
        "STORED AND LIVE CATEGORY COUNTS",
    ]
    for book in report.book_counts:
        lines.append(f"Book {book['book']}: {book['pages']} stored pages")
        lines.append(f"  stored: {_format_counts(book['stored_counts'])}")
        if book["stored_counts"] == book["live_counts"]:
            lines.append("  live counts match the stored counts")
        else:
            lines.append(f"  live: {_format_counts(book['live_counts'])}")
    lines.extend(["", "DIFFERENCES", *_difference_lines(report), "", "PAGES", ""])
    for page in report.pages:
        lines.extend(_page_lines(page))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_layout_diagnostic(
    directory: Path | None = None,
    fixtures: Sequence[Fixture] | None = None,
) -> tuple[Path, Path]:
    """Write the text and JSON reports. Existing translations stay in place."""
    destination = Path(directory) if directory is not None else DIAGNOSTIC_DIR
    assert_report_destination(destination)
    text_path = destination / "layout_diagnostic.txt"
    json_path = destination / "layout_diagnostic.json"
    assert_report_destination(text_path)
    assert_report_destination(json_path)
    report = build_layout_report(fixtures)
    destination.mkdir(parents=True, exist_ok=True)
    text_path.write_text(render_layout_report(report), encoding="utf-8")
    json_path.write_text(
        json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return text_path, json_path


def _diagnose_page(
    spec: BookSpec,
    fixture: Fixture,
    extracted_by_page: Mapping[int, str],
    stored: Mapping[str, Any] | None,
    live: Mapping[str, Any] | None,
) -> PageDiagnostic:
    thai = extracted_by_page.get(fixture.pdf_page)
    if thai is None:
        return _failed(fixture, "The extracted page text is missing.")
    try:
        layout = build_page_layout(
            fixture.pdf_page,
            pdf_path=spec.pdf_path,
            extracted_pages_path=spec.extracted_path,
        )
        relationships = analyze_page_relationships(layout)
        stored_category = _text(stored, "category")
        stored_reason = _text(stored, "reason")
        live_category = _text(live, "category")
        live_reason = _text(live, "reason")
        category = stored_category or live_category
        classification = dict(stored) if stored is not None else None
        if category == CANONICAL:
            strategy, confirmed, notes = "canonical scripture", True, ()
        else:
            selection = select_page_strategy(
                fixture.pdf_page,
                thai,
                None,
                classification,
                relationships,
                previous_thai=extracted_by_page.get(fixture.pdf_page - 1),
                next_thai=extracted_by_page.get(fixture.pdf_page + 1),
                use_context_neighbors=False,
            )
            if isinstance(selection, TranslationPackage):
                strategy, confirmed, notes = "canonical scripture", True, ()
            else:
                strategy = selection.strategy
                confirmed = selection.confirmed
                notes = tuple(selection.notes)
        renderer = select_render_layout(
            category=category,
            strategy=strategy,
            confirmed=confirmed,
            reason=stored_reason,
        )
        structure = analyze_structure(
            thai,
            extracted_by_page.get(fixture.pdf_page - 1),
            extracted_by_page.get(fixture.pdf_page + 1),
            pdf_page=fixture.pdf_page,
        )
        structure_kinds = _count(element.kind for element in structure.elements)
        low_confidence = sum(1 for element in structure.elements if element.confidence == "low")
        extracted_lines = _nonempty_lines(thai)
        layout_lines = [line.text.strip() for line in layout.lines_in_source_order() if line.text.strip()]
        draft_text, draft_error = _draft(spec.draft_dir / f"page_{fixture.pdf_page:04d}.json")
        without: dict[str, int] = {}
        with_geometry: dict[str, int] = {}
        thai_without = 0
        thai_with = 0
        if draft_text is not None and draft_text.strip():
            plain = layout_blocks(draft_text, thai)
            placed = layout_blocks(draft_text, thai, layout)
            without = _count(block.kind for block in plain)
            with_geometry = _count(block.kind for block in placed)
            thai_without = _thai_letters("\n".join(block.text for block in plain))
            thai_with = _thai_letters("\n".join(block.text for block in placed))
        misses = _batch_misses_renderer(renderer, without, bool(draft_text and draft_text.strip()))
        return PageDiagnostic(
            book=fixture.book,
            pdf_page=fixture.pdf_page,
            sample=fixture.sample,
            stored_category=stored_category,
            stored_reason=stored_reason,
            live_category=live_category,
            live_reason=live_reason,
            relationship_pattern=relationships.pattern,
            relationship_counts=_count(item.relationship_type for item in relationships.relationships),
            strategy=strategy,
            strategy_confirmed=confirmed,
            strategy_notes=notes,
            classified_renderer=renderer,
            structure_status=structure.detection_status,
            structure_kinds=structure_kinds,
            low_confidence_elements=low_confidence,
            extracted_lines=len(extracted_lines),
            layout_lines=len(layout_lines),
            extracted_matches_layout_source_order=extracted_lines == layout_lines,
            reading_order_disagreements=len(layout.reading_order_disagreements),
            page_width=layout.page_width,
            page_height=layout.page_height,
            draft_present=draft_text is not None,
            draft_error=draft_error,
            thai_letters_in_draft=_thai_letters(draft_text or ""),
            blocks_without_geometry=without,
            blocks_with_geometry=with_geometry,
            thai_letters_without_geometry=thai_without,
            thai_letters_with_geometry=thai_with,
            geometry_changes_blocks=without != with_geometry,
            batch_misses_renderer_block=misses,
            saved_pdf_pages=_pdf_page_count(spec.pdf_dir / f"page_{fixture.pdf_page:04d}.pdf"),
        )
    except Exception as exc:
        return _failed(fixture, f"{type(exc).__name__}: {exc}")


def _failed(fixture: Fixture, problem: str) -> PageDiagnostic:
    return PageDiagnostic(
        book=fixture.book,
        pdf_page=fixture.pdf_page,
        sample=fixture.sample,
        stored_category=None,
        stored_reason=None,
        live_category=None,
        live_reason=None,
        relationship_pattern=None,
        relationship_counts={},
        strategy=None,
        strategy_confirmed=False,
        strategy_notes=(),
        classified_renderer=None,
        structure_status=None,
        structure_kinds={},
        low_confidence_elements=0,
        extracted_lines=0,
        layout_lines=0,
        extracted_matches_layout_source_order=False,
        reading_order_disagreements=0,
        page_width=None,
        page_height=None,
        draft_present=False,
        draft_error=None,
        thai_letters_in_draft=0,
        blocks_without_geometry={},
        blocks_with_geometry={},
        thai_letters_without_geometry=0,
        thai_letters_with_geometry=0,
        geometry_changes_blocks=False,
        batch_misses_renderer_block=False,
        saved_pdf_pages=None,
        problem=problem,
    )


def _book_counts(
    book: int,
    stored: Mapping[int, Mapping[str, Any]],
    live: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "book": book,
        "pages": len(stored),
        "stored_counts": _count(_text(item, "category") or "" for item in stored.values()),
        "live_counts": _count(_text(item, "category") or "" for item in live.values()),
    }


def _classification_by_page(path: Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload["results"]
    if not isinstance(results, list):
        raise ValueError(f"Expected classification results in {path}")
    return {int(item["pdf_page"]): item for item in results}


def _draft(path: Path) -> tuple[str | None, str | None]:
    if not path.is_file():
        return None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    text = payload.get("text")
    error = payload.get("error")
    return (text if isinstance(text, str) else None, error if isinstance(error, str) else None)


def _pdf_page_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    document = pymupdf.open(path)
    try:
        return document.page_count
    finally:
        document.close()


def _page_lines(page: PageDiagnostic) -> list[str]:
    lines = [f"Book {page.book} page {page.pdf_page}  sample: {page.sample}"]
    if page.problem:
        lines.append(f"  problem: {page.problem}")
        return lines
    lines.append(f"  stored category: {page.stored_category}")
    lines.append(f"  stored reason: {page.stored_reason}")
    if page.live_category == page.stored_category and page.live_reason == page.stored_reason:
        lines.append("  live classification matches the stored record")
    else:
        lines.append(f"  live category: {page.live_category}")
        lines.append(f"  live reason: {page.live_reason}")
    lines.append(
        f"  relationship: {page.relationship_pattern}  {_format_counts(page.relationship_counts)}"
    )
    confirmed = "confirmed" if page.strategy_confirmed else "unconfirmed"
    lines.append(f"  strategy: {page.strategy} ({confirmed})")
    for note in page.strategy_notes:
        lines.append(f"  strategy note: {note}")
    lines.append(f"  classified renderer: {page.classified_renderer}")
    lines.append(
        f"  structure: {page.structure_status}  {_format_counts(page.structure_kinds)}"
    )
    if page.low_confidence_elements:
        lines.append(f"  low-confidence elements: {page.low_confidence_elements}")
    lines.append(
        f"  source page: {page.page_width} by {page.page_height} points; "
        f"extracted lines {page.extracted_lines}; layout lines {page.layout_lines}"
    )
    if page.extracted_matches_layout_source_order:
        lines.append("  extracted lines match the text-layer source order")
    else:
        lines.append("  extracted lines differ from the text-layer source order")
    lines.append(f"  reading-order disagreements with the extract: {page.reading_order_disagreements}")
    if page.draft_present:
        draft = "saved draft present"
        if page.draft_error:
            draft += f"; draft error: {page.draft_error}"
        lines.append(f"  {draft}")
        lines.append(f"  Thai letters in the draft: {page.thai_letters_in_draft}")
        lines.append(f"  blocks without geometry: {_format_counts(page.blocks_without_geometry)}")
        lines.append(f"  blocks with geometry: {_format_counts(page.blocks_with_geometry)}")
        lines.append(
            "  geometry changes the blocks"
            if page.geometry_changes_blocks
            else "  geometry leaves the blocks unchanged"
        )
        if page.batch_misses_renderer_block:
            lines.append("  layout_blocks without geometry omits the classified renderer's block")
        lines.append(
            f"  Thai letters after block building: "
            f"without geometry {page.thai_letters_without_geometry}, "
            f"with geometry {page.thai_letters_with_geometry}"
        )
    else:
        lines.append("  saved draft: absent")
    if page.saved_pdf_pages is None:
        lines.append("  saved English PDF: absent")
    else:
        lines.append(f"  saved English PDF pages: {page.saved_pdf_pages}")
    return lines


def _difference_lines(report: LayoutReport) -> list[str]:
    category = [
        f"book {page.book} page {page.pdf_page}"
        for page in report.pages
        if page.problem is None and page.stored_category != page.live_category
    ]
    geometry = [
        f"book {page.book} page {page.pdf_page} ({page.sample})"
        for page in report.pages
        if page.geometry_changes_blocks
    ]
    missing = [
        f"book {page.book} page {page.pdf_page}: {page.classified_renderer}"
        for page in report.pages
        if page.batch_misses_renderer_block
    ]
    thai = [
        f"book {page.book} page {page.pdf_page}: {page.thai_letters_in_draft} letters"
        for page in report.pages
        if page.thai_letters_in_draft
    ]
    problems = [f"book {page.book} page {page.pdf_page}: {page.problem}" for page in report.pages if page.problem]
    lines = [
        "Live category differs from the stored category: " + (", ".join(category) or "none"),
        "Geometry changes the blocks: " + (", ".join(geometry) or "none"),
        "layout_blocks without geometry omits the classified renderer block: "
        + (", ".join(missing) or "none"),
        "Drafts that still contain Thai letters: " + (", ".join(thai) or "none"),
        "Pages that could not be read: " + (", ".join(problems) or "none"),
    ]
    return lines


def _batch_misses_renderer(
    renderer: str | None,
    blocks: Mapping[str, int],
    draft_present: bool,
) -> bool:
    """True when layout_blocks without geometry lacks that renderer's block."""
    if not draft_present or renderer is None:
        return False
    if renderer == "committee":
        return True
    expected = _RENDERER_BLOCK.get(renderer)
    if expected is None:
        return False
    return blocks.get(expected, 0) == 0


def _format_counts(counts: Mapping[str, int]) -> str:
    if not counts:
        return "none"
    names = sorted(counts, key=lambda name: (_KIND_ORDER.index(name) if name in _KIND_ORDER else 100, name))
    return ", ".join(f"{name} {counts[name]}" for name in names)


def _count(values: Any) -> dict[str, int]:
    return dict(sorted(Counter(value for value in values if value).items()))


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _text(record: Mapping[str, Any] | None, key: str) -> str | None:
    if record is None:
        return None
    value = record.get(key)
    return value if isinstance(value, str) else None


def _thai_letters(text: str) -> int:
    return sum(1 for char in text if "\u0e00" <= char <= "\u0e7f")


if __name__ == "__main__":
    text_path, json_path = write_layout_diagnostic()
    print(f"Report: {text_path}")
    print(f"JSON: {json_path}")

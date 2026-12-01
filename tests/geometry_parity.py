"""Shadow comparison of the shared page geometry against the guide detector.

This module is test support. Nothing in ``src`` imports it, and it never
writes a PDF, a draft or any generated output. It reads the Volume 9 and
Volume 10 PDFs, their saved extractions and their saved classifications.

What it records for each PDF page 1..120 of each book (PDF page numbers
start at 1 and are not the printed folios):

* the stored category and the strategy the router selects;
* which writer the router would choose, using the same detector chain as
  ``page_pdf_route.write_routed_page`` and the same private detector
  predicates, without drawing anything;
* for a page the guide detector accepts, a summary of every row it returns:
  kind, flag, edge offsets, character count and an 8-character SHA-256
  prefix of the text. The summary holds no Thai source text. A SHA-256 of
  the full row tuples is kept too.

``old_guide_measurements`` repeats the private measurements that
``classified_pdf.guide_flow_rows`` makes (body margin, indent, right edge)
so the shared record can be checked against them. It copies that logic and
does not change it.

How the baseline file is made and kept:

* ``tests/fixtures/guide_baseline.json`` was generated from the committed
  guide detector before the geometry record was changed.
* Regenerate it only on purpose, after a reviewed change to guide rows or
  routing: ``PYTHONPATH=src .venv/bin/python tests/geometry_parity.py --write``.
  Then read ``git diff tests/fixtures/guide_baseline.json`` and say in the
  commit message why each changed page changed.
* ``--check`` prints every difference between the current code and the
  baseline, row by row, and exits with status 1 when there is one.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from classified_pdf import _guide_folio, _near_x, _x_clusters, guide_flow_rows  # noqa: E402
from layout_diagnostic import BOOKS, _classification_by_page  # noqa: E402
from page_classifier import CANONICAL  # noqa: E402
from page_layout import PageLayout, build_page_layout  # noqa: E402
from page_pdf_route import (  # noqa: E402
    _guide_front_matter,
    _imprint_front_matter,
    _preface_front_matter,
    _volume_title_front_matter,
)
from page_relationships import ABBREVIATIONS, COMMITTEE, CONTENTS, INDEX, analyze_page_relationships  # noqa: E402
from page_strategy import select_page_strategy  # noqa: E402
from translation_package import TranslationPackage  # noqa: E402


BASELINE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "guide_baseline.json"
PAGES = range(1, 121)
BOOK_NUMBERS = (9, 10)
_CONFIRMED = frozenset({CONTENTS, ABBREVIATIONS, INDEX, COMMITTEE})


def layout_for(book: int, page: int) -> PageLayout:
    spec = BOOKS[book]
    return build_page_layout(page, pdf_path=spec.pdf_path, extracted_pages_path=spec.extracted_path)


def guide_rows(book: int, page: int):
    return guide_flow_rows(layout_for(book, page))


def row_hash(rows) -> str:
    """SHA-256 of the full row tuples. The text itself is not stored."""
    payload = json.dumps(
        [[row.kind, row.left, row.right, row.flag, list(row.cells), [round(e, 3) for e in row.edges]] for row in rows],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def row_summary(rows) -> list[dict[str, Any]]:
    return [
        {
            "kind": row.kind,
            "flag": row.flag,
            "edges": [round(edge, 1) for edge in row.edges],
            "chars": len(row.left),
            "text8": hashlib.sha256(row.left.encode("utf-8")).hexdigest()[:8],
        }
        for row in rows
    ]


def route_decision(book: int, page: int, layout: PageLayout, classification, source_thai: str) -> dict[str, Any]:
    """Which writer ``write_routed_page`` would pick. Nothing is drawn."""
    category = None if classification is None else classification.get("category")
    if category == CANONICAL:
        return {"category": category, "strategy": "scripture", "confirmed": None, "writer": "scripture"}
    relationships = analyze_page_relationships(layout)
    selection = select_page_strategy(
        page, source_thai, None, classification, relationships, use_context_neighbors=False
    )
    if isinstance(selection, TranslationPackage):
        return {"category": category, "strategy": "scripture", "confirmed": None, "writer": "scripture"}
    if selection.confirmed and selection.strategy in _CONFIRMED:
        writer = "confirmed"
    elif _imprint_front_matter(selection, layout):
        writer = "imprint"
    elif _volume_title_front_matter(selection, layout):
        writer = "volume_title"
    elif _guide_front_matter(selection, layout):
        writer = "guide"
    elif _preface_front_matter(selection, layout):
        writer = "preface"
    else:
        writer = "current"
    return {
        "category": category,
        "strategy": selection.strategy,
        "confirmed": bool(selection.confirmed),
        "writer": writer,
    }


def old_guide_measurements(layout: PageLayout) -> dict[str, Any] | None:
    """The guide detector's own margin, indent and right edge, copied as written.

    It returns ``None`` on a page where the detector stops before it
    measures. The copy mirrors ``guide_flow_rows`` up to the measurement of
    ``source_width``. A change there needs the same change here.
    """
    lines = [line for line in layout.lines if line.text.strip()]
    rows: dict[int, list] = {}
    for line in lines:
        rows.setdefault(line.row_index, []).append(line)
    singles = [
        group[0]
        for group in rows.values()
        if len(group) == 1 and not _guide_folio(group[0], layout.page_width)
    ]
    clusters = _x_clusters([line.bbox[0] for line in singles])
    body = next((cluster for cluster in clusters if cluster[0] < 100 and cluster[1] >= 1), None)
    if body is None:
        return None
    indent = next(
        (cluster for cluster in clusters if body[0] + 16 <= cluster[0] <= body[0] + 70 and cluster[1] >= 2),
        None,
    )
    if indent is None:
        return None
    return {
        "body_left": body[0],
        "indent": indent[0],
        "right_edge": max(line.bbox[2] for line in singles),
        "singles": singles,
    }


def old_body_predicate(line, measured: dict[str, Any]) -> bool:
    """The guide's "starts at the body margin" test: 14 points around its own body."""
    return _near_x(line.bbox[0], measured["body_left"])


def old_reach_predicate(line, measured: dict[str, Any]) -> bool:
    """The guide's "reaches the right edge" test: within 25 points of its own edge."""
    return line.bbox[2] >= measured["right_edge"] - 25


def current_snapshot() -> dict[str, Any]:
    pages: dict[str, Any] = {}
    for book in BOOK_NUMBERS:
        spec = BOOKS[book]
        classifications = _classification_by_page(spec.classification_path)
        extracted = {
            int(item["page"]): item["text"]
            for item in json.loads(spec.extracted_path.read_text(encoding="utf-8"))
        }
        for page in PAGES:
            layout = layout_for(book, page)
            entry: dict[str, Any] = route_decision(book, page, layout, classifications.get(page), extracted.get(page, ""))
            rows = guide_flow_rows(layout)
            entry["guide"] = None if rows is None else {"sha256": row_hash(rows), "rows": row_summary(rows)}
            pages[f"{book}:{page}"] = entry
    return pages


def build_baseline() -> dict[str, Any]:
    return {
        "_about": (
            "Per-page routing decision and guide_flow_rows summary for PDF pages 1-120 of "
            "Volumes 9 and 10. Generated by tests/geometry_parity.py --write from the guide "
            "detector as committed before the geometry record was changed. A row holds its "
            "kind, flag, edge offsets, character count and an 8-character SHA-256 prefix of "
            "its text. No Thai source text is stored. Regenerate only on purpose and review "
            "the diff."
        ),
        "pages": current_snapshot(),
    }


def compare_to_baseline(snapshot: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Every difference, as a readable line. An empty list means identical."""
    problems: list[str] = []
    expected = baseline["pages"]
    for key in sorted(set(expected) | set(snapshot), key=lambda value: tuple(int(part) for part in value.split(":"))):
        book, page = key.split(":")
        label = f"Volume {book} PDF page {page}"
        if key not in snapshot or key not in expected:
            problems.append(f"{label}: present on only one side")
            continue
        old, new = expected[key], snapshot[key]
        for field in ("category", "strategy", "confirmed", "writer"):
            if old[field] != new[field]:
                problems.append(f"{label}: routing {field} {old[field]!r} -> {new[field]!r}")
        if (old["guide"] is None) != (new["guide"] is None):
            problems.append(f"{label}: guide rows {'absent' if new['guide'] is None else 'present'} (was {'absent' if old['guide'] is None else 'present'})")
            continue
        if old["guide"] is None:
            continue
        if old["guide"]["sha256"] == new["guide"]["sha256"]:
            continue
        old_rows, new_rows = old["guide"]["rows"], new["guide"]["rows"]
        if len(old_rows) != len(new_rows):
            problems.append(f"{label}: {len(old_rows)} rows -> {len(new_rows)} rows")
        for index, (before, after) in enumerate(zip(old_rows, new_rows)):
            if before != after:
                problems.append(f"{label}: row {index} {before} -> {after}")
        if len(old_rows) == len(new_rows) and old_rows == new_rows:
            problems.append(f"{label}: row hash changed but summaries match (text or cells differ)")
    return problems


def main(argv: list[str]) -> int:
    if "--write" in argv:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(json.dumps(build_baseline(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {BASELINE_PATH}")
        return 0
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    problems = compare_to_baseline(current_snapshot(), baseline)
    print("\n".join(problems) if problems else "identical to the baseline")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

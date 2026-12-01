"""Inspectable translation inputs for selected Volume 9 items.

This module does not translate. It packages text the pipeline already
has, so a later LLM stage can be checked before it is designed.

Bilara ranges come from the registered sya-9 mapper. Thai text is the
MCU span from {N} to the next brace, the same {N} that already
corresponds to pali_siam item N. PDF pages are the canonical pages
already aligned to those MCU pages.

English in the package is the existing Bilara English reference, copied
by segment id. An empty reference stays empty. No generated translation
is stored.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from bilara_mapper import BilaraIndex, LocalItem, load_bilara_index, load_local_items, map_pali_item
from bilara_volumes import VOLUME_9
from dtipitaka_search import PROJECT_ROOT, normalize_thai_text
from pali_search import BRACE_RE, thai_numeral_to_int
from thai_pali_aligner import canonical_classification_pages, load_thai_volume_pages


SELECTED_VOLUME9_ITEMS: tuple[int, ...] = (1, 2, 8, 90, 159, 292, 385)
ENGLISH_REFERENCE_NOTE = (
    "existing Bilara English (en/sujato), copied by segment id; "
    "not an LLM translation"
)
DEFAULT_JSON_PATH = PROJECT_ROOT / "data" / "output" / "volume9_translation_inputs.json"
DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "data" / "output" / "volume9_translation_inputs_report.txt"
)

_PAGE_MARK_RE = re.compile(r"<<<PAGE (\d+)>>>")


def _clean_span(raw: str) -> str:
    return normalize_thai_text(_PAGE_MARK_RE.sub(" ", raw))


def load_thai_source_items(
    volume: int | None = None,
    *,
    db_path: Path | str | None = None,
) -> dict[int, dict[str, Any]]:
    """Read Thai MCU {N} spans for one volume.

    Item N runs from its brace to the next brace. A repeated {N} stays
    in the same item. Pages are the MCU pages that span occupies,
    including a following page when the item continues before the next
    brace.
    """
    thai_volume = VOLUME_9.local_pali.volume if volume is None else volume
    pages = load_thai_volume_pages(thai_volume, db_path=db_path)
    pieces: list[str] = []
    for page in sorted(pages):
        pieces.append(f"\n<<<PAGE {page}>>>\n")
        pieces.append(pages[page]["content"] or "")
    combined = "".join(pieces)

    marks: list[tuple[int, int, int, int]] = []
    for match in BRACE_RE.finditer(combined):
        page_marks = list(_PAGE_MARK_RE.finditer(combined[: match.start()]))
        if not page_marks:
            continue
        item_number = thai_numeral_to_int(match.group(1))
        page = int(page_marks[-1].group(1))
        marks.append((item_number, page, match.start(), match.end()))

    grouped: dict[int, list[str]] = defaultdict(list)
    page_sets: dict[int, set[int]] = defaultdict(set)
    for index, (item_number, page, _start, marker_end) in enumerate(marks):
        span_end = marks[index + 1][2] if index + 1 < len(marks) else len(combined)
        raw = combined[marker_end:span_end]
        grouped[item_number].append(_clean_span(raw))
        page_sets[item_number].update(int(found) for found in _PAGE_MARK_RE.findall(raw))
        page_sets[item_number].add(page)

    items: dict[int, dict[str, Any]] = {}
    for item_number in sorted(grouped):
        text = normalize_thai_text(" ".join(part for part in grouped[item_number] if part))
        items[item_number] = {
            "volume": thai_volume,
            "item": item_number,
            "thai_mcu_pages": sorted(page_sets[item_number]),
            "thai": text,
        }
    return items


def load_pdf_pages_by_mcu_page(
    volume: int | None = None,
) -> dict[int, list[int]]:
    """Canonical PDF pages already aligned to each Thai MCU page."""
    thai_volume = VOLUME_9.local_pali.volume if volume is None else volume
    found: dict[int, set[int]] = defaultdict(set)
    for page in canonical_classification_pages():
        match = page.get("mcu_match") or {}
        if match.get("volume") != thai_volume or match.get("page") is None:
            continue
        found[int(match["page"])].add(int(page["pdf_page"]))
    return {page: sorted(pdf_pages) for page, pdf_pages in sorted(found.items())}


def segments_from_mapping(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    """Copy one mapper result into ordered segment records.

    English is taken from the same segment id. A blank reference is
    stored as null and is not replaced or translated.
    """
    segment_ids = list(mapping["bilara_segment_ids"])
    pali_by_id = mapping["pali_by_segment"]
    english_by_id = mapping["english_by_segment"]
    segments: list[dict[str, Any]] = []
    for segment_id in segment_ids:
        raw_english = english_by_id[segment_id]
        english_text = "" if raw_english is None else str(raw_english)
        has_english = bool(english_text.strip())
        segments.append(
            {
                "id": segment_id,
                "pali": pali_by_id[segment_id],
                "english": english_text if has_english else None,
                "has_english": has_english,
            }
        )
    return segments


def build_translation_item(
    mapping: dict[str, Any],
    thai_item: dict[str, Any],
    pdf_by_mcu_page: dict[int, list[int]],
) -> dict[str, Any]:
    """Join one mapped local item with its Thai source and Bilara segments."""
    if mapping["item"] != thai_item["item"]:
        raise ValueError(
            f"Thai MCU item {thai_item['item']} does not match "
            f"local Pāli item {mapping['item']}"
        )
    segments = segments_from_mapping(mapping)
    if not segments:
        raise ValueError(f"Volume 9 item {mapping['item']} has an empty Bilara range")
    segment_ids = [segment["id"] for segment in segments]
    thai_pages = list(thai_item["thai_mcu_pages"])
    pdf_pages: list[int] = []
    seen_pdf: set[int] = set()
    for thai_page in thai_pages:
        for pdf_page in pdf_by_mcu_page.get(thai_page, []):
            if pdf_page in seen_pdf:
                continue
            seen_pdf.add(pdf_page)
            pdf_pages.append(pdf_page)
    with_english = sum(1 for segment in segments if segment["has_english"])
    return {
        "item": mapping["item"],
        "future_llm_translation": None,
        "source": {
            "volume": thai_item["volume"],
            "pdf_pages": pdf_pages,
            "thai_mcu_pages": thai_pages,
            "thai": thai_item["thai"],
        },
        "local_pali": {
            "volume": mapping["volume"],
            "pages": list(mapping["local_pages"]),
            "text": mapping["local_text"],
        },
        "bilara": {
            "first_id": segment_ids[0],
            "last_id": segment_ids[-1],
            "segment_ids": segment_ids,
            "segments_with_english": with_english,
            "segments_without_english": len(segments) - with_english,
            "segments": segments,
        },
    }


def build_volume9_translation_inputs(
    item_numbers: Iterable[int] = SELECTED_VOLUME9_ITEMS,
    *,
    items: dict[int, LocalItem] | None = None,
    index: BilaraIndex | None = None,
    thai_items: dict[int, dict[str, Any]] | None = None,
    pdf_by_mcu_page: dict[int, list[int]] | None = None,
) -> dict[str, Any]:
    """Build the inspection package for the given local item numbers.

    Each Bilara range is the range ``map_pali_item`` returns. This
    function does not choose a different range.
    """
    selected = tuple(item_numbers)
    if not selected:
        raise ValueError("At least one Volume 9 item is required")
    local_items = items if items is not None else load_local_items(VOLUME_9)
    bilara = index if index is not None else load_bilara_index(VOLUME_9)
    thai = thai_items if thai_items is not None else load_thai_source_items()
    pdf_pages = (
        pdf_by_mcu_page if pdf_by_mcu_page is not None else load_pdf_pages_by_mcu_page()
    )
    built: list[dict[str, Any]] = []
    for item_number in selected:
        if item_number not in thai:
            raise KeyError(f"Thai MCU volume 9 has no {{N}} item {item_number}")
        mapping = map_pali_item(
            VOLUME_9,
            item_number,
            items=local_items,
            index=bilara,
        )
        built.append(build_translation_item(mapping, thai[item_number], pdf_pages))
    return {
        "volume": VOLUME_9.local_pali.volume,
        "identifier": VOLUME_9.identifier,
        "selected_items": list(selected),
        "english_reference": ENGLISH_REFERENCE_NOTE,
        "llm_translation": None,
        "items": built,
    }


def _format_pages(pages: list[int]) -> str:
    if not pages:
        return "-"
    if len(pages) == 1:
        return str(pages[0])
    if pages == list(range(pages[0], pages[-1] + 1)):
        return f"{pages[0]}-{pages[-1]}"
    return ", ".join(str(page) for page in pages)


def _page_label(pages: list[int]) -> str:
    if len(pages) == 1:
        return f"page {_format_pages(pages)}"
    return f"pages {_format_pages(pages)}"


def render_volume9_translation_inputs_report(payload: dict[str, Any]) -> str:
    """Plain-text view of the package. English is the Bilara reference."""
    lines = [
        "=" * 50,
        "VOLUME 9 TRANSLATION INPUT PACKAGE",
        "=" * 50,
        "",
        "Selected local items: " + ", ".join(str(item) for item in payload["selected_items"]),
        "",
        "Existing English reference:",
        f"  {payload['english_reference']}",
        "  A segment with Pāli and no English is kept and shown as <EMPTY>.",
        "",
        "Future LLM translation:",
        "  none",
        "",
        "Local pali_siam item numbers are not Bilara segment numbers.",
        "",
    ]
    for item in payload["items"]:
        source = item["source"]
        local_pali = item["local_pali"]
        bilara = item["bilara"]
        lines.extend(
            [
                "=" * 50,
                f"ITEM {item['item']}",
                "=" * 50,
                "",
                "Thai MCU:",
                f"Volume {source['volume']}, {_page_label(source['thai_mcu_pages'])}",
                "",
                "PDF pages:",
                _format_pages(source["pdf_pages"]) if source["pdf_pages"] else "unavailable",
                "",
                "Thai:",
                source["thai"],
                "",
                "Local Pāli:",
                (
                    f"Volume {local_pali['volume']}, "
                    f"{_page_label(local_pali['pages'])}"
                ),
                local_pali["text"],
                "",
                "Bilara range:",
                f"{bilara['first_id']} → {bilara['last_id']}",
                (
                    f"Segments: {len(bilara['segments'])}. "
                    f"With existing English: {bilara['segments_with_english']}. "
                    f"Without English: {bilara['segments_without_english']}."
                ),
                "Future LLM translation: none",
                "",
                "Bilara segments:",
                "",
            ]
        )
        for segment in bilara["segments"]:
            english = segment["english"] if segment["has_english"] else "<EMPTY>"
            lines.extend(
                [
                    f"[{segment['id']}]",
                    "Pāli:",
                    segment["pali"],
                    "",
                    "English:",
                    english,
                    "",
                ]
            )
    lines.extend(["=" * 50, "End of report.", ""])
    return "\n".join(lines)


def write_volume9_translation_inputs(
    payload: dict[str, Any] | None = None,
    *,
    json_path: Path | None = None,
    report_path: Path | None = None,
) -> tuple[Path, Path]:
    payload = payload if payload is not None else build_volume9_translation_inputs()
    json_path = json_path or DEFAULT_JSON_PATH
    report_path = report_path or DEFAULT_REPORT_PATH
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path.write_text(
        render_volume9_translation_inputs_report(payload),
        encoding="utf-8",
    )
    return json_path, report_path


def main() -> int:
    payload = build_volume9_translation_inputs()
    json_path, report_path = write_volume9_translation_inputs(payload)
    print(f"Selected items: {len(payload['items'])}")
    for item in payload["items"]:
        bilara = item["bilara"]
        print(
            f"item {item['item']}: {bilara['first_id']} → {bilara['last_id']} "
            f"({len(bilara['segments'])} segments, "
            f"{bilara['segments_with_english']} with English, "
            f"{bilara['segments_without_english']} without English)"
        )
    print("LLM translation: none")
    print(f"JSON: {json_path}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

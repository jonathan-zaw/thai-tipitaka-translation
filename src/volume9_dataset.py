"""Build the Volume 9 local-item dataset from the existing Bilara mapper.

The matcher is used as it stands. An item that raises is stored as
unmapped, with an empty Bilara range. This module does not choose a
substitute segment for that item.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from bilara_mapper import (
    AmbiguousMapping,
    BilaraIndex,
    LocalItem,
    _common_prefix_len,
    _page_window_indices,
    _strip_trailing_next_sutta_title,
    is_heading_id,
    is_pe_only,
    load_bilara_index,
    load_local_items,
    map_pali_item,
)
from bilara_volumes import VOLUME_9
from dtipitaka_search import PROJECT_ROOT
from pali_romanizer import normalize_thai_pali


VOLUME_ID = "sya-9"
EXPECTED_ITEM_COUNT = 385
DEFAULT_JSON_PATH = PROJECT_ROOT / "data" / "output" / "volume9_bilara_mapping.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "output" / "volume9_bilara_mapping_report.txt"


def record_from_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    """Copy one successful mapper result into the dataset record."""
    segment_ids = list(mapping["bilara_segment_ids"])
    pali = {segment_id: mapping["pali_by_segment"][segment_id] for segment_id in segment_ids}
    english = {
        segment_id: mapping["english_by_segment"][segment_id] for segment_id in segment_ids
    }
    special = mapping["special_cases"]
    heading_ids = list(special["headings"])
    pe_ids = list(special["pe_segments"])
    colophon_ids = list(special["colophon_segments"])
    uddana_ids = list(special["uddana_segments"])
    empty_english_ids = list(
        mapping.get("empty_english_segment_ids", mapping["empty_english_segments"])
    )
    return {
        "volume": mapping["volume"],
        "item": mapping["item"],
        "status": "mapped",
        "local_pages": list(mapping["local_pages"]),
        "local_pali_text": mapping["local_text"],
        "sutta_uid": mapping["sutta_uid"],
        "bilara_ids": segment_ids,
        "bilara_pali_text": pali,
        "english_reference": english,
        "empty_english_ids": empty_english_ids,
        "empty_english_segment_ids": empty_english_ids,
        "has_empty_english": bool(empty_english_ids),
        "heading_ids": heading_ids,
        "pe_ids": pe_ids,
        "colophon_ids": colophon_ids,
        "uddana_ids": uddana_ids,
        "flags": {
            "heading": bool(heading_ids),
            "pe": bool(pe_ids),
            "colophon": bool(colophon_ids),
            "uddana": bool(uddana_ids),
            "empty_english": bool(empty_english_ids),
            "has_empty_english": bool(empty_english_ids),
            "unmapped": False,
        },
        "error": None,
        "failure": None,
    }


def _failure_diagnostic(local_item: LocalItem, index: BilaraIndex) -> dict[str, Any]:
    """Explain why the start finder rejected the item.

    The nearest prefix is inside the printed-page window the matcher
    already searched. It is not a selected Bilara range.
    """
    local_norm = _strip_trailing_next_sutta_title(normalize_thai_pali(local_item.text))
    window = _page_window_indices(index, local_item.pages)
    best_length = -1
    best_id: str | None = None
    best_opening = ""
    considered = 0
    for position in window:
        segment = index.segments[position]
        if (
            not segment.normalized
            or is_heading_id(segment.segment_id)
            or is_pe_only(segment.pali, segment.normalized)
        ):
            continue
        considered += 1
        prefix = _common_prefix_len(local_norm, segment.normalized)
        if prefix > best_length and prefix > 0:
            best_length = prefix
            best_id = segment.segment_id
            best_opening = segment.pali[:160]
    return {
        "note": (
            "Longest opening shared with a body segment inside the sya9 "
            "page window. The stored Bilara range for this item is empty."
        ),
        "window_first_id": index.segments[window[0]].segment_id if window else None,
        "window_last_id": index.segments[window[-1]].segment_id if window else None,
        "window_segments": len(window),
        "candidates_considered": considered,
        "minimum_start_prefix": index.match.min_start_prefix,
        "longest_prefix": best_length if best_length >= 0 else None,
        "longest_prefix_segment_id": best_id,
        "longest_prefix_opening": best_opening,
        "local_opening": local_item.text[:160],
    }


def _ambiguity_fields(error: BaseException) -> dict[str, Any]:
    if not isinstance(error, AmbiguousMapping):
        return {"candidates": [], "ambiguity_reason": None}
    return {
        "candidates": list(error.candidates),
        "ambiguity_reason": error.reason,
    }


def record_from_failure(
    local_item: LocalItem,
    error: BaseException,
    index: BilaraIndex | None = None,
) -> dict[str, Any]:
    """Store an item the mapper rejected, with no Bilara range."""
    failure = _failure_diagnostic(local_item, index) if index is not None else None
    ambiguity = _ambiguity_fields(error)
    if failure is not None:
        failure.update(ambiguity)
    return {
        "volume": local_item.volume,
        "item": local_item.item,
        "status": "unmapped",
        "local_pages": list(local_item.pages),
        "local_pali_text": local_item.text,
        "sutta_uid": None,
        "bilara_ids": [],
        "bilara_pali_text": {},
        "english_reference": {},
        "empty_english_ids": [],
        "empty_english_segment_ids": [],
        "has_empty_english": False,
        "heading_ids": [],
        "pe_ids": [],
        "colophon_ids": [],
        "uddana_ids": [],
        "flags": {
            "heading": False,
            "pe": False,
            "colophon": False,
            "uddana": False,
            "empty_english": False,
            "has_empty_english": False,
            "unmapped": True,
        },
        "error": f"{type(error).__name__}: {error}",
        "failure": failure,
        "candidates": ambiguity["candidates"],
        "ambiguity_reason": ambiguity["ambiguity_reason"],
    }


def build_volume9_records(
    *,
    items: dict[int, LocalItem] | None = None,
    index: BilaraIndex | None = None,
) -> list[dict[str, Any]]:
    """Map every local pali_siam volume 9 item with the registered matcher."""
    local_items = items if items is not None else load_local_items(VOLUME_ID)
    bilara = index if index is not None else load_bilara_index(VOLUME_ID)
    records: list[dict[str, Any]] = []
    for item_number in sorted(local_items):
        try:
            mapping = map_pali_item(
                VOLUME_ID,
                item_number,
                items=local_items,
                index=bilara,
            )
        except Exception as error:
            records.append(record_from_failure(local_items[item_number], error, bilara))
            continue
        records.append(record_from_mapping(mapping))
    return records


def _mapped(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in records if record["status"] == "mapped"]


def summarize_volume9(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts requested for the Volume 9 validation report."""
    mapped = _mapped(records)
    unmapped = [record for record in records if record["status"] == "unmapped"]
    segment_counts = [len(record["bilara_ids"]) for record in mapped]
    empty_english_dropped = [
        record["item"]
        for record in mapped
        if any(
            segment_id not in record["bilara_ids"]
            or str(record["english_reference"].get(segment_id, "x")).strip()
            for segment_id in record["empty_english_ids"]
        )
    ]
    return {
        "total_local_items": len(records),
        "successfully_mapped": len(mapped),
        "unmapped_items": len(unmapped),
        "unmapped_item_numbers": [record["item"] for record in unmapped],
        "items_with_empty_english": sum(
            1 for record in mapped if record["flags"]["empty_english"]
        ),
        "items_containing_headings": sum(1 for record in mapped if record["flags"]["heading"]),
        "items_containing_pe": sum(1 for record in mapped if record["flags"]["pe"]),
        "items_containing_colophon": sum(
            1 for record in mapped if record["flags"]["colophon"]
        ),
        "items_containing_uddana": sum(1 for record in mapped if record["flags"]["uddana"]),
        "items_containing_colophon_or_uddana": sum(
            1
            for record in mapped
            if record["flags"]["colophon"] or record["flags"]["uddana"]
        ),
        "min_bilara_segments": min(segment_counts) if segment_counts else None,
        "max_bilara_segments": max(segment_counts) if segment_counts else None,
        "empty_english_ids_missing_from_range": empty_english_dropped,
        "expected_item_count": EXPECTED_ITEM_COUNT,
        "item_numbers": [record["item"] for record in records],
        "mapping_complete": (
            len(records) == EXPECTED_ITEM_COUNT
            and not unmapped
            and [record["item"] for record in records] == list(range(1, EXPECTED_ITEM_COUNT + 1))
            and not empty_english_dropped
        ),
    }


def unexpected_mapping_problems(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Range collisions among items the current matcher accepted."""
    owners: dict[str, list[int]] = {}
    for record in _mapped(records):
        for segment_id in record["bilara_ids"]:
            owners.setdefault(segment_id, []).append(record["item"])
    multi = {
        segment_id: item_numbers
        for segment_id, item_numbers in owners.items()
        if len(set(item_numbers)) > 1
    }
    mapped_by_item = {record["item"]: record for record in _mapped(records)}
    successive: list[dict[str, int]] = []
    numbers = sorted(mapped_by_item)
    for earlier, later in zip(numbers, numbers[1:]):
        shared = set(mapped_by_item[earlier]["bilara_ids"]) & set(
            mapped_by_item[later]["bilara_ids"]
        )
        if shared:
            successive.append(
                {
                    "earlier_item": earlier,
                    "later_item": later,
                    "shared_segments": len(shared),
                }
            )
    largest = sorted(successive, key=lambda row: (-row["shared_segments"], row["earlier_item"]))
    max_owners = max((len(set(items)) for items in multi.values()), default=0)
    suspicious = [row for row in successive if row["shared_segments"] > 1]
    maximum = max((row["shared_segments"] for row in successive), default=0)
    return {
        "segments_assigned_to_multiple_items": len(multi),
        "total_shared_bilara_segments": len(multi),
        "max_items_sharing_one_segment": max_owners,
        "successive_mapped_pairs_that_overlap": len(successive),
        "successive_overlap_sizes": [row["shared_segments"] for row in successive],
        "maximum_overlap_size": maximum,
        "suspicious_successive_overlaps": suspicious,
        "largest_successive_overlaps": largest[:8],
    }


def audit_boundaries(
    records: list[dict[str, Any]],
    index: BilaraIndex,
    expected_item_count: int = EXPECTED_ITEM_COUNT,
) -> dict[str, Any]:
    """Whether mapped ranges are ordered, exclusive, and closed at each boundary.

    A range on every item is not enough. ``valid`` also requires successive
    items to follow one another, no shared segment id, and no body sentence
    left between two items. A heading, a ``pe`` segment, a colophon, or an
    uddāna may sit between items.
    """
    from bilara_mapper import _segment_head, is_colophon, is_heading_id, is_pe_only, is_uddana

    mapped = _mapped(records)
    owners: dict[str, list[int]] = {}
    not_contiguous: list[int] = []
    for record in mapped:
        ids = record["bilara_ids"]
        if not ids or ids[0] not in index.by_id or ids[-1] not in index.by_id:
            not_contiguous.append(record["item"])
            continue
        for segment_id in ids:
            owners.setdefault(segment_id, []).append(record["item"])
        first = index.by_id[ids[0]].index
        last = index.by_id[ids[-1]].index
        expected = [index.segments[position].segment_id for position in range(first, last + 1)]
        if ids != expected or first > last:
            not_contiguous.append(record["item"])

    duplicates = {
        segment_id: item_numbers
        for segment_id, item_numbers in owners.items()
        if len(set(item_numbers)) > 1
    }
    order_errors: list[dict[str, Any]] = []
    body_between: list[dict[str, Any]] = []
    structural_between = 0
    by_item = {record["item"]: record for record in mapped}
    numbers = sorted(by_item)
    for earlier, later in zip(numbers, numbers[1:]):
        earlier_ids = by_item[earlier]["bilara_ids"]
        later_ids = by_item[later]["bilara_ids"]
        if not earlier_ids or not later_ids:
            continue
        if earlier_ids[-1] not in index.by_id or later_ids[0] not in index.by_id:
            continue
        end_index = index.by_id[earlier_ids[-1]].index
        next_index = index.by_id[later_ids[0]].index
        if end_index >= next_index:
            order_errors.append(
                {
                    "earlier_item": earlier,
                    "later_item": later,
                    "earlier_last": earlier_ids[-1],
                    "later_first": later_ids[0],
                }
            )
            continue
        for position in range(end_index + 1, next_index):
            segment = index.segments[position]
            head = _segment_head(segment)
            structural = (
                is_heading_id(segment.segment_id)
                or is_pe_only(segment.pali, segment.normalized)
                or is_colophon(segment.normalized)
                or is_uddana(segment.normalized)
                or len(head) < 20
            )
            if structural:
                structural_between += 1
                continue
            body_between.append(
                {
                    "after_item": earlier,
                    "before_item": later,
                    "segment_id": segment.segment_id,
                }
            )

    empty_english_outside: list[int] = []
    for record in mapped:
        for segment_id in record["empty_english_ids"]:
            english = record["english_reference"].get(segment_id)
            if segment_id not in record["bilara_ids"] or english is None or str(english).strip():
                empty_english_outside.append(record["item"])
                break

    mapped_count = len(mapped)
    valid = (
        len(records) == expected_item_count
        and mapped_count == expected_item_count
        and [record["item"] for record in records] == list(range(1, expected_item_count + 1))
        and not duplicates
        and not order_errors
        and not body_between
        and not not_contiguous
        and not empty_english_outside
    )
    return {
        "mapped_items": mapped_count,
        "duplicate_segment_ids": len(duplicates),
        "order_errors": order_errors,
        "items_whose_range_is_not_contiguous": not_contiguous,
        "body_segments_between_items": body_between,
        "structural_segments_between_items": structural_between,
        "items_whose_empty_english_left_the_range": empty_english_outside,
        "valid": valid,
    }


def build_volume9_payload(
    *,
    items: dict[int, LocalItem] | None = None,
    index: BilaraIndex | None = None,
) -> dict[str, Any]:
    local_items = items if items is not None else load_local_items(VOLUME_ID)
    bilara = index if index is not None else load_bilara_index(VOLUME_ID)
    records = build_volume9_records(items=local_items, index=bilara)
    summary = summarize_volume9(records)
    boundaries = audit_boundaries(records, bilara)
    return {
        "volume": VOLUME_9.local_pali.volume,
        "identifier": VOLUME_9.identifier,
        "title": VOLUME_9.title,
        "documents": [document.uid for document in VOLUME_9.documents],
        "translation": "en/sujato",
        "mapping_complete": summary["mapping_complete"] and boundaries["valid"],
        "summary": summary,
        "boundaries": boundaries,
        "unexpected_problems": unexpected_mapping_problems(records),
        "records": records,
    }


def _format_numbers(values: list[int]) -> str:
    if not values:
        return "none"
    return ", ".join(str(value) for value in values)


def _format_pages(pages: list[int]) -> str:
    if not pages:
        return "-"
    if pages == list(range(pages[0], pages[-1] + 1)) and len(pages) > 1:
        return f"{pages[0]}-{pages[-1]}"
    return ",".join(str(page) for page in pages)


def render_volume9_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    problems = payload["unexpected_problems"]
    records = payload["records"]
    complete = payload["mapping_complete"]
    lines = [
        "=" * 100,
        "VOLUME 9 LOCAL PĀLI → BILARA MAPPING VALIDATION",
        "=" * 100,
        "",
        "Source: pali_siam volume 9, local items [1]–[385].",
        "Bilara documents: dn1–dn13. English: Sujato, copied by segment id.",
        "sya9.N is the printed-page search window only.",
        "Matcher: the registered sya-9 range rule.",
        "",
        "RESULT",
        "-" * 100,
        "Complete." if complete else "Incomplete.",
        (
            f"Mapped {summary['successfully_mapped']} of {summary['total_local_items']} "
            f"local items."
        ),
        (
            "Every local item has a Bilara range, successive ranges are in order, "
            "no segment is owned by two items, and no body sentence is left between items."
            if complete
            else (
                "A range on every item is not enough. Unmapped items, shared segments, "
                "reversed boundaries, or body text left between items keep this incomplete. "
                f"Unmapped item numbers: {_format_numbers(summary['unmapped_item_numbers'])}."
            )
        ),
        "",
        "SUMMARY",
        "-" * 100,
        f"Total local items: {summary['total_local_items']}",
        f"Successfully mapped items: {summary['successfully_mapped']}",
        f"Unmapped items: {summary['unmapped_items']}",
        f"Items with empty English: {summary['items_with_empty_english']}",
        f"Items containing headings: {summary['items_containing_headings']}",
        f"Items containing …pe…: {summary['items_containing_pe']}",
        (
            "Items containing colophon/uddāna material: "
            f"{summary['items_containing_colophon_or_uddana']}"
        ),
        f"  colophon: {summary['items_containing_colophon']}",
        f"  uddāna: {summary['items_containing_uddana']}",
        (
            "Minimum Bilara segments per mapped item: "
            f"{summary['min_bilara_segments']}"
        ),
        (
            "Maximum Bilara segments per mapped item: "
            f"{summary['max_bilara_segments']}"
        ),
        (
            "Empty-English segment ids missing from a mapped range: "
            f"{_format_numbers(summary['empty_english_ids_missing_from_range'])}"
        ),
        "",
        "Heading, …pe…, colophon, and uddāna counts are taken from segments",
        "kept inside each mapped range. Unmapped items contribute to none of them.",
        "Minimum and maximum segment counts are among mapped items.",
        "",
        "UNMAPPED ITEMS",
        "-" * 100,
    ]
    unmapped = [record for record in records if record["status"] == "unmapped"]
    if not unmapped:
        lines.append("None.")
    for record in unmapped:
        failure = record["failure"] or {}
        lines.extend(
            [
                (
                    f"Item {record['item']}  pages {_format_pages(record['local_pages'])}  "
                    f"{record['error']}"
                ),
                f"  Local opening: {failure.get('local_opening', record['local_pali_text'][:160])}",
                (
                    "  Ambiguous candidates: "
                    + (
                        ", ".join(record.get("candidates") or [])
                        if record.get("candidates")
                        else "none"
                    )
                ),
                (
                    "  Page window: "
                    f"{failure.get('window_first_id')} .. {failure.get('window_last_id')} "
                    f"({failure.get('window_segments')} segments, "
                    f"{failure.get('candidates_considered')} body candidates, "
                    f"minimum prefix {failure.get('minimum_start_prefix')})"
                ),
                (
                    "  Longest shared opening in that window: "
                    + (
                        f"{failure.get('longest_prefix')} characters at "
                        f"{failure.get('longest_prefix_segment_id')}"
                        if failure.get("longest_prefix")
                        else "none"
                    )
                ),
                "  Bilara range: none",
                "",
            ]
        )

    boundaries = payload.get("boundaries") or {}
    lines.extend(
        [
            "BOUNDARIES",
            "-" * 100,
            (
                "A mapped range is accepted only when the next item starts after it, "
                "the segment ids of one item are the contiguous Bilara slice, "
                "and no body sentence is left between them."
            ),
            f"Duplicate segment ids: {boundaries.get('duplicate_segment_ids', 'not checked')}",
            f"Order errors: {len(boundaries.get('order_errors') or [])}",
            (
                "Body sentences between items: "
                f"{len(boundaries.get('body_segments_between_items') or [])}"
            ),
            (
                "Headings, pe, colophons, and uddāna left between items: "
                f"{boundaries.get('structural_segments_between_items', 'not checked')}"
            ),
            (
                "Items whose range is not one contiguous slice: "
                f"{_format_numbers(boundaries.get('items_whose_range_is_not_contiguous') or [])}"
            ),
            "",
            "UNEXPECTED MAPPING PROBLEMS",
            "-" * 100,
            (
                "Bilara segments assigned to more than one mapped item: "
                f"{problems['segments_assigned_to_multiple_items']}"
            ),
            (
                "Most local items sharing one segment: "
                f"{problems['max_items_sharing_one_segment']}"
            ),
            (
                "Successive mapped items whose ranges share segments: "
                f"{problems['successive_mapped_pairs_that_overlap']}"
            ),
            (
                "Total shared Bilara segments: "
                f"{problems['total_shared_bilara_segments']}"
            ),
            f"Maximum successive overlap size: {problems['maximum_overlap_size']}",
            (
                "Suspicious successive overlaps (more than one shared segment): "
                f"{len(problems['suspicious_successive_overlaps'])}"
            ),
        ]
    )
    largest = problems["largest_successive_overlaps"]
    if largest:
        lines.append("Largest successive overlaps (shared segment count):")
        for row in largest:
            lines.append(
                f"  items {row['earlier_item']} and {row['later_item']}: "
                f"{row['shared_segments']}"
            )
    else:
        lines.append("Successive mapped ranges are disjoint.")
    if summary["unmapped_items"]:
        lines.append(
            f"Start match failed for {summary['unmapped_items']} items "
            f"({_format_numbers(summary['unmapped_item_numbers'])})."
        )

    lines.extend(
        [
            "",
            "ITEM INDEX",
            "-" * 100,
            (
                f"{'ITEM':>5}  {'STATUS':<9}  {'SEG':>4}  {'FIRST':<16}  "
                f"{'LAST':<16}  {'EMPTY':>5}  H  P  C  U  PAGES"
            ),
            "-" * 100,
        ]
    )
    for record in records:
        ids = record["bilara_ids"]
        flags = record["flags"]
        first = ids[0] if ids else "-"
        last = ids[-1] if ids else "-"
        lines.append(
            f"{record['item']:5d}  {record['status']:<9}  {len(ids):4d}  "
            f"{first:<16}  {last:<16}  {len(record['empty_english_ids']):5d}  "
            f"{'Y' if flags['heading'] else '.':1}  "
            f"{'Y' if flags['pe'] else '.':1}  "
            f"{'Y' if flags['colophon'] else '.':1}  "
            f"{'Y' if flags['uddana'] else '.':1}  "
            f"{_format_pages(record['local_pages'])}"
        )
    lines.extend(["", "-" * 100, "End of report.", ""])
    return "\n".join(lines)


def write_volume9_outputs(
    payload: dict[str, Any] | None = None,
    *,
    json_path: Path | None = None,
    report_path: Path | None = None,
) -> tuple[Path, Path]:
    payload = payload if payload is not None else build_volume9_payload()
    json_path = json_path or DEFAULT_JSON_PATH
    report_path = report_path or DEFAULT_REPORT_PATH
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path.write_text(render_volume9_report(payload), encoding="utf-8")
    return json_path, report_path


def main() -> int:
    payload = build_volume9_payload()
    json_path, report_path = write_volume9_outputs(payload)
    summary = payload["summary"]
    print(f"Total local items: {summary['total_local_items']}")
    print(f"Successfully mapped: {summary['successfully_mapped']}")
    print(f"Unmapped: {summary['unmapped_items']}")
    if summary["unmapped_item_numbers"]:
        print(f"Unmapped item numbers: {_format_numbers(summary['unmapped_item_numbers'])}")
    print(f"Items with empty English: {summary['items_with_empty_english']}")
    print(f"JSON: {json_path}")
    print(f"Report: {report_path}")
    return 0 if payload["mapping_complete"] else 1


if __name__ == "__main__":
    sys.exit(main())

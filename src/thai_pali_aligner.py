"""Align canonical Thai MCU pages to pali_siam rows via {N} markers.

The mapping is:

  PDF page → Thai MCU volume/page → Thai {N} → pali_siam.items → all Pāli rows

Thai MCU [N] / items are a different numbering scheme and are not used
as the Pāli key. This module does not write to D-tipitaka/.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from dtipitaka_search import PROJECT_ROOT, connect_thai_mcu
from page_classifier import CANONICAL, DEFAULT_JSON_PATH as DEFAULT_CLASSIFICATION_PATH
from pali_search import (
    DEFAULT_PALI_SIAM_DB,
    connect_pali_siam,
    extract_brace_numbers,
    extract_bracket_numbers,
    parse_items,
)


DEFAULT_JSON_PATH = PROJECT_ROOT / "data" / "output" / "thai_pali_alignment.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "output" / "thai_pali_alignment_report.txt"

_PALI_ROW_COLUMNS = ("volume", "page", "items")


def load_classification_results(path: Path | None = None) -> list[dict[str, Any]]:
    classification_path = path if path is not None else DEFAULT_CLASSIFICATION_PATH
    with classification_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return list(payload["results"])


def canonical_classification_pages(
    results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if results is None:
        results = load_classification_results()
    return [item for item in results if item["category"] == CANONICAL]


def _row_to_pali_record(row: Any) -> dict[str, Any]:
    return {
        "volume": row["volume"],
        "page": row["page"],
        "items": row["items"],
        "content": row["content"],
    }


def load_thai_volume_pages(
    volume: int,
    *,
    db_path: Path | str | None = None,
) -> dict[int, dict[str, Any]]:
    connection = connect_thai_mcu(db_path)
    try:
        rows = connection.execute(
            """
            SELECT volume, page, items, content
            FROM thai_mcu
            WHERE volume = ?
            ORDER BY page
            """,
            (volume,),
        ).fetchall()
    finally:
        connection.close()
    return {
        row["page"]: {
            "volume": row["volume"],
            "page": row["page"],
            "items": row["items"],
            "content": row["content"],
            "brace_numbers": extract_brace_numbers(row["content"]),
            "thai_brackets": extract_bracket_numbers(row["content"]),
        }
        for row in rows
    }


def load_pali_item_index(
    volume: int,
    *,
    db_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    connection = connect_pali_siam(db_path)
    try:
        rows = connection.execute(
            """
            SELECT volume, page, items, content
            FROM pali_siam
            WHERE volume = ?
            ORDER BY page
            """,
            (volume,),
        ).fetchall()
    finally:
        connection.close()

    records = [_row_to_pali_record(row) for row in rows]
    index: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for item in parse_items(record["items"]):
            index[item].append(record)
    return records, dict(index)


def _unique_preserve_order(values: list[int]) -> list[int]:
    return list(dict.fromkeys(values))


def _pali_rows_for_items(
    pali_items: list[int],
    pali_index: dict[int, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[int]]:
    rows: list[dict[str, Any]] = []
    missing: list[int] = []
    seen: set[tuple[int, int, str]] = set()
    for item in pali_items:
        matches = pali_index.get(item, [])
        if not matches:
            missing.append(item)
            continue
        for row in matches:
            key = (row["volume"], row["page"], row["items"] or "")
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    rows.sort(key=lambda row: (row["volume"], row["page"]))
    return rows, missing


def align_canonical_pages(
    *,
    classification_path: Path | None = None,
    thai_db_path: Path | str | None = None,
    pali_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Map every canonical PDF page through Thai MCU {N} to pali_siam rows."""
    canonical = canonical_classification_pages(
        load_classification_results(classification_path)
    )
    if not canonical:
        raise ValueError("No canonical scripture pages found in classification results")

    volumes = {
        item["mcu_match"]["volume"]
        for item in canonical
        if item.get("mcu_match")
    }
    if volumes != {9}:
        raise ValueError(f"Expected all canonical pages in MCU volume 9, got {volumes}")

    thai_volume = 9
    pali_volume = 9
    thai_pages = load_thai_volume_pages(thai_volume, db_path=thai_db_path)
    pali_records, pali_index = load_pali_item_index(pali_volume, db_path=pali_db_path)

    results: list[dict[str, Any]] = []
    previous_brace: int | None = None
    all_raw_braces: list[int] = []
    brace_pages: dict[int, list[int]] = defaultdict(list)
    repeated_on_page: list[dict[str, Any]] = []

    for item in canonical:
        pdf_page = item["pdf_page"]
        match = item.get("mcu_match")
        if match is None:
            results.append(
                {
                    "pdf_page": pdf_page,
                    "thai_volume": None,
                    "thai_page": None,
                    "thai_items": None,
                    "thai_brackets": [],
                    "brace_numbers_raw": [],
                    "brace_source": None,
                    "pali_items": [],
                    "pali_rows": [],
                    "missing_pali_items": [],
                    "status": "no_mcu_match",
                }
            )
            continue

        thai_page = match["page"]
        thai_row = thai_pages.get(thai_page)
        if thai_row is None:
            results.append(
                {
                    "pdf_page": pdf_page,
                    "thai_volume": match["volume"],
                    "thai_page": thai_page,
                    "thai_items": match.get("items"),
                    "thai_brackets": [],
                    "brace_numbers_raw": [],
                    "brace_source": None,
                    "pali_items": [],
                    "pali_rows": [],
                    "missing_pali_items": [],
                    "status": "missing_thai_row",
                }
            )
            continue

        raw_braces = thai_row["brace_numbers"]
        unique_braces = _unique_preserve_order(raw_braces)
        if raw_braces:
            pali_items = unique_braces
            brace_source = "page"
            previous_brace = unique_braces[-1]
            all_raw_braces.extend(raw_braces)
            for number in unique_braces:
                brace_pages[number].append(thai_page)
            if len(raw_braces) != len(unique_braces):
                repeated_on_page.append(
                    {
                        "thai_page": thai_page,
                        "pdf_page": pdf_page,
                        "brace_numbers": raw_braces,
                    }
                )
        elif previous_brace is not None:
            pali_items = [previous_brace]
            brace_source = "previous_page"
        else:
            pali_items = []
            brace_source = None

        pali_rows, missing = _pali_rows_for_items(pali_items, pali_index)
        if not pali_items:
            status = "no_pali_item"
        elif missing:
            status = "missing_pali_rows"
        elif brace_source == "previous_page":
            status = "continuation"
        else:
            status = "mapped"

        results.append(
            {
                "pdf_page": pdf_page,
                "thai_volume": thai_row["volume"],
                "thai_page": thai_row["page"],
                "thai_items": thai_row["items"],
                "thai_brackets": thai_row["thai_brackets"],
                "brace_numbers_raw": raw_braces,
                "brace_source": brace_source,
                "pali_items": pali_items,
                "pali_rows": pali_rows,
                "missing_pali_items": missing,
                "status": status,
            }
        )

    summary = _build_summary(
        results=results,
        thai_pages=thai_pages,
        pali_records=pali_records,
        all_raw_braces=all_raw_braces,
        brace_pages=brace_pages,
        repeated_on_page=repeated_on_page,
        thai_volume=thai_volume,
        pali_volume=pali_volume,
    )
    return {
        "method": "PDF page → Thai MCU volume/page → Thai {N} → pali_siam.items",
        "thai_volume": thai_volume,
        "pali_volume": pali_volume,
        "pali_database": str(DEFAULT_PALI_SIAM_DB.relative_to(PROJECT_ROOT)),
        "summary": summary,
        "results": results,
    }


def _compact_pali_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{column: row[column] for column in _PALI_ROW_COLUMNS} for row in rows]


def _build_summary(
    *,
    results: list[dict[str, Any]],
    thai_pages: dict[int, dict[str, Any]],
    pali_records: list[dict[str, Any]],
    all_raw_braces: list[int],
    brace_pages: dict[int, list[int]],
    repeated_on_page: list[dict[str, Any]],
    thai_volume: int,
    pali_volume: int,
) -> dict[str, Any]:
    pages_with_no_brace = [
        page
        for page, record in sorted(thai_pages.items())
        if not record["brace_numbers"]
    ]
    continuation = [item for item in results if item["status"] == "continuation"]
    successful = [
        item
        for item in results
        if item["status"] in {"mapped", "continuation"} and item["pali_rows"]
    ]
    missing_row_pages = [
        item["thai_page"]
        for item in results
        if item["missing_pali_items"]
    ]
    retrieved_items = sorted(
        {
            item_number
            for item in successful
            for item_number in item["pali_items"]
        }
    )
    pali_pages_involved = sorted(
        {
            row["page"]
            for item in successful
            for row in item["pali_rows"]
        }
    )
    unique_thai_braces = sorted(set(all_raw_braces))
    unique_pali_items = sorted(
        {
            item_number
            for record in pali_records
            for item_number in parse_items(record["items"])
        }
    )
    braces_on_multiple_pages = [
        {"pali_item": number, "thai_pages": pages}
        for number, pages in sorted(brace_pages.items())
        if len(pages) > 1
    ]

    inconsistencies: list[str] = []
    pdf_pages = [item["pdf_page"] for item in results]
    thai_page_numbers = [item["thai_page"] for item in results if item["thai_page"] is not None]
    if pdf_pages != list(range(75, 322)):
        inconsistencies.append(
            f"Canonical PDF pages are {pdf_pages[0]}–{pdf_pages[-1]} "
            f"({len(pdf_pages)} pages), expected 75–321"
        )
    if thai_page_numbers != list(range(1, 248)):
        inconsistencies.append(
            f"Thai MCU pages are not the 1:1 sequence 1–247 "
            f"(got {len(thai_page_numbers)} pages)"
        )
    if unique_thai_braces != list(range(1, 386)):
        inconsistencies.append(
            "Thai MCU {N} values are not the complete sequence 1–385"
        )
    if unique_pali_items != list(range(1, 386)):
        inconsistencies.append(
            "pali_siam items in volume 9 are not the complete sequence 1–385"
        )
    if unique_thai_braces != unique_pali_items:
        inconsistencies.append("Thai MCU {N} set does not match pali_siam items")
    if retrieved_items != unique_pali_items:
        inconsistencies.append("Mapped Pāli items do not cover every pali_siam item")
    if pali_pages_involved != [record["page"] for record in pali_records]:
        inconsistencies.append("Mapped Pāli rows do not cover every pali_siam page")
    if missing_row_pages:
        inconsistencies.append(
            f"Thai pages with no matching pali_siam rows: {missing_row_pages}"
        )
    if len(successful) != len(results):
        failed = [item["pdf_page"] for item in results if item not in successful]
        inconsistencies.append(f"Unmapped canonical PDF pages: {failed}")

    expected_no_brace = 40
    if len(pages_with_no_brace) != expected_no_brace:
        inconsistencies.append(
            f"Expected {expected_no_brace} Thai pages with no {{N}}, "
            f"found {len(pages_with_no_brace)}"
        )
    if len(continuation) != len(pages_with_no_brace):
        inconsistencies.append(
            "Continuation-page count does not match Thai pages with no {N}"
        )

    mapping_reliable = not inconsistencies
    return {
        "total_canonical_thai_pages": len(results),
        "pages_successfully_mapped": len(successful),
        "continuation_pages": len(continuation),
        "pages_with_no_brace": len(pages_with_no_brace),
        "pages_with_no_brace_list": pages_with_no_brace,
        "missing_pali_items": sorted(
            {
                item_number
                for item in results
                for item_number in item["missing_pali_items"]
            }
        ),
        "duplicate_or_unexpected_mappings": {
            "repeated_braces_on_same_thai_page": repeated_on_page,
            "same_brace_on_multiple_thai_pages": braces_on_multiple_pages,
        },
        "pali_items_retrieved": retrieved_items,
        "pali_items_retrieved_count": len(retrieved_items),
        "pali_pages_involved": pali_pages_involved,
        "pali_pages_involved_count": len(pali_pages_involved),
        "thai_brace_count": len(unique_thai_braces),
        "pali_item_count": len(unique_pali_items),
        "inconsistencies": inconsistencies,
        "mapping_reliable": mapping_reliable,
        "thai_volume": thai_volume,
        "pali_volume": pali_volume,
    }


def _format_numbers(values: list[int] | None) -> str:
    if not values:
        return "-"
    return ",".join(str(value) for value in values)


def _format_page_span(pages: list[int]) -> str:
    if not pages:
        return "-"
    if pages == list(range(pages[0], pages[-1] + 1)) and len(pages) > 1:
        return f"{pages[0]}-{pages[-1]}"
    return ",".join(str(page) for page in pages)


def _compact_result(item: dict[str, Any]) -> dict[str, Any]:
    compact = dict(item)
    compact["pali_rows"] = _compact_pali_rows(item["pali_rows"])
    compact["pali_pages"] = [row["page"] for row in compact["pali_rows"]]
    return compact


def write_alignment_outputs(
    payload: dict[str, Any],
    *,
    report_path: Path | None = None,
    json_path: Path | None = None,
) -> tuple[Path, Path]:
    report_path = report_path or DEFAULT_REPORT_PATH
    json_path = json_path or DEFAULT_JSON_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)

    summary = payload["summary"]
    results = payload["results"]
    duplicates = summary["duplicate_or_unexpected_mappings"]

    lines: list[str] = [
        "=" * 100,
        "THAI MCU → PĀLI ALIGNMENT REPORT (volume 9)",
        "=" * 100,
        "",
        "Mapping: PDF page → Thai MCU volume/page → Thai {N} → pali_siam.items → all Pāli rows",
        "Thai MCU [N] / items are NOT used as the Pāli key.",
        "Thai MCU page numbers are NOT used as Pāli page numbers.",
        "D-tipitaka/ was not modified.",
        "",
        "SUMMARY",
        "-" * 100,
        f"Total canonical Thai pages: {summary['total_canonical_thai_pages']}",
        f"Pages successfully mapped: {summary['pages_successfully_mapped']}",
        f"Continuation pages (no new {{N}}, inherit previous item): {summary['continuation_pages']}",
        f"Pages with no {{N}}: {summary['pages_with_no_brace']}",
        f"Missing Pāli items: {summary['missing_pali_items'] or 'none'}",
        f"Pāli items retrieved: {summary['pali_items_retrieved_count']} "
        f"({_format_page_span(summary['pali_items_retrieved'])})",
        f"Pāli pages involved: {summary['pali_pages_involved_count']} "
        f"({_format_page_span(summary['pali_pages_involved'])})",
        f"Thai {{N}} unique values: {summary['thai_brace_count']}",
        f"pali_siam unique items: {summary['pali_item_count']}",
        f"Mapping reliable: {'yes' if summary['mapping_reliable'] else 'NO'}",
        "",
        "PAGES WITH NO {N}",
        "-" * 100,
        _format_numbers(summary["pages_with_no_brace_list"]),
        "",
        "DUPLICATE / UNEXPECTED MAPPINGS",
        "-" * 100,
    ]

    repeated = duplicates["repeated_braces_on_same_thai_page"]
    if repeated:
        lines.append("Repeated {N} on the same Thai page (same Pāli item next to several [N]):")
        for item in repeated:
            lines.append(
                f"  MCU p.{item['thai_page']} (PDF {item['pdf_page']}): "
                f"{{{_format_numbers(item['brace_numbers'])}}}"
            )
    else:
        lines.append("Repeated {N} on the same Thai page: none")

    multi = duplicates["same_brace_on_multiple_thai_pages"]
    if multi:
        lines.append("Same {N} marked on more than one Thai page:")
        for item in multi:
            lines.append(
                f"  {{N}}={item['pali_item']} on MCU pages "
                f"{_format_numbers(item['thai_pages'])}"
            )
    else:
        lines.append("Same {N} marked on more than one Thai page: none")

    lines.extend(["", "INCONSISTENCIES", "-" * 100])
    if summary["inconsistencies"]:
        for problem in summary["inconsistencies"]:
            lines.append(f"- {problem}")
    else:
        lines.append("None. Thai {N} 1–385 matches pali_siam items 1–385.")
        lines.append("All 247 canonical pages map to at least one pali_siam row.")
        lines.append("All 312 Pāli volume-9 pages are reached by the mapped items.")

    lines.extend(
        [
            "",
            "NOTES",
            "-" * 100,
            "- Continuation pages are successful mappings: they keep the previous Pāli item.",
            "- Repeated {N} on one Thai page is editorial, not a second Pāli paragraph.",
            "- One Pāli item may occupy several pali_siam pages; every matching row is kept.",
            "- This is a paragraph-number alignment, not a word-aligned translation memory.",
            "- Confirmed for Thai MCU / pali_siam volume 9 only.",
            "",
            "PAGE-BY-PAGE",
            "-" * 100,
            (
                f"{'PDF':>5}  {'MCU':>4}  {'STATUS':<14}  {'SRC':<14}  "
                f"{'{N}':<16}  {'PALI_ITEMS':<16}  PALI_PAGES"
            ),
            "-" * 100,
        ]
    )

    for item in results:
        pali_pages = [row["page"] for row in item["pali_rows"]]
        src = item["brace_source"] or "-"
        lines.append(
            f"{item['pdf_page']:5d}  {item['thai_page'] or 0:4d}  "
            f"{item['status']:<14}  {src:<14}  "
            f"{_format_numbers(item['brace_numbers_raw']):<16}  "
            f"{_format_numbers(item['pali_items']):<16}  "
            f"{_format_page_span(pali_pages)}"
        )

    lines.extend(["", "-" * 100, "End of report.", ""])
    report_path.write_text("\n".join(lines), encoding="utf-8")

    json_payload = {
        "method": payload["method"],
        "thai_volume": payload["thai_volume"],
        "pali_volume": payload["pali_volume"],
        "pali_database": payload["pali_database"],
        "summary": summary,
        "results": [_compact_result(item) for item in results],
    }
    json_path.write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_path, json_path


if __name__ == "__main__":
    alignment = align_canonical_pages()
    report_path, json_path = write_alignment_outputs(alignment)
    summary = alignment["summary"]
    print(f"Canonical Thai pages: {summary['total_canonical_thai_pages']}")
    print(f"Successfully mapped: {summary['pages_successfully_mapped']}")
    print(f"Continuation pages: {summary['continuation_pages']}")
    print(f"Pāli items retrieved: {summary['pali_items_retrieved_count']}")
    print(f"Pāli pages involved: {summary['pali_pages_involved_count']}")
    print(f"Mapping reliable: {summary['mapping_reliable']}")
    print(f"Report: {report_path}")
    print(f"JSON: {json_path}")

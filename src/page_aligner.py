"""Align extracted Thai MCU PDF pages to thai_mcu rows.

Matching is whitespace-normalized substring matching only.
Long space-separated tokens from each PDF page are looked up in
normalized thai_mcu.content. No fuzzy matching is used.

This module does not write to the database.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dtipitaka_search import (
    DEFAULT_THAI_MCU_DB,
    PROJECT_ROOT,
    connect_thai_mcu,
    normalize_thai_text,
)


EXTRACTED_PAGES_PATH = PROJECT_ROOT / "data" / "output" / "extracted_pages.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "output" / "page_alignment_report.txt"
DEFAULT_JSON_PATH = PROJECT_ROOT / "data" / "output" / "page_alignment.json"

# Space-free Thai spans shorter than this are too common to identify a page.
MIN_TOKEN_LENGTH = 18
# A confident match requires this many distinct long tokens in one MCU row.
MIN_TOKEN_HITS = 3

BRACKET_MARKER_RE = re.compile(r"\[([๐-๙]+)\]")
BRACE_MARKER_RE = re.compile(r"\{([๐-๙]+)\}")


def extract_bracket_markers(text: str | None) -> list[str]:
    """Return [N] markers in reading order, including the brackets."""
    if not text:
        return []
    return [f"[{number}]" for number in BRACKET_MARKER_RE.findall(text)]


def extract_brace_markers(text: str | None) -> list[str]:
    """Return {N} markers in reading order, including the braces."""
    if not text:
        return []
    return [f"{{{number}}}" for number in BRACE_MARKER_RE.findall(text)]


def long_tokens(text: str | None, min_length: int = MIN_TOKEN_LENGTH) -> list[str]:
    """Distinct whitespace-normalized tokens long enough to search on."""
    if not text:
        return []
    seen: set[str] = set()
    tokens: list[str] = []
    for token in normalize_thai_text(text).split(" "):
        if len(token) < min_length or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def load_extracted_pages(path: Path | None = None) -> list[dict[str, Any]]:
    pages_path = path if path is not None else EXTRACTED_PAGES_PATH
    with pages_path.open(encoding="utf-8") as handle:
        pages = json.load(handle)
    if not isinstance(pages, list):
        raise ValueError(f"Expected a list of pages in {pages_path}")
    return pages


def load_mcu_index(
    db_path: Path | str | None = None,
    min_token_length: int = MIN_TOKEN_LENGTH,
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """Load thai_mcu rows and an inverted index of long normalized tokens."""
    connection = connect_thai_mcu(db_path or DEFAULT_THAI_MCU_DB)
    try:
        rows = connection.execute(
            """
            SELECT volume, page, items, header, footer, display, content
            FROM thai_mcu
            """
        ).fetchall()
    finally:
        connection.close()

    records: list[dict[str, Any]] = []
    inverted: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        content = row["content"] or ""
        normalized = normalize_thai_text(content)
        record = {
            "volume": row["volume"],
            "page": row["page"],
            "items": row["items"] or "",
            "header": row["header"] or "",
            "footer": row["footer"] or "",
            "display": row["display"] or "",
            "content": content,
            "normalized_content": normalized,
            "bracket_markers": extract_bracket_markers(content),
            "brace_markers": extract_brace_markers(content),
        }
        index = len(records)
        records.append(record)
        for token in set(
            part for part in normalized.split(" ") if len(part) >= min_token_length
        ):
            inverted[token].append(index)
    return records, inverted


def align_page(
    page: dict[str, Any],
    records: list[dict[str, Any]],
    inverted: dict[str, list[int]],
    *,
    min_token_hits: int = MIN_TOKEN_HITS,
    min_token_length: int = MIN_TOKEN_LENGTH,
) -> dict[str, Any]:
    """Align one extracted PDF page to zero or more thai_mcu rows."""
    pdf_page = page["page"]
    text = page.get("text") or ""
    pdf_markers = extract_bracket_markers(text)
    tokens = long_tokens(text, min_length=min_token_length)

    if not text.strip():
        return {
            "pdf_page": pdf_page,
            "status": "empty",
            "pdf_characters": page.get("characters", len(text)),
            "pdf_bracket_markers": [],
            "token_count": 0,
            "matches": [],
        }

    scores: Counter[int] = Counter()
    for token in tokens:
        for record_index in inverted.get(token, []):
            scores[record_index] += 1

    ranked: list[dict[str, Any]] = []
    for record_index, hits in scores.most_common():
        if hits < min_token_hits:
            break
        record = records[record_index]
        ranked.append(
            {
                "volume": record["volume"],
                "page": record["page"],
                "items": record["items"],
                "bracket_markers": record["bracket_markers"],
                "brace_markers": record["brace_markers"],
                "token_hits": hits,
            }
        )

    # Keep the best row, plus same-volume neighbors. Formulaic passages
    # (repeated sīla lists, etc.) can hit many other volumes; those are
    # not treated as corresponding pages.
    matches: list[dict[str, Any]] = []
    if ranked:
        primary = ranked[0]
        matches.append(primary)
        for candidate in ranked[1:]:
            if candidate["volume"] != primary["volume"]:
                continue
            if abs(candidate["page"] - primary["page"]) > 1:
                continue
            matches.append(candidate)

    status = "matched" if matches else "unmatched"
    return {
        "pdf_page": pdf_page,
        "status": status,
        "pdf_characters": page.get("characters", len(text)),
        "pdf_bracket_markers": pdf_markers,
        "token_count": len(tokens),
        "matches": matches,
    }


def align_extracted_pages(
    pages: list[dict[str, Any]] | None = None,
    *,
    db_path: Path | str | None = None,
    min_token_hits: int = MIN_TOKEN_HITS,
    min_token_length: int = MIN_TOKEN_LENGTH,
) -> list[dict[str, Any]]:
    """Align every extracted PDF page against thai_mcu."""
    if pages is None:
        pages = load_extracted_pages()
    records, inverted = load_mcu_index(
        db_path=db_path,
        min_token_length=min_token_length,
    )
    return [
        align_page(
            page,
            records,
            inverted,
            min_token_hits=min_token_hits,
            min_token_length=min_token_length,
        )
        for page in pages
    ]


def _format_list(values: list[str] | str) -> str:
    if isinstance(values, str):
        return values if values else "-"
    if not values:
        return "-"
    return " ".join(values)


def write_alignment_report(
    results: list[dict[str, Any]],
    report_path: Path | None = None,
    json_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write a human-readable report and a JSON copy of the alignments."""
    report_path = report_path or DEFAULT_REPORT_PATH
    json_path = json_path or DEFAULT_JSON_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(results)
    empty = sum(1 for item in results if item["status"] == "empty")
    matched = sum(1 for item in results if item["status"] == "matched")
    unmatched = sum(1 for item in results if item["status"] == "unmatched")
    primary_volume_9 = sum(
        1
        for item in results
        if item["matches"] and item["matches"][0]["volume"] == 9
    )
    body_results = [
        item
        for item in results
        if item["pdf_page"] >= 75
        and item["pdf_page"] <= 321
        and item["status"] == "matched"
        and item["matches"]
        and item["matches"][0]["volume"] == 9
    ]

    lines: list[str] = [
        "=" * 100,
        "THAI MCU PDF → thai_mcu PAGE ALIGNMENT REPORT",
        "=" * 100,
        "",
        "Method: whitespace-normalized long-token substring matching",
        f"Minimum token length: {MIN_TOKEN_LENGTH}",
        f"Minimum token hits for a confident match: {MIN_TOKEN_HITS}",
        "Database: D-tipitaka/1.2/thai_mcu.db (read-only)",
        "Fuzzy matching, embeddings, Pāli alignment, and translation were not used.",
        "",
        "SUMMARY",
        "-" * 100,
        f"PDF pages processed: {total}",
        f"Empty PDF pages: {empty}",
        f"Confident matches: {matched}",
        f"No confident match: {unmatched}",
        f"Primary matches in thai_mcu volume 9: {primary_volume_9}",
        f"Canonical body PDF pages 75–321 matched to volume 9: {len(body_results)}",
        "",
        "Notes:",
        "- PDF file page numbers are not MCU page numbers.",
        "- Canonical sutta text starts at PDF page 75 (พรหมชาลสูตร) and ends at PDF page 321.",
        "- Front matter, table of contents, index, and committee pages usually do not match.",
        "- [N] on front-matter pages is often a printed page number, not a sutta paragraph.",
        "- PDF pages 20–22 are editorial summaries that share wording with volume 9 page 31.",
        "",
        "PAGE ALIGNMENTS",
        "-" * 100,
        (
            f"{'PDF':>5}  {'STATUS':<10}  {'MCU_VOL':>7}  {'MCU_PAGE':>8}  "
            f"{'HITS':>4}  {'ITEMS':<20}  {'PDF_[N]':<28}  MCU_[N] / {{N}}"
        ),
        "-" * 100,
    ]

    for item in results:
        if item["status"] == "empty":
            lines.append(
                f"{item['pdf_page']:5d}  {'empty':<10}  {'-':>7}  {'-':>8}  "
                f"{'-':>4}  {'-':<20}  {'-':<28}  -"
            )
            continue
        if item["status"] == "unmatched":
            lines.append(
                f"{item['pdf_page']:5d}  {'unmatched':<10}  {'-':>7}  {'-':>8}  "
                f"{'-':>4}  {'-':<20}  {_format_list(item['pdf_bracket_markers']):<28}  -"
            )
            continue

        primary = item["matches"][0]
        mcu_markers = _format_list(primary["bracket_markers"])
        if primary["brace_markers"]:
            mcu_markers = f"{mcu_markers} / {_format_list(primary['brace_markers'])}"
        lines.append(
            f"{item['pdf_page']:5d}  {'matched':<10}  {primary['volume']:7d}  "
            f"{primary['page']:8d}  {primary['token_hits']:4d}  "
            f"{_format_list(primary['items']):<20}  "
            f"{_format_list(item['pdf_bracket_markers']):<28}  {mcu_markers}"
        )
        for extra in item["matches"][1:]:
            extra_markers = _format_list(extra["bracket_markers"])
            if extra["brace_markers"]:
                extra_markers = f"{extra_markers} / {_format_list(extra['brace_markers'])}"
            lines.append(
                f"{'':5}  {'+also':<10}  {extra['volume']:7d}  "
                f"{extra['page']:8d}  {extra['token_hits']:4d}  "
                f"{_format_list(extra['items']):<20}  "
                f"{'':<28}  {extra_markers}"
            )

    lines.extend(
        [
            "",
            "-" * 100,
            "End of report.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "method": "whitespace-normalized long-token substring matching",
        "min_token_length": MIN_TOKEN_LENGTH,
        "min_token_hits": MIN_TOKEN_HITS,
        "pdf_pages": total,
        "empty_pages": empty,
        "matched_pages": matched,
        "unmatched_pages": unmatched,
        "results": results,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_path, json_path


if __name__ == "__main__":
    alignments = align_extracted_pages()
    report_path, json_path = write_alignment_report(alignments)
    matched = sum(1 for item in alignments if item["status"] == "matched")
    print(f"Processed {len(alignments)} PDF pages")
    print(f"Confident matches: {matched}")
    print(f"Report: {report_path}")
    print(f"JSON: {json_path}")

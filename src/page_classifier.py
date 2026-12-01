"""Classify every extracted Thai MCU PDF page by content.

Categories are assigned from extracted text and existing alignment
results. Page-number ranges are not used as the classification rule.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from dtipitaka_search import PROJECT_ROOT
from page_aligner import EXTRACTED_PAGES_PATH, load_extracted_pages


DEFAULT_ALIGNMENT_PATH = PROJECT_ROOT / "data" / "output" / "page_alignment.json"
DEFAULT_JSON_PATH = PROJECT_ROOT / "data" / "output" / "page_classification.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "output" / "page_classification_report.txt"

CANONICAL = "canonical scripture"
FRONT_MATTER = "front matter / preface / editorial material"
TOC = "table of contents"
INDEX = "index / reference material"
BLANK = "blank page"
OTHER = "other / unknown"
CHART = "chart"

# Strong MCU token-hit support for canonical body pages. Editorial
# overlaps such as the 62-view summary scored well below this.
MIN_CANONICAL_TOKEN_HITS = 8

LOCATOR_RE = re.compile(r"[๐-๙]+/[๐-๙]+")
THAI_SUBSECTION_RE = re.compile(r"[๑๒๓๔๕๖๗๘๙๐]+\.[๑๒๓๔๕๖๗๘๙๐]+")
ABBREV_RE = re.compile(r"[\u0E00-\u0E7FA-Za-z]+\.[\u0E00-\u0E7FA-Za-z.]+")
TOC_PAGE_NUM_RE = re.compile(r"^[๐-๙0-9]{1,4}$")
COMMITTEE_HEADING_RE = re.compile(
    r"^(คณะกรรมการ|คณะบรรณาธิการ|คณะบรรณกร)"
)

EDITORIAL_HEADINGS = (
    "คำปรารภ",
    "บทนำ",
    "ที่มาของชื่อ",
    "ที่มาของพระสูตร",
    "ใจความสำคัญของพระสูตร",
    "รูปแบบของพระสูตร",
    "ข้อสังเกต",
)
COVER_PHRASES = (
    "isbn",
    "พิมพ์ครั้งแรก",
    "จำนวนพิมพ์",
    "พิมพ์เฉลิมพระเกียรติ",
    "ฉบับมหาจุฬาลงกรณ",
)
CANONICAL_PHRASES = (
    "ได้สดับมาอย่างนี้",
    "ขอนอบน้อมพระผู้มีพระภาคอรหันตสัมมาสัมพุทธเจ้าพระองค์นั้น",
)


def load_alignment_results(path: Path | None = None) -> dict[int, dict[str, Any]]:
    alignment_path = path if path is not None else DEFAULT_ALIGNMENT_PATH
    with alignment_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return {item["pdf_page"]: item for item in payload["results"]}


def _norm(text: str) -> str:
    return (text or "").strip()


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _heading_equals(lines: list[str], heading: str) -> bool:
    """True when a heading appears as its own early line, not as a TOC mention."""
    for line in lines[:8]:
        if line == heading or line.startswith(heading + " "):
            return True
    return False


def _has_committee_heading(lines: list[str]) -> bool:
    for line in lines[:6]:
        if COMMITTEE_HEADING_RE.match(line):
            return True
    return False


def _primary_match(alignment: dict[str, Any] | None) -> dict[str, Any] | None:
    if not alignment:
        return None
    matches = alignment.get("matches") or []
    if not matches:
        return None
    return matches[0]


def _features(text: str, alignment: dict[str, Any] | None) -> dict[str, Any]:
    raw = _norm(text)
    lines = _lines(raw)
    locators = LOCATOR_RE.findall(raw)
    abbrevs = ABBREV_RE.findall(raw)
    page_number_lines = sum(1 for line in lines if TOC_PAGE_NUM_RE.match(line))
    short_lines = sum(1 for line in lines if len(line) <= 40)
    avg_line = (sum(len(line) for line in lines) / len(lines)) if lines else 0
    lowered = raw.lower()
    match = _primary_match(alignment)
    return {
        "text": raw,
        "lines": lines,
        "line_count": len(lines),
        "characters": len(raw),
        "locator_count": len(locators),
        "abbrev_count": len(abbrevs),
        "page_number_lines": page_number_lines,
        "short_line_ratio": (short_lines / len(lines)) if lines else 0,
        "avg_line_length": avg_line,
        "has_contents_heading": _heading_equals(lines, "สารบัญ") or raw.startswith("สารบัญ"),
        "has_index_heading": _heading_equals(lines, "ดรรชนี"),
        "has_abbrev_heading": _heading_equals(lines, "อักษรย่อชื่อคัมภีร์"),
        "has_dhamma_index_heading": _heading_equals(lines, "หมวดธรรม"),
        "has_editorial_heading": any(heading in raw for heading in EDITORIAL_HEADINGS),
        "has_cover_phrase": any(phrase in lowered for phrase in COVER_PHRASES),
        "has_canonical_phrase": any(phrase in raw for phrase in CANONICAL_PHRASES),
        "has_subsection": bool(THAI_SUBSECTION_RE.search(raw)),
        "has_doctrine_list": "ลัทธิที่ถือว่า" in raw,
        "has_committee_heading": _has_committee_heading(lines),
        "has_degree_line": "ป.ธ." in raw or "Ph.D" in raw,
        "mcu_match": match,
        "mcu_hits": match["token_hits"] if match else 0,
        "mcu_volume": match["volume"] if match else None,
        "mcu_page": match["page"] if match else None,
        "mcu_items": match["items"] if match else None,
    }


def _is_index(feat: dict[str, Any]) -> str | None:
    if feat["has_committee_heading"]:
        return None
    if feat["has_contents_heading"]:
        return None
    if feat["has_abbrev_heading"]:
        return "heading อักษรย่อชื่อคัมภีร์ (abbreviation list)"
    if feat["locator_count"] >= 8:
        return f"{feat['locator_count']} paragraph/page locators of the form ก/ข"
    if feat["has_index_heading"] and feat["locator_count"] >= 3:
        return "heading ดรรชนี with locator references"
    if feat["has_dhamma_index_heading"] and feat["locator_count"] >= 3:
        return "heading หมวดธรรม with locator references"
    tika_count = feat["text"].count("ฏีกา")
    if tika_count >= 4 and feat["avg_line_length"] <= 25:
        return f"commentary-abbreviation list ({tika_count} ฏีกา entries)"
    if (
        feat["abbrev_count"] >= 6
        and feat["avg_line_length"] <= 20
        and feat["locator_count"] < 3
        and not feat["has_editorial_heading"]
        and not feat["has_canonical_phrase"]
        and not feat["has_degree_line"]
        and "กรรมการ" not in feat["text"]
    ):
        return f"{feat['abbrev_count']} scripture-abbreviation entries"
    return None


def _is_toc(feat: dict[str, Any]) -> str | None:
    if feat["has_contents_heading"]:
        return "heading สารบัญ"
    if feat["locator_count"] >= 3:
        return None
    if feat["has_editorial_heading"] or feat["has_canonical_phrase"]:
        return None
    if feat["has_committee_heading"] and feat["page_number_lines"] < 4:
        return None
    toc_like = (
        feat["line_count"] >= 12
        and feat["avg_line_length"] <= 28
        and feat["short_line_ratio"] >= 0.75
        and feat["page_number_lines"] >= 3
        and feat["characters"] <= 1200
    )
    if toc_like:
        return (
            f"short heading+page-number lines "
            f"({feat['page_number_lines']} numeric lines, "
            f"avg length {feat['avg_line_length']:.1f})"
        )
    return None


def _is_other(feat: dict[str, Any]) -> str | None:
    if feat["has_committee_heading"] and feat["locator_count"] < 3:
        extra = " and academic/degree lines" if feat["has_degree_line"] else ""
        return "committee/credits list" + extra
    if (
        "กรรมการ" in feat["text"]
        and feat["has_degree_line"]
        and feat["avg_line_length"] <= 28
        and feat["locator_count"] < 3
    ):
        return "committee/credits continuation (names, ป.ธ./Ph.D., กรรมการ)"
    if (
        feat["has_degree_line"]
        and feat["avg_line_length"] <= 20
        and feat["locator_count"] < 3
        and feat["short_line_ratio"] >= 0.7
    ):
        return "person/degree credits without scripture prose"
    return None


def _is_chart(feat: dict[str, Any]) -> str | None:
    """An editorial chart, named by the printed word แผนภูมิ.

    The chart is a page of short fields in columns. A committee list and
    a contents page keep their own labels when they also contain that word.
    """
    if "แผนภูมิ" not in feat["text"]:
        return None
    if feat["has_committee_heading"] or feat["has_contents_heading"] or feat["has_index_heading"]:
        return None
    return "editorial chart marked แผนภูมิ"


def _is_front_matter(feat: dict[str, Any], hit_minimum: int = MIN_CANONICAL_TOKEN_HITS) -> str | None:
    if feat["has_cover_phrase"] and not feat["has_canonical_phrase"]:
        return "cover/imprint wording (edition, ISBN, or printing notice)"
    if feat["has_editorial_heading"]:
        return "editorial heading such as คำปรารภ, บทนำ, ที่มาของชื่อ, or ข้อสังเกต"
    if feat["has_subsection"] and not feat["has_canonical_phrase"]:
        return "editorial subsection numbering such as ๑.๑ / ๒.๑"
    if feat["has_doctrine_list"] and feat["mcu_hits"] < MIN_CANONICAL_TOKEN_HITS:
        return "editorial numbered doctrine list (ลัทธิที่ถือว่า), not a sutta nidana"
    if (
        feat["mcu_match"] is None
        and feat["characters"] >= 300
        and feat["locator_count"] < 3
        and not feat["has_committee_heading"]
        and not feat["has_contents_heading"]
        and feat["avg_line_length"] >= 18
    ):
        return "unmatched continuous editorial/prose without scripture nidana"
    if (
        feat["mcu_match"] is not None
        and 0 < feat["mcu_hits"] < hit_minimum
        and feat["characters"] >= 300
        and feat["locator_count"] < 3
        and not feat["has_committee_heading"]
        and not feat["has_contents_heading"]
        and "แผนภูมิ" not in feat["text"]
        and feat["avg_line_length"] >= 18
    ):
        return (
            "editorial prose sharing scripture wording "
            f"({feat['mcu_hits']} token hits, below {hit_minimum})"
        )
    if (
        feat["mcu_match"] is None
        and feat["characters"] > 0
        and feat["characters"] < 300
        and feat["has_cover_phrase"]
    ):
        return "short title/cover page"
    return None


def ordered_scripture_pages(
    alignments: dict[int, dict[str, Any]] | list[dict[str, Any]],
    volume: int,
) -> set[int]:
    """PDF pages whose primary match walks one thai_mcu volume from page 1.

    The walk starts at that volume's page 1 when the page has at least
    ``MIN_CANONICAL_TOKEN_HITS``. Later pages stay in the run while the
    matched page number does not go backwards. Pages before that opening
    are editorial overlaps, even when they share wording with a later sutta.
    """
    if isinstance(alignments, dict):
        rows = [alignments[key] for key in sorted(alignments)]
    else:
        rows = list(alignments)
    primaries = [
        item
        for item in rows
        if item.get("matches") and item["matches"][0]["volume"] == volume
    ]
    opening = next(
        (
            item
            for item in primaries
            if item["matches"][0]["page"] == 1
            and item["matches"][0]["token_hits"] >= MIN_CANONICAL_TOKEN_HITS
        ),
        None,
    )
    if opening is None:
        return set()
    pages: set[int] = set()
    previous = 0
    for item in primaries:
        if item["pdf_page"] < opening["pdf_page"]:
            continue
        matched_page = item["matches"][0]["page"]
        if matched_page < previous:
            continue
        pages.add(item["pdf_page"])
        previous = matched_page
    return pages


def _is_canonical(
    feat: dict[str, Any],
    canonical_volume: int = 9,
    minimum_hits: int = MIN_CANONICAL_TOKEN_HITS,
) -> str | None:
    if feat["has_editorial_heading"]:
        return None
    if feat["has_contents_heading"] or feat["has_abbrev_heading"]:
        return None
    if feat["locator_count"] >= 8:
        return None
    if feat["has_canonical_phrase"]:
        return "canonical opening formula (nidana or homage)"
    match = feat["mcu_match"]
    if (
        match
        and match["volume"] == canonical_volume
        and feat["mcu_hits"] >= minimum_hits
    ):
        return (
            f"whitespace-normalized match to thai_mcu volume {canonical_volume} "
            f"page {match['page']} ({feat['mcu_hits']} token hits) "
            f"without editorial headings"
        )
    return None


def classify_page(
    page: dict[str, Any],
    alignment: dict[str, Any] | None = None,
    canonical_volume: int = 9,
    scripture_pages: set[int] | None = None,
    canonical_hit_minimum: int = MIN_CANONICAL_TOKEN_HITS,
) -> dict[str, Any]:
    """Classify one extracted PDF page from text and alignment evidence."""
    text = page.get("text") or ""
    feat = _features(text, alignment)
    match = feat["mcu_match"]
    mcu_info = None
    if match:
        mcu_info = {
            "volume": match["volume"],
            "page": match["page"],
            "items": match["items"],
            "token_hits": match["token_hits"],
        }

    in_scripture_run = bool(
        scripture_pages and page.get("page") in scripture_pages and match and match["volume"] == canonical_volume
    )
    if not feat["text"]:
        category = BLANK
        reason = "no extracted text"
    elif in_scripture_run:
        category = CANONICAL
        reason = (
            f"ordered match to thai_mcu volume {canonical_volume} "
            f"page {match['page']} ({feat['mcu_hits']} token hits) "
            f"inside the scripture run"
        )
    else:
        checks = (
            (_is_toc, TOC),
            (_is_index, INDEX),
            (_is_other, OTHER),
            (_is_chart, CHART),
            (
                lambda feat, minimum=canonical_hit_minimum: _is_front_matter(feat, minimum),
                FRONT_MATTER,
            ),
            (
                lambda feat, volume=canonical_volume, minimum=canonical_hit_minimum: (
                    _is_canonical(feat, volume, minimum)
                ),
                CANONICAL,
            ),
        )
        category = OTHER
        reason = "no stronger content pattern matched"
        for checker, label in checks:
            evidence = checker(feat)
            if evidence:
                category = label
                reason = evidence
                break

    return {
        "pdf_page": page["page"],
        "category": category,
        "reason": reason,
        "characters": page.get("characters", feat["characters"]),
        "mcu_match": mcu_info,
    }


def classify_extracted_pages(
    pages: list[dict[str, Any]] | None = None,
    alignments: dict[int, dict[str, Any]] | None = None,
    canonical_volume: int = 9,
    *,
    use_scripture_run: bool = False,
    canonical_hit_minimum: int = MIN_CANONICAL_TOKEN_HITS,
) -> list[dict[str, Any]]:
    if pages is None:
        pages = load_extracted_pages()
    if alignments is None:
        alignments = load_alignment_results()
    scripture_pages = (
        ordered_scripture_pages(alignments, canonical_volume) if use_scripture_run else None
    )
    return [
        classify_page(
            page,
            alignments.get(page["page"]),
            canonical_volume=canonical_volume,
            scripture_pages=scripture_pages,
            canonical_hit_minimum=canonical_hit_minimum,
        )
        for page in pages
    ]


def group_classification_ranges(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse consecutive pages that share a category."""
    if not results:
        return []
    groups: list[dict[str, Any]] = []
    start = results[0]
    current = {
        "start_page": start["pdf_page"],
        "end_page": start["pdf_page"],
        "category": start["category"],
        "reasons": [start["reason"]],
        "mcu_matches": [start["mcu_match"]] if start["mcu_match"] else [],
        "page_count": 1,
    }
    for item in results[1:]:
        if item["category"] == current["category"]:
            current["end_page"] = item["pdf_page"]
            current["page_count"] += 1
            if item["reason"] not in current["reasons"]:
                current["reasons"].append(item["reason"])
            if item["mcu_match"]:
                current["mcu_matches"].append(item["mcu_match"])
            continue
        groups.append(current)
        current = {
            "start_page": item["pdf_page"],
            "end_page": item["pdf_page"],
            "category": item["category"],
            "reasons": [item["reason"]],
            "mcu_matches": [item["mcu_match"]] if item["mcu_match"] else [],
            "page_count": 1,
        }
    groups.append(current)
    return groups


def write_classification_report(
    results: list[dict[str, Any]],
    report_path: Path | None = None,
    json_path: Path | None = None,
) -> tuple[Path, Path]:
    report_path = report_path or DEFAULT_REPORT_PATH
    json_path = json_path or DEFAULT_JSON_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter(item["category"] for item in results)
    groups = group_classification_ranges(results)

    lines = [
        "=" * 100,
        "THAI MCU PDF PAGE CLASSIFICATION REPORT",
        "=" * 100,
        "",
        "Classification uses extracted page text plus existing thai_mcu alignment.",
        "Page-number ranges were not used as the classification rule.",
        "",
        "SUMMARY",
        "-" * 100,
        f"PDF pages classified: {len(results)}",
        f"canonical scripture: {counts[CANONICAL]} pages",
        f"front matter: {counts[FRONT_MATTER]} pages",
        f"TOC: {counts[TOC]} pages",
        f"index/reference: {counts[INDEX]} pages",
        f"blank: {counts[BLANK]} pages",
        f"other/unknown: {counts[OTHER]} pages",
        f"chart: {counts[CHART]} page" if counts[CHART] == 1 else f"chart: {counts[CHART]} pages",
        "",
        "GROUPED RANGES",
        "-" * 100,
    ]
    for group in groups:
        page_label = (
            f"PDF {group['start_page']}"
            if group["start_page"] == group["end_page"]
            else f"PDF {group['start_page']}–{group['end_page']}"
        )
        mcu = group["mcu_matches"]
        if mcu:
            first = mcu[0]
            last = mcu[-1]
            if first == last:
                mcu_label = (
                    f"MCU vol {first['volume']} p.{first['page']} "
                    f"items {first['items']}"
                )
            else:
                mcu_label = (
                    f"MCU vol {first['volume']} p.{first['page']}–{last['page']}"
                )
        else:
            mcu_label = "no MCU match"
        lines.append(
            f"{page_label} ({group['page_count']} page(s))  {group['category']}"
        )
        lines.append(f"  evidence: {group['reasons'][0]}")
        if len(group["reasons"]) > 1:
            for extra in group["reasons"][1:3]:
                lines.append(f"  also: {extra}")
        lines.append(f"  MCU: {mcu_label}")
        lines.append("")

    lines.extend(
        [
            "PAGE-BY-PAGE",
            "-" * 100,
            f"{'PDF':>5}  {'CATEGORY':<46}  {'MCU':<22}  EVIDENCE",
            "-" * 100,
        ]
    )
    for item in results:
        if item["mcu_match"]:
            mcu_label = (
                f"v{item['mcu_match']['volume']} p.{item['mcu_match']['page']} "
                f"[{item['mcu_match']['items']}]"
            )
        else:
            mcu_label = "-"
        lines.append(
            f"{item['pdf_page']:5d}  {item['category']:<46}  "
            f"{mcu_label:<22}  {item['reason']}"
        )

    lines.extend(["", "-" * 100, "End of report.", ""])
    report_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "method": "content features + existing whitespace-normalized MCU alignment",
        "pdf_pages": len(results),
        "counts": {
            "canonical scripture": counts[CANONICAL],
            "front matter": counts[FRONT_MATTER],
            "TOC": counts[TOC],
            "index/reference": counts[INDEX],
            "blank": counts[BLANK],
            "other/unknown": counts[OTHER],
        },
        "groups": groups,
        "results": results,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_path, json_path


if __name__ == "__main__":
    pages = load_extracted_pages(EXTRACTED_PAGES_PATH)
    results = classify_extracted_pages(pages)
    report_path, json_path = write_classification_report(results)
    counts = Counter(item["category"] for item in results)
    print(f"Classified {len(results)} PDF pages")
    for key in (CANONICAL, FRONT_MATTER, TOC, INDEX, BLANK, OTHER):
        print(f"{key}: {counts[key]}")
    print(f"Report: {report_path}")
    print(f"JSON: {json_path}")

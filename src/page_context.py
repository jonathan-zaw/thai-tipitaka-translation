"""Assemble an auditable context package for one extracted PDF page.

The package reads alignment artifacts that already exist. It does not
match pages, map Bilara ranges, or call a translation model.

Thai text of the requested PDF page is the source. Pāli and existing
English are supporting references. A local item range is not a printed
page: segments are supplied only when a page-level rule below can say
why they were selected.

Selection rules, in order:

1. Brace-derived ``pali_items`` on this page are the local items that
   open here. An item number that merely shares a pali_siam row is not
   opened. The next local item, and any unopened item on those rows, is
   withheld as later content.
2. An opened item that no other PDF page lists is included whole, with a
   warning that the artifacts still do not prove each segment is printed
   as its own sentence.
3. An opened item that also appears on another PDF page is not included
   whole. Its segments are split only where the Siam page token
   (``sya9.N``, propagated in reading order) falls on this page's
   retrieved pali pages and not on the other PDF pages. The rest is
   unresolved.
4. When the previous PDF page ends in a local item that this page does
   not open, that item can contribute a leading tail. The same Siam-page
   split selects the tail. Earlier segments of that item are withheld.
   A Siam page is coarser than a PDF page, so this tail is marked as
   uncertain at the first segments of that Siam page.
5. Segments that sit between item ranges, including headings the item
   map does not own, are included when the following item opens on this
   page. They are withheld when that following item is later content.
6. If that leading tail opens with the question already printed on the
   previous PDF page, the question prefix is context only. The cut is
   the first tail segment that closes a question. It is a comparison of
   the two Thai pages with the segment wording, not a stored segment map.
7. In a run of headings between items, only the last heading is a
   target-page reference. An earlier heading in the same run is
   structural context. A leading Bilara number such as ``2.1.`` is not
   text to reproduce.
8. A Pāli sentence repeated inside one local item is context only when
   the target page does not print that Pāli sentence. The Thai list is
   not given one copy of the sentence for each Pāli repeat.

Empty English is stored as null and is not a usable translation.
Context-only segments are not translation references.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from bilara_mapper import DEFAULT_BILARA_DIR, is_heading_id
from bilara_volumes import VOLUME_9
from dtipitaka_search import PROJECT_ROOT


OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
EXTRACTED_PAGES_PATH = OUTPUT_DIR / "extracted_pages.json"
CLASSIFICATION_PATH = OUTPUT_DIR / "page_classification.json"
PAGE_ALIGNMENT_PATH = OUTPUT_DIR / "page_alignment.json"
THAI_PALI_ALIGNMENT_PATH = OUTPUT_DIR / "thai_pali_alignment.json"
BILARA_MAPPING_PATH = OUTPUT_DIR / "volume9_bilara_mapping.json"
CONTEXT_TESTS_DIR = OUTPUT_DIR / "context_tests"

CANONICAL = "canonical scripture"
NEIGHBOR_NOTE = (
    "Context from another printed page. It may clarify a fragment on the "
    "target page. It is not target-page source and must not be translated "
    "as part of this page."
)


@dataclass(frozen=True)
class CatalogSegment:
    index: int
    segment_id: str
    pali: str
    english: str
    references: str
    sya_page: int | None


@dataclass(frozen=True)
class ContextSources:
    """Artifacts already produced by the alignment pipeline."""

    extracted_by_page: Mapping[int, str]
    classification_by_page: Mapping[int, dict[str, Any]]
    alignment_by_page: Mapping[int, dict[str, Any]]
    thai_pali_by_page: Mapping[int, dict[str, Any]]
    mapping_by_item: Mapping[int, dict[str, Any]]
    segments: tuple[CatalogSegment, ...]
    source_labels: Mapping[str, str]


def default_context_path(pdf_page: int) -> Path:
    return CONTEXT_TESTS_DIR / f"page_{pdf_page:04d}" / "context.json"


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _by_pdf_page(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    for record in payload["results"]:
        if record.get("pdf_page") is None:
            continue
        found[int(record["pdf_page"])] = record
    return found


def _sya_token(references: str, volume=VOLUME_9) -> int | None:
    """Return the Siam page from one reference string, if it names one."""
    code = volume.page_reference.edition_code
    edition_volume = volume.page_reference.edition_volume
    pattern = re.compile(rf"{re.escape(code)}(\d+)\.(\d+)$")
    found: int | None = None
    for part in (piece.strip() for piece in references.split(",") if piece.strip()):
        match = pattern.fullmatch(part)
        if match and int(match.group(1)) == edition_volume:
            found = int(match.group(2))
    return found


def load_segment_catalog(
    bilara_dir: Path | None = None,
    volume=VOLUME_9,
) -> tuple[CatalogSegment, ...]:
    """Read Bilara root, English, and page references in document order.

    A segment with no Siam token keeps the previous token. That is the
    same page-window convention the mapper already documents. This
    function does not choose item ranges.
    """
    root_dir = bilara_dir if bilara_dir is not None else DEFAULT_BILARA_DIR
    segments: list[CatalogSegment] = []
    current_sya: int | None = None
    for document in volume.documents:
        root = _load_json(root_dir / document.root_path)
        english = (
            {}
            if document.translation_path is None
            else _load_json(root_dir / document.translation_path)
        )
        reference = _load_json(root_dir / document.reference_path)
        for segment_id, pali in root.items():
            references = "" if reference.get(segment_id) is None else str(reference.get(segment_id))
            token = _sya_token(references, volume)
            if token is not None:
                current_sya = token
            raw_english = english.get(segment_id, "")
            segments.append(
                CatalogSegment(
                    index=len(segments),
                    segment_id=str(segment_id),
                    pali="" if pali is None else str(pali),
                    english="" if raw_english is None else str(raw_english),
                    references=references,
                    sya_page=current_sya,
                )
            )
    return tuple(segments)


def load_context_sources(
    *,
    extracted_path: Path = EXTRACTED_PAGES_PATH,
    classification_path: Path = CLASSIFICATION_PATH,
    alignment_path: Path = PAGE_ALIGNMENT_PATH,
    thai_pali_path: Path = THAI_PALI_ALIGNMENT_PATH,
    mapping_path: Path = BILARA_MAPPING_PATH,
    bilara_dir: Path | None = None,
    volume=VOLUME_9,
) -> ContextSources:
    """Load existing JSON artifacts. Nothing is written."""
    extracted = _load_json(extracted_path)
    classification = _load_json(classification_path)
    alignment = _load_json(alignment_path)
    thai_pali = _load_json(thai_pali_path)
    mapping = _load_json(mapping_path)
    records = {
        int(record["item"]): record
        for record in mapping["records"]
        if record.get("item") is not None
    }
    return ContextSources(
        extracted_by_page={int(page["page"]): page.get("text") or "" for page in extracted},
        classification_by_page=_by_pdf_page(classification),
        alignment_by_page=_by_pdf_page(alignment),
        thai_pali_by_page=_by_pdf_page(thai_pali),
        mapping_by_item=records,
        segments=load_segment_catalog(bilara_dir, volume),
        source_labels={
            "extracted_pages": str(extracted_path.relative_to(PROJECT_ROOT)),
            "page_classification": str(classification_path.relative_to(PROJECT_ROOT)),
            "page_alignment": str(alignment_path.relative_to(PROJECT_ROOT)),
            "thai_pali_alignment": str(thai_pali_path.relative_to(PROJECT_ROOT)),
            "bilara_mapping": str(mapping_path.relative_to(PROJECT_ROOT)),
            "bilara_dir": str((bilara_dir or DEFAULT_BILARA_DIR).relative_to(PROJECT_ROOT)),
        },
    )


def _warning(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _item_numbers(value: str | None) -> list[int]:
    if not value:
        return []
    numbers: list[int] = []
    for piece in str(value).replace(",", " ").split():
        if piece.isdigit():
            numbers.append(int(piece))
    return numbers


def _row_items(record: Mapping[str, Any] | None) -> list[int]:
    if not record:
        return []
    found: list[int] = []
    for row in record.get("pali_rows") or []:
        for number in _item_numbers(str(row.get("items") or "")):
            if number not in found:
                found.append(number)
    return found


def _pali_pages(record: Mapping[str, Any] | None) -> set[int]:
    if not record:
        return set()
    pages = record.get("pali_pages")
    if pages:
        return {int(page) for page in pages}
    return {int(row["page"]) for row in record.get("pali_rows") or [] if row.get("page") is not None}


def _neighbor(extracted: Mapping[int, str], pdf_page: int, offset: int) -> dict[str, Any] | None:
    other = pdf_page + offset
    if other not in extracted:
        return None
    return {
        "pdf_page": other,
        "role": "context_not_source",
        "thai": extracted[other],
        "note": NEIGHBOR_NOTE,
    }


def _english_fields(english: str) -> dict[str, Any]:
    usable = bool(english.strip())
    return {
        "english": english.strip() if usable else None,
        "english_usable": usable,
    }


def _reference(
    segment: CatalogSegment,
    *,
    local_item: int | None,
    role: str,
    reason: str,
    certainty: str,
) -> dict[str, Any]:
    return {
        "id": segment.segment_id,
        "local_item": local_item,
        "role": role,
        "reason": reason,
        "certainty": certainty,
        "sya_page": segment.sya_page,
        "heading": is_heading_id(segment.segment_id),
        "pali": segment.pali.strip(),
        **_english_fields(segment.english),
    }


def _record_ids(record: Mapping[str, Any] | None) -> list[str]:
    if not record or record.get("status") != "mapped":
        return []
    return [str(segment_id) for segment_id in record.get("bilara_ids") or []]


def _pages_listing_item(
    thai_pali_by_page: Mapping[int, Mapping[str, Any]],
    item: int,
) -> list[Mapping[str, Any]]:
    return [
        record
        for _, record in sorted(thai_pali_by_page.items())
        if item in (record.get("pali_items") or [])
    ]


_QUESTION_END_RE = re.compile(r"\?\s*[\"“”‘’']*$")
_HEADING_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)*\.)\s+")
_PALI_FOLD_RE = re.compile(r"[^a-zāīūṅñṭḍṇḷṃ]")


def _homes(placements: "_Placements") -> dict[str, dict[str, dict[str, Any]]]:
    return {
        "included": placements.included,
        "context_only": placements.context_only,
        "unresolved": placements.unresolved,
        "withheld": placements.withheld,
    }


def _fold_pali(text: str) -> str:
    return _PALI_FOLD_RE.sub("", text.lower())


def _closes_question(reference: Mapping[str, Any]) -> bool:
    for key in ("english", "pali"):
        if _QUESTION_END_RE.search((reference.get(key) or "").strip()):
            return True
    return False


def _previous_page_prints_the_question(previous: str, current: str) -> bool:
    """True when the previous Thai page holds a question this page does not repeat."""
    if not previous:
        return False
    if "หรือว่า" in previous and "หรือว่า" not in current:
        return True
    return "?" in previous and "?" not in current


class _Placements:
    def __init__(self) -> None:
        self.included: dict[str, dict[str, Any]] = {}
        self.context_only: dict[str, dict[str, Any]] = {}
        self.unresolved: dict[str, dict[str, Any]] = {}
        self.withheld: dict[str, dict[str, Any]] = {}
        self.warnings: list[dict[str, str]] = []

    def add(self, bucket: str, reference: dict[str, Any]) -> None:
        segment_id = reference["id"]
        homes = _homes(self)
        for name, found in homes.items():
            if segment_id in found and name != bucket:
                previous = found.pop(segment_id)
                reference = {
                    **reference,
                    "role": "conflicting_page_rules",
                    "reason": (
                        f"Rules disagreed: {previous['reason']} / {reference['reason']}"
                    ),
                    "certainty": "unresolved",
                }
                self.unresolved[segment_id] = reference
                self.warnings.append(
                    _warning(
                        "conflicting_segment_placement",
                        f"{segment_id} matched more than one page rule and was left unresolved.",
                    )
                )
                return
        homes[bucket][segment_id] = reference

    def relocate(self, segment_id: str, bucket: str, **fields: Any) -> None:
        homes = _homes(self)
        found: dict[str, Any] | None = None
        for table in homes.values():
            if segment_id in table:
                found = table.pop(segment_id)
                break
        if found is None:
            return
        found.update(fields)
        homes[bucket][segment_id] = found


def _place_segments(
    placements: _Placements,
    segments: Iterable[CatalogSegment],
    *,
    bucket: str,
    local_item: int | None,
    role: str,
    reason: str,
    certainty: str,
) -> None:
    for segment in segments:
        placements.add(
            bucket,
            _reference(
                segment,
                local_item=local_item,
                role=role,
                reason=reason,
                certainty=certainty,
            ),
        )


def _split_by_sya_page(
    placements: _Placements,
    segments: list[CatalogSegment],
    *,
    local_item: int,
    this_pages: set[int],
    other_pages: set[int],
    included_role: str,
    included_reason: str,
) -> None:
    """Split one item where Siam page tokens distinguish PDF pages.

    Segments on a Siam page retrieved for more than one PDF page stay
    unresolved. The artifact does not say which lines of that edition
    page fall on which PDF page.
    """
    only_here = this_pages - other_pages
    only_elsewhere = other_pages - this_pages
    shared = this_pages & other_pages
    here: list[CatalogSegment] = []
    elsewhere: list[CatalogSegment] = []
    unknown: list[CatalogSegment] = []
    for segment in segments:
        if segment.sya_page in only_here:
            here.append(segment)
        elif segment.sya_page in only_elsewhere:
            elsewhere.append(segment)
        else:
            unknown.append(segment)
    _place_segments(
        placements,
        here,
        bucket="included",
        local_item=local_item,
        role=included_role,
        reason=included_reason,
        certainty="sya_page_overlap",
    )
    _place_segments(
        placements,
        elsewhere,
        bucket="withheld",
        local_item=local_item,
        role="earlier_or_later_part_of_same_item",
        reason=(
            f"Local item {local_item} continues across PDF pages. "
            f"These segments carry Siam page {sorted(only_elsewhere)}, "
            "which this PDF page's alignment does not retrieve."
        ),
        certainty="sya_page_overlap",
    )
    if unknown:
        _place_segments(
            placements,
            unknown,
            bucket="unresolved",
            local_item=local_item,
            role="page_boundary_unresolved",
            reason=(
                f"Local item {local_item} spans more than one PDF page, and "
                "these segments do not fall on a Siam page that belongs to "
                "only one of those PDF pages. "
                f"Shared Siam pages: {sorted(shared) or 'none'}."
            ),
            certainty="unresolved",
        )
        placements.warnings.append(
            _warning(
                "segment_page_boundary_unresolved",
                f"Local item {local_item} crosses PDF pages. "
                f"{len(unknown)} segments were left unresolved rather than assigned to this page.",
            )
        )
    if here:
        placements.warnings.append(
            _warning(
                "sya_page_coarser_than_pdf_page",
                f"Segments of local item {local_item} were included from Siam page "
                f"{sorted(only_here)} because that page is retrieved for this PDF page "
                "and not for the item's other PDF pages. A Siam page can begin on the "
                "previous PDF page. The artifacts have no segment-to-PDF-line map, so "
                "the first segments of that Siam page may belong to the previous page.",
            )
        )


def _mark_unprinted_numbering(reference: dict[str, Any]) -> None:
    match = _HEADING_NUMBER_RE.match(reference.get("pali") or "")
    if not match:
        return
    reference["bilara_numbering_not_printed"] = match.group(1)
    reference["reproduce_bilara_numbering"] = False


def _refine_printed_page(
    placements: _Placements,
    *,
    target_thai: str,
    previous_thai: str,
    by_id: Mapping[str, CatalogSegment],
) -> None:
    """Move references that the printed page does not ask the model to translate.

    These cuts compare Thai text with segment wording. They do not add a
    segment-to-PDF-page field and they do not claim the alignment data
    stores one.
    """
    _move_question_already_printed(placements, target_thai, previous_thai, by_id)
    _move_broader_headings(placements, by_id)
    _move_repeated_refrains(placements, target_thai)


def _move_question_already_printed(
    placements: _Placements,
    target_thai: str,
    previous_thai: str,
    by_id: Mapping[str, CatalogSegment],
) -> None:
    if not _previous_page_prints_the_question(previous_thai, target_thai):
        return
    tail = sorted(
        (
            reference
            for reference in placements.included.values()
            if reference["role"] == "leading_tail_of_previous_item"
        ),
        key=lambda reference: by_id[reference["id"]].index,
    )
    cut: int | None = None
    for index, reference in enumerate(tail):
        if _closes_question(reference):
            cut = index
            break
    if cut is None:
        return
    reason = (
        "The previous PDF page already prints the question these segments "
        "belong to, and this page does not repeat that question. They stay "
        "available as previous-page context. This cut compares the printed "
        "pages with the segment wording. The alignment data does not store "
        "this segment boundary."
    )
    for reference in tail[: cut + 1]:
        placements.relocate(
            reference["id"],
            "context_only",
            role="previous_page_question",
            reason=reason,
            certainty="text_comparison_not_alignment_record",
            alignment_segment_page_stored=False,
        )
    kept_reason = (
        "Kept from the Siam-page tail after the question already printed on "
        "the previous page. The following segments are the reply and the "
        "paragraph that continue on this page. The alignment data does not "
        "store this boundary."
    )
    for reference in tail[cut + 1 :]:
        current = placements.included.get(reference["id"])
        if current is None:
            continue
        current["reason"] = kept_reason
        current["alignment_segment_page_stored"] = False
    placements.warnings.append(
        _warning(
            "question_cut_is_not_an_alignment_field",
            "The leading tail was split where the previous page's question ends. "
            "That split is a text comparison, not a segment page stored by the aligner.",
        )
    )


def _move_broader_headings(
    placements: _Placements,
    by_id: Mapping[str, CatalogSegment],
) -> None:
    headings = sorted(
        (
            reference
            for reference in placements.included.values()
            if reference["role"] == "between_item_ranges" and reference["heading"]
        ),
        key=lambda reference: by_id[reference["id"]].index,
    )
    runs: list[list[dict[str, Any]]] = []
    for reference in headings:
        if (
            not runs
            or by_id[reference["id"]].index != by_id[runs[-1][-1]["id"]].index + 1
        ):
            runs.append([reference])
        else:
            runs[-1].append(reference)
    for run in runs:
        for reference in run[:-1]:
            placements.relocate(
                reference["id"],
                "context_only",
                role="broader_heading_not_printed",
                reason=(
                    "This heading is the broader section before a more specific "
                    "heading in the same gap. It is structural context. It is not "
                    "a line the target page prints, and its Bilara number is not "
                    "text to translate."
                ),
                certainty="between_mapped_ranges",
                reproduce_bilara_numbering=False,
            )
            _mark_unprinted_numbering(placements.context_only[reference["id"]])
        kept = placements.included.get(run[-1]["id"])
        if kept is None:
            continue
        _mark_unprinted_numbering(kept)
        kept["reason"] = (
            "Supporting reference for the heading printed on this page. "
            "The segment sits between item ranges, immediately before the item "
            "that opens here. Any leading Bilara number is not printed and "
            "must not be added to the translation."
        )


def _move_repeated_refrains(placements: _Placements, target_thai: str) -> None:
    """Identical Pāli sentences inside one item are not extra printed lines."""
    if "อิติ วา หิ" in target_thai:
        return
    by_item: dict[int, list[dict[str, Any]]] = {}
    for reference in placements.included.values():
        item = reference.get("local_item")
        if not isinstance(item, int):
            continue
        if reference["role"] not in {
            "item_opened_on_this_page",
            "part_of_item_opened_on_this_page",
        }:
            continue
        by_item.setdefault(item, []).append(reference)
    for references in by_item.values():
        counts: dict[str, int] = {}
        for reference in references:
            folded = _fold_pali(reference.get("pali") or "")
            if folded:
                counts[folded] = counts.get(folded, 0) + 1
        for reference in references:
            folded = _fold_pali(reference.get("pali") or "")
            if not folded or counts.get(folded, 0) < 2:
                continue
            placements.relocate(
                reference["id"],
                "context_only",
                role="repeated_pali_refrain",
                reason=(
                    "This Pāli sentence is repeated inside the local item. "
                    "The target Thai page does not print that Pāli sentence "
                    "after each numbered item. It is context for the list, "
                    "not a sentence the translation should reproduce."
                ),
                certainty="repeated_formula_not_a_printed_sentence",
                alignment_segment_page_stored=False,
            )
    if any(reference["role"] == "repeated_pali_refrain" for reference in placements.context_only.values()):
        placements.warnings.append(
            _warning(
                "repeated_refrain_not_printed",
                "Identical Pāli sentences inside a local item were kept as context only. "
                "They are not target-page sentences to translate.",
            )
        )


def _gap_before(
    item: int,
    mapping_by_item: Mapping[int, Mapping[str, Any]],
    segments: tuple[CatalogSegment, ...],
    by_id: Mapping[str, CatalogSegment],
    owned: set[str],
) -> list[CatalogSegment]:
    """Segments in reading order between the previous mapped item and this one."""
    if item not in mapping_by_item or item - 1 not in mapping_by_item:
        return []
    previous_ids = _record_ids(mapping_by_item[item - 1])
    current_ids = _record_ids(mapping_by_item[item])
    if not previous_ids or not current_ids:
        return []
    if previous_ids[-1] not in by_id or current_ids[0] not in by_id:
        return []
    start = by_id[previous_ids[-1]].index + 1
    end = by_id[current_ids[0]].index
    return [
        segment
        for segment in segments
        if start <= segment.index < end and segment.segment_id not in owned
    ]


def _select_references(
    pdf_page: int,
    thai_pali: Mapping[str, Any] | None,
    sources: ContextSources,
    warnings: list[dict[str, str]],
    *,
    target_thai: str,
    previous_thai: str,
) -> dict[str, Any]:
    by_id = {segment.segment_id: segment for segment in sources.segments}
    owned = {
        segment_id
        for record in sources.mapping_by_item.values()
        for segment_id in _record_ids(record)
    }
    placements = _Placements()
    opened = [int(item) for item in (thai_pali or {}).get("pali_items") or []]
    brace_source = None if thai_pali is None else thai_pali.get("brace_source")
    if brace_source != "page":
        opened_here: list[int] = []
    else:
        opened_here = opened

    def segments_of(item: int) -> list[CatalogSegment] | None:
        record = sources.mapping_by_item.get(item)
        if record is None:
            warnings.append(
                _warning(
                    "missing_bilara_item",
                    f"Local item {item} is not in the Bilara mapping artifact.",
                )
            )
            return None
        if record.get("status") != "mapped" or not _record_ids(record):
            warnings.append(
                _warning(
                    "unmapped_local_item",
                    f"Local item {item} has no Bilara range in the mapping artifact.",
                )
            )
            return None
        missing = [segment_id for segment_id in _record_ids(record) if segment_id not in by_id]
        if missing:
            warnings.append(
                _warning(
                    "segment_missing_from_catalog",
                    f"Local item {item} names segments that are not in the Bilara files: "
                    + ", ".join(missing),
                )
            )
        return [by_id[segment_id] for segment_id in _record_ids(record) if segment_id in by_id]

    for item in opened_here:
        segments = segments_of(item)
        if not segments:
            continue
        listings = _pages_listing_item(sources.thai_pali_by_page, item)
        other_pages = {
            page
            for record in listings
            if int(record["pdf_page"]) != pdf_page
            for page in _pali_pages(record)
        }
        if not other_pages:
            _place_segments(
                placements,
                segments,
                bucket="included",
                local_item=item,
                role="item_opened_on_this_page",
                reason=(
                    f"Local item {item} opens on this PDF page "
                    f"(brace source {brace_source}) and no other PDF page lists it. "
                    "The whole stored Bilara range is attached at item level."
                ),
                certainty="item_confined_to_this_pdf_page",
            )
            warnings.append(
                _warning(
                    "item_range_not_verified_sentence_by_sentence",
                    f"Local item {item} is confined to this PDF page in the alignment "
                    "artifacts. Each of its Bilara segments is included with that "
                    "item-level scope. The artifacts do not prove that every segment "
                    "is printed as a separate sentence.",
                )
            )
            continue
        _split_by_sya_page(
            placements,
            segments,
            local_item=item,
            this_pages=_pali_pages(thai_pali),
            other_pages=other_pages,
            included_role="part_of_item_opened_on_this_page",
            included_reason=(
                f"Local item {item} opens on this PDF page and continues elsewhere. "
                "Only segments whose Siam page is retrieved for this page alone are included."
            ),
        )

    if brace_source == "previous_page" and opened:
        for item in opened:
            segments = segments_of(item)
            if not segments:
                continue
            other_pages = {
                page
                for record in _pages_listing_item(sources.thai_pali_by_page, item)
                if int(record["pdf_page"]) != pdf_page
                for page in _pali_pages(record)
            }
            _split_by_sya_page(
                placements,
                segments,
                local_item=item,
                this_pages=_pali_pages(thai_pali),
                other_pages=other_pages,
                included_role="continuation_of_previous_item",
                included_reason=(
                    f"This PDF page has no new brace and continues local item {item}. "
                    "Segments are included only where the Siam page is unique to this page."
                ),
            )

    previous_item = _previous_open_item(pdf_page, sources.thai_pali_by_page)
    if previous_item is not None and previous_item not in opened:
        segments = segments_of(previous_item)
        if segments:
            other_pages = {
                page
                for record in _pages_listing_item(sources.thai_pali_by_page, previous_item)
                for page in _pali_pages(record)
            }
            _split_by_sya_page(
                placements,
                segments,
                local_item=previous_item,
                this_pages=_pali_pages(thai_pali),
                other_pages=other_pages,
                included_role="leading_tail_of_previous_item",
                included_reason=(
                    f"Local item {previous_item} is the item still open on the previous "
                    "PDF page. This page does not open it. Segments whose Siam page is "
                    "retrieved for this page, and not for the earlier pages of that item, "
                    "are the leading tail."
                ),
            )

    later_items = _later_item_numbers(opened_here, _row_items(thai_pali), sources.mapping_by_item)
    for item in opened_here:
        gap = _gap_before(item, sources.mapping_by_item, sources.segments, by_id, owned)
        _place_segments(
            placements,
            gap,
            bucket="included",
            local_item=None,
            role="between_item_ranges",
            reason=(
                f"These segments sit between mapped item ranges, immediately before "
                f"local item {item}, which opens on this page. They are not dropped "
                "for being outside an item range."
            ),
            certainty="between_mapped_ranges",
        )
    for item in later_items:
        segments = segments_of(item)
        if segments:
            _place_segments(
                placements,
                segments,
                bucket="withheld",
                local_item=item,
                role="subsequent_item",
                reason=(
                    f"Local item {item} is not a brace opened on this page. "
                    "It is the following item, or it appears only because a pali_siam "
                    "row also contains an item this page does open."
                ),
                certainty="not_opened_on_this_page",
            )
        gap = _gap_before(item, sources.mapping_by_item, sources.segments, by_id, owned)
        _place_segments(
            placements,
            gap,
            bucket="withheld",
            local_item=None,
            role="heading_of_subsequent_item",
            reason=f"These between-range segments introduce local item {item}, which is not on this page.",
            certainty="not_opened_on_this_page",
        )

    _refine_printed_page(
        placements,
        target_thai=target_thai,
        previous_thai=previous_thai,
        by_id=by_id,
    )
    warnings.extend(placements.warnings)

    def in_reading_order(references: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(references.values(), key=lambda reference: by_id[reference["id"]].index)

    return {
        "included": in_reading_order(placements.included),
        "context_only": in_reading_order(placements.context_only),
        "unresolved": in_reading_order(placements.unresolved),
        "withheld": in_reading_order(placements.withheld),
    }


def _previous_open_item(
    pdf_page: int,
    thai_pali_by_page: Mapping[int, Mapping[str, Any]],
) -> int | None:
    earlier = [page for page in thai_pali_by_page if page < pdf_page]
    if not earlier:
        return None
    record = thai_pali_by_page[max(earlier)]
    items = [int(item) for item in record.get("pali_items") or []]
    if not items:
        return None
    return items[-1]


def _later_item_numbers(
    opened_here: list[int],
    row_items: list[int],
    mapping_by_item: Mapping[int, Mapping[str, Any]],
) -> list[int]:
    later: list[int] = []
    for number in row_items:
        if number not in opened_here and number not in later:
            later.append(number)
    if opened_here:
        following = max(opened_here) + 1
        if following in mapping_by_item and following not in opened_here and following not in later:
            later.append(following)
    return later


def _alignment_block(
    classification: Mapping[str, Any] | None,
    alignment: Mapping[str, Any] | None,
    thai_pali: Mapping[str, Any] | None,
) -> dict[str, Any]:
    match = None if classification is None else classification.get("mcu_match")
    return {
        "classification": None
        if classification is None
        else {
            "category": classification.get("category"),
            "reason": classification.get("reason"),
            "mcu_match": match,
        },
        "page_alignment_status": None if alignment is None else alignment.get("status"),
        "page_alignment_matches": [] if alignment is None else list(alignment.get("matches") or []),
        "thai_mcu": None
        if thai_pali is None
        else {
            "volume": thai_pali.get("thai_volume"),
            "page": thai_pali.get("thai_page"),
            "items": thai_pali.get("thai_items"),
            "thai_brackets": list(thai_pali.get("thai_brackets") or []),
            "brace_numbers_raw": list(thai_pali.get("brace_numbers_raw") or []),
            "brace_source": thai_pali.get("brace_source"),
            "note": (
                "thai_brackets are printed Thai [N] paragraph numbers. "
                "brace_numbers_raw are Thai MCU {N} item markers. They are different series."
            ),
        },
        "pali_items_on_page": [] if thai_pali is None else list(thai_pali.get("pali_items") or []),
        "pali_pages": sorted(_pali_pages(thai_pali)),
        "pali_row_items": _row_items(thai_pali),
        "pali_row_items_not_opened": [
            number
            for number in _row_items(thai_pali)
            if number not in (set() if thai_pali is None else set(thai_pali.get("pali_items") or []))
        ],
    }


def build_page_context(
    pdf_page: int,
    *,
    sources: ContextSources | None = None,
) -> dict[str, Any]:
    """Build one page's context package. Does not write or translate."""
    loaded = sources if sources is not None else load_context_sources()
    warnings: list[dict[str, str]] = []
    thai = loaded.extracted_by_page.get(pdf_page)
    if thai is None:
        warnings.append(
            _warning(
                "missing_extracted_page",
                f"PDF page {pdf_page} is not in the extracted-pages artifact.",
            )
        )
        thai = ""
    classification = loaded.classification_by_page.get(pdf_page)
    alignment = loaded.alignment_by_page.get(pdf_page)
    thai_pali = loaded.thai_pali_by_page.get(pdf_page)
    if classification is None:
        warnings.append(
            _warning(
                "missing_classification",
                f"PDF page {pdf_page} has no classification record.",
            )
        )
    if alignment is None:
        warnings.append(
            _warning(
                "missing_page_alignment",
                f"PDF page {pdf_page} has no page-alignment record.",
            )
        )
    elif alignment.get("status") == "unmatched":
        warnings.append(
            _warning(
                "unmatched_page",
                "Page alignment did not match this page to a Thai MCU page. No Bilara range was inferred.",
            )
        )
    elif alignment.get("status") == "empty":
        warnings.append(_warning("empty_page", "The extracted page has no text."))
    matches = [] if alignment is None else list(alignment.get("matches") or [])
    if len(matches) > 1:
        warnings.append(
            _warning(
                "multiple_mcu_matches",
                "Page alignment kept more than one Thai MCU row. "
                "Pāli items come only from the brace-derived thai_pali record, not from the extra rows.",
            )
        )
    category = None if classification is None else classification.get("category")
    canonical = category == CANONICAL
    if not canonical:
        warnings.append(
            _warning(
                "not_canonical_no_bilara",
                "This page is not classified as canonical scripture. "
                "Bilara and local Pāli references are left empty rather than guessed.",
            )
        )
        references = {"included": [], "context_only": [], "unresolved": [], "withheld": []}
    elif thai_pali is None:
        warnings.append(
            _warning(
                "missing_pali_alignment",
                "This canonical page has no Thai-to-Pāli alignment record. No Bilara segments were invented.",
            )
        )
        references = {"included": [], "context_only": [], "unresolved": [], "withheld": []}
    else:
        previous = loaded.extracted_by_page.get(pdf_page - 1, "")
        references = _select_references(
            pdf_page,
            thai_pali,
            loaded,
            warnings,
            target_thai=thai,
            previous_thai=previous,
        )
        leaked = _alignment_block(classification, alignment, thai_pali)["pali_row_items_not_opened"]
        if leaked:
            warnings.append(
                _warning(
                    "pali_row_contains_unopened_item",
                    "A pali_siam row retrieved for this page also contains local item(s) "
                    + ", ".join(str(number) for number in leaked)
                    + ". Those items are withheld. A shared database row is not page membership.",
                )
            )

    first_line = next((line.strip() for line in thai.splitlines() if line.strip()), "")
    if first_line.endswith("]") and not first_line.startswith("["):
        warnings.append(
            _warning(
                "title_fragment",
                f"The target page begins with {first_line!r}. "
                "The opening of that title is on another page and is neighbor context only.",
            )
        )

    usable = [
        reference["id"]
        for reference in references["included"]
        if reference["english_usable"]
    ]
    return {
        "pdf_page": pdf_page,
        "context_status": "missing_page" if pdf_page not in loaded.extracted_by_page else "ready_for_inspection",
        "authority": {
            "target_page_thai": "authoritative_source",
            "pali_and_english_references": "supporting_only",
            "neighbor_pages": "context_not_source",
        },
        "for_a_future_model": {
            "translate_this": "source.thai",
            "supporting_references": "references.included",
            "usable_english_reference_ids": usable,
            "do_not_treat_as_target_source": [
                "neighbor_context",
                "references.context_only",
                "references.withheld",
                "references.unresolved",
            ],
        },
        "source": {
            "role": "target_page_source",
            "thai": thai,
        },
        "neighbor_context": {
            "previous_page": _neighbor(loaded.extracted_by_page, pdf_page, -1),
            "next_page": _neighbor(loaded.extracted_by_page, pdf_page, 1),
        },
        "alignment": _alignment_block(classification, alignment, thai_pali),
        "references": references,
        "usable_english_reference_ids": usable,
        "alignment_stores_segment_to_pdf_page": False,
        "warnings": warnings,
        "selection_rules": [
            "Thai text of this PDF page is the only translation source.",
            "Printed Thai [N] markers and MCU {N} item markers are different series.",
            "A local Pāli item listed on more than one PDF page is not copied in full.",
            "A Siam edition page token is only a coarse overlap test, not a PDF line boundary.",
            "A question already printed on the previous page is context only. That cut is a text comparison, not an alignment field.",
            "Only the last heading in a between-item run is a target-page reference. Its Bilara number is not printed text.",
            "A Pāli sentence repeated inside one local item is context only when this page does not print it.",
            "Empty English reference text is not a usable translation.",
            "Context-only references are not sentences the model is expected to translate.",
        ],
        "limitations": [
            "Python context selection does not prove that a segment is printed on this page.",
            "The alignment artifacts do not store a segment-to-PDF-page map.",
            "The question cut, the broader heading, and the repeated refrain are text comparisons.",
        ],
        "sources": dict(loaded.source_labels),
    }


def write_page_context(
    pdf_page: int,
    path: Path | None = None,
    *,
    sources: ContextSources | None = None,
    replace: bool = False,
) -> Path:
    """Write one context file. Refuse to replace a file unless replace is set."""
    destination = path if path is not None else default_context_path(pdf_page)
    if destination.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite existing context file: {destination}")
    if destination.exists() and replace:
        backup = destination.with_name(destination.name + ".bak")
        if not backup.exists():
            backup.write_bytes(destination.read_bytes())
    payload = build_page_context(pdf_page, sources=sources)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Write one PDF page context package.")
    parser.add_argument("--page", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = write_page_context(args.page, args.output, replace=True)
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

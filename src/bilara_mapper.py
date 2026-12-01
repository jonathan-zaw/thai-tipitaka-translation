"""Map local Siam Pāli items to Bilara segment ranges and a translation.

Range rule, checked on the registered ``sya-9`` spec:

    local [N] … [N+1]
        → inclusive Bilara body-segment range
        → the same segment ids in the configured translation

Item N is a span of text, not Bilara segment N. A printed page is only
a window (for sya-9, tokens such as sya9.N) that limits the exact
Thai-script to Roman-script match. English is copied by identical
segment id. An empty English string means the Pāli segment is mapped
and no English reference exists for it.

Other volumes are mapped by passing their ``VolumeMappingSpec``. They
are not inferred from the volume number.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from bilara_volumes import (
    MatchParameters,
    VolumeMappingSpec,
    VolumeRef,
    resolve_mapping_spec,
)
from dtipitaka_search import PROJECT_ROOT
from pali_romanizer import normalize_roman_pali, normalize_thai_pali
from pali_search import connect_pali_siam, parse_items


DEFAULT_BILARA_DIR = PROJECT_ROOT / "data" / "bilara"

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
BRACKET_RE = re.compile(r"\[([๐-๙]+)\]")
PAGE_MARK_RE = re.compile(r"<<<PAGE (\d+)>>>")
HEADING_RE = re.compile(r":0(?:\.|$)|:\d+\.0(?:\.|$)")
NIṬṬHITA_RE = re.compile(r"ni(?:ṭṭ|tt)hit(?:am|o|ā)")
PE_ONLY_RE = re.compile(r"^\.*pe\.*$")
PE_ABBREVIATION_RE = re.compile(r"…+\s*pe|pe\s*…+", re.IGNORECASE)


@dataclass(frozen=True)
class LocalItem:
    volume: int
    item: int
    pages: tuple[int, ...]
    text: str
    start_page: int


@dataclass(frozen=True)
class BilaraSegment:
    index: int
    segment_id: str
    sutta_uid: str
    pali: str
    english: str
    references: str
    normalized: str


@dataclass
class BilaraIndex:
    """Segments for one mapping spec, in document reading order.

    ``page_starts`` maps ``(edition volume, printed page)`` to the segment
    index of the reference token. ``sya_page_starts`` is that same
    dictionary under the name already used by the volume 9 tests.
    ``page_tokens`` keeps every printed-page token in reading order.
    Several page numbers can sit on one segment; later segments on that
    page stay inside the page until a token on a later segment.
    """

    segments: list[BilaraSegment]
    page_starts: dict[tuple[int, int], int]
    page_edition_code: str
    page_edition_volume: int
    match: MatchParameters
    page_tokens: list[tuple[int, int]] = field(default_factory=list)
    by_id: dict[str, BilaraSegment] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_id = {segment.segment_id: segment for segment in self.segments}
        self.sya_page_starts = self.page_starts


def _read_json(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return {str(key): "" if value is None else str(value) for key, value in payload.items()}


def _reference_page_re(edition_code: str) -> re.Pattern[str]:
    return re.compile(rf"{re.escape(edition_code)}(\d+)\.(\d+)$")


def _pali_siam_volume(volume: VolumeRef) -> int:
    """pali_siam volume for a spec or registered id.

    A bare integer is the database volume itself. It does not select a
    Bilara collection; ``load_bilara_index`` does that.
    """
    if isinstance(volume, bool):
        raise TypeError(f"Expected a volume id, got {volume!r}")
    if isinstance(volume, int):
        return volume
    return resolve_mapping_spec(volume).local_pali.volume


def load_bilara_index(
    volume: VolumeRef,
    *,
    bilara_dir: Path | str | None = None,
) -> BilaraIndex:
    """Load root, translation, and reference files for a mapping spec."""
    spec = resolve_mapping_spec(volume)
    root_dir = Path(bilara_dir) if bilara_dir is not None else DEFAULT_BILARA_DIR
    page_re = _reference_page_re(spec.page_reference.edition_code)
    segments: list[BilaraSegment] = []
    page_starts: dict[tuple[int, int], int] = {}
    page_tokens: list[tuple[int, int]] = []

    for document in spec.documents:
        root_path = root_dir / document.root_path
        reference_path = root_dir / document.reference_path
        if not root_path.is_file():
            raise FileNotFoundError(
                f"{spec.identifier} is missing Bilara root Pāli for {document.uid}: {root_path}"
            )
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"{spec.identifier} is missing page references for {document.uid}: {reference_path}"
            )
        root = _read_json(root_path)
        reference = _read_json(reference_path)
        if document.translation_path is None:
            english: dict[str, str] = {}
        else:
            translation_path = root_dir / document.translation_path
            if not translation_path.is_file():
                raise FileNotFoundError(
                    f"{spec.identifier} is missing the translation for {document.uid}: "
                    f"{translation_path}"
                )
            english = _read_json(translation_path)
        for segment_id, pali in root.items():
            segment_index = len(segments)
            refs = reference.get(segment_id, "")
            segments.append(
                BilaraSegment(
                    index=segment_index,
                    segment_id=segment_id,
                    sutta_uid=document.uid,
                    pali=pali,
                    english=english.get(segment_id, ""),
                    references=refs,
                    normalized=normalize_roman_pali(pali),
                )
            )
            for part in (piece.strip() for piece in refs.split(",") if piece.strip()):
                match = page_re.fullmatch(part)
                if match:
                    edition_volume = int(match.group(1))
                    page = int(match.group(2))
                    page_starts[(edition_volume, page)] = segment_index
                    if edition_volume == spec.page_reference.edition_volume:
                        page_tokens.append((segment_index, page))

    return BilaraIndex(
        segments=segments,
        page_starts=page_starts,
        page_edition_code=spec.page_reference.edition_code,
        page_edition_volume=spec.page_reference.edition_volume,
        match=spec.match,
        page_tokens=page_tokens,
    )


def _load_items_column_items(
    volume: int,
    *,
    db_path: Path | str | None = None,
) -> dict[int, LocalItem]:
    """Keep the [N] that introduces each items-column paragraph.

    A later [N] on the same volume is a footnote. Volume 9 has no such
    repeats, so this loader is only selected by a spec that asks for it.
    """
    connection = connect_pali_siam(db_path)
    try:
        rows = connection.execute(
            """
            SELECT page, items, content
            FROM pali_siam
            WHERE volume = ?
            ORDER BY page
            """,
            (volume,),
        ).fetchall()
    finally:
        connection.close()

    seen: set[int] = set()
    first_page: dict[int, int] = {}
    for row in rows:
        for number in parse_items(row["items"]):
            if number not in seen:
                first_page[number] = row["page"]
                seen.add(number)

    pieces: list[str] = []
    for row in rows:
        pieces.append(f"\n<<<PAGE {row['page']}>>>\n")
        pieces.append(row["content"] or "")
    combined = "".join(pieces)

    raw_marks: list[tuple[int, int, int, int]] = []
    for match in BRACKET_RE.finditer(combined):
        before = combined[: match.start()]
        page_marks = list(PAGE_MARK_RE.finditer(before))
        if not page_marks:
            continue
        item_number = int(match.group(1).translate(THAI_DIGITS))
        page = int(page_marks[-1].group(1))
        raw_marks.append((item_number, page, match.start(), match.end()))

    kept: list[tuple[int, int, int, int]] = []
    seen_mark: set[int] = set()
    for mark in raw_marks:
        if first_page.get(mark[0]) != mark[1] or mark[0] in seen_mark:
            continue
        seen_mark.add(mark[0])
        kept.append(mark)

    items: dict[int, LocalItem] = {}
    for index, (item_number, page, _start, marker_end) in enumerate(kept):
        span_end = kept[index + 1][2] if index + 1 < len(kept) else len(combined)
        raw = combined[marker_end:span_end]
        pages = tuple(sorted({int(found) for found in PAGE_MARK_RE.findall(raw)} | {page}))
        items[item_number] = LocalItem(
            volume=volume,
            item=item_number,
            pages=pages,
            text=_clean_local_item_text(raw),
            start_page=page,
        )
    return items


def load_local_items(
    volume: VolumeRef,
    *,
    db_path: Path | str | None = None,
) -> dict[int, LocalItem]:
    """Parse complete [N] → [N+1] items from pali_siam.content.

    The items column is not used unless the spec sets ``use_items_column``.
    An item may occupy several printed pages. An integer ``volume`` is a
    pali_siam volume, including one that has no Bilara spec yet.
    """
    if isinstance(volume, VolumeMappingSpec) and volume.use_items_column:
        return _load_items_column_items(volume.local_pali.volume, db_path=db_path)
    pali_volume = _pali_siam_volume(volume)
    connection = connect_pali_siam(db_path)
    try:
        rows = connection.execute(
            """
            SELECT page, content
            FROM pali_siam
            WHERE volume = ?
            ORDER BY page
            """,
            (pali_volume,),
        ).fetchall()
    finally:
        connection.close()

    pieces: list[str] = []
    for row in rows:
        pieces.append(f"\n<<<PAGE {row['page']}>>>\n")
        pieces.append(row["content"] or "")
    combined = "".join(pieces)

    marks: list[tuple[int, int, int, int]] = []
    for match in BRACKET_RE.finditer(combined):
        before = combined[: match.start()]
        page_marks = list(PAGE_MARK_RE.finditer(before))
        if not page_marks:
            continue
        item_number = int(match.group(1).translate(THAI_DIGITS))
        page = int(page_marks[-1].group(1))
        marks.append((item_number, page, match.start(), match.end()))

    items: dict[int, LocalItem] = {}
    for index, (item_number, page, _start, marker_end) in enumerate(marks):
        span_end = marks[index + 1][2] if index + 1 < len(marks) else len(combined)
        raw = combined[marker_end:span_end]
        pages = tuple(sorted({int(found) for found in PAGE_MARK_RE.findall(raw)} | {page}))
        items[item_number] = LocalItem(
            volume=pali_volume,
            item=item_number,
            pages=pages,
            text=_clean_local_item_text(raw),
            start_page=page,
        )
    return items


def _clean_local_item_text(raw: str) -> str:
    text = PAGE_MARK_RE.sub(" ", raw)
    text = re.sub(r"#[^\n]*", " ", text)
    text = re.sub(r"_+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_heading_id(segment_id: str) -> bool:
    """True for a Bilara heading id.

    Headings use a ``0`` component, including ``dn2:8.0`` and a further
    component such as ``dn1:1.28.0.2``. A body id such as ``dn1:1.10.10``
    has no ``0`` component.
    """
    if HEADING_RE.search(segment_id):
        return True
    return bool(re.search(r"(?:^|:|\.)0(?:\.|$)", segment_id))


def is_pe_only(pali: str, normalized: str) -> bool:
    compact = re.sub(r"[^a-z]", "", pali.lower().replace("…", "pe"))
    return normalized == "pe" or bool(PE_ONLY_RE.fullmatch(compact))


def is_colophon(normalized: str) -> bool:
    return "niṭṭhit" in normalized or "nitthit" in normalized


def is_uddana(normalized: str) -> bool:
    return "uddāna" in normalized or "tassuddāna" in normalized


def _strip_trailing_next_sutta_title(normalized: str) -> str:
    matches = list(NIṬṬHITA_RE.finditer(normalized))
    if not matches:
        return normalized
    last = matches[-1]
    after = normalized[last.end() :]
    if after and "sutta" in after and not is_colophon(after):
        return normalized[: last.end()]
    return normalized


def _common_prefix_len(left: str, right: str) -> int:
    count = 0
    for first, second in zip(left, right):
        if first != second:
            break
        count += 1
    return count


def _common_suffix_len(left: str, right: str) -> int:
    count = 0
    for first, second in zip(reversed(left), reversed(right)):
        if first != second:
            break
        count += 1
    return count


class AmbiguousMapping(ValueError):
    """A start match has more than one equally good candidate.

    The item stays unmapped. ``candidates`` are Bilara segment ids.
    """

    def __init__(self, item_number: int, candidates: list[str], reason: str) -> None:
        self.item_number = item_number
        self.candidates = list(candidates)
        self.reason = reason
        joined = ", ".join(self.candidates) if self.candidates else "none"
        super().__init__(
            f"Ambiguous Bilara match for item {item_number}: {reason}. Candidates: {joined}"
        )


@dataclass(frozen=True)
class _StartDecision:
    index: int | None
    candidates: tuple[str, ...]
    reason: str


# Explicit reading differences. Not a general fuzzy matcher.
# Each edit is applied once, at the first place the two openings diverge.
_PARTICLE_SWAPS: tuple[tuple[str, str], ...] = (
    ("nukho", "pana"),
    ("pana", "nukho"),
    ("nu", "pana"),
    ("pana", "nu"),
)
_LEXICAL_SWAPS: tuple[tuple[str, str], ...] = (
    ("yathā", "yato"),
    ("yato", "yathā"),
    ("sabbeheva", "sabbeva"),
    ("sabbeva", "sabbeheva"),
    # Normalized text folds retroflex ṭ to t, so kevaṭṭa is kevatta here.
    ("kevattaso", "sokevatta"),
    ("sokevatta", "kevattaso"),
    ("ete", "eke"),
    ("eke", "ete"),
)
_OPTIONAL_PARTICLES: tuple[str, ...] = ("ca", "te", "nu", "kho")
# Consecutive substantial body segments that are absent from the local
# item. Longer than the gaps inside the checked Volume 9 ranges, short
# enough to stop before a later copy of a refrain.
_MAX_ABSENT_BODY = 5
# A tied opening is separated by the first later wording that belongs to
# only one candidate block. Shorter probes also match the shared refrain.
_DISTINCTIVE_PROBE = 24
_DISTINCTIVE_WINDOW = 120
# A continuation may differ by one short slip after a long exact run.
# Forty characters is enough to reject a shared refrain.
_SLIP_PREFIX = 40


def _page_window_indices(
    index: BilaraIndex,
    pages: Iterable[int],
    *,
    extra_high_pages: int = 0,
) -> list[int]:
    page_list = list(pages)
    if not page_list:
        return []
    edition_volume = index.page_edition_volume
    pad = index.match.window_pad
    low = max(1, min(page_list) - pad)
    high = max(page_list) + pad + max(0, extra_high_pages)
    tokens = [
        (segment_index, page)
        for segment_index, page in index.page_tokens
        if page > 0
    ]
    if not tokens:
        start = 0
        end = len(index.segments)
        for page in range(low, high + 400):
            if (edition_volume, page) in index.page_starts:
                start = index.page_starts[(edition_volume, page)]
                break
        for page in range(high + 1, high + 400):
            if (edition_volume, page) in index.page_starts:
                end = index.page_starts[(edition_volume, page)]
                break
        return list(range(start, min(end, len(index.segments))))

    start = 0
    for segment_index, page in tokens:
        if page >= low:
            start = segment_index
            break
    anchor = start
    for segment_index, page in tokens:
        if segment_index >= start and page <= high:
            anchor = segment_index
    end = len(index.segments)
    for segment_index, page in tokens:
        if segment_index > anchor and page > high:
            end = segment_index
            break
    if end < start:
        end = start
    return list(range(start, end))


def _segment_head(segment: BilaraSegment) -> str:
    """Opening used for matching.

    A Bilara abbreviation written ``…pe…`` is matched on the words before
    that marker. The syllable ``pe`` inside a word such as ``petaṁ`` is
    kept. The literal abbreviation is not compared with expanded local text.
    """
    if not segment.normalized or is_pe_only(segment.pali, segment.normalized):
        return ""
    pali = segment.pali or ""
    mark = PE_ABBREVIATION_RE.search(pali)
    if mark and mark.start() > 0:
        return normalize_roman_pali(pali[: mark.start()])
    return segment.normalized


def _is_matchable_body(segment: BilaraSegment) -> bool:
    if not segment.normalized or is_heading_id(segment.segment_id):
        return False
    if is_pe_only(segment.pali, segment.normalized):
        return False
    return bool(_segment_head(segment))


def _continuation_length(local_tail: str, segment_tail: str, *, skips: int = 1) -> int:
    """Longest re-sync after a tied prefix, allowing a few characters of slip.

    The slip covers a single vowel-length difference such as ghātana / ghatana.
    It is not a search through the rest of the segment.
    """
    best = 0
    for local_skip in range(skips + 1):
        for segment_skip in range(skips + 1):
            length = _common_prefix_len(local_tail[local_skip:], segment_tail[segment_skip:])
            if length > best:
                best = length
    return best


def _opening_text(
    text: str,
    match: MatchParameters,
    *,
    fold_vowels: bool = False,
    niggahita: bool = False,
) -> str:
    """Opening form for one comparison. Volume 9 leaves the text unchanged.

    Neither fold is applied to the strict page-window search. ``mh`` → ``ñh``
    is for a sentence that begins inside a segment. Vowel length is a later
    fallback, after that exact opening missed.
    """
    if not text:
        return text
    if niggahita and match.niggahita_before_h:
        text = text.replace("mh", "ñh")
    if fold_vowels:
        text = _vowel_fold(text)
    return text


def _strict_start_rows(
    local_norm: str,
    window: list[int],
    index: BilaraIndex,
    *,
    fold_vowels: bool = False,
) -> list[tuple[int, int, int, str]]:
    """Return ``(score, prefix, position, head)`` for strict opening matches."""
    minimum = index.match.min_start_prefix
    local_cmp = _opening_text(local_norm, index.match, fold_vowels=fold_vowels)
    rows: list[tuple[int, int, int, str]] = []
    for position in window:
        segment = index.segments[position]
        if not _is_matchable_body(segment):
            continue
        head = _opening_text(_segment_head(segment), index.match, fold_vowels=fold_vowels)
        prefix = _common_prefix_len(local_cmp, head)
        if prefix < min(minimum, len(head), len(local_cmp)):
            continue
        score = len(head) + 1000 if local_cmp.startswith(head) else prefix
        rows.append((score, prefix, position, head))
    return rows


def _ids(index: BilaraIndex, positions: Iterable[int]) -> tuple[str, ...]:
    return tuple(index.segments[position].segment_id for position in positions)


def _next_body(index: BilaraIndex, position: int, sutta_uid: str) -> BilaraSegment | None:
    last = min(len(index.segments), position + 8)
    for cursor in range(position + 1, last):
        segment = index.segments[cursor]
        if segment.sutta_uid != sutta_uid:
            return None
        if _is_matchable_body(segment):
            return segment
    return None


def _resynced_match(left: str, right: str) -> int:
    """Common prefix, allowing a one- or two-character slip at the first divergence.

    The slip is a vowel-length difference such as ``seyyathī`` / ``seyyathi``.
    It is not a search for the right-hand text later in the left-hand text.
    """
    base = _common_prefix_len(left, right)
    best = base
    for skip_left in range(3):
        for skip_right in range(3):
            more = _common_prefix_len(left[base + skip_left :], right[base + skip_right :])
            if base + more > best:
                best = base + more
    return best


def _is_substantial_opening(local_norm: str, row: tuple[int, int, int, str]) -> bool:
    """True when this candidate itself contains the opening, not only a shared formula.

    A prefix of a few dozen characters can be the repeated ``āgamissanti``
    formula. The next segment is then a different paragraph, and must not be
    treated as evidence that the formula segment is the start.
    """
    score, prefix, _position, head = row
    if score >= 1000 or prefix >= 32:
        return True
    return _continuation_length(local_norm[prefix:], head[prefix:]) >= 8


def _following_opening_length(local_norm: str, position: int, index: BilaraIndex) -> int:
    """How far the next body segment matches the local text after this opening.

    The split is the shared prefix, not only a segment that is consumed whole.
    A short unmatched tail of the formula may sit between that prefix and the
    next segment, and one vowel may differ. Repeated formulas such as
    ``yathā vā pan'eke`` are separated by the list that follows them.
    """
    segment = index.segments[position]
    head = _segment_head(segment)
    prefix = len(head) if local_norm.startswith(head) else _common_prefix_len(local_norm, head)
    nxt = _next_body(index, position, segment.sutta_uid)
    if nxt is None:
        return 0
    remainder = local_norm[prefix:]
    next_head = _segment_head(nxt)
    if len(next_head) < 8:
        return 0
    best = 0
    limit = min(len(remainder), 24)
    for offset in range(limit + 1):
        best = max(best, _resynced_match(remainder[offset:], next_head))
    return best


def _expanded_head_after_formula(
    local_norm: str,
    shared_prefix: int,
    window: list[int],
    index: BilaraIndex,
) -> list[int]:
    """Segments whose head is the local text's next words after a shared formula.

    Used when Bilara abbreviates with ``…pe…`` and the local edition spells
    the paragraph out, often after repeating ``āgamissanti...``.
    """
    tail = local_norm[shared_prefix:]
    minimum = index.match.min_start_prefix
    hits: list[tuple[int, int]] = []
    for position in window:
        segment = index.segments[position]
        if not _is_matchable_body(segment):
            continue
        head = _segment_head(segment)
        if len(head) < minimum:
            continue
        best = 0
        for offset in range(3):
            best = max(best, _common_prefix_len(tail[offset:], head))
        if best >= max(minimum, min(len(head), 12)):
            hits.append((best, position))
    if not hits:
        return []
    longest = max(length for length, _position in hits)
    return [position for length, position in hits if length == longest]


def _apply_edit_at_divergence(local_norm: str, head: str, pattern: str, replacement: str) -> str | None:
    raw = _common_prefix_len(local_norm, head)
    start = local_norm.rfind(pattern, 0, raw + len(pattern))
    if start < 0 or start > raw:
        return None
    if start + len(pattern) < raw:
        return None
    return local_norm[:start] + replacement + local_norm[start + len(pattern) :]


def _variant_prefix(
    local_norm: str,
    head: str,
    extra_particles: tuple[str, ...] = (),
    extra_swaps: tuple[tuple[str, str], ...] = (),
) -> int:
    """Length of the opening agreed after one explicit variant, or two when required.

    Returns 0 when the openings already agree, or when no listed variant
    produces a long continuation.
    """
    if not local_norm or not head:
        return 0
    raw = _common_prefix_len(local_norm, head)
    if raw >= min(len(local_norm), len(head)):
        return 0
    best = 0
    distinctive = 24

    def consider(rewritten: str | None, *, short_head: bool = False) -> None:
        nonlocal best
        if not rewritten:
            return
        agreed = _common_prefix_len(rewritten, head)
        full_head = short_head and agreed >= len(head) and len(head) >= 8
        listed = short_head and agreed >= 12 and agreed > raw
        if full_head or listed or (agreed >= distinctive and agreed > raw):
            best = max(best, agreed)

    for pattern, replacement in _PARTICLE_SWAPS + _LEXICAL_SWAPS:
        consider(_apply_edit_at_divergence(local_norm, head, pattern, replacement))
    for pattern, replacement in extra_swaps:
        consider(
            _apply_edit_at_divergence(local_norm, head, pattern, replacement),
            short_head=True,
        )

    for particle in _OPTIONAL_PARTICLES + extra_particles:
        if local_norm.startswith(particle, raw):
            consider(local_norm[:raw] + local_norm[raw + len(particle) :])
        if head.startswith(particle, raw):
            trimmed_head = head[:raw] + head[raw + len(particle) :]
            agreed = _common_prefix_len(local_norm, trimmed_head)
            if agreed >= distinctive and agreed > raw:
                best = max(best, agreed)

    # santi kho … ete  vs  santi … eke, and the same shape elsewhere:
    # one optional particle, then one listed lexical pair.
    if local_norm.startswith("kho", raw):
        trimmed = local_norm[:raw] + local_norm[raw + len("kho") :]
        raw_after = _common_prefix_len(trimmed, head)
        for pattern, replacement in _LEXICAL_SWAPS:
            rewritten = _apply_edit_at_divergence(trimmed, head, pattern, replacement)
            if rewritten is None and trimmed.startswith(pattern, raw_after):
                rewritten = trimmed[:raw_after] + replacement + trimmed[raw_after + len(pattern) :]
            if not rewritten:
                continue
            agreed = _common_prefix_len(rewritten, head)
            if agreed >= distinctive and agreed > raw:
                best = max(best, agreed)
    return best


def _unique_best(scored: list[tuple[int, int]], *, minimum: int) -> int | None:
    """Return the position when one score is strictly best and long enough."""
    if not scored:
        return None
    best = max(score for score, _position in scored)
    if best < minimum:
        return None
    winners = [position for score, position in scored if score == best]
    if len(set(winners)) == 1:
        return winners[0]
    return None


def _contained_match(local_norm: str, needle: str) -> int:
    """Longest alignment of ``needle`` inside ``local_norm``.

    A final anusvara may be absorbed by the next word in the local edition.
    The search is only a way to score a segment that is already a tied
    candidate; it does not accept a new start on a short or ambiguous hit.
    """
    if len(needle) < 8:
        return len(needle) if needle and needle in local_norm else 0
    best = 0
    probe = needle[:8]
    start = 0
    while start <= len(local_norm):
        at = local_norm.find(probe, start)
        if at < 0:
            break
        best = max(best, _resynced_match(local_norm[at:], needle))
        if best >= len(needle) - 1:
            break
        start = at + 1
    if needle.endswith("m") and len(needle) > 8 and needle[:-1] in local_norm:
        best = max(best, len(needle) - 1)
    return best


def _later_body_support(
    local_norm: str,
    position: int,
    index: BilaraIndex,
    limit: int = 6,
) -> int:
    """How much of the text after this opening is actually in the local item.

    A repeated formula can fully contain a longer copy of a later paragraph.
    The paragraph that belongs here is the one whose following sentences are
    in this item. Shared reply lines add the same amount to every copy.
    """
    total = 0
    cursor = position
    sutta_uid = index.segments[position].sutta_uid
    missed = 0
    for _ in range(limit):
        nxt = _next_body(index, cursor, sutta_uid)
        if nxt is None:
            break
        cursor = nxt.index
        head = _segment_head(nxt)
        if len(head) < 8:
            continue
        matched = _contained_match(local_norm, head)
        if matched >= min(len(head), 12):
            total += matched
            missed = 0
            continue
        missed += 1
        if missed >= 2:
            break
    return total


def _fold_closed_spelling(text: str) -> str:
    """Equate the one closed spelling sañhita / samhita, including sañhitā.

    This is the Siam reading of that word. It is not a general ñ/m fold.
    """
    return text.replace("sañhit", "samhit")


def _swap_kevatta(head: str) -> str | None:
    """One kevaṭṭa-so / so-kevaṭṭa swap, including inside a continuation."""
    for pattern, replacement in _LEXICAL_SWAPS:
        if "kevatta" not in pattern or pattern not in head:
            continue
        return head.replace(pattern, replacement, 1)
    return None


def _local_abbreviates(text: str) -> bool:
    """True when the local edition marks a stock passage with ฯเปฯ or …pe…."""
    return "ฯเปฯ" in text or bool(PE_ABBREVIATION_RE.search(text))


def _segment_in_local(local_norm: str, head: str) -> bool:
    """Whether this continuation is the local text, after closed spelling.

    A kevaṭṭa word-order swap is tried once. One short slip is accepted only
    after a long exact run, using the same resync as a vowel-length difference.
    """
    if not head:
        return False
    local = _fold_closed_spelling(local_norm)
    folded = _fold_closed_spelling(head)
    if folded in local:
        return True
    swapped = _swap_kevatta(folded)
    if swapped and swapped in local:
        return True
    if len(folded) < _SLIP_PREFIX:
        return False
    probe = folded[:_SLIP_PREFIX]
    start = 0
    # The long exact run has to sit in the tail. An earlier echo of the same
    # sentence must not pull a later segment into this item.
    tail_from = len(local) - len(folded) - 150
    while start <= len(local) - _SLIP_PREFIX:
        at = local.find(probe, start)
        if at < 0:
            return False
        if (
            at >= tail_from
            and _common_prefix_len(local[at:], folded) >= _SLIP_PREFIX
            and _resynced_match(local[at:], folded) >= len(folded) - 1
        ):
            return True
        start = at + 1
    return False


def _block_text(index: BilaraIndex, start: int, end: int) -> str:
    uid = index.segments[start].sutta_uid
    parts: list[str] = []
    for position in range(start, end):
        segment = index.segments[position]
        if segment.sutta_uid != uid:
            break
        head = _segment_head(segment)
        if head:
            parts.append(head)
    return "".join(parts)


def _candidate_blocks(positions: list[int], index: BilaraIndex) -> dict[int, str]:
    ordered = sorted(set(positions))
    blocks: dict[int, str] = {}
    for offset, position in enumerate(ordered):
        if offset + 1 < len(ordered):
            end = ordered[offset + 1]
        else:
            end = min(len(index.segments), position + 14)
        blocks[position] = _block_text(index, position, end)
    return blocks


def _shared_prefix_len(texts: list[str]) -> int:
    if not texts:
        return 0
    shared = texts[0]
    for text in texts[1:]:
        shared = shared[: _common_prefix_len(shared, text)]
    return len(shared)


def _first_distinctive_at(region: str, others: list[str], local_norm: str) -> int | None:
    probe_len = _DISTINCTIVE_PROBE
    if len(region) < probe_len:
        return None
    for offset in range(0, len(region) - probe_len + 1):
        probe = region[offset : offset + probe_len]
        if any(probe in other for other in others):
            continue
        at = local_norm.find(probe)
        if at >= 0:
            return at
    return None


def _distinctive_block_start(
    local_norm: str,
    positions: list[int],
    index: BilaraIndex,
) -> int | None:
    """Pick a tied opening by the first wording that belongs to one block.

    The shared opening and a refrain that occurs in every block are ignored.
    When more than one block has its own wording in the local item, the block
    whose wording appears first is the start, and a later hit is inside the
    same item. Close positions stay unresolved.
    """
    if len(positions) < 2:
        return None
    blocks = _candidate_blocks(positions, index)
    shared = _shared_prefix_len(list(blocks.values()))
    found: dict[int, int] = {}
    for position, text in blocks.items():
        region = text[shared : shared + _DISTINCTIVE_WINDOW]
        others = [other for other_position, other in blocks.items() if other_position != position]
        at = _first_distinctive_at(region, others, local_norm)
        if at is not None:
            found[position] = at
    if not found:
        return None
    if len(found) == 1:
        return next(iter(found))
    winner = min(found, key=found.get)
    earliest = found[winner]
    if all(at >= earliest + _DISTINCTIVE_PROBE for position, at in found.items() if position != winner):
        return winner
    return None


def _body_chain(index: BilaraIndex, position: int, limit: int = 16) -> list[BilaraSegment]:
    segment = index.segments[position]
    chain = [segment]
    cursor = position
    while len(chain) < limit:
        nxt = _next_body(index, cursor, segment.sutta_uid)
        if nxt is None:
            break
        chain.append(nxt)
        cursor = nxt.index
    return chain


def _distinctive_successor(
    local_norm: str,
    positions: list[int],
    index: BilaraIndex,
) -> int | None:
    """Pick one tied opening by the first later segment that is not shared.

    Repeated blocks such as ``siyā kho pana bhoto rañño`` keep the same next
    sentence and diverge only at the paragraph after that. The opening is
    kept only when that divergent wording is present for exactly one candidate.
    """
    if len(positions) < 2:
        return None
    chains = {position: _body_chain(index, position) for position in positions}
    for step in range(1, 16):
        heads = {
            position: _segment_head(chain[step]) if step < len(chain) else ""
            for position, chain in chains.items()
        }
        present = [head for head in heads.values() if head]
        if len(set(present)) <= 1:
            continue
        tail = local_norm[-120:]
        scores: list[tuple[int, int]] = []
        for position, head in heads.items():
            if not head:
                scores.append((0, position))
                continue
            others = [other for other_position, other in heads.items() if other_position != position and other]
            shared = min((_common_prefix_len(head, other) for other in others), default=0)
            distinctive = head[shared:] if len(head[shared:]) >= 8 else head
            ending = distinctive[-16:] if len(distinctive) >= 16 else distinctive
            repeated = len(ending) >= 8 and any(
                ending in _segment_head(segment)
                for other_position, chain in chains.items()
                if other_position != position
                for segment in chain
            )
            if repeated:
                scores.append((0, position))
                continue
            if len(ending) >= 8 and ending in tail:
                # The local item's own closing words, not a refrain from the middle.
                scores.append((1000 + len(ending), position))
                continue
            scores.append((_contained_match(local_norm, distinctive), position))
        best = max(score for score, _position in scores)
        second = max((score for score, _position in scores if score < best), default=0)
        # A one- or two-character lead is still the shared sentence
        # (kallaṃ / na kallaṃ). Keep walking until one candidate leads clearly.
        if best >= 8 and best - second > 4 and _unique_best(scores, minimum=8) is not None:
            return _unique_best(scores, minimum=8)
    return None


def _after_previous_start(rows: list[tuple], position_at: int, not_before: int | None) -> list[tuple]:
    """Drop tied candidates that begin at or before the previous item.

    A unique match is left alone. This only separates ties, and only when at
    least one candidate remains after the previous item's start.
    """
    if not_before is None or len(rows) < 2:
        return rows
    later = [row for row in rows if row[position_at] > not_before]
    return later or rows


def _before_next_start(rows: list[tuple], position_at: int, not_after: int | None) -> list[tuple]:
    """Drop tied candidates that begin at or after the next resolved item.

    Applied only to a tie, and only when at least one candidate remains
    before that independently resolved start.
    """
    if not_after is None or len(rows) < 2:
        return rows
    earlier = [row for row in rows if row[position_at] < not_after]
    return earlier or rows


def _extend_forward(window: list[int], index: BilaraIndex) -> list[int]:
    """Page window plus the spec's extra segments, when that adds any."""
    extra = index.match.forward_segments
    if not window or extra <= 0:
        return window
    end = min(len(index.segments), window[-1] + 1 + extra)
    if end <= window[-1] + 1:
        return window
    return list(range(window[0], end))


def _mid_segment_start(
    local_norm: str,
    window: list[int],
    index: BilaraIndex,
    not_before: int | None,
    not_after: int | None,
    *,
    fold_vowels: bool = False,
) -> int | None:
    """One segment that contains this opening when the opening is not its first words.

    Used only when the spec asks for it. A repeated formula that sits in
    several segments is left unmatched.
    """
    if not index.match.mid_segment_start:
        return None
    needle = _opening_text(
        local_norm,
        index.match,
        fold_vowels=fold_vowels,
        niggahita=True,
    )
    if len(needle) < 16:
        return None
    probe = needle[:24]
    hits: list[int] = []
    for position in window:
        if not_before is not None and position <= not_before:
            continue
        if not_after is not None and position >= not_after:
            continue
        segment = index.segments[position]
        if not segment.normalized:
            continue
        folded = _opening_text(
            segment.normalized,
            index.match,
            fold_vowels=fold_vowels,
            niggahita=True,
        )
        if probe in folded:
            hits.append(position)
    if len(hits) == 1:
        return hits[0]
    return None


def _fallback_start(
    source_norm: str,
    window: list[int],
    index: BilaraIndex,
    not_before: int | None,
    not_after: int | None,
    _pass: int,
) -> _StartDecision | None:
    """Retry an opening that the printed-page window could not start.

    Vowel length, then a short forward extension, then both. A tie is not
    retried: the page window already found more than one opening.
    """
    if _pass != 0:
        return None
    if index.match.fold_vowel_length:
        retried = _decide_start(
            source_norm,
            window,
            index,
            not_before=not_before,
            not_after=not_after,
            _pass=1,
        )
        if retried.index is not None:
            return _StartDecision(retried.index, (), f"vowel-length {retried.reason}")
    extra_window = _extend_forward(window, index)
    if extra_window == window:
        return None
    retried = _decide_start(
        source_norm,
        extra_window,
        index,
        not_before=not_before,
        not_after=not_after,
        _pass=2,
    )
    if retried.index is not None:
        return _StartDecision(retried.index, (), f"forward {retried.reason}")
    if index.match.fold_vowel_length:
        retried = _decide_start(
            source_norm,
            extra_window,
            index,
            not_before=not_before,
            not_after=not_after,
            _pass=3,
        )
        if retried.index is not None:
            return _StartDecision(retried.index, (), f"forward vowel-length {retried.reason}")
    return None


def _aparihaniya_number_opening(local_norm: str) -> str | None:
    """``aparepi vo, bhikkhave, cha`` beside ``cha vo, bhikkhave``.

    The satta sets keep ``aparepi``. This is tried only after that opening
    missed, so a paragraph that already matches ``aparepi`` is left alone.
    """
    prefix = "aparepivobhikkhave"
    marker = "aparihāniye"
    if not local_norm.startswith(prefix) or marker not in local_norm:
        return None
    at = local_norm.index(marker)
    number = local_norm[len(prefix) : at]
    if not number:
        return None
    return number + "vobhikkhave" + local_norm[at:]


def _rewritten_openings(local_norm: str, match: MatchParameters) -> tuple[str, ...]:
    found: list[str] = []
    if "aparihaniya-number" in match.opening_rewrites:
        rewritten = _aparihaniya_number_opening(local_norm)
        if rewritten and rewritten != local_norm:
            found.append(rewritten)
    return tuple(found)


def _rewrite_decision(
    source_norm: str,
    window: list[int],
    index: BilaraIndex,
    not_before: int | None,
    not_after: int | None,
    _pass: int,
) -> _StartDecision | None:
    if _pass != 0:
        return None
    for rewritten in _rewritten_openings(source_norm, index.match):
        retried = _decide_start(
            rewritten,
            window,
            index,
            not_before=not_before,
            not_after=not_after,
            _pass=4,
        )
        if retried.index is not None:
            return _StartDecision(retried.index, (), f"rewritten {retried.reason}")
    return None


def _decide_start(
    local_norm: str,
    window: list[int],
    index: BilaraIndex,
    not_before: int | None = None,
    not_after: int | None = None,
    *,
    _pass: int = 0,
) -> _StartDecision:
    source_norm = local_norm
    fold_vowels = _pass in (1, 3)
    local_norm = _opening_text(source_norm, index.match, fold_vowels=fold_vowels)
    extra_particles = index.match.extra_optional_particles
    extra_swaps = index.match.extra_lexical_swaps
    rows = _strict_start_rows(local_norm, window, index, fold_vowels=fold_vowels)
    if rows:
        best_score = max(row[0] for row in rows)
        if best_score >= 1000:
            top = [row for row in rows if row[0] == best_score]
            # A ``…pe…`` head is only the words before the abbreviation.
            # Full containment of that short head must not hide the spelled-out
            # paragraph whose opening continues further into the local text.
            if top and all(_head_is_abbreviated(index.segments[row[2]]) for row in top):
                abbrev_len = max(row[1] for row in top)
                # One extra character is the ``p`` of local ``pe`` meeting
                # ``parisuddhe``. The spelled-out paragraph has to continue
                # by a real prefix, not by that accident.
                minimum = index.match.min_start_prefix
                longer = [
                    row
                    for row in rows
                    if row[1] >= abbrev_len + minimum
                    and not _head_is_abbreviated(index.segments[row[2]])
                ]
                if longer:
                    best_longer = max(row[1] for row in longer)
                    top = [row for row in longer if row[1] == best_longer]
        else:
            # A one- or two-character lead is still the shared formula.
            # Sandhi can make the wrong precept look one letter longer.
            top = [row for row in rows if best_score - row[0] <= 4]
        top = _after_previous_start(top, 2, not_before)
        top = _before_next_start(top, 2, not_after)
        contained = [row for row in rows if row[0] >= 1000]
        contained = _after_previous_start(contained, 2, not_before)
        contained = _before_next_start(contained, 2, not_after)
        if len(contained) >= 2:
            supported = [
                (_later_body_support(local_norm, row[2], index), row) for row in contained
            ]
            best_support = max(score for score, _row in supported)
            leaders = [row for score, row in supported if score == best_support]
            current = max(
                (_later_body_support(local_norm, row[2], index) for row in top),
                default=0,
            )
            # A shorter abbreviated opening wins only when its own following
            # sentences are in this item and the longer copies' sentences are not.
            if len(leaders) == 1 and best_support >= 12 and best_support > current:
                top = leaders
        if len(top) == 1:
            return _StartDecision(top[0][2], (), "strict")
        minimum = index.match.min_start_prefix
        continued = [
            (
                _continuation_length(local_norm[row[1] :], row[3][row[1] :]),
                row[2],
            )
            for row in top
        ]
        chosen = _unique_best(continued, minimum=minimum)
        if chosen is not None:
            return _StartDecision(chosen, (), "strict-continuation")
        substantial = [row for row in top if _is_substantial_opening(local_norm, row)]
        if len(substantial) >= 2:
            followed = [
                (_following_opening_length(local_norm, row[2], index), row[2])
                for row in substantial
            ]
            chosen = _unique_best(followed, minimum=minimum)
            if chosen is not None:
                return _StartDecision(chosen, (), "strict-following")
            chosen = _distinctive_block_start(
                local_norm,
                [row[2] for row in substantial],
                index,
            )
            if chosen is not None:
                return _StartDecision(chosen, (), "distinctive")
            chosen = _distinctive_successor(
                local_norm,
                [row[2] for row in substantial],
                index,
            )
            if chosen is not None:
                return _StartDecision(chosen, (), "strict-successor")
        shared_prefix = min(row[1] for row in top)
        expanded = _expanded_head_after_formula(local_norm, shared_prefix, window, index)
        expanded = list(dict.fromkeys(expanded))
        if len(expanded) == 1:
            return _StartDecision(expanded[0], (), "pe-head")
        # A short shared stem can still be one block once the later wording
        # that belongs only to that block is in the local item.
        if len(top) >= 2:
            chosen = _distinctive_block_start(
                local_norm,
                [row[2] for row in top],
                index,
            )
            if chosen is not None:
                return _StartDecision(chosen, (), "distinctive")
        # Strict matched only a short shared stem (katame ca …). An optional
        # particle at that stem can still leave one long continuation.
        variant_on_tie = [
            (_variant_prefix(local_norm, row[3], extra_particles, extra_swaps), row[2])
            for row in top
            if _variant_prefix(local_norm, row[3], extra_particles, extra_swaps)
        ]
        if variant_on_tie:
            best_agreed = max(agreed for agreed, _position in variant_on_tie)
            agreed_top = [position for agreed, position in variant_on_tie if agreed == best_agreed]
            if len(agreed_top) == 1 and best_agreed >= 24:
                return _StartDecision(agreed_top[0], (), "strict-variant")
        ids = _ids(index, [row[2] for row in top] + expanded)
        chosen = _mid_segment_start(
            local_norm, window, index, not_before, not_after, fold_vowels=fold_vowels
        )
        if chosen is not None:
            return _StartDecision(chosen, (), "mid-segment")
        rewritten = _rewrite_decision(
            source_norm, window, index, not_before, not_after, _pass
        )
        if rewritten is not None:
            return rewritten
        return _StartDecision(
            None,
            ids,
            "strict openings tie and the following text does not single one out",
        )

    variant_rows: list[tuple[int, int]] = []
    for position in window:
        segment = index.segments[position]
        if not _is_matchable_body(segment):
            continue
        agreed = _variant_prefix(
            local_norm,
            _opening_text(_segment_head(segment), index.match, fold_vowels=fold_vowels),
            extra_particles,
            extra_swaps,
        )
        if agreed:
            variant_rows.append((agreed, position))
    if not variant_rows:
        chosen = _mid_segment_start(
            local_norm, window, index, not_before, not_after, fold_vowels=fold_vowels
        )
        if chosen is not None:
            return _StartDecision(chosen, (), "mid-segment")
        rewritten = _rewrite_decision(
            source_norm, window, index, not_before, not_after, _pass
        )
        if rewritten is not None:
            return rewritten
        recovered = _fallback_start(
            source_norm, window, index, not_before, not_after, _pass
        )
        if recovered is not None:
            return recovered
        return _StartDecision(None, (), "no strict or variant start")
    best_agreed = max(score for score, _position in variant_rows)
    variant_top = [row for row in variant_rows if row[0] == best_agreed]
    variant_top = _after_previous_start(variant_top, 1, not_before)
    variant_top = _before_next_start(variant_top, 1, not_after)
    if len(variant_top) == 1:
        return _StartDecision(variant_top[0][1], (), "variant")
    if index.match.prefer_supported_variant and len(variant_top) >= 2:
        supported = [
            (_later_body_support(local_norm, position, index), position)
            for _agreed, position in variant_top
        ]
        best_support = max(score for score, _position in supported)
        leaders = [position for score, position in supported if score == best_support]
        if len(leaders) == 1 and best_support >= 12:
            return _StartDecision(leaders[0], (), "variant-support")
        if best_support >= 12:
            return _StartDecision(min(leaders), (), "variant-earliest")
    chosen = _distinctive_successor(
        local_norm,
        [position for _agreed, position in variant_top],
        index,
    )
    if chosen is not None:
        return _StartDecision(chosen, (), "variant-successor")
    chosen = _mid_segment_start(
        local_norm, window, index, not_before, not_after, fold_vowels=fold_vowels
    )
    if chosen is not None:
        return _StartDecision(chosen, (), "mid-segment")
    rewritten = _rewrite_decision(
        source_norm, window, index, not_before, not_after, _pass
    )
    if rewritten is not None:
        return rewritten
    return _StartDecision(
        None,
        _ids(index, [position for _agreed, position in variant_top]),
        "variant openings tie and the following text does not single one out",
    )


def _find_start_index(
    local_norm: str,
    window: list[int],
    index: BilaraIndex,
) -> int | None:
    return _decide_start(local_norm, window, index).index


def _sentence_key(text: str) -> str:
    """Spelling fold used only to recognize the same sentence.

    Siam and Mahāsaṅgīti often differ by vowel length, retroflex ṇ, or a
    doubled consonant (bhadante / bhaddante). This is not a start matcher
    and it does not treat a shared formula as the same sentence.
    """
    # Vowel length and retroflex ṇ only. Collapsing a doubled consonant turns
    # sikkhāti into a shorter key and hides the sentence in the local text.
    return _vowel_fold(_fold_closed_spelling(text).replace("ṇ", "n"))


def _vowel_fold(text: str) -> str:
    return text.replace("ā", "a").replace("ī", "i").replace("ū", "u")


def _within_edits(left: str, right: str, edits: int) -> bool:
    """True when ``left`` and ``right`` differ by at most ``edits`` insertions.

    Substitutions count as two edits. Used for one optional particle such as
    ``vā`` or ``ca`` inside an otherwise identical sentence.
    """
    if abs(len(left) - len(right)) > edits:
        return False
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        row_best = i
        for j, right_char in enumerate(right, start=1):
            cost = 0 if left_char == right_char else 2
            value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            current.append(value)
            if value < row_best:
                row_best = value
        if row_best > edits:
            return False
        previous = current
    return previous[-1] <= edits


def _head_is_abbreviated(segment: BilaraSegment) -> bool:
    """True when the matchable head stops at a Bilara ``…pe…``."""
    return bool(PE_ABBREVIATION_RE.search(segment.pali or ""))


def _passage_in_local(local_norm: str, head: str) -> bool:
    """Whether any twenty-character run of this sentence is in the local item.

    Used only for a segment that already sits between two resolved items.
    The opening rule still decides where an item starts.
    """
    if len(head) < 20:
        return False
    needle = _sentence_key(head)
    haystack = _sentence_key(local_norm)
    if len(needle) < 20 or len(haystack) < 20:
        return False
    probes = [needle]
    # A final m is the niggahita before a word the segment does not include.
    if needle.endswith("m"):
        probes.append(needle[:-1] + "n")
    elif needle.endswith("n"):
        probes.append(needle[:-1] + "m")
    for probe in probes:
        if probe[:20] in haystack or probe[-20:] in haystack:
            return True
        for offset in range(8, len(probe) - 19, 8):
            if probe[offset : offset + 20] in haystack:
                return True
    return False


def _tail_near_sentence(local_norm: str, head: str) -> bool:
    """Whether this closing line is the paragraph's ending, apart from one slip.

    A substitution costs two edits and one extra character costs one, so
    three edits is one letter plus one syllable. Only the end of the
    paragraph is searched, so an earlier sentence cannot claim a later copy.
    """
    if len(head) < 20:
        return False
    needle = _sentence_key(head)
    tail = _sentence_key(local_norm)[-180:]
    if len(needle) < 20 or len(tail) < 16:
        return False
    edits = 3

    def matches(window: str) -> bool:
        return bool(window) and _within_edits(window, needle, edits)

    for anchor in (needle[:8], needle[-8:]):
        start = 0
        while start <= len(tail) - len(anchor):
            at = tail.find(anchor, start)
            if at < 0:
                break
            if anchor == needle[:8]:
                for extra in range(-edits, edits + 1):
                    if matches(tail[at : at + len(needle) + extra]):
                        return True
            else:
                end = at + len(anchor)
                for shift in range(-edits, edits + 1):
                    begin = end - len(needle) + shift
                    if begin >= 0 and matches(tail[begin:end]):
                        return True
            start = at + 1
    return False


def _opening_continues(local_norm: str, head: str) -> bool:
    """Whether the first words of this sentence occur in the local item.

    Twenty-four folded characters are the same bar as a suffix match.
    A later wording difference (hoti / ahosi, ca / vā) can remain.
    """
    if len(head) < 24:
        return False
    needle = _sentence_key(head)
    if len(needle) < 24:
        return False
    return needle[:24] in _sentence_key(local_norm)


def _same_sentence(local_norm: str, head: str) -> bool:
    """Whether ``head`` is this local item's sentence, apart from spelling.

    The anchor is twelve folded characters, then at most two edits. A later
    copy of a short refrain does not pass: the whole head has to align.
    """
    if len(head) < 20:
        return False
    haystack = _sentence_key(local_norm)
    needle = _sentence_key(head)
    if len(needle) < 20:
        return False
    if needle in haystack:
        return True
    anchor = needle[:12]
    start = 0
    while start <= len(haystack) - 12:
        at = haystack.find(anchor, start)
        if at < 0:
            return False
        window = haystack[at : at + len(needle) + 2]
        if _within_edits(window[: len(needle)], needle, 2) or _within_edits(window, needle, 2):
            return True
        start = at + 1
    return False


def _end_match_kind(segment: BilaraSegment, local_norm: str, min_suffix: int) -> str:
    if not _is_matchable_body(segment):
        return "skip"
    head = _segment_head(segment)
    if len(head) < 8:
        return "skip"
    if _segment_in_local(local_norm, head) or _segment_in_local(local_norm, segment.normalized):
        return "match"
    folded_local = _fold_closed_spelling(local_norm)
    folded_head = _fold_closed_spelling(head)
    suffix = _common_suffix_len(folded_local, folded_head)
    if suffix >= min_suffix and suffix * 2 >= len(folded_head):
        return "match"
    if _same_sentence(local_norm, head) or _opening_continues(local_norm, head):
        return "match"
    return "miss"


def _extend_local_tail(
    local_norm: str,
    last: int,
    cap: int | None,
    index: BilaraIndex,
    sutta_uid: str,
) -> int:
    """Include the next few segments when they carry this item's ending.

    The probe has to be new: a refrain already inside the range does not
    pull in a later copy. A one-segment close such as ``tasmā taṃ / etaṃ``
    is included when the local tail is that sentence.
    """
    if cap is None or last >= cap:
        return last
    local = _fold_closed_spelling(local_norm)
    tail = local[-100:]
    nxt = last + 1
    if nxt <= cap and index.segments[nxt].sutta_uid == sutta_uid:
        head = _fold_closed_spelling(_segment_head(index.segments[nxt]))
        if 16 <= len(head) <= 40:
            suffix = _common_suffix_len(local, head)
            prefix = next((size for size in range(min(12, len(head)), 4, -1) if head[:size] in tail), 0)
            if suffix >= 16 and prefix >= 5 and suffix + prefix >= len(head) - 4:
                return nxt
    # One unmatched segment may sit between the last exact sentence and the
    # local ending when that segment is stock the Siam edition omits entirely.
    # A segment whose opening is already in the local text is not that case.
    omitted = last + 1
    skipped = last + 2
    if skipped > cap or index.segments[skipped].sutta_uid != sutta_uid:
        return last
    omitted_head = _fold_closed_spelling(_segment_head(index.segments[omitted]))
    if len(omitted_head) < 8 or omitted_head[:8] in local:
        return last
    later = _fold_closed_spelling(_segment_head(index.segments[skipped]))
    if len(later) < 24:
        return last
    if any(later[offset : offset + 24] in tail for offset in range(0, len(later) - 23)):
        return skipped
    return last


def _extend_through_own_wording(
    local_norm: str,
    next_norm: str,
    end_index: int,
    cap: int,
    index: BilaraIndex,
    sutta_uid: str,
) -> int:
    """Include gap segments that are still this item's wording.

    A segment that also occurs in the next item is kept here unless that
    next item begins with it. The walk stops at the next item's start.
    """
    def belongs(segment: BilaraSegment) -> bool:
        if is_heading_id(segment.segment_id) or is_pe_only(segment.pali, segment.normalized):
            return False
        head = _segment_head(segment)
        if not head:
            return False
        if next_norm and len(head) >= 12 and next_norm.startswith(head[:12]):
            if len(head) < 20 or _passage_in_local(next_norm, head):
                return False
        if len(head) < 20:
            return head in local_norm
        if _passage_in_local(local_norm, head):
            return True
        return bool(index.match.closing_line_edits and _tail_near_sentence(local_norm, head))

    cursor = end_index
    while cursor < cap:
        segment = index.segments[cursor + 1]
        if segment.sutta_uid != sutta_uid:
            break
        if belongs(segment):
            cursor += 1
            continue
        # A reply or heading the Siam paragraph does not print can sit
        # between two sentences that do. Keep it so the range stays closed.
        bridged = False
        for skip in range(1, 4):
            ahead = cursor + 1 + skip
            if ahead > cap:
                break
            later = index.segments[ahead]
            if later.sutta_uid != sutta_uid:
                break
            if belongs(later):
                cursor = ahead
                bridged = True
                break
        if not bridged:
            break
    return cursor


def _reclaim_leading_segments(
    local_norm: str,
    previous_norm: str | None,
    start_index: int,
    index: BilaraIndex,
) -> int:
    """Move the start back over gap segments that belong to this item.

    A segment that is also in the previous item stays with that item.
    Headings stay where the start rule left them.
    """
    cursor = start_index
    skipped = 0
    while cursor - skipped > 0:
        segment = index.segments[cursor - skipped - 1]
        if segment.sutta_uid != index.segments[start_index].sutta_uid:
            break
        head = _segment_head(segment)
        structural = (
            not head
            or is_heading_id(segment.segment_id)
            or is_pe_only(segment.pali, segment.normalized)
        )
        if structural:
            skipped += 1
            if skipped > 3:
                break
            continue
        if not _passage_in_local(local_norm, head):
            break
        if previous_norm is not None and _passage_in_local(previous_norm, head):
            break
        cursor -= skipped + 1
        skipped = 0
    return cursor


def _find_end_index(
    local_norm: str,
    start_index: int,
    window: list[int],
    index: BilaraIndex,
    next_start: int | None = None,
    abbreviated: bool = False,
) -> int:
    """Last segment of this item, stopping before the next item.

    Segments are taken in order from the start. A repeated refrain later
    in the sutta is not an end anchor once a run of body text is absent
    from the local item, and it is not an anchor past the next item's start.

    A local ``ฯเปฯ`` abbreviates stock that Bilara spells out. Those
    expanded segments are kept when a later segment before the next item
    matches again.

    When the next item's start is known, that start is the boundary. The
    walk then continues through a run of unmatched segments and keeps the
    last segment before the boundary that is still this item's sentence.
    The miss budget applies only when that boundary is unknown, so a
    repeated refrain cannot jump into a later copy of the same passage.
    """
    start_segment = index.segments[start_index]
    window_end = window[-1] if window else start_index
    cap = window_end
    bounded = next_start is not None and next_start > start_index
    if bounded:
        cap = min(cap, next_start - 1)
    allow_gap = abbreviated and bounded
    last = start_index
    misses = 0
    min_suffix = index.match.min_suffix_match
    for position in range(start_index + 1, cap + 1):
        segment = index.segments[position]
        if segment.sutta_uid != start_segment.sutta_uid:
            break
        kind = _end_match_kind(segment, local_norm, min_suffix)
        if kind == "skip":
            continue
        if kind == "match":
            if misses >= _MAX_ABSENT_BODY and not allow_gap and not bounded:
                break
            last = position
            misses = 0
            continue
        if len(_segment_head(segment)) >= 15:
            misses += 1
            if misses >= _MAX_ABSENT_BODY and not allow_gap and not bounded:
                break
    return _extend_local_tail(local_norm, last, cap, index, start_segment.sutta_uid)


def _colophon_in_local(segment: BilaraSegment, local_norm: str) -> bool:
    if not is_colophon(segment.normalized) or not is_colophon(local_norm):
        return False
    name = re.split(r"ni(?:ṭṭ|tt)hit", segment.normalized, maxsplit=1)[0].rstrip("n")
    return bool(name) and name in local_norm


def _extend_closing_segments(
    local_norm: str,
    start_index: int,
    end_index: int,
    index: BilaraIndex,
    *,
    last_item: bool,
    cap: int | None = None,
) -> int:
    sutta_uid = index.segments[start_index].sutta_uid
    limit = len(index.segments) - 1
    if cap is not None:
        limit = min(limit, cap)
    extended = end_index
    next_index = end_index + 1
    if next_index <= limit:
        nxt = index.segments[next_index]
        if nxt.sutta_uid == sutta_uid and _colophon_in_local(nxt, local_norm):
            extended = next_index

    if "tassuddāna" not in local_norm and "uddāna" not in local_norm and not last_item:
        return extended
    for position in range(extended + 1, limit + 1):
        segment = index.segments[position]
        if segment.sutta_uid != sutta_uid:
            break
        normalized = segment.normalized
        if (
            is_heading_id(segment.segment_id)
            or is_pe_only(segment.pali, normalized)
            or is_colophon(normalized)
            or is_uddana(normalized)
            or (normalized and normalized in local_norm)
        ):
            extended = position
            continue
        break
    return extended


def _classify_segments(segments: list[BilaraSegment]) -> dict[str, list[str]]:
    headings: list[str] = []
    pe_segments: list[str] = []
    colophons: list[str] = []
    uddana: list[str] = []
    empty_english: list[str] = []
    for segment in segments:
        if is_heading_id(segment.segment_id):
            headings.append(segment.segment_id)
        if is_pe_only(segment.pali, segment.normalized):
            pe_segments.append(segment.segment_id)
        if is_colophon(segment.normalized):
            colophons.append(segment.segment_id)
        if is_uddana(segment.normalized):
            uddana.append(segment.segment_id)
        if not segment.english.strip():
            empty_english.append(segment.segment_id)
    return {
        "headings": headings,
        "pe_segments": pe_segments,
        "colophon_segments": colophons,
        "uddana_segments": uddana,
        "empty_english_segments": empty_english,
    }


def _local_norm(local_item: LocalItem) -> str:
    return _strip_trailing_next_sutta_title(normalize_thai_pali(local_item.text))


def _next_start_index(
    next_item: LocalItem | None,
    index: BilaraIndex,
    not_before: int | None = None,
) -> int | None:
    """Start of the following local item, used only as an end boundary."""
    if next_item is None:
        return None
    decision = _decide_start(
        _local_norm(next_item),
        _page_window_indices(index, next_item.pages),
        index,
        not_before=not_before,
    )
    return decision.index


def _start_is_ordered(
    decision: _StartDecision,
    not_before: int | None,
    not_after: int | None,
) -> bool:
    if decision.index is None:
        return False
    if not_before is not None and decision.index <= not_before:
        return False
    if not_after is not None and decision.index >= not_after:
        return False
    return True


def _positions_between(
    window: list[int],
    not_before: int | None,
    not_after: int | None,
) -> list[int]:
    rows = window
    if not_before is not None:
        rows = [position for position in rows if position > not_before]
    if not_after is not None:
        rows = [position for position in rows if position < not_after]
    return rows


def _earliest_contained_sentence(
    item: LocalItem,
    index: BilaraIndex,
    not_before: int | None,
    not_after: int | None,
    previous_norm: str | None,
) -> int | None:
    """Earliest later sentence that is in this paragraph and not the previous one.

    Used when the opening itself is an edition line with no segment, and the
    rest of the paragraph is present. Volume 9 does not ask for this.
    """
    if not index.match.contained_sentence_start:
        return None
    local_norm = _local_norm(item)
    window = _page_window_indices(
        index,
        item.pages,
        extra_high_pages=max(0, index.match.forward_pages),
    )
    window = _positions_between(window, not_before, not_after)
    for position in window:
        head = _segment_head(index.segments[position])
        if len(head) < 16:
            continue
        probe = head[:24]
        if probe not in local_norm:
            continue
        if previous_norm and probe in previous_norm:
            continue
        return position
    return None


def _resolve_opening(
    item: LocalItem,
    index: BilaraIndex,
    not_before: int | None,
    not_after: int | None = None,
    previous_norm: str | None = None,
) -> _StartDecision:
    """Opening that follows the previous item.

    Volume 9's decisions already do. A unique hit on an earlier copy of a
    refrain is dropped, and the search then continues onto later printed
    pages only when the spec asks for that. The low page of the window stays.
    """
    local_norm = _local_norm(item)
    window = _page_window_indices(index, item.pages)
    decision = _decide_start(
        local_norm,
        window,
        index,
        not_before=not_before,
        not_after=not_after,
    )
    if _start_is_ordered(decision, not_before, not_after):
        return decision
    too_early = (
        decision.index is not None
        and not_before is not None
        and decision.index <= not_before
    )
    if not too_early and index.match.forward_pages <= 0:
        return decision
    narrowed = _positions_between(window, not_before, not_after)
    if narrowed and narrowed != window:
        retried = _decide_start(
            local_norm,
            narrowed,
            index,
            not_before=not_before,
            not_after=not_after,
        )
        if _start_is_ordered(retried, not_before, not_after):
            return _StartDecision(retried.index, (), f"after-previous {retried.reason}")
    if index.match.forward_pages > 0:
        widened = _page_window_indices(
            index,
            item.pages,
            extra_high_pages=index.match.forward_pages,
        )
        widened = _positions_between(widened, not_before, not_after)
        if widened and widened != narrowed:
            retried = _decide_start(
                local_norm,
                widened,
                index,
                not_before=not_before,
                not_after=not_after,
            )
            if _start_is_ordered(retried, not_before, not_after):
                return _StartDecision(retried.index, (), f"later-page {retried.reason}")
    if too_early:
        return _StartDecision(None, decision.candidates, "starts before the previous item")
    return decision


def _opening_decisions(
    local_items: dict[int, LocalItem],
    index: BilaraIndex,
) -> dict[int, _StartDecision]:
    """Opening decision for every item, in order.

    The first pass uses the previous resolved start only. A remaining tie is
    then cut by the next item whose start was resolved on its own. A start
    produced by that second pass is not used to cut a further item.
    """
    cached = getattr(index, "_opening_cache", None)
    if cached is not None and cached[0] is local_items:
        return cached[1]
    decisions: dict[int, _StartDecision] = {}
    last_resolved: int | None = None
    previous_norm: str | None = None
    for number in sorted(local_items):
        item = local_items[number]
        decision = _resolve_opening(
            item,
            index,
            last_resolved,
            previous_norm=previous_norm,
        )
        decisions[number] = decision
        previous_norm = _local_norm(item)
        if decision.index is not None:
            last_resolved = decision.index
    numbers = sorted(local_items)
    for offset, number in enumerate(numbers):
        if decisions[number].index is not None:
            continue
        next_resolved = next(
            (
                decisions[later].index
                for later in numbers[offset + 1 :]
                if decisions[later].index is not None
            ),
            None,
        )
        if next_resolved is None:
            continue
        previous = next(
            (
                decisions[earlier].index
                for earlier in reversed(numbers[:offset])
                if decisions[earlier].index is not None
            ),
            None,
        )
        earlier_number = next(
            (earlier for earlier in reversed(numbers[:offset]) if earlier in local_items),
            None,
        )
        item = local_items[number]
        decision = _resolve_opening(
            item,
            index,
            previous,
            not_after=next_resolved,
            previous_norm=None if earlier_number is None else _local_norm(local_items[earlier_number]),
        )
        if decision.index is not None:
            decisions[number] = decision
    for offset, number in enumerate(numbers):
        if decisions[number].index is not None:
            continue
        next_resolved = next(
            (
                decisions[later].index
                for later in numbers[offset + 1 :]
                if decisions[later].index is not None
            ),
            None,
        )
        previous = next(
            (
                decisions[earlier].index
                for earlier in reversed(numbers[:offset])
                if decisions[earlier].index is not None
            ),
            None,
        )
        earlier_number = numbers[offset - 1] if offset else None
        contained = _earliest_contained_sentence(
            local_items[number],
            index,
            previous,
            next_resolved,
            None if earlier_number is None else _local_norm(local_items[earlier_number]),
        )
        if contained is not None:
            decisions[number] = _StartDecision(contained, (), "contained-sentence")
    index._opening_cache = (local_items, decisions)
    return decisions


def _opening_starts(
    local_items: dict[int, LocalItem],
    index: BilaraIndex,
) -> dict[int, int | None]:
    """Opening segment of every item, in order."""
    return {
        number: decision.index
        for number, decision in _opening_decisions(local_items, index).items()
    }


def map_local_item(
    local_item: LocalItem,
    index: BilaraIndex,
    *,
    last_item: bool = False,
    next_item: LocalItem | None = None,
    not_before: int | None = None,
    not_after: int | None = None,
    resolved_start: int | None = None,
    resolved_next: int | None = None,
) -> dict[str, Any]:
    local_norm = _local_norm(local_item)
    window = _page_window_indices(index, local_item.pages)
    if resolved_start is None:
        decision = _decide_start(
            local_norm,
            window,
            index,
            not_before=not_before,
            not_after=not_after,
        )
        if decision.index is None:
            if decision.candidates:
                raise AmbiguousMapping(local_item.item, list(decision.candidates), decision.reason)
            raise ValueError(
                f"No Bilara start segment for volume {local_item.volume} item {local_item.item}"
            )
        start_index = decision.index
    else:
        start_index = resolved_start
    if resolved_start is None and resolved_next is None:
        next_start = _next_start_index(next_item, index, not_before=start_index)
    else:
        next_start = resolved_next
    if next_start is not None and next_start <= start_index:
        next_start = None
    end_cap = next_start - 1 if next_start is not None else None
    end_index = _find_end_index(
        local_norm,
        start_index,
        window,
        index,
        next_start=next_start,
        abbreviated=_local_abbreviates(local_item.text),
    )
    end_index = _extend_closing_segments(
        local_norm,
        start_index,
        end_index,
        index,
        last_item=last_item,
        cap=end_cap,
    )
    if next_start is not None and end_index >= next_start:
        end_index = next_start - 1
    if end_index < start_index:
        end_index = start_index
    sutta_uid = index.segments[start_index].sutta_uid
    if next_item is not None and next_start is not None and next_start > end_index:
        end_index = _extend_through_own_wording(
            local_norm,
            _local_norm(next_item),
            end_index,
            next_start - 1,
            index,
            sutta_uid,
        )
    elif next_start is None:
        # The last paragraph can run past the printed-page window. sya10
        # keeps the end of DN 23 on pages the Siam book does not number.
        cap = end_index
        for position in range(end_index, len(index.segments)):
            if index.segments[position].sutta_uid != sutta_uid:
                break
            cap = position
        if cap > end_index:
            end_index = _extend_through_own_wording(
                local_norm,
                "",
                end_index,
                cap,
                index,
                sutta_uid,
            )

    mapped = index.segments[start_index : end_index + 1]
    english_by_segment = {segment.segment_id: segment.english for segment in mapped}
    pali_by_segment = {segment.segment_id: segment.pali for segment in mapped}
    special = _classify_segments(mapped)
    return {
        "volume": local_item.volume,
        "item": local_item.item,
        "local_pages": list(local_item.pages),
        "local_text": local_item.text,
        "sutta_uid": mapped[0].sutta_uid,
        "first_segment_id": mapped[0].segment_id,
        "last_segment_id": mapped[-1].segment_id,
        "bilara_segment_ids": [segment.segment_id for segment in mapped],
        "pali_by_segment": pali_by_segment,
        "english_by_segment": english_by_segment,
        "empty_english_segments": special["empty_english_segments"],
        "empty_english_segment_ids": special["empty_english_segments"],
        "has_empty_english": bool(special["empty_english_segments"]),
        "special_cases": {
            "headings": special["headings"],
            "pe_segments": special["pe_segments"],
            "colophon_segments": special["colophon_segments"],
            "uddana_segments": special["uddana_segments"],
        },
    }


def map_pali_item(
    volume: VolumeRef,
    item: int,
    *,
    db_path: Path | str | None = None,
    bilara_dir: Path | str | None = None,
    items: dict[int, LocalItem] | None = None,
    index: BilaraIndex | None = None,
) -> dict[str, Any]:
    """Map one local Pāli item through the spec for ``volume``.

    ``volume`` may be a registered id (``9``, ``"sya-9"``, ``"volume-9"``)
    or a ``VolumeMappingSpec``. A spec object can be unvalidated; an
    unknown id cannot.
    """
    spec = resolve_mapping_spec(volume)
    local_items = items if items is not None else load_local_items(spec, db_path=db_path)
    if item not in local_items:
        raise KeyError(
            f"{spec.identifier} (pali_siam volume {spec.local_pali.volume}) "
            f"has no local item {item}"
        )
    bilara = index if index is not None else load_bilara_index(spec, bilara_dir=bilara_dir)
    decisions = _opening_decisions(local_items, bilara)
    decision = decisions[item]
    if decision.index is None:
        if decision.candidates:
            raise AmbiguousMapping(item, list(decision.candidates), decision.reason)
        raise ValueError(
            f"No Bilara start segment for volume {spec.local_pali.volume} item {item}"
        )
    previous = decisions.get(item - 1)
    following = decisions.get(item + 1)
    previous_item = local_items.get(item - 1)
    start_index = _reclaim_leading_segments(
        _local_norm(local_items[item]),
        None if previous_item is None else _local_norm(previous_item),
        decision.index,
        bilara,
    )
    return map_local_item(
        local_items[item],
        bilara,
        last_item=item == max(local_items),
        next_item=local_items.get(item + 1),
        not_before=None if previous is None else previous.index,
        not_after=None if following is None else following.index,
        resolved_start=start_index,
        resolved_next=None if following is None else following.index,
    )


def map_volume_items(
    volume: VolumeRef,
    *,
    db_path: Path | str | None = None,
    bilara_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Map every local item for a registered id or an explicit spec."""
    spec = resolve_mapping_spec(volume)
    items = load_local_items(spec, db_path=db_path)
    index = load_bilara_index(spec, bilara_dir=bilara_dir)
    return [
        map_pali_item(
            spec,
            item_number,
            items=items,
            index=index,
        )
        for item_number in sorted(items)
    ]


if __name__ == "__main__":
    mapping = map_pali_item("sya-9", 1)
    print(
        f"item {mapping['item']}: {mapping['first_segment_id']}–"
        f"{mapping['last_segment_id']} ({len(mapping['bilara_segment_ids'])} segments)"
    )

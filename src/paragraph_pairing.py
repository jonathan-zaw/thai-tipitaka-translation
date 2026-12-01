"""Pair frozen English draft lines with source paragraphs. A read-only prototype.

Nothing in the renderers imports this module, and it writes no file. A
pairing is a machine-generated candidate. It records which English line
goes with which source paragraph and the evidence for that, or the reason
a paragraph was left unpaired. It does not say the English is correct, it
calls no model, and ``accepted_translation`` stays false.

Source paragraphs come from the page geometry (the guide or preface
detector's rows for prose, the printed lines in reading order for a
contents page). English lines are the non-empty lines of a frozen draft.
Both sides get stable ids: ``v9:p<pdf page>:s<ordinal>`` for a source item
and the draft line's index. A short SHA-256 prefix of each source text is
kept so a later change to the geometry shows up as a changed fingerprint.

Policy, in order of strength:

* **Established.** A numbered anchor (``๑.``, ``4.4``) that appears exactly
  once among the source paragraphs and exactly once among the English
  lines. A contents page's destination numbers when the whole sequence of
  numbers is identical on both sides. A gap between two such anchors that
  holds one source paragraph and one English line. A gap of several
  paragraphs only when numbered headings, an equals sign, or elimination
  leave one candidate for each.
* **Supported.** A paragraph in a run next to an established anchor, when
  the page has the same number of source paragraphs and English lines,
  the Thai-letter count and English-word count agree (correlation at
  least ``MIN_CORRELATION``), no paragraph is a length outlier, every
  established pairing sits at the same position, and the paragraph is not
  part of a hanging list. Count and length shape never pair a paragraph on
  their own.
* **Refused.** Everything else, with the reason: counts differ, a
  correlation below the minimum, an outlier, anchors that cross, a gap
  whose order is not fixed, or a hanging-list paragraph with no unique
  anchor.

A bracketed folio is paired by its value and removed from both sides
first. A draft may print it at the other end of the page.
"""

from __future__ import annotations

import hashlib
import re
import statistics
from dataclasses import dataclass, field
from typing import Sequence


MIN_CORRELATION = 0.95
"""Thai-letter count against English-word count, over the page's paragraphs."""

OUTLIER_FACTOR = 2.5
"""A paragraph whose English words per Thai letter is this many times above
or below the page median is a length outlier."""

OUTLIER_MIN_LETTERS = 25
"""Shorter paragraphs are too small for the ratio to mean anything."""

SHAPE_MARGIN = 0.25
"""How much better the printed order must fit the lengths than a swap."""

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_FOLIO = re.compile(r"^\[\s*([๐-๙0-9]{1,3})\s*\]$|^([๐-๙0-9]{1,3})$")
_BRACKET_FOLIO = re.compile(r"^\[\s*([๐-๙0-9]{1,3})\s*\]$")
_NUMBER_LINE = re.compile(r"^\s*([๐-๙0-9]{1,3})\s*$")
_ANCHOR = re.compile(r"^\s*(?:[\[(]\s*)?([๐-๙0-9]{1,3}(?:\.[๐-๙0-9]{1,3})*)\s*[\])]?\.?(?=\s|$)")
_THAI_LETTER = re.compile(r"[ก-ฺเ-๎]")
_WORD = re.compile(r"[^\W\d_]+")


@dataclass(frozen=True)
class SourceItem:
    """One source paragraph or printed line, in reading order."""

    index: int
    text: str
    kind: str
    hanging: bool = False
    line_id: str = ""

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text.strip().encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class Pair:
    source_id: str
    source_index: int
    english_index: int
    english: str
    status: str
    basis: str
    evidence: str
    fingerprint: str


@dataclass(frozen=True)
class Refusal:
    subject: str
    reason: str


@dataclass(frozen=True)
class PagePairing:
    """The pairings and refusals for one page. Nothing here is accepted."""

    pdf_page: int
    form: str
    pairs: tuple[Pair, ...]
    refusals: tuple[Refusal, ...]
    notes: tuple[str, ...]
    stats: dict = field(default_factory=dict)
    certifies_semantic_accuracy: bool = False
    accepted_translation: bool = False
    model_called: bool = False

    def paired_sources(self) -> set[int]:
        return {pair.source_index for pair in self.pairs}


def source_id(pdf_page: int, index: int) -> str:
    return f"v9:p{pdf_page}:s{index}"


def english_lines(draft_text: str) -> list[str]:
    return [line.strip() for line in (draft_text or "").splitlines() if line.strip()]


def prose_items(rows) -> list[SourceItem]:
    """Source items from geometry rows, without the corner number. Order is kept."""
    items: list[SourceItem] = []
    for row in rows:
        if row.kind == "page_number":
            continue
        items.append(SourceItem(len(items), row.left, row.kind, hanging=len(row.edges) >= 2))
    return items


def folio_item(rows) -> str | None:
    for row in rows:
        if row.kind == "page_number":
            return row.left
    return None


def contents_items(layout) -> list[SourceItem]:
    """Printed lines in reading order, kinded as folio, number or text."""
    items: list[SourceItem] = []
    for line in sorted(layout.lines, key=lambda line: line.reading_order):
        text = line.text.strip()
        if not text:
            continue
        if _BRACKET_FOLIO.match(text):
            kind = "folio"
        elif _NUMBER_LINE.match(text):
            kind = "number"
        else:
            kind = "text"
        items.append(SourceItem(len(items), text, kind, line_id=line.line_id))
    return items


def folio_pair(items: Sequence[SourceItem], english: Sequence[str]) -> tuple[SourceItem, str] | None:
    """The source folio and the draft line with the same number, or None."""
    folios = [item for item in items if item.kind == "folio"]
    if len(folios) != 1:
        return None
    matches = [line for line in english if _BRACKET_FOLIO.match(line) and _digits(line) == _digits(folios[0].text)]
    return (folios[0], matches[0]) if len(matches) == 1 else None


def pair_prose_page(
    pdf_page: int,
    items: Sequence[SourceItem],
    folio: str | None,
    english: Sequence[str],
) -> PagePairing:
    """Pair a prose page's paragraphs with the draft's lines."""
    pairs: list[Pair] = []
    refusals: list[Refusal] = []
    notes: list[str] = []
    lines = list(english)
    eng_folio = [index for index, line in enumerate(lines) if _FOLIO.match(line)]
    body = [(index, line) for index, line in enumerate(lines) if index not in eng_folio]
    texts = [line for _index, line in body]
    stats: dict = {"source_paragraphs": len(items), "english_lines": len(texts)}

    if folio is not None and eng_folio:
        if _digits(folio) == _digits(lines[eng_folio[0]]):
            where = "start" if eng_folio[0] == 0 else "end" if eng_folio[0] == len(lines) - 1 else "inside"
            notes.append(f"folio {folio.strip()} matches draft line {lines[eng_folio[0]]!r} by value; the draft prints it at the {where}")
        else:
            refusals.append(Refusal("folio", f"folio {folio.strip()} differs from draft line {lines[eng_folio[0]]!r}"))
    elif folio is not None:
        notes.append("the source has a folio and the draft has none")

    anchors = _unique_anchor_pairs(items, texts)
    crossing = _crossing(anchors)
    if crossing:
        refusals.append(Refusal("anchors", f"numbered anchors cross each other ({crossing}), so none was used"))
        anchors = []
    for source_index, english_index, value in anchors:
        pairs.append(_pair(pdf_page, items[source_index], body[english_index][0], body[english_index][1], "established", "anchor", f"unique anchor {value} on both sides"))

    # Gaps between two established anchors.
    paired_src = {source for source, _e, _v in anchors}
    paired_eng = {english for _s, english, _v in anchors}
    for (s0, e0, v0), (s1, e1, v1) in zip(anchors, anchors[1:]):
        src_gap = list(range(s0 + 1, s1))
        eng_gap = list(range(e0 + 1, e1))
        if not src_gap and not eng_gap:
            continue
        label = f"gap between anchors {v0} and {v1}"
        if len(src_gap) != len(eng_gap):
            for index in src_gap:
                refusals.append(Refusal(source_id(pdf_page, index), f"{label}: {len(src_gap)} source paragraphs against {len(eng_gap)} English lines"))
            continue
        if len(src_gap) == 1:
            pairs.append(_pair(pdf_page, items[src_gap[0]], body[eng_gap[0]][0], body[eng_gap[0]][1], "established", "gap", f"{label} holds one paragraph on each side"))
            paired_src.add(src_gap[0])
            paired_eng.add(eng_gap[0])
            continue
        fixed, identity, best = _order_is_fixed(
            [_letters(items[s].text) for s in src_gap],
            [_words(texts[e]) for e in eng_gap],
            _median_ratio(anchors, items, texts),
        )
        if fixed:
            for s, e in zip(src_gap, eng_gap):
                pairs.append(
                    _pair(
                        pdf_page,
                        items[s],
                        body[e][0],
                        body[e][1],
                        "established",
                        "gap",
                        f"{label}: {len(src_gap)} paragraphs, printed order scores {identity:.2f} against {best:.2f} for the best other order",
                    )
                )
                paired_src.add(s)
                paired_eng.add(e)
        else:
            for index in src_gap:
                refusals.append(Refusal(source_id(pdf_page, index), f"{label} holds {len(src_gap)} paragraphs and their lengths do not fix their order"))

    # Support from count and shape. It needs an established anchor on the page.
    refused_already = {refusal.subject for refusal in refusals}
    remaining = [
        item for item in items if item.index not in paired_src and source_id(pdf_page, item.index) not in refused_already
    ]
    if remaining:
        reasons = _support_blockers(items, texts, anchors, stats)
        if reasons:
            for item in remaining:
                refusals.append(Refusal(source_id(pdf_page, item.index), "; ".join(reasons)))
        else:
            for item in remaining:
                if item.hanging:
                    refusals.append(Refusal(source_id(pdf_page, item.index), "hanging-list paragraph with no unique anchor is never paired by shape"))
                    continue
                if not _next_to_anchor(item.index, paired_src, len(items)):
                    refusals.append(Refusal(source_id(pdf_page, item.index), "no established anchor adjoins this run, so count and shape alone cannot pair it"))
                    continue
                pairs.append(
                    _pair(
                        pdf_page,
                        item,
                        body[item.index][0],
                        body[item.index][1],
                        "supported",
                        "count+shape",
                        f"equal counts ({len(items)}), correlation {stats['correlation']:.3f}, no outlier, established anchors sit at the same positions",
                    )
                )
                paired_src.add(item.index)
                paired_eng.add(item.index)
    outliers = _outliers(pairs, items, texts)
    if outliers:
        kept = []
        for pair in pairs:
            if pair.source_index in outliers:
                refusals.append(Refusal(pair.source_id, f"length outlier: {outliers[pair.source_index]}; withdrawn although {pair.basis} proposed it"))
            else:
                kept.append(pair)
        pairs = kept
    stats["paired"] = len(pairs)
    stats["refused"] = len({r.subject for r in refusals if r.subject.startswith("v9:")})
    return PagePairing(pdf_page, "prose", tuple(sorted(pairs, key=lambda pair: pair.source_index)), tuple(refusals), tuple(notes), stats)


def pair_contents_page(
    pdf_page: int,
    items: Sequence[SourceItem],
    english: Sequence[str],
) -> PagePairing:
    """Pair a contents page by its destination numbers, then the lines between them."""
    pairs: list[Pair] = []
    refusals: list[Refusal] = []
    notes: list[str] = []
    src_folio = [item for item in items if item.kind == "folio"]
    eng_folio = [i for i, line in enumerate(english) if _BRACKET_FOLIO.match(line)]
    if src_folio and eng_folio:
        same = _digits(src_folio[0].text) == _digits(english[eng_folio[0]])
        where = "start" if eng_folio[0] == 0 else "end" if eng_folio[0] == len(english) - 1 else "inside"
        notes.append(
            f"folio {src_folio[0].text} {'matches' if same else 'differs from'} draft line {english[eng_folio[0]]!r}; "
            f"printed at the {where} of the draft and at position {src_folio[0].index} of the source"
        )
        if not same:
            refusals.append(Refusal("folio", "folio values differ"))
    body_items = [item for item in items if item.kind != "folio"]
    body_eng = [(i, line) for i, line in enumerate(english) if i not in eng_folio]
    src_numbers = [item for item in body_items if item.kind == "number"]
    eng_numbers = [(k, line) for k, (_i, line) in enumerate(body_eng) if _NUMBER_LINE.match(line)]
    stats = {
        "source_lines": len(body_items),
        "english_lines": len(body_eng),
        "source_numbers": len(src_numbers),
        "english_numbers": len(eng_numbers),
    }
    if [_digits(i.text) for i in src_numbers] != [_digits(line) for _k, line in eng_numbers] or len(src_numbers) < 3:
        refusals.append(Refusal("page", f"the destination numbers differ or are too few ({len(src_numbers)} source, {len(eng_numbers)} English)"))
        stats.update(paired=0, refused=len(body_items))
        return PagePairing(pdf_page, "contents", (), tuple(refusals), tuple(notes), stats)
    notes.append(f"the sequence of {len(src_numbers)} destination numbers is identical on both sides")
    src_positions = [body_items.index(item) for item in src_numbers]
    eng_positions = [k for k, _line in eng_numbers]
    bounds_s = [-1, *src_positions]
    bounds_e = [-1, *eng_positions]
    for n, (item, (k, line)) in enumerate(zip(src_numbers, eng_numbers)):
        pairs.append(
            _pair(
                pdf_page,
                item,
                body_eng[k][0],
                line,
                "established",
                "number",
                f"destination number {_digits(item.text)} is entry {n + 1} of {len(src_numbers)} on both sides",
            )
        )
    for n in range(len(src_numbers)):
        src_gap = [body_items[i] for i in range(bounds_s[n] + 1, bounds_s[n + 1])]
        eng_gap = [(k, body_eng[k]) for k in range(bounds_e[n] + 1, bounds_e[n + 1])]
        label = (
            f"lines between the page start and destination number {n + 1}"
            if n == 0
            else f"lines between destination numbers {n} and {n + 1}"
        )
        if not src_gap and not eng_gap:
            continue
        if len(src_gap) != len(eng_gap):
            for item in src_gap:
                refusals.append(Refusal(source_id(pdf_page, item.index), f"{label}: {len(src_gap)} source lines against {len(eng_gap)} English lines"))
            continue
        if len(src_gap) == 1:
            _k, (i, line) = eng_gap[0]
            pairs.append(_pair(pdf_page, src_gap[0], i, line, "established", "gap", f"{label}: one line on each side"))
            continue
        matched = _pair_inside_gap(pdf_page, src_gap, eng_gap, label)
        if matched is None:
            for item in src_gap:
                refusals.append(Refusal(source_id(pdf_page, item.index), f"{label}: {len(src_gap)} lines with no numbered heading, equals sign or elimination to fix their order"))
        else:
            pairs.extend(matched)
    stats["paired"] = len(pairs)
    stats["refused"] = len({r.subject for r in refusals if r.subject.startswith("v9:")})
    return PagePairing(pdf_page, "contents", tuple(sorted(pairs, key=lambda pair: pair.source_index)), tuple(refusals), tuple(notes), stats)


def _pair_inside_gap(pdf_page: int, src_gap, eng_gap, label: str) -> list[Pair] | None:
    """Pair several lines between two numbers using numbered headings and equals signs."""
    pairs: list[Pair] = []
    free_s = list(src_gap)
    free_e = list(eng_gap)
    for kind, test in (("numbered heading", lambda t: _anchor_value(t)), ("equals sign", lambda t: "=" if " = " in t else None)):
        s_hits = [(item, test(item.text)) for item in free_s if test(item.text)]
        e_hits = [((k, (i, line)), test(line)) for (k, (i, line)) in free_e if test(line)]
        for item, value in s_hits:
            same_s = [x for x in s_hits if x[1] == value]
            same_e = [x for x in e_hits if x[1] == value]
            if len(same_s) == 1 and len(same_e) == 1:
                (k, (i, line)), _v = same_e[0]
                pairs.append(_pair(pdf_page, item, i, line, "established", "gap", f"{label}: the only {kind} {value!r} on each side"))
                free_s = [x for x in free_s if x is not item]
                free_e = [x for x in free_e if x[0] != k]
    if len(free_s) == 1 and len(free_e) == 1 and pairs:
        _k, (i, line) = free_e[0]
        pairs.append(_pair(pdf_page, free_s[0], i, line, "established", "gap", f"{label}: the one line left on each side after the anchors"))
        free_s, free_e = [], []
    if free_s or free_e or not pairs:
        return None
    return pairs


def _pair(pdf_page: int, item: SourceItem, english_index: int, english: str, status: str, basis: str, evidence: str) -> Pair:
    return Pair(source_id(pdf_page, item.index), item.index, english_index, english, status, basis, evidence, item.fingerprint)


def _digits(text: str) -> str:
    return re.sub(r"[^0-9]", "", text.translate(_THAI_DIGITS))


def _anchor_value(text: str) -> str | None:
    match = _ANCHOR.match(text)
    return None if match is None else match.group(1).translate(_THAI_DIGITS)


def _unique_anchor_pairs(items: Sequence[SourceItem], texts: Sequence[str]) -> list[tuple[int, int, str]]:
    src = [_anchor_value(item.text) for item in items]
    eng = [_anchor_value(text) for text in texts]
    found = []
    for index, value in enumerate(src):
        if value and src.count(value) == 1 and eng.count(value) == 1:
            found.append((index, eng.index(value), value))
    return found


def _crossing(anchors: Sequence[tuple[int, int, str]]) -> str:
    for (s0, e0, v0), (s1, e1, v1) in zip(anchors, anchors[1:]):
        if e1 <= e0:
            return f"{v0} before {v1} in the source but not in the draft"
    return ""


def _letters(text: str) -> int:
    return len(_THAI_LETTER.findall(text))


def _words(text: str) -> int:
    return len(_WORD.findall(text))


def _ratio(source: str, english: str) -> float:
    letters = _letters(source)
    return _words(english) / letters if letters else 0.0


def _correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 3:
        return None
    mean_l, mean_r = statistics.mean(left), statistics.mean(right)
    top = sum((a - mean_l) * (b - mean_r) for a, b in zip(left, right))
    bottom = (sum((a - mean_l) ** 2 for a in left) * sum((b - mean_r) ** 2 for b in right)) ** 0.5
    return top / bottom if bottom else None


def _order_is_fixed(letters: Sequence[int], words: Sequence[int], median_ratio: float) -> tuple[bool, float, float]:
    """The printed order must fit the lengths clearly better than every other order.

    Each order is scored by how far its English-words-per-Thai-letter
    ratios fall from the page median, on a log scale. Only gaps of up to
    four paragraphs are tried. The result is the verdict, the printed
    order's score and the best other order's score.
    """
    import itertools
    import math

    n = len(letters)
    if n < 2 or n > 4 or median_ratio <= 0 or any(value <= 0 for value in letters) or any(value <= 0 for value in words):
        return False, 0.0, 0.0

    def cost(order: Sequence[int]) -> float:
        return sum(abs(math.log(words[j] / letters[i]) - math.log(median_ratio)) for i, j in enumerate(order))

    identity = cost(range(n))
    others = [cost(order) for order in itertools.permutations(range(n)) if tuple(order) != tuple(range(n))]
    best = min(others)
    return identity + SHAPE_MARGIN <= best, identity, best


def _median_ratio(anchors, items: Sequence[SourceItem], texts: Sequence[str]) -> float:
    ratios = [_ratio(items[s].text, texts[e]) for s, e, _v in anchors]
    ratios = [r for r in ratios if r > 0]
    return statistics.median(ratios) if ratios else 0.0


def _next_to_anchor(index: int, paired: set[int], total: int) -> bool:
    """The run of unpaired paragraphs that holds ``index`` touches a paired one."""
    low = index
    while low - 1 >= 0 and (low - 1) not in paired:
        low -= 1
    high = index
    while high + 1 < total and (high + 1) not in paired:
        high += 1
    return (low - 1) in paired or (high + 1) in paired


def _support_blockers(items: Sequence[SourceItem], texts: Sequence[str], anchors, stats: dict) -> list[str]:
    reasons: list[str] = []
    if len(items) != len(texts):
        reasons.append(f"paragraph counts differ ({len(items)} source paragraphs, {len(texts)} English lines)")
        return reasons
    letters = [_letters(item.text) for item in items]
    words = [_words(text) for text in texts]
    corr = _correlation(letters, words)
    stats["correlation"] = corr
    if corr is None:
        reasons.append("too few paragraphs to compare lengths")
    elif corr < MIN_CORRELATION:
        reasons.append(f"Thai-letter and English-word counts correlate at {corr:.3f}, below {MIN_CORRELATION}")
    ratios = [w / l for w, l in zip(words, letters) if l]
    median = statistics.median(ratios) if ratios else 0
    stray = [
        i
        for i, (w, l) in enumerate(zip(words, letters))
        if l > OUTLIER_MIN_LETTERS and median and not (median / OUTLIER_FACTOR <= w / l <= median * OUTLIER_FACTOR)
    ]
    if stray:
        reasons.append("length outlier at " + ", ".join(f"s{i}" for i in stray))
    if not anchors:
        reasons.append("no unique numbered anchor on the page, and count and shape never pair a paragraph by themselves")
    elif any(s != e for s, e, _v in anchors):
        reasons.append("established anchors do not sit at the same positions as the count-and-shape pairing")
    return reasons


def _outliers(pairs: Sequence[Pair], items: Sequence[SourceItem], texts: Sequence[str]) -> dict[int, str]:
    ratios = {pair.source_index: _ratio(items[pair.source_index].text, pair.english) for pair in pairs}
    usable = [r for r in ratios.values() if r > 0]
    if len(usable) < 3:
        return {}
    median = statistics.median(usable)
    out: dict[int, str] = {}
    for pair in pairs:
        letters = _letters(items[pair.source_index].text)
        r = ratios[pair.source_index]
        if letters > OUTLIER_MIN_LETTERS and median and not (median / OUTLIER_FACTOR <= r <= median * OUTLIER_FACTOR):
            out[pair.source_index] = f"{r:.2f} English words per Thai letter against a page median of {median:.2f}"
    return out

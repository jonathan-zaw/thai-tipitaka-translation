"""Audit and correct Volume 9 scripture drafts against the Thai source. Read-only.

A scripture page prints numbered paragraph markers, ``[๒๒๘]`` in Thai and
``[228]`` in the English draft. A marker is a unique anchor, so it aligns a
Thai passage with its English passage without counting lines. This module
reads the stored Thai page and a stored draft and reports:

* whether the markers match in value and order, and which paragraphs
  are therefore aligned by a marker;
* the English words per Thai letter of each aligned paragraph, so a
  paragraph that is much shorter or longer than its page (a truncation,
  an omission or a duplication) stands out;
* the footnote count, ellipsis count and any Thai letters in the English;
* the current validator's verdict on the draft.

None of that shows the English is a correct translation. A reviewed
correction is data: a page, the exact English text to replace, the
replacement, and the Thai evidence. ``apply_corrections`` changes a copy of
the draft only when the old text occurs exactly once, and never writes a
file. Nothing here calls a model.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from page_structure import analyze_structure
from translation_validator import TranslationDraft, validate_translation


OUTLIER_FACTOR = 2.5
"""A paragraph whose English words per Thai letter is this many times above
or below its page's median is a length outlier."""

OUTLIER_MIN_LETTERS = 40
"""Shorter paragraphs are too small for the ratio to mean anything."""

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_THAI_MARKER = re.compile(r"\[\s*([๐-๙]{1,4})\s*\]")
_EN_MARKER = re.compile(r"(?m)^\s*\[\s*(\d{1,4})\s*\]")
_THAI_LETTER = re.compile(r"[ก-ฺเ-๎]")
_WORD = re.compile(r"[^\W\d_]+")
_ELLIPSIS = re.compile(r"\.\.\.|…")
_SUPERSCRIPT_LINE = re.compile(r"(?m)^[¹²³⁴⁵⁶⁷⁸⁹⁰]+ ")


@dataclass(frozen=True)
class AlignedParagraph:
    marker: str
    thai_letters: int
    english_words: int
    ratio: float


@dataclass(frozen=True)
class PageAudit:
    """What the checks found on one page. Nothing here certifies the English."""

    pdf_page: int
    validator_status: str
    validator_failures: tuple[str, ...]
    thai_markers: tuple[str, ...]
    english_markers: tuple[str, ...]
    markers_match: bool
    paragraphs: tuple[AlignedParagraph, ...]
    outliers: tuple[str, ...]
    thai_letters_in_english: int
    ellipses: tuple[int, int]
    certifies_semantic_accuracy: bool = False
    notes: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class Correction:
    """One reviewed replacement and the Thai that supports it."""

    pdf_page: int
    old: str
    new: str
    defect: str
    thai_evidence: str
    basis: str


def thai_markers(thai: str) -> list[str]:
    return [match.group(1).translate(_THAI_DIGITS) for match in _THAI_MARKER.finditer(thai)]


def english_markers(text: str) -> list[str]:
    return [match.group(1) for match in _EN_MARKER.finditer(text)]


def _split_thai(thai: str) -> dict[str, str]:
    parts = _THAI_MARKER.split(thai)
    return {parts[i].translate(_THAI_DIGITS): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _split_english(text: str) -> dict[str, str]:
    matches = list(_EN_MARKER.finditer(text))
    found: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        found[match.group(1)] = text[match.end() : end]
    return found


_THAI_FOOTNOTE_LINE = re.compile(r"^๑\s+\S")


def _thai_body(paragraph: str) -> str:
    """A Thai paragraph without the footnote lines that follow it on the page.

    The page's footnotes are numbered from one, so the block starts at a line
    that begins ``๑`` and a space (``๑ คำว่า ...``). A line in the prose that
    starts with another number, or with a number and a full stop, is not cut.
    """
    lines = paragraph.split("\n")
    for index, line in enumerate(lines):
        if index > 0 and _THAI_FOOTNOTE_LINE.match(line.strip()):
            return "\n".join(lines[:index])
    return paragraph


def _body(english: str) -> str:
    """The paragraph text without the footnote lines at the page foot."""
    first = _SUPERSCRIPT_LINE.search(english)
    return english if first is None else english[: first.start()]


def audit_page(
    pdf_page: int,
    thai: str,
    english: str,
    previous_thai: str | None = None,
    next_thai: str | None = None,
) -> PageAudit:
    """Compare one stored draft with its Thai page."""
    structure = analyze_structure(thai, previous_thai, next_thai, pdf_page=pdf_page)
    result = validate_translation(structure, TranslationDraft(text=english.strip(), form="prose"))
    failures = tuple(f"{check.code}: {check.reason}" for check in result.checks if check.status == "FAILED")
    t_marks, e_marks = thai_markers(thai), english_markers(english)
    thai_by, english_by = _split_thai(thai), _split_english(english)
    notes: list[str] = []
    paragraphs: list[AlignedParagraph] = []
    unique = [m for m in t_marks if t_marks.count(m) == 1 and e_marks.count(m) == 1]
    for marker in unique:
        letters = len(_THAI_LETTER.findall(_thai_body(thai_by.get(marker, ""))))
        words = len(_WORD.findall(_body(english_by.get(marker, ""))))
        paragraphs.append(AlignedParagraph(marker, letters, words, words / letters if letters else 0.0))
    usable = [p.ratio for p in paragraphs if p.thai_letters >= OUTLIER_MIN_LETTERS and p.ratio > 0]
    median = statistics.median(usable) if len(usable) >= 3 else 0.0
    outliers = tuple(
        p.marker
        for p in paragraphs
        if median and p.thai_letters >= OUTLIER_MIN_LETTERS and not (median / OUTLIER_FACTOR <= p.ratio <= median * OUTLIER_FACTOR)
    )
    if t_marks != e_marks:
        notes.append(f"markers differ: Thai {t_marks}, English {e_marks}")
    return PageAudit(
        pdf_page=pdf_page,
        validator_status=result.status,
        validator_failures=failures,
        thai_markers=tuple(t_marks),
        english_markers=tuple(e_marks),
        markers_match=t_marks == e_marks,
        paragraphs=tuple(paragraphs),
        outliers=outliers,
        thai_letters_in_english=len(_THAI_LETTER.findall(english)),
        ellipses=(len(_ELLIPSIS.findall(thai)), len(_ELLIPSIS.findall(english))),
        notes=tuple(notes),
    )


def apply_corrections(english: str, corrections: Sequence[Correction]) -> tuple[str, list[str]]:
    """Apply reviewed replacements to a copy. Each ``old`` must occur exactly once.

    Returns the corrected text and a list of refusals. A refused correction
    leaves the text as it was.
    """
    text = english
    refused: list[str] = []
    for correction in corrections:
        if not correction.old or text.count(correction.old) != 1:
            refused.append(
                f"page {correction.pdf_page}: {correction.defect!r}: the old text occurs {text.count(correction.old) if correction.old else 0} times, not once"
            )
            continue
        text = text.replace(correction.old, correction.new)
    return text, refused


def load_corrections(records: Sequence[Mapping[str, object]]) -> list[Correction]:
    return [
        Correction(
            pdf_page=int(record["pdf_page"]),
            old=str(record["old"]),
            new=str(record["new"]),
            defect=str(record["defect"]),
            thai_evidence=str(record["thai_evidence"]),
            basis=str(record["basis"]),
        )
        for record in records
    ]


def refuse_output_folder(out, protected_root) -> None:
    """Raise ValueError when ``out`` is, or is inside, the production output tree.

    Corrected drafts are proposals. They are written beside the audit report in a
    new folder and never into the folder that holds the stored drafts.
    """
    from pathlib import Path

    resolved, root = Path(out).resolve(), Path(protected_root).resolve()
    if resolved == root or root in resolved.parents:
        raise ValueError(f"Refusing to write corrected drafts into {out}: it is inside the production output tree {protected_root}")


def main(argv: Sequence[str] | None = None) -> int:
    """Audit every stored scripture draft and write corrected copies to a new folder.

    ``--out`` must be outside the production output tree (``data/output`` by
    default, or ``--protected-root``). The audit report and each corrected draft
    are written there. The stored drafts, PDFs and checks are only read.
    """
    import argparse
    import json
    from pathlib import Path

    from collection_batch import PROJECT_ROOT

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--corrections", type=Path, default=PROJECT_ROOT / "data" / "corrections" / "volume9_scripture.json")
    parser.add_argument("--volume-dir", type=Path, default=PROJECT_ROOT / "data" / "output" / "v9_english")
    parser.add_argument("--protected-root", type=Path, default=PROJECT_ROOT / "data" / "output")
    args = parser.parse_args(argv)
    out = args.out
    refuse_output_folder(out, args.protected_root)
    thai = {
        int(item["page"]): item["text"]
        for item in json.loads((PROJECT_ROOT / "data" / "output" / "extracted_pages.json").read_text(encoding="utf-8"))
    }
    category = {
        int(item["pdf_page"]): item["category"]
        for item in json.loads((PROJECT_ROOT / "data" / "output" / "page_classification.json").read_text(encoding="utf-8"))["results"]
    }
    corrections = load_corrections(json.loads(args.corrections.read_text(encoding="utf-8"))["corrections"])
    report: dict[str, dict] = {}
    out.mkdir(parents=True, exist_ok=True)
    for page in sorted(page for page, name in category.items() if name == "canonical scripture"):
        draft_path = args.volume_dir / "drafts" / f"page_{page:04d}.json"
        record = json.loads(draft_path.read_text(encoding="utf-8"))
        english = record["text"]
        mine = [c for c in corrections if c.pdf_page == page]
        fixed, refused = apply_corrections(english, mine)
        audit = audit_page(page, thai[page], fixed, thai.get(page - 1), thai.get(page + 1))
        report[str(page)] = {
            "validator_status": audit.validator_status,
            "validator_failures": list(audit.validator_failures),
            "markers_match": audit.markers_match,
            "outliers": list(audit.outliers),
            "thai_letters_in_english": audit.thai_letters_in_english,
            "corrections_applied": len(mine) - len(refused),
            "corrections_refused": refused,
            "certifies_semantic_accuracy": False,
        }
        if mine:
            corrected = dict(record)
            corrected["text"] = fixed
            corrected["accepted_translation"] = False
            corrected["correction_record"] = [vars(c) for c in mine]
            (out / f"page_{page:04d}.json").write_text(json.dumps(corrected, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    flagged = {page: item for page, item in report.items() if item["validator_status"] == "FAILED" or not item["markers_match"] or item["outliers"] or item["thai_letters_in_english"]}
    print(f"{len(report)} scripture pages audited; {len(flagged)} still flagged: {sorted(flagged, key=int)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

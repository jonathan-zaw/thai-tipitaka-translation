"""Repairs for a non-scripture reply that the checker can verify.

Each repair copies a value the package or an already accepted parallel
already has. Nothing here calls a model, invents a locator, or decides
that the English means what the Thai means.
"""

from __future__ import annotations

import re

from nonscripture_package import NonScriptureEntry, NonScripturePackage, ReviewLine
from nonscripture_prompt import ENTRIES, SOURCE_HEADING


_THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"
# The text layer of one printed locator encoded the digit ๖ as the letter ร.
# The glyph is the digit: it is wider than the letter ร and it is the only
# letter sitting between Thai digits in this volume's index. A letter inside
# a word, such as พราหมณ์, is not between digits and is left alone.
_THAI_DIGIT_LETTER = re.compile(rf"(?<=[{_THAI_DIGITS}])ร(?=[{_THAI_DIGITS}])")
_WESTERN_DIGIT_LETTER = re.compile(r"(?<=\d)ร(?=\d)")

# Page 64 already renders ฎีกาปกรณวิเสส as "Subcommentaries on Special Treatises".
# The commentary heading on the previous page uses the same noun.
_APPROVED_HEADINGS = {
    "อรรถกถาปกรณวิเสส": "Commentaries on Special Treatises",
}


def repair_misencoded_digit(text: str) -> str:
    """Replace the one misencoded digit. Other letters stay as printed."""
    replaced = _THAI_DIGIT_LETTER.sub("๖", text)
    return _WESTERN_DIGIT_LETTER.sub("6", replaced)


def repair_package_glyphs(package: NonScripturePackage) -> NonScripturePackage:
    """Return the package with that digit corrected in source text."""
    entries = tuple(_repair_entry(entry) for entry in package.entries)
    unresolved = tuple(
        ReviewLine(line.line_id, repair_misencoded_digit(line.text)) for line in package.unresolved_lines
    )
    if entries == package.entries and unresolved == package.unresolved_lines:
        return package
    return NonScripturePackage(
        kind=package.kind,
        status=package.status,
        confirmed=package.confirmed,
        entries=entries,
        unresolved_lines=unresolved,
        source_line_ids=package.source_line_ids,
        notes=package.notes,
        human_review_phrases=package.human_review_phrases,
        continuation_line_ids=package.continuation_line_ids,
        certifies_semantic_accuracy=package.certifies_semantic_accuracy,
    )


def repair_nonscripture_reply(package: NonScripturePackage, text: str) -> tuple[str, tuple[str, ...]]:
    """Apply the repairs that the stored reply can support.

    The returned names say which rules changed the text. A reply that
    already matches the package is returned unchanged.
    """
    if not isinstance(package, NonScripturePackage):
        raise TypeError("The repair accepts a non-scripture package")
    applied: list[str] = []
    current = text
    repaired = repair_misencoded_digit(current)
    if repaired != current:
        applied.append("misencoded_digit")
        current = repaired
    repaired = _restore_source_heading(package, current)
    if repaired != current:
        applied.append("source_heading")
        current = repaired
    repaired = _fill_approved_heading(current)
    if repaired != current:
        applied.append("approved_heading")
        current = repaired
    repaired = _restore_copied_identifiers(package, current)
    if repaired != current:
        applied.append("copied_identifier")
        current = repaired
    return current, tuple(applied)


def _repair_entry(entry: NonScriptureEntry) -> NonScriptureEntry:
    source = repair_misencoded_digit(entry.source_text)
    related = tuple(repair_misencoded_digit(text) for text in entry.related_texts)
    if source == entry.source_text and related == entry.related_texts:
        return entry
    return NonScriptureEntry(
        kind=entry.kind,
        source_line_id=entry.source_line_id,
        source_text=source,
        related_line_ids=entry.related_line_ids,
        related_texts=related,
        evidence=entry.evidence,
    )


def _restore_source_heading(package: NonScripturePackage, text: str) -> str:
    """A front-matter reply can omit the heading and still pair every line."""
    if package.kind in ENTRIES or SOURCE_HEADING in text:
        return text
    thais = [
        line.split(":", 1)[1].strip()
        for line in text.splitlines()
        if line.strip().startswith("thai:")
    ]
    expected = [line.text.strip() for line in package.unresolved_lines]
    has_english = any(line.strip().startswith("english:") for line in text.splitlines())
    if not has_english or thais != expected:
        return text
    return f"{SOURCE_HEADING}\n{text.lstrip()}"


def _fill_approved_heading(text: str) -> str:
    """Fill one empty heading whose parallel rendering is already accepted."""
    lines = text.splitlines()
    out: list[str] = []
    for index, line in enumerate(lines):
        out.append(line)
        stripped = line.strip()
        if not stripped.startswith("thai:"):
            continue
        thai = stripped.split(":", 1)[1].strip()
        english = _APPROVED_HEADINGS.get(thai)
        if not english:
            continue
        nxt = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if nxt.startswith("english:"):
            continue
        out.append(f"english: {english}")
    repaired = "\n".join(out)
    if text.endswith("\n"):
        repaired += "\n"
    return repaired


def _restore_copied_identifiers(package: NonScripturePackage, text: str) -> str:
    """Put a copied locator back when the model changed only a Thai digit."""
    if package.kind not in ENTRIES:
        return text
    lines = text.splitlines()
    entry_index = -1
    related_index = 0
    unresolved_index = 0
    in_unresolved = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped == "UNRESOLVED LINES":
            in_unresolved = True
            out.append(line)
            continue
        if not in_unresolved and stripped.startswith("thai:"):
            entry_index += 1
            related_index = 0
            out.append(line)
            continue
        if not in_unresolved and _is_related_label(stripped):
            entry = package.entries[entry_index] if 0 <= entry_index < len(package.entries) else None
            if entry is not None and related_index < len(entry.related_texts):
                expected = entry.related_texts[related_index].strip()
                got = stripped.split(":", 1)[1].strip()
                if _digit_substitution(got, expected):
                    label = stripped.split(":", 1)[0]
                    line = f"{label}: {expected}"
                related_index += 1
            out.append(line)
            continue
        if in_unresolved and stripped.startswith("locator:"):
            if unresolved_index < len(package.unresolved_lines):
                expected = package.unresolved_lines[unresolved_index].text.strip()
                got = stripped.split(":", 1)[1].strip()
                if _digit_substitution(got, expected):
                    line = f"locator: {expected}"
            unresolved_index += 1
            out.append(line)
            continue
        if in_unresolved and stripped.startswith("thai:"):
            unresolved_index += 1
        out.append(line)
    repaired = "\n".join(out)
    if text.endswith("\n"):
        repaired += "\n"
    return repaired


def _is_related_label(stripped: str) -> bool:
    return stripped.startswith(("locator:", "attribute:", "description thai:"))


def _digit_substitution(got: str, expected: str) -> bool:
    """True when the copy differs only by Thai digits and is not identical."""
    if got == expected or len(got) != len(expected):
        return False
    digits = set(_THAI_DIGITS)
    changed = False
    for left, right in zip(got, expected):
        if left == right:
            continue
        if left in digits and right in digits:
            changed = True
            continue
        return False
    return changed

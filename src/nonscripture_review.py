"""Structural review of a non-scripture reply.

The check compares the reply with the package. It does not call a model
and it does not decide whether the English says what the Thai says.
``certifies_semantic_accuracy`` stays false and ``status`` stays
``review_required``.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from nonscripture_package import NonScriptureEntry, NonScripturePackage, REVIEW_PHRASES
from nonscripture_prompt import ENTRIES, SOURCE_HEADING, UNRESOLVED_HEADING
from page_relationships import ABBREVIATIONS, COMMITTEE, INDEX
from page_strategy import BLANK_STRATEGY
from translation_validator import lines_with_thai_digits, lines_with_thai_letters


_THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"
_DIGIT_MAP = str.maketrans(_THAI_DIGITS, "0123456789")
_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_ORDINALS = ("zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
_TEENS = (
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def evaluate_nonscripture_response(
    package: NonScripturePackage,
    response_text: str,
) -> dict[str, Any]:
    """Check structure, completeness, and identifier fidelity in one reply."""
    if not isinstance(package, NonScripturePackage):
        raise TypeError("The non-scripture review accepts a non-scripture package")
    parsed = _parse_response(package, response_text)
    entry_mismatches, related_mismatches, identifier_mismatches = _entry_mismatches(package, parsed)
    unresolved_mismatches = _unresolved_mismatches(package, parsed)
    field_mixing = _field_mixing(package, parsed, response_text)
    missing_english = _missing_english(package, parsed)
    omitted_digits, converted_digits = _digit_report(package, parsed)
    invented = _invented(package, parsed)
    untranslated_thai = _untranslated_thai(package, parsed)
    retained_digits = _retained_thai_digits(package, parsed)
    locator_problems = _locator_problems(package, parsed)
    unresolved_abbreviations = _unresolved_abbreviations(package)
    invented_expansions = _invented_expansions(package, parsed)
    name_review = _name_review(package, parsed)
    role_report = _role_report(package, parsed)
    followed = parsed["followed_format"]
    structural_errors = bool(
        not followed
        or entry_mismatches
        or related_mismatches
        or identifier_mismatches
        or unresolved_mismatches
        or field_mixing
        or invented
        or locator_problems
        or invented_expansions
        or role_report["unsupported"]
    )
    completeness_errors = bool(
        missing_english
        or omitted_digits
        or untranslated_thai
        or retained_digits
        or name_review
        or role_report["missing"]
    )
    checks_passed = not structural_errors and not completeness_errors
    unverified = _unverified(package, parsed)
    return {
        "status": "review_required",
        "certifies_semantic_accuracy": False,
        "page_kind": package.kind,
        "structural_validity": "passed" if not structural_errors else "failed",
        "translation_completeness": "complete" if not completeness_errors and followed else "incomplete",
        "terminology_consistency": "no_warning",
        "semantic_accuracy": "uncertified",
        "human_approval": "absent",
        "followed_requested_format": followed,
        "programmatic_checks_passed": checks_passed,
        "source_field_mismatches": entry_mismatches,
        "related_field_mismatches": related_mismatches,
        "identifier_mismatches": identifier_mismatches,
        "unresolved_field_mismatches": unresolved_mismatches,
        "field_mixing": field_mixing,
        "missing_english": missing_english,
        "thai_digits_omitted": omitted_digits,
        "english_numerals": converted_digits,
        "invented_entries": invented,
        "untranslated_thai": untranslated_thai,
        "thai_digits_retained": retained_digits,
        "locator_problems": locator_problems,
        "unresolved_abbreviations": unresolved_abbreviations,
        "invented_expansions": invented_expansions,
        "name_review": name_review,
        "missing_role_english": role_report["missing"],
        "unresolved_roles": role_report["unresolved"],
        "unsupported_role_translations": role_report["unsupported"],
        "preserved_names": role_report["preserved"],
        "human_review_phrases": list(package.human_review_phrases),
        "semantically_unverified_phrases": unverified,
        "translation_quality": {
            "judgment": "human_review_required",
            "certifies_semantic_accuracy": False,
            "note": (
                "Structural checks do not show that the English says what the Thai says. "
                "Phrases without an approved local glossary entry need a human reader."
            ),
            "semantically_unverified_phrases": unverified,
        },
    }


def parse_nonscripture_response(package: NonScripturePackage, response_text: str) -> dict[str, Any]:
    """Return the reply rows. The check does not decide whether the English is right."""
    if not isinstance(package, NonScripturePackage):
        raise TypeError("The non-scripture review accepts a non-scripture package")
    return _parse_response(package, response_text)


def _parse_response(package: NonScripturePackage, response_text: str) -> dict[str, Any]:
    if package.kind == BLANK_STRATEGY and not package.unresolved_lines:
        followed = "BLANK PAGE" in response_text and "\nthai:" not in response_text and not response_text.startswith("thai:")
        return {"followed_format": followed, "entries": [], "unresolved": [], "destinations": []}
    if package.kind in ENTRIES:
        if ENTRIES[package.kind] not in response_text or UNRESOLVED_HEADING not in response_text:
            return {"followed_format": False, "entries": [], "unresolved": [], "destinations": []}
        start = response_text.rfind(ENTRIES[package.kind])
        body, _, unresolved_text = response_text[start:].partition(UNRESOLVED_HEADING)
        entries = _parse_blocks(body)
        unresolved = _parse_blocks(unresolved_text, locator_starts_row=True)
        return {
            "followed_format": True,
            "entries": entries,
            "unresolved": unresolved,
            "destinations": [item["destination"] for item in entries + unresolved if item.get("destination")],
        }
    if SOURCE_HEADING not in response_text:
        return {"followed_format": False, "entries": [], "unresolved": [], "destinations": []}
    start = response_text.rfind(SOURCE_HEADING)
    unresolved = _parse_blocks(response_text[start:])
    return {
        "followed_format": True,
        "entries": [],
        "unresolved": unresolved,
        "destinations": [item["destination"] for item in unresolved if item.get("destination")],
    }


def _parse_blocks(text: str, locator_starts_row: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if locator_starts_row and line.startswith("locator:"):
            if current is not None:
                rows.append(current)
                current = None
            copied = line.split(":", 1)[1].strip()
            rows.append(
                {
                    "thai": copied,
                    "english": copied,
                    "related": [],
                    "description_english": [],
                    "role_english": [],
                    "destination": "",
                    "copied_identifier": True,
                }
            )
            continue
        if line.startswith("description thai:"):
            if current is not None:
                current["related"].append(line.split(":", 1)[1].strip())
            continue
        if line.startswith("description english:"):
            if current is not None:
                current["description_english"].append(line.split(":", 1)[1].strip())
            continue
        if line.startswith("role english:"):
            if current is not None:
                current["role_english"].append(line.split(":", 1)[1].strip())
            continue
        if line.startswith("thai:"):
            if current is not None:
                rows.append(current)
            current = {
                "thai": line.split(":", 1)[1].strip(),
                "english": "",
                "related": [],
                "description_english": [],
                "role_english": [],
                "destination": "",
            }
            continue
        if current is None:
            continue
        if line.startswith("english:"):
            current["english"] = line.split(":", 1)[1].strip()
        elif line.startswith("locator:") or line.startswith("attribute:"):
            current["related"].append(line.split(":", 1)[1].strip())
        elif line.startswith("destination page number:"):
            current["destination"] = line.split(":", 1)[1].strip()
    if current is not None:
        rows.append(current)
    return rows


def _entry_mismatches(
    package: NonScripturePackage,
    parsed: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not parsed["followed_format"] or package.kind not in ENTRIES:
        return [], [], []
    rows = list(parsed["entries"])
    source_mismatches: list[dict[str, Any]] = []
    related_mismatches: list[dict[str, Any]] = []
    identifier_mismatches: list[dict[str, Any]] = []
    for index, entry in enumerate(package.entries):
        row = rows[index] if index < len(rows) else {"thai": "", "english": "", "related": []}
        if row.get("thai", "").strip() != entry.source_text.strip():
            source_mismatches.append(
                {
                    "index": index + 1,
                    "expected": entry.source_text.strip(),
                    "parsed": row.get("thai", "").strip(),
                }
            )
        expected_related = [text.strip() for text in entry.related_texts]
        parsed_related = [text.strip() for text in row.get("related", [])]
        if parsed_related != expected_related:
            related_mismatches.append(
                {"index": index + 1, "expected": expected_related, "parsed": parsed_related}
            )
        if package.kind == ABBREVIATIONS and row.get("english", "").strip() != entry.source_text.strip():
            identifier_mismatches.append(
                {
                    "index": index + 1,
                    "expected": entry.source_text.strip(),
                    "parsed": row.get("english", "").strip(),
                }
            )
    if len(rows) > len(package.entries):
        for index, row in enumerate(rows[len(package.entries) :], start=len(package.entries) + 1):
            source_mismatches.append(
                {"index": index, "expected": "", "parsed": row.get("thai", "").strip()}
            )
    return source_mismatches, related_mismatches, identifier_mismatches


def _unresolved_mismatches(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not parsed["followed_format"]:
        return []
    rows = list(parsed["unresolved"])
    mismatches: list[dict[str, Any]] = []
    expected = package.unresolved_lines
    for index, line in enumerate(expected):
        got = rows[index].get("thai", "").strip() if index < len(rows) else ""
        if got != line.text.strip():
            mismatches.append({"index": index + 1, "expected": line.text.strip(), "parsed": got})
    if len(rows) > len(expected):
        for index, row in enumerate(rows[len(expected) :], start=len(expected) + 1):
            mismatches.append({"index": index, "expected": "", "parsed": row.get("thai", "").strip()})
    return mismatches


def _field_mixing(
    package: NonScripturePackage,
    parsed: Mapping[str, Any],
    response_text: str,
) -> list[str]:
    found: list[str] = []
    if "destination page number:" in response_text or parsed["destinations"]:
        found.append("A destination field is present on a page that has no destination keys.")
    if package.kind == INDEX and any(row.get("description_english") for row in parsed["entries"]):
        found.append("An abbreviation description was attached to an index entry.")
    return found


def _missing_english(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, str]]:
    if not parsed["followed_format"]:
        return []
    missing: list[dict[str, str]] = []
    if package.kind in ENTRIES:
        rows = list(parsed["entries"])
        for index, entry in enumerate(package.entries, start=1):
            row = rows[index - 1] if index - 1 < len(rows) else {}
            if package.kind == ABBREVIATIONS:
                descriptions = row.get("description_english") or []
                for offset, source in enumerate(entry.related_texts):
                    english = descriptions[offset].strip() if offset < len(descriptions) else ""
                    if description_is_clear(source) and not english:
                        missing.append(
                            {
                                "index": str(index),
                                "thai": source.strip(),
                                "field": "description english",
                            }
                        )
            elif not str(row.get("english", "")).strip():
                missing.append({"index": str(index), "thai": entry.source_text.strip(), "field": "english"})
        rows = list(parsed["unresolved"])
        lines = package.unresolved_lines
    else:
        rows = list(parsed["unresolved"])
        lines = package.unresolved_lines
    for index, line in enumerate(lines):
        english = rows[index].get("english", "").strip() if index < len(rows) else ""
        if line.text.strip() and not english:
            missing.append({"index": str(index + 1), "thai": line.text.strip(), "field": "english"})
    return missing


def _digit_report(
    package: NonScripturePackage,
    parsed: Mapping[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not parsed["followed_format"]:
        return [], []
    pairs: list[tuple[str, str]] = []
    if package.kind in ENTRIES:
        for entry, row in zip(package.entries, parsed["entries"]):
            if package.kind == ABBREVIATIONS:
                for source, english in zip(entry.related_texts, row.get("description_english") or []):
                    pairs.append((source, english))
            else:
                pairs.append((_prose_without_inline_locator(entry), row.get("english", "")))
        for line, row in zip(package.unresolved_lines, parsed["unresolved"]):
            pairs.append((line.text, row.get("english", "")))
    else:
        for line, row in zip(package.unresolved_lines, parsed["unresolved"]):
            pairs.append((line.text, row.get("english", "")))
    converted: list[dict[str, str]] = []
    omitted: list[dict[str, str]] = []
    for source, english in pairs:
        for run in re.findall(f"[{_THAI_DIGITS}]+", source):
            rendered = _converted_number(run, english)
            if rendered is not None:
                converted.append({"source_text": source.strip(), "english": english.strip(), "thai_digits": run, "rendered_as": rendered})
            elif not re.search(rf"(?<![{_THAI_DIGITS}]){re.escape(run)}(?![{_THAI_DIGITS}])", english):
                omitted.append({"source_text": source.strip(), "english": english.strip(), "thai_digits": run})
    return omitted, converted


def _prose_without_inline_locator(entry: NonScriptureEntry) -> str:
    """Drop a locator that is already copied from inside the source line.

    Those digits stay in the locator field. They are not rewritten as prose.
    """
    text = entry.source_text
    for piece in entry.related_texts[len(entry.related_line_ids) :]:
        position = text.rfind(piece)
        if piece and position >= 0:
            text = text[:position] + text[position + len(piece) :]
    return text


def _converted_number(thai_digits: str, english: str) -> str | None:
    western = thai_digits.translate(_DIGIT_MAP)
    for phrase in _number_phrases(western):
        if phrase.isdigit():
            pattern = rf"(?<!\d){re.escape(phrase)}(?!\d)"
        else:
            # "eightfold" and "fourfold" are the number word plus a compound.
            # The contents check already counts that compound. A bare "eighteen"
            # does not count as eight, because letters still follow the word.
            pattern = rf"(?<![A-Za-z]){re.escape(phrase)}(?:fold)?(?![A-Za-z])"
        if re.search(pattern, english, re.IGNORECASE):
            return phrase
    return None


def _number_phrases(western: str) -> list[str]:
    phrases = [western]
    if not western.isdigit():
        return phrases
    value = int(western)
    if len(western) == 1:
        phrases.extend((_ONES[value], _ORDINALS[value]))
        return phrases
    if len(western) != 2 or western.startswith("0"):
        return phrases
    if value < 20:
        phrases.append(_TEENS[value - 10])
        return phrases
    tens, ones = divmod(value, 10)
    if ones == 0:
        phrases.append(_TENS[tens])
        return phrases
    phrases.append(f"{_TENS[tens]}-{_ONES[ones]}")
    phrases.append(f"{_TENS[tens]} {_ONES[ones]}")
    return phrases


def _invented(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, str]]:
    if not parsed["followed_format"]:
        return []
    known = {entry.source_text.strip() for entry in package.entries}
    known.update(text.strip() for entry in package.entries for text in entry.related_texts)
    known.update(line.text.strip() for line in package.unresolved_lines)
    invented: list[dict[str, str]] = []
    rows = list(parsed["entries"]) + list(parsed["unresolved"])
    limit = len(package.entries) + len(package.unresolved_lines)
    for index, row in enumerate(rows):
        thai = row.get("thai", "").strip()
        if index >= limit or (thai and thai not in known):
            invented.append({"index": str(index + 1), "thai": thai})
    return invented


def description_is_clear(text: str) -> bool:
    """A printed description that names or explains the abbreviation.

    A short dotted token does not explain itself. No English expansion is supplied here.
    """
    stripped = text.strip()
    if not lines_with_thai_letters(stripped):
        return False
    compact = "".join(char for char in stripped if char not in " .()[]")
    if "." in stripped and len(compact) <= 8:
        return False
    return True


# A Thai role contains one of these words. A Pali name or a surname does not.
_ROLE_MARKERS = ("กรรมการ", "บรรณาธิการ", "บรรณกร", "ประธาน", "เลขานุการ")
# A credential written in Thai words, not a personal name and not a dotted degree.
_TRANSLATED_TITLES = frozenset({"อภิธรรมบัณฑิต"})


def attribute_class(text: str) -> str:
    """How a committee attribute may be translated.

    ``role_prose`` is a role or a credential written in Thai words. A degree,
    a parenthetical name, a printed number, and a personal name stay as
    source text. A personal name printed without parentheses is not a role.
    """
    stripped = text.strip()
    if stripped.startswith("("):
        return "preserved_name"
    compact = "".join(char for char in stripped if char not in " .()[]")
    if compact and all(char.isdigit() or char in _THAI_DIGITS for char in compact):
        return "numeral"
    if "." in stripped:
        return "uncertain_token"
    if not lines_with_thai_letters(stripped):
        return "uncertain_token"
    if stripped in _TRANSLATED_TITLES or any(marker in stripped for marker in _ROLE_MARKERS):
        return "role_prose"
    return "preserved_name"


def _english_fields(package: NonScripturePackage, entry: NonScriptureEntry, row: Mapping[str, Any]) -> list[tuple[str, str]]:
    """English prose fields. Exact names, tokens, locators, and attributes are not prose."""
    if package.kind == ABBREVIATIONS:
        return [("description english", item) for item in row.get("description_english") or []]
    if package.kind == COMMITTEE:
        fields = [("role english", item) for item in row.get("role_english") or []]
        name = str(row.get("english", "")).strip()
        if name and name != entry.source_text.strip():
            fields.append(("english", name))
        return fields
    return [("english", str(row.get("english", "")))]


def _untranslated_thai(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, str]]:
    """Thai letters left in a field that is supposed to be English."""
    return _scan_english(package, parsed, lines_with_thai_letters)


def _retained_thai_digits(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, str]]:
    """Thai digits left in an English prose field. Locators and attributes are not scanned."""
    return _scan_english(package, parsed, lines_with_thai_digits)


def _scan_english(package: NonScripturePackage, parsed: Mapping[str, Any], detector) -> list[dict[str, str]]:
    if not parsed["followed_format"]:
        return []
    found: list[dict[str, str]] = []
    rows = list(parsed["entries"])
    for index, entry in enumerate(package.entries):
        row = rows[index] if index < len(rows) else {}
        for field, text in _english_fields(package, entry, row):
            if text.strip() and detector(text):
                found.append({"index": str(index + 1), "field": field, "text": text.strip()})
    for index, row in enumerate(parsed["unresolved"]):
        if row.get("copied_identifier"):
            continue
        english = str(row.get("english", ""))
        if english.strip() and detector(english):
            found.append({"index": str(index + 1), "field": "unresolved english", "text": english.strip()})
    return found


def _locator_problems(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Classify an index locator list that is not the source list."""
    if package.kind != INDEX or not parsed["followed_format"]:
        return []
    rows = list(parsed["entries"])
    problems: list[dict[str, Any]] = []
    for index, entry in enumerate(package.entries):
        expected = [text.strip() for text in entry.related_texts]
        got = [text.strip() for text in (rows[index].get("related") or [])] if index < len(rows) else []
        if got == expected:
            continue
        expected_counts: dict[str, int] = {}
        got_counts: dict[str, int] = {}
        for locator in expected:
            expected_counts[locator] = expected_counts.get(locator, 0) + 1
        for locator in got:
            got_counts[locator] = got_counts.get(locator, 0) + 1
        for locator, count in expected_counts.items():
            if got_counts.get(locator, 0) < count:
                problems.append({"code": "missing_locator", "index": index + 1, "locator": locator})
        for locator, count in got_counts.items():
            if locator not in expected_counts:
                problems.append({"code": "extra_locator", "index": index + 1, "locator": locator})
            elif count > expected_counts[locator]:
                problems.append({"code": "duplicated_locator", "index": index + 1, "locator": locator})
        if sorted(got) == sorted(expected) and got != expected:
            problems.append({"code": "reordered_locators", "index": index + 1, "expected": expected, "parsed": got})
        elif got != expected:
            problems.append({"code": "locator_association", "index": index + 1, "expected": expected, "parsed": got})
    return problems


def _unresolved_abbreviations(package: NonScripturePackage) -> list[dict[str, str]]:
    """Tokens whose printed text does not explain them. No expansion is invented."""
    if package.kind != ABBREVIATIONS:
        return []
    recorded: list[dict[str, str]] = []
    for entry in package.entries:
        unclear = [text.strip() for text in entry.related_texts if not description_is_clear(text)]
        if unclear or not entry.related_texts:
            recorded.append(
                {
                    "token": entry.source_text.strip(),
                    "description": " | ".join(unclear),
                    "reason": "The printed text does not explain this abbreviation.",
                }
            )
    return recorded


def _invented_expansions(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, str]]:
    """An English expansion for an abbreviation the source does not explain."""
    if package.kind != ABBREVIATIONS or not parsed["followed_format"]:
        return []
    rows = list(parsed["entries"])
    invented: list[dict[str, str]] = []
    for index, entry in enumerate(package.entries):
        row = rows[index] if index < len(rows) else {}
        english_lines = list(row.get("description_english") or [])
        for offset, source in enumerate(entry.related_texts):
            if description_is_clear(source):
                continue
            english = english_lines[offset].strip() if offset < len(english_lines) else ""
            if english and english != source.strip():
                invented.append(
                    {
                        "index": str(index + 1),
                        "token": entry.source_text.strip(),
                        "description": source.strip(),
                        "english": english,
                    }
                )
    return invented


def _role_report(package: NonScripturePackage, parsed: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Role translations, preserved names, and degree lines that stay unresolved."""
    empty: dict[str, list[dict[str, str]]] = {
        "missing": [],
        "unresolved": [],
        "unsupported": [],
        "preserved": [],
    }
    if package.kind != COMMITTEE or not parsed["followed_format"]:
        return empty
    rows = list(parsed["entries"])
    for index, entry in enumerate(package.entries):
        row = rows[index] if index < len(rows) else {}
        roles = list(row.get("role_english") or [])
        for offset, attribute in enumerate(entry.related_texts):
            english = roles[offset].strip() if offset < len(roles) else ""
            kind = attribute_class(attribute)
            record = {
                "index": str(index + 1),
                "attribute": attribute.strip(),
                "role_english": english,
            }
            if kind == "role_prose" and not english:
                empty["missing"].append(record)
            elif kind == "uncertain_token":
                if english and english != attribute.strip():
                    empty["unsupported"].append(record)
                else:
                    empty["unresolved"].append(record)
            elif kind == "preserved_name":
                if english and english != attribute.strip():
                    empty["unsupported"].append(record)
                else:
                    empty["preserved"].append(record)
    return empty


def _name_review(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, str]]:
    """A committee name that was not kept as printed. No English name list authorizes a replacement."""
    if package.kind != COMMITTEE or not parsed["followed_format"]:
        return []
    rows = list(parsed["entries"])
    notes: list[dict[str, str]] = []
    for index, entry in enumerate(package.entries):
        english = str(rows[index].get("english", "")).strip() if index < len(rows) else ""
        if english and english != entry.source_text.strip():
            notes.append(
                {
                    "index": str(index + 1),
                    "source_name": entry.source_text.strip(),
                    "english": english,
                    "reason": "No authorized list supplies an English personal name for this line.",
                }
            )
    return notes


def _unverified(package: NonScripturePackage, parsed: Mapping[str, Any]) -> list[dict[str, str]]:
    notes: list[dict[str, str]] = []
    blob_rows = list(parsed["entries"]) + list(parsed["unresolved"]) if parsed["followed_format"] else []
    for phrase in REVIEW_PHRASES:
        if phrase not in package.human_review_phrases:
            continue
        english = ""
        for row in blob_rows:
            if phrase in row.get("thai", "") or any(phrase in item for item in row.get("related", [])):
                english = row.get("english", "").strip()
                if not english and row.get("description_english"):
                    english = " | ".join(row["description_english"])
                break
        notes.append(
            {
                "thai": phrase,
                "english": english,
                "reason": "No trusted local reference certifies this English.",
            }
        )
    return notes

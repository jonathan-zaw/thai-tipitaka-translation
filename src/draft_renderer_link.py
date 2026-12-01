"""Link a saved draft to the source elements the renderer already knows.

The draft is read and not rewritten. A locator, token, destination number,
degree, or printed name is copied from the source. English is attached
only when one source element matches one draft line by that preserved
identifier. A contents title matches only when the draft names that source
title once. The destination number stays the source line, including when
several titles share it. An abbreviation token matches when the draft
contains that printed token, or its exact romanization, once. Words beside
the token are not its English description. A missing or ambiguous line
stays empty and is flagged.
Thai in an English field is flagged and left empty. The characters are
not removed and then kept. Nothing here calls a model or certifies the wording.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from contents_package import ContentsEntry, ContentsPackage, build_contents_package
from nonscripture_package import NonScriptureEntry, NonScripturePackage, build_nonscripture_package
from nonscripture_prompt import ENTRIES, UNRESOLVED_HEADING
from nonscripture_review import attribute_class, parse_nonscripture_response
from page_classifier import CANONICAL
from page_layout import DEFAULT_PDF_PATH, PROJECT_ROOT, build_page_layout
from page_pdf_route import load_classification_by_page
from page_relationships import (
    ABBREVIATIONS,
    COMMITTEE,
    CONTENTS,
    INDEX,
    analyze_page_relationships,
)
from page_strategy import select_page_strategy
from pali_romanizer import normalize_roman_pali, romanize_abbreviation_token, thai_pali_to_roman
from translation_package import TranslationPackage


_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_DASHES = str.maketrans({"–": "-", "—": "-", "‐": "-", "‑": "-"})
_THAI_LETTER = re.compile(r"[\u0e00-\u0e7f]")
_MEMBER_NUMBER = re.compile(r"^\s*([0-9๐-๙]+)\s*[\.\)．]")
_BOOKS = {
    9: {
        "pdf_path": DEFAULT_PDF_PATH,
        "extracted_pages_path": PROJECT_ROOT / "data" / "output" / "extracted_pages.json",
        "classification_path": PROJECT_ROOT / "data" / "output" / "page_classification.json",
        "draft_dir": PROJECT_ROOT / "data" / "output" / "v9_english" / "drafts",
        "package_dir": PROJECT_ROOT / "data" / "output" / "v9_english" / "packages",
    },
    10: {
        "pdf_path": PROJECT_ROOT / "data" / "input" / "10.พระสุตตันตปิฎก (สุตตันต. ๒).pdf",
        "extracted_pages_path": PROJECT_ROOT / "data" / "output" / "volume10" / "extracted_pages.json",
        "classification_path": PROJECT_ROOT / "data" / "output" / "volume10" / "page_classification.json",
        "draft_dir": PROJECT_ROOT / "data" / "output" / "volume10" / "drafts",
        "package_dir": PROJECT_ROOT / "data" / "output" / "volume10" / "packages",
    },
}


@dataclass(frozen=True)
class SourceLink:
    """One source element and the English the draft supplied for it.

    ``preserved`` means the text is an identifier or another source
    attribute. Its English stays empty. ``linked`` means one draft line
    matched this element. The match does not show that the English is right.
    """

    source_id: str
    role: str
    source_text: str
    english: str | None
    status: str
    partner_id: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"linked", "missing", "ambiguous", "preserved"}:
            raise ValueError(f"Unknown link status {self.status!r}")
        if self.status == "preserved" and self.english is not None:
            raise ValueError("A preserved source attribute has no replacement English")
        if self.status in {"missing", "ambiguous"} and self.english is not None:
            raise ValueError("A missing or ambiguous element keeps its English empty")


@dataclass(frozen=True)
class LinkFlag:
    """A draft line that was not applied, or a source element left open."""

    code: str
    source_id: str
    detail: str


@dataclass(frozen=True)
class RendererDraft:
    """Renderer input built from one saved draft.

    ``reply`` is safe to hand to the classified renderer. It is absent when
    any English line would be a guess. ``certifies_semantic_accuracy`` stays
    false.
    """

    pdf_page: int
    kind: str
    links: tuple[SourceLink, ...]
    flags: tuple[LinkFlag, ...]
    reply: str | None
    certifies_semantic_accuracy: bool = False
    model_called: bool = False
    files_modified: bool = False

    def __post_init__(self) -> None:
        if self.certifies_semantic_accuracy:
            raise ValueError("A draft link does not certify the English")
        if self.model_called:
            raise ValueError("A draft link does not call a model")
        if self.files_modified:
            raise ValueError("A draft link does not modify a saved file")
        ids = [link.source_id for link in self.links if link.source_id]
        if len(ids) != len(set(ids)):
            raise ValueError("A source element is linked more than once")


@dataclass(frozen=True)
class SavedPage:
    """One saved draft beside the source elements read from the page."""

    pdf_page: int
    draft_text: str
    draft_blocks: tuple[Mapping[str, Any], ...] | None
    category: str | None
    strategy: str
    confirmed: bool
    package: NonScripturePackage | ContentsPackage | None
    scripture_elements: tuple[tuple[str, str], ...]
    relationships: tuple[Any, ...]
    reading_order: tuple[str, ...] = ()
    paired_english: Mapping[str, tuple[str, str, str]] | None = None


def load_saved_page(book: int, pdf_page: int) -> SavedPage:
    """Read one saved draft and its source elements. Nothing is written."""
    spec = _BOOKS[book]
    draft_path = spec["draft_dir"] / f"page_{pdf_page:04d}.json"
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    blocks = draft.get("blocks")
    extracted = {
        int(item["page"]): item.get("text") or ""
        for item in json.loads(spec["extracted_pages_path"].read_text(encoding="utf-8"))
    }
    classification = load_classification_by_page(spec["classification_path"]).get(pdf_page)
    category = classification.get("category") if isinstance(classification, Mapping) else None
    category = category if isinstance(category, str) else None
    if category == CANONICAL:
        elements = _scripture_elements(spec["package_dir"] / f"page_{pdf_page:04d}.json")
        return SavedPage(
            pdf_page,
            str(draft.get("text") or ""),
            _blocks(blocks),
            category,
            "scripture",
            True,
            None,
            elements,
            (),
        )
    layout = build_page_layout(
        pdf_page,
        pdf_path=spec["pdf_path"],
        extracted_pages_path=spec["extracted_pages_path"],
    )
    relationships = analyze_page_relationships(layout)
    selection = select_page_strategy(
        pdf_page,
        extracted.get(pdf_page),
        None,
        classification,
        relationships,
        previous_thai=extracted.get(pdf_page - 1),
        next_thai=extracted.get(pdf_page + 1),
        use_context_neighbors=False,
    )
    if isinstance(selection, TranslationPackage) or not selection.confirmed:
        strategy = "scripture" if isinstance(selection, TranslationPackage) else selection.strategy
        return SavedPage(
            pdf_page,
            str(draft.get("text") or ""),
            _blocks(blocks),
            category,
            strategy,
            False,
            None,
            (),
            (),
        )
    if selection.strategy == CONTENTS:
        package = build_contents_package(selection)
    else:
        package = build_nonscripture_package(selection)
    return SavedPage(
        pdf_page,
        str(draft.get("text") or ""),
        _blocks(blocks),
        category,
        selection.strategy,
        True,
        package,
        (),
        tuple(selection.relationships),
    )


def link_saved_page(page: SavedPage) -> RendererDraft:
    """Link that saved page. The draft file stays as it is."""
    if page.strategy == "scripture":
        return _link_scripture(page.pdf_page, page.scripture_elements, page.draft_text, page.draft_blocks)
    if not page.confirmed or page.package is None:
        return _empty(
            page.pdf_page,
            page.strategy,
            (
                LinkFlag(
                    "unconfirmed_layout",
                    "",
                    "This page has no confirmed source relationships. The draft was not paired to source lines.",
                ),
            ),
        )
    if isinstance(page.package, ContentsPackage):
        return _link_contents(page.pdf_page, page.package, page.draft_text, page.paired_english)
    return _link_paired(page.pdf_page, page.package, page.draft_text, page.reading_order)


def link_scripture_draft(
    elements: tuple[tuple[str, str], ...],
    draft_text: str,
    blocks: tuple[Mapping[str, Any], ...] | None,
    *,
    pdf_page: int = 0,
) -> RendererDraft:
    """Link scripture element ids to draft blocks. Prose does not fill those elements."""
    return _link_scripture(pdf_page, elements, draft_text, blocks)


def link_draft_to_renderer(
    draft_text: str,
    package: NonScripturePackage | ContentsPackage,
    *,
    pdf_page: int = 0,
) -> RendererDraft:
    """Link one draft string to one in-memory source package."""
    if isinstance(package, ContentsPackage):
        return _link_contents(pdf_page, package, draft_text)
    return _link_paired(pdf_page, package, draft_text)


def _link_paired(
    pdf_page: int,
    package: NonScripturePackage,
    draft_text: str,
    reading_order: tuple[str, ...] = (),
) -> RendererDraft:
    if parse_nonscripture_response(package, draft_text).get("followed_format"):
        return _link_structured_reply(pdf_page, package, draft_text)
    if package.kind == INDEX:
        return _link_index_prose(pdf_page, package, draft_text)
    if package.kind == COMMITTEE:
        return _link_committee_prose(pdf_page, package, draft_text)
    if package.kind == ABBREVIATIONS:
        return _link_unmatched_abbreviations(pdf_page, package, draft_text, reading_order)
    return _empty(
        pdf_page,
        package.kind,
        (LinkFlag("unconfirmed_layout", "", "This package has no paired reply to link."),),
    )


def _link_structured_reply(pdf_page: int, package: NonScripturePackage, draft_text: str) -> RendererDraft:
    parsed = parse_nonscripture_response(package, draft_text)
    rows = list(parsed["entries"])
    links: list[SourceLink] = []
    flags: list[LinkFlag] = []
    english_by_id: dict[str, str | None] = {}
    descriptions: dict[str, tuple[str, ...]] = {}
    roles: dict[str, tuple[str, ...]] = {}
    used_rows: set[int] = set()
    for entry in package.entries:
        matches = [
            (index, row)
            for index, row in enumerate(rows)
            if str(row.get("thai", "")).strip() == entry.source_text.strip()
        ]
        if len(matches) != 1:
            code = "ambiguous" if len(matches) > 1 else "missing"
            flags.append(LinkFlag(code, entry.source_line_id, f"The draft does not identify {entry.source_text.strip()!r} once."))
            english_by_id[entry.source_line_id] = None
            links.append(_term_link(entry, None, code if package.kind == INDEX else "preserved"))
            _preserve_related(links, entry)
            continue
        index, row = matches[0]
        used_rows.add(index)
        related = [str(item).strip() for item in row.get("related", [])]
        expected = [text.strip() for text in entry.related_texts]
        if related != expected:
            flags.append(
                LinkFlag(
                    "identifier_mismatch",
                    entry.source_line_id,
                    "The draft changed a locator, description, or attribute. The source text was kept.",
                )
            )
            english_by_id[entry.source_line_id] = None
            links.append(_term_link(entry, None, "preserved" if package.kind != INDEX else "missing"))
            _preserve_related(links, entry)
            continue
        if package.kind == ABBREVIATIONS:
            prose = tuple(str(item).strip() for item in row.get("description_english") or [])
            if any(_thai_letter(item) for item in prose):
                flags.append(
                    LinkFlag(
                        "unexpected_thai",
                        entry.source_line_id,
                        "A description contains Thai, so its English was left empty.",
                    )
                )
                prose = tuple("" for _text in entry.related_texts)
            elif len(prose) != len(entry.related_texts):
                flags.append(LinkFlag("ambiguous", entry.source_line_id, "A description is missing or still contains Thai."))
                prose = tuple("" for _text in entry.related_texts)
            elif any(not item for item, source in zip(prose, entry.related_texts)):
                flags.append(LinkFlag("missing", entry.source_line_id, "A description has no English."))
            descriptions[entry.source_line_id] = prose
            for line_id, source, english in zip(entry.related_line_ids, entry.related_texts, prose):
                status = "linked" if english else "missing"
                links.append(SourceLink(line_id, "description", source, english or None, status, entry.source_line_id))
            links.append(SourceLink(entry.source_line_id, "token", entry.source_text, None, "preserved"))
        elif package.kind == COMMITTEE:
            prose = tuple(str(item).strip() for item in row.get("role_english") or [])
            roles[entry.source_line_id] = prose
            links.append(SourceLink(entry.source_line_id, "name", entry.source_text, None, "preserved"))
            _role_links(links, flags, entry, prose)
        else:
            accepted = _take_prose(
                flags,
                entry.source_line_id,
                str(row.get("english", "")),
                entry.source_text,
                "The index term has no English beside its locators.",
            )
            english_by_id[entry.source_line_id] = accepted
            links.append(_term_link(entry, accepted, "linked" if accepted else "missing"))
            _preserve_related(links, entry)
    for index, row in enumerate(rows):
        if index not in used_rows and str(row.get("thai", "")).strip():
            flags.append(LinkFlag("unapplied_draft", "", f"Draft entry {row.get('thai', '').strip()!r} matched no source line."))
    unresolved_english = _structured_unresolved(package, list(parsed["unresolved"]), links, flags)
    reply = _paired_reply(package, english_by_id, descriptions, roles, unresolved_english)
    return _result(pdf_page, package.kind, links, flags, reply)


def _link_index_prose(pdf_page: int, package: NonScripturePackage, draft_text: str) -> RendererDraft:
    records = _index_records(draft_text)
    keys = [_locator_key(entry.related_texts) for entry in package.entries]
    counts: dict[str, int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    used: set[int] = set()
    links: list[SourceLink] = []
    flags: list[LinkFlag] = []
    english_by_id: dict[str, str | None] = {}
    for entry, key in zip(package.entries, keys):
        hits = [index for index, (english, record_key) in enumerate(records) if record_key == key and english]
        if counts[key] != 1:
            flags.append(
                LinkFlag(
                    "ambiguous",
                    entry.source_line_id,
                    "More than one source entry has this locator, so no English was chosen.",
                )
            )
            english_by_id[entry.source_line_id] = None
            links.append(_term_link(entry, None, "ambiguous"))
        elif len(hits) != 1:
            flags.append(LinkFlag("missing", entry.source_line_id, "No single draft line carries this entry's locators."))
            english_by_id[entry.source_line_id] = None
            links.append(_term_link(entry, None, "missing"))
        else:
            used.add(hits[0])
            accepted = _take_prose(
                flags,
                entry.source_line_id,
                records[hits[0]][0] or "",
                entry.source_text,
                "The draft line beside these locators has no English.",
            )
            english_by_id[entry.source_line_id] = accepted
            links.append(_term_link(entry, accepted, "linked" if accepted else "missing"))
        _preserve_related(links, entry)
    unresolved_english: dict[str, str | None] = {}
    for line in package.unresolved_lines:
        key = _norm_locator(line.text)
        hits = [index for index, (english, record_key) in enumerate(records) if english is None and record_key == key]
        if len(hits) == 1 and key:
            used.add(hits[0])
            unresolved_english[line.line_id] = records[hits[0]][1]
            links.append(SourceLink(line.line_id, "folio", line.text, records[hits[0]][1], "linked"))
        else:
            flags.append(LinkFlag("missing", line.line_id, "This source line has no identifier match in the draft."))
            links.append(SourceLink(line.line_id, "unresolved", line.text, None, "missing"))
    for index, (english, key) in enumerate(records):
        if index in used:
            continue
        shown = english or key
        flags.append(LinkFlag("unapplied_draft", "", f"Draft line {shown!r} was not applied."))
    reply = _paired_reply(package, english_by_id, {}, {}, unresolved_english)
    return _result(pdf_page, INDEX, links, flags, reply)


def _link_committee_prose(pdf_page: int, package: NonScripturePackage, draft_text: str) -> RendererDraft:
    blocks = _member_blocks(draft_text)
    by_number: dict[str, list[tuple[str, list[str]]]] = {}
    for name, body in blocks:
        number = _member_number(name)
        if number is None:
            continue
        by_number.setdefault(number, []).append((name, body))
    links: list[SourceLink] = []
    flags: list[LinkFlag] = []
    roles: dict[str, tuple[str, ...]] = {}
    used_numbers: set[str] = set()
    for entry in package.entries:
        number = _member_number(entry.source_text)
        found = [] if number is None else by_number.get(number, [])
        links.append(SourceLink(entry.source_line_id, "name", entry.source_text, None, "preserved"))
        if number is None or len(found) != 1:
            flags.append(LinkFlag("ambiguous" if len(found) > 1 else "missing", entry.source_line_id, "The member number does not identify one draft block."))
            roles[entry.source_line_id] = tuple("" for _text in entry.related_texts)
            _role_links(links, flags, entry, roles[entry.source_line_id])
            continue
        used_numbers.add(number)
        _name, body = found[0]
        flags.append(
            LinkFlag(
                "preserved_name",
                entry.source_line_id,
                f"The printed name stays {entry.source_text.strip()!r}. The draft name {_name!r} was not substituted.",
            )
        )
        if len(body) != len(entry.related_texts):
            flags.append(
                LinkFlag(
                    "ambiguous",
                    entry.source_line_id,
                    "The draft block does not have one line for each source attribute.",
                )
            )
            roles[entry.source_line_id] = tuple("" for _text in entry.related_texts)
        else:
            chosen: list[str] = []
            for source, draft_line in zip(entry.related_texts, body):
                if attribute_class(source) == "role_prose":
                    accepted = _take_prose(
                        flags,
                        entry.source_line_id,
                        draft_line,
                        source,
                        f"The role {source.strip()!r} has no English.",
                    )
                    chosen.append(accepted or "")
                else:
                    chosen.append("")
                    if _norm_locator(draft_line) != _norm_locator(source):
                        flags.append(
                            LinkFlag(
                                "unapplied_draft",
                                entry.source_line_id,
                                f"The draft rewrote {source.strip()!r} as {draft_line!r}. The source attribute was kept.",
                            )
                        )
            roles[entry.source_line_id] = tuple(chosen)
        _role_links(links, flags, entry, roles[entry.source_line_id])
    for number, found in by_number.items():
        if number not in used_numbers:
            for name, _body in found:
                flags.append(LinkFlag("unapplied_draft", "", f"Draft member {name!r} matched no source member."))
    for line in _draft_lines(draft_text):
        if _member_number(line) is None and not any(_member_number(name) is not None and line == name for name, _body in blocks):
            if line not in {body_line for _name, body in blocks for body_line in body}:
                flags.append(LinkFlag("unapplied_draft", "", f"Draft line {line!r} was not applied."))
    for line in package.unresolved_lines:
        flags.append(LinkFlag("missing", line.line_id, "This heading has no preserved identifier match in the draft."))
        links.append(SourceLink(line.line_id, "unresolved", line.text, None, "missing"))
    reply = _paired_reply(package, {}, {}, roles, {})
    return _result(pdf_page, COMMITTEE, links, flags, reply)


def _link_unmatched_abbreviations(
    pdf_page: int,
    package: NonScripturePackage,
    draft_text: str,
    reading_order: tuple[str, ...] = (),
) -> RendererDraft:
    """Identify a token by its printed text or its exact romanization.

    A description beside that token in the draft is not English. The Thai
    description stays unresolved. Nothing here is a translation.
    """
    words = [word for line in _draft_lines(draft_text) for word in line.split()]
    word_counts: dict[str, int] = {}
    for word in words:
        word_counts[word] = word_counts.get(word, 0) + 1
    keys_by_id: dict[str, set[str]] = {}
    claims: dict[str, list[str]] = {}
    for entry in package.entries:
        keys = {entry.source_text.strip()}
        roman = romanize_abbreviation_token(entry.source_text.strip())
        if roman:
            keys.add(roman)
        keys_by_id[entry.source_line_id] = keys
        for key in keys:
            claims.setdefault(key, []).append(entry.source_line_id)
    links: list[SourceLink] = []
    flags: list[LinkFlag] = []
    identified: set[str] = set()
    spellings = _draft_spellings(draft_text)
    draft_lines = _draft_lines(draft_text)
    token_line: dict[str, int] = {}
    description_english: dict[str, tuple[str, ...]] = {}
    applied: set[str] = set()
    for entry in package.entries:
        keys = keys_by_id[entry.source_line_id]
        shared = [key for key in keys if len(claims[key]) != 1]
        found = sum(word_counts.get(key, 0) for key in keys)
        if shared or found > 1:
            flags.append(
                LinkFlag(
                    "ambiguous",
                    entry.source_line_id,
                    "This abbreviation token is not unique, so its descriptions were not paired.",
                )
            )
            links.append(SourceLink(entry.source_line_id, "token", entry.source_text, None, "ambiguous"))
        elif found == 1:
            matched = next(key for key in sorted(keys) if word_counts.get(key, 0))
            identified.add(matched)
            token_line[entry.source_line_id] = next(
                index for index, line in enumerate(draft_lines) if line.split()[:1] == [matched]
            )
            flags.append(
                LinkFlag(
                    "token_identified",
                    entry.source_line_id,
                    f"The draft token {matched!r} matches this source token once. "
                    "Words beside it were not used as English descriptions.",
                )
            )
            links.append(SourceLink(entry.source_line_id, "token", entry.source_text, None, "preserved"))
        else:
            flags.append(
                LinkFlag(
                    "missing",
                    entry.source_line_id,
                    "The draft does not contain this abbreviation token or its romanization.",
                )
            )
            links.append(SourceLink(entry.source_line_id, "token", entry.source_text, None, "preserved"))
        described: list[str] = []
        for line_id, source in zip(entry.related_line_ids, entry.related_texts):
            roman = _exact_romanization(source, spellings)
            distance = 0
            if roman is None:
                near = _near_romanization(source, spellings)
                if near is not None:
                    roman, distance = near
            if roman is None:
                described.append("")
                links.append(SourceLink(line_id, "description", source, None, "missing", entry.source_line_id))
                flags.append(
                    LinkFlag(
                        "missing",
                        line_id,
                        "This description has no English. The Thai text is preserved unresolved.",
                    )
                )
                continue
            described.append(roman)
            applied.add(roman)
            links.append(SourceLink(line_id, "description", source, roman, "linked", entry.source_line_id))
            if distance:
                detail = (
                    f"The romanization of this Thai-script Pali is {distance} letter(s) from the draft line "
                    f"{roman!r} and from no other draft line. This is a Roman spelling, not a translation."
                )
            else:
                detail = (
                    f"The romanization of this Thai-script Pali equals the draft line {roman!r} exactly. "
                    "This is a Roman spelling, not a translation."
                )
            flags.append(LinkFlag("approximate_romanization" if distance else "romanized_description", line_id, detail))
        if any(described):
            description_english[entry.source_line_id] = tuple(described)
    headings = _anchored_headings(package, draft_lines, token_line, applied, reading_order)
    unresolved_english: dict[str, str | None] = {}
    heading_lines: set[int] = set()
    for line in package.unresolved_lines:
        found = headings.get(line.line_id)
        if found is not None:
            english, draft_index = found
            heading_lines.add(draft_index)
            unresolved_english[line.line_id] = english
            links.append(SourceLink(line.line_id, "unresolved", line.text, english, "linked"))
            flags.append(
                LinkFlag(
                    "anchored_heading",
                    line.line_id,
                    f"This heading is printed directly before a token that the draft matches exactly, "
                    f"and the draft line directly before that token is {english!r}.",
                )
            )
            continue
        links.append(SourceLink(line.line_id, "unresolved", line.text, None, "missing"))
        flags.append(LinkFlag("missing", line.line_id, "This heading has no token match in the draft."))
    for index, line in enumerate(draft_lines):
        if index in heading_lines:
            continue
        parts = line.split()
        if parts and parts[0] in identified:
            if len(parts) > 1:
                flags.append(
                    LinkFlag(
                        "unapplied_draft",
                        "",
                        f"Draft words after {parts[0]!r} were not assigned as English descriptions.",
                    )
                )
            continue
        if line in applied:
            continue
        flags.append(LinkFlag("unapplied_draft", "", f"Draft line {line!r} was not applied."))
    reply = _paired_reply(package, {}, description_english, {}, unresolved_english)
    return _result(pdf_page, ABBREVIATIONS, links, flags, reply)


def _anchored_headings(
    package: NonScripturePackage,
    draft_lines: list[str],
    token_line: Mapping[str, int],
    applied: set[str],
    reading_order: tuple[str, ...],
) -> dict[str, tuple[str, int]]:
    """Pair a printed heading with the draft line before the same exact-matched token.

    The source heading must be followed, in printed order, by an entry
    token that the draft contains exactly once. The draft line directly
    before that token's line must be an English line that no token or
    description used. Without the printed order, or with any other
    neighbour, the heading stays open.
    """
    if not reading_order:
        return {}
    position = {line_id: index for index, line_id in enumerate(reading_order)}
    ordered = sorted((line_id for line_id in package.source_line_ids if line_id in position), key=position.get)
    headings = {line.line_id for line in package.unresolved_lines if line.line_id not in package.continuation_line_ids}
    claimed = set(token_line.values())
    found: dict[str, tuple[str, int]] = {}
    taken: set[int] = set()
    for at, line_id in enumerate(ordered[:-1]):
        if line_id not in headings:
            continue
        text = next(line.text for line in package.unresolved_lines if line.line_id == line_id).strip()
        if text.startswith("["):
            continue
        following = ordered[at + 1]
        if following not in token_line:
            continue
        before = token_line[following] - 1
        if before < 0 or before in claimed or before in taken:
            continue
        english = draft_lines[before]
        if _thai_letter(english) or english in applied or english.startswith("["):
            continue
        taken.add(before)
        found[line_id] = (english, before)
    return found


def _near_romanization(source: str, spellings: Mapping[str, set[str]]) -> tuple[str, int] | None:
    """A draft spelling a few letters from the romanized source, and far from every other.

    This covers a printed spelling that differs by a letter, such as ล for
    ḷ or a doubled vowel. The nearest spelling must be unique, close in
    absolute and relative terms, and at least three letters closer than
    any other draft spelling. Otherwise the cell has no English.
    """
    key = normalize_roman_pali(thai_pali_to_roman(source))
    if len(key) < 6:
        return None
    ranked = sorted((_edit_distance(key, other), other) for other in spellings)
    if not ranked:
        return None
    best, best_key = ranked[0]
    if best == 0 or best > min(3, len(key) // 6):
        return None
    if len(ranked) > 1 and ranked[1][0] < best + 3:
        return None
    written = spellings[best_key]
    if len(written) != 1:
        return None
    return next(iter(written)), best


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _draft_spellings(draft_text: str) -> dict[str, set[str]]:
    """Map each draft line's normalized Roman Pali to the spellings written for it."""
    spellings: dict[str, set[str]] = {}
    for line in _draft_lines(draft_text):
        if _thai_letter(line):
            continue
        spellings.setdefault(normalize_roman_pali(line), set()).add(line.strip())
    return spellings


def _exact_romanization(source: str, spellings: Mapping[str, set[str]]) -> str | None:
    """Return the draft line whose normalized letters equal the source's romanization.

    Only an exact match counts, and only when every draft line with those
    letters is spelled the same way. A source with letters the romanizer
    cannot read, or a draft with two spellings, gets no English.
    """
    key = normalize_roman_pali(thai_pali_to_roman(source))
    written = spellings.get(key) if key else None
    if not written or len(written) != 1:
        return None
    return next(iter(written))


def _link_contents(
    pdf_page: int,
    package: ContentsPackage,
    draft_text: str,
    paired: Mapping[str, tuple[str, str, str]] | None = None,
) -> RendererDraft:
    """Attach English only when one draft names one source title.

    The destination printed beside that title in the source is kept, Thai
    digits and all. Two titles may share that number. The line before a
    number in the draft is not used.
    """
    lines = _draft_lines(draft_text)
    reply_rows = _contents_reply_rows(draft_text)
    title_counts: dict[str, int] = {}
    for entry in package.entries:
        key = entry.title_text.strip()
        title_counts[key] = title_counts.get(key, 0) + 1
    line_counts: dict[str, int] = {}
    for line in lines:
        line_counts[line] = line_counts.get(line, 0) + 1
    links: list[SourceLink] = []
    flags: list[LinkFlag] = []
    pairs: list[tuple[str, str]] = []
    consumed: set[str] = set()
    paired = paired or {}
    for entry in package.entries:
        number = entry.number_text.strip()
        key = entry.title_text.strip()
        links.append(
            SourceLink(entry.number_line_id, "destination", entry.number_text, None, "preserved", entry.title_line_id)
        )
        if entry.title_line_id in paired:
            english, evidence, status = paired[entry.title_line_id]
            links.append(SourceLink(entry.title_line_id, "title", entry.title_text, english, "linked", entry.number_line_id))
            flags.append(LinkFlag("paired_title", entry.title_line_id, f"{status} pairing: {evidence}"))
            pairs.append((english, number))
            consumed.add(english)
            consumed.add(key)
            continue
        if title_counts[key] != 1:
            flags.append(
                LinkFlag(
                    "ambiguous",
                    entry.title_line_id,
                    "This source title text is used by more than one entry.",
                )
            )
            links.append(SourceLink(entry.title_line_id, "title", entry.title_text, None, "ambiguous", entry.number_line_id))
            continue
        accepted, status = _contents_title_match(entry, key, number, reply_rows, line_counts, flags)
        if accepted is None:
            links.append(
                SourceLink(entry.title_line_id, "title", entry.title_text, None, status, entry.number_line_id)
            )
        else:
            links.append(
                SourceLink(entry.title_line_id, "title", entry.title_text, accepted, "linked", entry.number_line_id)
            )
            pairs.append((accepted, number))
            consumed.add(accepted)
        consumed.add(key)
    for line in package.unresolved_lines:
        if line.line_id in paired:
            english, evidence, status = paired[line.line_id]
            links.append(SourceLink(line.line_id, "unresolved", line.text, english, "linked"))
            flags.append(LinkFlag("paired_title", line.line_id, f"{status} pairing: {evidence}"))
            consumed.add(english)
            continue
        flags.append(LinkFlag("missing", line.line_id, "This contents line has no destination number."))
        links.append(SourceLink(line.line_id, "unresolved", line.text, None, "missing"))
    if reply_rows is not None:
        for row in reply_rows:
            consumed.update(
                {
                    f"thai: {row['thai']}",
                    f"english: {row['english']}",
                    f"destination page number: {row['number']}",
                }
            )
        consumed.update({"CONTENTS ENTRIES", "UNRESOLVED LINES"})
    for line in lines:
        if line in consumed or _contents_field_line(line):
            continue
        flags.append(LinkFlag("unapplied_draft", "", f"Draft line {line!r} was not applied."))
    reply = None
    if pairs and not any(link.status in {"missing", "ambiguous"} and link.role == "title" for link in links):
        reply = "\n".join(line for pair in pairs for line in pair)
    return _result(pdf_page, CONTENTS, links, flags, reply)


def contents_relationship_rows(
    package: ContentsPackage,
    linked: RendererDraft,
    reading_order: tuple[str, ...] = (),
    mark_unresolved: bool = False,
    ambiguous_lines: tuple[str, ...] = (),
) -> tuple[tuple[str, str], ...]:
    """Title and source number for each contents line, in source order.

    The default order is the text layer's. ``reading_order`` lists the line
    ids as the page prints them, top to bottom, and is used when given.
    With ``mark_unresolved`` a title or line that kept its Thai is marked
    ``[unresolved]``, and each draft line in ``ambiguous_lines`` follows the
    source rows marked ``[ambiguous]``.

    A linked title uses its English line. Every other title keeps the
    source text. The number is the source line, not a draft number.
    A line with no destination is returned with an empty number.
    """
    by_id = {link.source_id: link for link in linked.links}
    rows: list[tuple[str, str]] = []
    entries = {entry.title_line_id: entry for entry in package.entries}
    unresolved = {line.line_id: line for line in package.unresolved_lines}
    ids = package.source_line_ids
    if reading_order:
        position = {line_id: index for index, line_id in enumerate(reading_order)}
        if all(line_id in position for line_id in ids):
            ids = tuple(sorted(ids, key=position.get))
    for line_id in ids:
        entry = entries.get(line_id)
        if entry is not None:
            link = by_id[entry.title_line_id]
            title = link.english if link.status == "linked" and link.english else entry.title_text.strip()
            if mark_unresolved and not (link.status == "linked" and link.english):
                title = f"[unresolved] {title}"
            rows.append((title, entry.number_text.strip()))
            continue
        line = unresolved.get(line_id)
        if line is not None:
            link = by_id.get(line.line_id)
            english = link is not None and link.status == "linked" and link.english
            shown = link.english if english else line.text.strip()
            if mark_unresolved and not english:
                shown = f"[unresolved] {shown}"
            rows.append((shown, ""))
    rows.extend((f"[ambiguous] {text}", "") for text in ambiguous_lines)
    return tuple(rows)


def _contents_title_match(
    entry: ContentsEntry,
    key: str,
    number: str,
    reply_rows: list[dict[str, str]] | None,
    line_counts: dict[str, int],
    flags: list[LinkFlag],
) -> tuple[str | None, str]:
    """Return the English line and its link status. The source number is not chosen here."""
    if reply_rows is not None:
        hits = [row for row in reply_rows if row["thai"] == key]
        if len(hits) != 1:
            status = "ambiguous" if len(hits) > 1 else "missing"
            detail = (
                "The reply names this source title more than once."
                if status == "ambiguous"
                else "The contents reply does not name this source title."
            )
            flags.append(LinkFlag(status, entry.title_line_id, detail))
            return None, status
        row = hits[0]
        if _digit_key(row["number"]) != _digit_key(number):
            flags.append(
                LinkFlag(
                    "identifier_mismatch",
                    entry.title_line_id,
                    "The draft destination does not match this source number. The source number was kept.",
                )
            )
            return None, "ambiguous"
        accepted = _take_prose(
            flags,
            entry.title_line_id,
            row["english"],
            entry.title_text,
            "This contents title has no English line.",
        )
        if accepted is None:
            return None, "missing"
        return accepted, "linked"
    count = line_counts.get(key, 0)
    if count != 1:
        status = "ambiguous" if count > 1 else "missing"
        detail = (
            "More than one draft line equals this source title."
            if status == "ambiguous"
            else "The draft has no line equal to this source title."
        )
        flags.append(LinkFlag(status, entry.title_line_id, detail))
        return None, status
    accepted = _take_prose(
        flags,
        entry.title_line_id,
        key,
        entry.title_text,
        "The draft repeats the source title and does not give it an English line.",
    )
    if accepted is None:
        return None, "missing"
    return accepted, "linked"


def _link_scripture(
    pdf_page: int,
    elements: tuple[tuple[str, str], ...],
    draft_text: str,
    blocks: tuple[Mapping[str, Any], ...] | None,
) -> RendererDraft:
    links: list[SourceLink] = []
    flags: list[LinkFlag] = []
    if not blocks:
        for element_id, text in elements:
            links.append(SourceLink(element_id, "scripture", text, None, "missing"))
            flags.append(
                LinkFlag(
                    "prose_not_linked",
                    element_id,
                    "The saved draft is prose, so this source element has no English of its own.",
                )
            )
        if draft_text.strip():
            flags.append(LinkFlag("unapplied_draft", "", "The prose draft was not split across source elements."))
        return _result(pdf_page, "scripture", links, flags, None)
    grouped: dict[str, list[str]] = {}
    known = {element_id for element_id, _text in elements}
    for block in blocks:
        element_id = str(block.get("element_id", "")).strip()
        text = str(block.get("text", "")).strip()
        if element_id not in known:
            flags.append(LinkFlag("unapplied_draft", "", f"Draft block {element_id!r} is not a source element."))
            continue
        grouped.setdefault(element_id, []).append(text)
    for element_id, source in elements:
        found = grouped.get(element_id, [])
        if len(found) != 1:
            flags.append(LinkFlag("ambiguous" if len(found) > 1 else "missing", element_id, "This source element does not have one English block."))
            links.append(SourceLink(element_id, "scripture", source, None, "ambiguous" if len(found) > 1 else "missing"))
            continue
        english = found[0]
        if _identifier_element(source) and _norm_locator(source) not in _norm_locator(english):
            flags.append(LinkFlag("identifier_mismatch", element_id, "The English dropped this element's number or locator."))
            links.append(SourceLink(element_id, "scripture", source, None, "ambiguous"))
            continue
        links.append(SourceLink(element_id, "scripture", source, english, "linked"))
    return _result(pdf_page, "scripture", links, flags, None)


def _index_records(draft_text: str) -> list[tuple[str | None, str]]:
    records: list[tuple[str | None, str]] = []
    english: str | None = None
    key = ""
    open_entry = False

    def flush() -> None:
        nonlocal english, key, open_entry
        if open_entry:
            records.append((english, key))
        english = None
        key = ""
        open_entry = False

    for line in _draft_lines(draft_text):
        same = _same_line_locator(line)
        if same is not None:
            flush()
            records.append(same)
            continue
        if _is_pure_locator(line):
            if open_entry or english is not None:
                open_entry = True
                key += _norm_locator(line)
            else:
                records.append((None, _norm_locator(line)))
            continue
        if open_entry:
            flush()
        english = line
        open_entry = True
    flush()
    return records


def _same_line_locator(line: str) -> tuple[str, str] | None:
    if ":" not in line:
        return None
    left, right = line.rsplit(":", 1)
    if not left.strip() or not _is_pure_locator(right) or "/" not in right:
        return None
    return left.strip(), _norm_locator(right)


def _is_pure_locator(line: str) -> bool:
    if "[" in line or "]" in line:
        return False
    key = _norm_locator(line)
    if not key or not re.fullmatch(r"[0-9][0-9/\-,]*", key):
        return False
    return "/" in key or key.isdigit()


def _member_blocks(draft_text: str) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    name: str | None = None
    body: list[str] = []
    for line in _draft_lines(draft_text):
        if _member_number(line) is not None:
            if name is not None:
                blocks.append((name, body))
            name = line
            body = []
            continue
        if name is not None:
            body.append(line)
    if name is not None:
        blocks.append((name, body))
    return blocks


def _member_number(text: str) -> str | None:
    match = _MEMBER_NUMBER.match(text.strip())
    if match is None:
        return None
    return match.group(1).translate(_DIGITS)


def _structured_unresolved(
    package: NonScripturePackage,
    rows: list[dict[str, Any]],
    links: list[SourceLink],
    flags: list[LinkFlag],
) -> dict[str, str | None]:
    english: dict[str, str | None] = {}
    for line in package.unresolved_lines:
        matches = [row for row in rows if str(row.get("thai", "")).strip() == line.text.strip()]
        if len(matches) != 1:
            flags.append(LinkFlag("missing", line.line_id, "This unresolved source line is not identified once."))
            links.append(SourceLink(line.line_id, "unresolved", line.text, None, "missing"))
            continue
        accepted = _take_prose(
            flags,
            line.line_id,
            str(matches[0].get("english", "")),
            line.text,
            "This unresolved line has no English.",
        )
        english[line.line_id] = accepted
        links.append(
            SourceLink(line.line_id, "unresolved", line.text, accepted, "linked" if accepted else "missing")
        )
    return english


def _role_links(
    links: list[SourceLink],
    flags: list[LinkFlag],
    entry: NonScriptureEntry,
    roles: tuple[str, ...],
) -> None:
    for index, source in enumerate(entry.related_texts):
        line_id = entry.related_line_ids[index] if index < len(entry.related_line_ids) else ""
        role = roles[index].strip() if index < len(roles) else ""
        if attribute_class(source) != "role_prose":
            if line_id:
                links.append(SourceLink(line_id, "attribute", source, None, "preserved", entry.source_line_id))
            continue
        if not line_id:
            flags.append(LinkFlag("ambiguous", entry.source_line_id, f"The role {source.strip()!r} has no source line id."))
            continue
        if role:
            links.append(SourceLink(line_id, "role", source, role, "linked", entry.source_line_id))
        else:
            links.append(SourceLink(line_id, "role", source, None, "missing", entry.source_line_id))


def _paired_reply(
    package: NonScripturePackage,
    english_by_id: Mapping[str, str | None],
    descriptions: Mapping[str, tuple[str, ...]],
    roles: Mapping[str, tuple[str, ...]],
    unresolved_english: Mapping[str, str | None],
) -> str:
    lines = [ENTRIES[package.kind]]
    if not package.entries:
        lines.append("(no confirmed entries)")
    for entry in package.entries:
        lines.append(f"thai: {entry.source_text.strip()}")
        if package.kind == ABBREVIATIONS:
            lines.append(f"english: {entry.source_text.strip()}")
            prose = descriptions.get(entry.source_line_id, tuple("" for _text in entry.related_texts))
            for source, english in zip(entry.related_texts, prose):
                lines.append(f"description thai: {source.strip()}")
                lines.append(f"description english: {english}" if english else "description english:")
        elif package.kind == COMMITTEE:
            lines.append(f"english: {entry.source_text.strip()}")
            prose = roles.get(entry.source_line_id, tuple("" for _text in entry.related_texts))
            for source, english in zip(entry.related_texts, prose):
                lines.append(f"attribute: {source.strip()}")
                lines.append(f"role english: {english}" if english else "role english:")
        else:
            english = english_by_id.get(entry.source_line_id)
            lines.append(f"english: {english}" if english else "english:")
            for locator in entry.related_texts:
                lines.append(f"locator: {locator.strip()}")
    lines.append(UNRESOLVED_HEADING)
    if not package.unresolved_lines:
        lines.append("(no unresolved lines)")
    for line in package.unresolved_lines:
        if line.line_id in package.continuation_line_ids:
            lines.append(f"locator: {line.text.strip()}")
            continue
        lines.append(f"thai: {line.text.strip()}")
        english = unresolved_english.get(line.line_id)
        lines.append(f"english: {english}" if english else "english:")
    return "\n".join(lines)


def _term_link(entry: NonScriptureEntry, english: str | None, status: str) -> SourceLink:
    return SourceLink(entry.source_line_id, "term", entry.source_text, english, status)


def _preserve_related(links: list[SourceLink], entry: NonScriptureEntry) -> None:
    for index, text in enumerate(entry.related_texts):
        if index >= len(entry.related_line_ids):
            continue
        links.append(
            SourceLink(entry.related_line_ids[index], "locator", text, None, "preserved", entry.source_line_id)
        )


def _take_prose(
    flags: list[LinkFlag],
    source_id: str,
    english: str,
    source: str,
    missing_detail: str,
) -> str | None:
    """Return English that can be attached, or flag the line and leave it empty.

    Thai in the English field is an ``unexpected_thai`` flag. The field
    stays empty. A blank line, or a line that only repeats the source,
    is a ``missing`` flag.
    """
    text = english.strip()
    if text and _thai_letter(text):
        flags.append(
            LinkFlag(
                "unexpected_thai",
                source_id,
                f"The English field contains Thai ({text!r}), so it was left empty.",
            )
        )
        return None
    accepted = _prose_english(text, source)
    if accepted is None:
        flags.append(LinkFlag("missing", source_id, missing_detail))
        return None
    return accepted


def _prose_english(english: str, source: str) -> str | None:
    text = english.strip()
    if not text or text == source.strip() or _thai_letter(text):
        return None
    return text


def _thai_letter(text: str) -> bool:
    return _THAI_LETTER.search(text) is not None


def _locator_key(texts: tuple[str, ...]) -> str:
    return _norm_locator("".join(texts))


def _norm_locator(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().translate(_DIGITS).translate(_DASHES))


def _digit_key(text: str) -> str:
    """Digits only, with Thai numerals folded to Western digits."""
    return "".join(char for char in text.translate(_DIGITS) if char.isdigit())


def _contents_field_line(line: str) -> bool:
    return line in {"CONTENTS ENTRIES", "UNRESOLVED LINES"} or line.startswith(
        ("thai:", "english:", "destination page number:")
    )


def _contents_reply_rows(draft_text: str) -> list[dict[str, str]] | None:
    """Rows from a contents reply. Prose returns None, and a number is not paired by position."""
    if "CONTENTS ENTRIES" not in draft_text or "UNRESOLVED LINES" not in draft_text:
        return None
    entries_at = draft_text.rfind("CONTENTS ENTRIES")
    entries_text, _, _unresolved = draft_text[entries_at:].partition("UNRESOLVED LINES")
    rows: list[dict[str, str]] = []
    thai: str | None = None
    english: str | None = None
    for raw in entries_text.splitlines():
        line = raw.strip()
        if line.startswith("thai:"):
            thai = line[len("thai:") :].strip()
            english = None
        elif line.startswith("english:") and thai is not None:
            english = line[len("english:") :].strip()
        elif line.startswith("destination page number:") and thai is not None and english is not None:
            rows.append(
                {
                    "thai": thai,
                    "english": english,
                    "number": line[len("destination page number:") :].strip(),
                }
            )
            thai = None
            english = None
    return rows


def _identifier_element(text: str) -> bool:
    compact = text.strip().translate(_DASHES)
    return bool(compact) and re.fullmatch(r"[\[\]0-9๐-๙./,\-\s]+", compact) is not None


def _draft_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _blocks(value: Any) -> tuple[Mapping[str, Any], ...] | None:
    if not isinstance(value, list):
        return None
    return tuple(item for item in value if isinstance(item, Mapping))


def _scripture_elements(path: Path) -> tuple[tuple[str, str], ...]:
    if not path.is_file():
        return ()
    payload = json.loads(path.read_text(encoding="utf-8"))
    structure = payload.get("structure") if isinstance(payload, dict) else None
    elements = structure.get("elements") if isinstance(structure, dict) else None
    if not isinstance(elements, list):
        return ()
    return tuple(
        (str(item.get("element_id", "")), str(item.get("text", "")))
        for item in elements
        if isinstance(item, dict) and item.get("element_id")
    )


def _empty(pdf_page: int, kind: str, flags: tuple[LinkFlag, ...]) -> RendererDraft:
    return _result(pdf_page, kind, [], flags, None)


def _result(
    pdf_page: int,
    kind: str,
    links: list[SourceLink],
    flags: list[LinkFlag],
    reply: str | None,
) -> RendererDraft:
    return RendererDraft(
        pdf_page=pdf_page,
        kind=kind,
        links=tuple(links),
        flags=tuple(flags),
        reply=reply,
    )

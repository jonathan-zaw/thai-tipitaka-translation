"""Choose the PDF writer for one page.

Scripture stays on the current writer. A confirmed contents page links
each draft title only when that source title is named once, and draws the
source destination number with it. A confirmed
abbreviation, index, or committee page links that draft to the source
relationships and draws the structured reply. An unconfirmed page,
including a chart, stays on the current writer and receives the measured
source layout. When that page is front matter and the measured lines form
an imprint, the front-matter renderer draws the label and value columns.
When they form a volume title, that renderer draws the centered stacks.
When they form an ordinary sutta guide, that renderer draws the centered
title, the left headings, the indented paragraphs, and the corner folio.
When they form a preface, it draws the heading, the indented paragraphs,
and the centered closing lines. The page stays unconfirmed. The page number is not a rule. No model is
called, and a written file does not certify the English.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from classified_pdf import (
    FRONT_LAYOUT,
    GUIDE_NOTE,
    GUIDE_PAIRED_NOTE,
    IMPRINT_NOTE,
    PREFACE_NOTE,
    VOLUME_TITLE_NOTE,
    PageRender,
    _refuse_protected,
    guide_flow_rows,
    imprint_flow_rows,
    preface_flow_rows,
    render_classified_page,
    volume_title_flow_rows,
)
from contents_package import build_contents_package
from nonscripture_package import build_nonscripture_package
from nonscripture_review import parse_nonscripture_response
from page_classifier import CANONICAL
from page_layout import build_page_layout
from page_relationships import (
    ABBREVIATIONS,
    COMMITTEE,
    CONTENTS,
    INDEX,
    analyze_page_relationships,
)
from page_strategy import FRONT_MATTER_STRATEGY, StrategyReview, select_page_strategy
from translation_package import TranslationPackage
from translation_pdf import write_contents_relationship_pdf, write_translation_pdf


SCRIPTURE_ROUTE = "scripture"
CONFIRMED_ROUTE = "confirmed_nonscripture"
CURRENT_ROUTE = "current"
_PAIRED = frozenset({ABBREVIATIONS, INDEX, COMMITTEE})
_CONFIRMED = frozenset({CONTENTS, ABBREVIATIONS, INDEX, COMMITTEE})
REMAINING_CHECKS = (
    "missing content",
    "incorrect English",
    "preserved relationships between source elements",
)
_REMAINING_NOTE = (
    "Missing content, incorrect English, and preserved relationships "
    "between source elements still need their own checks."
)
_THAI_LETTER = re.compile(r"[\u0e00-\u0e7f]")
_OPEN = frozenset({"missing", "ambiguous"})
_OPEN_FLAG = frozenset(
    {
        "missing",
        "ambiguous",
        "unexpected_thai",
        "identifier_mismatch",
        "unapplied_draft",
        "preserved_name",
    }
)


@dataclass(frozen=True)
class RouteRecord:
    """Which writer drew the page. The record does not accept the English.

    ``draft_links`` records which saved-draft line was attached to which
    source element. ``draft_flags`` records a missing, ambiguous, or
    invalid match. Neither field shows that the English says what the
    Thai says.
    """

    pdf_page: int
    route: str
    layout: str
    pdf_written: bool
    translation_complete: bool
    english_followed_paired_format: bool | None
    copies_source_relationships: bool
    note: str
    path: Path | None
    render: PageRender | None = None
    certifies_semantic_accuracy: bool = False
    model_called: bool = False
    checks_still_required: tuple[str, ...] = REMAINING_CHECKS
    draft_links: tuple[Any, ...] = ()
    draft_flags: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.certifies_semantic_accuracy:
            raise ValueError("Routing a page does not certify the English")
        if self.model_called:
            raise ValueError("Routing a page does not call a model")
        if self.route not in {SCRIPTURE_ROUTE, CONFIRMED_ROUTE, CURRENT_ROUTE}:
            raise ValueError(f"Unknown PDF route {self.route!r}")
        if self.checks_still_required != REMAINING_CHECKS:
            raise ValueError("The route cannot drop the remaining checks")
        if self.translation_complete and self.route != CONFIRMED_ROUTE:
            raise ValueError("Only a confirmed paired page can be marked complete")
        if self.translation_complete and not self.english_followed_paired_format:
            raise ValueError("A complete paired page needs a reply in the paired shape")
        if self.translation_complete and not self.copies_source_relationships:
            raise ValueError("A complete paired page copies its source relationships")
        if self.translation_complete and not self.pdf_written:
            raise ValueError("A complete page has a written PDF")
        if self.copies_source_relationships and self.route != CONFIRMED_ROUTE:
            raise ValueError("Source relationships are copied only for a confirmed page")
        paired = self.route == CONFIRMED_ROUTE and self.copies_source_relationships
        if paired and self.english_followed_paired_format is None:
            raise ValueError("A paired page records whether the English followed the reply shape")
        if not paired and self.english_followed_paired_format is not None:
            raise ValueError("Only a paired page records the paired reply shape")


def load_classification_by_page(path: Path) -> dict[int, dict[str, Any]]:
    """Read the stored classification. The file is not rewritten."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ValueError(f"Expected classification results in {path}")
    return {int(item["pdf_page"]): item for item in results}


def write_routed_page(
    destination: Path,
    english: str,
    *,
    pdf_page: int,
    source_thai: str,
    pdf_path: Path,
    extracted_pages_path: Path,
    classification: Mapping[str, Any] | None,
    previous_thai: str | None = None,
    next_thai: str | None = None,
    use_pairing: bool = False,
) -> RouteRecord:
    """Draw one page through the route selected for its classification.

    ``use_pairing`` is off by default and changes nothing. When it is on,
    an ordinary sutta guide and a confirmed contents page put English in a
    source paragraph or title only where ``paragraph_pairing`` has evidence
    for it. Every other source line keeps its Thai and is marked.

    Scripture uses the current writer. A confirmed relationship page uses
    its paired renderer. An imprint front-matter page uses the front-matter
    renderer and the measured source layout, and stays unconfirmed. A
    volume-title page uses the same renderer for its centered stacks and
    also stays unconfirmed. An ordinary sutta guide uses it before a preface
    and stays unconfirmed. A preface uses it for the heading, indented
    paragraphs, and centered closing lines, and stays unconfirmed. Every
    other unconfirmed page uses the current writer and receives that layout.
    """
    if pdf_page < 1:
        raise ValueError(f"PDF page numbers start at 1, got {pdf_page}")
    if not english.strip():
        raise ValueError("The page has no English text to draw.")
    destination = Path(destination)
    category = _category(classification)
    if category == CANONICAL:
        write_translation_pdf(destination, english, source_thai)
        return _record(
            pdf_page,
            SCRIPTURE_ROUTE,
            "scripture",
            True,
            False,
            None,
            False,
            "Scripture uses the current page writer. " + _REMAINING_NOTE,
            destination,
        )

    layout = build_page_layout(
        pdf_page,
        pdf_path=pdf_path,
        extracted_pages_path=extracted_pages_path,
    )
    relationships = analyze_page_relationships(layout)
    selection = select_page_strategy(
        pdf_page,
        source_thai,
        None,
        classification,
        relationships,
        previous_thai=previous_thai,
        next_thai=next_thai,
        use_context_neighbors=False,
    )
    if isinstance(selection, TranslationPackage):
        write_translation_pdf(destination, english, source_thai)
        return _record(
            pdf_page,
            SCRIPTURE_ROUTE,
            "scripture",
            True,
            False,
            None,
            False,
            "Scripture uses the current page writer. " + _REMAINING_NOTE,
            destination,
        )
    if selection.confirmed and selection.strategy in _CONFIRMED:
        return _write_confirmed(
            destination,
            english,
            pdf_page=pdf_page,
            source_thai=source_thai,
            category=category,
            reason=_reason(classification),
            selection=selection,
            source_layout=layout,
            use_pairing=use_pairing,
        )
    if _imprint_front_matter(selection, layout):
        return _write_front_matter_imprint(
            destination,
            english,
            pdf_page=pdf_page,
            source_thai=source_thai,
            category=category,
            reason=_reason(classification),
            source_layout=layout,
        )
    if _volume_title_front_matter(selection, layout):
        return _write_volume_title(
            destination,
            english,
            pdf_page=pdf_page,
            source_thai=source_thai,
            category=category,
            reason=_reason(classification),
            source_layout=layout,
        )
    if _guide_front_matter(selection, layout):
        return _write_guide(
            destination,
            english,
            pdf_page=pdf_page,
            source_thai=source_thai,
            category=category,
            reason=_reason(classification),
            source_layout=layout,
            use_pairing=use_pairing,
        )
    if _preface_front_matter(selection, layout):
        return _write_preface(
            destination,
            english,
            pdf_page=pdf_page,
            source_thai=source_thai,
            category=category,
            reason=_reason(classification),
            source_layout=layout,
        )
    write_translation_pdf(destination, english, source_thai, source_layout=layout)
    return _record(
        pdf_page,
        CURRENT_ROUTE,
        selection.strategy,
        True,
        False,
        None,
        False,
        "An unconfirmed page uses the current page writer. "
        "The measured source layout is passed to that writer. " + _REMAINING_NOTE,
        destination,
    )


def _guide_front_matter(selection: StrategyReview, layout) -> bool:
    """An unconfirmed front-matter page whose measured lines form an ordinary guide."""
    if selection.confirmed or selection.strategy != FRONT_MATTER_STRATEGY:
        return False
    return guide_flow_rows(layout) is not None


def _write_guide(
    destination: Path,
    english: str,
    *,
    pdf_page: int,
    source_thai: str,
    category: str | None,
    reason: str | None,
    source_layout,
    use_pairing: bool = False,
) -> RouteRecord:
    """Draw the ordinary sutta guide. The page stays on the unconfirmed route."""
    rendered = render_classified_page(
        pdf_page=pdf_page,
        category=category,
        strategy=FRONT_MATTER_STRATEGY,
        confirmed=False,
        english=english,
        destination=destination,
        source_layout=source_layout,
        source_thai=source_thai,
        reason=reason,
        use_pairing=use_pairing,
    )
    if rendered.layout != FRONT_LAYOUT or rendered.note not in {GUIDE_NOTE, GUIDE_PAIRED_NOTE}:
        raise ValueError("The guide route drew a page that is not an ordinary sutta guide")
    if rendered.translation_complete:
        raise ValueError("A sutta-guide page stays untranslated")
    return _record(
        pdf_page,
        CURRENT_ROUTE,
        rendered.layout,
        rendered.path is not None,
        False,
        None,
        False,
        f"{rendered.note} The page stays unconfirmed. {_REMAINING_NOTE}",
        rendered.path,
        rendered,
    )


def _preface_front_matter(selection: StrategyReview, layout) -> bool:
    """An unconfirmed front-matter page whose measured lines form a preface."""
    if selection.confirmed or selection.strategy != FRONT_MATTER_STRATEGY:
        return False
    return preface_flow_rows(layout) is not None


def _write_preface(
    destination: Path,
    english: str,
    *,
    pdf_page: int,
    source_thai: str,
    category: str | None,
    reason: str | None,
    source_layout,
) -> RouteRecord:
    """Draw the preface. The page stays on the unconfirmed route."""
    rendered = render_classified_page(
        pdf_page=pdf_page,
        category=category,
        strategy=FRONT_MATTER_STRATEGY,
        confirmed=False,
        english=english,
        destination=destination,
        source_layout=source_layout,
        source_thai=source_thai,
        reason=reason,
    )
    if rendered.layout != FRONT_LAYOUT or rendered.note != PREFACE_NOTE:
        raise ValueError("The preface route drew a page that is not a preface")
    if rendered.translation_complete:
        raise ValueError("A preface page stays untranslated")
    return _record(
        pdf_page,
        CURRENT_ROUTE,
        rendered.layout,
        rendered.path is not None,
        False,
        None,
        False,
        f"{rendered.note} The page stays unconfirmed. {_REMAINING_NOTE}",
        rendered.path,
        rendered,
    )


def _volume_title_front_matter(selection: StrategyReview, layout) -> bool:
    """An unconfirmed front-matter page whose measured lines form a volume title."""
    if selection.confirmed or selection.strategy != FRONT_MATTER_STRATEGY:
        return False
    return volume_title_flow_rows(layout) is not None


def _write_volume_title(
    destination: Path,
    english: str,
    *,
    pdf_page: int,
    source_thai: str,
    category: str | None,
    reason: str | None,
    source_layout,
) -> RouteRecord:
    """Draw the centered title stacks. The page stays on the unconfirmed route."""
    rendered = render_classified_page(
        pdf_page=pdf_page,
        category=category,
        strategy=FRONT_MATTER_STRATEGY,
        confirmed=False,
        english=english,
        destination=destination,
        source_layout=source_layout,
        source_thai=source_thai,
        reason=reason,
    )
    if rendered.layout != FRONT_LAYOUT or rendered.note != VOLUME_TITLE_NOTE:
        raise ValueError("The volume-title route drew a page that is not a volume title")
    if rendered.translation_complete:
        raise ValueError("A volume-title page stays untranslated")
    return _record(
        pdf_page,
        CURRENT_ROUTE,
        rendered.layout,
        rendered.path is not None,
        False,
        None,
        False,
        f"{rendered.note} The page stays unconfirmed. {_REMAINING_NOTE}",
        rendered.path,
        rendered,
    )


def _imprint_front_matter(selection: StrategyReview, layout) -> bool:
    """An unconfirmed front-matter page whose measured lines form an imprint."""
    if selection.confirmed or selection.strategy != FRONT_MATTER_STRATEGY:
        return False
    return imprint_flow_rows(layout) is not None


def _write_front_matter_imprint(
    destination: Path,
    english: str,
    *,
    pdf_page: int,
    source_thai: str,
    category: str | None,
    reason: str | None,
    source_layout,
) -> RouteRecord:
    """Draw the imprint columns. The page stays on the unconfirmed route."""
    rendered = render_classified_page(
        pdf_page=pdf_page,
        category=category,
        strategy=FRONT_MATTER_STRATEGY,
        confirmed=False,
        english=english,
        destination=destination,
        source_layout=source_layout,
        source_thai=source_thai,
        reason=reason,
    )
    if rendered.layout != FRONT_LAYOUT or rendered.note != IMPRINT_NOTE:
        raise ValueError("The imprint route drew a page that is not an imprint")
    if rendered.translation_complete:
        raise ValueError("An imprint page stays untranslated")
    return _record(
        pdf_page,
        CURRENT_ROUTE,
        rendered.layout,
        rendered.path is not None,
        False,
        None,
        False,
        f"{rendered.note} The page stays unconfirmed. {_REMAINING_NOTE}",
        rendered.path,
        rendered,
    )


def _write_confirmed(
    destination: Path,
    english: str,
    *,
    pdf_page: int,
    source_thai: str,
    category: str | None,
    reason: str | None,
    selection: StrategyReview,
    source_layout,
    use_pairing: bool = False,
) -> RouteRecord:
    package = None
    followed: bool | None = None
    draft_links: tuple[Any, ...] = ()
    draft_flags: tuple[Any, ...] = ()
    renderer_english = english
    copies = selection.strategy in _PAIRED
    if selection.strategy == CONTENTS:
        return _write_contents(
            destination,
            english,
            pdf_page=pdf_page,
            category=category,
            selection=selection,
            source_layout=source_layout,
            use_pairing=use_pairing,
        )
    elif copies:
        package = build_nonscripture_package(selection)
        renderer_english, draft_links, draft_flags = _linked_renderer_input(
            pdf_page,
            category,
            english,
            selection,
            package,
            source_layout,
        )
        followed = bool(
            renderer_english
            and parse_nonscripture_response(package, renderer_english).get("followed_format")
        )
    rendered = render_classified_page(
        pdf_page=pdf_page,
        category=category,
        strategy=selection.strategy,
        confirmed=True,
        english=renderer_english,
        package=package,
        relationships=tuple(selection.relationships),
        destination=destination,
        source_layout=source_layout,
        source_thai=source_thai,
        reason=reason,
    )
    complete = bool(copies and followed and rendered.translation_complete)
    withheld = any(getattr(flag, "code", None) == "unexpected_thai" for flag in draft_flags) and not followed
    if copies and withheld:
        note = (
            f"{rendered.note} An English field contained Thai. That linked "
            "reply was left undrawn, and the field stays empty with a flag. "
            + _REMAINING_NOTE
        )
    elif copies and not followed:
        note = (
            f"{rendered.note} The English was not in the paired reply shape, "
            "so the English fields were left unfilled. Locators, tokens, and "
            "attributes are copied from the source relationships. "
            + _REMAINING_NOTE
        )
    elif copies:
        note = (
            f"{rendered.note} English was attached only where one saved-draft "
            "line matched one source element. Missing and ambiguous matches "
            "stay empty and keep a flag. "
            + _REMAINING_NOTE
        )
    else:
        note = f"{rendered.note} {_REMAINING_NOTE}"
    return _record(
        pdf_page,
        CONFIRMED_ROUTE,
        rendered.layout,
        rendered.path is not None,
        complete,
        followed,
        copies,
        note,
        rendered.path,
        rendered,
        draft_links,
        draft_flags,
    )


def _write_contents(
    destination: Path,
    english: str,
    *,
    pdf_page: int,
    category: str | None,
    selection: StrategyReview,
    source_layout=None,
    use_pairing: bool = False,
) -> RouteRecord:
    """Draw source title-to-number rows. English is added only for one exact title.

    With ``use_pairing`` and a source layout, a title or heading also takes
    the draft line that ``paragraph_pairing`` pairs with it by evidence.
    """
    from draft_renderer_link import SavedPage, contents_relationship_rows, link_saved_page

    package = build_contents_package(selection)
    paired = None
    leftover: tuple[str, ...] = ()
    if use_pairing and source_layout is not None:
        paired, leftover = _paired_contents_titles(pdf_page, english, source_layout)
    linked = link_saved_page(
        SavedPage(
            pdf_page=pdf_page,
            draft_text=english,
            draft_blocks=None,
            category=category,
            strategy=selection.strategy,
            confirmed=True,
            package=package,
            scripture_elements=(),
            relationships=tuple(selection.relationships),
            paired_english=paired,
        )
    )
    if linked.certifies_semantic_accuracy:
        raise ValueError("The link result claims the English is semantically correct.")
    if linked.pdf_page != pdf_page or linked.kind != CONTENTS:
        raise ValueError("The linker result does not belong to this contents page.")
    rows = contents_relationship_rows(
        package,
        linked,
        _printed_order(source_layout) if paired is not None else (),
        mark_unresolved=paired is not None,
        ambiguous_lines=leftover,
    )
    _refuse_protected(destination)
    write_contents_relationship_pdf(destination, rows)
    titles = [link for link in linked.links if link.role == "title"]
    followed = bool(titles) and all(link.status == "linked" for link in titles)
    note = (
        "Each contents title keeps the destination number printed beside it. "
        "English is attached only when the draft names that source title once. "
        "A shared destination stays with every title the source gives it. "
        "Missing and ambiguous titles keep the source title. "
        + _REMAINING_NOTE
    )
    return _record(
        pdf_page,
        CONFIRMED_ROUTE,
        "contents",
        True,
        False,
        followed,
        True,
        note,
        destination,
        None,
        linked.links,
        linked.flags,
    )


def _paired_contents_titles(
    pdf_page: int,
    english: str,
    source_layout,
) -> tuple[dict[str, tuple[str, str, str]], tuple[str, ...]]:
    """Source line id to (English, evidence, status) for each paired contents line.

    The second value lists the draft lines no source line used, in draft
    order. A destination number and the folio are not counted as unused
    when their source line has the same number.
    """
    from paragraph_pairing import contents_items, english_lines, folio_pair, pair_contents_page

    items = contents_items(source_layout)
    lines = english_lines(english)
    result = pair_contents_page(pdf_page, items, lines)
    paired: dict[str, tuple[str, str, str]] = {}
    for pair in result.pairs:
        item = items[pair.source_index]
        if item.kind == "text" and item.line_id:
            paired[item.line_id] = (pair.english, pair.evidence, pair.status)
    used = {pair.english_index for pair in result.pairs}
    folio = folio_pair(items, lines)
    if folio is not None and folio[0].line_id:
        paired[folio[0].line_id] = (folio[1], "the folio has the same number in the draft", "established")
        used.add(lines.index(folio[1]))
    leftover = tuple(line for index, line in enumerate(lines) if index not in used)
    return paired, leftover


def _record(
    pdf_page: int,
    route: str,
    layout: str,
    pdf_written: bool,
    translation_complete: bool,
    english_followed_paired_format: bool | None,
    copies_source_relationships: bool,
    note: str,
    path: Path | None,
    render: PageRender | None = None,
    draft_links: tuple[Any, ...] = (),
    draft_flags: tuple[Any, ...] = (),
) -> RouteRecord:
    return RouteRecord(
        pdf_page=pdf_page,
        route=route,
        layout=layout,
        pdf_written=pdf_written,
        translation_complete=translation_complete,
        english_followed_paired_format=english_followed_paired_format,
        copies_source_relationships=copies_source_relationships,
        note=note,
        path=path,
        render=render,
        draft_links=draft_links,
        draft_flags=draft_flags,
    )


def _linked_renderer_input(
    pdf_page: int,
    category: str | None,
    english: str,
    selection: StrategyReview,
    package,
    source_layout=None,
) -> tuple[str | None, tuple[Any, ...], tuple[Any, ...]]:
    """Link one saved draft and return the reply the renderer may draw.

    The saved draft is the text the batch already loaded. Source
    relationships come from the same review that built the package.
    """
    from draft_renderer_link import SavedPage, link_saved_page

    relationships = tuple(selection.relationships)
    saved = SavedPage(
        pdf_page=pdf_page,
        draft_text=english,
        draft_blocks=None,
        category=category,
        strategy=selection.strategy,
        confirmed=True,
        package=package,
        scripture_elements=(),
        relationships=relationships,
        reading_order=_printed_order(source_layout),
    )
    linked = link_saved_page(saved)
    reply, flags = _checked_reply(linked, package, relationships, pdf_page)
    return reply, linked.links, flags


def _printed_order(layout) -> tuple[str, ...]:
    """Line ids in the order the source page prints them, top to bottom."""
    if layout is None:
        return ()
    return tuple(line.line_id for line in sorted(layout.lines, key=lambda line: line.reading_order))


def _checked_reply(linked, package, relationships, pdf_page: int) -> tuple[str | None, tuple[Any, ...]]:
    """Accept a linked reply only when each English field has one source element."""
    from draft_renderer_link import LinkFlag

    if linked.certifies_semantic_accuracy:
        raise ValueError("The link result claims the English is semantically correct.")
    if linked.pdf_page != pdf_page or linked.kind != package.kind:
        raise ValueError("The linker result does not belong to this page.")
    if not relationships:
        raise ValueError("The linker did not receive the source relationships.")
    related: dict[str, set[str]] = {}
    for item in relationships:
        related.setdefault(item.source_line_id, set()).update(item.related_line_ids)
    for entry in package.entries:
        if entry.source_line_id not in related:
            raise ValueError(
                f"The linker did not receive a source relationship for {entry.source_line_id}."
            )
        if any(line_id not in related[entry.source_line_id] for line_id in entry.related_line_ids):
            raise ValueError(
                f"The linker did not receive the related source elements for {entry.source_line_id}."
            )
    texts = _source_text_by_id(package)
    known = set(package.source_line_ids)
    extra: list[Any] = []
    thai_found = False
    for link in linked.links:
        if link.source_id and link.source_id not in known:
            raise ValueError(f"English was linked to an unknown source element {link.source_id}.")
        if link.status == "ambiguous" and link.english:
            raise ValueError(f"An ambiguous match attached English to {link.source_id}.")
        if link.status == "preserved" and link.english is not None:
            raise ValueError(f"A preserved source attribute was replaced on {link.source_id}.")
        if link.source_id in texts and link.source_text != texts[link.source_id]:
            raise ValueError(f"Source text for {link.source_id} does not match the source element.")
        if link.status in _OPEN and not _open_match_is_flagged(link, linked.flags):
            raise ValueError(f"The {link.status} match for {link.source_id} has no flag.")
        if link.english and _THAI_LETTER.search(link.english):
            thai_found = True
            extra.append(
                LinkFlag(
                    "unexpected_thai",
                    link.source_id,
                    f"The English field contains Thai ({link.english!r}). The linked reply was not drawn.",
                )
            )
    flags = tuple(linked.flags) + tuple(extra)
    if thai_found:
        return None, flags
    if linked.reply:
        _reply_keeps_open_fields_empty(package, linked.reply, linked.links)
    return linked.reply, flags


def _open_match_is_flagged(link, flags) -> bool:
    owners = {link.source_id, link.partner_id or ""}
    return any(flag.source_id in owners and flag.code in _OPEN_FLAG for flag in flags)


def _source_text_by_id(package) -> dict[str, str]:
    texts: dict[str, str] = {}
    for entry in package.entries:
        texts[entry.source_line_id] = entry.source_text
        for line_id, text in zip(entry.related_line_ids, entry.related_texts):
            texts[line_id] = text
    for line in package.unresolved_lines:
        texts[line.line_id] = line.text
    return texts


def _reply_keeps_open_fields_empty(package, reply: str, links) -> None:
    """The reply drawn for the renderer keeps rejected English fields empty."""
    parsed = parse_nonscripture_response(package, reply)
    if not parsed.get("followed_format"):
        raise ValueError("The linked reply is not in the paired reply shape.")
    rows = list(parsed["entries"])
    if len(rows) != len(package.entries):
        raise ValueError("The linked reply does not have one row for each source entry.")
    by_id = {link.source_id: link for link in links}
    for entry, row in zip(package.entries, rows):
        if str(row.get("thai", "")).strip() != entry.source_text.strip():
            raise ValueError("The linked reply row does not name its source entry.")
        expected = [text.strip() for text in entry.related_texts]
        parsed_related = [str(text).strip() for text in row.get("related", [])]
        if parsed_related != expected:
            raise ValueError("The linked reply changed a locator, token, name, or qualification.")
        if package.kind == INDEX:
            _index_reply_row(entry, row, by_id)
        elif package.kind == ABBREVIATIONS:
            _description_reply_row(entry, row, by_id)
        elif package.kind == COMMITTEE:
            _committee_reply_row(entry, row, by_id)
    for row in parsed["unresolved"]:
        if row.get("copied_identifier"):
            continue
        thai = str(row.get("thai", "")).strip()
        link = next(
            (
                item
                for item in links
                if item.source_text.strip() == thai and item.role in {"unresolved", "folio"}
            ),
            None,
        )
        if link and link.status in _OPEN and str(row.get("english", "")).strip():
            raise ValueError("An open source line has English in the linked reply.")


def _index_reply_row(entry, row, by_id) -> None:
    link = by_id.get(entry.source_line_id)
    english = str(row.get("english", "")).strip()
    if link is None:
        return
    if link.status in _OPEN and english:
        raise ValueError("An open index entry has English in the linked reply.")
    if link.status == "linked" and english != (link.english or ""):
        raise ValueError("The linked reply term does not match its source element.")


def _description_reply_row(entry, row, by_id) -> None:
    if str(row.get("english", "")).strip() != entry.source_text.strip():
        raise ValueError("The abbreviation token in the reply is not the source token.")
    descriptions = [str(item).strip() for item in row.get("description_english") or ()]
    for index, line_id in enumerate(entry.related_line_ids):
        link = by_id.get(line_id)
        shown = descriptions[index] if index < len(descriptions) else ""
        if link and link.status in _OPEN and shown:
            raise ValueError("An open abbreviation description has English in the linked reply.")
        if link and link.status == "linked" and shown != (link.english or ""):
            raise ValueError("The linked reply description does not match its source element.")


def _committee_reply_row(entry, row, by_id) -> None:
    if str(row.get("english", "")).strip() != entry.source_text.strip():
        raise ValueError("The committee name in the reply is not the printed name.")
    roles = [str(item).strip() for item in row.get("role_english") or ()]
    for index, line_id in enumerate(entry.related_line_ids):
        link = by_id.get(line_id)
        shown = roles[index] if index < len(roles) else ""
        if link and link.status == "preserved" and shown:
            raise ValueError("A preserved name or qualification was replaced in the linked reply.")
        if link and link.status in _OPEN and shown:
            raise ValueError("An open committee attribute has English in the linked reply.")
        if link and link.status == "linked" and link.role == "role" and shown != (link.english or ""):
            raise ValueError("The linked reply role does not match its source element.")


def _category(classification: Mapping[str, Any] | None) -> str | None:
    if not isinstance(classification, Mapping):
        return None
    category = classification.get("category")
    return category if isinstance(category, str) else None


def _reason(classification: Mapping[str, Any] | None) -> str | None:
    if not isinstance(classification, Mapping):
        return None
    reason = classification.get("reason")
    return reason if isinstance(reason, str) else None

"""Assemble one page's translation package from extracted text and context.

The Thai string of the requested PDF page is the only translation source.
Neighboring pages are passed to the structure detector so a bracket that
crosses the page boundary can be recognized. Their text is stored as
context and is never appended to the source.

Approved English support is the context package's
``usable_english_reference_ids``. ``english_usable`` is not a second
selector. Original Pāli and English strings are kept. A display string
drops a leading Bilara number only when that same reference says the
number is not printed.

This module does not detect structure itself, choose a Bilara range,
call a model, or write files.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from page_structure import PageStructure, analyze_structure


READY = "ready"
REVIEW_REQUIRED = "review_required"
ERROR = "error"
NOTE = "note"

APPROVED = "approved"
NONE = "none"
UNESTABLISHED = "unestablished"

ESTABLISHED = "established"
UNSUPPORTED = "unsupported"
UNKNOWN = "unknown"
NO_APPROVED_ENGLISH = "no_approved_english"

CANONICAL = "canonical scripture"
_UNSUPPORTED_WARNING_CODES = frozenset(
    {
        "not_canonical_no_bilara",
        "unmatched_page",
        "missing_pali_alignment",
    }
)
_MISSING = object()


@dataclass(frozen=True)
class PackageCondition:
    """One explicit result of assembly. A note does not change status."""

    code: str
    severity: str
    message: str


@dataclass(frozen=True)
class SeparatedContext:
    """Page-context material that is not the target-page source."""

    previous_page: Mapping[str, Any] | None
    next_page: Mapping[str, Any] | None
    context_only_reference_ids: tuple[str, ...]
    withheld_reference_ids: tuple[str, ...]
    unresolved_references: tuple[Mapping[str, Any], ...]
    warnings: tuple[Mapping[str, Any], ...]
    limitations: tuple[str, ...]
    alignment_stores_segment_to_pdf_page: bool | None


@dataclass(frozen=True)
class SupportingReference:
    """One approved reference. ``record`` is the context object, unchanged."""

    id: str
    original_english: str | None
    original_pali: str | None
    display_english: str | None
    display_pali: str | None
    removed_numbering: str | None
    record: Mapping[str, Any]


@dataclass(frozen=True)
class TranslationPackage:
    """Deterministic assembly result for one PDF page."""

    pdf_page: int
    status: str
    source_thai: str
    structure: PageStructure | None
    supporting_references: tuple[SupportingReference, ...]
    reference_support: str
    mapping_status: str
    separated_context: SeparatedContext | None
    conditions: tuple[PackageCondition, ...]


def assemble_translation_package(
    pdf_page: int,
    source_thai: str | None,
    context: Mapping[str, Any] | None,
    *,
    previous_thai: str | None = None,
    next_thai: str | None = None,
    use_context_neighbors: bool = True,
) -> TranslationPackage:
    """Build one package. ``source_thai`` is the extracted target page.

    ``previous_thai`` and ``next_thai`` override neighbor text used only
    for structure detection. When they are omitted and
    ``use_context_neighbors`` is set, neighbor text is read from the
    context package and kept on ``separated_context``.
    """
    conditions: list[PackageCondition] = []
    if isinstance(source_thai, str):
        authoritative = source_thai
    else:
        authoritative = ""
        conditions.append(
            _condition(
                "missing_source",
                ERROR,
                "The extracted Thai text for this PDF page is missing. "
                "Neighbor text and context references were not used as a substitute.",
            )
        )

    if not isinstance(context, Mapping):
        conditions.append(
            _condition(
                "missing_context" if context is None else "invalid_context",
                ERROR,
                "The page-context package is missing or is not an object. "
                "English references were not selected from english_usable.",
            )
        )
        return _package(
            pdf_page,
            authoritative,
            _structure_for(authoritative, pdf_page, None, None, conditions),
            (),
            UNESTABLISHED,
            UNKNOWN,
            None,
            conditions,
        )

    if not _same_page(context.get("pdf_page", _MISSING), pdf_page):
        code = (
            "context_page_missing"
            if "pdf_page" not in context
            else "context_page_mismatch"
        )
        conditions.append(
            _condition(
                code,
                ERROR,
                "The context package does not identify this PDF page. "
                "No reference range was taken from it.",
            )
        )
        return _package(
            pdf_page,
            authoritative,
            _structure_for(authoritative, pdf_page, None, None, conditions),
            (),
            UNESTABLISHED,
            UNKNOWN,
            None,
            conditions,
        )

    separated = _separated_context(context)
    previous, following = _structure_neighbors(
        context,
        previous_thai,
        next_thai,
        use_context_neighbors,
    )
    structure = _structure_for(authoritative, pdf_page, previous, following, conditions)
    _note_source_mismatch(authoritative, context, conditions)

    approved, approval_error = _approved_ids(context)
    if approval_error is not None:
        conditions.append(approval_error)
        return _package(
            pdf_page,
            authoritative,
            structure,
            (),
            UNESTABLISHED,
            UNKNOWN,
            separated,
            conditions,
        )

    assert approved is not None
    supporting, support = _select_supporting(approved, context, conditions)
    mapping_status = _mapping_status(context, support)
    if support == NONE:
        _note_mapping(mapping_status, conditions)
    return _package(
        pdf_page,
        authoritative,
        structure,
        supporting,
        support,
        mapping_status,
        separated,
        conditions,
    )


def _package(
    pdf_page: int,
    source_thai: str,
    structure: PageStructure | None,
    supporting: tuple[SupportingReference, ...],
    reference_support: str,
    mapping_status: str,
    separated: SeparatedContext | None,
    conditions: list[PackageCondition],
) -> TranslationPackage:
    status = READY
    if any(condition.severity == ERROR for condition in conditions):
        status = ERROR
    elif any(condition.severity == REVIEW_REQUIRED for condition in conditions):
        status = REVIEW_REQUIRED
    return TranslationPackage(
        pdf_page=pdf_page,
        status=status,
        source_thai=source_thai,
        structure=structure,
        supporting_references=supporting,
        reference_support=reference_support,
        mapping_status=mapping_status,
        separated_context=separated,
        conditions=tuple(conditions),
    )


def _structure_for(
    source_thai: str,
    pdf_page: int,
    previous_thai: str | None,
    next_thai: str | None,
    conditions: list[PackageCondition],
) -> PageStructure | None:
    if not source_thai and any(condition.code == "missing_source" for condition in conditions):
        return None
    structure = analyze_structure(
        source_thai,
        previous_thai,
        next_thai,
        pdf_page=pdf_page,
    )
    if structure.detection_status == REVIEW_REQUIRED:
        conditions.append(
            _condition(
                "structure_review_required",
                REVIEW_REQUIRED,
                "The structure detector marked this page review_required.",
            )
        )
    return structure


def _structure_neighbors(
    context: Mapping[str, Any],
    previous_thai: str | None,
    next_thai: str | None,
    use_context_neighbors: bool,
) -> tuple[str | None, str | None]:
    previous = previous_thai
    following = next_thai
    if use_context_neighbors:
        if previous is None:
            previous = _neighbor_thai(context, "previous_page")
        if following is None:
            following = _neighbor_thai(context, "next_page")
    return previous, following


def _neighbor_thai(context: Mapping[str, Any], name: str) -> str | None:
    neighbors = context.get("neighbor_context")
    if not isinstance(neighbors, Mapping):
        return None
    page = neighbors.get(name)
    if not isinstance(page, Mapping):
        return None
    thai = page.get("thai")
    if isinstance(thai, str):
        return thai
    return None


def _note_source_mismatch(
    source_thai: str,
    context: Mapping[str, Any],
    conditions: list[PackageCondition],
) -> None:
    if any(condition.code == "missing_source" for condition in conditions):
        return
    source = context.get("source")
    if not isinstance(source, Mapping):
        return
    stored = source.get("thai")
    if isinstance(stored, str) and stored != source_thai:
        conditions.append(
            _condition(
                "source_context_mismatch",
                REVIEW_REQUIRED,
                "The context package's Thai text differs from the extracted page. "
                "The extracted page remains the source.",
            )
        )


def _approved_ids(
    context: Mapping[str, Any],
) -> tuple[tuple[str, ...] | None, PackageCondition | None]:
    """Return the authority list, or an error when it cannot be established."""
    model = context.get("for_a_future_model", _MISSING)
    top_present = "usable_english_reference_ids" in context
    future_present = isinstance(model, Mapping) and "usable_english_reference_ids" in model
    if model is not _MISSING and not isinstance(model, Mapping):
        return None, _condition(
            "usable_reference_ids_invalid",
            ERROR,
            "for_a_future_model is not an object, so the approved English ids cannot be read.",
        )
    if not top_present and not future_present:
        return None, _condition(
            "usable_reference_ids_missing",
            ERROR,
            "The context package has no usable_english_reference_ids. "
            "English references were not selected from english_usable.",
        )
    top = _parse_id_list(context.get("usable_english_reference_ids")) if top_present else None
    future = (
        _parse_id_list(model.get("usable_english_reference_ids"))
        if future_present and isinstance(model, Mapping)
        else None
    )
    if top_present and top is None or future_present and future is None:
        return None, _condition(
            "usable_reference_ids_invalid",
            ERROR,
            "usable_english_reference_ids is not a list of reference ids.",
        )
    if top_present and future_present and top != future:
        return None, _condition(
            "usable_reference_ids_disagree",
            ERROR,
            "The two usable_english_reference_ids lists disagree. "
            "No English reference was selected.",
        )
    chosen = top if top_present else future
    assert chosen is not None
    return chosen, None


def _parse_id_list(value: Any) -> tuple[str, ...] | None:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        return None
    unique: list[str] = []
    for item in value:
        if item not in unique:
            unique.append(item)
    return tuple(unique)


def _select_supporting(
    approved: tuple[str, ...],
    context: Mapping[str, Any],
    conditions: list[PackageCondition],
) -> tuple[tuple[SupportingReference, ...], str]:
    if not approved:
        return (), NONE
    included = _included_records(context)
    if included is None:
        conditions.append(
            _condition(
                "included_references_missing",
                ERROR,
                "Approved English ids are present, but references.included is missing. "
                "No English reference was selected.",
            )
        )
        return (), UNESTABLISHED
    selected: list[SupportingReference] = []
    missing: list[str] = []
    for segment_id in approved:
        record = included.get(segment_id)
        if record is None:
            missing.append(segment_id)
            continue
        selected.append(_supporting(record))
    if missing:
        conditions.append(
            _condition(
                "approved_reference_not_included",
                REVIEW_REQUIRED,
                "These approved ids are not in references.included and were not taken "
                "from context-only, withheld, or unresolved references: "
                + ", ".join(missing),
            )
        )
    if not selected:
        return (), UNESTABLISHED
    return tuple(selected), APPROVED


def _included_records(context: Mapping[str, Any]) -> dict[str, Mapping[str, Any]] | None:
    references = context.get("references")
    if not isinstance(references, Mapping) or "included" not in references:
        return None
    included = references.get("included")
    if not isinstance(included, list):
        return None
    found: dict[str, Mapping[str, Any]] = {}
    for record in included:
        if not isinstance(record, Mapping):
            continue
        segment_id = record.get("id")
        if isinstance(segment_id, str) and segment_id not in found:
            found[segment_id] = record
    return found


def _supporting(record: Mapping[str, Any]) -> SupportingReference:
    english = record.get("english") if isinstance(record.get("english"), str) else None
    pali = record.get("pali") if isinstance(record.get("pali"), str) else None
    display_english, display_pali, removed = _display_texts(record, english, pali)
    return SupportingReference(
        id=str(record["id"]),
        original_english=english,
        original_pali=pali,
        display_english=display_english,
        display_pali=display_pali,
        removed_numbering=removed,
        record=_freeze(record),
    )


def _display_texts(
    record: Mapping[str, Any],
    english: str | None,
    pali: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Drop a leading number only when this record names it as unprinted.

    The prefix must be the whole leading token. A shorter prefix does not
    eat a longer number, and a number with no metadata is left as printed.
    """
    prefix = _unprinted_prefix(record)
    if prefix is None:
        return english, pali, None
    display_english, removed_english = _strip_prefix(english, prefix)
    display_pali, removed_pali = _strip_prefix(pali, prefix)
    removed = prefix if removed_english or removed_pali else None
    return display_english, display_pali, removed


def _unprinted_prefix(record: Mapping[str, Any]) -> str | None:
    if record.get("reproduce_bilara_numbering") is not False:
        return None
    prefix = record.get("bilara_numbering_not_printed")
    if not isinstance(prefix, str) or not prefix:
        return None
    return prefix


def _strip_prefix(text: str | None, prefix: str) -> tuple[str | None, bool]:
    if text is None:
        return None, False
    if text == prefix:
        return "", True
    if text.startswith(prefix) and text[len(prefix)].isspace():
        return text[len(prefix) :].lstrip(), True
    return text, False


def _mapping_status(context: Mapping[str, Any], reference_support: str) -> str:
    if reference_support == UNESTABLISHED:
        return UNKNOWN
    if reference_support == APPROVED:
        return ESTABLISHED
    warnings = _warning_codes(context)
    alignment = context.get("alignment")
    alignment = alignment if isinstance(alignment, Mapping) else {}
    classification = alignment.get("classification")
    category = classification.get("category") if isinstance(classification, Mapping) else None
    alignment_status = alignment.get("page_alignment_status")
    unsupported = bool(warnings & _UNSUPPORTED_WARNING_CODES)
    if category is not None and category != CANONICAL:
        unsupported = True
    if alignment_status == "unmatched":
        unsupported = True
    if unsupported:
        return UNSUPPORTED
    if category == CANONICAL or alignment_status == "matched":
        return NO_APPROVED_ENGLISH
    return UNKNOWN


def _note_mapping(mapping_status: str, conditions: list[PackageCondition]) -> None:
    """Record an explicit empty reference list. Notes do not change status."""
    if mapping_status == UNSUPPORTED:
        conditions.append(
            _condition(
                "unsupported_page_mapping",
                NOTE,
                "This page has no established Bilara mapping. No reference range was inferred.",
            )
        )
    elif mapping_status == UNKNOWN:
        conditions.append(
            _condition(
                "unknown_page_mapping",
                NOTE,
                "The context package does not establish a Bilara mapping. No reference range was inferred.",
            )
        )
    elif mapping_status == NO_APPROVED_ENGLISH:
        conditions.append(
            _condition(
                "no_approved_english_references",
                NOTE,
                "The context package approves no English references. "
                "english_usable was not used to add any.",
            )
        )


def _separated_context(context: Mapping[str, Any]) -> SeparatedContext:
    neighbors = context.get("neighbor_context")
    neighbors = neighbors if isinstance(neighbors, Mapping) else {}
    limitations = context.get("limitations")
    stored = context.get("alignment_stores_segment_to_pdf_page")
    return SeparatedContext(
        previous_page=_freeze_page(neighbors.get("previous_page")),
        next_page=_freeze_page(neighbors.get("next_page")),
        context_only_reference_ids=_bucket_ids(context, "context_only"),
        withheld_reference_ids=_bucket_ids(context, "withheld"),
        unresolved_references=_bucket_records(context, "unresolved"),
        warnings=_warning_records(context),
        limitations=tuple(item for item in limitations if isinstance(item, str))
        if isinstance(limitations, list)
        else (),
        alignment_stores_segment_to_pdf_page=stored if isinstance(stored, bool) else None,
    )


def _bucket_ids(context: Mapping[str, Any], name: str) -> tuple[str, ...]:
    ids: list[str] = []
    for record in _bucket(context, name):
        if isinstance(record, Mapping) and isinstance(record.get("id"), str):
            ids.append(str(record["id"]))
    return tuple(ids)


def _bucket_records(context: Mapping[str, Any], name: str) -> tuple[Mapping[str, Any], ...]:
    return tuple(_freeze(record) for record in _bucket(context, name) if isinstance(record, Mapping))


def _bucket(context: Mapping[str, Any], name: str) -> list[Any]:
    references = context.get("references")
    if not isinstance(references, Mapping):
        return []
    bucket = references.get(name)
    if not isinstance(bucket, list):
        return []
    return bucket


def _warning_records(context: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    warnings = context.get("warnings")
    if not isinstance(warnings, list):
        return ()
    return tuple(_freeze(warning) for warning in warnings if isinstance(warning, Mapping))


def _warning_codes(context: Mapping[str, Any]) -> set[str]:
    return {
        str(warning["code"])
        for warning in _warning_records(context)
        if isinstance(warning.get("code"), str)
    }


def _freeze_page(value: Any) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    return _freeze(value)


def _freeze(value: Mapping[str, Any]) -> Mapping[str, Any]:
    copied = copy.deepcopy(dict(value))
    return MappingProxyType(copied)


def _same_page(value: Any, pdf_page: int) -> bool:
    if value is _MISSING:
        return False
    if value == pdf_page:
        return True
    if isinstance(value, str) and value.isdigit() and int(value) == pdf_page:
        return True
    return False


def _condition(code: str, severity: str, message: str) -> PackageCondition:
    return PackageCondition(code=code, severity=severity, message=message)


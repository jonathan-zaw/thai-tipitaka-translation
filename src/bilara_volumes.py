"""Volume mapping specs. The mapper reads these; it does not embed them.

A spec is the data required before the range rule can be tried:

- local Pāli source (edition + volume of text that contains ``[N]`` items)
- Bilara root Pāli files, in reading order
- English translation files when a translation exists
- page/reference files for the printed-page search window
- which Bilara collection and document uids that local volume contains

Register a spec only after that volume has been checked. Passing a spec
object into the mapper tries it without registering it. pali_siam volume
9 (``sya-9``) is the first registered case: Dīgha documents dn1–dn13 and
the ``sya9.N`` page window. That registration does not describe any other
volume, including the rest of Dīgha.
"""

from __future__ import annotations

from dataclasses import dataclass

from bilara_paths import BilaraDocument, build_bilara_documents


# Names and explanations of the data a further volume has to supply.
NEW_VOLUME_REQUIREMENTS: tuple[tuple[str, str], ...] = (
    (
        "local_pali_source",
        "Thai-script Pāli edition and volume whose text contains [N] item markers.",
    ),
    (
        "bilara_root",
        "Root Pāli JSON files for each document, in reading order.",
    ),
    (
        "english_translation",
        "Translation JSON with the same segment ids, when a translation exists. "
        "Leave it out when none exists. An empty English string means the Pāli "
        "segment is mapped and that segment has no English.",
    ),
    (
        "page_reference_files",
        "Reference JSON used as a printed-page window. A token such as sya9.12 "
        "limits the text search; it is not local item 12 and not a Bilara segment id.",
    ),
    (
        "collection_mapping",
        "Pitaka, collection, and the document uids this local volume contains, "
        "in reading order. The volume number does not imply them.",
    ),
)


@dataclass(frozen=True)
class LocalPaliSource:
    """Where the Thai-script ``[N]`` items are read from."""

    edition: str
    volume: int


@dataclass(frozen=True)
class PageReference:
    """Printed-page tokens in Bilara reference files.

    ``edition_code='sya'`` and ``edition_volume=9`` match tokens ``sya9.N``.
    ``N`` is a printed page used only to limit the exact-text search.
    This number can differ from the local Pāli volume.
    """

    edition_code: str
    edition_volume: int

    @property
    def token_example(self) -> str:
        return f"{self.edition_code}{self.edition_volume}.1"


@dataclass(frozen=True)
class MatchParameters:
    """Exact-match settings for the range rule.

    These values are the ones checked on pali_siam volume 9. A further
    volume starts from them and needs its own check before registration.
    """

    window_pad: int = 1
    near_end_slack: int = 40
    min_start_prefix: int = 8
    min_suffix_match: int = 24
    # Used only after the printed-page window has no opening. Volume 9 stays at 0.
    # Volume 10's sya10 token can sit a few segments after the Siam page.
    forward_segments: int = 0
    # Printed pages after the window, used only when that window has no start
    # later than the previous item. Volume 9 stays at 0. The low edge of the
    # window is not moved, so an earlier copy of a refrain is not added.
    forward_pages: int = 0
    # Used only after the exact opening missed. Volume 9 keeps vowel length.
    fold_vowel_length: bool = False
    # Siam ``ṃ + h`` romanizes as ``mh``; Mahāsaṅgīti writes ``ñh``.
    # Used when the paragraph begins inside a segment, not as a strict opening.
    niggahita_before_h: bool = False
    # A Siam paragraph may begin at a sentence inside one Bilara segment.
    mid_segment_start: bool = False
    extra_optional_particles: tuple[str, ...] = ()
    # One substitution at the point the openings diverge. Volume 9 has none.
    extra_lexical_swaps: tuple[tuple[str, str], ...] = ()
    # Named opening rewrites tried only after the exact opening missed or tied.
    opening_rewrites: tuple[str, ...] = ()
    # When several variant openings agree, keep the one whose following
    # sentences are in this paragraph, otherwise the earliest. Volume 9
    # keeps its existing successor test.
    prefer_supported_variant: bool = False
    # Last resort after the opening missed: the earliest later sentence that
    # occurs in this paragraph and not in the previous one. Volume 9 stays off.
    contained_sentence_start: bool = False
    # A closing line may differ by one letter and one extra character.
    # Compared only with the end of the paragraph. Volume 9 stays off.
    closing_line_edits: bool = False


@dataclass(frozen=True)
class VolumeMappingSpec:
    """One local volume mapped onto an ordered list of Bilara documents."""

    identifier: str
    title: str
    local_pali: LocalPaliSource
    pitaka: str
    collection: str
    documents: tuple[BilaraDocument, ...]
    page_reference: PageReference
    match: MatchParameters
    validated: bool
    validation_note: str
    aliases: tuple[int | str, ...] = ()
    # When true, a repeated [N] is a footnote. The paragraph is the first
    # [N] on the page where the items column introduces N.
    use_items_column: bool = False

    def requirements(self) -> dict[str, object]:
        """Plain data a caller needs in order to support this volume."""
        return {
            "identifier": self.identifier,
            "title": self.title,
            "validated": self.validated,
            "validation_note": self.validation_note,
            "local_pali_source": {
                "edition": self.local_pali.edition,
                "volume": self.local_pali.volume,
            },
            "bilara_root": [document.root_path for document in self.documents],
            "english_translation": [
                document.translation_path for document in self.documents
            ],
            "page_reference_files": [
                document.reference_path for document in self.documents
            ],
            "collection_mapping": {
                "pitaka": self.pitaka,
                "collection": self.collection,
                "document_uids": [document.uid for document in self.documents],
            },
            "page_reference_edition": {
                "edition_code": self.page_reference.edition_code,
                "edition_volume": self.page_reference.edition_volume,
                "token_example": self.page_reference.token_example,
            },
            "match_parameters": {
                "window_pad": self.match.window_pad,
                "near_end_slack": self.match.near_end_slack,
                "min_start_prefix": self.match.min_start_prefix,
                "min_suffix_match": self.match.min_suffix_match,
                "forward_segments": self.match.forward_segments,
                "forward_pages": self.match.forward_pages,
                "fold_vowel_length": self.match.fold_vowel_length,
                "niggahita_before_h": self.match.niggahita_before_h,
                "mid_segment_start": self.match.mid_segment_start,
                "extra_optional_particles": list(self.match.extra_optional_particles),
                "extra_lexical_swaps": [list(pair) for pair in self.match.extra_lexical_swaps],
                "opening_rewrites": list(self.match.opening_rewrites),
                "prefer_supported_variant": self.match.prefer_supported_variant,
                "contained_sentence_start": self.match.contained_sentence_start,
                "closing_line_edits": self.match.closing_line_edits,
            },
        }


def make_volume_spec(
    *,
    identifier: str,
    title: str,
    local_pali: LocalPaliSource,
    pitaka: str,
    collection: str,
    document_uids: tuple[str, ...],
    page_reference: PageReference,
    validated: bool,
    validation_note: str,
    aliases: tuple[int | str, ...] = (),
    use_items_column: bool = False,
    root_edition: str = "ms",
    translation_lang: str | None = "en",
    translation_author: str | None = "sujato",
    include_translation: bool = True,
    match: MatchParameters | None = None,
) -> VolumeMappingSpec:
    """Build a spec from a collection id and an ordered uid list.

    This does not register the spec. Add a checked spec to
    ``VALIDATED_VOLUMES`` after its range mapping has been tested.
    """
    if not identifier.strip():
        raise ValueError("A volume spec needs an identifier")
    if not validation_note.strip():
        raise ValueError("A volume spec needs a validation note")
    documents = build_bilara_documents(
        pitaka=pitaka,
        collection=collection,
        uids=document_uids,
        root_edition=root_edition,
        translation_lang=translation_lang,
        translation_author=translation_author,
        include_translation=include_translation,
    )
    return VolumeMappingSpec(
        identifier=identifier,
        title=title,
        local_pali=local_pali,
        pitaka=pitaka,
        collection=collection,
        documents=documents,
        page_reference=page_reference,
        match=match if match is not None else MatchParameters(),
        validated=validated,
        validation_note=validation_note,
        aliases=aliases,
        use_items_column=use_items_column,
    )


VOLUME_9 = make_volume_spec(
    identifier="sya-9",
    aliases=(9, "9", "volume-9", "sya9"),
    title="pali_siam volume 9, Bilara dn1–dn13, sya9 printed-page window",
    local_pali=LocalPaliSource(edition="pali_siam", volume=9),
    pitaka="sutta",
    collection="dn",
    document_uids=tuple(f"dn{number}" for number in range(1, 14)),
    page_reference=PageReference(edition_code="sya", edition_volume=9),
    match=MatchParameters(
        window_pad=1,
        near_end_slack=40,
        min_start_prefix=8,
        min_suffix_match=24,
    ),
    validated=True,
    validation_note=(
        "Checked for pali_siam volume 9 items 1–385. Each local [N] span "
        "maps to an ordered Bilara range in dn1–dn13, then to those same "
        "segment ids in Sujato English. Successive ranges do not share a "
        "segment. sya9.N is only the printed-page window. This spec stops at dn13."
    ),
)


def _with_volume_10(
    volume_9: VolumeMappingSpec,
) -> tuple[VolumeMappingSpec, ...]:
    """Register Volume 10 once its own module has built the spec.

    The import is here, after Volume 9 exists, so the two modules can
    refer to each other without a half-built spec.
    """
    from volume10_candidate import get_volume_10

    return (volume_9, get_volume_10())


VALIDATED_VOLUMES: tuple[VolumeMappingSpec, ...] = _with_volume_10(VOLUME_9)

VolumeRef = int | str | VolumeMappingSpec


class VolumeNotConfigured(ValueError):
    """No registered mapping spec exists for this identifier."""


def _registry(
    specs: tuple[VolumeMappingSpec, ...],
) -> dict[int | str, VolumeMappingSpec]:
    found: dict[int | str, VolumeMappingSpec] = {}
    for spec in specs:
        if not spec.validated:
            raise ValueError(
                f"{spec.identifier} cannot be registered until its mapping is validated"
            )
        for key in (spec.identifier, *spec.aliases):
            previous = found.get(key)
            if previous is not None and previous.identifier != spec.identifier:
                raise ValueError(
                    f"Mapping id {key!r} is already used by {previous.identifier}"
                )
            found[key] = spec
    return found


REGISTRY: dict[int | str, VolumeMappingSpec] = _registry(VALIDATED_VOLUMES)


def validated_volumes() -> tuple[VolumeMappingSpec, ...]:
    return VALIDATED_VOLUMES


def _unconfigured_message(volume: object) -> str:
    lines = [
        f"No validated mapping is registered for {volume!r}.",
        "Mapping is available for a registered volume, or for a VolumeMappingSpec "
        "passed in directly once its data is in place.",
        "Required data:",
    ]
    for name, explanation in NEW_VOLUME_REQUIREMENTS:
        lines.append(f"- {name}: {explanation}")
    registered = ", ".join(spec.identifier for spec in VALIDATED_VOLUMES)
    lines.append(f"Currently validated: {registered}.")
    return "\n".join(lines)


def resolve_mapping_spec(volume: VolumeRef) -> VolumeMappingSpec:
    """Return a spec object as-is, or a registered spec for an id.

    An unregistered id raises ``VolumeNotConfigured``. An explicit spec
    may still be unvalidated; that is how a further volume is tried
    before it is registered.
    """
    if isinstance(volume, VolumeMappingSpec):
        return volume
    try:
        return REGISTRY[volume]
    except KeyError:
        raise VolumeNotConfigured(_unconfigured_message(volume)) from None

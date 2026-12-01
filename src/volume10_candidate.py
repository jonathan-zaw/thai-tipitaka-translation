"""Volume 10 mapping rules for pali_siam (Dīgha Mahāvagga, dn14–dn23).

The spec is registered from ``bilara_volumes`` after the boundary audit
passes. Volume 9's matcher and classifier are unchanged: every flag
below defaults off there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from bilara_volumes import VolumeMappingSpec


# Outside the scripture run, a page needs more than the Volume 9 minimum
# before shared doctrinal wording is treated as the sutta itself.
CANONICAL_HIT_MINIMUM = 12

_SPEC: VolumeMappingSpec | None = None


def get_volume_10() -> VolumeMappingSpec:
    """The one Volume 10 spec, shared with the registry."""
    global _SPEC
    if _SPEC is not None:
        return _SPEC
    from bilara_volumes import (
        LocalPaliSource,
        MatchParameters,
        PageReference,
        make_volume_spec,
    )

    # Registration imports this function while the spec is being built.
    if _SPEC is not None:
        return _SPEC
    _SPEC = make_volume_spec(
        identifier="sya-10",
        aliases=(10, "10", "volume-10", "sya10", "sya-10-candidate"),
        title="pali_siam volume 10, Bilara dn14–dn23, sya10 page window",
        local_pali=LocalPaliSource(edition="pali_siam", volume=10),
        pitaka="sutta",
        collection="dn",
        document_uids=tuple(f"dn{number}" for number in range(14, 24)),
        page_reference=PageReference(edition_code="sya", edition_volume=10),
        use_items_column=True,
        match=MatchParameters(
            window_pad=1,
            near_end_slack=40,
            min_start_prefix=8,
            min_suffix_match=24,
            # Segment extension pulled earlier refrain copies into the window.
            # Extra printed pages are searched only after the page window has
            # no start later than the previous item, and only past the high page.
            forward_segments=0,
            forward_pages=8,
            fold_vowel_length=True,
            niggahita_before_h=True,
            mid_segment_start=True,
            extra_lexical_swaps=(
                ("idamattha", "imamattha"),
                ("sacepajaha", "sacejaha"),
                ("atthisaṅkhalika", "atthikasaṅkhalika"),
                ("atthisaṅkhalikannimmamsa", "atthikasaṅkhalikannimamsa"),
                ("purimenacāham", "purimenevaaham"),
                ("ñāyenacameparato", "ñāyenamecarato"),
                # Siam “evaṃ vutte, bhikkhave, vipassī” is the Mahāsaṅgīti
                # “atha kho, bhikkhave, vipassī” that introduces the same verse.
                ("evamvutte", "athakho"),
            ),
            extra_optional_particles=("pana", "so"),
            opening_rewrites=("aparihaniya-number",),
            prefer_supported_variant=True,
            contained_sentence_start=True,
            closing_line_edits=True,
        ),
        validated=True,
        validation_note=(
            "Checked for pali_siam volume 10 items 1–330. Footnote brackets "
            "are not paragraph numbers. Each items-column paragraph maps to "
            "an ordered Bilara range in dn14–dn23. A later paragraph cannot "
            "start before the previous one. When the printed page has no such "
            "opening, the search continues onto later sya10 pages. Vowel "
            "length, ṃ+h/ñh, and listed edition spellings are tried only "
            "after the exact opening missed. Successive ranges do not share "
            "a segment, and no scripture body segment is left between them."
        ),
    )
    return _SPEC


def candidate_spec() -> VolumeMappingSpec:
    return get_volume_10()


VOLUME_10 = get_volume_10()

"""Bilara file locations inside a data directory.

Paths follow the SuttaCentral layout used by the checked-in files:

    root/pli/{edition}/{pitaka}/{collection}/{uid}_root-pli-{edition}.json
    translation/{lang}/{author}/{pitaka}/{collection}/{uid}_translation-{lang}-{author}.json
    reference/pli/{edition}/{pitaka}/{collection}/{uid}_reference.json

A new pitaka or collection is another set of paths. This module does not
choose which documents belong to a local volume.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BilaraDocument:
    """One Bilara text and the files that share its segment ids.

    ``translation_path`` is omitted when no English (or other) translation
    is available. Reference and root files use the same segment ids.
    """

    uid: str
    root_path: str
    reference_path: str
    translation_path: str | None = None


def root_pli_path(
    *,
    pitaka: str,
    collection: str,
    uid: str,
    edition: str = "ms",
) -> str:
    return f"root/pli/{edition}/{pitaka}/{collection}/{uid}_root-pli-{edition}.json"


def translation_path(
    *,
    pitaka: str,
    collection: str,
    uid: str,
    lang: str,
    author: str,
) -> str:
    return (
        f"translation/{lang}/{author}/{pitaka}/{collection}/"
        f"{uid}_translation-{lang}-{author}.json"
    )


def reference_path(
    *,
    pitaka: str,
    collection: str,
    uid: str,
    edition: str = "ms",
) -> str:
    return f"reference/pli/{edition}/{pitaka}/{collection}/{uid}_reference.json"


def build_bilara_documents(
    *,
    pitaka: str,
    collection: str,
    uids: tuple[str, ...],
    root_edition: str = "ms",
    translation_lang: str | None = "en",
    translation_author: str | None = "sujato",
    include_translation: bool = True,
) -> tuple[BilaraDocument, ...]:
    """Build document paths in the given reading order.

    ``uids`` is the order segments are concatenated. It is the caller's
    list of texts for one local volume, which may be only part of a
    Bilara collection.
    """
    if not uids:
        raise ValueError("A Bilara document list needs at least one uid")
    if len(set(uids)) != len(uids):
        raise ValueError("Bilara document uids must be unique")
    if include_translation and (not translation_lang or not translation_author):
        raise ValueError("A translation path needs both a language and an author")

    documents: list[BilaraDocument] = []
    for uid in uids:
        translated = None
        if include_translation:
            translated = translation_path(
                pitaka=pitaka,
                collection=collection,
                uid=uid,
                lang=translation_lang or "",
                author=translation_author or "",
            )
        documents.append(
            BilaraDocument(
                uid=uid,
                root_path=root_pli_path(
                    pitaka=pitaka,
                    collection=collection,
                    uid=uid,
                    edition=root_edition,
                ),
                reference_path=reference_path(
                    pitaka=pitaka,
                    collection=collection,
                    uid=uid,
                    edition=root_edition,
                ),
                translation_path=translated,
            )
        )
    return tuple(documents)

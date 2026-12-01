"""Prompt for one non-scripture package.

The prompt quotes the package's Thai lines. It does not translate them
or call a model. A glossary line supplies cited terminology for that
word and does not certify the whole line.
"""

from __future__ import annotations

from contents_glossary import ContentsGlossary, contents_glossary
from extra_page_shelf import ExtraPageShelf, prompt_shelf_additions
from nonscripture_package import NonScripturePackage, REVIEW_PHRASES
from page_relationships import ABBREVIATIONS, COMMITTEE, INDEX, INLINE_LOCATOR
from page_strategy import BLANK_STRATEGY


ENTRIES = {
    INDEX: "INDEX ENTRIES",
    ABBREVIATIONS: "ABBREVIATION ENTRIES",
    COMMITTEE: "COMMITTEE ENTRIES",
}
SOURCE_HEADING = "SOURCE LINES"
UNRESOLVED_HEADING = "UNRESOLVED LINES"
GLOSSARY_HEADING = "GLOSSARY"


def build_nonscripture_prompt(
    package: NonScripturePackage,
    glossary: ContentsGlossary | None = None,
    shelf: ExtraPageShelf | None = None,
) -> tuple[str, str]:
    """Return the system prompt and the user prompt. The same package renders the same text.

    ``shelf`` is the accepted extra-page shelf. When it is omitted, the
    prompt is the exact glossary prompt.
    """
    if not isinstance(package, NonScripturePackage):
        raise TypeError("The non-scripture prompt accepts a non-scripture package")
    text = _package_text(package)
    selected = _glossary_for_package(package, contents_glossary(glossary))
    selected, reminders = prompt_shelf_additions(text, shelf, selected)
    return _system_prompt(package), _user_prompt(package, selected, reminders)


def _system_prompt(package: NonScripturePackage) -> str:
    return "\n".join(
        (
            "You translate one Thai non-scripture page into English.",
            "The user message contains the source and then the output shape.",
            "The source is not the answer. Write a reply in the output shape only.",
            "Copy each thai field exactly, including Thai digits and brackets.",
            "In an english prose field, write a Thai numeral as a Western digit, such as 62 or 4.",
            "A number word may form a compound, such as fourfold or eightfold. That compound counts as the numeral.",
            "An english prose field must not keep a Thai letter or a Thai digit.",
            "Do not invent an expansion that the printed description does not say.",
            "A personal name with no authorized English form stays as printed. Do not replace it with a different name.",
            "An English ordinal such as first or fourth is also acceptable when the Thai phrase is ordinal.",
            "Copy each locator, destination, abbreviation token, and attribute exactly.",
            "Do not convert those identifier digits to other numerals.",
            "Translate an abbreviation only from its printed description. Leave description english empty when that description does not explain the token.",
            "Translate an index term. Keep every locator on that term, copied exactly and in the same order.",
            "Copy a personal name exactly. Put a Thai role in role english. Leave role english empty for a degree, a parenthetical name, or a printed number.",
            "A number inside a translated title is not a locator or a destination.",
            "Do not invent a locator, a destination, a description, or a relationship.",
            "Unresolved lines stay unresolved. Do not attach one to a neighboring entry.",
            "Do not add, omit, or reorder a source line.",
            "A glossary entry is approved terminology for that Thai word. It does not certify the meaning of the whole line.",
            f"This page kind is {package.kind}. Structural formatting is not semantic approval.",
        )
    )


def _user_prompt(
    package: NonScripturePackage,
    glossary: ContentsGlossary,
    reminders: tuple[str, ...] = (),
) -> str:
    lines = [
        "SOURCE",
        "This block is Thai source text. Do not return it unchanged as the translation.",
        f"page kind: {package.kind}",
    ]
    if package.notes:
        lines.append("review notes:")
        lines.extend(f"- {note}" for note in package.notes)
    if package.kind in ENTRIES:
        lines.extend(_paired_source(package))
    else:
        lines.extend(_prose_source(package))
    lines.extend(_glossary_lines(glossary))
    lines.extend(reminders)
    lines.extend(_review_lines(package))
    lines.extend(_output_shape(package))
    return "\n".join(lines)


def _paired_source(package: NonScripturePackage) -> list[str]:
    lines = [ENTRIES[package.kind]]
    if not package.entries:
        lines.append("(no confirmed entries)")
    for entry in package.entries:
        lines.append(f"thai: {entry.source_text}")
        lines.extend(_related_source_lines(package.kind, entry.related_texts))
    lines.append(UNRESOLVED_HEADING)
    if not package.unresolved_lines:
        lines.append("(no unresolved lines)")
    for line in package.unresolved_lines:
        if line.line_id in package.continuation_line_ids:
            lines.append(f"locator: {line.text}")
        else:
            lines.append(f"thai: {line.text}")
    return lines


def _prose_source(package: NonScripturePackage) -> list[str]:
    if package.kind == BLANK_STRATEGY and not package.unresolved_lines:
        return ["BLANK PAGE", "(no source lines)"]
    lines = [SOURCE_HEADING]
    if not package.unresolved_lines:
        lines.append("(no source lines)")
    for line in package.unresolved_lines:
        lines.append(f"thai: {line.text}")
    return lines


def _related_source_lines(kind: str, texts: tuple[str, ...]) -> list[str]:
    label = _related_label(kind)
    return [f"{label}: {text}" for text in texts]


def _related_label(kind: str) -> str:
    if kind == INDEX:
        return "locator"
    if kind == ABBREVIATIONS:
        return "description thai"
    if kind == COMMITTEE:
        return "attribute"
    raise ValueError(f"This page kind has no related-line label: {kind}")


def _glossary_lines(glossary: ContentsGlossary) -> list[str]:
    if not glossary:
        return []
    lines = [
        "",
        GLOSSARY_HEADING,
        "Use these English words for the listed Thai words. Translate the other words in the line.",
        "When a longer listed word appears, use the longer rendering.",
        "Each listed rendering is approved terminology for that word. Using it does not certify the meaning of the whole line.",
    ]
    lines.extend(f"{thai} = {english}" for thai, english in glossary)
    return lines


def _review_lines(package: NonScripturePackage) -> list[str]:
    if not package.human_review_phrases:
        return []
    lines = [
        "",
        "HUMAN REVIEW",
        "These Thai phrases have no approved English in the local glossary. Leave them for a person.",
        "Do not invent a replacement.",
    ]
    lines.extend(package.human_review_phrases)
    return lines


def _output_shape(package: NonScripturePackage) -> list[str]:
    lines = [
        "",
        "OUTPUT",
        "Reply in this shape. Do not include the example lines in the reply.",
        "Copy each source line into its thai field exactly, including Thai digits.",
        "Copy each locator, description thai field, and attribute exactly.",
        "In english prose, write Thai numerals as Western digits. An English ordinal is acceptable when the Thai phrase is ordinal.",
        "An abbreviation token stays in its english field. Translate a clear description. Do not invent an expansion.",
        "An index locator stays on its own term. Do not drop, add, or reorder locators.",
        "A committee name stays as printed. role english translates a Thai role and stays empty for a degree or a parenthetical name.",
        "Use a glossary rendering when one is listed. The example lines are not source lines.",
        "The words ตัวอย่าง and Example show the shape. They are not source lines.",
    ]
    if package.kind == INDEX:
        lines.extend(
            (
                ENTRIES[INDEX],
                "thai: ตัวอย่าง",
                "english: Example",
                "locator: ๑/๒",
                UNRESOLVED_HEADING,
                "thai: [๔]",
                "english: [4]",
            )
        )
        if package.continuation_line_ids:
            lines.append("A continuation locator is copied with locator: and has no english line.")
        if any(INLINE_LOCATOR in entry.evidence for entry in package.entries):
            lines.append(
                "A locator printed inside its thai line is copied exactly. Do not replace a character in that locator."
            )
    elif package.kind == ABBREVIATIONS:
        lines.extend(
            (
                ENTRIES[ABBREVIATIONS],
                "thai: ตย.",
                "english: ตย.",
                "description thai: ตัวอย่างคำ",
                "description english: Example term",
                UNRESOLVED_HEADING,
                "thai: [๔]",
                "english: [4]",
            )
        )
    elif package.kind == COMMITTEE:
        lines.extend(
            (
                ENTRIES[COMMITTEE],
                "thai: ตัวอย่าง",
                "english: ตัวอย่าง",
                "attribute: ประธาน",
                "role english: Chair",
                "attribute: ป.ธ. ๙",
                "role english:",
                UNRESOLVED_HEADING,
                "thai: [๔]",
                "english: [4]",
            )
        )
    elif package.kind == BLANK_STRATEGY and not package.unresolved_lines:
        lines.extend(("BLANK PAGE", "(no source lines)"))
    else:
        lines.extend(
            (
                SOURCE_HEADING,
                "thai: ตัวอย่าง ๒",
                "english: Example 2",
            )
        )
    return lines


def _package_text(package: NonScripturePackage) -> str:
    parts = [entry.source_text for entry in package.entries]
    for entry in package.entries:
        parts.extend(entry.related_texts)
    parts.extend(line.text for line in package.unresolved_lines)
    return "\n".join(parts)


def _glossary_for_package(package: NonScripturePackage, glossary: ContentsGlossary) -> ContentsGlossary:
    text = _package_text(package)
    return tuple((thai, english) for thai, english in glossary if thai in text)


def prompt_mentions_review_phrases(system_prompt: str, user_prompt: str) -> bool:
    """True when the prompt names the review phrases without supplying English for them."""
    combined = system_prompt + "\n" + user_prompt
    return all(phrase in combined for phrase in REVIEW_PHRASES)

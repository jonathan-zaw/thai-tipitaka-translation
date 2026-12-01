"""Prompt for one contents package.

The prompt quotes the package's Thai lines. It does not translate them,
call a model, or write a file. Destination numbers remain the digits
printed beside each contents title.

The source block and the requested output use different fields. The
first experiment copied the source because the source field was also
called ``title``.
"""

from __future__ import annotations

from dataclasses import dataclass

from contents_glossary import ContentsGlossary, contents_glossary, terms_for_text
from contents_package import ContentsPackage
from extra_page_shelf import ExtraPageShelf, prompt_shelf_additions


ENTRIES_HEADING = "CONTENTS ENTRIES"
UNRESOLVED_HEADING = "UNRESOLVED LINES"
GLOSSARY_HEADING = "GLOSSARY"


@dataclass(frozen=True)
class ContentsPrompt:
    """Instructions plus the contents source. No English translation is included."""

    system_prompt: str
    user_prompt: str


def build_contents_prompt(
    package: ContentsPackage,
    glossary: ContentsGlossary | None = None,
    shelf: ExtraPageShelf | None = None,
) -> ContentsPrompt:
    """Render one contents package. The same package and glossary render the same text.

    ``shelf`` is the accepted extra-page shelf. When it is omitted, the
    prompt is the exact glossary prompt. A similar shelf spelling is a
    reminder and is not added to the approved glossary.
    """
    if not isinstance(package, ContentsPackage):
        raise TypeError("The contents prompt accepts a contents package")
    text = _package_text(package)
    if glossary is None:
        selected = terms_for_text(text)
    else:
        selected = _glossary_for_package(package, contents_glossary(glossary))
    selected, reminders = prompt_shelf_additions(text, shelf, selected)
    return ContentsPrompt(
        system_prompt=_system_prompt(),
        user_prompt=_user_prompt(package, selected, reminders),
    )


def _system_prompt() -> str:
    return "\n".join(
        (
            "You translate one Thai table-of-contents page into English.",
            "The user message contains the source and then the output shape.",
            "The source is not the answer. Write a reply in the output shape only.",
            "Each english line translates the words in the thai line above it.",
            "Copying a thai title into the english line is not a translation.",
            "In the english line, write a Thai numeral as a Western digit, such as 62 or 4.",
            "Keep that numeral in the same place in the line as the Thai. Do not move a count to the front.",
            "An English ordinal such as first or fourth is also acceptable when the Thai phrase is ordinal.",
            "A number word may form a compound, such as eightfold.",
            "Do not copy Thai digits into the english line.",
            "The thai field copies its source line exactly, including Thai digits.",
            "Do not replace that source line with an English word or an English number word.",
            "Copy each destination page number exactly, including its original digits and brackets.",
            "Do not convert those destination digits to other numerals.",
            "A number inside a title is not that entry's destination number.",
            "When a source line contains an equals sign, translate the words after the equals sign in their own order.",
            "Do not replace that gloss with a different summary.",
            "A destination page number belongs only to the entry where the source prints it.",
            "Copy a bracketed destination exactly when the source lists that bracketed number as the destination.",
            "Unresolved lines are not entries. Do not give an unresolved line a destination page number.",
            "Do not attach an unresolved line to a neighboring entry.",
            "An unresolved bracketed folio stays unresolved. Do not turn it into a destination number.",
            "Do not add an entry that is not present in the source.",
            "Do not omit or reorder a source line.",
            "Do not combine separate entries or add an explanation that is not in the source.",
            "A glossary entry is approved terminology for that Thai word. It does not certify the meaning of the whole line.",
        )
    )


def _user_prompt(
    package: ContentsPackage,
    glossary: ContentsGlossary,
    reminders: tuple[str, ...] = (),
) -> str:
    lines = [
        "SOURCE",
        "This block is Thai source text. Do not return it unchanged as the translation.",
        ENTRIES_HEADING,
    ]
    if not package.entries:
        lines.append("(no confirmed contents entries)")
    for entry in package.entries:
        lines.append(f"thai: {entry.title_text}")
        lines.append(f"destination page number: {entry.number_text}")
    lines.append(UNRESOLVED_HEADING)
    if not package.unresolved_lines:
        lines.append("(no unresolved lines)")
    for line in package.unresolved_lines:
        lines.append(f"thai: {line.text}")
    lines.extend(_glossary_lines(glossary))
    lines.extend(reminders)
    lines.extend(
        (
            "",
            "OUTPUT",
            "Reply in this shape. Do not include the example lines in the reply.",
            "Translate the words in every thai line.",
            "Copy each source line into its thai field exactly, including Thai digits.",
            "In the english line, write Thai numerals as Western digits and keep each numeral where the Thai line places it. An English ordinal is acceptable when the Thai phrase is ordinal. A compound such as eightfold counts as that number.",
            "Translate ที่ when a Thai digit follows it. Use a glossary rendering when one is listed.",
            "The destination field keeps the source digits. Do not put a title's number into another entry's destination.",
            "An unresolved bracketed folio stays unresolved. Its english line uses Western digits, and it has no destination.",
            "Translate the words after the equals sign in their own order. Do not replace that gloss with a different summary.",
            "The words ตัวอย่าง and Example show the shape. They are not source lines.",
            ENTRIES_HEADING,
            "thai: ตัวอย่าง ๒",
            "english: Example 2",
            "destination page number: ๑",
            UNRESOLVED_HEADING,
            "thai: [๔]",
            "english: [4]",
        )
    )
    return "\n".join(lines)


def _package_text(package: ContentsPackage) -> str:
    parts = [entry.title_text for entry in package.entries]
    parts.extend(line.text for line in package.unresolved_lines)
    return "\n".join(parts)


def _glossary_for_package(package: ContentsPackage, glossary: ContentsGlossary) -> ContentsGlossary:
    text = _package_text(package)
    return tuple((thai, english) for thai, english in glossary if thai in text)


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

"""Choose how one classified page is prepared for translation.

Canonical scripture stays on the existing sutta package. Every other
category uses the contents package or the non-scripture package that
already matches its layout. This module does not call a model, write a
draft, or approve a translation.
"""

from __future__ import annotations

from typing import Any

from contents_package import build_contents_package
from contents_prompt import build_contents_prompt
from nonscripture_package import build_nonscripture_package
from nonscripture_prompt import build_nonscripture_prompt
from page_relationships import ABBREVIATIONS, COMMITTEE, CONTENTS, INDEX
from page_strategy import BLANK_STRATEGY, FRONT_MATTER_STRATEGY, StrategyReview
from translation_package import TranslationPackage


# What each category is allowed to change. These are rules, not page numbers.
CATEGORY_RULES = {
    "canonical scripture": "Use the existing sutta translation. Do not send it through the non-scripture prompt.",
    FRONT_MATTER_STRATEGY: "Translate the prose in source order. Keep the page boundary. English must not keep Thai letters or Thai digits.",
    CONTENTS: "Translate each title. Copy each destination number exactly and keep the title attached to that number.",
    "contents_unconfirmed": "Translate each source line in order. Do not invent a destination number.",
    ABBREVIATIONS: "Copy each abbreviation token exactly. Translate a printed description that names or explains it. Leave an unexplained token unresolved.",
    INDEX: "Translate each index term. Copy every locator exactly, in the same order, still attached to that term.",
    COMMITTEE: "Keep each personal name and each source attribute as printed. Translate a Thai role in role english. Leave a degree or a parenthetical name unresolved.",
    BLANK_STRATEGY: "Do not call the translator. A blank page has no English to produce.",
    "unrecognized": "Keep every source line unresolved and in order. Do not invent a list relationship.",
}


def prepare_category_translation(selection: TranslationPackage | StrategyReview) -> dict[str, Any]:
    """Build the request for one page. Nothing is sent and nothing is written."""
    if isinstance(selection, TranslationPackage):
        return {
            "pipeline": "canonical_sutta",
            "page_category": "canonical scripture",
            "call_translator": True,
            "translator": "existing_sutta_prompt",
            "model_called": False,
            "accepted_translation": False,
            "certifies_semantic_accuracy": False,
            "rule": CATEGORY_RULES["canonical scripture"],
            "system_prompt": None,
            "user_prompt": None,
        }
    if not isinstance(selection, StrategyReview):
        raise TypeError("A page translation is prepared from a strategy result")

    category = selection.strategy
    if category == CONTENTS and selection.confirmed:
        package = build_contents_package(selection)
        prompt = build_contents_prompt(package)
        system_prompt, user_prompt = prompt.system_prompt, prompt.user_prompt
        package_payload = package.as_dict()
    else:
        package = build_nonscripture_package(selection)
        system_prompt, user_prompt = build_nonscripture_prompt(package)
        package_payload = package.as_dict()
        if category == CONTENTS and not selection.confirmed:
            category = "contents_unconfirmed"

    call_translator = category != BLANK_STRATEGY
    return {
        "pipeline": "nonscripture_review" if category != "canonical scripture" else "canonical_sutta",
        "page_category": category,
        "call_translator": call_translator,
        "translator": None if not call_translator else "existing_category_prompt",
        "model_called": False,
        "accepted_translation": False,
        "certifies_semantic_accuracy": False,
        "rule": CATEGORY_RULES.get(category, CATEGORY_RULES["unrecognized"]),
        "source_line_ids": list(package_payload.get("source_line_ids", ())),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "package": package_payload,
    }

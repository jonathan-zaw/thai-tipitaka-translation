"""One wording for each recurring term and formula, across every volume.

Each rule names the English forms to replace, the one form to use, and a test on the Thai page
that must hold before the rule applies, so that an English word is changed only where the Thai
has the term it renders. The rules are applied one page at a time and each page becomes one
reviewed correction in data/corrections/volumeN_drafts.json, with the Thai line as evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

CLOSING = "no other task for the sake of this state anymore"
_FORMULA = re.compile(
    r"(?:nothing (?:further|more|else)|no (?:other|further|more) (?:task|work|duty)s?)(?: to be done)? for (?:the sake of )?this (?:state|existence)(?: of being)?(?: (?:any further|anymore|any more|again|anew|further))?",
    re.I,
)
_SMELL = re.compile("กลิ่น|กลิน|ฆาน")
_SMELL_AFTER = r"(?:craving for|perception of|regarding|delight in|attachment to|desire for|lust for|cling to|nose and|clinging to|non-obtaining of|of)"


@dataclass(frozen=True)
class Rule:
    pattern: re.Pattern
    new: Callable[[re.Match], str]
    thai_ok: Callable[[str], bool]
    defect: str
    basis: str
    key: str  # a Thai string used to pick the evidence line
    from_volume: int = 0  # the first volume the rule applies to


def _keep_case(match: re.Match, new: str) -> str:
    return new[0].upper() + new[1:] if match.group(0)[:1].isupper() else new


RULES: tuple[Rule, ...] = (
    Rule(_FORMULA, lambda m: CLOSING, lambda th: "กิจ" in th, "The closing formula is worded several ways across the volumes", "the Thai ไม่มีกิจอื่นเพื่อความเป็นอย่างนี้อีกต่อไป names an other task; one wording is used in every volume", "กิจอื่น"),
    Rule(re.compile(r"\btactile objects\b"), lambda m: "tangible objects", lambda th: "โผ" in th, "The touch sense-object (โผฏฐัพพะ) is worded several ways", "tangible objects is the one wording used in every volume", "โผ"),
    Rule(re.compile(r"\btactile object\b"), lambda m: "tangible object", lambda th: "โผ" in th, "The touch sense-object (โผฏฐัพพะ) is worded several ways", "tangible object matches tangible objects", "โผ"),
    Rule(re.compile(r"\btactile sensations\b"), lambda m: "tangible objects", lambda th: "โผ" in th, "The touch sense-object (โผฏฐัพพะ) is worded several ways", "the sense-object list reads tangible objects", "โผ"),
    Rule(re.compile(r"\btactile element\b"), lambda m: "tangible element", lambda th: "โผ" in th, "The touch sense-object (โผฏฐัพพะ) is worded several ways", "โผฏฐัพพธาตุ is the element of tangible objects", "โผ"),
    Rule(re.compile(r"\btangibles\b"), lambda m: "tangible objects", lambda th: "โผ" in th, "The touch sense-object (โผฏฐัพพะ) is worded several ways", "tangible objects is the one wording used in every volume", "โผ"),
    Rule(re.compile(r"\b(sounds?)((?:, | \.\.\. |,? and )?)smells\b", re.I), lambda m: m.group(1) + m.group(2) + "odors", lambda th: bool(_SMELL.search(th)), "The smell sense-object (กลิ่น) is worded two ways", "odors is the form used in most places", "กลิ่น"),
    Rule(re.compile(r"\b(sounds?)((?:, | \.\.\. |,? and )?)smell\b(?=,? (?:and )?(?:tastes?|odors?|\.\.\.))", re.I), lambda m: m.group(1) + m.group(2) + "odor", lambda th: bool(_SMELL.search(th)), "The smell sense-object (กลิ่น) is worded two ways", "odors is the form used in most places", "กลิ่น"),
    Rule(re.compile(r"\bsmells((?:, | \.\.\. |,? and )tastes?)\b", re.I), lambda m: "odors" + m.group(1), lambda th: bool(_SMELL.search(th)), "The smell sense-object (กลิ่น) is worded two ways", "odors is the form used in most places", "กลิ่น"),
    Rule(re.compile(r"\bsmell((?:, | \.\.\. |,? and )tastes?)\b", re.I), lambda m: "odor" + m.group(1), lambda th: bool(_SMELL.search(th)), "The smell sense-object (กลิ่น) is worded two ways", "odors is the form used in most places", "กลิ่น"),
    Rule(re.compile(r"\b(%s) smells\b" % _SMELL_AFTER), lambda m: m.group(1) + " odors", lambda th: bool(_SMELL.search(th)), "The smell sense-object (กลิ่น) is worded two ways", "odors is the form used in most places", "กลิ่น"),
    Rule(re.compile(r"\bsmell base\b"), lambda m: "odor base", lambda th: bool(_SMELL.search(th)), "The smell sense-object (กลิ่น) is worded two ways", "odor base is the majority form", "กลิ่น"),
    Rule(re.compile(r"\bSmells \(smell\)"), lambda m: "Odors (odor)", lambda th: bool(_SMELL.search(th)), "The smell sense-object (กลิ่น) is worded two ways", "odors is the form used in most places", "กลิ่น"),
    Rule(re.compile(r"\bodour(s?)\b", re.I), lambda m: ("odor" if m.group(0)[0].islower() else "Odor") + m.group(1), lambda th: True, "British spelling odour in an American-spelling book", "the book spells odor", "กลิ่น"),
    Rule(re.compile(r"\b(?:an? |the )?(?:educated|learned) noble disciple", re.I), lambda m: ("an " if m.group(0).lower().startswith(("a ", "an ")) else ("the " if m.group(0).lower().startswith("the ") else "")) + "instructed noble disciple", lambda th: "อริยสาวก" in th or "สดับ" in th, "Inconsistent rendering of อริยสาวกผู้ได้สดับ", "the hearer-disciple is the instructed noble disciple in every volume", "อริยสาวก"),
    Rule(re.compile(r"\b(mind[- ]objects|mental objects|mind[- ]object|mental object)\b", re.I), lambda m: "mental phenomena" if m.group(0).lower().endswith("s") else "mental phenomenon", lambda th: "ธรรมารมณ์" in th or "ธรรม" in th, "Inconsistent rendering of ธรรมารมณ์", "mental phenomena is the form chosen for the books", "ธรรมารมณ์", 18),
    Rule(re.compile(r"Nipphid[aā]?"), lambda m: "Nibbidā", lambda th: "นิพพิทา" in th, "Nibbidā misspelled Nipphidā", "นิพพิทา is nibbidā", "นิพพิทา"),
    Rule(re.compile(r"Gandhabba(?:rāya|rakāya|lāya)"), lambda m: "Gandhabbakāya", lambda th: "คันธัพพกาย" in th, "Misspelled Pali name", "คันธัพพกาย is Gandhabbakāya", "คันธัพพกาย"),
    Rule(re.compile(r"magadhañña"), lambda m: "makadhañña", lambda th: "อามกธัญญ" in th, "Vagga name invented from the Thai (magadha for makadha)", "อามกธัญญ is āmakadhañña", "อามกธัญญ"),
)


def term_spans(text: str, thai: str, volume: int = 99):
    """The replacements the rules ask for on one page: (start, end, new, defect, basis, key)."""
    spans = []
    for rule in RULES:
        if volume < rule.from_volume or not rule.thai_ok(thai):
            continue
        for match in rule.pattern.finditer(text):
            new = rule.new(match)
            new = _keep_case(match, new) if new[:1].islower() else new
            if new != match.group(0):
                spans.append((match.start(), match.end(), new, rule.defect, rule.basis, rule.key))
    return spans

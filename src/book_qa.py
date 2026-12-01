"""Structural checks and certain repairs for one translated volume.

The Thai text layer is an OCR of a scan. It misreads digits (๘ as ๔, ๒ as ๖, ๙ as ๔), puts the
running header anywhere on the page, and the model copies those slips into list numbers,
paragraph numbers and page references. These checks look for the kind of mistake, not for one
page: a number out of sequence, a header row out of order, a stray number at the end of a page, a
contents page drawn as plain text, a draft the model cut off, Thai or other non-Latin letters, one
term worded several ways, and text lost between the draft and the PDF.

    python src/book_qa.py 19            report only, writes data/review/qa_volume19.md
    python src/book_qa.py 19 --fix      also correct what is certain, redraw those pages

A repair is made only when the neighbours settle it (a number that differs from the only value
that fits in one digit). Everything else is listed for a person. Each repair is saved as a reviewed
correction with the Thai line as evidence, so a redraw from the drafts keeps it.
"""

from __future__ import annotations

import collections
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from contents_pages import write_contents_page
from page_layout import PROJECT_ROOT
from prepare_volume import VOLUMES
from redraw_volume import (
    apply_draft_corrections,
    order_header_row,
    page_context,
    redraw_pages,
    shorten_running_header,
    split_merged_header,
)
from term_standards import term_spans

_MARKER = re.compile(r"(?m)^(\s*\[)(\d{1,4})(\])")
_LIST_TOKEN = re.compile(r"(^|\n|[a-zṃṅñṭḍṇḷāīūḥ.)]\s)(\d{1,2})\.\s+(?=[A-ZĀĪŪṀṄÑṬḌṆḶ])")
_NON_LATIN = lambda c: c.isalpha() and not unicodedata.name(c, "").startswith("LATIN")  # noqa: E731


@dataclass
class Report:
    volume: int
    repairs: dict[int, list] = field(default_factory=dict)  # page -> spans (start, end, new, defect, basis, key)
    findings: dict[str, list] = field(default_factory=dict)  # check -> [(page, detail)]
    redraw_only: set[int] = field(default_factory=set)  # pages the renderer fixes by rule

    def note(self, check: str, page: int, detail: str) -> None:
        self.findings.setdefault(check, []).append((page, detail))

    def repair(self, page: int, span: tuple) -> None:
        self.repairs.setdefault(page, []).append(span)


def one_digit_apart(read: int, true: int) -> bool:
    """A number that differs from the value that fits by one digit, as a misread scan digit does."""
    a, b = str(read), str(true)
    return a != b and len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def sequence_repairs(values: list[tuple[int, int]], starts: list[int] | None = None, near: int | None = None) -> list[tuple[int, int]]:
    """For a run of (position, number), the (position, true number) that the neighbours settle.

    A number is repaired when the numbers on both sides run a, a+2 and it is one digit from a+1.
    ``starts`` gives where each number sits in the text; with ``near`` the three numbers must lie
    within that many characters of each other, as the items of one list do.
    """
    out = []
    for i in range(1, len(values) - 1):
        before, here, after = values[i - 1][1], values[i][1], values[i + 1][1]
        if near is not None and starts is not None and (starts[i] - starts[i - 1] > near or starts[i + 1] - starts[i] > near):
            continue
        # a list the text layer prints column by column runs 1, 3, 5, 7: the steps of two are the list, not a misread digit
        stepping = (i + 2 < len(values) and values[i + 2][1] == after + 2) or (i >= 2 and values[i - 2][1] == before - 2)
        if after == before + 2 and here != before + 1 and one_digit_apart(here, before + 1) and not stepping:
            out.append((values[i][0], before + 1))
    return out


def _load(volume: int):
    _pdf, root, _h, _c = VOLUMES[volume]
    thai = {int(i["page"]): i["text"] for i in json.loads((root / "extracted_pages.json").read_text(encoding="utf-8"))}
    drafts = {}
    for path in (root / "drafts").glob("page_*.json"):
        drafts[int(path.stem[5:])] = json.loads(path.read_text(encoding="utf-8")).get("text") or ""
    return root, thai, drafts


def check_markers(report: Report, drafts: dict[int, str], category: dict[int, str]) -> None:
    run = []
    for page in sorted(drafts):
        if category.get(page) != "canonical scripture":
            continue  # front matter and contents number their brackets in other ways
        for match in _MARKER.finditer(drafts[page]):
            run.append(((page, match.start(2), match.end(2)), int(match.group(2))))
    for (page, start, end), true in sequence_repairs(run):
        report.repair(page, (start, end, str(true), "Paragraph number copied from a misread scan digit", "the paragraph numbers on both sides run a, a+2 and this one is one digit from a+1", "["))
    fixed = {pos for pos, _ in sequence_repairs(run)}
    for i in range(1, len(run) - 1):
        (page, start, end), b = run[i]
        a, c = run[i - 1][1], run[i + 1][1]
        if (page, start, end) not in fixed and (b < a or b > c) and not (c == b + 1 or b == a + 1):
            report.note("marker out of order", page, f"[{a}] [{b}] [{c}]")


_HEADER_LINE = re.compile(r"paṇṇāsaka|Sa[mṃ]yut\w*\]|vagga\s+\d+\.|Sutta Piṭaka")


_ABBREVIATED = re.compile(r"(?:and so on|\.\.\.|etc\.)\s*$", re.I)


def _is_header_line(text: str, position: int) -> bool:
    """A running header line numbers the book's parts (paṇṇāsaka, vagga, sutta), not one list."""
    start = text.rfind("\n", 0, position) + 1
    end = text.find("\n", position)
    if _ABBREVIATED.search(text[max(0, position - 14) : position]):  # "1. ... and so on 7. ..." skips on purpose
        return True
    return bool(_HEADER_LINE.search(text[start : end if end != -1 else len(text)]))


def check_lists(report: Report, drafts: dict[int, str]) -> None:
    for page, text in sorted(drafts.items()):
        found = [m for m in _LIST_TOKEN.finditer(text) if not _is_header_line(text, m.start(2))]
        tokens = [((m.start(2), m.end(2)), int(m.group(2))) for m in found]
        for (start, end), true in sequence_repairs(tokens, [m.start(2) for m in found], near=160):
            report.repair(page, (start, end, str(true), "List number copied from a misread scan digit", "the list runs a, a+2 around this item, which is one digit from a+1", "."))


def check_headers(report: Report, drafts: dict[int, str], thai: dict[int, str]) -> None:
    for page, text in drafts.items():
        if text.strip() and order_header_row(split_merged_header(text, thai[page]), thai[page]) != text:
            report.redraw_only.add(page)


def check_trailing_number(report: Report, drafts: dict[int, str], thai: dict[int, str]) -> None:
    for page, text in sorted(drafts.items()):
        body = text.rstrip()
        last = body.splitlines()[-1].strip() if body else ""
        if not re.fullmatch(r"\d{1,3}\.", last):
            continue
        thai_last = thai[page].rstrip().splitlines()[-1].strip() if thai[page].strip() else ""
        if not thai_last.startswith(tuple("๐๑๒๓๔๕๖๗๘๙")) or "." not in thai_last[:4]:
            start = len(body) - len(last)
            report.repair(page, (start - 1 if start else start, len(body), "", "A list number added at the end of the page that the Thai does not have", "the Thai page does not end with a numbered item", "."))
        else:
            report.note("page ends with a bare number", page, last)


def check_leading_numbers(report: Report, drafts: dict[int, str], contents_drawn: set[int], category: dict[int, str]) -> None:
    """A draft that starts with bare numbers, because the Thai prints page numbers after titles.

    On a contents page the writer uses those numbers. On a page drawn as text they are stray lines,
    but only when the text itself already holds each of them: on an index page, or a contents page
    that continues from the page before, they are references that belong to an entry.
    """
    for page, text in sorted(drafts.items()):
        if page in contents_drawn or category.get(page, "").startswith("index"):
            continue
        lines = text.splitlines()
        count = 0
        while count < len(lines) and re.fullmatch(r"\d{1,4}", lines[count].strip()):
            count += 1
        rest = "\n".join(lines[count:])
        held = all(re.search(rf"(?<!\d){re.escape(lines[i].strip())}(?!\d)", rest) for i in range(count))
        if count >= 2 and held:
            report.repair(page, (0, sum(len(x) + 1 for x in lines[:count]), "", "Page numbers listed at the start of a page that is not a contents page", "the Thai prints them after the titles they belong to; the text already holds them", "["))


_NIPATA = {
    "เอกกนิบาต": "Ekakanipāta", "ทุกนิบาต": "Dukanipāta", "ติกนิบาต": "Tikanipāta", "จตุกกนิบาต": "Catukkanipāta",
    "ปัญจกนิบาต": "Pañcakanipāta", "ฉักกนิบาต": "Chakkanipāta", "สัตตกนิบาต": "Sattakanipāta", "อัฏฐกนิบาต": "Aṭṭhakanipāta",
    "นวกนิบาต": "Navakanipāta", "ทสกนิบาต": "Dasakanipāta", "เอกาทสกนิบาต": "Ekādasakanipāta",
}
_THAI_NIPATA = re.compile(r"อังคุตตรนิกาย\s+(\S*นิบาต)")
_ENGLISH_NIPATA = re.compile(r"(?<=Aṅguttaranikāya )\S*nipāta\S*")


def check_nipata_header(report: Report, drafts: dict[int, str], thai: dict[int, str]) -> None:
    """The running header of an Aṅguttara page names the nipāta the page is in, not the whole volume."""
    for page, text in sorted(drafts.items()):
        found = _THAI_NIPATA.search("\n".join(thai[page].splitlines()[:4]))
        if not found or found.group(1) not in _NIPATA:
            continue
        head_end = sum(len(line) + 1 for line in text.splitlines()[:4])
        match = _ENGLISH_NIPATA.search(text[:head_end])
        wanted = _NIPATA[found.group(1)]
        if match and match.group(0) != wanted:
            report.repair(page, (match.start(), match.end(), wanted, "The running header names the whole volume, not the nipāta the page is in", "the Thai header line names " + found.group(1), "อังคุตตรนิกาย"))


def check_small_type(report: Report, volume: int, root: Path, category: dict[int, str]) -> None:
    """A page whose text is drawn very small: the renderer shrank it to make a long page fit."""
    pdf = root / f"volume_{volume}.pdf"
    if not pdf.exists():
        return
    doc = pymupdf.open(pdf)
    for number in range(1, len(doc) + 1):
        if category.get(number, "").startswith("index"):
            continue
        sizes = collections.Counter()
        for block in doc[number - 1].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if span["text"].strip():
                        sizes[round(span["size"], 1)] += len(span["text"])
        if sizes:
            main = sizes.most_common(1)[0][0]
            if main < 8.5:
                report.note("text drawn smaller than 8.5 point", number, f"{main} point")


_GLUED = re.compile(r"\b[a-z]{3,}[A-Z][a-z]{3,}\b")


def check_glued_words(report: Report, drafts: dict[int, str]) -> None:
    """Two words run together in the draft, such as 'vagSupport'; a Pali word never has a capital inside."""
    for page, text in sorted(drafts.items()):
        found = _GLUED.findall(text)
        if found:
            report.note("words run together in the draft", page, ", ".join(sorted(set(found))[:4]))


def _thai_number(text: str) -> int | None:
    digits = "๐๑๒๓๔๕๖๗๘๙"
    try:
        return int("".join(str(digits.index(c)) for c in text))
    except ValueError:
        return None


def check_list_gaps(report: Report, drafts: dict[int, str], thai: dict[int, str]) -> None:
    """A numbered item the Thai prints and the English lacks, between two items the English has."""
    for page, text in sorted(drafts.items()):
        thai_numbers = [n for n in (_thai_number(m.group(1)) for m in re.finditer(r"(?m)^\s*([๐-๙]{1,2})\s*\.\s*(?![๐-๙])\S", thai[page])) if n]
        english = [int(m.group(1)) for m in re.finditer(r"(?<![\w.])(\d{1,2})\.(?=\s+\S)", text)]  # items may share a line
        if len(thai_numbers) < 4 or not english:
            continue
        have = set(english)
        extra = have - set(thai_numbers)  # a Thai number the scan misread is the English number one digit away
        missing = sorted({n for n in thai_numbers if n not in have and (n - 1 in have or n + 1 in have) and n <= 40 and not any(one_digit_apart(n, m) for m in extra)})
        if missing:
            report.note("a numbered item in the Thai is missing from the English", page, f"numbers {missing[:6]}")


def _runs(order: list[int], wanted: list[int]) -> bool:
    """The numbers appear one after another, in that order, among the numbered lines of the Thai page."""
    return any(order[i : i + len(wanted)] == wanted for i in range(len(order)))


def check_list_skips(report: Report, drafts: dict[int, str], category: dict[int, str], thai: dict[int, str]) -> None:
    """An English list that skips a number (6, 8), or that starts at 2 after the line introducing it.

    Only when the Thai prints the missing item between the same two items. Items that share a line are read
    as items, and two-column lists, which the Thai also prints out of order, are left alone.
    """
    token = re.compile(r"(?<![\w.])(\d{1,2})\.(?=\s+\S)")
    for page, text in sorted(drafts.items()):
        if category.get(page, "").startswith(("index", "table of contents")):
            continue
        thai_order = [n for n in (_thai_number(m.group(1)) for m in re.finditer(r"(?m)^\s*([๐-๙]{1,2})\s*\.\s*(?![๐-๙])\S", thai[page])) if n]
        found = [(m.start(), int(m.group(1))) for m in token.finditer(text)]
        starts = {m.start(1) for m in re.finditer(r"(?m)^(\d{1,2})\.", text)}
        for (at, before), (nxt, after) in zip(found, found[1:]):
            # items of one list: both at the start of a line, one line after the other, outside a running header
            if after == before + 2 and at in starts and nxt in starts and "\n" not in text[at:nxt].strip("\n") and nxt - at <= 160 and not _is_header_line(text, at) and not _is_header_line(text, nxt):
                near = {n for pos, n in found if abs(pos - at) <= 140}
                if before + 1 not in near and _runs(thai_order, [before, before + 1, after]):
                    report.note("a numbered English list skips a number", page, f"{before} then {after}")
        line_start = [m for m in re.finditer(r"(?m)^(\d{1,2})\.\s+\S", text)]
        for m in line_start:
            if int(m.group(1)) == 2 and text[: m.start()].rstrip().endswith(":") and not any(n == 1 and 0 < m.start() - pos < 600 for pos, n in found) and _runs(thai_order, [1, 2]) and re.search(r"(?m)^3\.", text[m.end() :]):
                report.note("a numbered English list starts at 2", page, text[m.start() : m.start() + 40].replace("\n", " "))


def check_letters(report: Report, drafts: dict[int, str]) -> None:
    for page, text in sorted(drafts.items()):
        bad = sorted({c for c in text if _NON_LATIN(c)})
        if bad:
            report.note("non-Latin letters in the draft", page, "".join(bad)[:12])


def check_responses(report: Report, root: Path, drafts: dict[int, str]) -> None:
    for path in sorted((root / "responses").glob("page_*.json")):
        page = int(path.stem[5:])
        reason = json.loads(path.read_text(encoding="utf-8")).get("finish_reason")
        if reason not in (None, "STOP"):
            report.note("the model stopped early", page, str(reason))
    for page, text in sorted(drafts.items()):
        if not text.strip():
            report.note("no draft text", page, "empty")


def check_contents(report: Report, volume: int, thai: dict[int, str], drafts: dict[int, str]) -> set[int]:
    """Refused contents pages go in the report; the pages the contents writer does draw are returned."""
    _extracted, category, first = page_context(volume)
    drawn: set[int] = set()
    corrections = PROJECT_ROOT / "data" / "corrections" / f"volume{volume}_contents.json"
    scratch = PROJECT_ROOT / "data" / "output" / "_qa_scratch.pdf"
    for page in sorted(p for p, c in category.items() if c == "table of contents"):
        if not drafts.get(page, "").strip():
            continue
        refusal = write_contents_page(scratch, thai[page], drafts[page], first_page=(page == first), pdf_page=page, corrections=corrections)
        if refusal is not None:
            report.note("contents page the contents writer refuses", page, str(refusal)[:90])
        else:
            drawn.add(page)
    scratch.unlink(missing_ok=True)
    return drawn


def check_terms(report: Report, drafts: dict[int, str], thai: dict[int, str]) -> None:
    for page, text in sorted(drafts.items()):
        for span in term_spans(text, thai[page], report.volume):
            report.repair(page, span)


def _letters(text: str) -> collections.Counter:
    text = re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", unicodedata.normalize("NFC", text))
    return collections.Counter(c.lower() for c in text if c.isalnum())


def check_fidelity(report: Report, volume: int, root: Path, drafts: dict[int, str], category: dict[int, str], thai: dict[int, str]) -> None:
    pdf = root / f"volume_{volume}.pdf"
    if not pdf.exists():
        return
    doc = pymupdf.open(pdf)
    for page, text in sorted(drafts.items()):
        if not text.strip() or page > len(doc) or category.get(page, "").startswith("index"):
            continue
        a, b = _letters(shorten_running_header(text, thai[page], VOLUMES[volume][2])), _letters(doc[page - 1].get_text())
        lost, extra = sum((a - b).values()), sum((b - a).values())
        if lost > 3 or extra > 3:
            report.note("text differs between the draft and the PDF", page, f"{lost} letters missing, {extra} extra")


def build_record(page: int, text: str, spans: list, thai: str) -> dict | None:
    """One reviewed correction for a page: the changed stretch of the draft with enough text to be unique."""
    spans = sorted(spans, key=lambda s: (s[0], s[1]))
    clean, last = [], -1
    for span in spans:
        if span[0] >= last:
            clean.append(span)
            last = span[1]
    start, end = clean[0][0], clean[-1][1]
    pad = 0
    while True:
        lo, hi = max(0, start - pad), min(len(text), end + pad)
        old = text[lo:hi]
        if text.count(old) == 1 or pad > 800:
            break
        pad += 20
    new, pos = "", lo
    for s, e, replacement, *_ in clean:
        new += text[pos:s] + replacement
        pos = e
    new += text[pos:hi]
    if new == old:
        return None
    key = clean[0][5]
    evidence = next((line.strip()[:140] for line in thai.splitlines() if key in line), "")
    return {
        "pdf_page": page,
        "old": old,
        "new": new,
        "defect": "; ".join(sorted({c[3] for c in clean}))[:170],
        "thai_evidence": evidence,
        "basis": "; ".join(sorted({c[4] for c in clean}))[:300] + ". Found by src/book_qa.py.",
    }


def run(volume: int, fix: bool = False, terms: bool = True) -> Report:
    root, thai, drafts = _load(volume)
    _extracted, category, _first = page_context(volume)
    report = Report(volume)
    check_markers(report, drafts, category)
    check_lists(report, drafts)
    check_headers(report, drafts, thai)
    check_trailing_number(report, drafts, thai)
    check_letters(report, drafts)
    check_responses(report, root, drafts)
    drawn = check_contents(report, volume, thai, drafts)
    check_leading_numbers(report, drafts, drawn, category)
    check_nipata_header(report, drafts, thai)
    check_small_type(report, volume, root, category)
    check_glued_words(report, drafts)
    check_list_gaps(report, drafts, thai)
    check_list_skips(report, drafts, category, thai)
    check_fidelity(report, volume, root, drafts, category, thai)
    if terms:
        check_terms(report, drafts, thai)
    if fix:
        _apply(report, root, thai, drafts)
    _write(report)
    return report


def _apply(report: Report, root: Path, thai: dict[int, str], drafts: dict[int, str]) -> None:
    path = PROJECT_ROOT / "data" / "corrections" / f"volume{report.volume}_drafts.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "note": f"Reviewed corrections to Volume {report.volume} drafts. Each old text occurs once on its page; the Thai evidence is the page's own text layer.",
        "corrections": [],
    }
    changed = []
    for page, spans in sorted(report.repairs.items()):
        record = build_record(page, drafts[page], spans, thai[page])
        if record is not None:
            data["corrections"].append(record)
            changed.append(page)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    apply_draft_corrections(report.volume, root, root.parent / f"volume{report.volume}_retry" / "before_redraw")
    pages = sorted(set(changed) | report.redraw_only)
    report.findings["redrawn"] = [(p, "") for p in pages]
    pending = redraw_pages(report.volume, pages, PROJECT_ROOT / "data" / "output" / "_qa_scratch")
    if pending:
        report.findings["waiting for the source PDF"] = [(p, "") for p in pending]


def _write(report: Report) -> None:
    lines = [f"# QA report: Volume {report.volume}\n\n"]
    lines.append(f"- certain repairs found: {sum(len(v) for v in report.repairs.values())} on {len(report.repairs)} pages\n")
    lines.append(f"- pages the renderer fixes by rule (header row): {len(report.redraw_only)}\n")
    for check, items in sorted(report.findings.items()):
        lines.append(f"- {check}: {len(items)}\n")
    for check, items in sorted(report.findings.items()):
        lines.append(f"\n## {check}\n\n")
        for page, detail in items[:60]:
            lines.append(f"- page {page} {detail}\n")
    out = PROJECT_ROOT / "data" / "review" / f"qa_volume{report.volume}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    fix = "--fix" in args
    volumes = [int(a) for a in args if a.isdigit()] or sorted(VOLUMES)
    for volume in volumes:
        report = run(volume, fix=fix)
        counts = {c: len(v) for c, v in sorted(report.findings.items())}
        print(f"volume {volume}: repairs {sum(len(v) for v in report.repairs.values())} on {len(report.repairs)} pages, header pages {len(report.redraw_only)}, findings {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

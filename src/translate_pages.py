"""Translate a range of extracted pages with Ollama.

The Thai text of each printed page is sent in full. The request, the English
text, the translation JSON, and the PDF are written only when the page is
complete and the PDF keeps every character. A repeated, cut-off, or incomplete
page is left out of those folders and named at the end of the batch.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

from buddhist_terminology import contextual_translation_rules, format_glossary_lines
from translation_pdf import write_translation_pdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
PARAGRAPH_RE = re.compile(r"\[([๐-๙]+)\]")
FOOTNOTE_RE = re.compile(r"^([๐-๙]+)\s+\S")

SYSTEM_PROMPT = """You translate one printed page of the Thai Mahachulalongkorn Tipitaka into English.

The Thai text under TRANSLATE THIS is the whole printed page. It is the only text you translate.
Translate every line, in the same order: the running header, every title, every paragraph, every numbered item, and every footnote.
Do not stop before the last line of TRANSLATE THIS.
Do not skip a line because it looks like a header, a page number, or a footnote.
Do not add sentences, explanations, summaries, or text from the next page.
If a sentence is split across printed pages, translate only the words on this page and stop.
Do not finish a sentence with words that belong on the next page.
Do not move a heading away from its place in the Thai.
Do not shorten a list or a repetition that the Thai writes out.
Do not omit a numbered item, a question, or one part of a repeated refusal.
Do not add an ellipsis. When the Thai prints ฯลฯ, write "and so on" once and do not add another ellipsis.
Use formal Buddhist scripture English.
Render Thai paragraph numbers as Arabic numerals. [๑] becomes [1], [๑๐] becomes [10], and so on.
Render numbered items and footnotes with Arabic numerals too.
""" + "\n".join(contextual_translation_rules()) + """
Always use these English words:
""" + format_glossary_lines() + """
Output English only."""


def paragraph_marks(thai: str) -> list[str]:
    marks: list[str] = []
    for raw in PARAGRAPH_RE.findall(thai):
        mark = f"[{int(raw.translate(THAI_DIGITS))}]"
        if mark not in marks:
            marks.append(mark)
    return marks


def footnote_numbers(thai: str) -> list[str]:
    """Footnote numbers printed under the page, not numbered sentences in the text."""
    lines = thai.splitlines()
    numbers: list[str] = []
    index = 0
    while index < len(lines):
        match = FOOTNOTE_RE.match(lines[index].strip())
        if not match:
            index += 1
            continue
        block = [lines[index].strip()]
        next_index = index + 1
        while next_index < len(lines):
            stripped = lines[next_index].strip()
            if not stripped or FOOTNOTE_RE.match(stripped) or stripped.startswith("["):
                break
            if re.match(r"^[๐-๙]+\.", stripped):
                break
            block.append(stripped)
            next_index += 1
        gloss = " ".join(block)
        if "ที." in gloss or "คำว่า" in gloss or "หมายถึง" in gloss:
            number = str(int(match.group(1).translate(THAI_DIGITS)))
            if number not in numbers:
                numbers.append(number)
        index = next_index
    return numbers


def missing_parts(thai: str, english: str) -> list[str]:
    missing = [mark for mark in paragraph_marks(thai) if mark not in english]
    for number in footnote_numbers(thai):
        if not re.search(rf"(?m)^[ \t]*{number}\b", english):
            missing.append(f"footnote {number}")
    return missing


def load_pages(path: Path) -> dict[int, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(page["page"]): page["text"] or "" for page in payload}


def build_request(page: int, thai: str, model: str) -> dict:
    marks = paragraph_marks(thai)
    notes = footnote_numbers(thai)
    inventory = []
    if marks:
        inventory.append("Paragraph numbers that must appear: " + ", ".join(marks))
    if notes:
        inventory.append("Footnote numbers that must appear: " + ", ".join(notes))
    checklist = "\n".join(inventory)
    user = f"TRANSLATE THIS\n{thai.strip()}\n"
    if checklist:
        user += f"\n{checklist}\n"
    return {
        "pdf_page": page,
        "thai_source": thai,
        "paragraph_marks": marks,
        "footnote_numbers": notes,
        "ollama_request": {
            "model": model,
            "stream": True,
            "think": False,
            "options": {
                "temperature": 0,
                "seed": page,
                "top_p": 1,
                "top_k": 1,
                "num_ctx": 8192,
                "num_predict": 4096,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        },
    }


def repeated_phrase(text: str) -> str | None:
    """A short phrase the model has already said several times at the end."""
    words = text.split()
    if len(words) < 24:
        return None
    phrase = " ".join(words[-4:])
    if len(phrase) < 15:
        return None
    if " ".join(words[-80:]).count(phrase) >= 4:
        return phrase
    return None


def trim_repeated_tail(text: str, phrase: str) -> str:
    second = text.find(phrase, text.find(phrase) + len(phrase))
    if second == -1:
        return text
    return text[:second].rstrip()


def translate_once(payload: dict) -> tuple[str, dict]:
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parts: list[str] = []
    final: dict = {}
    with urllib.request.urlopen(request, timeout=7200) as response:
        for raw in response:
            if not raw.strip():
                continue
            event = json.loads(raw.decode("utf-8"))
            piece = ((event.get("message") or {}).get("content")) or ""
            if piece:
                parts.append(piece)
                print(piece, end="", flush=True)
            if event.get("done"):
                final = event
                break
            phrase = repeated_phrase("".join(parts))
            if phrase:
                print("\npage stopped: the model was repeating itself", flush=True)
                final = {"done_reason": "repeat", "repeated_phrase": phrase}
                break
    print(flush=True)
    text = "".join(parts).strip()
    phrase = final.get("repeated_phrase")
    if phrase:
        text = trim_repeated_tail(text, phrase)
    return text, final


def output_paths(page: int) -> tuple[Path, Path, Path, Path]:
    root = OUTPUT_DIR
    return (
        root / "request_json_files" / f"page_{page:04d}.json",
        root / "translation_json_files" / f"page_{page:04d}.json",
        root / "translation_text_files" / f"page_{page:04d}.txt",
        root / "translation_pdf_files" / f"page_{page:04d}.pdf",
    )


def discard_translation(page: int) -> None:
    """Remove a page from the request folder and the three translation folders."""
    for path in output_paths(page):
        path.unlink(missing_ok=True)


def page_problems(thai: str, english: str, final: dict) -> list[str]:
    missing = missing_parts(thai, english)
    if final.get("done_reason") == "length":
        missing.append("cut off")
    if final.get("done_reason") == "repeat":
        missing.append("repeated")
    return missing


def save_page(page: int, record: dict, english: str, final: dict) -> str | None:
    """Write the four output files. Return an error if they were removed."""
    request_path, json_path, text_path, pdf_path = output_paths(page)
    for folder in (request_path.parent, json_path.parent, text_path.parent, pdf_path.parent):
        folder.mkdir(parents=True, exist_ok=True)
    # Thai digits in the English become 0–9 before anything is saved.
    text = english.strip().translate(THAI_DIGITS) + "\n"
    text_path.write_text(text, encoding="utf-8")
    options = record["ollama_request"]["options"]
    saved = {
        "model": record["ollama_request"]["model"],
        "pdf_page": page,
        "source": {"thai": record["thai_source"]},
        "paragraph_marks": record["paragraph_marks"],
        "footnote_numbers": record["footnote_numbers"],
        "missing_parts": [],
        "translation": english.strip(),
        "generation": {
            "temperature": options["temperature"],
            "seed": options["seed"],
            "num_ctx": options["num_ctx"],
            "num_predict": options["num_predict"],
            "done_reason": final.get("done_reason"),
            "prompt_eval_count": final.get("prompt_eval_count"),
            "eval_count": final.get("eval_count"),
        },
    }
    json_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        write_translation_pdf(pdf_path, text)
    except ValueError as error:
        discard_translation(page)
        return str(error)
    request_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"saved {request_path.name}, {json_path.name}, {text_path.name}, {pdf_path.name}",
        flush=True,
    )
    return None


def translate_page(page: int, thai: str, model: str) -> list[str]:
    record = build_request(page, thai, model)
    print(f"page {page}: sending the whole page to {model}", flush=True)
    english, final = translate_once(record["ollama_request"])
    missing = page_problems(thai, english, final)
    if missing and "repeated" not in missing:
        print(f"page {page}: missing {', '.join(missing)}; sending the page again", flush=True)
        reminder = record["ollama_request"]["messages"][0]["content"]
        reminder += (
            "\n\nThe previous answer left these out: "
            + ", ".join(missing)
            + ". Translate the whole page again and include them."
        )
        record["ollama_request"]["messages"][0]["content"] = reminder
        english, final = translate_once(record["ollama_request"])
        missing = page_problems(thai, english, final)
    if missing:
        discard_translation(page)
        print(f"page {page}: not saved ({', '.join(missing)})", flush=True)
        return missing
    error = save_page(page, record, english, final)
    if error:
        print(f"page {page}: not saved ({error})", flush=True)
        return [error]
    print(f"page {page}: complete", flush=True)
    return []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    if args.end < args.start:
        raise SystemExit("--end must be greater than or equal to --start")
    print("fixed writer: Thai digits will not stop the batch", flush=True)
    pages = load_pages(OUTPUT_DIR / "extracted_pages.json")
    incomplete: list[int] = []
    for page in range(args.start, args.end + 1):
        if page not in pages:
            print(f"page {page}: no extracted text, skipped", flush=True)
            incomplete.append(page)
            continue
        pdf_path = OUTPUT_DIR / "translation_pdf_files" / f"page_{page:04d}.pdf"
        text_path = OUTPUT_DIR / "translation_text_files" / f"page_{page:04d}.txt"
        if pdf_path.is_file() and text_path.is_file():
            print(f"page {page}: already saved, skipped", flush=True)
            continue
        try:
            missing = translate_page(page, pages[page], args.model)
        except Exception as error:
            print(f"page {page}: {error}; continuing with the next page", flush=True)
            incomplete.append(page)
            continue
        if missing:
            incomplete.append(page)
    print(f"batch finished, pages {args.start} through {args.end}", flush=True)
    if incomplete:
        print("these pages are missing: " + ", ".join(str(page) for page in incomplete), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

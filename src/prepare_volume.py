"""Prepare the local inputs for one volume before any model is called.

For Volume 11 (Dīgha Nikāya, Pāthikavagga, สุตตันต. ๓) this reads the PDF's
text layer, aligns each page with the local thai_mcu database, and
classifies each page, the same stages Volume 9 and Volume 10 went through.
No Bilara file for dn24 to dn34 is installed, so the Pāli mapping stages are
written as empty placeholders. A page then has no reference English, and the
prompt carries the Thai page and the approved glossary only.

Nothing is sent anywhere. The folder is new, and an existing file is never
overwritten.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from page_aligner import align_extracted_pages, write_alignment_report
from page_classifier import classify_extracted_pages, write_classification_report
from page_layout import PROJECT_ROOT
from pdf_extractor import create_extraction_report, extract_pdf
from volume10_candidate import CANONICAL_HIT_MINIMUM


VOLUME_11_PDF = PROJECT_ROOT / "data" / "input" / "11.พระสุตตันตปิฎก (สุตตันต. ๓).pdf"
VOLUME_11_ROOT = PROJECT_ROOT / "data" / "output" / "volume11"
VOLUME_11_HEADER = "Sutta Piṭaka Dīghanikāya Pāṭikavagga"
VOLUME_11_CANONICAL = 11

VOLUME_12_PDF = PROJECT_ROOT / "data" / "input" / "12.พระสุตตันตปิฎก (สุตตันต. ๔).pdf"
VOLUME_12_ROOT = PROJECT_ROOT / "data" / "output" / "volume12"
VOLUME_12_HEADER = "Sutta Piṭaka Majjhimanikāya Mūlapaṇṇāsaka"
VOLUME_12_CANONICAL = 12

VOLUME_13_PDF = PROJECT_ROOT / "data" / "input" / "13.พระสุตตันตปิฎก (สุตตันต. ๕).pdf"
VOLUME_13_ROOT = PROJECT_ROOT / "data" / "output" / "volume13"
VOLUME_13_HEADER = "Sutta Piṭaka Majjhimanikāya Majjhimapaṇṇāsaka"
VOLUME_13_CANONICAL = 13

VOLUME_14_PDF = PROJECT_ROOT / "data" / "input" / "14.พระสุตตันตปิฎก (สุตตันต. ๖).pdf"
VOLUME_14_ROOT = PROJECT_ROOT / "data" / "output" / "volume14"
VOLUME_14_HEADER = "Sutta Piṭaka Majjhimanikāya Uparipaṇṇāsaka"
VOLUME_14_CANONICAL = 14

VOLUME_15_PDF = PROJECT_ROOT / "data" / "input" / "15.พระสุตตันตปิฎก (สุตตันต. ๗).pdf"
VOLUME_15_ROOT = PROJECT_ROOT / "data" / "output" / "volume15"
VOLUME_15_HEADER = "Sutta Piṭaka Saṃyuttanikāya Sagāthavagga"
VOLUME_15_CANONICAL = 15

VOLUME_16_PDF = PROJECT_ROOT / "data" / "input" / "16.พระสุตตันตปิฎก (สุตตันต. ๘).pdf"
VOLUME_16_ROOT = PROJECT_ROOT / "data" / "output" / "volume16"
VOLUME_16_HEADER = "Sutta Piṭaka Saṃyuttanikāya Nidānavagga"
VOLUME_16_CANONICAL = 16

VOLUME_17_PDF = PROJECT_ROOT / "data" / "input" / "17.พระสุตตันตปิฎก (สุตตันต. ๙).pdf"
VOLUME_17_ROOT = PROJECT_ROOT / "data" / "output" / "volume17"
VOLUME_17_HEADER = "Sutta Piṭaka Saṃyuttanikāya Khandhavāravagga"
VOLUME_17_CANONICAL = 17

VOLUME_18_PDF = PROJECT_ROOT / "data" / "input" / "18.พระสุตตันตปิฎก (สุตตันต. ๑๐).pdf"
VOLUME_18_ROOT = PROJECT_ROOT / "data" / "output" / "volume18"
VOLUME_18_HEADER = "Sutta Piṭaka Saṃyuttanikāya Saḷāyatanavagga"
VOLUME_18_CANONICAL = 18

VOLUME_19_PDF = PROJECT_ROOT / "data" / "input" / "19.พระสุตตันตปิฎก (สุตตันต. ๑๑).pdf"
VOLUME_19_ROOT = PROJECT_ROOT / "data" / "output" / "volume19"
VOLUME_19_HEADER = "Sutta Piṭaka Saṃyuttanikāya Mahāvāravagga"
VOLUME_19_CANONICAL = 19

VOLUME_20_PDF = PROJECT_ROOT / "data" / "input" / "20.พระสุตตันตปิฎก (สุตตันต. ๑๒).pdf"
VOLUME_20_ROOT = PROJECT_ROOT / "data" / "output" / "volume20"
VOLUME_20_HEADER = "Sutta Piṭaka Aṅguttaranikāya Ekaka-Duka-Tikanipāta"
VOLUME_20_CANONICAL = 20

VOLUME_21_PDF = PROJECT_ROOT / "data" / "input" / "21.พระสุตตันตปิฎก (สุตตันต. ๑๓).pdf"
VOLUME_21_ROOT = PROJECT_ROOT / "data" / "output" / "volume21"
VOLUME_21_HEADER = "Sutta Piṭaka Aṅguttaranikāya Catukkanipāta"
VOLUME_21_CANONICAL = 21

VOLUME_22_PDF = PROJECT_ROOT / "data" / "input" / "22.พระสุตตันตปิฎก (สุตตันต. ๑๔).pdf"
VOLUME_22_ROOT = PROJECT_ROOT / "data" / "output" / "volume22"
VOLUME_22_HEADER = "Sutta Piṭaka Aṅguttaranikāya Pañcaka-Chakkanipāta"
VOLUME_22_CANONICAL = 22

VOLUME_23_PDF = PROJECT_ROOT / "data" / "input" / "23.พระสุตตันตปิฎก (สุตตันต. ๑๕).pdf"
VOLUME_23_ROOT = PROJECT_ROOT / "data" / "output" / "volume23"
VOLUME_23_HEADER = "Sutta Piṭaka Aṅguttaranikāya Sattaka-Aṭṭhaka-Navakanipāta"
VOLUME_23_CANONICAL = 23

VOLUME_24_PDF = PROJECT_ROOT / "data" / "input" / "24.พระสุตตันตปิฎก (สุตตันต. ๑๖).pdf"
VOLUME_24_ROOT = PROJECT_ROOT / "data" / "output" / "volume24"
VOLUME_24_HEADER = "Sutta Piṭaka Aṅguttaranikāya Dasaka-Ekādasakanipāta"
VOLUME_24_CANONICAL = 24

VOLUME_25_PDF = PROJECT_ROOT / "data" / "input" / "25.พระสุตตันตปิฎก (สุตตันต. ๑๗).pdf"
VOLUME_25_ROOT = PROJECT_ROOT / "data" / "output" / "volume25"
VOLUME_25_HEADER = "Sutta Piṭaka Khuddakanikāya Khuddakapāṭha-Dhammapada-Udāna-Itivuttaka-Suttanipāta"
VOLUME_25_CANONICAL = 25

VOLUME_26_PDF = PROJECT_ROOT / "data" / "input" / "26.พระสุตตันตปิฎก (สุตตันต. ๑๘).pdf"
VOLUME_26_ROOT = PROJECT_ROOT / "data" / "output" / "volume26"
VOLUME_26_HEADER = "Sutta Piṭaka Khuddakanikāya Vimānavatthu-Petavatthu-Theragāthā-Therīgāthā"
VOLUME_26_CANONICAL = 26

VOLUME_27_PDF = PROJECT_ROOT / "data" / "input" / "27.พระสุตตันตปิฎก (สุตตันต. ๑๙).pdf"
VOLUME_27_ROOT = PROJECT_ROOT / "data" / "output" / "volume27"
VOLUME_27_HEADER = "Sutta Piṭaka Khuddakanikāya Jātaka"
VOLUME_27_CANONICAL = 27

VOLUME_28_PDF = PROJECT_ROOT / "data" / "input" / "28.พระสุตตันตปิฎก (สุตตันต. ๒๐).pdf"
VOLUME_28_ROOT = PROJECT_ROOT / "data" / "output" / "volume28"
VOLUME_28_HEADER = "Sutta Piṭaka Khuddakanikāya Jātaka"
VOLUME_28_CANONICAL = 28

VOLUME_29_PDF = PROJECT_ROOT / "data" / "input" / "29.พระสุตตันตปิฎก (สุตตันต. ๒๑).pdf"
VOLUME_29_ROOT = PROJECT_ROOT / "data" / "output" / "volume29"
VOLUME_29_HEADER = "Sutta Piṭaka Khuddakanikāya Mahāniddesa"
VOLUME_29_CANONICAL = 29

VOLUME_30_PDF = PROJECT_ROOT / "data" / "input" / "30.พระสุตตันตปิฎก (สุตตันต. ๒๒).pdf"
VOLUME_30_ROOT = PROJECT_ROOT / "data" / "output" / "volume30"
VOLUME_30_HEADER = "Sutta Piṭaka Khuddakanikāya Cūḷaniddesa"
VOLUME_30_CANONICAL = 30

VOLUME_31_PDF = PROJECT_ROOT / "data" / "input" / "31.พระสุตตันตปิฎก (สุตตันต. ๒๓).pdf"
VOLUME_31_ROOT = PROJECT_ROOT / "data" / "output" / "volume31"
VOLUME_31_HEADER = "Sutta Piṭaka Khuddakanikāya Paṭisambhidāmagga"
VOLUME_31_CANONICAL = 31

VOLUME_32_PDF = PROJECT_ROOT / "data" / "input" / "32.พระสุตตันตปิฎก (สุตตันต. ๒๔).pdf"
VOLUME_32_ROOT = PROJECT_ROOT / "data" / "output" / "volume32"
VOLUME_32_HEADER = "Sutta Piṭaka Khuddakanikāya Apadāna Part 1"
VOLUME_32_CANONICAL = 32

VOLUME_33_PDF = PROJECT_ROOT / "data" / "input" / "33.พระสุตตันตปิฎก (สุตตันต. ๒๕).pdf"
VOLUME_33_ROOT = PROJECT_ROOT / "data" / "output" / "volume33"
VOLUME_33_HEADER = "Sutta Piṭaka Khuddakanikāya Apadāna Part 2, Buddhavaṃsa and Cariyāpiṭaka"
VOLUME_33_CANONICAL = 33

# Bilara files are installed only for dn1 to dn23, so these volumes have no reference English.
VOLUMES = {
    11: (VOLUME_11_PDF, VOLUME_11_ROOT, VOLUME_11_HEADER, VOLUME_11_CANONICAL),
    12: (VOLUME_12_PDF, VOLUME_12_ROOT, VOLUME_12_HEADER, VOLUME_12_CANONICAL),
    13: (VOLUME_13_PDF, VOLUME_13_ROOT, VOLUME_13_HEADER, VOLUME_13_CANONICAL),
    14: (VOLUME_14_PDF, VOLUME_14_ROOT, VOLUME_14_HEADER, VOLUME_14_CANONICAL),
    15: (VOLUME_15_PDF, VOLUME_15_ROOT, VOLUME_15_HEADER, VOLUME_15_CANONICAL),
    16: (VOLUME_16_PDF, VOLUME_16_ROOT, VOLUME_16_HEADER, VOLUME_16_CANONICAL),
    17: (VOLUME_17_PDF, VOLUME_17_ROOT, VOLUME_17_HEADER, VOLUME_17_CANONICAL),
    18: (VOLUME_18_PDF, VOLUME_18_ROOT, VOLUME_18_HEADER, VOLUME_18_CANONICAL),
    19: (VOLUME_19_PDF, VOLUME_19_ROOT, VOLUME_19_HEADER, VOLUME_19_CANONICAL),
    20: (VOLUME_20_PDF, VOLUME_20_ROOT, VOLUME_20_HEADER, VOLUME_20_CANONICAL),
    21: (VOLUME_21_PDF, VOLUME_21_ROOT, VOLUME_21_HEADER, VOLUME_21_CANONICAL),
    22: (VOLUME_22_PDF, VOLUME_22_ROOT, VOLUME_22_HEADER, VOLUME_22_CANONICAL),
    23: (VOLUME_23_PDF, VOLUME_23_ROOT, VOLUME_23_HEADER, VOLUME_23_CANONICAL),
    24: (VOLUME_24_PDF, VOLUME_24_ROOT, VOLUME_24_HEADER, VOLUME_24_CANONICAL),
    25: (VOLUME_25_PDF, VOLUME_25_ROOT, VOLUME_25_HEADER, VOLUME_25_CANONICAL),
    26: (VOLUME_26_PDF, VOLUME_26_ROOT, VOLUME_26_HEADER, VOLUME_26_CANONICAL),
    27: (VOLUME_27_PDF, VOLUME_27_ROOT, VOLUME_27_HEADER, VOLUME_27_CANONICAL),
    28: (VOLUME_28_PDF, VOLUME_28_ROOT, VOLUME_28_HEADER, VOLUME_28_CANONICAL),
    29: (VOLUME_29_PDF, VOLUME_29_ROOT, VOLUME_29_HEADER, VOLUME_29_CANONICAL),
    30: (VOLUME_30_PDF, VOLUME_30_ROOT, VOLUME_30_HEADER, VOLUME_30_CANONICAL),
    31: (VOLUME_31_PDF, VOLUME_31_ROOT, VOLUME_31_HEADER, VOLUME_31_CANONICAL),
    32: (VOLUME_32_PDF, VOLUME_32_ROOT, VOLUME_32_HEADER, VOLUME_32_CANONICAL),
    33: (VOLUME_33_PDF, VOLUME_33_ROOT, VOLUME_33_HEADER, VOLUME_33_CANONICAL),
}


def _refuse_existing(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")


def prepare_volume_11(root: Path = VOLUME_11_ROOT, pdf_path: Path = VOLUME_11_PDF) -> dict[str, Any]:
    return prepare_volume(11, root, pdf_path)


def prepare_volume(volume: int, root: Path | None = None, pdf_path: Path | None = None) -> dict[str, Any]:
    """Write the extracted pages, alignment, classification and placeholders."""
    default_pdf, default_root, _header, canonical = VOLUMES[volume]
    root = Path(default_root if root is None else root)
    pdf_path = default_pdf if pdf_path is None else pdf_path
    names = (
        "extracted_pages.json",
        "extraction_report.txt",
        "page_alignment.json",
        "page_alignment_report.txt",
        "page_classification.json",
        "page_classification_report.txt",
        "thai_pali_alignment.json",
        "bilara_mapping.json",
    )
    for name in names:
        _refuse_existing(root / name)
    root.mkdir(parents=True, exist_ok=True)

    pages = extract_pdf(pdf_path)
    (root / "extracted_pages.json").write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
    create_extraction_report(pages, root / "extraction_report.txt")

    alignments = align_extracted_pages(pages)
    write_alignment_report(alignments, root / "page_alignment_report.txt", root / "page_alignment.json")
    by_page = {int(item["pdf_page"]): item for item in alignments if item.get("pdf_page") is not None}

    results = classify_extracted_pages(
        pages,
        by_page,
        canonical_volume=canonical,
        use_scripture_run=True,
        canonical_hit_minimum=CANONICAL_HIT_MINIMUM,
    )
    write_classification_report(results, root / "page_classification_report.txt", root / "page_classification.json")

    (root / "thai_pali_alignment.json").write_text(
        json.dumps(
            {
                "results": [],
                "mapping_reliable": False,
                "note": f"No Pāli item mapping was built for Volume {volume}. A page has no Pāli reference.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "bilara_mapping.json").write_text(
        json.dumps(
            {
                "volume": volume,
                "identifier": f"sya-{volume}",
                "registered": False,
                "mapping_complete": False,
                "records": [],
                "note": "No Bilara file is installed for this volume, so no page has a reference translation.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    counts: dict[str, int] = {}
    for item in results:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    return {"pages": len(pages), "counts": counts}


def main(argv: list[str] | None = None) -> int:
    volume = int((argv if argv is not None else sys.argv[1:] or ["11"])[0])
    summary = prepare_volume(volume)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

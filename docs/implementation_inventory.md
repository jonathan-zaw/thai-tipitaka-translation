# Implementation inventory

This inventory describes the code in this repository at the time it was written. A structural pass is not semantic approval.

## What is on disk

One of the 25 intended PDFs is present: `data/input/9.พระสุตตันตปิฎก (สุตตันต. ๑).pdf`. It has 406 pages and an embedded text layer. The repository has no filename catalogue for the other 24 books. OCR is not used for this PDF.

`data/output/page_classification.json` already classifies those 406 pages from extracted text, not from a page-number rule:

| Category | Pages | PDF spans |
|---|---:|---|
| Front matter / preface / editorial material | 57 | 1, 3–58 |
| Blank page | 6 | 2, 74, 322, 390, 405–406 |
| Index / reference material | 73 | 59–64, 323–389 |
| Table of contents | 9 | 65–73 |
| Canonical scripture | 247 | 75–321 |
| Other / unknown | 14 | 391–404 |

The classifier's "index / reference" category includes abbreviation lists. Relationship detection separates abbreviations, subject indexes, and committee lists. Pages 391–404 are committee lists under the classifier category "other / unknown".

## Page types

| Page type | Detection | Review package | Prompt and structural review | Execution |
|---|---|---|---|---|
| Canonical scripture | `page_classifier.py`, then `page_strategy.py` returns a `TranslationPackage` | `translation_package.py` | `translation_prompt.py`, `lean_prompt.py`, `translation_validator.py` | `translate_pages.py` and the page 77 / Flash-Lite experiments. Not changed by the non-scripture work. |
| Table of contents | Confirmed `contents` relationships | `contents_package.py` | `contents_prompt.py`, `contents_gemini_experiment.py` | Experiment runner only. It calls Gemini only when `send` is true. |
| Unconfirmed contents | Classifier says contents, relationships do not confirm it | `nonscripture_package.py` kind `contents_unconfirmed` | `nonscripture_prompt.py`, `nonscripture_review.py` | Lines stay unresolved. No pairs are guessed. |
| Abbreviations | Confirmed `abbreviations` relationships | `nonscripture_package.py` | Same prompt and review modules | Identifier token and description Thai stay exact. |
| Subject index | Confirmed `index` relationships | `nonscripture_package.py` | Same | Locators stay exact. A title numeral is not a locator. |
| Committee / contributor list | Confirmed `committee` relationships | `nonscripture_package.py` | Same | Name plus degree/role attributes. Attributes stay exact. |
| Front matter, preface, introduction, editorial prose | `front_matter` strategy. Relationships are withheld. | Unresolved prose package | Same | Source order is kept. No destination is invented. |
| Blank page | `blank` strategy | Empty package when the page has no lines | Same | An invented line fails review. |
| Unrecognized layout | No confirmed pattern and no front-matter or blank category | Unresolved package, kind `unrecognized` | Same | Reported for a person. Relationships are not adopted. |

Real Volume 9 samples exercised through the new package builder: PDF pages 2 (blank), 5 (front matter), 59 (abbreviations), 323 (index), and 391 (committee). Contents pages 65 and 67 remain on the existing contents package. Those tests check structure and source preservation. They do not approve English meaning.

## What is integrated, and what is an experiment

- Canonical mapping (`bilara_mapper.py`, `bilara_volumes.py`, `volume9_dataset.py`, `volume9_translation_inputs.py`) reads local Bilara JSON and Pāli databases. Volume 9, documents dn1–dn13, is the only registered volume. English in that package is copied by segment id from Bilara `en/sujato`. An empty string means that segment has no English. This is not an LLM translation.
- `translate_pages.py` is the printed-page production translator. It has its own prompt and writes the four `data/output/translation_*` folders. The non-scripture batch does not call it.
- Contents Gemini code is an experiment. Saved replies under `data/output/experiments/contents_gemini_flash_lite/` and the re-evaluation in `data/output/experiments/contents_current_validator_audit/` are historical outputs.
- `reference_lookup.py` answers exact glossary-word and exact segment-id questions. It does not embed text, and a similar passage is not a match.
- There is no vector database in the repository. Semantic retrieval is not implemented.

## Reference data already present

- Bilara root, English, and reference JSON under `data/bilara/` for the Volume 9 Dīgha set.
- `D-tipitaka` Thai MCU database and `data/pali_siam.db`, when those local files are installed.
- The small contents glossary in `src/contents_glossary.py`. `มูลเหตุที่` is "ground" (Sujato, DN 1, dn1:1.31.12) and `ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ` is "the doctrine of inaction" (Sujato, DN 2, dn2:18.1). A glossary word does not certify a whole line.

## Outputs

| Path | Producer | Safety |
|---|---|---|
| `data/output/extracted_pages.json` | `src/pdf_extractor.py` default script | Running that script overwrites this file. Do not run it to refresh the protected extract. |
| `data/output/page_classification.json` | `page_classifier.py` | Existing Volume 9 classification. |
| `data/output/translation_*` and `data/output/gemini_tests/` | Sutta translation experiments | Protected. |
| `data/output/experiments/contents_gemini_flash_lite/` | Earlier contents model runs | Protected historical replies. |
| `data/output/experiments/contents_current_validator_audit/` | Re-evaluation of those replies | Protected snapshot. |
| Caller-supplied batch directory | `collection_batch.py prepare` | Refuses protected paths. Skips a page directory that already has files. |

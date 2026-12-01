# Thai Tipitaka Translation

A Python pipeline that turns the Thai-script volumes of the Pali Tipitaka (Mahachulalongkornrajavidyalaya edition, in the *Sutta* and *Khuddaka Nikāya* volumes) into English books that keep the layout of the printed Thai pages.

The pipeline reads each volume's PDF text layer, matches every page to a Thai/Pāli database, classifies the page, builds a translation request, checks the reply, and draws an English PDF page that follows the original page structure: running headers, verse and paragraph numbers, tables, contents pages, charts and footnotes.

> **Status.** The pipeline was run across Volumes 9 to 33 of the Thai edition; this repository holds the code, not the generated books. Machine output is a working translation, not a scholarly edition. The workflow records `human_approval: absent` and `certifies_semantic_accuracy: false` for machine output, and it never marks a page as accepted on structural checks alone. See [docs/translation_workflow.md](docs/translation_workflow.md).

## What is in the repository

| Path | What it holds |
|---|---|
| `src/` | The pipeline: extraction, page alignment and classification, prompt and package builders, validators, PDF writers and per-volume redraw. |
| `tests/` | About 740 `unittest` tests covering layout geometry, page classification, prompts, validation, rendering and the live-run safety gates. |
| `docs/` | Workflow notes and an implementation inventory. |
| `data/bilara/` | Pāli root text and English reference segments from SuttaCentral's Bilara data, used for Volume 9. |
| `data/corrections/` | Hand-checked per-volume fixes (drafts, table cells, contents pages) that the redraw step applies. |
| `data/glossary_core.json` | Approved terminology. |
| `data/output/` | Empty in the repository. The pipeline writes extraction records, prompts, drafts, per-page PDFs and merged volume PDFs here. |

## Pipeline

1. **Extract** the PDF text layer page by page (`pdf_extractor.py`, `prepare_volume.py`).
2. **Align** each page with the local Thai database and the Pāli text (`page_aligner.py`, `thai_pali_aligner.py`, `bilara_mapper.py`).
3. **Classify** the page as scripture, contents, abbreviations, index, committee list, front matter or blank, and pick a strategy (`page_classifier.py`, `page_strategy.py`).
4. **Package and prompt**: build a request with the page, its glossary terms and its neighbours (`translation_package.py`, `translation_prompt.py`).
5. **Translate** through a gateway that stays off until a command sets live mode and passes `--authorize-live` for explicit pages (`pipeline_live.py`, `pipeline_gemini.py`). A local Ollama path exists too (`translate_pages.py`).
6. **Validate** structure, numbers, characters and terminology (`translation_validator.py`, `pipeline_checks.py`).
7. **Redraw** every page from its stored draft and merge the volume PDF (`redraw_volume.py`, `translation_pdf.py`, `page_layout.py`).

## Setup

Developed and tested on Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # only needed for a live Gemini run
```

PDF drawing needs a Unicode font. `src/translation_pdf.py` looks for Times New Roman or Arial Unicode on macOS, and Liberation, DejaVu or FreeSerif on Linux.

## Tests

```bash
python -m unittest discover -s tests
```

Generated output and the source volumes are not in this repository, so a large share of the suite (the tests that read `data/input/*.pdf` or pages under `data/output/`) errors on a fresh clone with a missing-file error. The rest of the suite runs without them.

## Data

The repository does not redistribute the source corpora:

- `D-tipitaka/`: the D-Tipitaka database (Thai and Pāli Tipitaka). Its README disclaims copyright and permits reuse.
- `data/input/`: the source volume PDFs, which you supply.
- `data/pali_siam.db`: the Pāli database used for alignment.

These and everything under `data/output/` are listed in `.gitignore`. Check each upstream project's terms before reusing them. English reference text in `data/bilara/` comes from SuttaCentral's Bilara data; see SuttaCentral for its licences.

## Live model calls

Nothing in this repository calls a model on its own. A live run needs live mode, an explicit authorisation flag and an explicit page selection; a page range, a whole-book request or an empty selection is refused. An API key in `.env` is not authorisation.

## Licence

The code is released under the [MIT licence](LICENSE). The data in `data/bilara/` and the source corpora keep their own upstream licences.

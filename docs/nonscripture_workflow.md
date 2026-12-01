# Non-scripture workflow

Verified behavior is what the tests and modules below do. A structural pass does not mean the English is semantically correct. `certifies_semantic_accuracy` stays false. Status stays `review_required`. Human approval is absent until a person records it outside this validator.

Commands assume the repository root and the existing `.venv`. Nothing here installs packages or calls a model.

## Tests

```bash
cd tests && PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m unittest discover -s . -t .
```

`tests/` has no `__init__.py`. Discovery from the repository root fails with `Start directory is not importable`. Run discovery from `tests/`, as above.

## What the batch will and will not do

`src/collection_batch.py` inventories local PDFs, summarizes the stored Volume 9 classification, and prepares named pages. It does not call Gemini or Ollama. It does not run `src/pdf_extractor.py`. It does not enter the canonical sutta prompt or `translate_pages.py`.

Protected paths are refused as output directories, including:

- `data/output/request_json_files/page_0077.json`
- `data/output/translation_json_files/page_0077.json`
- `data/output/translation_text_files/page_0077.txt`
- `data/output/translation_pdf_files/page_0077.pdf`
- `data/output/extracted_pages.json`
- `data/output/gemini_tests/`
- `data/output/experiments/contents_gemini_flash_lite/`
- `data/output/experiments/contents_current_validator_audit/`
- `data/output/` itself, because that directory contains those artifacts

Choose a new directory for every batch. If `page_NNNN/` already contains a file, that page is skipped. `batch_report.json` in the batch directory is rewritten from the current page state. Page files are not rewritten.

## Commands

Inventory the PDFs that are actually in `data/input`. This only reads:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m collection_batch inventory data/input
```

Summarize the stored classification without writing a file:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m collection_batch plan data/output/page_classification.json
```

Prepare named pages into a new directory. Page 2 is a blank page. Page 75 is canonical and is recorded with `canonical_not_modified`. No sutta translation is produced:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m collection_batch prepare \
  --output data/output/nonscripture_runs/run1 \
  --pages 2,5,59,65,323,391
```

Run the same command again to resume. Existing page directories are skipped.

Do not point `--output` at an existing experiment directory. Do not omit `--pages`. There is no command that processes all 25 books, because 24 of the PDFs are not in the repository and a full translation would need a model call.

Validate one prepared package against an existing reply. This does not call a model and does not change the reply. A contents package also gets `review.pdf` from the existing contents renderer. Any other package gets `evaluation_report.json` only. Both stay `review_required`, with `certifies_semantic_accuracy` false. A missing reply is `input_rejected` and is not approved. The command exits 1 in that case. A reply that fails the structural check still exits 0; the report records the failure.

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m collection_batch validate \
  --package data/output/nonscripture_runs/run1/page_0065/package.json \
  --reply path/to/saved_reply.txt \
  --output data/output/nonscripture_runs/page_0065_validation
```

`--output` must be a new directory. The command refuses `data/output/` and the protected experiment directories, and it refuses to overwrite an existing `evaluation_report.json`.

## Page handling

`select_page_strategy` chooses the path.

- Confirmed contents uses `build_contents_package` and `build_contents_prompt`. The contents schema is unchanged.
- Confirmed index, abbreviation, and committee pages use `build_nonscripture_package`. Locators, abbreviation tokens, description Thai, and committee attributes are copied exactly.
- Front matter, blank pages, unconfirmed contents, and unrecognized layouts keep every source line unresolved, in source order. The package does not invent a relationship.
- English prose may use Western digits and ordinals such as `first` or `fourth`. Identifier fields may not.
- `[๖๓]` as an unresolved folio may be `[63]` in English. Adding `destination page number:` on a page that has no destination key is a field-mixing error.

`evaluate_nonscripture_response` reports five separate judgments:

| Field | Meaning |
|---|---|
| `structural_validity` | Source order, identifiers, and the requested fields |
| `translation_completeness` | Missing English or a Thai digit run with no Western digit, number word, or ordinal |
| `terminology_consistency` | Reserved. The current check records `no_warning`. |
| `semantic_accuracy` | Always `uncertified` |
| `human_approval` | Always `absent` |

`programmatic_checks_passed` can be true only when structure and completeness pass. That flag is still not semantic approval.

## Review phrases

`มูลเหตุที่` is "ground" and `ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ` is "the doctrine of inaction". Both renderings are copied from the local Sujato English (DN 1, dn1:1.31.12; DN 2, dn2:18.1). The glossary supplies those words. It does not certify the rest of the line. Saved wording such as "Root Cause" or "The doctrine that action produces no result" is not the glossary English. A phrase that is still absent from the glossary is listed in `human_review_phrases` when it is one of `REVIEW_PHRASES`. That tuple is empty until another phrase needs a citation.

`reference_lookup.explain_terms` reports glossary hits and these phrases. `lookup_segment` returns English only for an exact segment id supplied by the caller. A missing id returns `found: false`. `semantic_similarity_used` is false. No embedding store is queried.

## RAG

Not implemented beyond exact lookup. The repository has no vector database. Do not delete or rebuild a collection; there is none to rebuild. Semantic similarity is not treated as a translation authority.

Bilara English for Volume 9 canonical segments, where a segment id exists, remains available through `volume9_translation_inputs.py`. That copy is the existing Sujato English for that segment id. It does not cover contents headings or editorial prose.

Trusted material still needed before semantic retrieval would be justified:

- A decision about whether any vector index should be built, and from which approved segments. That work needs explicit authorization before any embedding call.

## Known limits

- Only Volume 9 is on disk. Its classification spans are not a template for other books.
- The other 24 PDFs cannot be inventoried until their files, or a filename list, are added.
- Front matter is preserved line by line. It is not split into preface, introduction, and editorial summary as separate schemas, because the layout relationships for those prose pages are not confirmed.
- Abbreviation lists and subject indexes share the classifier category "index / reference material" and are separated only when the relationship pattern confirms them.
- Re-running `python src/pdf_extractor.py` overwrites `data/output/extracted_pages.json`. Use the batch commands above instead.

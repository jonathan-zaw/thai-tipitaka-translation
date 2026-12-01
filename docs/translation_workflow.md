# Translation workflow

The dry-run is local. It does not call Gemini, Ollama, Typhoon, or any
other network model. A passing dry-run does not show that a Thai sentence
was translated correctly.

The live Gemini client is installed behind the same gateway. It stays
off unless a command sets live mode and `--authorize-live`. An API key
by itself does not start a request. This repository has not yet run an
authorized live page, so the client is unverified against real Thai text.

The existing non-scripture packages stay `review_required`, with human
approval absent. Scripture pages still copy English from the caller-supplied
database. This workflow does not write that database and does not approve
those copies.

## Acceptance

The default policy is `human_required`. A page that clears the mechanical
checks and the review stage becomes `ai_reviewed`. It is not `accepted`.

`accepted` is available only when the run sets the automated policy and
`automated_acceptance_authorized=True`. The audit then records
`acceptance_basis=automated_policy`, `certifies_scholarly_accuracy=false`,
and `human_approval=not_a_human_approval`. That status is an audit of the
gates below. It is not scholarly verification.

The gates are:

- The review stage completed. Structural validation alone cannot accept.
- Deterministic checks reported no failure. Those checks do not establish meaning.
- The reviewer was not uncertain.
- No severe or moderate finding remains. A minor finding does not block.
- No unresolved terminology remains.
- Correction did not stop on a repeated problem, a new problem, or the retry limit.
- Model-reported confidence is ignored.

An uncertain review, a repeated failure, or a correction that adds a new
blocking issue stops at `needs_review`. The retry limit defaults to 2.
The original raw response is kept on revision 0.

## What is trusted

Exact and whitespace matches use the existing extra-page shelf. A
one-character difference is a reminder, not an approved match. Drafts,
rejections, and unresolved rows are not retrieved.

The Volume 9 contents glossary is copied. `มูลเหตุที่` and
`ลัทธิที่ถือว่าทำแล้วไม่เป็นอันทำ` keep the citations already written in
`contents_glossary.py`. The other rows stay on the legacy shelf and are
flagged for investigation because that file does not record a segment
citation or an acceptance timestamp. No timestamp is invented. Flagged
rows are not authoritative for this workflow.

Accepted examples are stored separately. A whole page is refused. A
generated draft cannot be added.

There is no vector database. The shelf's existing character comparison
is only the reminder mechanism.

## What automated review can establish

Automated review can record completeness, faithfulness, terminology,
structure, and English-quality findings when the response includes a
source excerpt, an English excerpt, and an explanation. It can also
record that the evidence was missing or that the response was uncertain.

It cannot establish that the English says what the Thai says. Model
confidence is stored and ignored. The same model id on the translation
and the review is not an independent review, even when the prompts
differ. Two different model ids still do not make the review a human
reading. Deterministic checks do not decide negation, doctrine, or names.

`needs_review`, `ai_reviewed`, and `rejected` all require a person
before anyone treats the page as approved. `accepted` is not produced
by a live run. The live runner forces `human_required` and
`automated_acceptance_authorized=false`.

## Install

Use the repository virtual environment. The Gemini call uses the
standard-library `urllib` client and the documented `generateContent`
REST method. There is no Gemini SDK in `requirements.txt`, and this
workflow does not add one.

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## Configuration

Set these in the environment or in the repository `.env` file. Do not
put a key in a command line, a prompt, a log, or an audit.

| Name | Role |
| --- | --- |
| `GEMINI_API_KEY` | Read only when an authorized live call is about to be sent. |
| `GEMINI_TRANSLATOR_MODEL` | Optional. Default `gemini-3.5-flash-lite`. |
| `GEMINI_REVIEWER_MODEL` | Optional. Defaults to the translator model. |

`--translator-model` and `--reviewer-model` override the environment.
A failed call is not retried on a different model. Retries apply to
timeouts, HTTP 408/429, and HTTP 500/502/503/504. Authentication
failures and malformed responses are not retried. The client makes at
most two retries (three attempts) and then stops.

Translation, review, and correction each have their own prompt version:
`extra-page-v1`, `review-v1`, and `correction-v1`. The audit records
the model id and prompt version that were actually used.

## Dry-run

From the repository root:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m translation_workflow dry-run \
  --output data/output/pipeline_dry_run/gemini_gateway_check
```

Use a new directory when `clean-1.json`, `uncertain-1.json`,
`persistent-1.json`, or `summary.json` already exist. The writer
refuses to overwrite an audit. It also refuses `data/output` itself,
`data/output/english`, `data/output/v9_english`, and the protected
experiment paths.

The clean fixture ends `ai_reviewed` after one targeted correction. The
uncertain fixture and the persistent fixture end `needs_review`. The
summary field `proves_translation_accuracy` is false.

## One authorized live page

Plan first. Planning does not construct a client and does not send a
request. Replace `77` with the one PDF page you intend to test.

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m translation_workflow live-plan \
  --pages 77 \
  --extracted data/output/extracted_pages.json \
  --classification data/output/page_classification.json \
  --output data/output/pipeline_live \
  --max-pages 1 \
  --max-calls 6
```

The plan prints the page, both model ids, whether those ids are the
same, the worst-case call count, and any audit that already exists.
For one extra page and the default two corrections, the worst case is
6 calls: one translation, one review, and two correction rounds that
each review again. A canonical scripture page estimates 0 calls. The
live runner does not send scripture to a model and does not replace
the database English.

Run that page only after the plan shows the page you chose:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m translation_workflow live-run \
  --pages 77 \
  --extracted data/output/extracted_pages.json \
  --classification data/output/page_classification.json \
  --output data/output/pipeline_live \
  --max-pages 1 \
  --max-calls 6 \
  --authorize-live
```

Without `--authorize-live` the command exits before any request. An
empty `--pages` value, `all`, `book`, `volume`, or a range such as
`1-406` is rejected. Selecting every page in the catalog is rejected.
`--max-pages` defaults to 1. If the estimated calls exceed
`--max-calls`, nothing is sent.

The result stays unapproved. The trusted shelf is not modified. No PDF
is regenerated. Original response files under `data/output/v9_english`
and `data/output/english` are not written by this command.

## Call budget

Each gateway completion counts as one call. HTTP retries inside that
completion share the same budget unit and the same model id. The next
completion is refused when `calls_used` reaches `--max-calls`, and that
refusal is appended to the audit `call_log` with outcome
`budget_exhausted`. The plan refuses earlier when the worst-case
estimate is already over the budget.

## Audits and failed runs

Audits for a live test go to `data/output/pipeline_live/PAGE.json`.
Open the file and read `status`, `call_log`, `raw_responses`,
`revisions`, `review_history`, and `stopped_reason`. `call_log` records
the purpose, model id, outcome, error kind, and attempt count. It does
not record the API key.

A second live run for the same page does not call the model again when
that file exists. `--force` writes `PAGE_rerun_1.json` and leaves the
original file in place. Use `--force` only when you have decided that
another paid call is worth making. To recover a failed run, read the
audit first. A transport failure has route `transport_failure`, empty
revisions, and status `needs_review`. A review or correction failure
keeps the raw translation that was already received.

## Tests

```bash
cd tests && PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m unittest discover -s . -t .
```

`tests/` has no `__init__.py`. Discovery has to start from that directory.
The gateway tests are `tests/test_pipeline_gemini.py`. They use fake
HTTP responses and do not open a socket.

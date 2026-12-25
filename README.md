# BookMiner

Turn scanned book pages, PDFs, EPUBs, DOCX files and plain text into a clean,
machine-readable dataset: Markdown, per-page files, JSONL records and a
`manifest.json` with provenance and cost estimates.

BookMiner is built for people and agents who need reliable text from imperfect
sources: phone photos of old books, library scans, mixed folders of documents,
or a PDF with a partial text layer. Recognition runs either on a local
vision-language model (Qwen VL through any OpenAI-compatible endpoint) or on a
remote vision API (Gemini, OpenAI-compatible providers, DashScope, OpenRouter,
xAI). You choose the engine; the output format stays the same.

## Intended use and scope

BookMiner is intended for **personal digitization and accessibility** of books
and documents that you own or that are lawfully public/openly licensed:
public-domain works, open-access papers, official public documents, and your
own notes. It is not a tool for bypassing DRM, paywalls, access controls or
CAPTCHAs, and it should not be used to redistribute copyrighted material
without permission. You are responsible for complying with copyright and
database laws in your jurisdiction.

The demo set in `examples/demo/` is **100% synthetic**, created by
`examples/make_demo.py`, and released under CC0-1.0. It contains no scanned
book pages, no third-party text, and no private or personal material.

```
photos / PDF / EPUB / DOCX / TXT / MD / HTML
                    │
                    ▼
        ┌───────────────────────┐
        │  input normalisation  │  text sources need no OCR
        └───────────┬───────────┘
                    ▼
        ┌───────────────────────┐
        │  OCR engine (pluggable)│  Gemini · local Qwen VL · OpenAI-compatible
        └───────────┬───────────┘
                    ▼
        ┌───────────────────────┐
        │  cleanup + QC flags   │  clean · partial · short · garbage
        └───────────┬───────────┘
                    ▼
   output/BOOK_ID.md          human-readable book
   output/BOOK_ID/            dataset.jsonl · pages/ · manifest.json · quality.json
```

## Why

- **One command per book.** A mixed folder, a single PDF or a stack of photos
  all produce the same output layout.
- **No silent data loss.** Every page gets a quality flag. Pages dropped by the
  cleanup policy are listed in `quality.json` and counted in `manifest.json`.
- **Resumable.** A checkpoint is written after every page, so an interrupted
  run continues where it stopped.
- **Auditable.** Each JSONL record carries the source file, page number, engine,
  model, token usage, timestamps and cleanup verdict.
- **Works offline for text.** PDFs with a text layer, EPUB, DOCX, TXT, MD and
  HTML are parsed locally and do not call an API.
- **Local or remote.** Use a local Qwen VL server for privacy and zero API cost,
  or a hosted vision model for speed.

## Typical use cases

BookMiner is a general document-to-dataset pipeline. These are representative
use cases, not hosted services or benchmark claims.

### Technical books and reference handbooks

- Photographs or scans with uneven lighting, page curvature, and two-page
  spreads (`--mode spread`).
- Cyrillic and multilingual text. The OCR prompt asks the model to preserve
  technical terms, formulas, and diagram descriptions where the vision model
  can read them.
- `--detect-pages --reorder` uses printed page numbers visible in the image;
  accuracy depends on the model and on clearly visible folios. It is not a
  separate local OCR pass.
- Checkpoints are saved atomically after every processed page, so an
  interrupted run continues with `--resume`. Long technical books can contain
  hundreds of pages; run time and quality depend on the chosen engine.

### Legal, regulatory and mixed document bundles

- One file or folder can mix scanned PDFs, searchable PDFs, DOCX, EPUB, HTML,
  Markdown, and plain text in natural filename order.
- Pages with a PDF text layer of at least 40 characters
  (`TEXT_LAYER_MIN_CHARS`) are extracted locally at zero API cost. Only pages
  without enough text are rendered and routed to OCR; the decision is per page.
- Each exported page is a record in `dataset.jsonl` validated against
  `dataset.schema.json`. Provenance fields are `book_id`, `page_no` (1-based
  file/page order), `source`, `source_path`, `source_filename`, `engine`,
  `model`, `markdown`, `quality`, `timestamps`, and `tokens_used`. There is no
  separate `source_page_no` field; when `--detect-pages` is enabled, the
  detected printed page number appears in the Markdown page marker only.
- Dropped pages are not deleted silently: every page verdict and reason is
  listed in `quality.json` and counted in `manifest.json`.
- Markdown headings, lists, and tables are preserved. PDF text extraction
  still flattens complex multi-column layouts and tables; review samples before
  relying on it for a legal or compliance workflow.

## Quick start

The demo set contains only synthetic, CC0 material (see
[`examples/README.md`](examples/README.md)). The quick start uses the `mock`
engine, so it needs no API key and no GPU.

### Docker

```bash
git clone https://github.com/e1-gen/bookminer.git
cd bookminer
docker compose build
docker compose run --rm bookminer run demo --engine mock --input examples/demo
```

Expected result: `output/demo.md`, `output/demo/dataset.jsonl` (6 pages) and
`output/demo/manifest.json`.

### pip

Requires Python 3.10 or newer.

```bash
git clone https://github.com/e1-gen/bookminer.git
cd bookminer
python -m venv .venv && source .venv/bin/activate
pip install .
bookminer run demo --engine mock --input examples/demo
```

To run the same command against a real OCR provider, put a key in `.env` or use
`--api-key`, then choose an engine:

```bash
cp .env.example .env          # add GEMINI_API_KEY=...
bookminer run demo --engine gemini --input examples/demo
```

For a local Qwen VL endpoint, see [Local Qwen VL](#local-qwen-vl).

## Installation

### Docker (recommended for non-Python users)

1. Install Docker Engine or Docker Desktop.
2. Clone the repository and build:

```bash
git clone https://github.com/e1-gen/bookminer.git
cd bookminer
cp .env.example .env
docker compose build
```

3. Put input into `input/` or point `--input` at a file/folder. Output appears
   in `output/`, logs in `logs/`, checkpoints in `checkpoints/` (host paths are
   mounted into the container).

The compose file defines two service names, `bookminer` and `scanner`; they are
the same image, so older `docker compose run --rm scanner ...` commands keep
working.

### pip (from source)

```bash
python -m venv .venv
source .venv/bin/activate
pip install .                 # runtime only
pip install -e '.[test]'      # development: editable install + pytest/jsonschema
```

The package also installs the `bookminer` console script. This repository does
not currently publish a PyPI package; install from a checkout or build a wheel
with `python -m build`.

### Requirements

- Python 3.10+ (Docker image uses 3.11)
- No GPU when using a remote API; a local Qwen VL server needs a GPU
- Network access only for remote OCR engines and translation

## Input formats

One run processes one document. A file is one document; a folder is one
document assembled from all supported files in natural filename order. Use
`--input PATH` to point at either.

| Format | How it is processed | OCR? | Notes |
|---|---|---|---|
| `.jpg` `.jpeg` `.png` `.webp` `.heic` | one photo = one page | **yes** | needs an OCR engine/key; HEIC via `pillow-heif` |
| `.pdf` | text layer used when present; scan pages rendered to JPEG | only for pages without text | encrypted PDFs unsupported; layout/columns/tables are not reconstructed |
| `.epub` | spine → XHTML chapters → Markdown, one chapter = one page | no | images, CSS and the nav document are skipped |
| `.docx` | paragraphs, headings, lists, tables → Markdown | no | images, headers/footers, footnotes, comments and text boxes are not extracted |
| `.txt` | text as-is, one file = one page | no | UTF-8 (with/without BOM), cp1251, latin-1 |
| `.md` | Markdown as-is, one file = one page | no | — |
| `.html` `.htm` | HTML → Markdown | no | `script`/`style` stripped; external resources are not fetched |

Text sources and PDFs with a text layer never call an OCR engine and do not
need an API key. The key is required only for photos, scanned PDF pages and
translation.

A PDF page is considered "text" when it has at least 40 characters in its text
layer (`TEXT_LAYER_MIN_CHARS` in `bookminer/config.py`). In a mixed PDF each
page is decided separately. Rendered scan pages are cached in
`checkpoints/BOOK_ID_pages/` and reused on resume.

## Usage

```bash
bookminer run BOOK_ID [options]        # convert + export dataset
bookminer translate BOOK_ID            # Russian → English translation of output/BOOK_ID.md
bookminer pdf BOOK_ID                  # PDF from output/BOOK_ID.md
bookminer regenerate BOOK_ID           # rebuild markdown + dataset from checkpoint
```

`BOOK_ID` is a plain name (no path separators). If omitted, it defaults to
`book_YYYYMMDD`.

### Common commands

```bash
# mixed folder → markdown + dataset
bookminer run my_book --input input/my_book

# a single book file
bookminer run my_book --input ~/Downloads/book.pdf

# OCR + PDF
bookminer run my_book --export-pdf

# OCR + translation + both PDFs
bookminer run my_book --translate --export-pdf

# translate an existing book
bookminer translate my_book --export-pdf

# rebuild output from the checkpoint without OCR
bookminer run my_book --dataset-only

# PDF + dataset from existing checkpoint (PDF-only if only markdown exists)
bookminer run my_book --pdf-only

# continue after an interruption (default)
bookminer run my_book

# ignore the checkpoint and start over
bookminer run my_book --no-resume

# detect printed page numbers and reorder pages
bookminer run my_book --detect-pages --reorder
```

Translation is a separate Gemini 2.5 Flash step and always needs
`GEMINI_API_KEY`, even when OCR runs on a local model.

The old `scanner.py` syntax is accepted by the same executable:

```bash
bookminer my_book --translate --export-pdf
bookminer my_book --pdf-only
bookminer my_book --translate-only --export-pdf
bookminer my_book --regenerate
```

### Key flags

| Flag | Meaning |
|---|---|
| `--input PATH` | input file or folder (default `input/`) |
| `--engine NAME` | `gemini`, `local`, `openai`, `grok`, `dashscope`, `openrouter`, `mock` |
| `--model NAME` | OCR model; optional for `local` (auto-detected) |
| `--base-url URL` | OpenAI-compatible endpoint |
| `--mode page\|spread` | `spread` treats one photo as a two-page spread |
| `--timeout SECONDS` | per-request timeout (default 300) |
| `--api-key KEY` | key for the selected engine |
| `--resume` / `--no-resume` | use or ignore an existing checkpoint |
| `--translate` | translate after conversion |
| `--export-pdf` | export PDF after conversion |
| `--pdf-only` | skip OCR; export PDF, plus dataset when a checkpoint exists |
| `--dataset-only` | rebuild the dataset from the checkpoint |
| `--detect-pages` | detect printed page numbers from images |
| `--reorder` | reorder pages using detected numbers (implies `--detect-pages`) |
| `--keep-flags LIST` | quality flags to keep (default `clean,partial,short`) |
| `--min-chars N` | pages shorter than N characters are flagged `short` (default 150) |
| `--no-dedupe` | keep duplicate pages |
| `--base-dir DIR` | folder containing `input/ output/ logs/ checkpoints/ .env` |

Run `bookminer --help` or `bookminer run --help` for the full list.

## Engines

| Engine | What it is | Default model | Key |
|---|---|---|---|
| `gemini` | Google Gemini via `google-genai` | `gemini-2.5-flash` | `GEMINI_API_KEY` |
| `local` | local Qwen VL (vLLM, Ollama, llama.cpp) | auto from `/v1/models` | none |
| `openai` | any OpenAI-compatible vision provider | required via `--model` | `OPENAI_API_KEY` or `BOOKMINER_API_KEY` |
| `dashscope` | Alibaba Cloud Model Studio / DashScope | required via `--model` | `DASHSCOPE_API_KEY` |
| `openrouter` | OpenRouter | required via `--model` | `OPENROUTER_API_KEY` |
| `grok` | xAI OpenAI-compatible API | `grok-3-fast` | `GROK_API_KEY` |
| `mock` | deterministic offline engine for tests/demos | `mock-vl` | none |

Aliases: `qwen`, `qwen-local`, `qwen-vl`, `vllm`, `ollama`, `llamacpp` →
`local`; `api`, `openai-compatible` → `openai`.

Each page is retried up to 5 times with exponential backoff. HTTP 429 responses
honour `Retry-After`. A page that still fails is recorded with `status=error`
in the checkpoint; the run continues, the failure is logged and counted as
`pages_failed` in `manifest.json`. Concurrency defaults to 5 remote requests and
1 for the local engine (override with `BOOKMINER_MAX_CONCURRENT`).

### Local Qwen VL

Serve any OpenAI-compatible vision endpoint. Examples (port and model name
depend on your build):

```bash
# vLLM
vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000 --limit-mm-per-prompt '{"image": 1}'

# Ollama
ollama serve
ollama pull qwen3-vl:8b

# llama.cpp
llama-server -m qwen3-vl-8b-instruct-q4_k_m.gguf \
  --mmproj mmproj-qwen3-vl-8b-f16.gguf --port 8000
```

Point BookMiner at it:

```bash
export BOOKMINER_ENGINE=local
export BOOKMINER_BASE_URL=http://localhost:8000/v1
# export BOOKMINER_MODEL=qwen3-vl-8b-instruct   # optional
bookminer run my_book
```

If no model is given, BookMiner selects a vision model from `/v1/models`
(preferring names containing `vl` or `vision`) and records the actual model in
the checkpoint and `manifest.json`. Local OCR cost is reported as $0 API cost.

### Remote API examples

```bash
# Gemini
export GEMINI_API_KEY=...
bookminer run my_book --engine gemini

# DashScope / Model Studio (Qwen VL)
export DASHSCOPE_API_KEY=...
bookminer run my_book --engine dashscope \
  --model qwen3-vl-plus \
  --base-url https://dashscope-intl.aliyuncs.com/compatible-mode/v1

# OpenRouter
export OPENROUTER_API_KEY=...
bookminer run my_book --engine openrouter --model qwen/qwen3-vl-8b-instruct

# Any OpenAI-compatible provider
export OPENAI_API_KEY=...
bookminer run my_book --engine openai --model your-vision-model \
  --base-url https://your-provider.example/v1
```

### Two pages per photo (`spread`)

If each photo contains a two-page spread, use `--mode spread`. The engine is
asked to return up to two logical pages in one JSON response. The Markdown
keeps both pages separated by `<!-- SPREAD left page_no=... -->` and
`<!-- SPREAD right page_no=... -->` markers, and the input image remains one
`page_no` record in `dataset.jsonl` (it is not split into two records).

```bash
bookminer run my_book --mode spread
# or
BOOKMINER_MODE=spread bookminer run my_book
```

## Output

After `bookminer run my_book`:

```
output/
├── my_book.md                    # full book in Markdown
├── my_book_quality.json          # cleanup report (legacy location)
├── my_book.pdf                   # only with --export-pdf
├── my_book_en.md                 # only with --translate
├── my_book_en.pdf                # only with --translate --export-pdf
└── my_book/
    ├── book.md                   # same content as output/my_book.md
    ├── pages/0001.md …           # one cleaned Markdown file per kept page
    ├── dataset.jsonl             # one JSON record per kept page
    ├── dataset.schema.json       # JSON Schema for every record
    ├── quality.json              # policy, per-page flags, dropped pages
    └── manifest.json             # source, params, versions, counts, cost
```

Pages dropped by the cleanup policy are not written to `dataset.jsonl`, but
they are listed in `quality.json`, so nothing disappears silently.

### `dataset.jsonl`

One compact JSON object per line:

```json
{
  "book_id": "demo",
  "page_no": 2,
  "source": "pdf",
  "source_path": "examples/demo/02_typeset_chapter.pdf",
  "source_filename": "02_typeset_chapter.pdf#page=1",
  "engine": null,
  "model": null,
  "markdown": "The Lantern of the North …",
  "quality": {
    "flag": "clean",
    "action": "keep",
    "chars": 621,
    "lines": 1,
    "removed_lines": 0,
    "duplicate_of": null,
    "reasons": []
  },
  "timestamps": {
    "processed_at": "2026-10-23T03:34:38.521845",
    "scan_started_at": "2026-10-23T03:34:38.516237"
  },
  "tokens_used": 0
}
```

`engine` and `model` are `null` for pages taken from a text layer. Validation
needs no external package:

```python
from pathlib import Path
from bookminer.export import validate_dataset_file

count = validate_dataset_file(Path("output/demo/dataset.jsonl"))
print(count, "valid records")
```

The contract is versioned: `manifest.json` contains `schema_version`, and the
schema is copied next to the data. Changing fields requires a schema version
bump.

### `manifest.json`

Abridged example:

```json
{
  "schema_version": "1.0",
  "book_id": "demo",
  "generated_at": "2026-10-23T03:34:38",
  "bookminer_version": "0.4.0",
  "source": {"path": "examples/demo", "format": "mixed", "page_count": 6},
  "params": {"engine": "mock", "model": "mock-vl", "mode": "page"},
  "counts": {
    "pages_total": 6,
    "pages_exported": 6,
    "pages_dropped": 0,
    "pages_failed": 0,
    "ocr_pages": 1,
    "text_pages": 5,
    "quality": {"clean": 5, "partial": 1, "short": 0, "garbage": 0},
    "tokens_total": 180
  },
  "cost": {"currency": "USD", "estimated_usd": null, "note": "No price table for model 'mock-vl'…"},
  "outputs": {"book": "book.md", "dataset": "dataset.jsonl", "manifest": "manifest.json"}
}
```

The manifest is rewritten on each export; `dataset.jsonl` is identical after a
resume. The dataset is exported **before** translation and PDF, so OCR progress
is never lost if a later step fails.

### Quality flags

| Flag | Meaning | Default |
|---|---|---|
| `clean` | no problems found | keep |
| `partial` | kept, but artifacts/captions were removed | keep |
| `short` | non-empty page shorter than `--min-chars` | keep |
| `garbage` | empty, images only, caption only, fragments or a name list | drop |

Change the policy with `--keep-flags clean,partial,short,garbage`,
`--min-chars N` and `--no-dedupe`. Duplicate pages are detected across the
whole document.

## Cost

OCR cost depends only on the engine and the tokens the provider reports.
BookMiner never invents a number: if the model has no entry in
`MODEL_PRICING` (`bookminer/config.py`) or the checkpoint lacks a token
breakdown, `manifest.json` stores `estimated_usd: null` with a note.

Approximate prices (USD per 1M tokens, checked 2026-10-23; they change):

| Model | Input | Output | Typical 300-page book* |
|---|---|---|---|
| `gemini-2.5-flash` | $0.075 | $0.30 | ≈ $0.20 |
| `qwen3-vl-plus` (≤32K input tier) | $0.20 | $1.60 | ≈ $0.20–0.30 |
| `qwen-vl-ocr` | $0.043 | $0.072 | ≈ $0.03 |
| Qwen VL via OpenRouter (varies) | see provider | see provider | — |
| any local Qwen VL endpoint | $0 | $0 | $0 API cost |

\* Rough estimate for ~500K tokens; the actual figure is in `manifest.json`.
Translation is a separate Gemini call and is **not** included in the OCR cost
estimate.

## Troubleshooting

### The run was interrupted

Re-run the same command. `bookminer run` resumes from
`checkpoints/BOOK_ID_checkpoint.json` by default. Use `--no-resume` only when
you intentionally want to discard progress.

### `429` / rate limit

BookMiner retries with backoff. If it persists, lower concurrency:

```bash
BOOKMINER_MAX_CONCURRENT=2 bookminer run my_book
```

### `Error: API key for engine 'gemini' is not set`

Set `GEMINI_API_KEY` in `.env` or the environment, pass `--api-key`, or choose
a keyless path (`--engine mock`, `--engine local`, or a text-only input).

### `Error: no supported input files`

Check `--input` and the extension table above. Hidden files are ignored.

### Docker: `permission denied` on `output/`

The container writes as root by default. Either let Docker create the folders,
or run with your UID:

```bash
docker compose run --rm --user "$(id -u):$(id -g)" bookminer run my_book
```

### PDF pages come out empty

The page has no text layer and needs OCR. BookMiner renders such pages
automatically; make sure an OCR engine and key are configured. Encrypted PDFs
are not supported.

### Local engine returns 404 or "model not found"

Check that `BOOKMINER_BASE_URL` ends with `/v1`, that the server is reachable
from the container (`host.docker.internal` on Docker Desktop; the host gateway
on Linux), and that the model serves images.

### Translation fails or leaves Russian text

Translation uses Gemini 2.5 Flash and `GEMINI_API_KEY`. It is Russian → English
only. Long chunks are retried; pages that remain untranslated are marked in
`_en.md`.

### Pages are missing from `dataset.jsonl`

They were flagged `garbage` and dropped. Inspect `quality.json` for reasons,
then re-export with `--keep-flags clean,partial,short,garbage` if you want
everything.

## FAQ

**Do I need a GPU?**
No for remote APIs and text formats. Yes for a local Qwen VL server, unless you
use a small CPU-capable model.

**Do I need an API key for a PDF with a text layer?**
No. Only photos, scanned PDF pages and translation need a key.

**Does it work with Dutch, German or Ukrainian books?**
OCR is language-agnostic: the prompt asks the model to transcribe exactly what
it sees, keeping archaic spelling. Translation is currently Russian → English.

**Can I process several books at once?**
Run the command once per book with a distinct `BOOK_ID`. Each run has its own
checkpoint and output folder.

**Can I use the dataset for RAG?**
Yes. `pages/NNNN.md` and `dataset.jsonl` are plain UTF-8; `manifest.json` gives
provenance. Chunk or embed them with your own pipeline.

**Can I add a new OCR provider?**
Yes. Implement `BaseEngine._call` in `bookminer/engines/`, register it in
`create_engine`, and add a test with a local fake HTTP server. See
[`CONTRIBUTING.md`](CONTRIBUTING.md).

**Is the demo copyrighted?**
No. Everything in `examples/demo/` is synthetic and dedicated to the public
domain under CC0-1.0.

**Why is `estimated_usd` null?**
The model is not in the price table, or an older checkpoint has no
input/output token breakdown. Add the model to `MODEL_PRICING` or re-run.

## Limitations

- OCR quality is the engine's quality. Old type, unusual scripts, handwriting
  and damaged pages can produce errors; the model is instructed to mark
  uncertain reconstructions in `[brackets]`.
- Multi-column reading order is prompted explicitly, but the model can still
  mix columns on complex layouts.
- PDF text extraction flattens columns and tables; scanned PDFs lose layout.
- EPUB images, DOCX images/footnotes/headers and HTML external resources are
  not extracted.
- Encrypted PDFs, DRM-protected EPUBs and archives are not supported.
- One document per run. Page reordering relies on printed page numbers.
- The translation step is Russian → English only.
- `--detect-pages` adds a page-number question to the OCR prompt; it is not a
  separate local OCR pass and may be wrong on pages without a visible number.
- No built-in upload/UI. BookMiner is a CLI and a Python API.

## Repository layout

```
bookminer/            Python package and CLI
  engines/            OCR engines (gemini, local/OpenAI-compatible, mock)
  sources/            input formats → Document/Page
  cleanup/            text cleanup, dedupe, quality flags
  export/             dataset, JSON Schema, PDF
  pipeline.py         scanning, checkpointing, resume
scanner.py            frozen legacy scanner used by earlier versions
examples/             synthetic demo set and generator
tests/                pytest suite (no network)
scripts/              repository hygiene check
docs/CASE.md          design rationale and reproducible walkthrough
```

`scanner.py` is kept as a reference and for compatibility; new work belongs in
`bookminer/`.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]' ruff

ruff check bookminer tests examples scripts
pytest -q
python scripts/check_repo_hygiene.py
```

The test suite is offline. OCR and translation tests replace provider clients
with deterministic fakes, so they run without API keys, network access, or a
GPU. The suite also runs without the deprecated `google-generativeai` package
and without optional extras such as `markdownify` or `pypdfium2` when a
fallback is available.

Before sending a change, run the same checks locally:

```bash
ruff check bookminer tests examples scripts
pytest -q
python scripts/check_repo_hygiene.py
python -m bookminer run demo --engine mock --input examples/demo
```

There is no committed CI workflow in this repository; the commands above are
the verification checklist and are run by contributors and reviewers.

## License

BookMiner is released under the [MIT License](LICENSE).
Copyright (c) 2026 Ihor Butenko (e1-gen).

The synthetic demo set in `examples/demo/` is released under
[CC0-1.0](examples/README.md), separately from the code.

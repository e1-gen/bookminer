# BookMiner — from shelf to dataset

BookMiner turns imperfect book and document sources — phone photos, scanned
PDFs, searchable PDFs, EPUB, DOCX, HTML and plain text — into clean Markdown,
per-page files, a validated JSONL dataset and a provenance manifest.

It is designed for personal digitization of books and documents you own or
that are lawfully public/openly licensed (public-domain works, open-access
papers, official public documents, your own notes). It is not a tool for
bypassing DRM, paywalls, access controls or CAPTCHAs, or for redistributing
copyrighted material without permission. See the intended-use section in the
[README](../README.md).

## The problem

Digitizing a personal library or a public document collection involves more
than sending an image to an OCR model. Real inputs include phone photos with
page curvature and uneven light, mixed folders of PDF/EPUB/DOCX/text files,
scanned pages next to searchable pages, multi-column layouts, running headers,
photo captions, duplicate pages and occasional failed API requests. A useful
pipeline has to preserve page provenance, avoid silent data loss, and make
interrupted runs resumable.

## What it does

1. **Input normalization.** Every supported source becomes a `Document` with
   an ordered list of `Page` objects. Text formats and PDF text layers need no
   OCR; images and scanned PDF pages are marked `needs_ocr`.
2. **OCR through a pluggable engine.** `BaseEngine` handles retries with
   exponential backoff, `Retry-After` for rate limits, timeouts, concurrency
   limits and token/cost accounting. Engines: `gemini` (`google-genai`),
   `local` (OpenAI-compatible Qwen VL server with `/v1/models` auto-detection),
   `openai`, `dashscope`, `openrouter`, `grok`, and deterministic `mock` for
   offline runs and tests.
3. **Cleanup and quality flags.** `ContentCleaner` removes OCR artifacts,
   caption-only lines and repeated text, normalizes Markdown and whitespace,
   detects duplicate pages across the document, and assigns each page a flag:
   `clean`, `partial`, `short` or `garbage`. The default policy keeps `clean`,
   `partial` and `short`; dropped pages keep their reasons in `quality.json`.
   Cleanup policies are configurable with `--keep-flags`, `--min-chars N` and
   `--no-dedupe`.
4. **Dataset and manifest.** `output/BOOK_ID/` contains `book.md`, one
   Markdown file per kept page under `pages/NNNN.md`, `dataset.jsonl` (one JSON
   record per page), `dataset.schema.json` (JSON Schema draft 2020-12),
   `quality.json` and `manifest.json`. Records carry `book_id`, `page_no`,
   `source`, `source_path`, `source_filename`, `engine`, `model`, `markdown`,
   `quality`, `timestamps` and `tokens_used`. The manifest adds versions,
   parameters, counts and an honest cost estimate: unknown models or missing
   old-checkpoint token breakdowns produce `estimated_usd: null` with a note,
   never a guess.
5. **Optional PDF and translation.** `--export-pdf` typesets the Markdown with
   ReportLab (DejaVu fonts when available for Cyrillic, otherwise built-in
   Times), and `--translate` translates the book from Russian to English with
   Gemini (`GEMINI_API_KEY`). Translation uses its own Gemini key even when
   OCR ran on another provider, and writes `BOOK_ID_en.md`.
6. **Resume.** Checkpoints are saved atomically after every page, so an
   interrupted run resumes with the same command. `--dataset-only` rebuilds the
   dataset from a checkpoint; `--pdf-only` exports PDF and, when a checkpoint
   exists, the dataset from existing data.

## Use cases

### Technical books and reference handbooks

- Photographs or scans with uneven lighting, page curvature and two-page
  spreads (`--mode spread`).
- Multilingual and Cyrillic technical text. The prompt asks the vision model
  to preserve exact terminology, formulas and diagram descriptions where it
  can read them; OCR quality depends on the model and image quality.
- Printed page-number detection and reordering (`--detect-pages --reorder`),
  with a page-order report for missing numbers and conflicts. When a conflict
  is resolved interactively, the chosen file represents that printed page; an
  end-of-input stream keeps the original order instead of crashing.
- Durable checkpoints for long runs.

### Legal, regulatory and mixed document bundles

- One run can process a mixed folder of scanned/searchable PDFs, DOCX, EPUB,
  HTML, Markdown and text files in natural filename order.
- PDF pages with at least 40 characters in the text layer
  (`TEXT_LAYER_MIN_CHARS`) are extracted locally with zero API cost; scanned
  or text-poor pages are rendered to JPEG and sent to OCR. The decision is
  made per page.
- Every page has an auditable record and every dropped page has a reason in
  `quality.json` and a count in `manifest.json`.
- Markdown headings, lists, tables and blockquotes are preserved. PDF text
  extraction flattens complex multi-column layouts and tables; review a sample
  before using the output in a legal or compliance workflow.

## Input coverage

| Format | Processing | OCR? |
|---|---|---|
| `.jpg` `.jpeg` `.png` `.webp` `.heic` | one photo = one page (or a spread with `--mode spread`) | yes |
| `.pdf` | text layer used when present; scan pages rendered and OCR'd | per page |
| `.epub` | spine → XHTML → Markdown, one chapter = one page | no |
| `.docx` | paragraphs, headings, lists, tables → Markdown | no |
| `.txt` `.md` | text as-is, one file = one page | no |
| `.html` `.htm` | HTML → Markdown, scripts/styles stripped | no |

Text sources and PDFs with a text layer never call an API and need no key.
HEIC requires `pillow-heif`; PDF parsing uses `pypdfium2`, with PyMuPDF
(`fitz`) as an optional fallback. HTML conversion uses `markdownify` when
installed and a built-in BeautifulSoup fallback otherwise.

The book is exported as Markdown and, with `--export-pdf`, as a typeset PDF.
Translation to English is optional. In spread mode the model returns up to two
logical pages in one response; both appear in one Markdown page separated by
`<!-- SPREAD left ... -->` / `<!-- SPREAD right ... -->` markers and remain one
dataset record per input image.

## Cost

Cost estimates use provider-reported input/output tokens and the price table
in `bookminer/config.py` (`MODEL_PRICING`); prices change over time. OCR cost
excludes translation. A local Qwen VL endpoint has zero per-token API cost.
The test suite and the `mock` demo run offline and cost $0.

| Model | Input per 1M | Output per 1M | Typical 300-page estimate |
|---|---|---|---|
| `gemini-2.5-flash` | $0.075 | $0.30 | ≈ $0.20 |
| `qwen3-vl-plus` (≤32K input tier) | $0.20 | $1.60 | ≈ $0.20–0.30 |
| `qwen-vl-ocr` | $0.043 | $0.072 | ≈ $0.03 |
| local Qwen VL endpoint | $0 | $0 | $0 API cost |

## Verification

The offline pytest suite uses deterministic fakes for provider clients and
never needs a network connection, real API keys or a GPU. It also runs without
the deprecated `google-generativeai` SDK. If `pillow-heif` is not installed,
the optional HEIC test is skipped; all other tests run.

The synthetic demo set (one photographed page, one two-page typeset PDF, one
EPUB, one DOCX and one text colophon) is generated by `examples/make_demo.py`
and released under CC0-1.0. A `mock` demo run produces 6 pages (1 OCR page and
5 text pages), 6 valid JSONL records, 0 dropped pages and 5 `clean` / 1
`partial` quality flags. It is reproducible from the repository alone.

## Limitations

- OCR quality is the chosen engine's quality: unusual type, handwriting,
  damaged pages and complex multi-column layouts can produce errors. The model
  is asked to mark uncertain reconstructions in `[brackets]`.
- Hosted provider code paths are covered by unit tests and local fake HTTP
  servers; live provider behavior and pricing can change independently.
- PDF text extraction flattens columns and tables. EPUB images, DOCX
  images/footnotes/headers and HTML external resources are not extracted.
- Encrypted PDFs, DRM-protected EPUBs and archives are not supported.
- One document per run. Page reordering relies on printed page numbers
  visible to the model. Translation is Russian → English only.
- No built-in upload/UI service; BookMiner is a CLI and a Python API.

## Reproduce in five minutes

Requires Python 3.10+ and network access to install dependencies. No API key
and no GPU are needed for the offline demo.

```bash
git clone https://github.com/e1-gen/bookminer.git
cd bookminer
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
python -m bookminer run demo --engine mock --input examples/demo
```

Expected: `Total pages: 6`, `Successful: 6`, `Failed: 0`, and
`output/demo/dataset.jsonl (6 pages)`. Validate the records against the
bundled schema:

```bash
python - <<'PY'
from pathlib import Path
from bookminer.export import validate_dataset_file

print(validate_dataset_file(Path("output/demo/dataset.jsonl")), "valid records")
PY
```

Expected: `6 valid records`. Inspect `output/demo/manifest.json` for
provenance, counts and the cost note, and `output/demo/quality.json` for
per-page verdicts.

Docker alternative:

```bash
docker compose build
docker compose run --rm bookminer run demo --engine mock --input examples/demo
```

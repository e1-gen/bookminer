# Contributing

Thanks for helping BookMiner. This document covers the development loop and
the rules that keep contributions clean, reproducible and safe to share.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]' ruff

pytest -q
ruff check bookminer tests examples scripts
python scripts/check_repo_hygiene.py
```

The test suite is offline: provider clients are replaced with deterministic
fakes. Do not add tests that require a real API key, a live network call or a
GPU. Tests should pass without the deprecated `google-generativeai` package;
optional heavy dependencies (`markdownify`, `pypdfium2`, `pillow-heif`) must
either be skipped explicitly or have a documented fallback.

## What to change where

| Area | Location |
|---|---|
| OCR engine | `bookminer/engines/` + `create_engine` in `bookminer/engines/__init__.py` |
| Input format | `bookminer/sources/` + `load_input` |
| Cleanup rules / flags | `bookminer/cleanup/` |
| Dataset fields | `bookminer/export/dataset.py` + `dataset.schema.json` |
| CLI flags | `bookminer/cli.py` |
| PDF layout | `bookminer/export/pdf.py` |

`scanner.py` is kept for compatibility and reference.
Prefer changing the package; if you must touch `scanner.py`, describe why in the
pull request.

## Adding an engine

1. Subclass `BaseEngine` and implement `_call(image_path, prompt, page_num)`.
2. Return a `RawResponse` with text, input/output token counts and optional
   metadata.
3. Register the name (and aliases) in `bookminer/engines/__init__.py`.
4. Add it to the engine table in `README.md` and `.env.example`.
5. Test it against a local fake HTTP server; never commit a real key.

Provider errors must not crash the run: raise `EngineError` and let the base
class retry; final failures are stored per page in the checkpoint.

## Changing the dataset

`dataset.jsonl` is a public contract.

- Add or rename a field only with a schema-version bump
  (`SCHEMA_VERSION` in `bookminer/export/dataset.py`) and a `README.md` update.
- Keep `validate_record` dependency-free.
- Every record must include provenance (`source`, `source_path`,
  `source_filename`), engine/model (or `null` for text layers), quality,
  timestamps and token usage.
- Never drop a page silently: dropped pages stay in `quality.json`.

## Tests

- Put tests in `tests/`, one module per area.
- Use `tmp_path` and the existing fake-client helpers.
- Cover both the new path and a resume/regenerate path when you touch scanning
  or export.
- Keep the cold-audit regression test (`tests/test_cold_audit.py`) fast and
  dependency-light.
- Run `pytest -q` before opening a pull request.

## Demo data and licensing

- Code contributions are accepted under the MIT License.
- Do not commit scanned book pages, non-public collections, customer data or
  third-party text. The only committed sample content is the synthetic
  `examples/demo/` set (CC0-1.0).
- New demo material must be synthetic or clearly public domain/compatible, and
  its license must be stated in `examples/README.md`.

## Intended use

BookMiner is for personal digitization of books and documents you own or that
are lawfully public/openly licensed. Do not add features whose purpose is to
bypass DRM, paywalls, access controls or CAPTCHAs, or to redistribute
copyrighted material without permission.

## Secrets and personal paths

- Never commit `.env`, keys, tokens, cookies or credentials.
- Do not hard-code absolute paths from your machine (home-directory or
  Windows user-profile prefixes) in code, tests, docs or fixtures.
- Run `python scripts/check_repo_hygiene.py` before pushing. It checks the
  tracked tree for secrets, personal paths, runtime data and stale internal
  markers. There is no committed CI workflow; run the checks locally.

## Commits and pull requests

- Keep commits focused; one topic per commit.
- Describe the user-visible change and how you tested it.
- Update `README.md` when behavior, flags, formats, cost or limitations change.
- Do not bump the version or publish a release unless a maintainer asks.
- Be respectful and assume good intent in reviews and discussions.

## Reporting issues

Include the command, the input format, the engine/model, the BookMiner version
(`bookminer --version`) and the relevant log lines with keys and personal paths
removed.

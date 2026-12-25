"""End-to-end tests for dataset export.

One `bookminer run` on a mixed demo folder (photo + PDF + EPUB + DOCX) must
produce a valid dataset.jsonl + manifest.json, and the export modes must work
without repeated OCR.
"""

import json
from pathlib import Path

import google.genai as genai_new
import jsonschema
import pytest
from bookminer import cli
from bookminer.export import DATASET_SCHEMA, validate_dataset_file, validate_record
from PIL import Image

from tests.test_sources import build, make_text_pdf


class _Usage:
    total_token_count = 100
    prompt_token_count = 80
    candidates_token_count = 20


class _Response:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = _Usage()


class FakeModel:
    calls = 0

    def __init__(self, name, *args, **kwargs):
        self.name = name

    def generate_content(self, parts, generation_config=None):
        FakeModel.calls += 1
        prompt, image = parts
        width, height = image.size
        return _Response(
            f"## OCR page\n\nRecognized text for a {width}x{height} image. "
            "A long enough paragraph so the page is not considered empty or garbage. " * 3
        )


class FakeGenaiModels:
    def generate_content(self, *, model, contents, config=None):
        prompt, image = contents
        return FakeModel.generate_content(None, [prompt, image], None)


class FakeGenaiClient:
    def __init__(self, *args, **kwargs):
        self.models = FakeGenaiModels()


class NoApiClient:
    def __init__(self, *args, **kwargs):
        raise AssertionError("OCR engine must not be used for text sources")


@pytest.fixture
def fake_gemini(monkeypatch):
    FakeModel.calls = 0
    monkeypatch.setattr(genai_new, "Client", FakeGenaiClient, raising=False)
    for key in ("BOOKMINER_ENGINE", "BOOKMINER_MODEL", "BOOKMINER_BASE_URL",
                "BOOKMINER_BASE_DIR", "BOOKMINER_TRANSLATION_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")


@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.setattr(genai_new, "Client", NoApiClient, raising=False)
    for key in ("GEMINI_API_KEY", "GROK_API_KEY", "BOOKMINER_ENGINE", "BOOKMINER_MODEL",
                "BOOKMINER_BASE_URL", "BOOKMINER_BASE_DIR"):
        monkeypatch.delenv(key, raising=False)


def make_demo(root: Path) -> Path:
    """Mixed demo: text PDF, EPUB, DOCX, and one photo that needs OCR."""
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    make_text_pdf(input_dir / "01_book.pdf")
    build("epub", input_dir).rename(input_dir / "02_book.epub")
    build("docx", input_dir).rename(input_dir / "03_book.docx")
    Image.new("RGB", (600, 400), "white").save(input_dir / "04_photo.jpg")
    return root


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run(work: Path, *args) -> int:
    return cli.main(["run", "demo", "--base-dir", str(work), *args])


# ----------------------------------------------------------------------------- end-to-end

def test_mixed_demo_produces_valid_dataset_and_manifest(tmp_path, fake_gemini):
    work = make_demo(tmp_path)

    assert run(work) == 0

    dataset_dir = work / "output" / "demo"
    dataset_file = dataset_dir / "dataset.jsonl"
    manifest_file = dataset_dir / "manifest.json"
    assert dataset_file.exists() and manifest_file.exists()
    assert (dataset_dir / "book.md").exists()
    assert (dataset_dir / "quality.json").exists()
    assert (dataset_dir / "dataset.schema.json").exists()
    assert (work / "output" / "demo.md").read_text(encoding="utf-8") == \
        (dataset_dir / "book.md").read_text(encoding="utf-8")

    records = read_jsonl(dataset_file)
    assert len(records) == 5
    assert validate_dataset_file(dataset_file) == 5
    for record in records:
        jsonschema.validate(record, DATASET_SCHEMA)

    assert sorted(r["page_no"] for r in records) == [1, 2, 3, 4, 5]
    assert {r["source"] for r in records} == {"pdf", "epub", "docx", "image"}
    assert all(r["book_id"] == "demo" for r in records)
    source_paths = {r["source"]: r["source_path"] for r in records}
    assert source_paths["image"].endswith("04_photo.jpg")
    assert source_paths["pdf"].endswith("01_book.pdf")
    assert source_paths["epub"].endswith("02_book.epub")
    assert source_paths["docx"].endswith("03_book.docx")
    assert {r["source_filename"] for r in records} == {
        "01_book.pdf#page=1", "OEBPS/text/ch1.xhtml",
        "OEBPS/text/ch2.xhtml", "03_book.docx", "04_photo.jpg",
    }
    assert all(r["markdown"].strip() for r in records)
    assert all(r["quality"]["action"] == "keep" for r in records)
    assert all(r["timestamps"]["processed_at"] for r in records)
    assert all(r["timestamps"]["scan_started_at"] for r in records)

    ocr_records = [r for r in records if r["source"] == "image"]
    assert len(ocr_records) == 1
    assert ocr_records[0]["engine"] == "gemini"
    assert ocr_records[0]["model"] == "gemini-2.5-flash"
    assert ocr_records[0]["tokens_used"] == 100
    assert all(r["engine"] is None for r in records if r["source"] != "image")

    page_files = sorted((dataset_dir / "pages").glob("*.md"))
    assert [f.name for f in page_files] == [f"{i:04d}.md" for i in range(1, 6)]

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["book_id"] == "demo"
    assert manifest["bookminer_version"]
    assert manifest["params"]["engine"] == "gemini"
    assert manifest["params"]["model"] == "gemini-2.5-flash"
    assert manifest["params"]["cleanup"]["keep_flags"] == ["clean", "partial", "short"]
    assert manifest["counts"]["pages_total"] == 5
    assert manifest["counts"]["pages_exported"] == 5
    assert manifest["counts"]["pages_dropped"] == 0
    assert manifest["counts"]["ocr_pages"] == 1
    assert manifest["counts"]["text_pages"] == 4
    assert manifest["counts"]["tokens_total"] == 100
    assert manifest["counts"]["quality"]["clean"] >= 1
    assert manifest["counts"]["pages_failed"] == 0
    assert manifest["cost"]["estimated_usd"] is not None
    assert manifest["cost"]["estimated_usd"] > 0
    assert manifest["cost"]["input_tokens"] == 80
    assert manifest["cost"]["output_tokens"] == 20
    assert manifest["versions"]["bookminer"] == manifest["bookminer_version"]
    assert manifest["outputs"]["dataset"] == "dataset.jsonl"
    assert manifest["outputs"]["book"] == "book.md"


def test_text_only_dataset_does_not_need_api_key(tmp_path, no_api_key):
    work = tmp_path
    (work / "input").mkdir()
    build("docx", work / "input")

    assert run(work) == 0

    records = read_jsonl(work / "output" / "demo" / "dataset.jsonl")
    assert len(records) == 1
    assert records[0]["source"] == "docx"
    assert records[0]["engine"] is None and records[0]["model"] is None
    manifest = json.loads((work / "output" / "demo" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["ocr_pages"] == 0
    assert manifest["cost"]["estimated_usd"] == 0.0
    assert "No OCR API calls" in manifest["cost"]["note"]


# ----------------------------------------------------------------------------- resume modes

def test_second_run_resumes_without_ocr_and_keeps_dataset(tmp_path, fake_gemini, monkeypatch):
    work = make_demo(tmp_path)
    assert run(work) == 0
    dataset_file = work / "output" / "demo" / "dataset.jsonl"
    first = dataset_file.read_bytes()
    first_manifest = json.loads((work / "output" / "demo" / "manifest.json").read_text(encoding="utf-8"))
    assert FakeModel.calls == 1

    def boom(*args, **kwargs):
        raise AssertionError("OCR must not be called on resume")

    monkeypatch.setattr(FakeModel, "generate_content", boom)
    assert run(work) == 0
    assert dataset_file.read_bytes() == first
    manifest = json.loads((work / "output" / "demo" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == first_manifest["counts"]
    assert manifest["cost"] == first_manifest["cost"]


def test_no_resume_reprocesses_pages(tmp_path, fake_gemini):
    work = make_demo(tmp_path)
    assert run(work) == 0
    assert FakeModel.calls == 1

    assert run(work, "--no-resume") == 0
    assert FakeModel.calls == 2
    assert validate_dataset_file(work / "output" / "demo" / "dataset.jsonl") == 5


def test_dataset_only_rebuilds_without_ocr(tmp_path, fake_gemini, monkeypatch):
    work = make_demo(tmp_path)
    assert run(work) == 0
    dataset_file = work / "output" / "demo" / "dataset.jsonl"
    first = dataset_file.read_bytes()

    (work / "output" / "demo" / "dataset.jsonl").unlink()
    (work / "output" / "demo" / "manifest.json").unlink()

    def boom(*args, **kwargs):
        raise AssertionError("OCR must not be called for --dataset-only")

    monkeypatch.setattr(FakeModel, "generate_content", boom)
    assert run(work, "--dataset-only") == 0

    assert dataset_file.read_bytes() == first
    manifest = json.loads((work / "output" / "demo" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["params"]["dataset_only"] is True
    assert manifest["counts"]["pages_exported"] == 5


def test_dataset_only_applies_policy_and_prunes_stale_pages(tmp_path, fake_gemini, monkeypatch):
    work = make_demo(tmp_path)
    assert run(work) == 0
    pages_dir = work / "output" / "demo" / "pages"
    assert len(list(pages_dir.glob("*.md"))) == 5

    def boom(*args, **kwargs):
        raise AssertionError("OCR must not be called for --dataset-only")

    monkeypatch.setattr(FakeModel, "generate_content", boom)
    assert run(work, "--dataset-only", "--keep-flags", "garbage") == 0

    assert read_jsonl(work / "output" / "demo" / "dataset.jsonl") == []
    assert list(pages_dir.glob("*.md")) == []
    manifest = json.loads((work / "output" / "demo" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["pages_exported"] == 0
    assert manifest["counts"]["pages_dropped"] == 5


def test_dataset_only_legacy_syntax(tmp_path, fake_gemini, monkeypatch):
    work = make_demo(tmp_path)
    assert run(work) == 0

    def boom(*args, **kwargs):
        raise AssertionError("OCR must not be called for --dataset-only")

    monkeypatch.setattr(FakeModel, "generate_content", boom)
    assert cli.main(["demo", "--base-dir", str(work), "--dataset-only"]) == 0
    assert (work / "output" / "demo" / "dataset.jsonl").exists()


def test_pdf_only_exports_pdf_and_dataset_without_ocr(tmp_path, fake_gemini, monkeypatch):
    pytest.importorskip("reportlab")
    work = make_demo(tmp_path)
    assert run(work) == 0

    def boom(*args, **kwargs):
        raise AssertionError("OCR must not be called for --pdf-only")

    monkeypatch.setattr(FakeModel, "generate_content", boom)
    assert run(work, "--pdf-only") == 0

    assert (work / "output" / "demo.pdf").stat().st_size > 1000
    manifest = json.loads((work / "output" / "demo" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["params"]["pdf_only"] is True
    assert manifest["outputs"]["pdf"] == "../demo.pdf"
    assert validate_dataset_file(work / "output" / "demo" / "dataset.jsonl") == 5


def test_dataset_only_and_pdf_only_conflict(tmp_path, fake_gemini):
    work = make_demo(tmp_path)
    assert run(work, "--dataset-only", "--pdf-only") == 2


# ----------------------------------------------------------------------------- schema

def test_validate_record_rejects_broken_records():
    assert validate_record({})
    valid = {
        "book_id": "b",
        "page_no": 1,
        "source": "image",
        "source_path": "input/1.jpg",
        "source_filename": "1.jpg",
        "engine": "gemini",
        "model": "gemini-2.5-flash",
        "markdown": "text",
        "quality": {
            "flag": "clean",
            "action": "keep",
            "chars": 4,
            "lines": 1,
            "removed_lines": 0,
            "duplicate_of": None,
            "reasons": [],
        },
        "timestamps": {"processed_at": "2026-01-01T00:00:00", "scan_started_at": "2026-01-01T00:00:00"},
        "tokens_used": 1,
    }
    assert validate_record(valid) == []
    jsonschema.validate(valid, DATASET_SCHEMA)

    broken = dict(valid, source="zip")
    assert validate_record(broken)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(broken, DATASET_SCHEMA)

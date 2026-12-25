"""End-to-end CLI tests for the source layer: OCR only where needed."""

import json
from pathlib import Path

import google.genai as genai_new
import pytest
from bookminer import cli
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from tests.test_sources import build, make_scanned_pdf


class _Usage:
    total_token_count = 42


class _Response:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = _Usage()


def fake_ocr_answer(image):
    width, height = image.size
    return (
        f"## OCR page\n\nRecognized text {width}x{height}. "
        "Long enough paragraph so the page is not treated as empty. " * 2
    )


class FakeGenaiModels:
    def generate_content(self, *, model, contents, config=None):
        _, image = contents
        return _Response(fake_ocr_answer(image))


class FakeGenaiClient:
    def __init__(self, *args, **kwargs):
        self.models = FakeGenaiModels()


class NoApiClient:
    def __init__(self, *args, **kwargs):
        raise AssertionError("OCR engine must not be used for text sources")


@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.setattr(genai_new, "Client", NoApiClient, raising=False)
    for key in ("GEMINI_API_KEY", "GROK_API_KEY", "BOOKMINER_ENGINE", "BOOKMINER_MODEL",
                "BOOKMINER_BASE_URL", "BOOKMINER_BASE_DIR"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def fake_gemini(monkeypatch):
    monkeypatch.setattr(genai_new, "Client", FakeGenaiClient, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")


def make_workdir(root: Path) -> Path:
    (root / "input").mkdir(parents=True)
    return root


def run_cli(work: Path, *args) -> int:
    return cli.main(["run", "b", "--base-dir", str(work), *args])


# ----------------------------------------------------------------------------- no OCR, no key

@pytest.mark.parametrize("name", ["pdf", "epub", "docx", "txt", "md", "html"])
def test_text_sources_run_without_api_key(tmp_path, no_api_key, name):
    work = make_workdir(tmp_path)
    source = build(name, work / "input")

    assert run_cli(work) == 0

    output = (work / "output" / "b.md").read_text(encoding="utf-8")
    assert "<!-- PAGE 0001" in output
    assert source.exists()

    checkpoint = json.loads((work / "checkpoints" / "b_checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["total_tokens"] == 0
    assert checkpoint["results"][0]["tokens_used"] == 0


def test_text_pdf_markdown_contains_source_text(tmp_path, no_api_key):
    work = make_workdir(tmp_path)
    source = work / "input" / "book.pdf"
    c = canvas.Canvas(str(source), pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 720, "Native PDF text survives the pipeline without any OCR call.")
    c.save()

    assert run_cli(work) == 0
    output = (work / "output" / "b.md").read_text(encoding="utf-8")
    assert "Native PDF text survives" in output


# ----------------------------------------------------------------------------- OCR where needed

def test_scanned_pdf_is_sent_to_ocr(tmp_path, fake_gemini):
    work = make_workdir(tmp_path)
    image = work / "scan.png"
    Image.new("RGB", (800, 1000), "white").save(image)
    make_scanned_pdf(work / "input" / "book.pdf", image)

    assert run_cli(work) == 0

    output = (work / "output" / "b.md").read_text(encoding="utf-8")
    assert "Recognized text" in output
    checkpoint = json.loads((work / "checkpoints" / "b_checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["total_tokens"] == 42
    assert checkpoint["results"][0]["tokens_used"] == 42


def test_images_still_go_to_ocr(tmp_path, fake_gemini):
    work = make_workdir(tmp_path)
    Image.new("RGB", (600, 400), "white").save(work / "input" / "page_1.jpg")

    assert run_cli(work) == 0
    assert "Recognized text" in (work / "output" / "b.md").read_text(encoding="utf-8")


def test_input_flag_points_to_single_file(tmp_path, no_api_key):
    work = make_workdir(tmp_path)
    source = build("docx", tmp_path / "elsewhere")

    assert run_cli(work, "--input", str(source)) == 0
    output = (work / "output" / "b.md").read_text(encoding="utf-8")
    assert "# Chapter One" in output

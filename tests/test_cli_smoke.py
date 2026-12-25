"""Smoke tests for the `bookminer` CLI and equivalence with legacy scanner.py.

No network: google.genai.Client is replaced by a deterministic fake,
so old scanner.py and the new package see identical "OCR" answers.
"""

import asyncio
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import google.genai as genai_new
import pytest
from bookminer import cli
from bookminer.models import BookProgress
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?")
QUALITY_RE = re.compile(r" quality=(?:clean|partial|short|garbage)")
CLEANUP_HEADER_RE = re.compile(
    r"^(?:clean_pages|partial_pages|short_pages|garbage_pages|dropped_pages|cleanup_policy):.*\n",
    re.MULTILINE,
)
CAPTION_RE = re.compile(r"^(?:Фото:|Кадр из|Photo:|Still from).*\n?", re.MULTILINE)


def load_legacy_scanner():
    target = REPO / "scanner.py"
    if not target.exists():
        pytest.skip("legacy scanner.py is not present in this distribution")
    spec = importlib.util.spec_from_file_location("legacy_scanner", target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Usage:
    total_token_count = 123


class _Response:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = _Usage()


def fake_ocr_answer(prompt, img):
    w, h = img.size
    n = w // 100
    ctx = "with-context" if "CONTEXT:" in prompt else "no-context"
    body = (f"## Глава {n}\n\nЭто текст страницы номер {n}, размер {w}x{h}, {ctx}. "
            "Длинный абзац, чтобы ContentCleaner не выбросил страницу как короткую. " * 3)
    if '"page_num"' in prompt:
        body = '{"page_num": %d, "confidence": "high"}\n---\n%s' % (n + 10, body)
    return body


class FakeGenaiModels:
    def generate_content(self, *, model, contents, config=None):
        prompt, img = contents
        return _Response(fake_ocr_answer(prompt, img))


class FakeGenaiClient:
    """New google-genai SDK client fake."""

    def __init__(self, *args, **kwargs):
        self.models = FakeGenaiModels()


@pytest.fixture
def fake_gemini(monkeypatch):
    monkeypatch.setattr(genai_new, "Client", FakeGenaiClient, raising=False)
    for k in ("BOOKMINER_ENGINE", "BOOKMINER_MODEL", "BOOKMINER_BASE_URL", "BOOKMINER_BASE_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")


def make_workdir(root: Path) -> Path:
    (root / "input").mkdir(parents=True)
    for i, w in enumerate((300, 500, 400), start=1):
        Image.new("RGB", (w, 200), "white").save(root / "input" / f"page_{i}.jpg")
    return root


def normalize(md: str) -> str:
    md = TS_RE.sub("<TS>", md)
    md = CLEANUP_HEADER_RE.sub("", md)
    md = QUALITY_RE.sub("", md)
    md = CAPTION_RE.sub("", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return "\n".join(line.rstrip() for line in md.split("\n"))


# ----------------------------------------------------------------------------- CLI parsing

def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    assert "run" in capsys.readouterr().out


def test_console_script_help():
    out = subprocess.run(
        [sys.executable, "-m", "bookminer", "--help"],
        cwd=REPO, capture_output=True, text=True,
    )
    assert out.returncode == 0
    assert "regenerate" in out.stdout


@pytest.mark.parametrize("argv,command", [
    (["my_book"], "run"),
    (["my_book", "--translate", "--export-pdf"], "run"),
    (["my_book", "--pdf-only"], "pdf"),
    (["my_book", "--translate-only", "--export-pdf"], "translate"),
    (["my_book", "--regenerate"], "regenerate"),
    (["--no-resume"], "run"),
])
def test_legacy_syntax(argv, command):
    args = cli.parse_args(argv)
    assert args.legacy and args.command == command


def test_legacy_model_is_provider():
    args = cli.parse_args(["my_book", "--model", "grok", "--reorder"])
    assert args.engine == "grok" and args.model is None and args.reorder


def test_new_syntax():
    args = cli.parse_args(["run", "b1", "--engine", "gemini", "--model", "gemini-2.5-pro", "--detect-pages"])
    assert not args.legacy and args.command == "run"
    assert (args.book_id, args.engine, args.model, args.detect_pages) == ("b1", "gemini", "gemini-2.5-pro", True)


def test_cleanup_flags_parsed():
    args = cli.parse_args(["run", "b1", "--keep-flags", "clean,garbage", "--min-chars", "300", "--no-dedupe"])
    policy = cli._cleanup_policy(args)
    assert policy.keep_names() == ["clean", "garbage"]
    assert policy.min_chars == 300 and not policy.dedupe


def test_legacy_cleanup_flags_parsed():
    args = cli.parse_args(["b1", "--keep-flags", "short", "--min-chars", "50"])
    policy = cli._cleanup_policy(args)
    assert policy.keep_names() == ["short"] and policy.min_chars == 50


# ----------------------------------------------------------------------------- equivalence with scanner.py

@pytest.mark.parametrize("detect_pages", [False, True])
def test_run_matches_legacy_scanner(tmp_path, fake_gemini, detect_pages):
    legacy = load_legacy_scanner()
    old_dir = make_workdir(tmp_path / "old")
    new_dir = make_workdir(tmp_path / "new")

    old = legacy.BookScanner("k", old_dir, provider="gemini")
    old_md = asyncio.run(old.scan_book("b", detect_pages=detect_pages))

    flags = ["--detect-pages"] if detect_pages else []
    rc = cli.main(["run", "b", "--base-dir", str(new_dir), *flags])
    assert rc == 0
    new_md = new_dir / "output" / "b.md"

    assert normalize(new_md.read_text(encoding="utf-8")) == normalize(old_md.read_text(encoding="utf-8"))
    old_cp = json.loads((old_dir / "checkpoints" / "b_checkpoint.json").read_text(encoding="utf-8"))
    new_cp = json.loads((new_dir / "checkpoints" / "b_checkpoint.json").read_text(encoding="utf-8"))
    assert set(old_cp) == set(new_cp)
    assert [p["text"] for p in old_cp["results"]] == [p["text"] for p in new_cp["results"]]


def test_legacy_syntax_run(tmp_path, fake_gemini):
    work = make_workdir(tmp_path)
    assert cli.main(["b", "--base-dir", str(work)]) == 0
    assert (work / "output" / "b.md").exists()


def test_resume_from_checkpoint_made_by_scanner(tmp_path, fake_gemini, monkeypatch):
    """Checkpoint written by old scanner.py is resumed by the package without re-OCR."""
    legacy = load_legacy_scanner()
    work = make_workdir(tmp_path)
    asyncio.run(legacy.BookScanner("k", work).scan_book("b"))
    old_md = (work / "output" / "b.md").read_text(encoding="utf-8")

    def boom(*a, **kw):
        raise AssertionError("OCR must not be called on resume")
    monkeypatch.setattr(FakeGenaiModels, "generate_content", boom)
    assert cli.main(["run", "b", "--base-dir", str(work)]) == 0
    assert normalize((work / "output" / "b.md").read_text(encoding="utf-8")) == normalize(old_md)


def test_old_checkpoint_fixture_regenerates_like_scanner(tmp_path):
    legacy = load_legacy_scanner()
    cp = FIXTURES / "legacy_book_checkpoint.json"
    data = json.loads(cp.read_text(encoding="utf-8"))
    assert isinstance(BookProgress(**data), BookProgress)

    import logging
    log = logging.getLogger("t")
    old_out = tmp_path / "old.md"
    legacy.BookScanner._write_output(object.__new__(type("T", (), {})), legacy.BookProgress(**data), old_out, log)

    (tmp_path / "checkpoints").mkdir()
    shutil.copy(cp, tmp_path / "checkpoints" / "legacy_book_checkpoint.json")
    assert cli.main(["regenerate", "legacy_book", "--base-dir", str(tmp_path)]) == 0
    assert normalize((tmp_path / "output" / "legacy_book.md").read_text(encoding="utf-8")) == normalize(old_out.read_text(encoding="utf-8"))


def test_pdf_export(tmp_path, fake_gemini):
    pytest.importorskip("reportlab")
    work = make_workdir(tmp_path)
    assert cli.main(["run", "b", "--base-dir", str(work), "--export-pdf"]) == 0
    assert (work / "output" / "b.pdf").stat().st_size > 1000


def test_pdf_from_checkpoint(tmp_path):
    pytest.importorskip("reportlab")
    from bookminer.export import PDFExporter

    pdf = PDFExporter(tmp_path).export_from_checkpoint(FIXTURES / "legacy_book_checkpoint.json")
    assert pdf.exists() and pdf.stat().st_size > 1000


# ----------------------------------------------------------------------------- run-mode errors

def test_unknown_engine_is_rejected(tmp_path):
    work = make_workdir(tmp_path)
    assert cli.main(["run", "b", "--base-dir", str(work), "--engine", "nope"]) == 2


def test_dataset_only_and_pdf_only_are_exclusive(tmp_path):
    work = make_workdir(tmp_path)
    assert cli.main(
        ["run", "b", "--base-dir", str(work), "--dataset-only", "--pdf-only"]
    ) == 2


def test_missing_key_for_remote_engine(tmp_path, monkeypatch):
    work = make_workdir(tmp_path)
    for key in ("BOOKMINER_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GROK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert cli.main(["run", "b", "--base-dir", str(work), "--engine", "openai"]) == 1

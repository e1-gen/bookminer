"""Fast cold-audit regression tests for the public repository.

These tests are intentionally lightweight and offline: they check metadata,
documentation drift, CLI help without optional SDKs, key isolation for
translation, and a couple of edge-case regressions.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from bookminer import cli
from bookminer.cleanup.markdown import normalize_markdown
from bookminer.config import load_settings
from bookminer.pipeline import PageOrderAnalyzer

REPO = Path(__file__).resolve().parent.parent


def _run_cli(args, tmp_path):
    env = os.environ.copy()
    env["BOOKMINER_BASE_DIR"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "bookminer", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_repository_hygiene_is_clean():
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "check_repo_hygiene.py"),
         "--root", str(REPO)],
        cwd=REPO, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Repository hygiene: clean" in result.stdout


def test_license_and_intended_use_metadata():
    license_text = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Ihor Butenko (e1-gen)" in license_text
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "personal digitization" in readme.lower()
    assert "100% synthetic" in readme
    assert "CC0-1.0" in readme
    assert not (REPO / ("PUBLISH" + "ING.md")).exists()
    assert "source_page_no" not in json.loads(
        (REPO / "bookminer" / "export" / "dataset.schema.json").read_text(encoding="utf-8")
    )["properties"]


@pytest.mark.parametrize("argv", [
    ["--help"],
    ["run", "--help"],
    ["translate", "--help"],
    ["pdf", "--help"],
    ["regenerate", "--help"],
])
def test_cli_help_works_without_google_generativeai(tmp_path, argv):
    result = _run_cli(argv, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_translation_uses_gemini_key_not_ocr_provider_key(tmp_path, monkeypatch):
    genai_new = pytest.importorskip("google.genai")
    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config=None):
            class Response:
                text = "English translation of the document."
            return Response()

    class FakeClient:
        def __init__(self, *args, **kwargs):
            captured["api_key"] = kwargs.get("api_key") or (args[0] if args else None)
            self.models = FakeModels()

    monkeypatch.setattr(genai_new, "Client", FakeClient, raising=False)
    for key in ("BOOKMINER_API_KEY", "BOOKMINER_ENGINE", "BOOKMINER_MODEL",
                "BOOKMINER_BASE_URL", "BOOKMINER_MODE", "BOOKMINER_BASE_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "sample.txt").write_text(
        "Это длинный русский текст для проверки перевода без OCR. " * 5,
        encoding="utf-8",
    )

    assert cli.main(["run", "b", "--base-dir", str(tmp_path),
                     "--engine", "openai", "--translate"]) == 0
    assert captured.get("api_key") == "test-gemini-key"
    assert (tmp_path / "output" / "b_en.md").exists()


def test_markdown_headings_keep_csharp_and_strip_closing_hashes():
    assert normalize_markdown("# C#") == "# C#"
    assert normalize_markdown("## Глава ##") == "## Глава"
    assert normalize_markdown("##Глава") == "## Глава"


def test_page_order_conflict_eof_keeps_original_order(monkeypatch):
    results = [
        {"page_number": 1, "status": "success", "detected_page_num": 7,
         "page_num_confidence": "high", "filename": "1.jpg"},
        {"page_number": 2, "status": "success", "detected_page_num": 7,
         "page_num_confidence": "low", "filename": "2.jpg"},
    ]
    analyzer = PageOrderAnalyzer(results, logging.getLogger("cold-audit"))
    analyzer.analyze()
    assert analyzer.conflicts

    def raise_eof(_prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    assert analyzer.resolve_conflicts_interactive() == {}
    assert analyzer.analyze()["suggested_order"]
    assert analyzer.analyze()["detected"]


def test_invalid_numeric_environment_values_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKMINER_MAX_CONCURRENT", "0")
    with pytest.raises(ValueError, match="BOOKMINER_MAX_CONCURRENT"):
        load_settings(tmp_path)
    monkeypatch.delenv("BOOKMINER_MAX_CONCURRENT")
    monkeypatch.setenv("BOOKMINER_TIMEOUT", "0")
    with pytest.raises(ValueError, match="BOOKMINER_TIMEOUT"):
        load_settings(tmp_path)

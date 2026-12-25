"""Offline tests for google-genai helpers, Gemini engine edges and translation."""

import asyncio
import builtins
from pathlib import Path
from types import SimpleNamespace

import pytest
from bookminer import translate
from bookminer.engines.base import EngineError
from bookminer.engines.gemini import GeminiEngine
from bookminer.genai_client import create_genai_client
from bookminer.translate import BookTranslator


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self._lock = __import__("threading").Lock()

    def generate_content(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            item = self.responses.pop(0) if self.responses else "English fallback text."
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(text=item)


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


# --------------------------------------------------------------------------- genai client

def test_create_genai_client_without_and_with_timeout(monkeypatch):
    captured = []

    class FakeSdkClient:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    import google.genai as genai_sdk
    monkeypatch.setattr(genai_sdk, "Client", FakeSdkClient)
    create_genai_client("plain-key")
    create_genai_client("timed-key", timeout_seconds=1.5)
    assert captured[0] == {"api_key": "plain-key"}
    assert captured[1]["api_key"] == "timed-key"
    assert "http_options" in captured[1]
    assert captured[1]["http_options"].timeout == 1500


def test_gemini_client_property_paths(monkeypatch):
    sentinel = object()
    calls = []

    def fake_factory(api_key, timeout_seconds=None):
        calls.append((api_key, timeout_seconds))
        return sentinel

    monkeypatch.setattr("bookminer.engines.gemini.create_genai_client", fake_factory)
    engine = GeminiEngine(api_key="key", timeout=2.5)
    assert engine.client is sentinel
    assert engine.client is sentinel
    assert calls == [("key", 2.5)]

    with pytest.raises(EngineError, match="GEMINI_API_KEY"):
        _ = GeminiEngine(api_key=None).client

    def fail_factory(*args, **kwargs):
        raise RuntimeError("no sdk")

    monkeypatch.setattr("bookminer.engines.gemini.create_genai_client", fail_factory)
    with pytest.raises(EngineError, match="google-genai package is required"):
        _ = GeminiEngine(api_key="key").client


def test_gemini_request_config_fallback_and_raw_response_edges(monkeypatch):
    engine = GeminiEngine(api_key="key")
    assert engine._request_config() is not None

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "google.genai":
            raise ImportError("no sdk")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert engine._request_config() == {
        "temperature": engine.temperature,
        "max_output_tokens": engine.max_output_tokens,
    }
    monkeypatch.setattr(builtins, "__import__", original_import)

    response = engine._raw_response(SimpleNamespace(
        text="hello", usage_metadata=None, finish_reason="STOP"))
    assert response.text == "hello"
    assert response.input_tokens is None
    assert response.extra == {"finish_reason": "STOP"}

    with pytest.raises(EngineError, match="returned no text"):
        engine._raw_response(SimpleNamespace())
    with pytest.raises(EngineError, match="empty response"):
        engine._raw_response(SimpleNamespace(text="   "))
    with pytest.raises(EngineError, match="empty response"):
        engine._raw_response(SimpleNamespace(text=""))


def test_gemini_request_times_out():
    class SlowModels:
        def generate_content(self, **kwargs):
            __import__("time").sleep(0.05)
            return SimpleNamespace(text="late")

    client = SimpleNamespace(models=SlowModels())
    engine = GeminiEngine(api_key="key", client=client, timeout=0.005)
    with pytest.raises(EngineError, match="timed out"):
        asyncio.run(engine._request_text("image", "prompt"))


# --------------------------------------------------------------------------- translation

def test_translator_lazy_client_and_error(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(translate, "create_genai_client", lambda key: sentinel)
    translator = BookTranslator("key", Path("/tmp"))
    assert translator.client is sentinel

    def fail(key):
        raise RuntimeError("missing")

    monkeypatch.setattr(translate, "create_genai_client", fail)
    with pytest.raises(RuntimeError, match="google-genai is required for translation"):
        _ = BookTranslator("key", Path("/tmp")).client


def test_translate_helpers_cover_unmatched_frontmatter_and_missing_page():
    assert translate._split_frontmatter("---\nno closing delimiter") == (
        "", "---\nno closing delimiter")
    translator = BookTranslator("k", Path("/tmp"))
    assert translator._reconstruct_pages(
        [("<!-- PAGE 1 -->", "one"), ("<!-- PAGE 2 -->", "two")], {1: "one"}
    ) == "\n<!-- PAGE 1 -->\none\n"


def test_translation_config_fallback(monkeypatch):
    monkeypatch.setattr(translate, "types", None, raising=False)
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "google.genai":
            raise ImportError("no sdk")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert translate._translation_config(2) == {"temperature": 0.5}


def test_translate_chunk_success_and_retries(monkeypatch, capsys):
    monkeypatch.setattr(translate, "BASE_RETRY_DELAY", 0)
    fake = FakeClient(["English output."])
    translator = BookTranslator("key", Path("/tmp"), client=fake)
    assert asyncio.run(translator.translate_chunk("Русский текст", 3)) == (
        3, "English output.")
    assert fake.models.calls[0]["model"] == translate.MODEL_NAME_TRANSLATION

    fake = FakeClient(["Всё ещё русский", "Now English."])
    translator = BookTranslator("key", Path("/tmp"), client=fake)
    assert asyncio.run(translator.translate_chunk("Русский текст", 4)) == (
        4, "Now English.")
    assert len(fake.models.calls) == 2
    assert "Cyrillic" in capsys.readouterr().out

    fake = FakeClient(["Русский один", "Русский два"])
    translator = BookTranslator("key", Path("/tmp"), client=fake)
    monkeypatch.setattr(translate, "MAX_RETRIES", 2)
    chunk, text = asyncio.run(translator.translate_chunk("Русский текст", 5))
    assert chunk == 5 and text == "Русский два"
    assert "Could not fully translate" in capsys.readouterr().out

    fake = FakeClient([RuntimeError("boom"), "Recovered English."])
    translator = BookTranslator("key", Path("/tmp"), client=fake)
    assert asyncio.run(translator.translate_chunk("Русский текст", 6)) == (
        6, "Recovered English.")

    fake = FakeClient([RuntimeError("boom"), RuntimeError("boom")])
    translator = BookTranslator("key", Path("/tmp"), client=fake)
    chunk, text = asyncio.run(translator.translate_chunk("Русский текст", 7))
    assert chunk == 7 and text.startswith("[TRANSLATION FAILED: boom]")
    assert "Русский текст" in text


def test_translate_markdown_without_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(translate, "BASE_RETRY_DELAY", 0)
    source = tmp_path / "book.md"
    source.write_text("Русский текст без маркеров.", encoding="utf-8")
    translator = BookTranslator("key", tmp_path / "out",
                                client=FakeClient(["English body."]))
    output = asyncio.run(translator.translate_markdown(source))
    assert output == tmp_path / "out" / "book_en.md"
    assert output.read_text(encoding="utf-8") == "\nEnglish body."


def test_translate_markdown_pages_resume_and_frontmatter(tmp_path, monkeypatch):
    monkeypatch.setattr(translate, "BASE_RETRY_DELAY", 0)
    source = tmp_path / "book.md"
    pages = "\n".join(
        f"<!-- PAGE {i:03d} -->\nРусская страница {i}."
        for i in range(1, 8)
    )
    source.write_text(f"---\ntitle: Книга\n---\n{pages}", encoding="utf-8")
    output = tmp_path / "book_en.md"
    output.write_text(
        "---\ntitle: Book\n---\n"
        "<!-- PAGE 001 -->\nExisting English page.\n"
        "<!-- PAGE 002 -->\nВторая страница\n"
        "<!-- PAGE 003 -->\n[TRANSLATION FAILED: x]\nold\n",
        encoding="utf-8",
    )
    fake = FakeClient([])
    translator = BookTranslator("key", tmp_path, client=fake)
    result = asyncio.run(translator.translate_markdown(source, output))
    text = result.read_text(encoding="utf-8")
    assert result == output
    assert text.startswith("---\ntitle: Книга\n---\n")
    assert "Existing English page." in text
    assert len(fake.models.calls) == 6  # pages 2 and 4-7; page 3 failed marker retried


def test_translate_markdown_all_pages_already_translated(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(translate, "BASE_RETRY_DELAY", 0)
    source = tmp_path / "book.md"
    source.write_text("<!-- PAGE 001 -->\nРусский текст\n", encoding="utf-8")
    output = tmp_path / "book_en.md"
    output.write_text("<!-- PAGE 001 -->\nExisting English.\n", encoding="utf-8")
    fake = FakeClient([])
    translator = BookTranslator("key", tmp_path, client=fake)
    result = asyncio.run(translator.translate_markdown(source, output))
    assert result == output
    assert fake.models.calls == []
    assert "All pages already translated!" in capsys.readouterr().out

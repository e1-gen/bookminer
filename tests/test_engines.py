"""Unit tests for the OCR engine abstraction.

No network: provider clients are injected fakes. Covers factory, spread/markdown
parsing, token/cost meta, retries/429, local model discovery and pipeline
fail-safety (page failed + checkpoint saved).
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from bookminer import cli
from bookminer.engines import (
    EngineError,
    GeminiEngine,
    LocalQwenEngine,
    MockEngine,
    OpenAICompatibleEngine,
    create_engine,
    parse_spread_response,
)
from bookminer.engines.gemini import GeminiEngine as GeminiEngineDirect
from bookminer.models import Page
from PIL import Image

# --------------------------------------------------------------------------- fakes

def make_image(path: Path, size=(600, 400)) -> Path:
    Image.new("RGB", size, "white").save(path)
    return path


def ok_response(text, *, prompt=1000, completion=500):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=text),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeOpenAIClient:
    def __init__(self, responses, models=None):
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(
            data=[SimpleNamespace(id=name) for name in (models or [])]
        ))


class FakeGeminiClient:
    def __init__(self, text):
        self.models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
            text=text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=700,
                candidates_token_count=300,
                total_token_count=1000,
            ),
        ))


# --------------------------------------------------------------------------- factory

def test_factory_creates_each_engine():
    assert isinstance(create_engine("gemini", api_key="k"), GeminiEngine)
    assert isinstance(create_engine("local"), LocalQwenEngine)
    assert isinstance(create_engine("openai", api_key="k", base_url="http://api/v1",
                                    model="vision-model"), OpenAICompatibleEngine)
    assert isinstance(create_engine("dashscope", api_key="k", model="qwen3-vl-plus"),
                      OpenAICompatibleEngine)
    mock = create_engine("mock")
    assert isinstance(mock, MockEngine)
    assert mock.model == "mock-vl"


def test_factory_aliases_and_unknown():
    assert isinstance(create_engine("qwen-local"), LocalQwenEngine)
    assert isinstance(create_engine("vllm"), LocalQwenEngine)
    assert isinstance(create_engine("openai-compatible", api_key="k",
                                    base_url="http://api/v1", model="m"),
                      OpenAICompatibleEngine)
    with pytest.raises(ValueError, match="Unknown OCR engine"):
        create_engine("does-not-exist")


def test_factory_rejects_bad_mode():
    with pytest.raises(ValueError, match="mode must be"):
        create_engine("mock", mode="triple")


def test_factory_reads_engine_from_env(monkeypatch):
    monkeypatch.setenv("BOOKMINER_ENGINE", "qwen-local")
    assert isinstance(create_engine(), LocalQwenEngine)


# --------------------------------------------------------------------------- parsing

def test_parse_spread_response_json_array():
    text = """
```json
[
  {"page_no": 12, "side": "left", "type": "text", "markdown": "# Left\\n\\nText $x^2$"},
  {"page_no": 13, "side": "right", "type": "table", "markdown": "| a | b |"}
]
```
"""
    pages = parse_spread_response(text)
    assert [p.page_no for p in pages] == [12, 13]
    assert [p.side for p in pages] == ["left", "right"]
    assert "x^2" in pages[0].markdown
    assert pages[1].meta["type"] == "table"


def test_parse_spread_response_single_object_and_side_defaults():
    pages = parse_spread_response('{"page_no": 5, "markdown": "Only page"}')
    assert len(pages) == 1
    assert pages[0].page_no == 5


def test_parse_spread_response_falls_back_to_markdown():
    pages = parse_spread_response("Просто markdown без JSON")
    assert len(pages) == 1
    assert pages[0].markdown == "Просто markdown без JSON"
    assert "parse_warning" in pages[0].meta


def test_parse_spread_response_skips_empty_pages():
    pages = parse_spread_response(
        '[{"page_no": 1, "markdown": ""}, {"page_no": 2, "markdown": "Text"}]'
    )
    assert len(pages) == 1 and pages[0].page_no == 2


# --------------------------------------------------------------------------- OpenAI-compatible

def test_openai_engine_returns_markdown_tokens_and_cost(tmp_path):
    image = make_image(tmp_path / "page.jpg")
    client = FakeOpenAIClient([ok_response("## OCR\n\nRecognized text")])
    engine = OpenAICompatibleEngine(
        api_key="k", base_url="http://fake/v1", model="qwen3-vl-plus",
        client=client, max_retries=1,
    )

    result = asyncio.run(engine.recognize(image, page_num=7))

    assert result.markdown == "## OCR\n\nRecognized text"
    assert result.meta.engine == "openai"
    assert result.meta.model == "qwen3-vl-plus"
    assert (result.meta.input_tokens, result.meta.output_tokens) == (1000, 500)
    assert result.meta.total_tokens == 1500
    assert result.meta.cost_usd == pytest.approx(0.001)
    assert result.meta.attempts == 1
    assert client.chat.completions.calls[0]["model"] == "qwen3-vl-plus"


def test_openai_engine_detects_page_number(tmp_path):
    image = make_image(tmp_path / "page.jpg")
    client = FakeOpenAIClient([
        ok_response('{"page_num": 42, "confidence": "high"}\n---\nBody text')
    ])
    engine = OpenAICompatibleEngine(
        api_key="k", base_url="http://fake/v1", model="m", client=client,
        detect_pages=True, max_retries=1,
    )

    result = asyncio.run(engine.recognize(image))

    assert result.meta.detected_page_num == 42
    assert result.meta.page_num_confidence == "high"
    assert result.markdown == "Body text"


def test_openai_engine_retries_rate_limit_then_succeeds(tmp_path):
    image = make_image(tmp_path / "page.jpg")
    rate_limit = EngineError("429 rate limit", status_code=429)
    client = FakeOpenAIClient([rate_limit, ok_response("Recovered")])
    engine = OpenAICompatibleEngine(
        api_key="k", base_url="http://fake/v1", model="m", client=client,
        max_retries=2, base_retry_delay=0,
    )

    result = asyncio.run(engine.recognize(image))

    assert result.markdown == "Recovered"
    assert result.meta.attempts == 2
    assert len(client.chat.completions.calls) == 2


def test_openai_engine_raises_engine_error_after_retries(tmp_path):
    image = make_image(tmp_path / "page.jpg")
    client = FakeOpenAIClient([RuntimeError("boom"), RuntimeError("boom")])
    engine = OpenAICompatibleEngine(
        api_key="k", base_url="http://fake/v1", model="m", client=client,
        max_retries=2, base_retry_delay=0,
    )

    with pytest.raises(EngineError, match="after 2 attempt"):
        asyncio.run(engine.recognize(image))


def test_openai_engine_spread_mode(tmp_path):
    image = make_image(tmp_path / "spread.jpg")
    body = json.dumps([
        {"page_no": 10, "side": "left", "markdown": "Left text"},
        {"page_no": 11, "side": "right", "markdown": "Right text"},
    ])
    client = FakeOpenAIClient([ok_response(body)])
    engine = OpenAICompatibleEngine(
        api_key="k", base_url="http://fake/v1", model="m", client=client, mode="spread",
    )

    result = asyncio.run(engine.recognize(image))

    assert "Left text" in result.markdown and "Right text" in result.markdown
    assert result.meta.detected_page_num == 10
    assert len(result.pages) == 2
    assert result.meta.extra["pages"][1]["side"] == "right"


# --------------------------------------------------------------------------- local Qwen

def test_local_engine_auto_discovers_model_and_reports_zero_cost(tmp_path):
    image = make_image(tmp_path / "page.jpg")
    client = FakeOpenAIClient(
        [ok_response("Local OCR")],
        models=["text-only-7b", "qwen3-vl-8b-thinking", "qwen3-vl-8b-instruct"],
    )
    engine = LocalQwenEngine(base_url="http://fake/v1", client=client, max_retries=1)
    assert engine.max_concurrent == 1

    result = asyncio.run(engine.recognize(image))

    assert engine.model == "qwen3-vl-8b-instruct"
    assert result.meta.model == "qwen3-vl-8b-instruct"
    assert result.meta.cost_usd == 0.0
    assert "Local endpoint" in result.meta.cost_note


def test_local_engine_without_vision_model_raises(tmp_path):
    image = make_image(tmp_path / "page.jpg")
    client = FakeOpenAIClient([], models=["text-only-7b"])
    engine = LocalQwenEngine(base_url="http://fake/v1", client=client, max_retries=1)

    with pytest.raises(EngineError, match="No vision model"):
        asyncio.run(engine.recognize(image))


# --------------------------------------------------------------------------- Gemini

def test_gemini_engine_injected_client(tmp_path):
    image = make_image(tmp_path / "page.jpg")
    engine = GeminiEngineDirect(
        api_key="k", client=FakeGeminiClient("Gemini text"), max_retries=1,
        model="gemini-test",
    )

    result = asyncio.run(engine.recognize(image))

    assert result.markdown == "Gemini text"
    assert result.meta.engine == "gemini"
    assert result.meta.total_tokens == 1000
    assert result.meta.input_tokens == 700


def test_engine_accepts_page_without_ocr():
    page = Page(page_no=3, source_format="pdf", markdown="Ready text")
    engine = MockEngine()
    result = asyncio.run(engine.recognize(page))
    assert result.markdown == "Ready text"
    assert result.meta.called_api is False
    assert result.meta.total_tokens == 0


# --------------------------------------------------------------------------- pipeline fail-safety

def test_provider_error_marks_page_failed_and_saves_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "input").mkdir()
    make_image(tmp_path / "input" / "page_1.jpg")

    monkeypatch.setenv("BOOKMINER_ENGINE", "mock")
    monkeypatch.setenv("BOOKMINER_MOCK_FAIL_TIMES", "99")
    monkeypatch.setenv("BOOKMINER_MAX_RETRIES", "2")
    for key in ("GEMINI_API_KEY", "GROK_API_KEY", "BOOKMINER_MODEL", "BOOKMINER_BASE_URL"):
        monkeypatch.delenv(key, raising=False)

    assert cli.main(["run", "b", "--base-dir", str(tmp_path)]) == 0

    checkpoint = json.loads(
        (tmp_path / "checkpoints" / "b_checkpoint.json").read_text(encoding="utf-8")
    )
    assert checkpoint["processed_pages"] == 0
    assert checkpoint["results"][0]["status"] == "error"
    assert "mock provider error" in checkpoint["results"][0]["error"]
    assert (tmp_path / "output" / "b.md").exists()

    # Следующий запуск резюмится и обрабатывает только failed-страницу.
    monkeypatch.setenv("BOOKMINER_MOCK_FAIL_TIMES", "0")
    assert cli.main(["run", "b", "--base-dir", str(tmp_path)]) == 0
    checkpoint = json.loads(
        (tmp_path / "checkpoints" / "b_checkpoint.json").read_text(encoding="utf-8")
    )
    assert checkpoint["processed_pages"] == 1
    assert [r["status"] for r in checkpoint["results"]] == ["error", "success"]


def test_mock_engine_no_key(tmp_path, monkeypatch):
    (tmp_path / "input").mkdir()
    make_image(tmp_path / "input" / "page_1.jpg")
    monkeypatch.setenv("BOOKMINER_ENGINE", "mock")
    for key in ("GEMINI_API_KEY", "GROK_API_KEY", "BOOKMINER_MODEL", "BOOKMINER_BASE_URL"):
        monkeypatch.delenv(key, raising=False)

    assert cli.main(["run", "b", "--base-dir", str(tmp_path)]) == 0
    output = (tmp_path / "output" / "b.md").read_text(encoding="utf-8")
    assert "Mock page 1" in output


def test_spread_mode_through_cli(tmp_path, monkeypatch):
    (tmp_path / "input").mkdir()
    make_image(tmp_path / "input" / "spread.jpg")
    monkeypatch.setenv("BOOKMINER_ENGINE", "mock")
    monkeypatch.setenv("BOOKMINER_MODE", "spread")
    for key in ("GEMINI_API_KEY", "GROK_API_KEY", "BOOKMINER_MODEL", "BOOKMINER_BASE_URL"):
        monkeypatch.delenv(key, raising=False)

    assert cli.main(["run", "b", "--base-dir", str(tmp_path)]) == 0
    output = (tmp_path / "output" / "b.md").read_text(encoding="utf-8")
    assert "Mock left page 1" in output
    assert "Mock right page 1" in output
    assert "<!-- SPREAD left" in output and "<!-- SPREAD right" in output


def test_effective_model_from_checkpoint_is_used_in_manifest(tmp_path):
    from bookminer.config import Settings
    from bookminer.models import BookProgress

    settings = Settings(base_dir=tmp_path, engine="local")
    progress = BookProgress(
        book_id="b", total_pages=1, processed_pages=1, last_page=1,
        start_time="", last_update="", total_tokens=10,
        results=[{"engine": "local", "model": "auto-found-vl", "status": "success"}],
    )
    cli._apply_effective_model(settings, progress)
    assert settings.model == "auto-found-vl"

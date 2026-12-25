"""Config/.env tests: parsing, permissions and validated settings."""


import pytest
from bookminer import config

ENV_KEYS = (
    "BOOKMINER_ENGINE", "BOOKMINER_MODE", "BOOKMINER_TIMEOUT",
    "BOOKMINER_MAX_RETRIES", "BOOKMINER_MAX_CONCURRENT",
    "BOOKMINER_MAX_OUTPUT_TOKENS", "BOOKMINER_MODEL", "BOOKMINER_BASE_URL",
    "BOOKMINER_TRANSLATION_MODEL", "BOOKMINER_API_KEY", "BOOKMINER_BASE_DIR",
    "GEMINI_API_KEY", "GROK_API_KEY", "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY", "OPENROUTER_API_KEY",
)


def clear_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_load_dotenv_parses_quotes_comments_and_blank(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n\nA=plain\nB='single'\nC=\"double\"\nD=not a pair\n=x\n",
        encoding="utf-8",
    )
    values = config.load_dotenv(env_file)
    assert values == {"A": "plain", "B": "single", "C": "double",
                      "D": "not a pair", "": "x"}
    assert config.load_dotenv(tmp_path / "missing.env") == {}


def test_save_api_key_updates_existing_and_sets_permissions(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("A=1\nGEMINI_API_KEY=old\nB=2", encoding="utf-8")
    config.save_api_key_to_env(env_file, "new-key")
    text = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=new-key\n" in text
    assert "GEMINI_API_KEY=old" not in text
    assert "B=2" in text
    assert oct(env_file.stat().st_mode & 0o777) == "0o600"


def test_save_api_key_appends_and_tolerates_chmod_error(tmp_path, monkeypatch):
    nested = tmp_path / "fresh" / ".env"
    monkeypatch.setattr(config.os, "chmod", lambda *a, **k: (_ for _ in ()).throw(OSError("denied")))
    config.save_api_key_to_env(nested, "fresh-key")
    assert nested.read_text(encoding="utf-8") == "GEMINI_API_KEY=fresh-key\n"


def test_load_settings_defaults_and_values(tmp_path, monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("BOOKMINER_BASE_DIR", str(tmp_path))
    settings = config.load_settings()
    assert settings.base_dir == tmp_path.resolve()
    assert settings.engine == "gemini"
    assert settings.mode == "page"
    assert settings.timeout == config.DEFAULT_TIMEOUT
    assert settings.max_retries == config.MAX_RETRIES
    assert settings.max_concurrent is None

    monkeypatch.setenv("BOOKMINER_ENGINE", "qwen")
    monkeypatch.setenv("BOOKMINER_MODE", "SPREAD")
    monkeypatch.setenv("BOOKMINER_TIMEOUT", "12.5")
    monkeypatch.setenv("BOOKMINER_MAX_RETRIES", "2")
    monkeypatch.setenv("BOOKMINER_MAX_CONCURRENT", "3")
    monkeypatch.setenv("BOOKMINER_MAX_OUTPUT_TOKENS", "99")
    monkeypatch.setenv("BOOKMINER_MODEL", "custom-model")
    monkeypatch.setenv("BOOKMINER_BASE_URL", "http://local/v1")
    monkeypatch.setenv("BOOKMINER_TRANSLATION_MODEL", "translation-model")
    monkeypatch.setenv("BOOKMINER_API_KEY", "api-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setenv("GROK_API_KEY", "grok-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dash-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-key")
    settings = config.load_settings(tmp_path)
    assert settings.engine == "local"
    assert settings.mode == "spread"
    assert settings.timeout == 12.5
    assert settings.max_retries == 2
    assert settings.max_concurrent == 3
    assert settings.max_output_tokens == 99
    assert settings.ocr_model == "custom-model"
    assert settings.ocr_base_url == "http://local/v1"
    assert settings.translation_model == "translation-model"
    assert settings.api_key == "api-key"
    assert settings.gemini_api_key == "gemini-key"
    assert settings.grok_api_key == "grok-key"
    assert settings.openai_api_key == "openai-key"
    assert settings.dashscope_api_key == "dash-key"
    assert settings.openrouter_api_key == "router-key"


@pytest.mark.parametrize("name,value,match", [
    ("BOOKMINER_ENGINE", "nope", "BOOKMINER_ENGINE"),
    ("BOOKMINER_MODE", "diagonal", "BOOKMINER_MODE"),
    ("BOOKMINER_TIMEOUT", "0", "BOOKMINER_TIMEOUT"),
    ("BOOKMINER_TIMEOUT", "abc", "must be a number"),
    ("BOOKMINER_MAX_RETRIES", "0", "BOOKMINER_MAX_RETRIES"),
    ("BOOKMINER_MAX_CONCURRENT", "0", "BOOKMINER_MAX_CONCURRENT"),
    ("BOOKMINER_MAX_OUTPUT_TOKENS", "0", "BOOKMINER_MAX_OUTPUT_TOKENS"),
    ("BOOKMINER_MAX_CONCURRENT", "x", "must be an integer"),
])
def test_load_settings_rejects_invalid_env(tmp_path, monkeypatch, name, value, match):
    clear_env(monkeypatch)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        config.load_settings(tmp_path)


def test_load_settings_applies_dotenv_and_keeps_existing_env(tmp_path, monkeypatch):
    clear_env(monkeypatch)
    (tmp_path / ".env").write_text(
        "BOOKMINER_ENGINE=mock\nBOOKMINER_MAX_RETRIES=7\n", encoding="utf-8")
    monkeypatch.setenv("BOOKMINER_MAX_RETRIES", "2")
    try:
        settings = config.load_settings(tmp_path)
        assert settings.engine == "mock"
        assert settings.max_retries == 2
    finally:
        config.os.environ.pop("BOOKMINER_ENGINE", None)


def test_save_api_key_appends_without_trailing_newline(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("A=1", encoding="utf-8")
    config.save_api_key_to_env(env_file, "k")
    assert env_file.read_text(encoding="utf-8") == "A=1\nGEMINI_API_KEY=k\n"
    assert (env_file.stat().st_mode & 0o777) == 0o600

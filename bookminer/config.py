"""Конфигурация: константы, .env и переменные окружения.

Порядок приоритета: флаг CLI > переменная окружения > .env > значение по умолчанию.

Переменные:
  BOOKMINER_ENGINE             gemini | local | openai | grok | dashscope | openrouter | mock
  BOOKMINER_MODEL              модель OCR (для local можно не задавать — найдётся в /v1/models)
  BOOKMINER_BASE_URL           base_url OpenAI-совместимого API
  BOOKMINER_MODE               page | spread (spread = 2 страницы на кадр)
  BOOKMINER_API_KEY            общий ключ для OpenAI-совместимого API
  BOOKMINER_TIMEOUT            таймаут одного запроса, секунды (по умолчанию 300)
  BOOKMINER_MAX_RETRIES        число попыток на страницу (по умолчанию 5)
  BOOKMINER_MAX_CONCURRENT     параллельных запросов (local по умолчанию 1)
  BOOKMINER_MAX_OUTPUT_TOKENS  лимит ответа модели, токены (опционально)
  BOOKMINER_TRANSLATION_MODEL  модель перевода (Gemini)
  BOOKMINER_BASE_DIR           папка с input/ output/ logs/ checkpoints/ (по умолчанию cwd)
  GEMINI_API_KEY, GROK_API_KEY, OPENAI_API_KEY, DASHSCOPE_API_KEY,
  OPENROUTER_API_KEY           ключи API
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

MODEL_NAME_GEMINI = "gemini-2.5-flash"  # Gemini 2.5 Flash (latest)
MODEL_NAME_GROK = "grok-3-fast"  # Grok 4 Fast from xAI
GROK_BASE_URL = "https://api.x.ai/v1"
DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LOCAL_BASE_URL = "http://localhost:8000/v1"
MODEL_NAME_TRANSLATION = MODEL_NAME_GEMINI  # For translation
TEMPERATURE = 0.1
MAX_CONCURRENT = 5  # Parallel requests
MAX_RETRIES = 5
BASE_RETRY_DELAY = 2  # seconds
DEFAULT_TIMEOUT = 300.0  # seconds per request

# Image settings
MAX_IMAGE_SIZE = 2000  # pixels (longest side)
SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.heic', '.webp'}

# Source settings
# PDF page with fewer characters in its text layer is treated as a scan and sent to OCR.
TEXT_LAYER_MIN_CHARS = 40
PDF_RENDER_QUALITY = 90  # JPEG quality for rendered scanned PDF pages

# Canonical engine names + aliases.
ENGINES = ("gemini", "local", "openai", "grok", "dashscope", "openrouter", "mock")
ENGINE_ALIASES = {
    "qwen": "local",
    "qwen-local": "local",
    "qwen-vl": "local",
    "vllm": "local",
    "ollama": "local",
    "llamacpp": "local",
    "llama.cpp": "local",
    "api": "openai",
    "openai-compatible": "openai",
}
OPENAI_COMPATIBLE_ENGINES = ("openai", "grok", "dashscope", "openrouter")
PROVIDER_BASE_URLS = {
    "grok": GROK_BASE_URL,
    "dashscope": DASHSCOPE_BASE_URL,
    "openrouter": OPENROUTER_BASE_URL,
    "local": LOCAL_BASE_URL,
}
PROVIDER_KEY_ENV = {
    "gemini": "GEMINI_API_KEY",
    "grok": "GROK_API_KEY",
    "openai": "OPENAI_API_KEY",
    "dashscope": "DASHSCOPE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
PROVIDER_DEFAULT_MODELS = {
    "gemini": MODEL_NAME_GEMINI,
    "grok": MODEL_NAME_GROK,
}


def normalize_engine_name(name: Optional[str]) -> Optional[str]:
    """Привести имя/алиас движка к каноническому; None для пустого/неизвестного."""
    if not name:
        return None
    key = name.strip().lower()
    key = ENGINE_ALIASES.get(key, key)
    return key if key in ENGINES else None

# USD per 1M tokens. Used only for the manifest cost estimate; provider prices
# change, so update this table together with README when they do.
# Model Studio Singapore prices checked 2026-10-23; qwen3-vl-plus tier doubles
# above 32K input (the cheap tier is used here). OpenRouter prices checked
# 2026-10-23 via https://openrouter.ai/api/v1/models.
MODEL_PRICING = {
    "gemini-2.5-flash": {"input_per_million": 0.075, "output_per_million": 0.30},
    "qwen3-vl-plus": {"input_per_million": 0.20, "output_per_million": 1.60},
    "qwen-vl-ocr": {"input_per_million": 0.043, "output_per_million": 0.072},
    "qwen/qwen3-vl-235b-a22b-instruct": {"input_per_million": 0.21, "output_per_million": 1.90},
    "qwen/qwen3-vl-30b-a3b-instruct": {"input_per_million": 0.15, "output_per_million": 0.60},
    "qwen/qwen3-vl-30b-a3b-thinking": {"input_per_million": 0.29, "output_per_million": 1.00},
    "qwen/qwen3-vl-8b-instruct": {"input_per_million": 0.25, "output_per_million": 0.75},
}


def estimate_cost(model: Optional[str], input_tokens: Optional[int],
                  output_tokens: Optional[int], *, is_local: bool = False
                  ) -> tuple[Optional[float], Optional[str]]:
    """Оценка стоимости по фактическим токенам; ничего не выдумывать.

    Возвращает (usd или None, пояснение). Для локального endpoint стоимость API
    равна нулю; для неизвестной модели/без разбивки токенов — None + note.
    """
    if is_local:
        return 0.0, "Local endpoint: no per-token API cost."
    if input_tokens is None or output_tokens is None:
        return None, "Provider did not report input/output token counts; cost not estimated."
    pricing = MODEL_PRICING.get(model or "")
    if pricing is None:
        return None, (f"No price table for model {model!r}; "
                      "add it to MODEL_PRICING in bookminer/config.py.")
    estimate = (input_tokens / 1_000_000) * pricing["input_per_million"] \
        + (output_tokens / 1_000_000) * pricing["output_per_million"]
    return round(estimate, 6), "Estimated from provider-reported tokens; excludes translation."


def _strip_env_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _parse_env_line(raw: str):
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, _, value = line.partition("=")
    return key.strip(), _strip_env_quotes(value.strip())


def load_dotenv(env_path: Path) -> dict:
    """Load environment variables from .env file"""
    env_vars = {}
    if env_path.exists():
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = _parse_env_line(line)
                if item is not None:
                    env_vars[item[0]] = item[1]
    return env_vars


def _merge_env_key(existing: str, api_key: str) -> list[str]:
    lines = []
    key_found = False
    for line in existing.splitlines(keepends=True):
        if line.strip().startswith('GEMINI_API_KEY='):
            lines.append(f'GEMINI_API_KEY={api_key}\n')
            key_found = True
        else:
            lines.append(line)
    if not key_found:
        if lines and not lines[-1].endswith('\n'):
            lines.append('\n')
        lines.append(f'GEMINI_API_KEY={api_key}\n')
    return lines


def save_api_key_to_env(env_path: Path, api_key: str):
    """Save API key to .env file"""
    existing = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    lines = _merge_env_key(existing, api_key)
    # Create the folder for a fresh --base-dir and tighten permissions when possible.
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("".join(lines), encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass


def prompt_for_api_key() -> str:
    """Interactively ask user for API key"""
    print()
    print("=" * 60)
    print("  GEMINI API KEY REQUIRED")
    print("=" * 60)
    print()
    print("Получить ключ можно здесь:")
    print("  https://aistudio.google.com/app/apikey")
    print()

    while True:
        try:
            api_key = input("Введите ваш Gemini API ключ: ").strip()
            if api_key:
                return api_key
            print("Ключ не может быть пустым. Попробуйте снова.")
        except (KeyboardInterrupt, EOFError):
            print("\nОтменено.")
            sys.exit(1)


def apply_dotenv(env_path: Path) -> None:
    """Load .env into os.environ without overriding already set variables (as scanner.py did)."""
    for key, value in load_dotenv(env_path).items():
        if key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    base_dir: Path
    engine: str = "gemini"
    model: Optional[str] = None
    base_url: Optional[str] = None
    mode: str = "page"
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = MAX_RETRIES
    max_concurrent: Optional[int] = None
    max_output_tokens: Optional[int] = None
    translation_model: str = MODEL_NAME_TRANSLATION
    api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    grok_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    dashscope_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None

    @property
    def env_path(self) -> Path:
        return self.base_dir / ".env"

    @property
    def input_dir(self) -> Path:
        return self.base_dir / "input"

    @property
    def output_dir(self) -> Path:
        return self.base_dir / "output"

    @property
    def checkpoint_dir(self) -> Path:
        return self.base_dir / "checkpoints"

    @property
    def is_openai_compatible(self) -> bool:
        return self.engine in OPENAI_COMPATIBLE_ENGINES or self.engine == "local"

    @property
    def ocr_model(self) -> Optional[str]:
        if self.model:
            return self.model
        return PROVIDER_DEFAULT_MODELS.get(self.engine)

    @property
    def ocr_base_url(self) -> Optional[str]:
        if self.base_url:
            return self.base_url
        return PROVIDER_BASE_URLS.get(self.engine)

    @property
    def engine_api_key(self) -> Optional[str]:
        per_provider = {
            "gemini": self.gemini_api_key,
            "grok": self.grok_api_key,
            "openai": self.openai_api_key,
            "dashscope": self.dashscope_api_key,
            "openrouter": self.openrouter_api_key,
        }
        return per_provider.get(self.engine) or self.api_key

    @property
    def engine_key_env(self) -> Optional[str]:
        return PROVIDER_KEY_ENV.get(self.engine)


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {value!r}") from error


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {value!r}") from error


def _env_engine() -> str:
    raw = os.environ.get("BOOKMINER_ENGINE", "gemini").strip() or "gemini"
    engine = normalize_engine_name(raw)
    if engine is None:
        raise ValueError(f"BOOKMINER_ENGINE must be one of {ENGINES} or an alias "
                         f"{tuple(ENGINE_ALIASES)}, got {raw!r}")
    return engine


def _env_mode() -> str:
    mode = (os.environ.get("BOOKMINER_MODE") or "page").strip().lower()
    if mode not in ("page", "spread"):
        raise ValueError(f"BOOKMINER_MODE must be page or spread, got {mode!r}")
    return mode


def _positive_timeout() -> float:
    timeout = _env_float("BOOKMINER_TIMEOUT", DEFAULT_TIMEOUT)
    if timeout <= 0:
        raise ValueError(f"BOOKMINER_TIMEOUT must be > 0, got {timeout!r}")
    return timeout


def _positive_retries() -> int:
    retries = _env_int("BOOKMINER_MAX_RETRIES", MAX_RETRIES)
    retries = MAX_RETRIES if retries is None else retries
    if retries < 1:
        raise ValueError(f"BOOKMINER_MAX_RETRIES must be >= 1, got {retries!r}")
    return retries


def _optional_positive_int(name: str) -> Optional[int]:
    value = _env_int(name, None)
    if value is not None and value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return value


def _env_optional(name: str) -> Optional[str]:
    return os.environ.get(name) or None


def _translation_model() -> str:
    return _env_optional("BOOKMINER_TRANSLATION_MODEL") or MODEL_NAME_TRANSLATION


def load_settings(base_dir: Optional[Path] = None) -> Settings:
    """Read settings from environment (after applying base_dir/.env)."""
    base_dir = Path(base_dir or os.environ.get("BOOKMINER_BASE_DIR") or Path.cwd()).resolve()
    apply_dotenv(base_dir / ".env")
    return Settings(
        base_dir=base_dir,
        engine=_env_engine(),
        model=_env_optional("BOOKMINER_MODEL"),
        base_url=_env_optional("BOOKMINER_BASE_URL"),
        mode=_env_mode(),
        timeout=_positive_timeout(),
        max_retries=_positive_retries(),
        max_concurrent=_optional_positive_int("BOOKMINER_MAX_CONCURRENT"),
        max_output_tokens=_optional_positive_int("BOOKMINER_MAX_OUTPUT_TOKENS"),
        translation_model=_translation_model(),
        api_key=_env_optional("BOOKMINER_API_KEY"),
        gemini_api_key=_env_optional("GEMINI_API_KEY"),
        grok_api_key=_env_optional("GROK_API_KEY"),
        openai_api_key=_env_optional("OPENAI_API_KEY"),
        dashscope_api_key=_env_optional("DASHSCOPE_API_KEY"),
        openrouter_api_key=_env_optional("OPENROUTER_API_KEY"),
    )

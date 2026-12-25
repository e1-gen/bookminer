"""OCR-движки и фабрика по имени из конфига.

Канонические имена: gemini, local, openai, grok, dashscope, openrouter, mock.
`create_engine(name, ...)` — единственная точка создания движка; pipeline и
тесты не зависят от конкретных классов.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from ..config import (
    ENGINES,
    MAX_CONCURRENT,
    MAX_RETRIES,
    PROVIDER_KEY_ENV,
    normalize_engine_name,
)
from .base import (
    BaseEngine,
    EngineError,
    RawResponse,
    Recognition,
    RecognitionMeta,
    RecognizedPage,
    join_spread_pages,
    parse_spread_response,
)
from .gemini import GeminiEngine, GeminiProcessor
from .mock import MockEngine, mock_fail_times
from .openai_compat import (
    LocalQwenEngine,
    OpenAICompatibleEngine,
    encode_image,
    resolve_api_key,
    resolve_base_url,
)

# Legacy-классы оставлены для внешних импортов и scanner.py.
try:  # pragma: no cover - legacy import for external users
    from .grok import GrokProcessor
except ImportError:  # pragma: no cover
    GrokProcessor = None


def create_engine(
    name: Optional[str] = None,
    *,
    logger: Optional[logging.Logger] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = 300.0,
    max_retries: int = MAX_RETRIES,
    max_concurrent: Optional[int] = None,
    mode: str = "page",
    detect_pages: bool = False,
    temperature: float = 0.1,
    max_output_tokens: Optional[int] = None,
    client=None,
    mock_fail_times: int = 0,
) -> BaseEngine:
    """Создать движок по имени/алиасу или из `BOOKMINER_ENGINE`.

    Ничего не хардкодим для Qwen: local берёт модель из аргумента или
    `/v1/models`; API-провайдерам модель передаётся явно (кроме дефолтов Gemini/grok).
    """
    if name is None or not str(name).strip():
        name = os.environ.get("BOOKMINER_ENGINE") or "gemini"
    canonical = normalize_engine_name(name)
    if canonical is None:
        raise ValueError(
            f"Unknown OCR engine {name!r}; available: {', '.join(ENGINES)}"
        )

    common = dict(
        logger=logger,
        model=model,
        timeout=timeout,
        max_retries=max_retries,
        base_retry_delay=2,
        temperature=temperature,
        mode=mode,
        detect_pages=detect_pages,
        max_output_tokens=max_output_tokens,
    )
    if max_concurrent is not None:
        common["max_concurrent"] = max_concurrent

    if canonical == "mock":
        if not mock_fail_times:
            try:
                mock_fail_times = int(os.environ.get("BOOKMINER_MOCK_FAIL_TIMES", "0") or 0)
            except ValueError:
                mock_fail_times = 0
        return MockEngine(fail_times=mock_fail_times, **common)

    if canonical == "gemini":
        return GeminiEngine(api_key=api_key or os.environ.get("GEMINI_API_KEY"),
                            client=client, **common)

    if canonical == "local":
        return LocalQwenEngine(
            api_key=api_key or resolve_api_key("local"),
            base_url=base_url or resolve_base_url("local"),
            client=client,
            **common,
        )

    # openai / grok / dashscope / openrouter
    kwargs = dict(common)
    kwargs.setdefault("max_concurrent", MAX_CONCURRENT)
    return OpenAICompatibleEngine(
        name=canonical,
        api_key=api_key or resolve_api_key(canonical),
        base_url=base_url or resolve_base_url(canonical),
        client=client,
        **kwargs,
    )


def provider_key_hint(engine: str) -> str:
    """Подсказка, какую переменную окружения ждёт провайдер."""
    env_name = PROVIDER_KEY_ENV.get(engine)
    return f"{env_name} or BOOKMINER_API_KEY" if env_name else "BOOKMINER_API_KEY"


__all__ = [
    "BaseEngine",
    "EngineError",
    "Recognition",
    "RecognitionMeta",
    "RecognizedPage",
    "RawResponse",
    "GeminiEngine",
    "GeminiProcessor",
    "OpenAICompatibleEngine",
    "LocalQwenEngine",
    "MockEngine",
    "GrokProcessor",
    "create_engine",
    "encode_image",
    "join_spread_pages",
    "mock_fail_times",
    "parse_spread_response",
    "provider_key_hint",
    "resolve_api_key",
    "resolve_base_url",
]

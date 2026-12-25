"""OpenAI-совместимые vision-движки: локальный Qwen VL и API-провайдеры.

Один код для vLLM/Ollama/llama.cpp (`local`), DashScope/Model Studio,
OpenRouter, xAI/Grok и любого другого `/chat/completions` с картинками.
`local` умеет сам найти модель в `/v1/models` — id модели не хардкодим.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
from pathlib import Path
from typing import Optional

from ..config import (
    LOCAL_BASE_URL,
    MAX_IMAGE_SIZE,
    PROVIDER_BASE_URLS,
    PROVIDER_KEY_ENV,
)
from ..sources.images import optimize_image
from .base import BaseEngine, EngineError, RawResponse


def encode_image(image_path: Path, *, max_size: int = MAX_IMAGE_SIZE,
                 quality: int = 85) -> str:
    """PIL → JPEG → base64 (data URL собирает вызывающий)."""
    image = optimize_image(image_path, max_size=max_size)
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _pick_vision_model(names: list[str]) -> Optional[str]:
    """Выбрать vision-модель из списка endpoint'а, не хардкодя id."""
    excluded = ("rerank", "embedding", "embed-", "-embed")
    vision = [
        name for name in names
        if any(token in name.lower() for token in ("vl", "vision", "-v-", "multimodal"))
        and not any(token in name.lower() for token in excluded)
    ]
    if not vision:
        return None
    # qwen-vl / qwen3-vl приоритетнее случайных *-vision моделей.
    qwen = [name for name in vision if "qwen" in name.lower()]
    candidates = qwen or vision

    def sort_key(name: str):
        lower = name.lower()
        return (
            1 if "instruct" in lower else 0,
            0 if "thinking" in lower else 1,
            len(lower),
            lower,
        )

    return sorted(candidates, key=sort_key)[-1]


class OpenAICompatibleEngine(BaseEngine):
    """API-движок с base_url; по умолчанию `openai`/провайдер из конфига."""

    name = "openai"
    family = "api"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client=None,
        logger: Optional[logging.Logger] = None,
        model: Optional[str] = None,
        timeout: float = 300.0,
        max_retries: int = 5,
        max_concurrent: int = 5,
        base_retry_delay: float = 2,
        temperature: float = 0.1,
        mode: str = "page",
        detect_pages: bool = False,
        max_output_tokens: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(
            logger=logger, model=model, timeout=timeout, max_retries=max_retries,
            max_concurrent=max_concurrent, base_retry_delay=base_retry_delay,
            temperature=temperature, mode=mode, detect_pages=detect_pages,
            max_output_tokens=max_output_tokens,
        )
        if name:
            self.name = name
        self.base_url = base_url
        self.api_key = api_key
        self._client = client

    @property
    def client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as error:  # pragma: no cover - зависит от окружения
                raise EngineError(
                    "openai package is required for OpenAI-compatible engines: "
                    "pip install openai",
                    engine=self.name, model=self.model, retryable=False,
                ) from error
            kwargs = {"base_url": self.base_url, "timeout": self.timeout}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            elif self.name == "local":
                kwargs["api_key"] = "EMPTY"
            else:
                raise EngineError(
                    f"{self.name} requires an API key", engine=self.name,
                    model=self.model, retryable=False,
                )
            self._client = OpenAI(**kwargs)
        return self._client

    async def _call(self, image_path: Path, prompt: str, page_num: int) -> RawResponse:
        if not self.model:
            raise EngineError(
                f"{self.name}: model is required (set --model / BOOKMINER_MODEL)",
                engine=self.name, retryable=False,
            )
        base64_image = encode_image(image_path)
        kwargs = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                            },
                        },
                    ],
                }
            ],
            "temperature": self.temperature,
        }
        if self.max_output_tokens:
            kwargs["max_tokens"] = self.max_output_tokens

        loop = asyncio.get_running_loop()
        try:
            response = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: self.client.chat.completions.create(**kwargs),
                ),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as error:
            raise EngineError(
                f"Request timed out after {self.timeout:g}s", engine=self.name,
                model=self.model, retryable=True, last_error=error,
            ) from error

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise EngineError(
                "Provider returned no choices", engine=self.name, model=self.model,
            )
        message = getattr(choices[0], "message", None)
        text = getattr(message, "content", None) if message is not None else None
        if isinstance(text, list):
            text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in text
            )
        if not text:
            raise EngineError(
                "Provider returned an empty message", engine=self.name,
                model=self.model,
            )

        usage = getattr(response, "usage", None)
        return RawResponse(
            text=text,
            input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            raw=response,
            extra={
                "finish_reason": getattr(choices[0], "finish_reason", None),
                "base_url": self.base_url,
            },
        )


class LocalQwenEngine(OpenAICompatibleEngine):
    """Локальный Qwen VL через OpenAI-совместимый endpoint (vLLM/Ollama/llama.cpp)."""

    name = "local"
    family = "local"

    def __init__(self, **kwargs):
        if not kwargs.get("base_url"):
            kwargs["base_url"] = os.environ.get("BOOKMINER_BASE_URL") or LOCAL_BASE_URL
        kwargs.setdefault("max_concurrent", 1)
        kwargs.pop("name", None)
        super().__init__(name="local", **kwargs)
        self.is_local_endpoint = True

    def resolve_model(self) -> str:
        """Если model не задан — взять vision-модель из `/v1/models`."""
        if self.model:
            return self.model
        try:
            listed = self.client.models.list()
        except Exception as error:  # noqa: BLE001 - сеть/формат ответа
            raise EngineError(
                f"Local endpoint {self.base_url} did not return /v1/models: {error}. "
                "Pass --model explicitly.",
                engine=self.name, model="", retryable=False, last_error=error,
            ) from error
        names = [getattr(item, "id", "") for item in (getattr(listed, "data", None) or [])]
        names = [name for name in names if name]
        chosen = _pick_vision_model(names)
        if not chosen:
            raise EngineError(
                f"No vision model found at {self.base_url}; available: {names or 'none'}. "
                "Pass --model explicitly.",
                engine=self.name, retryable=False,
            )
        self.model = chosen
        self.logger.info(f"Local engine: auto-selected model {chosen!r} from /v1/models")
        return chosen

    async def _call(self, image_path: Path, prompt: str, page_num: int) -> RawResponse:
        self.resolve_model()
        return await super()._call(image_path, prompt, page_num)


def resolve_api_key(engine: str, explicit: Optional[str] = None) -> Optional[str]:
    """Ключ: явный аргумент → BOOKMINER_API_KEY → env провайдера."""
    if explicit:
        return explicit
    if os.environ.get("BOOKMINER_API_KEY"):
        return os.environ["BOOKMINER_API_KEY"]
    env_name = PROVIDER_KEY_ENV.get(engine)
    return os.environ.get(env_name) if env_name else None


def resolve_base_url(engine: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit
    if os.environ.get("BOOKMINER_BASE_URL"):
        return os.environ["BOOKMINER_BASE_URL"]
    return PROVIDER_BASE_URLS.get(engine)

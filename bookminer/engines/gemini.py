"""OCR-движок Gemini через Google Gen AI SDK (`google-genai`).

Модель не фиксируется в коде: передаётся из настроек (`BOOKMINER_MODEL`,
по умолчанию `MODEL_NAME_GEMINI`).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

from ..config import MODEL_NAME_GEMINI
from ..genai_client import create_genai_client
from ..sources.images import optimize_image
from .base import BaseEngine, EngineError, RawResponse


class GeminiEngine(BaseEngine):
    """Gemini Vision API (`client.models.generate_content`)."""

    name = "gemini"
    family = "api"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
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
    ):
        super().__init__(
            logger=logger, model=model or MODEL_NAME_GEMINI, timeout=timeout,
            max_retries=max_retries, max_concurrent=max_concurrent,
            base_retry_delay=base_retry_delay, temperature=temperature,
            mode=mode, detect_pages=detect_pages,
            max_output_tokens=max_output_tokens,
        )
        self.api_key = api_key
        self._client = client

    @property
    def client(self):
        if self._client is None:
            if not self.api_key:
                raise EngineError(
                    "GEMINI_API_KEY is required for the gemini engine",
                    engine=self.name, model=self.model, retryable=False,
                )
            try:
                self._client = create_genai_client(
                    self.api_key, timeout_seconds=self.timeout,
                )
            except RuntimeError as error:
                raise EngineError(
                    "google-genai package is required for the gemini engine: "
                    "pip install google-genai",
                    engine=self.name, model=self.model, retryable=False,
                ) from error
        return self._client

    def _request_config(self):
        try:
            from google.genai import types
            return types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        except ImportError:
            # Тестовый/инжектированный клиент может работать без SDK.
            return {
                "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens,
            }

    async def _request_text(self, image, prompt: str):
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: self.client.models.generate_content(
                        model=self.model,
                        contents=[prompt, image],
                        config=self._request_config(),
                    ),
                ),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as error:
            raise EngineError(
                f"Gemini request timed out after {self.timeout:g}s", engine=self.name,
                model=self.model, retryable=True, last_error=error,
            ) from error

    def _raw_response(self, response) -> RawResponse:
        try:
            text = response.text
        except Exception as error:  # noqa: BLE001 - blocked/empty candidates
            raise EngineError(
                f"Gemini returned no text: {error}", engine=self.name,
                model=self.model, last_error=error,
            ) from error
        if not text or not text.strip():
            raise EngineError(
                "Gemini returned an empty response", engine=self.name, model=self.model,
            )
        usage = getattr(response, "usage_metadata", None)
        return RawResponse(
            text=text,
            input_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
            output_tokens=getattr(usage, "candidates_token_count", None) if usage else None,
            total_tokens=getattr(usage, "total_token_count", None) if usage else None,
            raw=response,
            extra={"finish_reason": str(getattr(response, "finish_reason", "")) or None},
        )

    async def _call(self, image_path: Path, prompt: str, page_num: int) -> RawResponse:
        image = optimize_image(image_path)
        response = await self._request_text(image, prompt)
        return self._raw_response(response)


# ---------------------------------------------------------------------------
# Legacy-класс оставлен для внешних импортов; pipeline использует GeminiEngine
# выше.
# ---------------------------------------------------------------------------

class GeminiProcessor:  # pragma: no cover - legacy path
    """Handles Gemini API calls with retry logic (google-genai SDK)."""

    def __init__(self, api_key: str, logger: logging.Logger, detect_pages: bool = False,
                 model: str = MODEL_NAME_GEMINI, client=None):
        self.model_name = model
        self.logger = logger
        self.semaphore = asyncio.Semaphore(5)
        self.detect_pages = detect_pages
        self._api_key = api_key
        self._client = client

    @property
    def client(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "google-genai is required for Gemini calls: pip install google-genai"
                ) from exc
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def process_page(self, image_path: Path, page_num: int,
                           context_hint: str = ""):
        """Process a single page with retry logic"""
        import time
        from datetime import datetime

        from ..cleanup.text import parse_page_detection_response
        from ..config import BASE_RETRY_DELAY, MAX_RETRIES, TEMPERATURE
        from ..models import PageResult
        from ..prompts import SYSTEM_PROMPT_BASE, SYSTEM_PROMPT_WITH_PAGE_DETECTION

        start_time = time.time()
        async with self.semaphore:
            for attempt in range(MAX_RETRIES):
                try:
                    img = optimize_image(image_path)
                    prompt = (SYSTEM_PROMPT_WITH_PAGE_DETECTION if self.detect_pages
                              else SYSTEM_PROMPT_BASE)
                    if context_hint:
                        prompt += (f"\n\nCONTEXT: The previous page ended with: "
                                   f"\"{context_hint}\"")
                    try:
                        from google.genai import types
                        config = types.GenerateContentConfig(temperature=TEMPERATURE)
                    except ImportError:
                        config = {"temperature": TEMPERATURE}
                    loop = asyncio.get_running_loop()
                    response = await loop.run_in_executor(
                        None,
                        lambda: self.client.models.generate_content(
                            model=self.model_name,
                            contents=[prompt, img],
                            config=config,
                        ),
                    )
                    raw_text = response.text
                    usage = getattr(response, "usage_metadata", None)
                    tokens = getattr(usage, "total_token_count", 0) or 0
                    input_tokens = getattr(usage, "prompt_token_count", None)
                    output_tokens = getattr(usage, "candidates_token_count", None)
                    detected_page_num = None
                    page_num_confidence = "none"
                    if self.detect_pages:
                        detected_page_num, page_num_confidence, text = \
                            parse_page_detection_response(raw_text)
                    else:
                        text = raw_text
                    processing_time = time.time() - start_time
                    return PageResult(
                        page_number=page_num,
                        filename=image_path.name,
                        status="success",
                        text=text,
                        tokens_used=tokens,
                        processing_time=processing_time,
                        timestamp=datetime.now().isoformat(),
                        detected_page_num=detected_page_num,
                        page_num_confidence=page_num_confidence,
                        engine="gemini",
                        model=self.model_name,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
                except Exception as error:  # noqa: BLE001 - legacy behavior
                    delay = BASE_RETRY_DELAY * (2 ** attempt)
                    self.logger.warning(
                        f"Page {page_num:04d} | RETRY {attempt+1}/{MAX_RETRIES} | "
                        f"{str(error)[:50]} | Waiting {delay}s"
                    )
                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(delay)
                    else:
                        self.logger.error(f"Page {page_num:04d} | FAILED | {str(error)}")
                        return PageResult(
                            page_number=page_num,
                            filename=image_path.name,
                            status="error",
                            error=str(error),
                            processing_time=time.time() - start_time,
                            timestamp=datetime.now().isoformat(),
                        )

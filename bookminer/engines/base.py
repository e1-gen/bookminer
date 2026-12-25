"""Базовый интерфейс OCR-движков, разбор ответов и общие ретраи.

`BaseEngine.recognize(image|Page)` — единственная точка входа для pipeline.
Движок возвращает markdown и `RecognitionMeta` (движок, модель, токены,
стоимость, время, число попыток). Ошибки провайдера после всех ретраев
поднимаются как `EngineError`; pipeline помечает страницу failed и сохраняет
checkpoint, поэтому один сбой не роняет весь прогон.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from ..cleanup.text import clean_text_artifacts, parse_page_detection_response
from ..config import (
    BASE_RETRY_DELAY,
    MAX_CONCURRENT,
    MAX_RETRIES,
    TEMPERATURE,
    estimate_cost,
)
from ..models import Page
from ..prompts import (
    SPREAD_PROMPT,
    SYSTEM_PROMPT_BASE,
    SYSTEM_PROMPT_WITH_PAGE_DETECTION,
)

ImageInput = Union[str, Path, Page]

ENGINE_MODES = ("page", "spread")


class EngineError(RuntimeError):
    """Ошибка движка: сеть, таймаут, 429, пустой/битый ответ провайдера."""

    def __init__(self, message: str, *, engine: str = "", model: str = "",
                 attempts: int = 0, retryable: bool = True,
                 status_code: Optional[int] = None,
                 retry_after: Optional[float] = None,
                 last_error: Optional[BaseException] = None):
        super().__init__(message)
        self.engine = engine
        self.model = model
        self.attempts = attempts
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after
        self.last_error = last_error


@dataclass
class RecognizedPage:
    """Одна страница внутри ответа движка (для разворота — левая/правая)."""

    markdown: str
    page_no: Optional[int] = None
    side: Optional[str] = None
    meta: dict = field(default_factory=dict)


@dataclass
class RecognitionMeta:
    """Метаданные распознавания для checkpoint/датасета/логов."""

    engine: str = ""
    model: str = ""
    mode: str = "page"
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    cost_note: Optional[str] = None
    latency_seconds: float = 0.0
    attempts: int = 1
    detected_page_num: Optional[int] = None
    page_num_confidence: str = "none"
    called_api: bool = True
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Recognition:
    """Результат `recognize()`: markdown + метаданные + разбивка по страницам."""

    markdown: str
    meta: RecognitionMeta
    pages: list[RecognizedPage] = field(default_factory=list)


@dataclass
class RawResponse:
    """Сырой ответ провайдера до разбора markdown/разворота."""

    text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    raw: Any = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.total_tokens is None and (
                self.input_tokens is not None or self.output_tokens is not None):
            self.total_tokens = (self.input_tokens or 0) + (self.output_tokens or 0)


def _coerce_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _iter_json_objects(text: str):
    """Достать JSON-объекты из ответа, даже если массив частично битый."""
    decoder = json.JSONDecoder()
    i = 0
    length = len(text)
    while i < length:
        if text[i] != "{":
            i += 1
            continue
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            yield obj
        i = max(end, i + 1)


def _normalize_page(obj: dict, fallback_side: Optional[str] = None) -> Optional[RecognizedPage]:
    markdown = obj.get("markdown")
    if markdown is None:
        markdown = obj.get("text") or obj.get("content") or ""
    if not isinstance(markdown, str):
        markdown = str(markdown)
    markdown = markdown.strip()
    if not markdown:
        return None

    page_no = _coerce_int(obj.get("page_no"))
    if page_no is None:
        page_no = _coerce_int(obj.get("page_number"))
    side = obj.get("side")
    if side not in ("left", "right"):
        side = fallback_side
    meta = {
        key: value for key, value in obj.items()
        if key not in ("markdown", "text", "content", "page_no", "page_number", "side")
    }
    return RecognizedPage(markdown=markdown, page_no=page_no, side=side, meta=meta)


def parse_spread_response(response_text: str) -> list[RecognizedPage]:
    """Разобрать ответ Qwen VL на разворот: JSON-массив страниц.

    Понимает ответ в ```json-блоке, чистый массив и одиночный объект. Если JSON
    не разобрался — возвращает весь текст одной страницей с пометкой в meta.
    """
    if not response_text or not response_text.strip():
        return []

    text = response_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    pages: list[RecognizedPage] = []
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            for index, item in enumerate(data):
                if not isinstance(item, dict):
                    continue
                page = _normalize_page(item, fallback_side="left" if index == 0 else "right")
                if page is not None:
                    pages.append(page)
        elif isinstance(data, dict):
            page = _normalize_page(data)
            if page is not None:
                pages.append(page)

    if not pages:
        for index, obj in enumerate(_iter_json_objects(text)):
            page = _normalize_page(obj, fallback_side="left" if index == 0 else "right")
            if page is not None:
                pages.append(page)

    if not pages:
        cleaned = clean_text_artifacts(text)
        if not cleaned.strip():
            return []
        return [RecognizedPage(
            markdown=cleaned,
            meta={"parse_warning": "spread response is not valid JSON; kept as raw markdown"},
        )]
    return pages


def join_spread_pages(pages: list[RecognizedPage]) -> str:
    """Склеить страницы разворота в один markdown, сохранив границы."""
    if not pages:
        return ""
    if len(pages) == 1:
        return pages[0].markdown
    chunks = []
    for index, page in enumerate(pages):
        side = page.side or ("left" if index == 0 else "right")
        page_no = page.page_no if page.page_no is not None else "?"
        chunks.append(f"<!-- SPREAD {side} page_no={page_no} -->\n\n{page.markdown}")
    return "\n\n".join(chunks)


def _status_code(error: BaseException) -> Optional[int]:
    for attr in ("status_code", "status", "code"):
        value = getattr(error, attr, None)
        if isinstance(value, int):
            return value
    match = re.search(r"\b(4\d\d|5\d\d)\b", str(error))
    return int(match.group(1)) if match else None


def _is_rate_limit(error: BaseException) -> bool:
    status = _status_code(error)
    if status == 429:
        return True
    text = str(error).lower()
    return "rate limit" in text or "too many requests" in text or "429" in text


def _retry_after_seconds(error: BaseException) -> Optional[float]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class BaseEngine(ABC):
    """Общая обвязка: семафор, ретраи, таймаут, токены/стоимость, разбор ответа."""

    name = "base"
    family = "base"

    def __init__(
        self,
        *,
        logger: Optional[logging.Logger] = None,
        model: Optional[str] = None,
        timeout: float = 300.0,
        max_retries: int = MAX_RETRIES,
        max_concurrent: int = MAX_CONCURRENT,
        base_retry_delay: float = BASE_RETRY_DELAY,
        temperature: float = TEMPERATURE,
        mode: str = "page",
        detect_pages: bool = False,
        max_output_tokens: Optional[int] = None,
    ):
        if mode not in ENGINE_MODES:
            raise ValueError(f"mode must be one of {ENGINE_MODES}, got {mode!r}")
        self.logger = logger or logging.getLogger("bookminer.engine")
        self.model = model or ""
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.max_concurrent = max(1, int(max_concurrent))
        self.base_retry_delay = max(0.0, float(base_retry_delay))
        self.temperature = temperature
        self.mode = mode
        self.detect_pages = detect_pages
        self.max_output_tokens = max_output_tokens
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        # Подклассы с локальным endpoint переопределяют на 0.0.
        self.is_local_endpoint = False

    # ------------------------------------------------------------------ public

    async def recognize(self, image: ImageInput, page_num: int = 1,
                        context_hint: str = "") -> Recognition:
        """Распознать изображение или взять готовый текст из `Page`."""
        start_time = time.time()

        if isinstance(image, Page):
            if not image.needs_ocr:
                page = RecognizedPage(markdown=image.markdown, page_no=image.page_no)
                return Recognition(
                    markdown=image.markdown,
                    meta=RecognitionMeta(
                        engine="", model="", mode="text", total_tokens=0,
                        cost_usd=0.0, cost_note="Text layer: no API call",
                        latency_seconds=0.0, attempts=0, called_api=False,
                    ),
                    pages=[page],
                )
            if not image.image_path:
                raise EngineError(
                    f"Page {image.page_no} needs OCR but has no image_path",
                    engine=self.name, model=self.model,
                )
            image_path = Path(image.image_path)
            page_num = image.page_no
        else:
            image_path = Path(image)

        if not image_path.exists():
            raise EngineError(
                f"Image not found: {image_path}", engine=self.name, model=self.model,
                retryable=False,
            )

        prompt = self.build_prompt(context_hint)
        last_error: Optional[BaseException] = None
        attempts = 0

        async with self._semaphore:
            for attempt in range(self.max_retries):
                attempts = attempt + 1
                try:
                    raw = await self._call(image_path, prompt, page_num)
                    return self._build_recognition(
                        raw, page_num=page_num, attempts=attempts,
                        start_time=start_time,
                    )
                except EngineError as error:
                    last_error = error
                    if not error.retryable:
                        raise
                    self._log_retry(page_num, attempt, error)
                except Exception as error:  # noqa: BLE001 - провайдеры бросают разное
                    last_error = error
                    self._log_retry(page_num, attempt, error)

                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay(attempt, last_error))

        message = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown error"
        self.logger.error(f"Page {page_num:04d} | FAILED | {message}")
        raise EngineError(
            f"OCR failed after {attempts} attempt(s): {message}",
            engine=self.name, model=self.model, attempts=attempts,
            status_code=_status_code(last_error) if last_error else None,
            last_error=last_error,
        )

    def build_prompt(self, context_hint: str = "") -> str:
        if self.mode == "spread":
            prompt = SPREAD_PROMPT
        elif self.detect_pages:
            prompt = SYSTEM_PROMPT_WITH_PAGE_DETECTION
        else:
            prompt = SYSTEM_PROMPT_BASE
        if context_hint:
            prompt += f"\n\nCONTEXT: The previous page ended with: \"{context_hint}\""
        return prompt

    def retry_delay(self, attempt: int, error: Optional[BaseException]) -> float:
        if error is not None and _is_rate_limit(error):
            retry_after = _retry_after_seconds(error)
            if retry_after is not None:
                return min(max(retry_after, 1.0), 120.0)
            return min(self.base_retry_delay * (4 ** (attempt + 1)), 120.0)
        return min(self.base_retry_delay * (2 ** attempt) + random.uniform(0, 0.5), 60.0)

    # --------------------------------------------------------------- subclass

    @abstractmethod
    async def _call(self, image_path: Path, prompt: str, page_num: int) -> RawResponse:
        """Один вызов провайдера без ретраев."""

    # ----------------------------------------------------------------- helpers

    def _log_retry(self, page_num: int, attempt: int, error: BaseException) -> None:
        kind = "RATE_LIMIT" if _is_rate_limit(error) else "RETRY"
        self.logger.warning(
            f"Page {page_num:04d} | {kind} {attempt + 1}/{self.max_retries} | "
            f"{str(error)[:120]}"
        )

    def _build_recognition(self, raw: RawResponse, *, page_num: int, attempts: int,
                           start_time: float) -> Recognition:
        if not raw.text or not raw.text.strip():
            raise EngineError(
                "Provider returned an empty response", engine=self.name,
                model=self.model, attempts=attempts,
            )

        if self.mode == "spread":
            pages = parse_spread_response(raw.text)
            if not pages:
                raise EngineError(
                    "Provider returned no pages for the spread", engine=self.name,
                    model=self.model, attempts=attempts,
                )
            markdown = join_spread_pages(pages)
            detected = next((p.page_no for p in pages if p.page_no is not None), None)
            confidence = "high" if detected is not None else "none"
            parse_warnings = [p.meta["parse_warning"] for p in pages
                              if p.meta.get("parse_warning")]
        else:
            detected = None
            confidence = "none"
            if self.detect_pages:
                detected, confidence, text = parse_page_detection_response(raw.text)
            else:
                text = clean_text_artifacts(raw.text)
            pages = [RecognizedPage(markdown=text, page_no=detected)]
            markdown = text
            parse_warnings = []

        total_tokens = raw.total_tokens
        if total_tokens is None and (
                raw.input_tokens is not None or raw.output_tokens is not None):
            total_tokens = (raw.input_tokens or 0) + (raw.output_tokens or 0)

        cost_usd, cost_note = estimate_cost(
            self.model, raw.input_tokens, raw.output_tokens,
            is_local=self.is_local_endpoint,
        )
        latency = time.time() - start_time
        meta = RecognitionMeta(
            engine=self.name,
            model=self.model,
            mode=self.mode,
            input_tokens=raw.input_tokens,
            output_tokens=raw.output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            cost_note=cost_note,
            latency_seconds=latency,
            attempts=attempts,
            detected_page_num=detected,
            page_num_confidence=confidence,
            called_api=True,
            extra={
                **raw.extra,
                **({"parse_warnings": parse_warnings} if parse_warnings else {}),
                "pages": [asdict(page) for page in pages] if len(pages) > 1 else [],
            },
        )

        if detected is not None:
            self.logger.info(
                f"Page {page_num:04d} | SUCCESS | detected={detected} ({confidence}) | "
                f"{total_tokens or 0} tokens | {latency:.1f}s | {self.name}/{self.model}"
            )
        else:
            self.logger.info(
                f"Page {page_num:04d} | SUCCESS | {total_tokens or 0} tokens | "
                f"{latency:.1f}s | {self.name}/{self.model}"
            )
        return Recognition(markdown=markdown, meta=meta, pages=pages)

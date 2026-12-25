"""Детерминированный mock-движок для тестов и прогонов без сети/ключа."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from PIL import Image

from .base import BaseEngine, EngineError, RawResponse


class MockEngine(BaseEngine):
    """Возвращает предсказуемый markdown; умеет имитировать сбои провайдера."""

    name = "mock"
    family = "mock"

    def __init__(self, *, fail_times: int = 0, input_tokens: int = 120,
                 output_tokens: int = 60, **kwargs):
        kwargs.setdefault("max_concurrent", 5)
        kwargs["model"] = kwargs.get("model") or "mock-vl"
        super().__init__(**kwargs)
        self.fail_times = max(0, int(fail_times))
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.is_local_endpoint = False

    async def _call(self, image_path: Path, prompt: str, page_num: int) -> RawResponse:
        await asyncio.sleep(0)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise EngineError(
                f"mock provider error ({self.fail_times} left)",
                engine=self.name, model="mock-vl", status_code=500,
            )

        try:
            with Image.open(image_path) as image:
                width, height = image.size
        except Exception:  # noqa: BLE001 - mock не должен падать на битом файле
            width = height = 0

        if self.mode == "spread":
            left = {
                "page_no": page_num * 2 - 1,
                "side": "left",
                "type": "text",
                "markdown": f"## Mock left page {page_num}\n\n"
                            f"Recognized mock text for {image_path.name} ({width}x{height}). "
                            "Long enough paragraph so the page is not treated as empty. " * 2,
            }
            right = {
                "page_no": page_num * 2,
                "side": "right",
                "type": "text",
                "markdown": f"## Mock right page {page_num}\n\n"
                            f"Second page of {image_path.name}. "
                            "Long enough paragraph so the page is not treated as empty. " * 2,
            }
            return RawResponse(
                text=json.dumps([left, right], ensure_ascii=False),
                input_tokens=self.input_tokens * 2,
                output_tokens=self.output_tokens * 2,
                extra={"mock": True},
            )

        body = (f"## Mock page {page_num}\n\n"
                f"Recognized mock text for {image_path.name} ({width}x{height}). "
                "Long enough paragraph so the page is not treated as empty. " * 2)
        if self.detect_pages:
            body = json.dumps({"page_num": page_num + 10, "confidence": "high"}) + \
                "\n---\n" + body
        return RawResponse(
            text=body,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            extra={"mock": True},
        )


def mock_fail_times(value: Optional[str]) -> int:
    """Для тестов CLI/pipeline: BOOKMINER_MOCK_FAIL_TIMES."""
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        return 0

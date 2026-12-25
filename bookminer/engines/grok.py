"""OCR-движок Grok (xAI, OpenAI-совместимый API).

Перенесено из scanner.py без изменения логики.
"""

import asyncio
import base64
import logging
import time
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from ..cleanup.text import parse_page_detection_response
from ..config import (
    BASE_RETRY_DELAY,
    GROK_BASE_URL,
    MAX_CONCURRENT,
    MAX_RETRIES,
    MODEL_NAME_GROK,
    TEMPERATURE,
)
from ..models import PageResult
from ..prompts import SYSTEM_PROMPT_BASE, SYSTEM_PROMPT_WITH_PAGE_DETECTION
from ..sources.images import optimize_image


class GrokProcessor:
    """Handles Grok API calls with retry logic (OpenAI-compatible API)"""

    def __init__(self, api_key: str, logger: logging.Logger, detect_pages: bool = False,
                 model: str = MODEL_NAME_GROK, base_url: str = GROK_BASE_URL):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model_name = model
        self.logger = logger
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        self.detect_pages = detect_pages

    def _encode_image(self, image_path: Path) -> str:
        """Encode image to base64 for API"""
        img = optimize_image(image_path)
        import io
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=85)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    async def process_page(self, image_path: Path, page_num: int,
                          context_hint: str = "") -> PageResult:
        """Process a single page with retry logic"""
        start_time = time.time()

        async with self.semaphore:
            for attempt in range(MAX_RETRIES):
                try:
                    # Encode image
                    base64_image = self._encode_image(image_path)

                    # Build prompt with context
                    if self.detect_pages:
                        prompt = SYSTEM_PROMPT_WITH_PAGE_DETECTION
                    else:
                        prompt = SYSTEM_PROMPT_BASE
                    if context_hint:
                        prompt += f"\n\nCONTEXT: The previous page ended with: \"{context_hint}\""

                    # Call API
                    loop = asyncio.get_event_loop()
                    response = await loop.run_in_executor(
                        None,
                        lambda: self.client.chat.completions.create(
                            model=self.model_name,
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/jpeg;base64,{base64_image}"
                                            }
                                        }
                                    ]
                                }
                            ],
                            temperature=TEMPERATURE
                        )
                    )

                    # Extract result
                    raw_text = response.choices[0].message.content
                    usage = response.usage
                    tokens = usage.total_tokens if usage else 0
                    input_tokens = getattr(usage, 'prompt_tokens', None) if usage else None
                    output_tokens = getattr(usage, 'completion_tokens', None) if usage else None

                    # Parse page detection if enabled
                    detected_page_num = None
                    page_num_confidence = 'none'
                    if self.detect_pages:
                        detected_page_num, page_num_confidence, text = parse_page_detection_response(raw_text)
                    else:
                        text = raw_text

                    processing_time = time.time() - start_time

                    # Log with detected page info if available
                    if detected_page_num is not None:
                        self.logger.info(f"Page {page_num:04d} | SUCCESS | detected={detected_page_num} ({page_num_confidence}) | {tokens} tokens | {processing_time:.1f}s")
                    else:
                        self.logger.info(f"Page {page_num:04d} | SUCCESS | {tokens} tokens | {processing_time:.1f}s")

                    return PageResult(
                        page_number=page_num,
                        filename=image_path.name,
                        status='success',
                        text=text,
                        tokens_used=tokens,
                        processing_time=processing_time,
                        timestamp=datetime.now().isoformat(),
                        detected_page_num=detected_page_num,
                        page_num_confidence=page_num_confidence,
                        engine="grok",
                        model=self.model_name,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )

                except Exception as e:
                    delay = BASE_RETRY_DELAY * (2 ** attempt)
                    self.logger.warning(
                        f"Page {page_num:04d} | RETRY {attempt+1}/{MAX_RETRIES} | {str(e)[:50]} | "
                        f"Waiting {delay}s"
                    )

                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(delay)
                    else:
                        self.logger.error(f"Page {page_num:04d} | FAILED | {str(e)}")
                        return PageResult(
                            page_number=page_num,
                            filename=image_path.name,
                            status='error',
                            error=str(e),
                            processing_time=time.time() - start_time,
                            timestamp=datetime.now().isoformat()
                        )



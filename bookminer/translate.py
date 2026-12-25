"""Перевод markdown книги на английский (Gemini через google-genai).

Перенесено из scanner.py без изменения логики.
"""

import asyncio
import re
from pathlib import Path
from typing import Optional

from .cleanup.text import get_cyrillic_ratio, has_untranslated_cyrillic, remove_repetition_loops
from .config import BASE_RETRY_DELAY, MAX_RETRIES, MODEL_NAME_TRANSLATION
from .genai_client import create_genai_client
from .prompts import TRANSLATION_PROMPT

PAGE_PATTERN = re.compile(
    r'(<!--\s*PAGE\s+\d+.*?-->\s*\n)(.*?)(?=<!--\s*PAGE|---\s*\n<!--\s*FAILED|$)',
    re.DOTALL
)
TRANSLATION_RETRY_PROMPT = """You are a professional translator. CRITICAL: You MUST translate ALL text from Russian to English.

TASK: Translate the following Russian text to English. DO NOT leave ANY Russian text untranslated.

RULES:
1. Translate EVERY word from Russian to English
2. Transliterate Russian proper names (e.g., Иванов → Ivanov)
3. Translate ALL captions, footnotes, and references
4. Preserve markdown formatting
5. Return ONLY English text - no Russian characters allowed except transliterated names

TEXT TO TRANSLATE:
"""
BATCH_SIZE = 5


def _split_frontmatter(content: str) -> tuple[str, str]:
    if not content.startswith('---'):
        return "", content
    parts = content.split('---', 2)
    if len(parts) < 3:
        return "", content
    return f"---{parts[1]}---\n", parts[2]


def _load_existing_translations(output_file: Path) -> dict[int, str]:
    if not output_file.exists():
        return {}
    existing_content = output_file.read_text(encoding='utf-8')
    body = existing_content.split('---', 2)[-1] if existing_content.startswith('---') else existing_content
    existing = {}
    for index, (_, page_text) in enumerate(PAGE_PATTERN.findall(body), start=1):
        if '[TRANSLATION FAILED:' not in page_text and get_cyrillic_ratio(page_text) < 0.3:
            existing[index] = page_text.strip()
    return existing


def _pending_pages(pages: list, existing: dict) -> list:
    return [
        (index, marker, page_text)
        for index, (marker, page_text) in enumerate(pages, start=1)
        if index not in existing and page_text.strip()
    ]


def _translation_config(attempt: int):
    temperature = 0.3 + (attempt * 0.1)
    try:
        from google.genai import types
        return types.GenerateContentConfig(temperature=temperature)
    except ImportError:
        return {"temperature": temperature}


class BookTranslator:
    """Translates processed book from Russian to English using Gemini."""

    def __init__(self, api_key: str, output_dir: Path, model: str = MODEL_NAME_TRANSLATION,
                 client=None):
        self.api_key = api_key
        self.model = model
        self.output_dir = output_dir
        self._client = client
        self.semaphore = asyncio.Semaphore(3)  # Lower concurrency for translation

    @property
    def client(self):
        if self._client is None:
            try:
                self._client = create_genai_client(self.api_key)
            except RuntimeError as error:
                raise RuntimeError(
                    "google-genai is required for translation: pip install google-genai"
                ) from error
        return self._client

    async def _translate_once(self, text: str, attempt: int) -> str:
        prompt = TRANSLATION_RETRY_PROMPT if attempt > 0 else TRANSLATION_PROMPT
        prompt_text = f"{prompt}\n\nTEXT TO TRANSLATE:\n{text}"
        config = _translation_config(attempt)
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self.client.models.generate_content(
                model=self.model, contents=prompt_text, config=config,
            ),
        )
        return remove_repetition_loops(response.text.strip())

    async def _handle_cyrillic_retry(self, chunk_num: int, translated: str,
                                     attempt: int) -> bool:
        ratio = get_cyrillic_ratio(translated)
        print(f"  Chunk {chunk_num:02d} has {ratio:.0%} Cyrillic, retrying...", flush=True)
        if attempt >= MAX_RETRIES - 1:
            print(f"  Chunk {chunk_num:02d} WARNING: Could not fully translate, {ratio:.0%} Cyrillic remains", flush=True)
            return False
        await asyncio.sleep(BASE_RETRY_DELAY)
        return True

    async def _handle_failure(self, chunk_num: int, attempt: int, error: Exception) -> bool:
        print(f"  Chunk {chunk_num:02d} retry {attempt+1}/{MAX_RETRIES}: {str(error)[:50]}", flush=True)
        if attempt >= MAX_RETRIES - 1:
            print(f"  Chunk {chunk_num:02d} FAILED: {str(error)}", flush=True)
            return False
        await asyncio.sleep(BASE_RETRY_DELAY * (2 ** attempt))
        return True

    async def translate_chunk(self, text: str, chunk_num: int) -> tuple[int, str]:
        """Translate a single chunk of text with quality checks"""
        async with self.semaphore:
            for attempt in range(MAX_RETRIES):
                try:
                    translated = await self._translate_once(text, attempt)
                    if has_untranslated_cyrillic(translated, threshold=0.15):
                        if await self._handle_cyrillic_retry(chunk_num, translated, attempt):
                            continue
                    print(f"  Chunk {chunk_num:02d} translated ({len(text)} -> {len(translated)} chars)", flush=True)
                    return chunk_num, translated
                except Exception as error:  # noqa: BLE001 - provider/client errors vary
                    if not await self._handle_failure(chunk_num, attempt, error):
                        return chunk_num, f"[TRANSLATION FAILED: {str(error)[:100]}]\n\n{text}"
        return chunk_num, text  # pragma: no cover - loop always returns

    async def _translate_batches(self, pending: list) -> dict[int, str]:
        translated_pages = {}
        for start in range(0, len(pending), BATCH_SIZE):
            batch = pending[start:start + BATCH_SIZE]
            tasks = [self.translate_chunk(page_text.strip(), chunk_num)
                     for chunk_num, _marker, page_text in batch]
            results = await asyncio.gather(*tasks)
            for chunk_num, translated_text in results:
                translated_pages[chunk_num] = translated_text
            done = min(start + BATCH_SIZE, len(pending))
            print(f"\nProgress: {done}/{len(pending)} new pages\n")
        return translated_pages

    def _reconstruct_pages(self, pages: list, translated_pages: dict[int, str]) -> str:
        body = ""
        for index, (marker, _) in enumerate(pages, start=1):
            translated_text = translated_pages.get(index, "")
            if translated_text:
                body += f"\n{marker}\n{translated_text}\n"
        return body

    def _write_output(self, output_file: Path, content: str) -> Path:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(content, encoding='utf-8')
        print(f"\n{'='*60}")
        print(f"TRANSLATION COMPLETE: {output_file}")
        print(f"{'='*60}\n")
        return output_file

    async def translate_markdown(self, input_file: Path, output_file: Optional[Path] = None) -> Path:
        """Translate a markdown file from Russian to English."""
        if output_file is None:
            output_file = self.output_dir / f"{input_file.stem}_en.md"

        print(f"\n{'='*60}")
        print(f"TRANSLATING: {input_file.name} -> {output_file.name}")
        print(f"{'='*60}\n")

        content = input_file.read_text(encoding='utf-8')
        frontmatter, body = _split_frontmatter(content)
        pages = PAGE_PATTERN.findall(body)

        if not pages:
            print("No page markers found, translating entire document...")
            _, translated_body = await self.translate_chunk(body.strip(), 1)
            return self._write_output(output_file, frontmatter + "\n" + translated_body)

        print(f"Found {len(pages)} pages to translate\n")
        existing = _load_existing_translations(output_file)
        if existing:
            print(f"  Found {len(existing)} already translated pages\n")
        pending = _pending_pages(pages, existing)
        translated_pages = dict(existing)
        if not pending:
            print("All pages already translated!")
        else:
            print(f"Need to translate {len(pending)} pages (skipping {len(existing)} already done)\n")
            translated_pages.update(await self._translate_batches(pending))
        body = self._reconstruct_pages(pages, translated_pages)
        return self._write_output(output_file, frontmatter + body)

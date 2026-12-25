"""Определение дублей страниц по содержимому."""

import hashlib
import re

DEFAULT_DEDUPE_CHARS = 500


def content_fingerprint(text: str, max_chars: int = DEFAULT_DEDUPE_CHARS) -> str:
    """Стабильный отпечаток текста страницы (регистр и пробелы не важны)."""
    normalized = re.sub(r"\s+", " ", text or "").strip().lower()
    return hashlib.sha1(normalized[:max_chars].encode("utf-8")).hexdigest()

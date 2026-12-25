"""Источники TXT / Markdown / HTML — без OCR, одна страница на файл."""

from pathlib import Path
from typing import Optional

from ..models import Document, Page
from .htmlmd import html_to_markdown, normalize_markdown


def decode_bytes(data: bytes) -> str:
    """Decode a text file: UTF-8 (с BOM), затем cp1251, затем latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _single_page(path: Path, source_format: str, markdown: str, meta: Optional[dict] = None) -> Document:
    page_meta = {"filename": path.name, "source_path": str(path)}
    page_meta.update(meta or {})
    return Document(
        source_path=str(path),
        source_format=source_format,
        pages=[Page(page_no=1, source_format=source_format, markdown=markdown, meta=page_meta)],
        meta={"page_count": 1, "ocr_pages": 0},
    )


def load_text(path: Path, render_dir: Optional[Path] = None) -> Document:
    text = decode_bytes(path.read_bytes())
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return _single_page(path, "txt", text)


def load_markdown(path: Path, render_dir: Optional[Path] = None) -> Document:
    text = decode_bytes(path.read_bytes())
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return _single_page(path, "md", text)


def load_html(path: Path, render_dir: Optional[Path] = None) -> Document:
    html = decode_bytes(path.read_bytes())
    markdown, meta = html_to_markdown(html)
    return _single_page(path, "html", normalize_markdown(markdown), meta)

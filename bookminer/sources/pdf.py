"""Источник PDF: текстовый слой, если он есть; иначе рендер страницы для OCR.

Текст извлекается через pypdfium2 (без системных зависимостей); если его нет,
используется PyMuPDF (fitz). Страницы, где текстового слоя нет (скан),
рендерятся в JPEG в `render_dir` и помечаются `needs_ocr` — дальше их
обрабатывает выбранный OCR-движок.
"""

import logging
from pathlib import Path
from typing import Optional

try:
    import pypdfium2 as pdfium
except ImportError:  # pragma: no cover - зависит от окружения
    pdfium = None

try:
    import fitz  # PyMuPDF, опциональный fallback
except ImportError:  # pragma: no cover - зависит от окружения
    fitz = None

from ..config import MAX_IMAGE_SIZE, PDF_RENDER_QUALITY, TEXT_LAYER_MIN_CHARS
from ..models import Document, Page
from .base import SourceError

logger = logging.getLogger(__name__)

# Не увеличивать мелкие страницы больше чем в 4 раза (защита от гигантских картинок)
_MAX_RENDER_SCALE = 4.0


class _PdfiumPage:
    def __init__(self, page):
        self._page = page

    def get_text(self) -> str:
        textpage = self._page.get_textpage()
        try:
            return textpage.get_text_bounded() or ""
        finally:
            textpage.close()

    def get_size(self) -> tuple[float, float]:
        return self._page.get_size()

    def render(self, scale: float):
        bitmap = self._page.render(scale=scale)
        try:
            return bitmap.to_pil().convert("RGB")
        finally:
            bitmap.close()

    def close(self) -> None:
        self._page.close()


class _PdfiumDocument:
    def __init__(self, path: Path):
        self._pdf = pdfium.PdfDocument(str(path))

    def __len__(self) -> int:
        return len(self._pdf)

    def __getitem__(self, index: int):
        return _PdfiumPage(self._pdf[index])

    def close(self) -> None:
        self._pdf.close()


class _FitzPage:
    def __init__(self, page):
        self._page = page

    def get_text(self) -> str:
        return self._page.get_text("text") or ""

    def get_size(self) -> tuple[float, float]:
        rect = self._page.rect
        return rect.width, rect.height

    def render(self, scale: float):
        from PIL import Image

        pixmap = self._page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

    def close(self) -> None:
        pass


class _FitzDocument:
    def __init__(self, path: Path):
        self._doc = fitz.open(str(path))

    def __len__(self) -> int:
        return len(self._doc)

    def __getitem__(self, index: int):
        return _FitzPage(self._doc[index])

    def close(self) -> None:
        self._doc.close()


def _extract_text(page) -> str:
    return page.get_text()


def text_to_markdown(text: str) -> str:
    """Склеить строки PDF в абзацы и убрать переносы слов.

    PDF-текст приходит построчно. Пустая строка = граница абзаца; перенос
    `слово-\\nслово` склеивается (дефис убирается перед строчной буквой).
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    # Control characters from broken font encodings would leak into the dataset
    text = "".join(ch if ch in "\n\t" or ord(ch) >= 32 else " " for ch in text)
    paragraphs: list[str] = []
    current: list[str] = []

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue

        if current and current[-1].endswith("-"):
            if line[0].islower():
                current[-1] = current[-1][:-1] + line
            else:
                current[-1] = current[-1] + line
        else:
            current.append(line)

    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs).strip()


def _render_page(page, out_path: Path, max_size: int = MAX_IMAGE_SIZE) -> Path:
    width, height = page.get_size()
    longest = max(width, height) or 1
    scale = min(max_size / longest, _MAX_RENDER_SCALE)
    image = page.render(scale=scale)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, "JPEG", quality=PDF_RENDER_QUALITY)
    logger.debug("Rendered %s page -> %s (%dx%d)", out_path.name, out_path, image.width, image.height)
    return out_path


def _open(path: Path):
    if pdfium is not None:
        try:
            return _PdfiumDocument(path)
        except Exception as exc:  # pypdfium2 raises its own error types
            raise SourceError(f"Cannot open PDF {path}: {exc}") from exc
    if fitz is not None:
        try:
            return _FitzDocument(path)
        except Exception as exc:
            raise SourceError(f"Cannot open PDF {path}: {exc}") from exc
    raise SourceError(
        "PDF support requires pypdfium2 or PyMuPDF: "
        "pip install pypdfium2  # or: pip install PyMuPDF"
    )


def load(path: Path, render_dir: Optional[Path] = None) -> Document:
    """Открыть PDF и вернуть Document со страницами (текст или рендер для OCR)."""
    pdf = _open(path)
    pages: list[Page] = []
    try:
        for index in range(len(pdf)):
            pdf_page = pdf[index]
            try:
                try:
                    text = _extract_text(pdf_page)
                except Exception as exc:  # битый текстовый слой → пробуем OCR
                    logger.warning("PDF %s page %d: text extraction failed (%s)", path.name, index + 1, exc)
                    text = ""

                filename = f"{path.name}#page={index + 1}"
                if len(text.strip()) >= TEXT_LAYER_MIN_CHARS:
                    pages.append(Page(
                        page_no=index + 1,
                        source_format="pdf",
                        markdown=text_to_markdown(text),
                        meta={"filename": filename, "source_path": str(path), "has_text_layer": True},
                    ))
                    continue

                if render_dir is None:
                    raise SourceError(
                        f"{path}: page {index + 1} has no text layer; render_dir is required to OCR it"
                    )
                image_path = Path(render_dir) / f"{path.stem}_p{index + 1:04d}.jpg"
                if not image_path.exists() or image_path.stat().st_size == 0:
                    _render_page(pdf_page, image_path)
                pages.append(Page(
                    page_no=index + 1,
                    source_format="pdf",
                    markdown="",
                    meta={
                        "filename": filename,
                        "source_path": str(path),
                        "has_text_layer": False,
                        "needs_ocr": True,
                        "image_path": str(image_path),
                    },
                ))
            finally:
                pdf_page.close()
    finally:
        pdf.close()

    if not pages:
        raise SourceError(f"PDF has no pages: {path}")
    return Document(
        source_path=str(path),
        source_format="pdf",
        pages=pages,
        meta={"page_count": len(pages), "ocr_pages": sum(1 for p in pages if p.needs_ocr)},
    )


def needs_ocr(path: Path, min_chars: int = TEXT_LAYER_MIN_CHARS) -> bool:
    """True, если хотя бы одна страница PDF не имеет текстового слоя."""
    pdf = _open(path)
    try:
        for index in range(len(pdf)):
            pdf_page = pdf[index]
            try:
                try:
                    text = _extract_text(pdf_page)
                except Exception:
                    text = ""
            finally:
                pdf_page.close()
            if len(text.strip()) < min_chars:
                return True
    finally:
        pdf.close()
    return False

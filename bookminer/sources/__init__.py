"""Единый слой входных форматов.

Любой поддерживаемый вход приводится к `Document` со списком `Page`
(page_no, source_format, markdown, meta). Текстовые форматы и PDF с текстовым
слоем не требуют OCR; фото и страницы скана помечены `needs_ocr`.

Поддержано: jpg/jpeg/png/webp/heic, pdf, epub, docx, txt, md, html/htm.
"""

from pathlib import Path
from typing import Optional

from ..config import SUPPORTED_FORMATS
from ..models import Document, Page
from . import docx as docx_source
from . import epub as epub_source
from . import pdf as pdf_source
from . import text as text_source
from .base import SourceError, UnsupportedFormatError
from .images import (
    get_image_files,
    load_images,
    natural_sort_key,
    optimize_image,
)

SOURCE_EXTENSIONS = {
    **{ext: "image" for ext in SUPPORTED_FORMATS},
    ".pdf": "pdf",
    ".epub": "epub",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".html": "html",
    ".htm": "html",
}


def detect_format(path: Path) -> Optional[str]:
    """Вернуть тип источника по расширению или None."""
    return SOURCE_EXTENSIONS.get(path.suffix.lower())


def is_supported(path: Path) -> bool:
    return detect_format(path) is not None


def discover_input_files(path: Path) -> list[Path]:
    """Список поддерживаемых файлов: один файл или папка (natural sort)."""
    path = Path(path)
    if path.is_file():
        if not is_supported(path):
            raise UnsupportedFormatError(
                f"Unsupported input format: {path.suffix or path.name} ({path})"
            )
        return [path]

    if path.is_dir():
        files = [
            child for child in path.iterdir()
            if child.is_file() and not child.name.startswith(".") and is_supported(child)
        ]
        return sorted(files, key=natural_sort_key)

    raise SourceError(f"Input path does not exist: {path}")


def load_document(path: Path, render_dir: Optional[Path] = None) -> Document:
    """Разобрать один файл в Document."""
    path = Path(path)
    source_format = detect_format(path)
    if source_format is None:
        raise UnsupportedFormatError(
            f"Unsupported input format: {path.suffix or path.name} ({path})"
        )

    if source_format == "image":
        document = load_images([path])
        document.source_path = str(path)
        return document
    if source_format == "pdf":
        return pdf_source.load(path, render_dir=render_dir)
    if source_format == "epub":
        return epub_source.load(path, render_dir=render_dir)
    if source_format == "docx":
        return docx_source.load(path, render_dir=render_dir)
    if source_format == "html":
        return text_source.load_html(path, render_dir=render_dir)
    if source_format == "md":
        return text_source.load_markdown(path, render_dir=render_dir)
    return text_source.load_text(path, render_dir=render_dir)


def load_input(path: Path, render_dir: Optional[Path] = None) -> Document:
    """Разобрать файл или папку и слить всё в один Document.

    Папка с фотографиями = книга постранично (как раньше). Несколько текстовых
    документов в папке склеиваются в один Document в natural-порядке имён.
    """
    path = Path(path)
    files = discover_input_files(path)
    if not files:
        raise SourceError(f"No supported input files in {path}")
    if render_dir is not None:
        Path(render_dir).mkdir(parents=True, exist_ok=True)

    if all(detect_format(file) == "image" for file in files):
        document = load_images(files)
        if path.is_file():
            document.source_path = str(path)
        return document

    pages: list[Page] = []
    documents = [load_document(file, render_dir=render_dir) for file in files]
    for document in documents:
        for page in document.pages:
            page.page_no = len(pages) + 1
            pages.append(page)

    formats = sorted({page.source_format for page in pages})
    source_format = formats[0] if len(formats) == 1 else "mixed"
    return Document(
        source_path=str(path),
        source_format=source_format,
        pages=pages,
        meta={
            "files": [str(file) for file in files],
            "page_count": len(pages),
        },
    )


def input_needs_ocr(path: Path) -> bool:
    """True, если хотя бы одной странице входа нужен OCR.

    Для PDF проверяется только текстовый слой (без рендера), чтобы CLI мог
    не запрашивать API-ключ для текстовых документов.
    """
    for file in discover_input_files(path):
        source_format = detect_format(file)
        if source_format == "image":
            return True
        if source_format == "pdf" and pdf_source.needs_ocr(file):
            return True
    return False


__all__ = [
    "Document",
    "Page",
    "SourceError",
    "UnsupportedFormatError",
    "SOURCE_EXTENSIONS",
    "detect_format",
    "discover_input_files",
    "get_image_files",
    "input_needs_ocr",
    "is_supported",
    "load_document",
    "load_input",
    "load_images",
    "natural_sort_key",
    "optimize_image",
]

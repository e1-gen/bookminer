"""Источник: папка с фотографиями страниц.

Перенесено из scanner.py без изменения логики.
`load_images()` превращает файлы в общий Document/Page.
"""

import re
from pathlib import Path

from PIL import Image

from ..config import MAX_IMAGE_SIZE, SUPPORTED_FORMATS
from ..models import Document, Page

# HEIC/HEIF не поддерживается Pillow из коробки
try:  # pragma: no cover - зависит от окружения
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pillow_heif = None


def natural_sort_key(path: Path) -> list:
    """Natural sort key for filenames with numbers (1, 2, 10 instead of 1, 10, 2)"""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', path.stem)]


# ============================================================================

def optimize_image(image_path: Path, max_size: int = MAX_IMAGE_SIZE) -> Image.Image:
    """Load and optimize image for API (resize if needed, handles large files)"""
    # Increase PIL limit for large images (default 178M pixels)
    Image.MAX_IMAGE_PIXELS = 300_000_000

    with Image.open(image_path) as source:
        # Convert all non-RGB modes (RGBA/P/LA/HEIC/etc.) to RGB and load eagerly.
        img = source.convert("RGB")

    # Resize if too large (always resize big images to save memory and API costs)
    width, height = img.size
    if max(width, height) > max_size:
        ratio = max_size / max(width, height)
        new_size = (int(width * ratio), int(height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    return img

def get_image_files(input_dir: Path) -> list[Path]:
    """Get sorted list of image files from directory (natural sort for any filenames)"""
    files = []
    for ext in SUPPORTED_FORMATS:
        files.extend(input_dir.glob(f"*{ext}"))
        files.extend(input_dir.glob(f"*{ext.upper()}"))

    # Natural sort: works with any filenames (1.jpg, 2.jpg, 10.jpg or IMG_001, IMG_002, etc.)
    return sorted(files, key=natural_sort_key)


def load_images(image_files: list[Path]) -> Document:
    """Фотографии страниц → Document: одна страница = один файл, требует OCR."""
    pages = []
    for index, path in enumerate(image_files, start=1):
        pages.append(Page(
            page_no=index,
            source_format="image",
            markdown="",
            meta={
                "filename": path.name,
                "source_path": str(path),
                "needs_ocr": True,
                "image_path": str(path),
            },
        ))
    return Document(
        source_path=str(image_files[0].parent) if image_files else "",
        source_format="image",
        pages=pages,
        meta={"page_count": len(pages)},
    )


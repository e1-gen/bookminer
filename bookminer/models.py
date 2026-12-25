"""Модели данных: страница/документ источника, результат страницы, прогресс книги.

`Page`/`Document` — общий формат для всех входных форматов.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Page:
    """Единица документа после разбора источника.

    Для текстовых источников и PDF с текстовым слоем `markdown` заполнен сразу и
    `needs_ocr` = False. Для фото и страниц скана `needs_ocr` = True, а в
    `meta["image_path"]` лежит файл изображения для OCR.
    """
    page_no: int  # 1-based index within the document
    source_format: str  # image | pdf | epub | docx | txt | md | html
    markdown: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def needs_ocr(self) -> bool:
        return bool(self.meta.get("needs_ocr"))

    @property
    def image_path(self) -> Optional[str]:
        return self.meta.get("image_path")


@dataclass
class Document:
    """Набор страниц одного источника в едином формате."""
    source_path: str
    source_format: str
    pages: list = field(default_factory=list)  # List[Page]
    meta: dict = field(default_factory=dict)


@dataclass
class PageResult:
    """Result of processing a single page"""
    page_number: int  # Index in file order (1-based)
    filename: str
    status: str  # 'success', 'error', 'skipped'
    text: Optional[str] = None
    error: Optional[str] = None
    tokens_used: int = 0
    processing_time: float = 0.0
    timestamp: str = ""
    # Page order detection
    detected_page_num: Optional[int] = None  # Page number detected from image
    page_num_confidence: str = "none"  # 'high', 'low', 'none'
    # Provenance and token breakdown. Empty/None in old checkpoints.
    source_format: str = ""  # image | pdf | epub | docx | txt | md | html
    source_path: str = ""
    engine: str = ""  # gemini | local | openai | grok | dashscope | openrouter | mock
    model: str = ""
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    cost_note: Optional[str] = None

@dataclass
class BookProgress:
    """Checkpoint data for a book"""
    book_id: str
    total_pages: int
    processed_pages: int
    last_page: int
    start_time: str
    last_update: str
    total_tokens: int
    results: list  # List of PageResult dicts


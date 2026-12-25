"""Источник DOCX: абзацы, заголовки, списки и таблицы → Markdown."""

import re
from pathlib import Path
from typing import Optional

from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from ..models import Document, Page
from .base import SourceError

_HEADING_RE = re.compile(r"^(?:Heading|Заголовок)\s*(\d+)$", re.IGNORECASE)
_QUOTE_STYLES = {"Quote", "IntenseQuote", "Цитата"}


def _style_ids(paragraph: Paragraph) -> tuple[str, str]:
    style = paragraph.style
    return (getattr(style, "style_id", "") or ""), (style.name or "")


def _heading_level(paragraph: Paragraph) -> Optional[int]:
    style_id, style_name = _style_ids(paragraph)
    match = re.match(r"^Heading(\d+)$", style_id)
    if match:
        return int(match.group(1))
    match = _HEADING_RE.match(style_name)
    if match:
        return int(match.group(1))
    if style_id in ("Title", "Subtitle"):
        return 1
    return None


def _list_prefix(paragraph: Paragraph) -> str:
    style_id, style_name = _style_ids(paragraph)
    if style_id.startswith("ListBullet") or style_name.startswith("List Bullet"):
        return "- "
    if style_id.startswith("ListNumber") or style_name.startswith("List Number"):
        return "1. "
    return ""


def _quote_prefix(paragraph: Paragraph) -> str:
    style_id, style_name = _style_ids(paragraph)
    if style_id in _QUOTE_STYLES or style_name in _QUOTE_STYLES:
        return "> "
    return ""


def _paragraph_markdown(paragraph: Paragraph) -> str:
    text = ""
    for run in paragraph.runs:
        chunk = run.text
        if not chunk:
            continue
        if run.bold and run.italic:
            chunk = f"***{chunk}***"
        elif run.bold:
            chunk = f"**{chunk}**"
        elif run.italic:
            chunk = f"*{chunk}*"
        text += chunk

    # Гиперссылки в python-docx не входят в runs, но входят в paragraph.text
    if not text.strip():
        text = paragraph.text

    text = text.strip()
    if not text:
        return ""

    level = _heading_level(paragraph)
    if level:
        return f"{'#' * min(max(level, 1), 6)} {text}"

    prefix = _quote_prefix(paragraph) + _list_prefix(paragraph)
    return f"{prefix}{text}".strip()


def _cell_text(cell) -> str:
    text = " ".join(part.strip() for part in cell.text.split("\n") if part.strip())
    return text.replace("|", "\\|")


def _table_markdown(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [_cell_text(cell) for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""

    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def load(path: Path, render_dir: Optional[Path] = None) -> Document:
    try:
        document = DocxDocument(str(path))
    except Exception as exc:
        raise SourceError(f"Cannot open DOCX {path}: {exc}") from exc

    blocks: list[str] = []
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            block = _paragraph_markdown(Paragraph(child, document))
        elif child.tag == qn("w:tbl"):
            block = _table_markdown(Table(child, document))
        else:
            continue
        if block:
            blocks.append(block)

    markdown = "\n\n".join(blocks).strip()
    if not markdown:
        raise SourceError(f"DOCX has no text content: {path}")

    properties = document.core_properties
    page = Page(
        page_no=1,
        source_format="docx",
        markdown=markdown,
        meta={
            "filename": path.name,
            "source_path": str(path),
            "title": properties.title or "",
            "author": properties.author or "",
        },
    )
    return Document(
        source_path=str(path),
        source_format="docx",
        pages=[page],
        meta={
            "title": properties.title or "",
            "author": properties.author or "",
            "language": properties.language or "",
            "page_count": 1,
            "ocr_pages": 0,
        },
    )

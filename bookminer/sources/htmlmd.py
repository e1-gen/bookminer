"""HTML → Markdown (общий конвертер для HTML-файлов и EPUB)."""

import re
from typing import Tuple

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

try:  # markdownify — удобная, но не обязательная зависимость
    from markdownify import markdownify as _markdownify
except ImportError:  # pragma: no cover - зависит от окружения
    _markdownify = None

# Теги, содержимое которых в датасет не попадает
_DROP_TAGS = ("script", "style", "noscript", "template")
_WRAP_TAGS = {
    "strong": ("**", "**"), "b": ("**", "**"),
    "em": ("*", "*"), "i": ("*", "*"),
    "code": ("`", "`"),
}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "header", "footer", "main",
    "aside", "figure", "figcaption", "li", "dt", "dd", "tr", "td", "th",
}

_WS_RE = re.compile(r"[ \t]+\n")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")
_SPACE_RE = re.compile(r"\s+")


def normalize_markdown(text: str) -> str:
    """Убрать хвостовые пробелы и лишние пустые строки."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub("\n", text)
    text = _MANY_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def _child_text(node, walk) -> str:
    return "".join(walk(child) for child in node.children)


def _render_heading(node, walk) -> str:
    inner = _child_text(node, walk).strip()
    if not inner:
        return ""
    return f"\n\n{'#' * int(node.name[1])} {inner}\n\n"


def _render_wrapped(node, walk) -> str:
    left, right = _WRAP_TAGS[(node.name or "").lower()]
    inner = _child_text(node, walk).strip()
    return f"{left}{inner}{right}" if inner else ""


def _render_pre(node, walk) -> str:
    inner = node.get_text("\n").strip("\n")
    return f"\n\n```\n{inner}\n```\n\n"


def _render_list(node, walk) -> str:
    lines = []
    ordered = (node.name or "").lower() == "ol"
    for index, item in enumerate(node.find_all("li", recursive=False), start=1):
        inner = _SPACE_RE.sub(" ", _child_text(item, walk)).strip()
        if inner:
            bullet = f"{index}." if ordered else "-"
            lines.append(f"{bullet} {inner}")
    return ("\n\n" + "\n".join(lines) + "\n\n") if lines else ""


def _render_quote(node, walk) -> str:
    inner = _child_text(node, walk).strip()
    lines = [_SPACE_RE.sub(" ", line).strip() for line in inner.splitlines()]
    lines = [line for line in lines if line]
    return ("\n\n" + "\n".join(f"> {line}" for line in lines) + "\n\n") if lines else ""


def _render_link(node, walk) -> str:
    href = node.get("href", "") or ""
    inner = _child_text(node, walk).strip()
    if not href:
        return inner
    return f"[{inner or href}]({href})"


def _render_image(node, walk) -> str:
    alt = node.get("alt", "") or ""
    src = node.get("src", "") or ""
    return f"![{alt}]({src})" if src else ""


def _render_table(node, walk) -> str:
    rows = []
    for row in node.find_all("tr"):
        cells = []
        for cell in row.find_all(["th", "td"], recursive=False):
            text = _child_text(cell, walk)
            cells.append(_SPACE_RE.sub(" ", text).strip())
        if cells:
            rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    columns = max(row.count("|") - 1 for row in rows)
    rows.insert(1, "| " + " | ".join(["---"] * max(columns, 1)) + " |")
    return "\n\n" + "\n".join(rows) + "\n\n"


def _render_block(node, walk) -> str:
    inner = _child_text(node, walk)
    if (node.name or "").lower() not in _BLOCK_TAGS:
        return inner
    stripped = inner.strip()
    return f"\n\n{stripped}\n\n" if stripped else ""


def _render_br(node, walk) -> str:
    return "  \n"


def _render_hr(node, walk) -> str:
    return "\n\n---\n\n"


_RENDERERS = {
    "h1": _render_heading, "h2": _render_heading, "h3": _render_heading,
    "h4": _render_heading, "h5": _render_heading, "h6": _render_heading,
    "br": _render_br, "hr": _render_hr,
    "strong": _render_wrapped, "b": _render_wrapped,
    "em": _render_wrapped, "i": _render_wrapped, "code": _render_wrapped,
    "pre": _render_pre, "ul": _render_list, "ol": _render_list,
    "blockquote": _render_quote, "a": _render_link, "img": _render_image,
    "table": _render_table,
}


def _walk_html(node) -> str:
    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return _SPACE_RE.sub(" ", str(node))
    if not isinstance(node, Tag):
        return ""
    name = (node.name or "").lower()
    if name in _DROP_TAGS:
        return ""
    return _RENDERERS.get(name, _render_block)(node, _walk_html)


def _fallback_markdown(html: str) -> str:
    """Небольшой встроенный HTML → Markdown конвертер для окружений без markdownify."""
    soup = BeautifulSoup(html, "html.parser")
    return normalize_markdown(_walk_html(soup))


def html_to_markdown(html: str) -> Tuple[str, dict]:
    """Convert HTML to Markdown.

    Returns (markdown, meta) where meta contains the document title (if any).
    """
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title:
        title = soup.title.get_text(" ", strip=True)

    for tag in soup(_DROP_TAGS):
        tag.decompose()

    node = soup.body or soup
    if _markdownify is not None:
        markdown = _markdownify(
            str(node),
            heading_style="ATX",
            bullets="-",
            strip=["script", "style", "noscript"],
        )
    else:
        markdown = _fallback_markdown(str(node))
    return normalize_markdown(markdown), {"title": title}

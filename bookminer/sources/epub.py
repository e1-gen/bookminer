"""Источник EPUB: spine → XHTML-главы → Markdown.

EPUB — это zip: `META-INF/container.xml` указывает на OPF-файл, в OPF лежат
манифест и порядок spine. Каждая глава spine становится страницей документа.
"""

import posixpath
import urllib.parse
import zipfile
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree as ET

from ..models import Document, Page
from .base import SourceError
from .htmlmd import html_to_markdown, normalize_markdown

_CONTAINER = "META-INF/container.xml"
_HTML_TYPES = ("application/xhtml+xml", "text/html")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(element, name: str):
    return [child for child in element if _local(child.tag) == name]


def _first_text(element, name: str) -> str:
    for child in element.iter():
        if _local(child.tag) == name and child.text:
            return child.text.strip()
    return ""


def _normalize_opf_path(full_path: str) -> str:
    normalized = posixpath.normpath(urllib.parse.unquote(full_path))
    if (normalized.startswith("../") or normalized.startswith("/")
            or normalized == ".."):
        raise SourceError(f"EPUB contains unsafe OPF path: {normalized}")
    return normalized


def _parse_container_rootfile(data: bytes) -> str:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise SourceError(f"Invalid EPUB container.xml: {exc}") from exc
    for element in root.iter():
        if _local(element.tag) == "rootfile":
            full_path = element.get("full-path")
            if full_path:
                return _normalize_opf_path(full_path)
    raise SourceError("EPUB container.xml has no rootfile full-path")


def _read_container_rootfile(zf: zipfile.ZipFile) -> str:
    try:
        data = zf.read(_CONTAINER)
    except KeyError as exc:
        raise SourceError("EPUB is missing META-INF/container.xml") from exc
    return _parse_container_rootfile(data)


def _safe_join(base_dir: str, href: str) -> str:
    """Join an OPF-relative href and refuse paths escaping the archive root."""
    href = urllib.parse.unquote(href.split("#", 1)[0])
    joined = posixpath.normpath(posixpath.join(base_dir, href))
    if joined.startswith("../") or joined.startswith("/") or joined == "..":
        raise SourceError(f"EPUB contains unsafe path: {href}")
    return joined


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _load_opf(zf: zipfile.ZipFile):
    opf_path = _read_container_rootfile(zf)
    try:
        opf_data = zf.read(opf_path)
    except KeyError as exc:
        raise SourceError(f"EPUB OPF not found: {opf_path}") from exc

    try:
        opf = ET.fromstring(opf_data)
    except ET.ParseError as exc:
        raise SourceError(f"Invalid EPUB OPF {opf_path}: {exc}") from exc
    return opf, opf_path


def _parse_manifest(opf) -> dict[str, dict]:
    manifest: dict[str, dict] = {}
    for element in opf.iter():
        if _local(element.tag) != "item":
            continue
        item_id = element.get("id")
        href = element.get("href")
        if not item_id or not href:
            continue
        manifest[item_id] = {
            "href": href,
            "media_type": (element.get("media-type") or "").lower(),
            "properties": (element.get("properties") or "").split(),
        }
    return manifest


def _parse_spine_ids(opf) -> list[str]:
    spine_ids: list[str] = []
    for element in opf.iter():
        if _local(element.tag) != "itemref":
            continue
        if (element.get("linear") or "yes").lower() == "no":
            continue
        idref = element.get("idref")
        if idref:
            spine_ids.append(idref)
    return spine_ids


def _chapter_items(manifest: dict[str, dict], spine_ids: list[str]) -> list[dict]:
    if not spine_ids:
        return [
            item for item in manifest.values()
            if item["media_type"] in _HTML_TYPES and "nav" not in item["properties"]
        ]

    chapters: list[dict] = []
    for idref in spine_ids:
        item = manifest.get(idref)
        if not item:
            continue
        if item["media_type"] and item["media_type"] not in _HTML_TYPES:
            continue
        if "nav" in item["properties"]:
            continue
        chapters.append(item)
    return chapters


def _read_chapters(zf: zipfile.ZipFile, opf_dir: str, chapters: list[dict],
                   path: Path) -> list[Page]:
    pages: list[Page] = []
    for item in chapters:
        zip_name = _safe_join(opf_dir, item["href"])
        try:
            raw = zf.read(zip_name)
        except KeyError:
            continue

        markdown, html_meta = html_to_markdown(_decode(raw))
        markdown = normalize_markdown(markdown)
        if not markdown:
            continue
        pages.append(Page(
            page_no=len(pages) + 1,
            source_format="epub",
            markdown=markdown,
            meta={
                "filename": zip_name,
                "source_path": str(path),
                "title": html_meta.get("title") or "",
            },
        ))
    return pages


def load(path: Path, render_dir: Optional[Path] = None) -> Document:
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise SourceError(f"Cannot open EPUB {path}: {exc}") from exc

    with zf:
        opf, opf_path = _load_opf(zf)
        opf_dir = posixpath.dirname(opf_path)
        chapters = _chapter_items(_parse_manifest(opf), _parse_spine_ids(opf))
        if not chapters:
            raise SourceError(f"EPUB has no readable spine chapters: {path}")
        pages = _read_chapters(zf, opf_dir, chapters, path)

    if not pages:
        raise SourceError(f"EPUB has no text content: {path}")

    title = _first_text(opf, "title")
    language = _first_text(opf, "language")
    creator = _first_text(opf, "creator")

    return Document(
        source_path=str(path),
        source_format="epub",
        pages=pages,
        meta={
            "title": title,
            "language": language,
            "creator": creator,
            "chapter_count": len(pages),
            "page_count": len(pages),
            "ocr_pages": 0,
        },
    )

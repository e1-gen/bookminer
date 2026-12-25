"""Экспорт датасета: pages/*.md, book.md, dataset.jsonl и manifest.json.

Один запуск `bookminer run` создаёт самодостаточную папку `output/<book_id>/`:

  book.md             — итоговая книга (тот же markdown, что output/<book_id>.md)
  pages/0001.md       — очищенный текст каждой сохранённой страницы
  dataset.jsonl       — по записи на страницу (см. dataset.schema.json)
  dataset.schema.json — JSON Schema записей dataset.jsonl
  quality.json        — отчёт очистки (флаги, причины, выброшенные страницы)
  manifest.json       — версии, параметры, счётчики и оценка стоимости

Датасет содержит только страницы, которые политика очистки оставила
(`--keep-flags`). Выброшенные страницы перечислены в quality.json и в счётчиках
manifest.json, поэтому ничего не теряется молча.
"""

import json
import os
import platform
import re
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Optional

from .. import __version__
from ..config import MODEL_PRICING
from ..models import BookProgress, Document
from .schema import DATASET_SCHEMA, schema_text, validate_record

SCHEMA_VERSION = "1.0"
PAGE_FILE_RE = re.compile(r"^\d{4,}\.md$")

_EXT_FORMAT = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".webp": "image",
    ".heic": "image",
    ".pdf": "pdf",
    ".epub": "epub",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".html": "html",
    ".htm": "html",
}

_VERSION_PACKAGES = (
    "google-genai",
    "openai",
    "Pillow",
    "pillow-heif",
    "reportlab",
    "pypdfium2",
    "python-docx",
    "markdownify",
    "beautifulsoup4",
    "jsonschema",
)


@dataclass
class DatasetExportResult:
    """Что и куда записал DatasetExporter."""

    directory: Path
    book_file: Path
    pages_dir: Path
    dataset_file: Path
    manifest_file: Path
    quality_file: Path
    schema_file: Path
    record_count: int
    manifest: dict

    @property
    def files(self) -> list[Path]:
        return [self.book_file, self.dataset_file, self.manifest_file,
                self.quality_file, self.schema_file]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _infer_source_format(filename: str) -> str:
    stem = str(filename or "").split("#", 1)[0]
    return _EXT_FORMAT.get(Path(stem).suffix.lower(), "unknown")


def _page_meta(document: Optional[Document]) -> dict:
    if document is None:
        return {}
    return {page.page_no: page for page in document.pages}


def _source_for_page(result: dict, page, document: Optional[Document]) -> tuple[str, str, str]:
    """Вернуть (format, path, filename) страницы с фолбэками для старых checkpoint."""
    filename = ""
    source_path = ""
    source_format = ""

    if page is not None:
        source_format = page.source_format or ""
        filename = page.meta.get("filename") or ""
        source_path = page.meta.get("source_path") or ""

    filename = filename or result.get("source_filename") or result.get("filename") or ""
    source_path = source_path or result.get("source_path") or ""
    if not source_path and document is not None:
        source_path = document.source_path or ""
    if not source_format:
        source_format = result.get("source_format") or _infer_source_format(filename or source_path)

    return source_format or "unknown", source_path, filename


def _engine_for_page(result: dict, params: dict) -> tuple[Optional[str], Optional[str]]:
    engine = result.get("engine")
    model = result.get("model")
    if engine:
        return engine, model or None
    # Старый checkpoint: движок не сохранён, но токены говорят, что был OCR.
    if int(result.get("tokens_used") or 0) > 0:
        return params.get("engine"), params.get("model")
    return None, None


def _package_versions() -> dict:
    versions = {}
    for name in _VERSION_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _write_json(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _relative(path: Optional[Path], base: Path) -> Optional[str]:
    if path is None:
        return None
    return Path(os.path.relpath(Path(path), base)).as_posix()


def _cost_report(results: list[dict], params: dict) -> dict:
    """Оценка стоимости OCR по фактическим input/output токенам.

    Цены берутся из config.MODEL_PRICING (README). Если модель неизвестна или
    checkpoint старый и не содержит разбивки токенов, оценка не выдумывается:
    estimated_usd = null с объяснением в note.
    """
    total_tokens = sum(int(r.get("tokens_used") or 0) for r in results)
    ocr_results = [r for r in results if _engine_for_page(r, params)[0]]

    if not ocr_results:
        return {
            "currency": "USD",
            "estimated_usd": 0.0,
            "tokens_total": total_tokens,
            "input_tokens": 0,
            "output_tokens": 0,
            "pricing": None,
            "note": "No OCR API calls: the source already contained text.",
        }

    complete = all(r.get("input_tokens") is not None and r.get("output_tokens") is not None
                   for r in ocr_results)
    input_tokens = sum(int(r.get("input_tokens") or 0) for r in ocr_results)
    output_tokens = sum(int(r.get("output_tokens") or 0) for r in ocr_results)

    if not complete:
        return {
            "currency": "USD",
            "estimated_usd": None,
            "tokens_total": total_tokens,
            "input_tokens": None,
            "output_tokens": None,
            "pricing": None,
            "note": "Input/output token breakdown is unavailable "
                    "(checkpoint from an older version); total tokens kept in tokens_total.",
        }

    # Считаем по фактической модели каждой страницы, а не только по
    # params["model"] (локальный движок может сам выбрать модель, движки — смешиваться).
    groups: dict[tuple[str, str], list[dict]] = {}
    for result in ocr_results:
        engine, model = _engine_for_page(result, params)
        groups.setdefault((engine or "", model or ""), []).append(result)

    estimate = 0.0
    pricing_rows = []
    for (engine, model), results in sorted(groups.items()):
        if engine == "local":
            pricing_rows.append({"engine": engine, "model": model or None,
                                 "input_per_million": 0.0,
                                 "output_per_million": 0.0,
                                 "source": "local endpoint: no API cost"})
            continue
        pricing = MODEL_PRICING.get(model)
        if pricing is None:
            return {
                "currency": "USD",
                "estimated_usd": None,
                "tokens_total": total_tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "pricing": None,
                "note": f"No price table for model {model!r}; "
                        "fill MODEL_PRICING in bookminer/config.py.",
            }
        group_input = sum(int(r.get("input_tokens") or 0) for r in results)
        group_output = sum(int(r.get("output_tokens") or 0) for r in results)
        estimate += (group_input / 1_000_000) * pricing["input_per_million"] \
            + (group_output / 1_000_000) * pricing["output_per_million"]
        pricing_rows.append({
            "engine": engine,
            "model": model,
            "input_per_million": pricing["input_per_million"],
            "output_per_million": pricing["output_per_million"],
            "source": "MODEL_PRICING in bookminer/config.py (README cost table)",
        })

    pricing_value = pricing_rows[0] if len(pricing_rows) == 1 else pricing_rows
    note = "Rough OCR-only estimate from provider-reported tokens; excludes translation."
    if pricing_rows and all(row["input_per_million"] == 0 for row in pricing_rows):
        note = "Local OCR endpoint: no per-token API cost; excludes translation."
    return {
        "currency": "USD",
        "estimated_usd": round(estimate, 6),
        "tokens_total": total_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "pricing": pricing_value,
        "note": note,
    }


class DatasetExporter:
    """Пишет страницы, JSONL, markdown книги и manifest в output/<book_id>/."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)

    def export(self, book_id: str, progress: BookProgress, render, *,
               document: Optional[Document] = None,
               input_path: Optional[Path] = None,
               params: Optional[dict] = None,
               pdf_file: Optional[Path] = None,
               translated_file: Optional[Path] = None,
               translated_pdf_file: Optional[Path] = None) -> DatasetExportResult:
        params = dict(params or {})
        directory = self.output_dir / book_id
        pages_dir = directory / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)

        page_by_no = _page_meta(document)
        result_by_page = render.result_by_page
        records = []
        page_files: set[str] = set()

        for quality, text in render.cleanup.outputs:
            page_no = quality.page_number
            result = result_by_page.get(page_no, {})
            page = page_by_no.get(page_no)
            source_format, source_path, source_filename = _source_for_page(result, page, document)
            engine, model = _engine_for_page(result, params)

            record = {
                "book_id": book_id,
                "page_no": page_no,
                "source": source_format,
                "source_path": source_path,
                "source_filename": source_filename,
                "engine": engine,
                "model": model,
                "markdown": text,
                "quality": {
                    "flag": quality.flag.value,
                    "action": quality.action,
                    "chars": quality.chars,
                    "lines": quality.lines,
                    "removed_lines": quality.removed_lines,
                    "duplicate_of": quality.duplicate_of,
                    "reasons": list(quality.reasons),
                },
                "timestamps": {
                    "processed_at": result.get("timestamp") or progress.start_time,
                    "scan_started_at": progress.start_time,
                },
                "tokens_used": int(result.get("tokens_used") or 0),
            }

            errors = validate_record(record)
            if errors:
                raise ValueError(
                    f"dataset record for page {page_no} is invalid: {'; '.join(errors)}"
                )
            records.append(record)

            page_name = f"{page_no:04d}.md"
            page_files.add(page_name)
            with open(pages_dir / page_name, "w", encoding="utf-8") as f:
                f.write(text.rstrip() + "\n")

        # --dataset-only после смены --keep-flags не должен оставлять чужие файлы
        for stale in pages_dir.iterdir():
            if stale.is_file() and PAGE_FILE_RE.match(stale.name) and stale.name not in page_files:
                stale.unlink()

        dataset_file = directory / "dataset.jsonl"
        with open(dataset_file, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        book_file = directory / "book.md"
        source_book = Path(render.output_file)
        if source_book.resolve() != book_file.resolve():
            if not source_book.exists():
                raise FileNotFoundError(f"book markdown not found: {source_book}")
            book_file.write_text(source_book.read_text(encoding="utf-8"), encoding="utf-8")

        quality_file = directory / "quality.json"
        render.cleanup.save_report(quality_file, book_id=book_id)

        schema_file = directory / "dataset.schema.json"
        schema_file.write_text(schema_text(), encoding="utf-8")

        manifest = self._build_manifest(
            book_id=book_id,
            progress=progress,
            render=render,
            records=records,
            directory=directory,
            document=document,
            input_path=input_path,
            params=params,
            pdf_file=pdf_file,
            translated_file=translated_file,
            translated_pdf_file=translated_pdf_file,
        )
        manifest_file = directory / "manifest.json"
        _write_json(manifest_file, manifest)

        return DatasetExportResult(
            directory=directory,
            book_file=book_file,
            pages_dir=pages_dir,
            dataset_file=dataset_file,
            manifest_file=manifest_file,
            quality_file=quality_file,
            schema_file=schema_file,
            record_count=len(records),
            manifest=manifest,
        )

    def _build_manifest(self, *, book_id, progress, render, records, directory,
                        document, input_path, params, pdf_file,
                        translated_file, translated_pdf_file) -> dict:
        counts = render.cleanup.counts()
        if document is not None:
            ocr_pages = sum(1 for page in document.pages if page.needs_ocr)
        else:
            ocr_pages = sum(1 for r in progress.results if _engine_for_page(r, params)[0])

        source_files = []
        if document is not None:
            raw_files = document.meta.get("files") or []
            if not raw_files:
                raw_files = [page.meta.get("source_path") for page in document.pages
                             if page.meta.get("source_path")]
        else:
            # --dataset-only: markdown/checkpoint already contain per-page provenance.
            raw_files = [r.get("source_path") for r in progress.results if r.get("source_path")]
        source_files = sorted({str(Path(f)) for f in raw_files if f})

        if document is not None:
            source_path = str(document.source_path)
        elif input_path is not None:
            source_path = str(input_path)
        else:
            source_path = source_files[0] if source_files else ""
        source_format = document.source_format if document is not None else (
            records[0]["source"] if records else "unknown")

        outputs = {
            "book": "book.md",
            "pages": "pages/",
            "dataset": "dataset.jsonl",
            "manifest": "manifest.json",
            "schema": "dataset.schema.json",
            "quality": "quality.json",
            "legacy_book": _relative(Path(render.output_file), directory),
        }
        if pdf_file is not None:
            outputs["pdf"] = _relative(pdf_file, directory)
        if translated_file is not None:
            outputs["translation"] = _relative(translated_file, directory)
        if translated_pdf_file is not None:
            outputs["translation_pdf"] = _relative(translated_pdf_file, directory)

        kept_chars = sum(int(record["quality"]["chars"]) for record in records)

        return {
            "schema_version": SCHEMA_VERSION,
            "book_id": book_id,
            "generated_at": _now(),
            "bookminer_version": __version__,
            "source": {
                "path": source_path,
                "format": source_format,
                "files": source_files,
                "page_count": progress.total_pages,
            },
            "params": {
                "input": str(input_path) if input_path is not None else None,
                **params,
                "cleanup": render.cleanup.policy.to_dict(),
            },
            "versions": {
                "bookminer": __version__,
                "python": platform.python_version(),
                "packages": _package_versions(),
            },
            "counts": {
                "pages_total": progress.total_pages,
                "pages_processed": progress.processed_pages,
                "pages_exported": len(records),
                "pages_kept": counts["kept"],
                "pages_dropped": counts["dropped"],
                "pages_failed": len(render.failed_pages),
                "duplicates_removed": counts["duplicates"],
                "ocr_pages": ocr_pages,
                "text_pages": max(progress.total_pages - ocr_pages, 0),
                "quality": {
                    "clean": counts["clean"],
                    "partial": counts["partial"],
                    "short": counts["short"],
                    "garbage": counts["garbage"],
                },
                "chars": kept_chars,
                "tokens_total": progress.total_tokens,
            },
            "cost": _cost_report(progress.results, params),
            "outputs": outputs,
        }


def validate_dataset_file(path: Path) -> int:
    """Проверить dataset.jsonl по встроенной схеме; вернуть число записей."""
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            errors = validate_record(record)
            if errors:
                raise ValueError(f"{path}:{line_no}: {'; '.join(errors)}")
            count += 1
    return count


__all__ = [
    "DATASET_SCHEMA",
    "DatasetExportResult",
    "DatasetExporter",
    "SCHEMA_VERSION",
    "validate_dataset_file",
    "validate_record",
]

"""CLI `bookminer`.

Новые подкоманды:
  bookminer run BOOK_ID [--engine gemini|grok] [--model NAME] [--base-url URL]
                        [--translate] [--export-pdf] [--detect-pages] [--reorder]
                        [--resume|--no-resume] [--pdf-only|--dataset-only]
  bookminer translate BOOK_ID [--export-pdf]     (= старый --translate-only)
  bookminer pdf BOOK_ID                          (= старый --pdf-only)
  bookminer regenerate BOOK_ID [--export-pdf]    (= старый --regenerate)

`run` создаёт output/<book_id>/ с pages/*.md, book.md, dataset.jsonl и manifest.json.
Совместимость: если первый аргумент не подкоманда, разбирается старый синтаксис scanner.py
(`bookminer my_book --translate --export-pdf`, `--model gemini|grok` = провайдер).
"""

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from . import __version__
from .checkpoint import CheckpointManager
from .cleanup.flags import CleanupPolicy, QualityFlag
from .config import (
    ENGINES,
    Settings,
    load_settings,
    normalize_engine_name,
    prompt_for_api_key,
    save_api_key_to_env,
)
from .export import DatasetExporter, PDFExporter
from .models import BookProgress
from .pipeline import BookRender, BookScanner
from .sources import SourceError, input_needs_ocr
from .translate import BookTranslator

SUBCOMMANDS = ("run", "translate", "pdf", "regenerate")

LEGACY_EPILOG = """
Examples:
  %(prog)s my_book                    # Basic scan
  %(prog)s my_book --detect-pages     # Scan with page number detection
  %(prog)s my_book --export-pdf       # Scan and export to PDF
  %(prog)s my_book --translate --export-pdf  # Scan, translate to English, export both PDFs
  %(prog)s my_book --translate-only --export-pdf  # Translate existing markdown + PDFs
  %(prog)s my_book --pdf-only         # Only export existing markdown/checkpoint to PDF
  %(prog)s my_book --dataset-only     # Rebuild pages/dataset.jsonl/manifest from checkpoint
"""

MAIN_EPILOG = """
Примеры:
  bookminer run my_book                       # input/ → output/my_book/ (dataset.jsonl + manifest.json)
  bookminer run my_book --translate --export-pdf
  bookminer run my_book --engine grok
  bookminer run my_book --dataset-only        # пересобрать датасет из checkpoint без OCR
  bookminer run my_book --pdf-only            # PDF + датасет без OCR
  bookminer translate my_book --export-pdf
  bookminer pdf my_book
  bookminer regenerate my_book --export-pdf

Старый синтаксис scanner.py тоже работает: bookminer my_book --translate --export-pdf
Настройки: .env / переменные окружения GEMINI_API_KEY, GROK_API_KEY, BOOKMINER_ENGINE,
BOOKMINER_MODEL, BOOKMINER_BASE_URL, BOOKMINER_TRANSLATION_MODEL, BOOKMINER_BASE_DIR.
"""


# ----------------------------------------------------------------------------- parsers

def _add_book_id(p: argparse.ArgumentParser) -> None:
    p.add_argument("book_id", nargs="?", default=None,
                   help="Unique identifier for the book (default: book_YYYYMMDD)")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--base-dir", type=Path, default=None,
                   help="Folder with input/ output/ logs/ checkpoints/ and .env "
                        "(default: $BOOKMINER_BASE_DIR or current directory)")
    p.add_argument("--api-key", help="API key for the selected engine "
                                      "(or set the provider env: GEMINI_API_KEY, "
                                      "GROK_API_KEY, DASHSCOPE_API_KEY, ...)")


def _add_cleanup_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--keep-flags", default=None,
                   help="Quality flags to keep, comma-separated: clean,partial,short,garbage "
                        "(default: clean,partial,short)")
    p.add_argument("--min-chars", type=int, default=None,
                   help="Pages with less text are flagged short (default: 150)")
    p.add_argument("--no-dedupe", action="store_true", help="Keep duplicate pages")


def _add_scan_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", type=Path, default=None,
                   help="Input file or folder (default: input/). One folder = one document. "
                        "Formats: jpg/jpeg/png/webp/heic, pdf, epub, docx, txt, md, html")
    p.add_argument("--resume", dest="resume", action="store_true", default=True,
                   help="Resume from checkpoint if it exists (default)")
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="Start fresh, ignore checkpoint")
    p.add_argument("--detect-pages", action="store_true", help="Detect page numbers from images")
    p.add_argument("--reorder", action="store_true",
                   help="Reorder pages based on detected numbers (implies --detect-pages)")
    p.add_argument("--export-pdf", action="store_true", help="Export to PDF after scanning")
    p.add_argument("--translate", action="store_true",
                   help="Translate to English after scanning (creates _en.md file)")
    p.add_argument("--dataset-only", action="store_true",
                   help="Export dataset from an existing checkpoint without OCR")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bookminer",
        description="BookMiner — OCR фотографий страниц книг → Markdown/PDF (+ перевод)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=MAIN_EPILOG,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="{run,translate,pdf,regenerate}")

    p_run = sub.add_parser(
        "run", help="Input → markdown + dataset (output/BOOK_ID/)",
        description="OCR/convert input → output/BOOK_ID.md + output/BOOK_ID/ "
                    "(pages/, dataset.jsonl, manifest.json)"
    )
    _add_book_id(p_run)
    _add_common(p_run)
    p_run.add_argument("--engine", default=None,
                       help=f"OCR engine: {', '.join(ENGINES)} or alias "
                            "(default: $BOOKMINER_ENGINE or gemini)")
    p_run.add_argument("--model", default=None,
                       help="OCR model name (default: $BOOKMINER_MODEL or engine default)")
    p_run.add_argument("--base-url", default=None,
                       help="OpenAI-compatible base URL (local/vLLM, DashScope, OpenRouter, ...)")
    p_run.add_argument("--mode", choices=("page", "spread"), default=None,
                       help="page = one page per image; spread = two pages per frame "
                            "(default: $BOOKMINER_MODE or page)")
    p_run.add_argument("--timeout", type=float, default=None,
                       help="Per-request timeout in seconds (default: $BOOKMINER_TIMEOUT or 300)")
    _add_scan_flags(p_run)
    p_run.add_argument("--pdf-only", action="store_true",
                       help="Skip OCR: export PDF and dataset from existing markdown/checkpoint")
    _add_cleanup_flags(p_run)

    p_tr = sub.add_parser("translate", help="Translate existing output/BOOK_ID.md (= --translate-only)")
    _add_book_id(p_tr)
    _add_common(p_tr)
    p_tr.add_argument("--export-pdf", action="store_true", help="Also export original and English PDFs")

    p_pdf = sub.add_parser("pdf", help="Export existing output/BOOK_ID.md to PDF (= --pdf-only)")
    _add_book_id(p_pdf)
    _add_common(p_pdf)
    _add_cleanup_flags(p_pdf)

    p_reg = sub.add_parser("regenerate",
                           help="Rebuild markdown + dataset from checkpoint (= --regenerate)")
    _add_book_id(p_reg)
    _add_common(p_reg)
    _add_cleanup_flags(p_reg)
    p_reg.add_argument("--export-pdf", action="store_true", help="Export to PDF after regenerating")
    return parser


def build_legacy_parser() -> argparse.ArgumentParser:
    """Exact flag set of the old scanner.py."""
    parser = argparse.ArgumentParser(
        prog="bookminer",
        description="BookMiner legacy scanner (scanner.py syntax)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=LEGACY_EPILOG,
    )
    _add_book_id(parser)
    _add_common(parser)
    parser.add_argument("--model", choices=list(ENGINES), default=None,
                        help="Model provider: gemini or grok")
    _add_scan_flags(parser)
    parser.add_argument("--pdf-only", action="store_true",
                        help="Only export existing markdown to PDF (skip scanning)")
    parser.add_argument("--regenerate", action="store_true",
                        help="Regenerate markdown from checkpoint (applies cleaning/deduplication)")
    parser.add_argument("--translate-only", action="store_true",
                        help="Only translate existing markdown (skip scanning)")
    _add_cleanup_flags(parser)
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse new subcommand syntax, falling back to legacy scanner.py syntax."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS or not argv or argv[0] in ("-h", "--help", "--version"):
        args = build_parser().parse_args(argv)
        if args.command is None:
            build_parser().print_help()
            raise SystemExit(0)
        args.legacy = False
        return args

    args = build_legacy_parser().parse_args(argv)
    args.legacy = True
    if args.pdf_only and not args.dataset_only:
        args.command = "pdf"
    elif args.translate_only:
        args.command = "translate"
    elif args.regenerate:
        args.command = "regenerate"
    else:
        args.command = "run"
    # legacy --model means provider
    args.engine, args.model, args.base_url = args.model, None, None
    args.mode, args.timeout = None, None
    return args


# ----------------------------------------------------------------------------- commands

def _resolve_book_id(args) -> str:
    if not args.book_id:
        args.book_id = f"book_{datetime.now().strftime('%Y%m%d')}"
        print(f"Using default book_id: {args.book_id}")
    if args.book_id in (".", "..") or any(ch in args.book_id for ch in ("/", "\\", "\0")):
        raise ValueError(
            f"book_id must be a plain name without path separators, got {args.book_id!r}"
        )
    return args.book_id


def _cleanup_policy(args) -> CleanupPolicy:
    keep_flags = getattr(args, "keep_flags", None)
    min_chars = getattr(args, "min_chars", None)
    keep = QualityFlag.parse_many(keep_flags) if keep_flags else None
    return CleanupPolicy(
        keep_flags=frozenset(keep) if keep else CleanupPolicy().keep_flags,
        min_chars=min_chars if min_chars is not None else CleanupPolicy().min_chars,
        dedupe=not getattr(args, "no_dedupe", False),
    )


def _simple_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(handler)
    return logger


def _dataset_params(args, settings: Settings) -> dict:
    """Параметры запуска, которые попадают в manifest.json."""
    return {
        "engine": settings.engine,
        "model": settings.ocr_model,
        "base_url": settings.ocr_base_url if settings.is_openai_compatible else None,
        "mode": settings.mode,
        "detect_pages": bool(getattr(args, "detect_pages", False)),
        "reorder": bool(getattr(args, "reorder", False)),
        "resume": bool(getattr(args, "resume", True)),
        "translate": bool(getattr(args, "translate", False)),
        "export_pdf": bool(getattr(args, "export_pdf", False)),
        "pdf_only": bool(getattr(args, "pdf_only", False)),
        "dataset_only": bool(getattr(args, "dataset_only", False)),
    }


def _apply_effective_model(settings: Settings, progress: BookProgress) -> None:
    """Записать в params фактически выбранную движком модель (например local/auto)."""
    if settings.model:
        return
    models = {r.get("model") for r in progress.results if r.get("engine") and r.get("model")}
    if len(models) == 1:
        settings.model = models.pop()


def _checkpoint_params(settings: Settings, args, progress: BookProgress) -> dict:
    """Параметры для dataset-only: движок берём из checkpoint, если он там один."""
    params = _dataset_params(args, settings)
    engines = {r.get("engine") for r in progress.results if r.get("engine")}
    models = {r.get("model") for r in progress.results if r.get("model")}
    if len(engines) == 1:
        params["engine"] = engines.pop()
    if len(models) == 1:
        params["model"] = models.pop()
    return params


def _export_dataset(settings: Settings, args, book_id: str, progress: BookProgress,
                    render: BookRender, *, document=None, input_path=None,
                    pdf_file=None, translated_file=None, translated_pdf_file=None,
                    params=None, quiet: bool = False):
    result = DatasetExporter(settings.output_dir).export(
        book_id,
        progress,
        render,
        document=document,
        input_path=input_path,
        params=params if params is not None else _dataset_params(args, settings),
        pdf_file=pdf_file,
        translated_file=translated_file,
        translated_pdf_file=translated_pdf_file,
    )
    if not quiet:
        print(f"\nDataset:  {result.dataset_file} ({result.record_count} pages)")
        print(f"Pages:    {result.pages_dir}")
        print(f"Manifest: {result.manifest_file}")
    return result


def _load_progress(settings: Settings, book_id: str):
    return CheckpointManager(settings.checkpoint_dir, book_id).load()


def _rebuild_from_checkpoint(settings: Settings, args, book_id: str):
    """Пересобрать markdown из checkpoint и вернуть (progress, render)."""
    checkpoint_file = settings.checkpoint_dir / f"{book_id}_checkpoint.json"
    progress = _load_progress(settings, book_id)
    if progress is None or not checkpoint_file.exists():
        return None, None
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    output_file = settings.output_dir / f"{book_id}.md"
    logger = _simple_logger(f"regenerate_{book_id}")
    progress, render = regenerate_markdown(
        checkpoint_file, output_file, logger, policy=_cleanup_policy(args)
    )
    return progress, render


def _gemini_key(args, settings: Settings) -> str:
    api_key = args.api_key or settings.gemini_api_key
    if not api_key:
        api_key = prompt_for_api_key()
        save_api_key_to_env(settings.env_path, api_key)
        print(f"\nКлюч сохранён в {settings.env_path}")
        print()
    return api_key


def cmd_pdf(args, settings: Settings) -> int:
    md_file = settings.output_dir / f"{args.book_id}.md"
    if not md_file.exists():
        print(f"Error: Markdown file not found: {md_file}")
        return 1
    try:
        exporter = PDFExporter(settings.output_dir, cleanup_policy=_cleanup_policy(args))
        pdf_file = exporter.export_from_markdown(md_file)
        print(f"\nSuccess! PDF: {pdf_file}")
    except ImportError as e:
        print(f"\nError: {e}")
        print("Install reportlab: pip install reportlab")
        return 1
    return 0


async def cmd_translate(args, settings: Settings) -> int:
    md_file = settings.output_dir / f"{args.book_id}.md"
    if not md_file.exists():
        print(f"Error: Markdown file not found: {md_file}")
        return 1
    api_key = _gemini_key(args, settings)
    translator = BookTranslator(api_key, settings.output_dir, model=settings.translation_model)
    translated_file = await translator.translate_markdown(md_file)
    print(f"\nTranslated: {translated_file}")
    if args.export_pdf:
        try:
            exporter = PDFExporter(settings.output_dir)
            pdf_ru = exporter.export_from_markdown(md_file)
            pdf_en = exporter.export_from_markdown(translated_file)
            print(f"PDF (original): {pdf_ru}")
            print(f"PDF (English): {pdf_en}")
        except ImportError as e:
            print(f"\nWarning: {e}")
    return 0


def regenerate_markdown(checkpoint_file: Path, output_file: Path, logger: logging.Logger,
                        policy: Optional[CleanupPolicy] = None):
    """Rebuild markdown from a checkpoint; return (progress, BookRender)."""
    with open(checkpoint_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    progress = BookProgress(**data)

    class TempScanner:
        pass
    render = BookScanner._write_output(
        TempScanner(), progress, output_file, logger, policy=policy
    )
    return progress, render


def cmd_regenerate(args, settings: Settings) -> int:
    checkpoint_file = settings.checkpoint_dir / f"{args.book_id}_checkpoint.json"
    if not checkpoint_file.exists():
        print(f"Error: Checkpoint not found: {checkpoint_file}")
        return 1
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    output_file = settings.output_dir / f"{args.book_id}.md"

    logger = _simple_logger(f"regenerate_{args.book_id}")
    policy = _cleanup_policy(args)
    progress, render = regenerate_markdown(
        checkpoint_file, output_file, logger, policy=policy
    )
    print(f"\nRegenerated: {output_file}")
    pdf_file = None
    if args.export_pdf:
        try:
            exporter = PDFExporter(settings.output_dir, cleanup_policy=policy)
            pdf_file = exporter.export_from_markdown(output_file)
            print(f"PDF: {pdf_file}")
        except ImportError as e:
            print(f"\nWarning: {e}")
    params = _dataset_params(args, settings)
    params.update({"resume": False, "detect_pages": False, "reorder": False})
    _export_dataset(settings, args, args.book_id, progress, render,
                    input_path=getattr(args, "input", None), pdf_file=pdf_file,
                    params=params)
    return 0


def _cmd_dataset_only(args, settings: Settings) -> int:
    progress, render = _rebuild_from_checkpoint(settings, args, args.book_id)
    if progress is None or render is None:
        checkpoint_file = settings.checkpoint_dir / f"{args.book_id}_checkpoint.json"
        print(f"Error: Checkpoint not found: {checkpoint_file}")
        return 1
    print(f"Rebuilt markdown from checkpoint: {render.output_file}")
    params = _checkpoint_params(settings, args, progress)
    params.update({"resume": False, "detect_pages": False, "reorder": False})
    _export_dataset(
        settings, args, args.book_id, progress, render,
        input_path=getattr(args, "input", None),
        params=params,
    )
    return 0


def _cmd_pdf_only(args, settings: Settings) -> int:
    progress, render = _rebuild_from_checkpoint(settings, args, args.book_id)
    md_file = settings.output_dir / f"{args.book_id}.md"
    if render is not None:
        md_file = render.output_file
    elif not md_file.exists():
        print(f"Error: neither checkpoint nor markdown found for {args.book_id!r}")
        return 1

    pdf_file = None
    try:
        exporter = PDFExporter(settings.output_dir, cleanup_policy=_cleanup_policy(args))
        pdf_file = exporter.export_from_markdown(md_file)
        print(f"\nPDF: {pdf_file}")
    except ImportError as e:
        print(f"\nWarning: {e}")
        print("Install reportlab for PDF export: pip install reportlab")

    if progress is None or render is None:
        print("Dataset not exported: checkpoint not found")
        return 0

    params = _checkpoint_params(settings, args, progress)
    params.update({"resume": False, "detect_pages": False, "reorder": False})
    _export_dataset(
        settings, args, args.book_id, progress, render,
        input_path=getattr(args, "input", None),
        pdf_file=pdf_file,
        params=params,
    )
    return 0


def _apply_engine_override(args, settings: Settings) -> Optional[int]:
    if not args.engine:
        return None
    engine = normalize_engine_name(args.engine)
    if engine is None:
        print(f"Error: unknown engine {args.engine!r}")
        return 2
    settings.engine = engine
    return None


def _apply_timeout_override(args, settings: Settings) -> Optional[int]:
    if getattr(args, "timeout", None) is None:
        return None
    if args.timeout <= 0:
        print(f"Error: --timeout must be > 0, got {args.timeout}")
        return 2
    settings.timeout = args.timeout
    return None


def _apply_run_overrides(args, settings: Settings) -> Optional[int]:
    error = _apply_engine_override(args, settings)
    if error is not None:
        return error
    error = _apply_timeout_override(args, settings)
    if error is not None:
        return error
    if args.model:
        settings.model = args.model
    if args.base_url:
        settings.base_url = args.base_url
    if getattr(args, "mode", None):
        settings.mode = args.mode
    if args.reorder:
        args.detect_pages = True
    return None


def _dispatch_offline_mode(args, settings: Settings) -> Optional[int]:
    if args.dataset_only and args.pdf_only:
        print("Error: --dataset-only and --pdf-only are mutually exclusive")
        return 2
    if args.dataset_only:
        return _cmd_dataset_only(args, settings)
    if args.pdf_only:
        return _cmd_pdf_only(args, settings)
    return None


def _input_requires_ocr(input_path) -> tuple[int, bool]:
    try:
        return 0, input_needs_ocr(input_path)
    except SourceError as e:
        print(f"Error: {e}")
        return 1, False


def _resolve_grok_key(args, api_key):
    if not api_key:
        print("Error: GROK_API_KEY not set in .env file")
        print("Get your key at: https://console.x.ai/")
        return 1, None
    # Preserve legacy scanner.py suffix only for the old syntax.
    if getattr(args, "legacy", False):
        args.book_id = f"{args.book_id}_grok"
    return 0, api_key


def _resolve_gemini_key(args, settings: Settings, api_key, needs_ocr: bool):
    if needs_ocr or args.translate:
        return _gemini_key(args, settings)
    return api_key


def _resolve_run_keys(args, settings: Settings, needs_ocr: bool):
    api_key = args.api_key or settings.engine_api_key
    grok_api_key = settings.grok_api_key

    if settings.engine == "grok" and needs_ocr:
        rc, api_key = _resolve_grok_key(args, api_key)
        return rc, api_key, grok_api_key
    if settings.engine == "gemini":
        api_key = _resolve_gemini_key(args, settings, api_key, needs_ocr)
    elif settings.engine not in ("local", "mock") and needs_ocr and not api_key:
        print(f"Error: API key for engine {settings.engine!r} is not set "
              f"(set BOOKMINER_API_KEY or the provider-specific env)")
        return 1, None, None
    return 0, api_key, grok_api_key


def _print_engine_mode(settings: Settings, needs_ocr: bool) -> None:
    if needs_ocr:
        print(f"Using engine: {settings.engine} ({settings.ocr_model or 'auto'})")
    else:
        print("No OCR required: using text layer / text source")


def _create_run_scanner(args, settings: Settings, api_key, grok_api_key) -> BookScanner:
    return BookScanner(api_key, settings.base_dir, provider=settings.engine,
                       grok_api_key=grok_api_key, model=settings.ocr_model,
                       base_url=settings.ocr_base_url,
                       timeout=settings.timeout, max_retries=settings.max_retries,
                       max_concurrent=settings.max_concurrent, mode=settings.mode,
                       max_output_tokens=settings.max_output_tokens,
                       cleanup_policy=_cleanup_policy(args))


def _translation_key(args, settings: Settings, api_key):
    """Translation always uses Gemini, never the OCR provider's key."""
    if settings.engine == "gemini" and api_key:
        return api_key
    if settings.gemini_api_key:
        return settings.gemini_api_key
    # --api-key / BOOKMINER_API_KEY may belong to another OCR provider, so ask
    # for a dedicated Gemini key for translation.
    gemini_key = prompt_for_api_key()
    save_api_key_to_env(settings.env_path, gemini_key)
    print(f"\nКлюч сохранён в {settings.env_path}")
    print()
    return gemini_key


async def _translate_run_output(args, settings: Settings, output_file,
                                api_key):
    if not args.translate:
        return api_key, None
    gemini_key = _translation_key(args, settings, api_key)
    translator = BookTranslator(gemini_key, settings.output_dir, model=settings.translation_model)
    translated_file = await translator.translate_markdown(output_file)
    print(f"Translated: {translated_file}")
    return api_key, translated_file


def _export_run_pdfs(args, settings: Settings, output_file, translated_file):
    if not args.export_pdf:
        return None, None
    try:
        exporter = PDFExporter(settings.output_dir, cleanup_policy=_cleanup_policy(args))
        pdf_file = exporter.export_from_markdown(output_file)
        print(f"PDF: {pdf_file}")
        pdf_en = None
        if translated_file:
            pdf_en = exporter.export_from_markdown(translated_file)
            print(f"PDF (English): {pdf_en}")
        return pdf_file, pdf_en
    except ImportError as e:
        print(f"\nWarning: {e}")
        print("Install reportlab for PDF export: pip install reportlab")
        return None, None


async def _scan_and_export(args, settings: Settings, scanner: BookScanner,
                           input_path, api_key) -> None:
    scan = await scanner.scan_book(
        args.book_id,
        resume=args.resume,
        detect_pages=args.detect_pages,
        reorder=args.reorder,
        input_path=args.input,
        return_details=True,
    )
    output_file = scan.output_file
    print(f"\nSuccess! Output: {output_file}")
    _apply_effective_model(settings, scan.progress)

    # Dataset first: OCR progress is never lost if translation/PDF fails.
    _export_dataset(
        settings, args, args.book_id, scan.progress, scan.render,
        document=scan.document, input_path=input_path,
    )

    api_key, translated_file = await _translate_run_output(
        args, settings, output_file, api_key,
    )
    pdf_file, pdf_en = _export_run_pdfs(args, settings, output_file, translated_file)

    if translated_file or pdf_file or pdf_en:
        _export_dataset(
            settings, args, args.book_id, scan.progress, scan.render,
            document=scan.document, input_path=input_path,
            pdf_file=pdf_file, translated_file=translated_file,
            translated_pdf_file=pdf_en, quiet=True,
        )


async def cmd_run(args, settings: Settings) -> int:
    rc = _apply_run_overrides(args, settings)
    if rc is not None:
        return rc

    input_path = args.input or settings.input_dir
    rc = _dispatch_offline_mode(args, settings)
    if rc is not None:
        return rc

    rc, needs_ocr = _input_requires_ocr(input_path)
    if rc:
        return rc

    rc, api_key, grok_api_key = _resolve_run_keys(args, settings, needs_ocr)
    if rc:
        return rc

    _print_engine_mode(settings, needs_ocr)
    scanner = _create_run_scanner(args, settings, api_key, grok_api_key)
    try:
        await _scan_and_export(args, settings, scanner, input_path, api_key)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Progress saved to checkpoint.")
        return 0
    except Exception as e:
        print(f"\nError: {e}")
        return 1
    return 0


async def async_main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        settings = load_settings(args.base_dir)
    except ValueError as e:
        print(f"Error: {e}")
        return 2
    try:
        _resolve_book_id(args)
    except ValueError as e:
        print(f"Error: {e}")
        return 2

    if args.command in ("run", "pdf", "regenerate"):
        try:
            _cleanup_policy(args)
        except ValueError as e:
            print(f"Error: {e}")
            return 2

    if args.command == "pdf":
        return cmd_pdf(args, settings)
    if args.command == "translate":
        return await cmd_translate(args, settings)
    if args.command == "regenerate":
        return cmd_regenerate(args, settings)
    return await cmd_run(args, settings)


def main(argv: Optional[List[str]] = None) -> int:
    try:
        return asyncio.run(async_main(argv))
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Progress saved to checkpoint.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

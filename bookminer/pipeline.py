"""Pipeline: логирование, анализ порядка страниц, BookScanner (OCR → markdown).

Перенесено из scanner.py без изменения логики.
"""

import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from .checkpoint import CheckpointManager
from .cleanup.content import CleanupResult, ContentCleaner, PageInput
from .cleanup.flags import CleanupPolicy
from .config import (
    DEFAULT_TIMEOUT,
    MAX_RETRIES,
    MODEL_NAME_GEMINI,
    MODEL_NAME_GROK,
)
from .engines import create_engine
from .models import BookProgress, Document, Page, PageResult
from .sources import load_input


@dataclass
class BookRender:
    """Результат сборки markdown: очищенные страницы + данные для датасета."""

    output_file: Path
    cleanup: CleanupResult
    ordered_pages: list
    result_by_page: dict
    failed_pages: list


@dataclass
class ScanResult:
    """Подробный результат scan_book(return_details=True)."""

    output_file: Path
    progress: BookProgress
    document: Document
    render: BookRender


def setup_logging(book_id: str, log_dir: Path) -> logging.Logger:
    """Setup detailed logging to file and console"""
    log_file = log_dir / f"{book_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # File handler (detailed)
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # Console handler (info+)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Setup logger
    logger = logging.getLogger(f"scanner_{book_id}")
    logger.setLevel(logging.DEBUG)
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class PageOrderAnalyzer:
    """Analyzes detected page numbers and suggests/applies reordering"""

    def __init__(self, results: list[dict], logger: logging.Logger):
        self.results = results  # List of PageResult dicts
        self.logger = logger
        self.conflicts = []
        self.gaps = []
        self.resolutions: dict[int, int] = {}

    def _detection_for(self, result: dict):
        if result.get('status') != 'success' or result.get('detected_page_num') is None:
            return None
        file_idx = result['page_number']
        detected_num = result['detected_page_num']
        chosen = self.resolutions.get(detected_num)
        if chosen is not None and file_idx != chosen:
            return None
        return (file_idx, detected_num, result.get('page_num_confidence', 'none'),
                result['filename'])

    def _collect_detections(self):
        detected = []
        page_to_files = {}
        for result in self.results:
            item = self._detection_for(result)
            if item is None:
                continue
            file_idx, detected_num, confidence, filename = item
            detected.append((file_idx, detected_num, confidence))
            page_to_files.setdefault(detected_num, []).append(
                (file_idx, confidence, filename))
        return detected, page_to_files

    @staticmethod
    def _find_conflicts(page_to_files: dict) -> list[dict]:
        return [
            {'page_num': pn, 'files': files}
            for pn, files in page_to_files.items()
            if len(files) > 1
        ]

    @staticmethod
    def _find_gaps(detected: list) -> list[int]:
        if not detected:
            return []
        detected_nums = sorted({item[1] for item in detected})
        if len(detected_nums) <= 1:
            return []
        expected_range = range(min(detected_nums), max(detected_nums) + 1)
        return [n for n in expected_range if n not in detected_nums]

    def analyze(self) -> dict:
        """Analyze page numbers and detect conflicts, gaps and suggested order."""
        detected, page_to_files = self._collect_detections()
        self.conflicts = self._find_conflicts(page_to_files)
        self.gaps = self._find_gaps(detected)
        suggested_order = self._build_suggested_order(detected, page_to_files)
        return {
            'detected': detected,
            'conflicts': self.conflicts,
            'gaps': self.gaps,
            'suggested_order': suggested_order,
            'total_detected': len(detected),
            'total_files': len(self.results)
        }

    def _build_suggested_order(self, detected: list, page_to_files: dict) -> list[int]:
        """Build suggested file order based on detected page numbers."""
        # Start with original order
        file_indices = [r['page_number'] for r in self.results]

        if not detected:
            return file_indices

        # Create mapping: file_idx -> best detected page number
        file_to_detected = {}
        for file_idx, detected_num, confidence in detected:
            # Prefer high confidence
            if file_idx not in file_to_detected or confidence == 'high':
                file_to_detected[file_idx] = (detected_num, confidence)

        # Sort files by detected page number where available
        def sort_key(file_idx):
            if file_idx in file_to_detected:
                return (0, file_to_detected[file_idx][0], file_idx)
            else:
                # Files without detected number stay in original position
                return (1, file_idx, file_idx)

        return sorted(file_indices, key=sort_key)

    def resolve_conflicts_interactive(self) -> dict[int, int]:
        """
        Interactively resolve conflicts with user input.

        Returns: dict mapping detected_page_num -> chosen file_idx
        """
        resolutions = {}

        for conflict in self.conflicts:
            page_num = conflict['page_num']
            files = conflict['files']

            print(f"\n{'='*60}")
            print(f"CONFLICT: Multiple files detected as page {page_num}")
            print(f"{'='*60}")

            for i, (file_idx, confidence, filename) in enumerate(files, 1):
                print(f"  [{i}] File #{file_idx}: {filename} (confidence: {confidence})")

            print("  [0] Keep original file order (ignore detection)")

            while True:
                try:
                    choice = input(f"\nWhich file is the real page {page_num}? [1-{len(files)}, 0 to skip]: ")
                    choice = int(choice)
                    if 0 <= choice <= len(files):
                        break
                    print(f"Please enter 0-{len(files)}")
                except EOFError:
                    print("\nInput closed; keeping original order for this conflict.")
                    choice = 0
                    break
                except ValueError:
                    print("Invalid input, please enter a number")

            if choice > 0:
                chosen_file_idx = files[choice - 1][0]
                resolutions[page_num] = chosen_file_idx
                self.logger.info(f"Conflict resolved: page {page_num} = file #{chosen_file_idx}")
            else:
                self.logger.info(f"Conflict skipped: page {page_num} keeps original order")

        self.resolutions = resolutions
        return resolutions

    def generate_report(self, analysis: dict) -> str:
        """Generate a human-readable report of page order analysis."""
        lines = [
            "=" * 60,
            "PAGE ORDER ANALYSIS REPORT",
            "=" * 60,
            "",
            f"Total files: {analysis['total_files']}",
            f"Pages with detected numbers: {analysis['total_detected']}",
            "",
        ]

        if analysis['conflicts']:
            lines.append("CONFLICTS FOUND:")
            for c in analysis['conflicts']:
                files_str = ', '.join(f"#{f[0]} ({f[2]})" for f in c['files'])
                lines.append(f"  Page {c['page_num']}: {files_str}")
            lines.append("")

        if analysis['gaps']:
            lines.append(f"GAPS IN PAGE NUMBERS: {analysis['gaps']}")
            lines.append("")

        if analysis['detected']:
            lines.append("DETECTED PAGE NUMBERS:")
            for file_idx, detected_num, confidence in sorted(analysis['detected'], key=lambda x: x[1]):
                lines.append(f"  File #{file_idx:04d} -> Page {detected_num} ({confidence})")
            lines.append("")

        lines.append("=" * 60)
        return '\n'.join(lines)



class BookScanner:
    """Main scanner class that orchestrates the processing"""

    def __init__(self, api_key: Optional[str], base_dir: Path, provider: str = "gemini",
                 grok_api_key: str = None, model: Optional[str] = None, base_url: Optional[str] = None,
                 cleanup_policy: Optional[CleanupPolicy] = None,
                 timeout: float = DEFAULT_TIMEOUT, max_retries: int = MAX_RETRIES,
                 max_concurrent: Optional[int] = None, mode: str = "page",
                 max_output_tokens: Optional[int] = None):
        self.api_key = api_key
        self.grok_api_key = grok_api_key
        self.provider = provider  # gemini | local | openai | grok | dashscope | openrouter | mock
        if model:
            self.model = model
        elif provider == "grok":
            self.model = MODEL_NAME_GROK
        elif provider == "gemini":
            self.model = MODEL_NAME_GEMINI
        else:
            self.model = None  # local может найти модель в /v1/models
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_concurrent = max_concurrent
        self.mode = mode
        self.max_output_tokens = max_output_tokens
        self.cleanup_policy = cleanup_policy or CleanupPolicy()
        self.input_dir = base_dir / "input"
        self.output_dir = base_dir / "output"
        self.log_dir = base_dir / "logs"
        self.checkpoint_dir = base_dir / "checkpoints"

        # Ensure directories exist (including a not-yet-created base_dir)
        for d in [self.input_dir, self.output_dir, self.log_dir, self.checkpoint_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def _enrich_result(self, result: PageResult, page: Page, document: Document) -> None:
        """Добавить провенанс страницы в результат OCR/текстового слоя."""
        result.source_format = page.source_format
        result.source_path = page.meta.get("source_path") or document.source_path
        if page.meta.get("filename"):
            result.filename = page.meta["filename"]
        if page.needs_ocr:
            result.engine = result.engine or self.provider
            result.model = result.model or self.model
        else:
            result.engine = ""
            result.model = ""

    def _enrich_result_dict(self, result: dict, page: Page, document: Document) -> bool:
        """Дополнить старую запись checkpoint провенансом; вернуть True при изменении."""
        changed = False
        values = {
            "source_format": page.source_format,
            "source_path": page.meta.get("source_path") or document.source_path,
        }
        for key, value in values.items():
            if value and not result.get(key):
                result[key] = value
                changed = True

        filename = page.meta.get("filename")
        if filename and result.get("filename") != filename:
            result["filename"] = filename
            changed = True

        if page.needs_ocr:
            for key, value in (("engine", self.provider), ("model", self.model)):
                if value and not result.get(key):
                    result[key] = value
                    changed = True
        return changed

    async def scan_book(self, book_id: str, resume: bool = True,
                        detect_pages: bool = False, reorder: bool = False,
                        input_path: Optional[Path] = None,
                        return_details: bool = False):
        """
        Turn input files into markdown output.

        Images and scanned PDF pages go through the OCR engine; text formats and
        PDF pages with a text layer are used as-is.

        Args:
            book_id: Unique identifier for the book
            resume: Whether to resume from checkpoint if available
            detect_pages: Whether to detect page numbers from images
            reorder: Whether to reorder pages based on detected numbers
            input_path: File or folder to read (default: <base_dir>/input)
            return_details: Return ScanResult (progress/document/render) instead of Path

        Returns:
            Path to output markdown file, or ScanResult with return_details=True
        """
        logger = self._start_scan_log(book_id, detect_pages, reorder)
        source_path = Path(input_path) if input_path else self.input_dir
        document, ocr_pages = self._load_document(source_path, book_id, logger)

        checkpoint_mgr = CheckpointManager(self.checkpoint_dir, book_id)
        progress = self._load_or_create_progress(
            checkpoint_mgr, book_id, document, logger, resume,
        )
        processor = self._create_processor(ocr_pages, logger, detect_pages)
        await self._process_pages(document, progress, checkpoint_mgr, processor, logger)

        page_order = self._analyze_page_order(
            book_id, progress, logger, detect_pages, reorder,
        )
        output_file = self.output_dir / f"{book_id}.md"
        render = self._write_output(progress, output_file, logger, page_order=page_order)
        self._log_scan_complete(progress, output_file, logger)

        if return_details:
            return ScanResult(output_file=output_file, progress=progress,
                              document=document, render=render)
        return output_file

    def _start_scan_log(self, book_id: str, detect_pages: bool, reorder: bool) -> logging.Logger:
        logger = setup_logging(book_id, self.log_dir)
        logger.info("=" * 60)
        logger.info(f"STARTING BOOK SCAN: {book_id}")
        if detect_pages:
            logger.info("Page number detection: ENABLED")
        if reorder:
            logger.info("Auto-reorder: ENABLED")
        logger.info("=" * 60)
        return logger

    def _load_document(self, source_path: Path, book_id: str, logger: logging.Logger):
        render_dir = self.checkpoint_dir / f"{book_id}_pages"
        document = load_input(source_path, render_dir=render_dir)
        ocr_pages = [page for page in document.pages if page.needs_ocr]
        logger.info(
            f"Source: {source_path} | format={document.source_format} | "
            f"pages={len(document.pages)} | OCR pages={len(ocr_pages)}"
        )
        return document, ocr_pages

    def _load_or_create_progress(self, checkpoint_mgr: CheckpointManager, book_id: str,
                                 document: Document, logger: logging.Logger,
                                 resume: bool) -> BookProgress:
        progress = checkpoint_mgr.load() if resume else None
        if progress:
            logger.info(
                f"RESUMING from checkpoint: {progress.processed_pages}/"
                f"{progress.total_pages} pages done"
            )

        if not progress:
            progress = BookProgress(
                book_id=book_id,
                total_pages=len(document.pages),
                processed_pages=0,
                last_page=0,
                start_time=datetime.now().isoformat(),
                last_update=datetime.now().isoformat(),
                total_tokens=0,
                results=[]
            )
            checkpoint_mgr.save(progress)
            logger.info("Created new checkpoint")

        if progress.total_pages != len(document.pages):
            logger.warning(
                f"Checkpoint total_pages={progress.total_pages} differs from current source "
                f"({len(document.pages)} pages); updating"
            )
            progress.total_pages = len(document.pages)
            checkpoint_mgr.save(progress)

        self._backfill_provenance(progress, document, checkpoint_mgr)
        return progress

    def _backfill_provenance(self, progress: BookProgress, document: Document,
                             checkpoint_mgr: CheckpointManager) -> None:
        """Backfill provenance for checkpoints written before provenance fields."""
        pages_by_no = {page.page_no: page for page in document.pages}
        enriched = False
        for old_result in progress.results:
            source_page = pages_by_no.get(old_result.get("page_number"))
            if source_page is not None and self._enrich_result_dict(
                    old_result, source_page, document):
                enriched = True
        if enriched:
            checkpoint_mgr.save(progress)

    def _create_processor(self, ocr_pages: list, logger: logging.Logger,
                          detect_pages: bool):
        if not ocr_pages:
            logger.info("No OCR required: using text layer / text source")
            return None
        logger.info(
            f"Using OCR engine: {self.provider} | model={self.model or 'auto'} | "
            f"mode={self.mode}"
        )
        engine_key = self.api_key
        if self.provider == "grok" and not engine_key:
            engine_key = self.grok_api_key
        return create_engine(
            self.provider,
            logger=logger,
            model=self.model,
            base_url=self.base_url,
            api_key=engine_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
            max_concurrent=self.max_concurrent,
            mode=self.mode,
            detect_pages=detect_pages,
            max_output_tokens=self.max_output_tokens,
        )

    @staticmethod
    def _context_tail(text: str) -> str:
        if len(text) > 200:
            return text[-200:]
        return text

    def _previous_context(self, progress: BookProgress, page_num: int) -> str:
        prev_results = [r for r in progress.results if r['page_number'] == page_num]
        if prev_results and prev_results[0].get('text'):
            return self._context_tail(prev_results[0]['text'])
        return ""

    async def _recognize_ocr_page(self, page: Page, processor, context_hint: str,
                                  logger: logging.Logger) -> PageResult:
        page_num = page.page_no
        if not page.image_path:
            raise ValueError(f"Page {page_num} needs OCR but has no image_path")
        page_start = time.time()
        try:
            recognition = await processor.recognize(
                Path(page.image_path), page_num=page_num, context_hint=context_hint,
            )
            return PageResult(
                page_number=page_num,
                filename=Path(page.image_path).name,
                status='success',
                text=recognition.markdown,
                tokens_used=recognition.meta.total_tokens or 0,
                processing_time=recognition.meta.latency_seconds,
                timestamp=datetime.now().isoformat(),
                detected_page_num=recognition.meta.detected_page_num,
                page_num_confidence=recognition.meta.page_num_confidence,
                engine=recognition.meta.engine,
                model=recognition.meta.model,
                input_tokens=recognition.meta.input_tokens,
                output_tokens=recognition.meta.output_tokens,
                cost_usd=recognition.meta.cost_usd,
                cost_note=recognition.meta.cost_note,
            )
        except Exception as error:  # noqa: BLE001 - один сбой не роняет прогон
            logger.error(f"Page {page_num:04d} | FAILED | {type(error).__name__}: {error}")
            return PageResult(
                page_number=page_num,
                filename=Path(page.image_path).name,
                status='error',
                error=f"{type(error).__name__}: {error}",
                processing_time=time.time() - page_start,
                timestamp=datetime.now().isoformat(),
                engine=self.provider,
                model=self.model or '',
            )

    @staticmethod
    def _recognize_text_page(page: Page) -> PageResult:
        return PageResult(
            page_number=page.page_no,
            filename=page.meta.get('filename', f'page_{page.page_no:04d}'),
            status='success',
            text=page.markdown,
            tokens_used=0,
            processing_time=0.0,
            timestamp=datetime.now().isoformat(),
        )

    async def _recognize_page(self, page: Page, processor, context_hint: str,
                              logger: logging.Logger) -> PageResult:
        if page.needs_ocr:
            return await self._recognize_ocr_page(page, processor, context_hint, logger)
        return self._recognize_text_page(page)

    async def _process_pages(self, document: Document, progress: BookProgress,
                             checkpoint_mgr: CheckpointManager, processor, logger: logging.Logger):
        processed_nums = {r['page_number'] for r in progress.results if r['status'] == 'success'}
        context_hint = ""
        for page in document.pages:
            page_num = page.page_no

            if page_num in processed_nums:
                logger.debug(f"Page {page_num:04d} | SKIPPED (already processed)")
                context_hint = self._previous_context(progress, page_num)
                continue

            result = await self._recognize_page(page, processor, context_hint, logger)
            self._enrich_result(result, page, document)
            checkpoint_mgr.add_result(progress, result)

            if result.status == 'success' and result.text:
                context_hint = self._context_tail(result.text)

            if page_num % 10 == 0:
                logger.info(f"PROGRESS: {progress.processed_pages}/{progress.total_pages} pages | "
                            f"{progress.total_tokens} total tokens")

    def _analyze_page_order(self, book_id: str, progress: BookProgress,
                            logger: logging.Logger, detect_pages: bool,
                            reorder: bool):
        if not detect_pages:
            return None

        logger.info("Analyzing page order...")
        analyzer = PageOrderAnalyzer(progress.results, logger)
        analysis = analyzer.analyze()
        report = analyzer.generate_report(analysis)
        print(report)
        logger.info(f"Page detection: {analysis['total_detected']}/{analysis['total_files']} pages detected")

        if analysis['conflicts'] and reorder:
            logger.info(f"Found {len(analysis['conflicts'])} conflicts, resolving interactively...")
            analyzer.resolve_conflicts_interactive()
            analysis = analyzer.analyze()
            report = analyzer.generate_report(analysis)

        page_order = None
        if reorder:
            page_order = analysis['suggested_order']
            logger.info("Reordering pages based on detected numbers")

        report_file = self.output_dir / f"{book_id}_page_order.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        logger.info(f"Page order report saved to {report_file}")
        return page_order

    @staticmethod
    def _log_scan_complete(progress: BookProgress, output_file: Path,
                           logger: logging.Logger) -> None:
        logger.info("=" * 60)
        logger.info("SCAN COMPLETE")
        logger.info(f"  Total pages: {progress.total_pages}")
        logger.info(f"  Successful: {progress.processed_pages}")
        logger.info(f"  Failed: {len([r for r in progress.results if r['status'] == 'error'])}")
        logger.info(f"  Total tokens: {progress.total_tokens}")
        logger.info(f"  Output: {output_file}")
        logger.info("=" * 60)

    def _write_output(self, progress: BookProgress, output_file: Path, logger: logging.Logger,
                      page_order: Optional[list[int]] = None,
                      policy: Optional[CleanupPolicy] = None) -> BookRender:
        """Write final markdown output with metadata, quality-flags and a cleanup report."""
        logger.info(f"Writing output to {output_file}")
        policy = policy or getattr(self, "cleanup_policy", None) or CleanupPolicy()
        cleaner = ContentCleaner(policy)

        # Build result lookup
        result_by_page = {r['page_number']: r for r in progress.results}

        # Determine output order
        if page_order:
            ordered_page_nums = page_order
            logger.info("Using custom page order based on detected page numbers")
        else:
            ordered_page_nums = sorted(result_by_page.keys())

        # Separate successful pages from errors
        page_inputs = []
        error_pages = []

        for page_num in ordered_page_nums:
            result = result_by_page.get(page_num)
            if not result:
                continue

            if result['status'] == 'error':
                error_pages.append(result)
            elif result['status'] == 'success' and result.get('text'):
                detected_info = ""
                if result.get('detected_page_num') is not None:
                    detected_info = (f" (detected: {result['detected_page_num']}, "
                                     f"{result.get('page_num_confidence', 'none')})")
                page_inputs.append(PageInput(
                    page_number=result['page_number'],
                    text=result['text'],
                    marker=f"<!-- PAGE {result['page_number']:04d}{detected_info} -->",
                ))

        cleanup = cleaner.clean_pages(page_inputs)
        counts = cleanup.counts()

        for page in cleanup.pages:
            if page.flag.value != "clean":
                reasons = ", ".join(page.reasons) or "no reason"
                logger.info(f"Page {page.page_number:04d} | {page.flag.value.upper()} | {page.action} | {reasons}")
        logger.info(cleanup.format_report(progress.book_id))

        with open(output_file, 'w', encoding='utf-8') as f:
            # Header with metadata
            f.write("---\n")
            f.write(f"book_id: {progress.book_id}\n")
            f.write(f"total_pages: {progress.total_pages}\n")
            f.write(f"processed_pages: {counts['kept']}\n")
            f.write(f"failed_pages: {len(error_pages)}\n")
            f.write(f"duplicates_removed: {sum(1 for p in cleanup.duplicates if not p.kept)}\n")
            f.write(f"clean_pages: {counts['clean']}\n")
            f.write(f"partial_pages: {counts['partial']}\n")
            f.write(f"short_pages: {counts['short']}\n")
            f.write(f"garbage_pages: {counts['garbage']}\n")
            f.write(f"dropped_pages: {counts['dropped']}\n")
            f.write(f"cleanup_policy: {','.join(policy.keep_names())}\n")
            f.write(f"total_tokens: {progress.total_tokens}\n")
            f.write(f"scan_date: {progress.start_time}\n")
            if page_order:
                f.write("reordered: true\n")
            f.write("---\n\n")

            # Write kept pages with quality attribute in the page marker
            f.write(cleanup.text)

            # Write error summary at the end (not in main content)
            if error_pages:
                f.write("\n\n---\n\n")
                f.write("<!-- FAILED PAGES (need re-processing) -->\n\n")
                for result in error_pages:
                    # Just list the page number and short error, not full stack trace
                    error_msg = result.get('error', 'Unknown')
                    # Extract just the error type (e.g., "429 Rate limit")
                    short_error = error_msg.split('\n')[0][:100]
                    f.write(f"<!-- PAGE {result['page_number']:04d} - {short_error} -->\n")

        report_file = output_file.with_name(f"{output_file.stem}_quality.json")
        cleanup.save_report(report_file, book_id=progress.book_id)
        logger.info(f"Cleanup report: {report_file}")

        return BookRender(
            output_file=output_file,
            cleanup=cleanup,
            ordered_pages=list(ordered_page_nums),
            result_by_page=result_by_page,
            failed_pages=error_pages,
        )

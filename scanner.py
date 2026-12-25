#!/usr/bin/env python3
"""
BookMiner legacy scanner (scanner.py) — compatible single-file entry point.
Converts photographs of book pages into clean Markdown text.

Features:
- Checkpoint system for resuming interrupted processing
- Detailed logging for debugging and progress tracking
- Exponential backoff for API errors
- Cost tracking (tokens used)
- Parallel processing with rate limiting
"""

import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import re

import base64
from PIL import Image

from bookminer.checkpoint import CheckpointManager


def _create_openai_client(**kwargs):
    """Create an OpenAI-compatible client lazily (optional legacy grok path)."""
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "openai package is required for Grok calls: pip install openai"
        ) from exc
    return OpenAI(**kwargs)


def _create_genai_client(api_key: str):
    """Create a google-genai client (lazy import keeps module import light)."""
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "google-genai is required for Gemini calls: pip install google-genai"
        ) from exc
    return genai.Client(api_key=api_key)


def _genai_config(temperature: float):
    try:
        from google.genai import types
        return types.GenerateContentConfig(temperature=temperature)
    except ImportError:  # pragma: no cover - test/injected clients
        return {"temperature": temperature}

# PDF export (optional, imported on demand)
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, CondPageBreak
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.enums import TA_JUSTIFY
    PDF_AVAILABLE = True

    # Register DejaVu Serif fonts with Cyrillic support
    DEJAVU_FONTS = {
        'DejaVu': '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
        'DejaVu-Bold': '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',
        'DejaVu-Italic': '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf',
        'DejaVu-BoldItalic': '/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf',
    }
    FONTS_REGISTERED = False
    for font_name, font_path in DEJAVU_FONTS.items():
        if os.path.exists(font_path):
            try:
                pdfmetrics.registerFont(TTFont(font_name, font_path))
                FONTS_REGISTERED = True
            except Exception:
                pass

    # Register font family for automatic bold/italic handling
    if FONTS_REGISTERED:
        try:
            from reportlab.pdfbase.pdfmetrics import registerFontFamily
            registerFontFamily('DejaVu', normal='DejaVu', bold='DejaVu-Bold',
                              italic='DejaVu-Italic', boldItalic='DejaVu-BoldItalic')
        except Exception:
            pass
except ImportError:
    PDF_AVAILABLE = False
    FONTS_REGISTERED = False


# ============================================================================
# ENV FILE HANDLING
# ============================================================================

def load_dotenv(env_path: Path) -> dict:
    """Load environment variables from .env file"""
    env_vars = {}
    if env_path.exists():
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, _, value = line.partition('=')
                    env_vars[key.strip()] = value.strip()
    return env_vars


def save_api_key_to_env(env_path: Path, api_key: str):
    """Save API key to .env file"""
    lines = []
    key_found = False

    # Read existing content
    if env_path.exists():
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip().startswith('GEMINI_API_KEY='):
                    lines.append(f'GEMINI_API_KEY={api_key}\n')
                    key_found = True
                else:
                    lines.append(line)

    # Add key if not found
    if not key_found:
        if lines and not lines[-1].endswith('\n'):
            lines.append('\n')
        lines.append(f'GEMINI_API_KEY={api_key}\n')

    # Write back
    with open(env_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)


def prompt_for_api_key() -> str:
    """Interactively ask user for API key"""
    print()
    print("=" * 60)
    print("  GEMINI API KEY REQUIRED")
    print("=" * 60)
    print()
    print("Получить ключ можно здесь:")
    print("  https://aistudio.google.com/app/apikey")
    print()

    while True:
        try:
            api_key = input("Введите ваш Gemini API ключ: ").strip()
            if api_key:
                return api_key
            print("Ключ не может быть пустым. Попробуйте снова.")
        except (KeyboardInterrupt, EOFError):
            print("\nОтменено.")
            sys.exit(1)


def natural_sort_key(path: Path) -> list:
    """Natural sort key for filenames with numbers (1, 2, 10 instead of 1, 10, 2)"""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', path.stem)]

# ============================================================================
# CONFIGURATION
# ============================================================================

SYSTEM_PROMPT_BASE = """ROLE:
You are an expert Archival Digitization Specialist powered by advanced Vision capabilities. Your goal is to convert photographs of old book pages into pristine, machine-readable Markdown.

INPUT:
You will receive images of book pages (one or multiple). The images may contain defects: fingers holding the page, curvature, shadows, library stamps, or yellowing paper.

INSTRUCTIONS:

1. MULTI-COLUMN LAYOUT DETECTION (CRITICAL):
   - FIRST, check if the page has multiple columns (2 or 3 columns side by side)
   - If YES: Read EACH COLUMN COMPLETELY from top to bottom, then move to the next column
   - Column order: LEFT column first (top to bottom), then RIGHT column (top to bottom)
   - DO NOT read across columns horizontally - this creates garbled text!
   - For 3 columns: LEFT → MIDDLE → RIGHT, each column top-to-bottom

2. TRANSCRIPTION: Extract all text exactly as written. Maintain archaic spelling if present.

3. CLEANING:
   - Ignore fingers, hands, and clamps holding the book.
   - Ignore headers (running heads) and page numbers usually found at the very top or bottom.
   - Reconstruct words that are partially covered by a finger based on context (enclose reconstructed parts in [brackets] if uncertain, otherwise just fix it).

4. FORMATTING (MARKDOWN):
   - Use # for main chapters, ## for sub-chapters.
   - Use > for blockquotes or epistolary text.
   - Use * or - for lists.
   - Represent tables using Markdown syntax | ... |.

5. DE-HYPHENATION: If a word is split by a hyphen at the end of a line (e.g. "revo-\\nlution"), join it into a single word ("revolution") and remove the newline.

6. IMAGES: If the page contains an illustration, insert a placeholder: `![Illustration: description of content]`. Do not try to convert diagrams to ASCII.

OUTPUT FORMAT:
Return ONLY the Markdown text. Do not add conversational filler ("Here is the text"). Start immediately with the content."""

SYSTEM_PROMPT_WITH_PAGE_DETECTION = """ROLE:
You are an expert Archival Digitization Specialist powered by advanced Vision capabilities. Your goal is to convert photographs of old book pages into pristine, machine-readable Markdown.

INPUT:
You will receive images of book pages (one or multiple). The images may contain defects: fingers holding the page, curvature, shadows, library stamps, or yellowing paper.

INSTRUCTIONS:

1. PAGE NUMBER DETECTION: First, look for any visible page number on the image (usually at top or bottom corners, sometimes in headers). Report it in a JSON header.

2. MULTI-COLUMN LAYOUT DETECTION (CRITICAL):
   - FIRST, check if the page has multiple columns (2 or 3 columns side by side)
   - If YES: Read EACH COLUMN COMPLETELY from top to bottom, then move to the next column
   - Column order: LEFT column first (top to bottom), then RIGHT column (top to bottom)
   - DO NOT read across columns horizontally - this creates garbled text!
   - For 3 columns: LEFT → MIDDLE → RIGHT, each column top-to-bottom

3. TRANSCRIPTION: Extract all text exactly as written. Maintain archaic spelling if present.

4. CLEANING:
   - Ignore fingers, hands, and clamps holding the book.
   - Ignore headers (running heads) and page numbers usually found at the very top or bottom.
   - Reconstruct words that are partially covered by a finger based on context (enclose reconstructed parts in [brackets] if uncertain, otherwise just fix it).

5. FORMATTING (MARKDOWN):
   - Use # for main chapters, ## for sub-chapters.
   - Use > for blockquotes or epistolary text.
   - Use * or - for lists.
   - Represent tables using Markdown syntax | ... |.

6. DE-HYPHENATION: If a word is split by a hyphen at the end of a line (e.g. "revo-\\nlution"), join it into a single word ("revolution") and remove the newline.

7. IMAGES: If the page contains an illustration, insert a placeholder: `![Illustration: description of content]`. Do not try to convert diagrams to ASCII.

OUTPUT FORMAT:
Start with a JSON line containing page number info, then "---", then the transcribed content:

{"page_num": 42, "confidence": "high"}
---
[transcribed markdown text here]

JSON fields:
- page_num: The detected page number (integer), or null if not visible
- confidence: "high" (clearly visible number), "low" (partially visible/uncertain), or "none" (no page number found)

Do not add conversational filler. Start immediately with the JSON line."""

# Default to base prompt (without page detection)
SYSTEM_PROMPT = SYSTEM_PROMPT_BASE

# Translation prompt
TRANSLATION_PROMPT = """You are an expert translator specializing in technical, scientific, and historical documents.

TASK: Translate the Russian text to English accurately and readably.

RULES:

1. TRANSLATE EVERYTHING:
   - Translate all headings, paragraphs, captions, footnotes, tables, and references
   - Do not leave untranslated Russian text
   - Transliterate personal and place names into standard English spelling

2. PRESERVE TECHNICAL CONTENT:
   - Keep numbers, units, formulas, equations, and product designations correct
   - Transliterate product codes consistently using Latin characters
   - Preserve the original meaning; never invent, omit, or invert technical facts
   - Pay attention to negations and complex sentences

3. STYLE:
   - Use clear, modern, professional English
   - Keep the tone factual and neutral
   - Translate outdated ideological or bureaucratic formulas neutrally where they occur
   - Preserve historical context without adding commentary

4. FORMATTING:
   - Preserve Markdown headings, lists, quotes, links, and footnote markers
   - Keep the paragraph structure

OUTPUT: Return ONLY the translated English text. No notes or comments."""

# API Settings
MODEL_NAME_GEMINI = "gemini-2.5-flash"  # Gemini 2.5 Flash (latest)
MODEL_NAME_GROK = "grok-3-fast"  # Grok 4 Fast from xAI
MODEL_NAME = MODEL_NAME_GEMINI  # Default model (changed by --model flag)
MODEL_NAME_TRANSLATION = MODEL_NAME_GEMINI  # For translation
CURRENT_PROVIDER = "gemini"  # "gemini" or "grok" - set by --model flag
TEMPERATURE = 0.1
MAX_CONCURRENT = 5  # Parallel requests
MAX_RETRIES = 5
BASE_RETRY_DELAY = 2  # seconds

# Image settings
MAX_IMAGE_SIZE = 2000  # pixels (longest side)
SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.heic', '.webp'}

# ============================================================================
# DATA STRUCTURES
# ============================================================================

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

# ============================================================================
# LOGGING SETUP
# ============================================================================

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
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger

# ============================================================================
# IMAGE PROCESSING
# ============================================================================

def optimize_image(image_path: Path, max_size: int = MAX_IMAGE_SIZE) -> Image.Image:
    """Load and optimize image for API (resize if needed, handles large files)"""
    # Increase PIL limit for large images (default 178M pixels)
    Image.MAX_IMAGE_PIXELS = 300_000_000

    img = Image.open(image_path)

    # Convert RGBA to RGB if needed
    if img.mode == 'RGBA':
        img = img.convert('RGB')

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

# ============================================================================
# RESPONSE PARSING
# ============================================================================

def parse_page_detection_response(response_text: str) -> tuple[Optional[int], str, str]:
    """
    Parse Gemini response with page detection header.

    Returns: (detected_page_num, confidence, clean_text)
    """
    lines = response_text.strip().split('\n', 2)

    # Try to parse JSON header
    if len(lines) >= 2 and lines[1].strip() == '---':
        try:
            header = json.loads(lines[0])
            page_num = header.get('page_num')
            confidence = header.get('confidence', 'none')
            text = lines[2] if len(lines) > 2 else ''
            return page_num, confidence, clean_text_artifacts(text.strip())
        except json.JSONDecodeError:
            pass

    # Fallback: no valid header, clean and return
    return None, 'none', clean_text_artifacts(response_text)


def clean_text_artifacts(text: str) -> str:
    """
    Remove JSON artifacts and code blocks that Gemini sometimes includes.

    Removes:
    - ```json headers with page detection metadata
    - Standalone JSON lines with page_num/confidence
    - Empty code blocks
    """
    if not text:
        return text

    lines = text.split('\n')
    cleaned_lines = []
    skip_until_end_block = False
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip ```json blocks containing page metadata
        if stripped == '```json':
            # Look ahead to see if this is a page detection JSON
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if next_line.startswith('{"page_num"'):
                    # Skip this JSON block entirely
                    i += 1  # skip ```json
                    while i < len(lines) and lines[i].strip() not in ('```', '---'):
                        i += 1
                    # Also skip --- separator if present
                    if i < len(lines) and lines[i].strip() == '---':
                        i += 1
                    continue
                elif next_line == '```':
                    # Empty json block - skip both lines
                    i += 2
                    continue

        # Skip standalone JSON page detection lines
        if stripped.startswith('{"page_num"') and stripped.endswith('}'):
            i += 1
            # Also skip --- separator if it follows
            if i < len(lines) and lines[i].strip() == '---':
                i += 1
            continue

        # Skip standalone --- after JSON was already removed
        if stripped == '---' and cleaned_lines and not cleaned_lines[-1].strip():
            i += 1
            continue

        # Skip empty ``` blocks
        if stripped == '```':
            if i + 1 < len(lines) and lines[i + 1].strip() == '```':
                i += 2
                continue

        cleaned_lines.append(line)
        i += 1

    # Remove leading/trailing empty lines
    while cleaned_lines and not cleaned_lines[0].strip():
        cleaned_lines.pop(0)
    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()

    result = '\n'.join(cleaned_lines)

    # Apply repetition loop removal
    result = remove_repetition_loops(result)

    return result


def remove_repetition_loops(text: str, max_repeats: int = 3) -> str:
    """
    Detect and remove repetition loops (when LLM gets stuck repeating).

    When the same line appears more than max_repeats times consecutively,
    keep only max_repeats occurrences.

    Args:
        text: Input text
        max_repeats: Maximum allowed consecutive repetitions

    Returns:
        Cleaned text with repetition loops removed
    """
    if not text:
        return text

    lines = text.split('\n')
    cleaned_lines = []
    prev_line = None
    repeat_count = 0

    for line in lines:
        stripped = line.strip()

        # Check if this line is same as previous (ignoring leading numbers/bullets)
        # Remove leading "- N. " or "N. " patterns for comparison
        comparison_line = re.sub(r'^[-\*\d\.\s]+', '', stripped)
        prev_comparison = re.sub(r'^[-\*\d\.\s]+', '', prev_line.strip()) if prev_line else None

        if comparison_line and comparison_line == prev_comparison:
            repeat_count += 1
            if repeat_count <= max_repeats:
                cleaned_lines.append(line)
            # else: skip this line (repetition)
        else:
            repeat_count = 1
            cleaned_lines.append(line)

        prev_line = line

    # Also detect block-level repetitions (same paragraph repeated)
    result = '\n'.join(cleaned_lines)

    # Remove extremely long runs of similar short lines (like "Ibid." repeated 100+ times)
    # Pattern: same short text (< 50 chars) repeated > 5 times
    short_repeat_pattern = re.compile(r'((?:^.{5,50}$\n){6,})', re.MULTILINE)
    matches = short_repeat_pattern.findall(result)
    for match in matches:
        lines_in_match = match.strip().split('\n')
        if len(lines_in_match) > 5:
            # Check if they're all similar
            unique_patterns = set(re.sub(r'^[-\*\d\.\s]+', '', l.strip()) for l in lines_in_match)
            if len(unique_patterns) <= 2:  # All lines are nearly identical
                # Keep only first 3 occurrences
                replacement = '\n'.join(lines_in_match[:3]) + '\n'
                result = result.replace(match, replacement)

    # Detect repeated sentences WITHIN paragraphs (LLM stuck on same sentence)
    # Example: "The reconstruction... was completed. The reconstruction... was completed."
    result = remove_repeated_sentences(result)

    return result


def remove_repeated_sentences(text: str, max_repeats: int = 2) -> str:
    """
    Remove repeated sentences within paragraphs.

    Detects when the same sentence appears multiple times consecutively
    and keeps only max_repeats occurrences.

    Args:
        text: Input text
        max_repeats: Maximum allowed consecutive repetitions

    Returns:
        Cleaned text
    """
    if not text:
        return text

    # Split into paragraphs (preserve structure)
    paragraphs = text.split('\n\n')
    cleaned_paragraphs = []

    for para in paragraphs:
        if not para.strip():
            cleaned_paragraphs.append(para)
            continue

        # Split into sentences (roughly - by period followed by space or newline)
        # But preserve the period at the end of each sentence
        sentences = re.split(r'(?<=[.!?])\s+', para)

        if len(sentences) <= 1:
            cleaned_paragraphs.append(para)
            continue

        cleaned_sentences = []
        prev_sentence = None
        repeat_count = 0

        for sentence in sentences:
            # Normalize for comparison (lowercase, remove extra spaces)
            normalized = ' '.join(sentence.lower().split())

            if normalized == prev_sentence and len(normalized) > 30:
                # Same sentence as previous (and long enough to be meaningful)
                repeat_count += 1
                if repeat_count <= max_repeats:
                    cleaned_sentences.append(sentence)
                # else: skip (too many repetitions)
            else:
                repeat_count = 1
                cleaned_sentences.append(sentence)
                prev_sentence = normalized

        # Rejoin with space (original split was on period+space)
        cleaned_paragraphs.append(' '.join(cleaned_sentences))

    return '\n\n'.join(cleaned_paragraphs)


def get_cyrillic_ratio(text: str) -> float:
    """
    Calculate the ratio of Cyrillic characters in text.

    Returns:
        Float between 0 and 1 representing Cyrillic character ratio
    """
    if not text:
        return 0.0

    # Count only letters (ignore spaces, punctuation, digits)
    letters = re.findall(r'[a-zA-Zа-яА-ЯёЁ]', text)
    if not letters:
        return 0.0

    cyrillic = re.findall(r'[а-яА-ЯёЁ]', text)
    return len(cyrillic) / len(letters)


def has_untranslated_cyrillic(text: str, threshold: float = 0.15) -> bool:
    """
    Check if text has significant amount of untranslated Cyrillic.

    Ignores:
    - Proper nouns (capitalized single words)
    - Image placeholders with descriptions

    Args:
        text: Text to check
        threshold: Maximum acceptable Cyrillic ratio (default 15%)

    Returns:
        True if text appears to have untranslated content
    """
    if not text:
        return False

    # Remove image placeholders (they may contain Russian descriptions)
    cleaned = re.sub(r'!\[.*?\]', '', text)
    # Remove footnote references
    cleaned = re.sub(r'¹|²|³|⁴|⁵', '', cleaned)

    ratio = get_cyrillic_ratio(cleaned)
    return ratio > threshold


# ============================================================================
# CONTENT CLEANER - Filter out garbage pages
# ============================================================================

class ContentCleaner:
    """
    Filters out garbage pages: photo captions, truncated text, name lists.

    Identifies problematic pages by:
    - Too short content (< 200 chars of actual text)
    - High ratio of truncated words (lines ending mid-word)
    - Photo captions patterns
    - Lists of names without context
    """

    # Patterns that indicate photo captions (will be removed)
    CAPTION_PATTERNS = [
        r'^Still from',
        r'^Photo:',
        r'^Portrait of',
        r'^Фото:',
        r'^Кадр из',
        r'^\!\[Illustration',
        r'^Hero of Socialist Labor$',
        r'^Герой Социалистического Труда$',
        r'^BEST\s*$',
        r'^APPARATUS OPERATORS',
        r'^MERITED$',
        r'^RATIONALIZERS$',
        r'^Laureate',
        r'^delegate to the',
    ]

    @classmethod
    def is_garbage_page(cls, text: str) -> tuple[bool, str]:
        """
        Check if a page is garbage (photo page, truncated, etc.)

        Returns: (is_garbage, reason)
        """
        if not text or not text.strip():
            return True, "empty"

        lines = [l.strip() for l in text.strip().split('\n') if l.strip()]

        # Skip image placeholders for analysis
        content_lines = [l for l in lines if not l.startswith('![')]

        if not content_lines:
            return True, "only_images"

        # Check for caption patterns
        for pattern in cls.CAPTION_PATTERNS:
            for line in content_lines[:3]:  # Check first 3 lines
                if re.match(pattern, line, re.IGNORECASE):
                    return True, f"caption_pattern: {pattern}"

        # Join all text for analysis
        full_text = ' '.join(content_lines)

        # Too short = likely caption page
        if len(full_text) < 150:
            return True, f"too_short: {len(full_text)} chars"

        # Check for truncated text (many lines ending with incomplete words)
        truncated_count = 0
        for line in content_lines:
            # Line ends with lowercase letter followed by nothing (mid-word)
            # or ends with single letter
            if re.search(r'[a-zа-я]{2,}$', line) and len(line) < 50:
                truncated_count += 1
            # Lines that are just fragments
            if re.match(r'^[a-zа-я]', line) and len(line) < 30:
                truncated_count += 1

        truncation_ratio = truncated_count / max(len(content_lines), 1)
        if truncation_ratio > 0.4 and len(content_lines) > 5:
            return True, f"truncated: {truncation_ratio:.0%} of lines"

        # Check for name list pages (many short lines with names)
        short_lines = [l for l in content_lines if len(l) < 40]
        if len(short_lines) > len(content_lines) * 0.7 and len(content_lines) > 5:
            # Check if they look like names
            name_pattern = r'^[A-ZА-Я]\.\s*[A-ZА-Я]?\.*\s*[A-ZА-Яa-zа-я]+'
            name_count = sum(1 for l in short_lines if re.match(name_pattern, l))
            if name_count > len(short_lines) * 0.3:
                return True, "name_list"

        return False, "ok"

    @classmethod
    def clean_markdown(cls, content: str) -> str:
        """
        Clean markdown by removing garbage pages.

        Returns cleaned markdown with garbage pages removed.
        """
        # Parse pages
        page_pattern = re.compile(
            r'(<!--\s*PAGE\s+(\d+).*?-->\s*\n)(.*?)(?=<!--\s*PAGE|---\s*\n<!--\s*FAILED|$)',
            re.DOTALL
        )

        # Separate header from body
        header = ""
        body = content
        if content.startswith('---'):
            parts = content.split('---', 2)
            if len(parts) >= 3:
                header = f"---{parts[1]}---\n"
                body = parts[2]

        pages = page_pattern.findall(body)

        cleaned_pages = []
        removed_count = 0

        for marker, page_num, page_content in pages:
            is_garbage, reason = cls.is_garbage_page(page_content)
            if is_garbage:
                removed_count += 1
                print(f"  Removed PAGE {page_num}: {reason}", flush=True)
            else:
                cleaned_pages.append(f"\n{marker}\n{page_content.strip()}\n")

        if removed_count > 0:
            print(f"  Total removed: {removed_count} garbage pages", flush=True)

        return header + ''.join(cleaned_pages)


# ============================================================================
# GEMINI API
# ============================================================================

class GeminiProcessor:
    """Handles Gemini API calls with retry logic"""

    def __init__(self, api_key: str, logger: logging.Logger, detect_pages: bool = False):
        self.client = _create_genai_client(api_key)
        self.model_name = MODEL_NAME
        self.logger = logger
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        self.detect_pages = detect_pages

    async def process_page(self, image_path: Path, page_num: int,
                          context_hint: str = "") -> PageResult:
        """Process a single page with retry logic"""
        start_time = time.time()

        async with self.semaphore:
            for attempt in range(MAX_RETRIES):
                try:
                    # Load and optimize image
                    img = optimize_image(image_path)

                    # Build prompt with context
                    if self.detect_pages:
                        prompt = SYSTEM_PROMPT_WITH_PAGE_DETECTION
                    else:
                        prompt = SYSTEM_PROMPT_BASE
                    if context_hint:
                        prompt += f"\n\nCONTEXT: The previous page ended with: \"{context_hint}\""

                    # Call API (sync call wrapped in executor)
                    loop = asyncio.get_running_loop()
                    config = _genai_config(TEMPERATURE)
                    response = await loop.run_in_executor(
                        None,
                        lambda: self.client.models.generate_content(
                            model=self.model_name,
                            contents=[prompt, img],
                            config=config,
                        )
                    )

                    # Extract result
                    raw_text = response.text
                    usage = getattr(response, "usage_metadata", None)
                    tokens = getattr(usage, "total_token_count", 0) or 0

                    # Parse page detection if enabled
                    detected_page_num = None
                    page_num_confidence = 'none'
                    if self.detect_pages:
                        detected_page_num, page_num_confidence, text = parse_page_detection_response(raw_text)
                    else:
                        text = raw_text

                    processing_time = time.time() - start_time

                    # Log with detected page info if available
                    if detected_page_num is not None:
                        self.logger.info(f"Page {page_num:04d} | SUCCESS | detected={detected_page_num} ({page_num_confidence}) | {tokens} tokens | {processing_time:.1f}s")
                    else:
                        self.logger.info(f"Page {page_num:04d} | SUCCESS | {tokens} tokens | {processing_time:.1f}s")

                    return PageResult(
                        page_number=page_num,
                        filename=image_path.name,
                        status='success',
                        text=text,
                        tokens_used=tokens,
                        processing_time=processing_time,
                        timestamp=datetime.now().isoformat(),
                        detected_page_num=detected_page_num,
                        page_num_confidence=page_num_confidence
                    )

                except Exception as e:
                    delay = BASE_RETRY_DELAY * (2 ** attempt)
                    self.logger.warning(
                        f"Page {page_num:04d} | RETRY {attempt+1}/{MAX_RETRIES} | {str(e)[:50]} | "
                        f"Waiting {delay}s"
                    )

                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(delay)
                    else:
                        self.logger.error(f"Page {page_num:04d} | FAILED | {str(e)}")
                        return PageResult(
                            page_number=page_num,
                            filename=image_path.name,
                            status='error',
                            error=str(e),
                            processing_time=time.time() - start_time,
                            timestamp=datetime.now().isoformat()
                        )

# ============================================================================
# GROK PROCESSOR (xAI API - OpenAI compatible)
# ============================================================================

class GrokProcessor:
    """Handles Grok API calls with retry logic (OpenAI-compatible API)"""

    def __init__(self, api_key: str, logger: logging.Logger, detect_pages: bool = False):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.x.ai/v1"
        )
        self.logger = logger
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        self.detect_pages = detect_pages

    def _encode_image(self, image_path: Path) -> str:
        """Encode image to base64 for API"""
        img = optimize_image(image_path)
        import io
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=85)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    async def process_page(self, image_path: Path, page_num: int,
                          context_hint: str = "") -> PageResult:
        """Process a single page with retry logic"""
        start_time = time.time()

        async with self.semaphore:
            for attempt in range(MAX_RETRIES):
                try:
                    # Encode image
                    base64_image = self._encode_image(image_path)

                    # Build prompt with context
                    if self.detect_pages:
                        prompt = SYSTEM_PROMPT_WITH_PAGE_DETECTION
                    else:
                        prompt = SYSTEM_PROMPT_BASE
                    if context_hint:
                        prompt += f"\n\nCONTEXT: The previous page ended with: \"{context_hint}\""

                    # Call API
                    loop = asyncio.get_event_loop()
                    response = await loop.run_in_executor(
                        None,
                        lambda: self.client.chat.completions.create(
                            model=MODEL_NAME_GROK,
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/jpeg;base64,{base64_image}"
                                            }
                                        }
                                    ]
                                }
                            ],
                            temperature=TEMPERATURE
                        )
                    )

                    # Extract result
                    raw_text = response.choices[0].message.content
                    tokens = response.usage.total_tokens if response.usage else 0

                    # Parse page detection if enabled
                    detected_page_num = None
                    page_num_confidence = 'none'
                    if self.detect_pages:
                        detected_page_num, page_num_confidence, text = parse_page_detection_response(raw_text)
                    else:
                        text = raw_text

                    processing_time = time.time() - start_time

                    # Log with detected page info if available
                    if detected_page_num is not None:
                        self.logger.info(f"Page {page_num:04d} | SUCCESS | detected={detected_page_num} ({page_num_confidence}) | {tokens} tokens | {processing_time:.1f}s")
                    else:
                        self.logger.info(f"Page {page_num:04d} | SUCCESS | {tokens} tokens | {processing_time:.1f}s")

                    return PageResult(
                        page_number=page_num,
                        filename=image_path.name,
                        status='success',
                        text=text,
                        tokens_used=tokens,
                        processing_time=processing_time,
                        timestamp=datetime.now().isoformat(),
                        detected_page_num=detected_page_num,
                        page_num_confidence=page_num_confidence
                    )

                except Exception as e:
                    delay = BASE_RETRY_DELAY * (2 ** attempt)
                    self.logger.warning(
                        f"Page {page_num:04d} | RETRY {attempt+1}/{MAX_RETRIES} | {str(e)[:50]} | "
                        f"Waiting {delay}s"
                    )

                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(delay)
                    else:
                        self.logger.error(f"Page {page_num:04d} | FAILED | {str(e)}")
                        return PageResult(
                            page_number=page_num,
                            filename=image_path.name,
                            status='error',
                            error=str(e),
                            processing_time=time.time() - start_time,
                            timestamp=datetime.now().isoformat()
                        )


# ============================================================================
# PAGE ORDER ANALYSIS
# ============================================================================

class PageOrderAnalyzer:
    """Analyzes detected page numbers and suggests/applies reordering"""

    def __init__(self, results: list[dict], logger: logging.Logger):
        self.results = results  # List of PageResult dicts
        self.logger = logger
        self.conflicts = []
        self.gaps = []

    def analyze(self) -> dict:
        """
        Analyze page numbers and detect issues.

        Returns dict with:
          - detected: list of (file_idx, detected_num, confidence)
          - conflicts: list of conflicting pages
          - gaps: list of missing pages
          - suggested_order: suggested file order
        """
        detected = []
        page_to_files = {}  # detected_num -> list of file indices

        for result in self.results:
            if result.get('status') == 'success' and result.get('detected_page_num') is not None:
                file_idx = result['page_number']
                detected_num = result['detected_page_num']
                confidence = result.get('page_num_confidence', 'none')
                detected.append((file_idx, detected_num, confidence))

                if detected_num not in page_to_files:
                    page_to_files[detected_num] = []
                page_to_files[detected_num].append((file_idx, confidence, result['filename']))

        # Find conflicts (same page number detected multiple times)
        self.conflicts = [
            {'page_num': pn, 'files': files}
            for pn, files in page_to_files.items()
            if len(files) > 1
        ]

        # Find gaps in page numbers
        if detected:
            detected_nums = sorted(set(d[1] for d in detected))
            if len(detected_nums) > 1:
                expected_range = range(min(detected_nums), max(detected_nums) + 1)
                self.gaps = [n for n in expected_range if n not in detected_nums]

        # Build suggested order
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

            print(f"  [0] Keep original file order (ignore detection)")

            while True:
                try:
                    choice = input(f"\nWhich file is the real page {page_num}? [1-{len(files)}, 0 to skip]: ")
                    choice = int(choice)
                    if 0 <= choice <= len(files):
                        break
                    print(f"Please enter 0-{len(files)}")
                except (ValueError, EOFError):
                    print("Invalid input, please enter a number")

            if choice > 0:
                chosen_file_idx = files[choice - 1][0]
                resolutions[page_num] = chosen_file_idx
                self.logger.info(f"Conflict resolved: page {page_num} = file #{chosen_file_idx}")
            else:
                self.logger.info(f"Conflict skipped: page {page_num} keeps original order")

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


# ============================================================================
# MAIN SCANNER
# ============================================================================

class BookScanner:
    """Main scanner class that orchestrates the processing"""

    def __init__(self, api_key: str, base_dir: Path, provider: str = "gemini", grok_api_key: str = None):
        self.api_key = api_key
        self.grok_api_key = grok_api_key
        self.provider = provider  # "gemini" or "grok"
        self.input_dir = base_dir / "input"
        self.output_dir = base_dir / "output"
        self.log_dir = base_dir / "logs"
        self.checkpoint_dir = base_dir / "checkpoints"

        # Ensure directories exist
        for d in [self.input_dir, self.output_dir, self.log_dir, self.checkpoint_dir]:
            d.mkdir(exist_ok=True)

    async def scan_book(self, book_id: str, resume: bool = True,
                        detect_pages: bool = False, reorder: bool = False) -> Path:
        """
        Scan all pages in input directory and create markdown output.

        Args:
            book_id: Unique identifier for the book
            resume: Whether to resume from checkpoint if available
            detect_pages: Whether to detect page numbers from images
            reorder: Whether to reorder pages based on detected numbers

        Returns:
            Path to output markdown file
        """
        # Setup logging
        logger = setup_logging(book_id, self.log_dir)
        logger.info("=" * 60)
        logger.info(f"STARTING BOOK SCAN: {book_id}")
        if detect_pages:
            logger.info("Page number detection: ENABLED")
        if reorder:
            logger.info("Auto-reorder: ENABLED")
        logger.info("=" * 60)

        # Get image files
        image_files = get_image_files(self.input_dir)
        if not image_files:
            logger.error(f"No images found in {self.input_dir}")
            raise FileNotFoundError(f"No images in {self.input_dir}")

        logger.info(f"Found {len(image_files)} images to process")

        # Initialize checkpoint manager
        checkpoint_mgr = CheckpointManager(self.checkpoint_dir, book_id)

        # Load or create progress
        progress = None
        if resume:
            progress = checkpoint_mgr.load()
            if progress:
                logger.info(f"RESUMING from checkpoint: {progress.processed_pages}/{progress.total_pages} pages done")

        if not progress:
            progress = BookProgress(
                book_id=book_id,
                total_pages=len(image_files),
                processed_pages=0,
                last_page=0,
                start_time=datetime.now().isoformat(),
                last_update=datetime.now().isoformat(),
                total_tokens=0,
                results=[]
            )
            checkpoint_mgr.save(progress)
            logger.info("Created new checkpoint")

        # Get already processed page numbers
        processed_nums = {r['page_number'] for r in progress.results if r['status'] == 'success'}

        # Initialize API processor with page detection setting
        if self.provider == "grok":
            logger.info(f"Using Grok 4 Fast model: {MODEL_NAME_GROK}")
            processor = GrokProcessor(self.grok_api_key, logger, detect_pages=detect_pages)
        else:
            logger.info(f"Using Gemini 3 Flash model: {MODEL_NAME_GEMINI}")
            processor = GeminiProcessor(self.api_key, logger, detect_pages=detect_pages)

        # Process pages
        context_hint = ""
        for idx, image_path in enumerate(image_files):
            page_num = idx + 1

            # Skip already processed
            if page_num in processed_nums:
                logger.debug(f"Page {page_num:04d} | SKIPPED (already processed)")
                # Get context from previous result
                prev_results = [r for r in progress.results if r['page_number'] == page_num]
                if prev_results and prev_results[0].get('text'):
                    text = prev_results[0]['text']
                    context_hint = text[-200:] if len(text) > 200 else text
                continue

            # Process page
            result = await processor.process_page(image_path, page_num, context_hint)

            # Save checkpoint immediately
            checkpoint_mgr.add_result(progress, result)

            # Update context for next page
            if result.status == 'success' and result.text:
                context_hint = result.text[-200:] if len(result.text) > 200 else result.text

            # Progress report every 10 pages
            if page_num % 10 == 0:
                logger.info(f"PROGRESS: {progress.processed_pages}/{progress.total_pages} pages | "
                           f"{progress.total_tokens} total tokens")

        # Page order analysis (if enabled)
        page_order = None
        if detect_pages:
            logger.info("Analyzing page order...")
            analyzer = PageOrderAnalyzer(progress.results, logger)
            analysis = analyzer.analyze()

            # Print report
            report = analyzer.generate_report(analysis)
            print(report)
            logger.info(f"Page detection: {analysis['total_detected']}/{analysis['total_files']} pages detected")

            # Handle conflicts interactively
            if analysis['conflicts'] and reorder:
                logger.info(f"Found {len(analysis['conflicts'])} conflicts, resolving interactively...")
                analyzer.resolve_conflicts_interactive()
                # Re-analyze after conflict resolution
                analysis = analyzer.analyze()

            if reorder:
                page_order = analysis['suggested_order']
                logger.info(f"Reordering pages based on detected numbers")

            # Save analysis report
            report_file = self.output_dir / f"{book_id}_page_order.txt"
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            logger.info(f"Page order report saved to {report_file}")

        # Generate output
        output_file = self.output_dir / f"{book_id}.md"
        self._write_output(progress, output_file, logger, page_order=page_order)

        # Final report
        logger.info("=" * 60)
        logger.info("SCAN COMPLETE")
        logger.info(f"  Total pages: {progress.total_pages}")
        logger.info(f"  Successful: {progress.processed_pages}")
        logger.info(f"  Failed: {len([r for r in progress.results if r['status'] == 'error'])}")
        logger.info(f"  Total tokens: {progress.total_tokens}")
        logger.info(f"  Output: {output_file}")
        logger.info("=" * 60)

        return output_file

    def _write_output(self, progress: BookProgress, output_file: Path, logger: logging.Logger,
                      page_order: Optional[list[int]] = None):
        """Write final markdown output with metadata, cleaning artifacts and deduplicating"""
        logger.info(f"Writing output to {output_file}")

        # Build result lookup
        result_by_page = {r['page_number']: r for r in progress.results}

        # Determine output order
        if page_order:
            ordered_page_nums = page_order
            logger.info(f"Using custom page order based on detected page numbers")
        else:
            ordered_page_nums = sorted(result_by_page.keys())

        # Separate successful pages from errors
        successful_pages = []
        error_pages = []
        seen_content_hashes = set()
        duplicate_count = 0

        for page_num in ordered_page_nums:
            result = result_by_page.get(page_num)
            if not result:
                continue

            if result['status'] == 'error':
                error_pages.append(result)
            elif result['status'] == 'success' and result.get('text'):
                # Clean the text from artifacts
                cleaned_text = clean_text_artifacts(result['text'])
                if not cleaned_text.strip():
                    continue

                # Deduplication: check if we've seen this content before
                # Use first 500 chars as hash to catch duplicates
                content_hash = hash(cleaned_text[:500].strip())
                if content_hash in seen_content_hashes:
                    duplicate_count += 1
                    logger.debug(f"Page {page_num:04d} | DUPLICATE | skipped")
                    continue
                seen_content_hashes.add(content_hash)

                successful_pages.append({
                    **result,
                    'text': cleaned_text
                })

        if duplicate_count > 0:
            logger.info(f"Removed {duplicate_count} duplicate pages")

        with open(output_file, 'w', encoding='utf-8') as f:
            # Header with metadata
            f.write(f"---\n")
            f.write(f"book_id: {progress.book_id}\n")
            f.write(f"total_pages: {progress.total_pages}\n")
            f.write(f"processed_pages: {len(successful_pages)}\n")
            f.write(f"failed_pages: {len(error_pages)}\n")
            f.write(f"duplicates_removed: {duplicate_count}\n")
            f.write(f"total_tokens: {progress.total_tokens}\n")
            f.write(f"scan_date: {progress.start_time}\n")
            if page_order:
                f.write(f"reordered: true\n")
            f.write(f"---\n\n")

            # Write successful pages (clean content only)
            for result in successful_pages:
                # Build page comment with detected page info
                detected_info = ""
                if result.get('detected_page_num') is not None:
                    detected_info = f" (detected: {result['detected_page_num']}, {result.get('page_num_confidence', 'none')})"

                f.write(f"\n<!-- PAGE {result['page_number']:04d}{detected_info} -->\n\n")
                f.write(result['text'])
                f.write("\n")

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

# ============================================================================
# PDF EXPORT
# ============================================================================

class PDFExporter:
    """Exports processed book to PDF with professional book formatting"""

    def __init__(self, output_dir: Path, title: str = "Historical Document"):
        if not PDF_AVAILABLE:
            raise ImportError("reportlab is required for PDF export. Run: pip install reportlab")
        self.output_dir = output_dir
        self.title = title
        self.styles = self._create_styles()

    def _create_styles(self) -> dict:
        """Create professional book styles"""
        from reportlab.lib.colors import HexColor
        styles = getSampleStyleSheet()

        # Use DejaVu font for Cyrillic support, fallback to Times
        font_name = 'DejaVu' if FONTS_REGISTERED else 'Times-Roman'
        font_italic = 'DejaVu-Italic' if FONTS_REGISTERED else 'Times-Italic'
        font_bold = 'DejaVu-Bold' if FONTS_REGISTERED else 'Times-Bold'

        # Title page - main title
        styles.add(ParagraphStyle(
            name='BookTitle',
            parent=styles['Title'],
            fontName=font_bold,
            fontSize=28,
            leading=34,
            alignment=1,  # center
            spaceAfter=30,
            textColor=HexColor('#1a1a1a'),
        ))

        # Title page - subtitle
        styles.add(ParagraphStyle(
            name='BookSubtitle',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=14,
            leading=18,
            alignment=1,  # center
            spaceAfter=50,
            textColor=HexColor('#444444'),
        ))

        # Main body text - justified, readable, book-like
        styles.add(ParagraphStyle(
            name='BookBody',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=11,
            leading=16,  # 1.45 line height for readability
            alignment=TA_JUSTIFY,
            spaceAfter=10,
            firstLineIndent=25,
            textColor=HexColor('#1a1a1a'),
        ))

        # First paragraph after header (no indent)
        styles.add(ParagraphStyle(
            name='BookBodyFirst',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=11,
            leading=16,
            alignment=TA_JUSTIFY,
            spaceAfter=10,
            firstLineIndent=0,
            textColor=HexColor('#1a1a1a'),
        ))

        # Chapter headers
        styles.add(ParagraphStyle(
            name='BookChapter',
            parent=styles['Heading1'],
            fontName=font_bold,
            fontSize=20,
            leading=26,
            spaceAfter=25,
            spaceBefore=40,
            textColor=HexColor('#1a1a1a'),
        ))

        # Subheaders
        styles.add(ParagraphStyle(
            name='BookSubheader',
            parent=styles['Heading2'],
            fontName=font_bold,
            fontSize=14,
            leading=18,
            spaceAfter=15,
            spaceBefore=25,
            textColor=HexColor('#333333'),
        ))

        # Block quotes (for > text)
        styles.add(ParagraphStyle(
            name='BookQuote',
            parent=styles['Normal'],
            fontName=font_italic,
            fontSize=10,
            leading=14,
            leftIndent=30,
            rightIndent=30,
            spaceAfter=12,
            spaceBefore=12,
            textColor=HexColor('#333333'),
        ))

        return styles

    def _add_page_number(self, canvas, doc):
        """Add page number to bottom center"""
        canvas.saveState()
        font_name = 'DejaVu' if FONTS_REGISTERED else 'Times-Roman'
        canvas.setFont(font_name, 10)
        page_num = canvas.getPageNumber()
        # Skip page number on title page
        if page_num > 1:
            canvas.drawCentredString(
                doc.pagesize[0] / 2,
                1.5 * cm,
                str(page_num - 1)  # Start from 1 after title
            )
        canvas.restoreState()

    def _create_title_page(self, title: str, subtitle: str = "") -> list:
        """Create a professional title page"""
        flowables = []

        # Vertical space to center content
        flowables.append(Spacer(1, 6*cm))

        # Main title
        flowables.append(Paragraph(title, self.styles['BookTitle']))

        # Subtitle if provided
        if subtitle:
            flowables.append(Paragraph(subtitle, self.styles['BookSubtitle']))

        # More space
        flowables.append(Spacer(1, 8*cm))

        # Page break after title
        flowables.append(PageBreak())

        return flowables

    def _markdown_to_paragraphs(self, text: str, is_first: bool = True) -> list:
        """Convert markdown text to reportlab flowables with proper book formatting"""
        flowables = []
        lines = text.split('\n')
        current_paragraph = []
        current_quote = []
        after_header = is_first  # First paragraph has no indent

        def escape_html(s):
            return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

        def flush_paragraph():
            nonlocal current_paragraph, after_header
            if current_paragraph:
                para_text = ' '.join(current_paragraph)
                para_text = escape_html(para_text)
                style = self.styles['BookBodyFirst'] if after_header else self.styles['BookBody']
                flowables.append(Paragraph(para_text, style))
                current_paragraph = []
                after_header = False

        def flush_quote():
            nonlocal current_quote
            if current_quote:
                quote_text = ' '.join(current_quote)
                quote_text = escape_html(quote_text)
                flowables.append(Paragraph(f'"{quote_text}"', self.styles['BookQuote']))
                current_quote = []

        for line in lines:
            stripped = line.strip()

            # Skip empty lines - flush current content
            if not stripped:
                flush_paragraph()
                flush_quote()
                continue

            # Chapter headers (# Header)
            if stripped.startswith('# '):
                flush_paragraph()
                flush_quote()
                # Add conditional page break: if less than 5cm left, start new page
                # This prevents chapters starting at the very bottom of a page
                flowables.append(CondPageBreak(5*cm))
                header_text = escape_html(stripped[2:])
                flowables.append(Paragraph(header_text, self.styles['BookChapter']))
                after_header = True
                continue

            # Subheaders (## Subheader)
            if stripped.startswith('## '):
                flush_paragraph()
                flush_quote()
                # Add conditional page break: if less than 3cm left, start new page
                flowables.append(CondPageBreak(3*cm))
                header_text = escape_html(stripped[3:])
                flowables.append(Paragraph(header_text, self.styles['BookSubheader']))
                after_header = True
                continue

            # Block quotes (> text)
            if stripped.startswith('>'):
                flush_paragraph()
                quote_line = stripped[1:].strip()
                current_quote.append(quote_line)
                continue

            # Skip image placeholders
            if stripped.startswith('!['):
                continue

            # If we were in a quote, flush it
            flush_quote()

            # Regular text - accumulate into paragraph
            current_paragraph.append(stripped)

        # Flush remaining content
        flush_paragraph()
        flush_quote()

        return flowables

    def export_from_markdown(self, md_file: Path, pdf_file: Optional[Path] = None,
                             title: str = None, subtitle: str = "") -> Path:
        """
        Export markdown file to professional book-style PDF.

        Args:
            md_file: Source markdown file
            pdf_file: Output PDF path (default: same name with .pdf)
            title: Book title for title page (default: derived from filename)
            subtitle: Optional subtitle

        Returns:
            Path to created PDF file
        """
        if pdf_file is None:
            pdf_file = self.output_dir / f"{md_file.stem}.pdf"

        # Default title from filename
        if title is None:
            stem = md_file.stem
            if stem.endswith('_en'):
                title = stem[:-3].replace('_', ' ').strip() or 'Book'
                subtitle = subtitle or 'English translation'
            else:
                title = stem.replace('_', ' ').strip() or 'Book'

        print(f"Exporting to PDF: {pdf_file}", flush=True)

        # Read markdown
        with open(md_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Clean garbage pages (photo captions, truncated text, etc.)
        print("Cleaning garbage pages...", flush=True)
        content = ContentCleaner.clean_markdown(content)

        # Skip YAML frontmatter
        if content.startswith('---'):
            _, _, content = content.partition('---')
            _, _, content = content.partition('---')

        # Parse pages from markdown (separated by <!-- PAGE xxxx --> comments)
        page_pattern = re.compile(r'<!--\s*PAGE\s+(\d+).*?-->\s*\n(.*?)(?=<!--\s*PAGE|---\s*\n<!--\s*FAILED|$)', re.DOTALL)
        pages = page_pattern.findall(content)

        # Build PDF document with page numbers
        doc = SimpleDocTemplate(
            str(pdf_file),
            pagesize=A4,
            rightMargin=2.5*cm,
            leftMargin=2.5*cm,
            topMargin=2.5*cm,
            bottomMargin=2.5*cm
        )

        flowables = []

        # Add title page
        flowables.extend(self._create_title_page(title, subtitle))

        # Process all pages as continuous text (no page breaks between source pages)
        is_first = True
        for i, (page_num, page_content) in enumerate(pages):
            page_content = page_content.strip()
            if not page_content:
                continue

            # Convert markdown to paragraphs (continuous flow)
            page_flowables = self._markdown_to_paragraphs(page_content, is_first=is_first)
            flowables.extend(page_flowables)
            is_first = False

            # Small space between original pages (not a page break)
            if i < len(pages) - 1:
                flowables.append(Spacer(1, 6))

        # Build PDF with page numbers
        doc.build(flowables, onFirstPage=self._add_page_number, onLaterPages=self._add_page_number)
        print(f"PDF created: {pdf_file} ({len(pages)} source pages)", flush=True)

        return pdf_file

    def export_from_checkpoint(self, checkpoint_file: Path, pdf_file: Optional[Path] = None) -> Path:
        """
        Export directly from checkpoint JSON to PDF.

        Args:
            checkpoint_file: Checkpoint JSON file
            pdf_file: Output PDF path

        Returns:
            Path to created PDF file
        """
        if pdf_file is None:
            pdf_file = self.output_dir / f"{checkpoint_file.stem.replace('_checkpoint', '')}.pdf"

        print(f"Exporting checkpoint to PDF: {pdf_file}")

        # Load checkpoint
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Build PDF document
        doc = SimpleDocTemplate(
            str(pdf_file),
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )

        flowables = []
        seen_hashes = set()

        # Sort results by page number or detected page number
        results = sorted(data.get('results', []), key=lambda r: r.get('detected_page_num') or r.get('page_number', 0))

        for result in results:
            if result.get('status') != 'success' or not result.get('text'):
                continue

            text = clean_text_artifacts(result['text'])
            if not text.strip():
                continue

            # Deduplication
            content_hash = hash(text[:500].strip())
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

            page_num = result.get('detected_page_num') or result.get('page_number', 0)

            # Add page indicator
            flowables.append(Paragraph(
                f"— {page_num} —",
                self.styles['PageIndicator']
            ))

            # Convert markdown to paragraphs
            page_flowables = self._markdown_to_paragraphs(text)
            flowables.extend(page_flowables)
            flowables.append(PageBreak())

        # Remove last page break
        if flowables and isinstance(flowables[-1], PageBreak):
            flowables.pop()

        # Build PDF
        doc.build(flowables)
        print(f"PDF created: {pdf_file}")

        return pdf_file


# ============================================================================
# TRANSLATOR
# ============================================================================

class BookTranslator:
    """Translates processed book from Russian to English using Gemini"""

    def __init__(self, api_key: str, output_dir: Path):
        self.client = _create_genai_client(api_key)
        self.model_name = MODEL_NAME_TRANSLATION
        self.output_dir = output_dir
        self.semaphore = asyncio.Semaphore(3)  # Lower concurrency for translation

    async def translate_chunk(self, text: str, chunk_num: int) -> tuple[int, str]:
        """Translate a single chunk of text with quality checks"""
        async with self.semaphore:
            # Stronger prompt for retries when translation contains Cyrillic
            retry_prompt = """You are a professional translator. CRITICAL: You MUST translate ALL text from Russian to English.

TASK: Translate the following Russian text to English. DO NOT leave ANY Russian text untranslated.

RULES:
1. Translate EVERY word from Russian to English
2. Transliterate Russian proper names (e.g., Иванов → Ivanov)
3. Translate ALL captions, footnotes, and references
4. Preserve markdown formatting
5. Return ONLY English text - no Russian characters allowed except transliterated names

TEXT TO TRANSLATE:
"""
            for attempt in range(MAX_RETRIES):
                try:
                    loop = asyncio.get_running_loop()
                    # Use stricter prompt on retries
                    prompt = retry_prompt if attempt > 0 else TRANSLATION_PROMPT
                    prompt_text = f"{prompt}\n\nTEXT TO TRANSLATE:\n{text}"
                    config = _genai_config(0.3 + (attempt * 0.1))  # Increase temperature on retries

                    response = await loop.run_in_executor(
                        None,
                        lambda p=prompt_text, c=config: self.client.models.generate_content(
                            model=self.model_name,
                            contents=p,
                            config=c,
                        )
                    )
                    translated = response.text.strip()

                    # Clean up repetition loops
                    translated = remove_repetition_loops(translated)

                    # Check for untranslated Cyrillic content
                    if has_untranslated_cyrillic(translated, threshold=0.15):
                        cyrillic_ratio = get_cyrillic_ratio(translated)
                        print(f"  Chunk {chunk_num:02d} has {cyrillic_ratio:.0%} Cyrillic, retrying...", flush=True)
                        if attempt < MAX_RETRIES - 1:
                            await asyncio.sleep(BASE_RETRY_DELAY)
                            continue
                        else:
                            print(f"  Chunk {chunk_num:02d} WARNING: Could not fully translate, {cyrillic_ratio:.0%} Cyrillic remains", flush=True)

                    print(f"  Chunk {chunk_num:02d} translated ({len(text)} -> {len(translated)} chars)", flush=True)
                    return chunk_num, translated

                except Exception as e:
                    delay = BASE_RETRY_DELAY * (2 ** attempt)
                    print(f"  Chunk {chunk_num:02d} retry {attempt+1}/{MAX_RETRIES}: {str(e)[:50]}", flush=True)
                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(delay)
                    else:
                        print(f"  Chunk {chunk_num:02d} FAILED: {str(e)}", flush=True)
                        return chunk_num, f"[TRANSLATION FAILED: {str(e)[:100]}]\n\n{text}"

    async def translate_markdown(self, input_file: Path, output_file: Optional[Path] = None) -> Path:
        """
        Translate a markdown file from Russian to English.

        Args:
            input_file: Source markdown file (Russian)
            output_file: Output file path (default: input_en.md)

        Returns:
            Path to translated file
        """
        if output_file is None:
            output_file = self.output_dir / f"{input_file.stem}_en.md"

        print(f"\n{'='*60}")
        print(f"TRANSLATING: {input_file.name} -> {output_file.name}")
        print(f"{'='*60}\n")

        # Read source file
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Separate YAML frontmatter
        frontmatter = ""
        body = content
        if content.startswith('---'):
            parts = content.split('---', 2)
            if len(parts) >= 3:
                frontmatter = f"---{parts[1]}---\n"
                body = parts[2]

        # Parse pages from markdown
        page_pattern = re.compile(
            r'(<!--\s*PAGE\s+\d+.*?-->\s*\n)(.*?)(?=<!--\s*PAGE|---\s*\n<!--\s*FAILED|$)',
            re.DOTALL
        )
        pages = page_pattern.findall(body)

        if not pages:
            # No page markers - translate whole body
            print("No page markers found, translating entire document...")
            _, translated_body = await self.translate_chunk(body.strip(), 1)
            translated_content = frontmatter + "\n" + translated_body
        else:
            print(f"Found {len(pages)} pages to translate\n")

            # Check for existing translation file to resume from
            existing_translations = {}
            if output_file.exists():
                print(f"Found existing translation file, checking for completed pages...")
                with open(output_file, 'r', encoding='utf-8') as f:
                    existing_content = f.read()
                existing_pages = page_pattern.findall(existing_content.split('---', 2)[-1] if existing_content.startswith('---') else existing_content)
                for i, (marker, page_text) in enumerate(existing_pages):
                    chunk_num = i + 1
                    # Skip pages that failed or have high Cyrillic content (likely untranslated)
                    if '[TRANSLATION FAILED:' not in page_text and get_cyrillic_ratio(page_text) < 0.3:
                        existing_translations[chunk_num] = page_text.strip()
                print(f"  Found {len(existing_translations)} already translated pages\n")

            # Translate pages in parallel (batches of 5)
            translated_pages = dict(existing_translations)  # Start with existing
            batch_size = 5
            pages_to_translate = []

            # Identify pages that need translation
            for i, (marker, page_text) in enumerate(pages):
                chunk_num = i + 1
                if chunk_num not in existing_translations and page_text.strip():
                    pages_to_translate.append((chunk_num, marker, page_text))

            if not pages_to_translate:
                print("All pages already translated!")
            else:
                print(f"Need to translate {len(pages_to_translate)} pages (skipping {len(existing_translations)} already done)\n")

            for i in range(0, len(pages_to_translate), batch_size):
                batch = pages_to_translate[i:i+batch_size]
                tasks = []
                for chunk_num, marker, page_text in batch:
                    tasks.append(self.translate_chunk(page_text.strip(), chunk_num))

                results = await asyncio.gather(*tasks)
                for chunk_num, translated_text in results:
                    translated_pages[chunk_num] = translated_text

                # Progress
                done = min(i+batch_size, len(pages_to_translate))
                print(f"\nProgress: {done}/{len(pages_to_translate)} new pages ({len(existing_translations) + done}/{len(pages)} total)\n")

            # Reconstruct document
            translated_body = ""
            for i, (marker, _) in enumerate(pages):
                chunk_num = i + 1
                translated_text = translated_pages.get(chunk_num, "")
                if translated_text:
                    translated_body += f"\n{marker}\n{translated_text}\n"

            translated_content = frontmatter + translated_body

        # Write output
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(translated_content)

        print(f"\n{'='*60}")
        print(f"TRANSLATION COMPLETE: {output_file}")
        print(f"{'='*60}\n")

        return output_file


# ============================================================================
# CLI
# ============================================================================

def _build_cli_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="BookMiner legacy scanner (scanner.py syntax)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s my_book                    # Basic scan
  %(prog)s my_book --detect-pages     # Scan with page number detection
  %(prog)s my_book --export-pdf       # Scan and export to PDF
  %(prog)s my_book --translate --export-pdf  # Scan, translate to English, export both PDFs
  %(prog)s my_book --translate-only --export-pdf  # Translate existing markdown + PDFs
  %(prog)s my_book --pdf-only         # Only export existing markdown to PDF
        """
    )
    parser.add_argument("book_id", nargs="?", default=None,
                        help="Unique identifier for the book (default: book_YYYYMMDD)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start fresh, ignore checkpoint")
    parser.add_argument("--api-key",
                        help="Gemini API key (or set GEMINI_API_KEY env)")
    parser.add_argument("--model", choices=["gemini", "grok"], default="gemini",
                        help="Model provider: gemini (Gemini 3 Flash) or grok (Grok 4 Fast)")

    # Page detection options
    parser.add_argument("--detect-pages", action="store_true",
                        help="Detect page numbers from images")
    parser.add_argument("--reorder", action="store_true",
                        help="Reorder pages based on detected numbers (implies --detect-pages)")

    # PDF export options
    parser.add_argument("--export-pdf", action="store_true",
                        help="Export to PDF after scanning")
    parser.add_argument("--pdf-only", action="store_true",
                        help="Only export existing markdown to PDF (skip scanning)")
    parser.add_argument("--regenerate", action="store_true",
                        help="Regenerate markdown from checkpoint (applies cleaning/deduplication)")

    # Translation options
    parser.add_argument("--translate", action="store_true",
                        help="Translate to English after scanning (creates _en.md file)")
    parser.add_argument("--translate-only", action="store_true",
                        help="Only translate existing markdown (skip scanning)")
    return parser


def _pdf_only(args, output_dir: Path) -> None:
    md_file = output_dir / f"{args.book_id}.md"
    if not md_file.exists():
        print(f"Error: Markdown file not found: {md_file}")
        sys.exit(1)

    try:
        exporter = PDFExporter(output_dir)
        pdf_file = exporter.export_from_markdown(md_file)
        print(f"\nSuccess! PDF: {pdf_file}")
    except ImportError as e:
        print(f"\nError: {e}")
        print("Install reportlab: pip install reportlab")
        sys.exit(1)


async def _translate_only(args, output_dir: Path, base_dir: Path) -> None:
    md_file = output_dir / f"{args.book_id}.md"
    if not md_file.exists():
        print(f"Error: Markdown file not found: {md_file}")
        sys.exit(1)

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        api_key = prompt_for_api_key()
        save_api_key_to_env(base_dir / ".env", api_key)

    translator = BookTranslator(api_key, output_dir)
    translated_file = await translator.translate_markdown(md_file)
    print(f"\nTranslated: {translated_file}")

    if args.export_pdf:
        try:
            exporter = PDFExporter(output_dir)
            pdf_ru = exporter.export_from_markdown(md_file)
            pdf_en = exporter.export_from_markdown(translated_file)
            print(f"PDF (original): {pdf_ru}")
            print(f"PDF (English): {pdf_en}")
        except ImportError as e:
            print(f"\nWarning: {e}")


def _regenerate(args, output_dir: Path, checkpoint_dir: Path) -> None:
    checkpoint_file = checkpoint_dir / f"{args.book_id}_checkpoint.json"
    if not checkpoint_file.exists():
        print(f"Error: Checkpoint not found: {checkpoint_file}")
        sys.exit(1)

    with open(checkpoint_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    progress = BookProgress(**data)
    output_file = output_dir / f"{args.book_id}.md"

    logger = logging.getLogger(f"regenerate_{args.book_id}")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)

    class TempScanner:
        pass
    BookScanner._write_output(TempScanner(), progress, output_file, logger)
    print(f"\nRegenerated: {output_file}")

    if args.export_pdf:
        try:
            exporter = PDFExporter(output_dir)
            pdf_file = exporter.export_from_markdown(output_file)
            print(f"PDF: {pdf_file}")
        except ImportError as e:
            print(f"\nWarning: {e}")


def _resolve_keys(args, env_path: Path):
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    grok_api_key = os.environ.get("GROK_API_KEY")

    if args.model == "grok":
        if not grok_api_key:
            print("Error: GROK_API_KEY not set in .env file")
            print("Get your key at: https://console.x.ai/")
            sys.exit(1)
        print(f"Using model: Grok 4 Fast ({MODEL_NAME_GROK})")
        args.book_id = f"{args.book_id}_grok"
    else:
        if not api_key:
            api_key = prompt_for_api_key()
            save_api_key_to_env(env_path, api_key)
            print(f"\nКлюч сохранён в {env_path}")
            print()
        print(f"Using model: Gemini 3 Flash ({MODEL_NAME_GEMINI})")
    return api_key, grok_api_key


async def _scan_and_export(args, base_dir: Path, output_dir: Path,
                           api_key, grok_api_key) -> None:
    scanner = BookScanner(api_key, base_dir, provider=args.model, grok_api_key=grok_api_key)

    try:
        output_file = await scanner.scan_book(
            args.book_id,
            resume=not args.no_resume,
            detect_pages=args.detect_pages,
            reorder=args.reorder
        )
        print(f"\nSuccess! Output: {output_file}")

        translated_file = None
        if args.translate:
            translator = BookTranslator(api_key, output_dir)
            translated_file = await translator.translate_markdown(output_file)
            print(f"Translated: {translated_file}")

        if args.export_pdf:
            try:
                exporter = PDFExporter(output_dir)
                pdf_file = exporter.export_from_markdown(output_file)
                print(f"PDF: {pdf_file}")
                if translated_file:
                    pdf_en = exporter.export_from_markdown(translated_file)
                    print(f"PDF (English): {pdf_en}")
            except ImportError as e:
                print(f"\nWarning: {e}")
                print("Install reportlab for PDF export: pip install reportlab")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Progress saved to checkpoint.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


async def main():
    """Main entry point"""
    base_dir = Path(__file__).parent
    env_path = base_dir / ".env"

    env_vars = load_dotenv(env_path)
    for key, value in env_vars.items():
        if key not in os.environ:
            os.environ[key] = value

    args = _build_cli_parser().parse_args()

    if args.reorder:
        args.detect_pages = True

    if not args.book_id:
        args.book_id = f"book_{datetime.now().strftime('%Y%m%d')}"
        print(f"Using default book_id: {args.book_id}")

    output_dir = base_dir / "output"
    checkpoint_dir = base_dir / "checkpoints"

    if args.pdf_only:
        _pdf_only(args, output_dir)
        return
    if args.translate_only:
        await _translate_only(args, output_dir, base_dir)
        return
    if args.regenerate:
        _regenerate(args, output_dir, checkpoint_dir)
        return

    api_key, grok_api_key = _resolve_keys(args, env_path)
    await _scan_and_export(args, base_dir, output_dir, api_key, grok_api_key)


if __name__ == "__main__":
    asyncio.run(main())

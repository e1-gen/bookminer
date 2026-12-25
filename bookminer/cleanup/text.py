"""Очистка текста: артефакты OCR, петли повторов, доля кириллицы.

Перенесено из scanner.py без изменения логики.
"""

import json
import re
from typing import Optional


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
            unique_patterns = set(
                re.sub(r'^[-\*\d\.\s]+', '', line.strip()) for line in lines_in_match
            )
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



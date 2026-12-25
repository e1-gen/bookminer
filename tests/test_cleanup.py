"""Тесты очистки страниц, quality-flags и отчёта о выброшенном."""

import json
import logging

import pytest
from bookminer.cleanup import (
    CleanupPolicy,
    ContentCleaner,
    PageInput,
    QualityFlag,
    normalize_markdown,
)
from bookminer.models import BookProgress
from bookminer.pipeline import BookScanner

LONG_TEXT = (
    "Городская библиотека была основана в начале прошлого века и хранит "
    "тысячи книг по технике, естественным наукам и истории. В читальных залах "
    "ежедневно работают студенты, инженеры и исследователи из разных городов. "
)

TRUNCATED_TEXT = "\n".join([
    "и потом опять", "в этом месте", "на него снова", "для того чтобы",
    "при этом тоже", "из-за этого", "и снова тут", "в другом месте",
    "на тот случай", "для этого дня", "при этом уже", "из-за того",
])


def page(text, number=1):
    return PageInput(page_number=number, text=text)


def flags(text, policy=None):
    cleaner = ContentCleaner(policy)
    cleaned, flag, reasons, chars, lines, removed = cleaner.clean_page(text)
    return cleaned, flag, reasons


# --------------------------------------------------------------------------- грязные образцы

DIRTY_SAMPLES = [
    ("empty", "", QualityFlag.GARBAGE, "empty"),
    ("whitespace", "   \n\n\t ", QualityFlag.GARBAGE, "empty"),
    ("only_images", "![Illustration](scan.png)", QualityFlag.GARBAGE, "only_images"),
    ("caption_only", "Фото: рабочий у станка", QualityFlag.GARBAGE, "captions_only"),
    ("truncated", TRUNCATED_TEXT, QualityFlag.GARBAGE, "truncated"),
    ("short", "Короткая подпись.", QualityFlag.SHORT, "too_short"),
]


@pytest.mark.parametrize("name,text,expected_flag,reason", DIRTY_SAMPLES)
def test_dirty_samples_classified(name, text, expected_flag, reason):
    _, flag, reasons = flags(text)
    assert flag is expected_flag, (name, flag, reasons)
    assert any(reason in r for r in reasons), (name, reasons)


def test_name_list_is_garbage():
    text = "\n".join([
        "И. И. Иванов.", "П. П. Петров.", "С. С. Сидоров.", "А. А. Кузнецов.",
        "В. В. Смирнов.", "Н. Н. Волков.", "М. М. Соколов.", "Л. Л. Попов.",
        "К. К. Лебедев.", "Д. Д. Козлов.", "Е. Е. Новиков.", "О. О. Морозов.",
    ])
    _, flag, reasons = flags(text)
    assert flag is QualityFlag.GARBAGE
    assert "name_list" in reasons


def test_caption_removed_but_page_kept_as_partial():
    cleaned, flag, reasons = flags(f"Фото: рабочий у станка\n\n{LONG_TEXT}")
    assert flag is QualityFlag.PARTIAL
    assert "Фото:" not in cleaned
    assert LONG_TEXT.strip() in cleaned
    assert any("captions_removed" in r for r in reasons)


def test_ocr_artifacts_removed_and_flagged_partial():
    text = '```json\n{"page_num": 7, "confidence": "high"}\n```\n---\n' + LONG_TEXT
    cleaned, flag, reasons = flags(text)
    assert "page_num" not in cleaned
    assert flag is QualityFlag.PARTIAL
    assert "artifacts_removed" in reasons


def test_repetition_loops_and_sentences_collapsed():
    sentence = "Реконструкция цеха была завершена в срок."
    text = "\n".join([sentence] * 8) + "\n\n" + LONG_TEXT
    cleaned, flag, _ = flags(text)
    assert cleaned.count(sentence) <= 3
    assert flag is QualityFlag.PARTIAL


# --------------------------------------------------------------------------- нормализация markdown

def test_normalize_headings_and_spaces():
    assert normalize_markdown("##Глава") == "## Глава"
    assert normalize_markdown("###   Часть 2   ") == "### Часть 2"
    assert normalize_markdown("текст   с   лишними пробелами") == "текст с лишними пробелами"


def test_normalize_joins_hyphenated_and_soft_wrapped_lines():
    assert normalize_markdown("рево-\nлюция") == "революция"
    text = ("Очень длинная строка, которая не поместилась в ширину страницы и\n"
            "продолжается на следующей строке.")
    assert "\n" not in normalize_markdown(text)
    assert "и продолжается" in normalize_markdown(text)


def test_normalize_keeps_lists_and_code():
    text = "## Заголовок\n\n- пункт один\n- пункт два\n\n```\nкод   с   пробелами\n```"
    assert normalize_markdown(text) == text


def test_normalize_crlf_blank_lines_and_control_chars():
    text = "Строка\r\n\r\n\r\n\r\nвторая\u200b строка\x00"
    result = normalize_markdown(text)
    assert "\r" not in result
    assert "\n\n\n" not in result
    assert "\u200b" not in result and "\x00" not in result


# --------------------------------------------------------------------------- дедуп и политика

def test_duplicate_pages_dropped_and_reported():
    cleaner = ContentCleaner()
    result = cleaner.clean_pages([page(LONG_TEXT, 1), page("Другая страница. " + LONG_TEXT, 2),
                                  page(LONG_TEXT, 3)])
    assert result.counts()["kept"] == 2
    duplicate = [p for p in result.dropped if p.duplicate_of == 1]
    assert len(duplicate) == 1
    assert duplicate[0].page_number == 3
    assert "quality=garbage" not in result.text
    assert result.text.count("<!-- PAGE") == 2


def test_policy_can_keep_or_drop_short_pages():
    keep_short = ContentCleaner(CleanupPolicy(keep_flags={QualityFlag.SHORT}))
    result = keep_short.clean_pages([page("Короткая подпись.", 1)])
    assert result.counts()["kept"] == 1
    assert "quality=short" in result.text

    drop_short = ContentCleaner(CleanupPolicy(keep_flags={QualityFlag.CLEAN}))
    result = drop_short.clean_pages([page("Короткая подпись.", 1)])
    assert result.counts()["kept"] == 0
    dropped = result.dropped[0]
    assert dropped.chars > 0
    assert dropped.preview.startswith("Короткая подпись")
    assert "too_short" in dropped.reasons[0]


def test_policy_can_keep_garbage():
    cleaner = ContentCleaner(CleanupPolicy(keep_flags={QualityFlag.CLEAN, QualityFlag.GARBAGE}))
    result = cleaner.clean_pages([page(TRUNCATED_TEXT, 1)])
    assert result.counts()["kept"] == 1
    assert "quality=garbage" in result.text


def test_clean_markdown_detailed_preserves_failed_section():
    content = (
        "---\nbook_id: b\n---\n\n"
        "<!-- PAGE 0001 -->\n\n" + LONG_TEXT + "\n"
        "<!-- PAGE 0002 -->\n\nФото: подпись\n\n"
        "---\n\n<!-- FAILED PAGES (need re-processing) -->\n\n"
        "<!-- PAGE 0003 - 429 -->\n"
    )
    result = ContentCleaner().clean_markdown_detailed(content)
    assert result.counts()["pages"] == 2
    assert result.counts()["dropped"] == 1
    assert "FAILED PAGES" in result.text
    assert "quality=clean" in result.text
    assert "PAGE 0002" not in result.text


# --------------------------------------------------------------------------- датасет

def make_progress():
    return BookProgress(
        book_id="b",
        total_pages=6,
        processed_pages=5,
        last_page=6,
        start_time="2026-10-23T00:00:00",
        last_update="2026-10-23T00:00:00",
        total_tokens=10,
        results=[
            {"page_number": 1, "filename": "1.jpg", "status": "success", "text": LONG_TEXT,
             "detected_page_num": 11, "page_num_confidence": "high"},
            {"page_number": 2, "filename": "2.jpg", "status": "success",
             "text": "Короткая подпись.", "detected_page_num": None, "page_num_confidence": "none"},
            {"page_number": 3, "filename": "3.jpg", "status": "success", "text": "Фото: подпись",
             "detected_page_num": None, "page_num_confidence": "none"},
            {"page_number": 4, "filename": "4.jpg", "status": "success", "text": LONG_TEXT,
             "detected_page_num": None, "page_num_confidence": "none"},
            {"page_number": 5, "filename": "5.jpg", "status": "error", "error": "429 Rate limit"},
            {"page_number": 6, "filename": "6.jpg", "status": "success",
             "text": '```json\n{"page_num": 6, "confidence": "high"}\n```\n---\n' + LONG_TEXT,
             "detected_page_num": None, "page_num_confidence": "none"},
        ],
    )


def test_dataset_keeps_short_page_and_saves_flags(tmp_path):
    output = tmp_path / "output" / "b.md"
    output.parent.mkdir(parents=True)
    logger = logging.getLogger("cleanup-test")
    BookScanner._write_output(object.__new__(BookScanner), make_progress(), output, logger)

    md = output.read_text(encoding="utf-8")
    assert "<!-- PAGE 0001 (detected: 11, high) quality=clean -->" in md
    assert "quality=short" in md
    assert "Короткая подпись." in md
    assert "Фото: подпись" not in md
    assert "PAGE 0003" not in md
    assert "dropped_pages: 2" in md
    assert "duplicates_removed: 1" in md
    assert "FAILED PAGES" in md

    report = json.loads((tmp_path / "output" / "b_quality.json").read_text(encoding="utf-8"))
    assert report["book_id"] == "b"
    assert report["counts"]["pages"] == 5
    assert report["counts"]["kept"] == 3
    assert report["counts"]["dropped"] == 2
    assert report["counts"]["clean"] == 1
    assert report["counts"]["partial"] == 1
    assert report["counts"]["short"] == 1
    assert report["counts"]["garbage"] == 2

    by_page = {p["page_number"]: p for p in report["pages"]}
    assert by_page[1]["flag"] == "clean"
    assert by_page[2]["flag"] == "short" and by_page[2]["action"] == "keep"
    assert by_page[3]["flag"] == "garbage" and by_page[3]["action"] == "drop"
    assert by_page[3]["preview"].startswith("Фото: подпись")
    assert by_page[4]["duplicate_of"] == 1
    assert by_page[6]["flag"] == "partial" and by_page[6]["action"] == "keep"
    assert [p["page_number"] for p in report["dropped"]] == [3, 4]

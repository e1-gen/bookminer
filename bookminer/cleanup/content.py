"""ContentCleaner: очистка страниц и quality-flags.

Модуль пришёл на смену «молчаливому» удалению мусорных страниц в scanner.py:
каждая страница получает флаг (clean/partial/short/garbage), политика
`CleanupPolicy` решает keep/drop, а всё выброшенное попадает в `CleanupResult`
(JSON-отчёт + лог), так что непустая страница с текстом не теряется молча.

scanner.py остаётся замороженным legacy-референсом; актуальная реализация — здесь.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .dedup import content_fingerprint
from .flags import CleanupPolicy, PageQuality, QualityFlag
from .markdown import normalize_markdown
from .text import clean_text_artifacts

PAGE_PATTERN = re.compile(
    r"(<!--\s*PAGE\s+(\d+).*?-->\s*\n)(.*?)(?=<!--\s*PAGE|---\s*\n<!--\s*FAILED|$)",
    re.DOTALL,
)
FAILED_MARKER = "<!-- FAILED PAGES"


@dataclass
class PageInput:
    """Страница на вход очистки."""

    page_number: int
    text: str
    marker: Optional[str] = None
    detected_info: str = ""


@dataclass
class CleanupResult:
    """Результат очистки: готовый markdown + отчёт по каждой странице."""

    text: str = ""
    pages: list[PageQuality] = field(default_factory=list)
    outputs: list = field(default_factory=list)  # [(PageQuality, очищенный текст)]
    policy: CleanupPolicy = field(default_factory=CleanupPolicy)
    header: str = ""
    tail: str = ""

    @property
    def kept(self) -> list[PageQuality]:
        return [p for p in self.pages if p.kept]

    @property
    def dropped(self) -> list[PageQuality]:
        return [p for p in self.pages if not p.kept]

    @property
    def duplicates(self) -> list[PageQuality]:
        return [p for p in self.pages if p.duplicate_of is not None]

    def counts(self) -> dict:
        counts = {
            "pages": len(self.pages),
            "kept": len(self.kept),
            "dropped": len(self.dropped),
            "duplicates": len(self.duplicates),
        }
        for flag in QualityFlag:
            counts[flag.value] = sum(1 for p in self.pages if p.flag is flag)
        return counts

    def to_dict(self, book_id: Optional[str] = None) -> dict:
        return {
            "book_id": book_id,
            "policy": self.policy.to_dict(),
            "counts": self.counts(),
            "pages": [p.to_dict() for p in self.pages],
            "dropped": [p.to_dict() for p in self.dropped],
        }

    def save_report(self, path: Path, book_id: Optional[str] = None) -> Path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(book_id), f, ensure_ascii=False, indent=2)
            f.write("\n")
        return Path(path)

    def format_report(self, book_id: Optional[str] = None) -> str:
        counts = self.counts()
        title = f"CLEANUP REPORT: {book_id}" if book_id else "CLEANUP REPORT"
        lines = [
            title,
            (f"  pages={counts['pages']} kept={counts['kept']} dropped={counts['dropped']} "
             f"clean={counts['clean']} partial={counts['partial']} "
             f"short={counts['short']} garbage={counts['garbage']}"),
        ]
        for page in self.dropped:
            reasons = ", ".join(page.reasons) or "no reason"
            lines.append(f"  DROPPED PAGE {page.page_number:04d} [{page.flag.value}] {reasons}")
        return "\n".join(lines)


class ContentCleaner:
    """Очистка страниц, классификация мусора и дедупликация."""

    CAPTION_PATTERNS = [
        r"^Still from",
        r"^Photo:",
        r"^Portrait of",
        r"^Фото:",
        r"^Кадр из",
        r"^\!\[Illustration",
        r"^Hero of Socialist Labor$",
        r"^Герой Социалистического Труда$",
        r"^BEST\s*$",
        r"^APPARATUS OPERATORS",
        r"^MERITED$",
        r"^RATIONALIZERS$",
        r"^Laureate",
        r"^delegate to the",
    ]

    def __init__(self, policy: Optional[CleanupPolicy] = None):
        self.policy = policy or CleanupPolicy()

    # ------------------------------------------------------------------ helpers

    def _strip_caption_lines(self, text: str) -> tuple[str, int]:
        kept = []
        removed = 0
        for line in text.split("\n"):
            stripped = line.strip()
            if (stripped and not stripped.startswith("![")
                    and any(re.match(p, stripped, re.IGNORECASE) for p in self.CAPTION_PATTERNS)):
                removed += 1
                continue
            kept.append(line)
        return "\n".join(kept), removed

    def _analyse(self, text: str, removed_lines: int, artifacts_removed: bool,
                 structural_text: Optional[str] = None) -> tuple[QualityFlag, list[str], int, int]:
        if not text or not text.strip():
            if removed_lines:
                return QualityFlag.GARBAGE, [f"captions_only: {removed_lines} line(s)"], 0, 0
            return QualityFlag.GARBAGE, ["empty"], 0, 0

        lines = [line.strip() for line in text.split("\n") if line.strip()]
        content_lines = [line for line in lines if not line.startswith("![")]

        if not content_lines:
            return QualityFlag.GARBAGE, ["only_images"], 0, len(lines)

        full_text = " ".join(content_lines)
        chars = len(full_text)

        if chars < self.policy.min_chars:
            return QualityFlag.SHORT, [f"too_short: {chars} chars"], chars, len(lines)

        # Структурные проверки делаем по исходной разбивке на строки:
        # remove_repetition_loops умеет склеивать строки в абзац.
        structural_source = structural_text if structural_text is not None else text
        source_lines = [line.strip() for line in structural_source.split("\n") if line.strip()]
        source_content = [line for line in source_lines if not line.startswith("![")]

        truncated = 0
        for line in source_content:
            if re.search(r"[a-zа-я]{2}$", line) and len(line) < 50:
                truncated += 1
            elif re.match(r"^[a-zа-я]", line) and len(line) < 30:
                truncated += 1

        truncation_ratio = truncated / max(len(source_content), 1)
        if truncation_ratio > 0.4 and len(source_content) > 5:
            return QualityFlag.GARBAGE, [f"truncated: {truncation_ratio:.0%} of lines"], chars, len(lines)

        short_lines = [line for line in source_content if len(line) < 40]
        if len(short_lines) > len(source_content) * 0.7 and len(source_content) > 5:
            name_pattern = r"^[A-ZА-Я]\.\s*[A-ZА-Я]?\.*\s*[A-ZА-Яa-zа-я]+"
            name_count = sum(1 for line in short_lines if re.match(name_pattern, line))
            if name_count > len(short_lines) * 0.3:
                return QualityFlag.GARBAGE, ["name_list"], chars, len(lines)

        reasons = []
        if removed_lines:
            reasons.append(f"captions_removed: {removed_lines}")
        if artifacts_removed:
            reasons.append("artifacts_removed")
        if reasons:
            return QualityFlag.PARTIAL, reasons, chars, len(lines)

        return QualityFlag.CLEAN, [], chars, len(lines)

    def clean_page(self, text: str) -> tuple[str, QualityFlag, list[str], int, int, int]:
        """Очистить одну страницу; вернуть (текст, флаг, причины, chars, lines, removed)."""
        original = text or ""
        cleaned = original
        removed_lines = 0

        if self.policy.remove_captions:
            cleaned, removed_lines = self._strip_caption_lines(cleaned)

        structural_text = cleaned
        artifacts_removed = False
        if self.policy.remove_artifacts:
            stripped = clean_text_artifacts(cleaned)
            artifacts_removed = stripped.strip() != cleaned.strip()
            cleaned = stripped

        if self.policy.normalize:
            cleaned = normalize_markdown(cleaned)

        cleaned = cleaned.strip()
        flag, reasons, chars, line_count = self._analyse(
            cleaned, removed_lines, artifacts_removed, structural_text=structural_text)
        return cleaned, flag, reasons, chars, line_count, removed_lines

    # ------------------------------------------------------------------ markdown

    @staticmethod
    def _default_marker(page_number: int, detected_info: str = "") -> str:
        return f"<!-- PAGE {page_number:04d}{detected_info} -->"

    @staticmethod
    def _with_quality(marker: str, flag: QualityFlag) -> str:
        marker = marker.rstrip("\n")
        marker = re.sub(r"\s*quality=\w+", "", marker)
        if marker.endswith("-->"):
            marker = marker[:-3].rstrip() + f" quality={flag.value} -->"
        return marker

    def _format_page(self, marker: str, text: str, flag: QualityFlag) -> str:
        return f"\n{self._with_quality(marker, flag)}\n\n{text}\n"

    def clean_pages(self, pages: list[PageInput]) -> CleanupResult:
        """Очистить набор страниц, применив политику и дедупликацию."""
        result = CleanupResult(policy=self.policy)
        seen: dict[str, int] = {}

        for page in pages:
            cleaned, flag, reasons, chars, line_count, removed_lines = self.clean_page(page.text)
            duplicate_of = None

            if self.policy.dedupe and cleaned and flag is not QualityFlag.GARBAGE:
                fingerprint = content_fingerprint(cleaned)
                if fingerprint in seen:
                    duplicate_of = seen[fingerprint]
                    flag = QualityFlag.GARBAGE
                    reasons = [f"duplicate_of: {duplicate_of}"] + reasons
                else:
                    seen[fingerprint] = page.page_number

            action = "keep" if self.policy.keeps(flag) else "drop"
            quality = PageQuality(
                page_number=page.page_number,
                flag=flag,
                reasons=reasons,
                chars=chars,
                lines=line_count,
                action=action,
                duplicate_of=duplicate_of,
                removed_lines=removed_lines,
                preview=" ".join((cleaned or page.text).split())[:120] if action == "drop" else "",
            )
            result.pages.append(quality)

            if quality.kept:
                output_text = cleaned or (page.text or "").strip()
                if output_text:
                    result.outputs.append((quality, output_text))
                    marker = page.marker or self._default_marker(page.page_number, page.detected_info)
                    result.text += self._format_page(marker, output_text, flag)

        return result

    def clean_markdown_detailed(self, content: str) -> CleanupResult:
        """Очистить markdown с маркерами `<!-- PAGE n -->` и вернуть отчёт."""
        header = ""
        body = content
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                header = f"---{parts[1]}---\n"
                body = parts[2]

        tail = ""
        failed_pos = body.find(FAILED_MARKER)
        if failed_pos != -1:
            sep_pos = body.rfind("---", 0, failed_pos)
            if sep_pos != -1 and not body[sep_pos:failed_pos].strip(" -\n"):
                tail = body[sep_pos:]
                body = body[:sep_pos]
            else:
                tail = body[failed_pos:]
                body = body[:failed_pos]

        pages = [
            PageInput(page_number=int(num), text=page_text, marker=marker)
            for marker, num, page_text in PAGE_PATTERN.findall(body)
        ]

        if not pages:
            result = CleanupResult(text=content, policy=self.policy)
            return result

        result = self.clean_pages(pages)
        result.header = header
        result.tail = tail
        result.text = header + result.text
        if tail:
            result.text = result.text.rstrip() + "\n\n" + tail.lstrip()
        return result

    # ------------------------------------------------------------------ legacy API

    @classmethod
    def is_garbage_page(cls, text: str, policy: Optional[CleanupPolicy] = None) -> tuple[bool, str]:
        """Совместимый с scanner.py ответ: (это мусор, причина)."""
        _, flag, reasons, _, _, _ = cls(policy).clean_page(text)
        reason = "; ".join(reasons) or "ok"
        return flag is QualityFlag.GARBAGE, reason

    @classmethod
    def clean_markdown(cls, content: str, policy: Optional[CleanupPolicy] = None) -> str:
        """Совместимый с scanner.py API: вернуть только очищенный markdown."""
        return cls(policy).clean_markdown_detailed(content).text

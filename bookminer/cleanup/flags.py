"""Quality-flags страниц и политика keep/drop.

Флаг ставится каждой странице после очистки:
  clean   — текст без найденных проблем;
  partial — страница сохранена, но часть строк/артефактов удалена;
  short   — непустая страница короче min_chars;
  garbage — пустая, только картинки, подпись, обрывки или список имён.

Политика `CleanupPolicy` решает, какие флаги остаются в датасете; выброшенные
страницы попадают в отчёт (`CleanupResult`), а не исчезают молча.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional, Union


class QualityFlag(str, Enum):
    """Флаг качества страницы."""

    CLEAN = "clean"
    PARTIAL = "partial"
    SHORT = "short"
    GARBAGE = "garbage"

    @classmethod
    def parse(cls, value: Union[str, "QualityFlag"]) -> "QualityFlag":
        if isinstance(value, QualityFlag):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            allowed = ", ".join(f.value for f in cls)
            raise ValueError(f"unknown quality flag {value!r}; expected one of: {allowed}")

    @classmethod
    def parse_many(cls, values: Union[str, Iterable[str]]) -> set["QualityFlag"]:
        if isinstance(values, str):
            values = values.split(",")
        return {cls.parse(v) for v in values if str(v).strip()}


DEFAULT_KEEP_FLAGS = frozenset({QualityFlag.CLEAN, QualityFlag.PARTIAL, QualityFlag.SHORT})


@dataclass
class CleanupPolicy:
    """Настраиваемая политика очистки и отбора страниц."""

    min_chars: int = 150
    keep_flags: frozenset = field(default_factory=lambda: DEFAULT_KEEP_FLAGS)
    dedupe: bool = True
    normalize: bool = True
    remove_captions: bool = True
    remove_artifacts: bool = True

    def __post_init__(self):
        self.keep_flags = frozenset(QualityFlag.parse(f) for f in self.keep_flags)
        if self.min_chars < 0:
            raise ValueError("min_chars must be >= 0")

    def keeps(self, flag: QualityFlag) -> bool:
        return flag in self.keep_flags

    def keep_names(self) -> list[str]:
        return [f.value for f in QualityFlag if f in self.keep_flags]

    def to_dict(self) -> dict:
        return {
            "min_chars": self.min_chars,
            "keep_flags": self.keep_names(),
            "dedupe": self.dedupe,
            "normalize": self.normalize,
            "remove_captions": self.remove_captions,
            "remove_artifacts": self.remove_artifacts,
        }


@dataclass
class PageQuality:
    """Результат проверки одной страницы."""

    page_number: int
    flag: QualityFlag
    reasons: list[str] = field(default_factory=list)
    chars: int = 0
    lines: int = 0
    action: str = "keep"  # keep | drop
    duplicate_of: Optional[int] = None
    removed_lines: int = 0
    preview: str = ""

    @property
    def kept(self) -> bool:
        return self.action == "keep"

    def to_dict(self) -> dict:
        data = {
            "page_number": self.page_number,
            "flag": self.flag.value,
            "action": self.action,
            "reasons": list(self.reasons),
            "chars": self.chars,
            "lines": self.lines,
            "removed_lines": self.removed_lines,
            "duplicate_of": self.duplicate_of,
        }
        if self.action == "drop" and self.preview:
            data["preview"] = self.preview
        return data

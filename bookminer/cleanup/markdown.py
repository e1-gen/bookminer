"""Нормализация markdown после OCR.

Чинит типичные артефакты распознавания:
- CRLF, zero-width/управляющие символы;
- пробелы в конце строк и кратные пробелы внутри строк;
- склеенные заголовки (`##Глава` → `## Глава`);
- переносы слов (`рево-\nлюция` → `революция`);
- жёсткие переносы длинных строк внутри абзаца;
- лишние пустые строки.

Не трогает содержимое code-fence блоков, списки, таблицы и цитаты.
"""

import re

_ZERO_WIDTH = "\u200b\u200c\u200d\ufeff"
_CONTROL = "".join(chr(c) for c in range(0x20) if c not in (0x09, 0x0a)) + "\x7f"
_HEADING_RE = re.compile(r"^(\s*#{1,6})\s*(.*)$")
_STRUCTURAL_RE = re.compile(
    r"^\s*(?:"
    r"#{1,6}\s|[-*+]\s|\d+[.)]\s|>\s?|\||```|~~~|<!--|!\[|---+\s*$|"
    r"\s{4,}\S"
    r")"
)


def _is_structural(line: str) -> bool:
    return bool(_STRUCTURAL_RE.match(line))


def _normalize_heading(line: str) -> str:
    match = _HEADING_RE.match(line)
    if not match:
        return line
    prefix, title = match.group(1), match.group(2).strip()
    # Strip optional closing hashes only when separated by whitespace; keep C# etc.
    title = re.sub(r"\s+#+\s*$", "", title).strip()
    if not title:
        return line
    return f"{prefix} {title}"


def _collapse_spaces(line: str) -> str:
    if line.startswith((" ", "\t")):
        # Сохраняем отступы списков/кода, но убираем хвостовые пробелы.
        return line.rstrip()
    return re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", line).rstrip()


def _starts_lower(line: str) -> bool:
    stripped = line.lstrip()
    return bool(stripped) and stripped[0].isalpha() and stripped[0].islower()


def _is_dehyphenation(prev: str, nxt: str) -> bool:
    if not prev.endswith("-") or len(prev) < 2:
        return False
    if not (prev[-2].isalpha() and _starts_lower(nxt) and nxt.lstrip()[0].isalpha()):
        return False
    # Не склеиваем пунктуационные тире и markdown-разделители.
    return not prev.rstrip("- ").endswith(("-", "—", "–"))


def _is_soft_wrap(prev: str, nxt: str) -> bool:
    if len(prev) < 40 or _is_structural(nxt) or not _starts_lower(nxt):
        return False
    last = prev[-1]
    return last.isalpha() or last in ",;:"


def normalize_markdown(text: str) -> str:
    """Вернуть нормализованный markdown, сохранив структуру документа."""
    if not text:
        return text

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for ch in _ZERO_WIDTH + _CONTROL:
        text = text.replace(ch, "")

    out: list[str] = []
    in_code = False

    for raw_line in text.split("\n"):
        line = raw_line.rstrip()
        if line.strip().startswith(("```", "~~~")):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue

        line = _normalize_heading(line.strip() if line.lstrip().startswith("#") else line)
        line = _collapse_spaces(line)

        if not line.strip():
            out.append("")
            continue

        prev = out[-1] if out else ""
        if prev.strip() and not _is_structural(prev) and not _is_structural(line):
            if _is_dehyphenation(prev, line):
                out[-1] = prev[:-1] + line.lstrip()
                continue
            if _is_soft_wrap(prev, line):
                out[-1] = prev + " " + line.lstrip()
                continue
        out.append(line)

    result = "\n".join(out).strip("\n")
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result

"""Общие исключения слоя источников."""


class SourceError(Exception):
    """Входной файл не удалось разобрать как поддерживаемый источник."""


class UnsupportedFormatError(SourceError):
    """Расширение файла не поддерживается."""

"""JSON Schema датасета и минимальный валидатор без внешних зависимостей.

Полная схема лежит в `dataset.schema.json` и копируется в папку датасета.
Тесты дополнительно проверяют записи через `jsonschema`, а экспортёр — этим
встроенным валидатором, чтобы не тянуть лишнюю runtime-зависимость.
"""

import json
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("dataset.schema.json")


def _load_schema() -> dict:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


DATASET_SCHEMA = _load_schema()


def schema_text() -> str:
    """Текст схемы для копирования в датасет."""
    return SCHEMA_PATH.read_text(encoding="utf-8")


def _is_type(value, type_name: str) -> bool:
    if type_name == "null":
        return value is None
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "boolean":
        return isinstance(value, bool)
    return True


def _validate(value, schema: dict, path: str, errors: list[str]) -> None:
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_is_type(value, t) for t in types):
            errors.append(f"{path}: expected {'/'.join(types)}, got {type(value).__name__}")
            return

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")

    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        errors.append(f"{path}: shorter than {schema['minLength']} characters")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if minimum is not None and value < minimum:
            errors.append(f"{path}: {value} is less than {minimum}")

    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field {key!r}")

        properties = schema.get("properties", {})
        for key, child in value.items():
            if key in properties:
                _validate(child, properties[key], f"{path}.{key}", errors)
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected field {key!r}")

    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{index}]", errors)


def validate_record(record: dict) -> list[str]:
    """Вернуть список ошибок записи dataset.jsonl (пустой = валидна)."""
    errors: list[str] = []
    _validate(record, DATASET_SCHEMA, "$", errors)
    return errors


__all__ = ["DATASET_SCHEMA", "SCHEMA_PATH", "schema_text", "validate_record"]

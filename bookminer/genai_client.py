"""Lazy google-genai client construction shared by OCR and translation."""

from typing import Optional


def create_genai_client(api_key: str, *, timeout_seconds: Optional[float] = None):
    """Create a google-genai Client, optionally with an HTTP timeout."""
    try:
        from google import genai
    except ImportError as error:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "google-genai is required: pip install google-genai"
        ) from error
    options = {}
    if timeout_seconds is not None:
        from google.genai import types
        options["http_options"] = types.HttpOptions(timeout=int(timeout_seconds * 1000))
    return genai.Client(api_key=api_key, **options)

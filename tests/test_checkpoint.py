"""Checkpoint save/load and scan resume."""

import asyncio

from bookminer.checkpoint import CheckpointManager
from bookminer.engines.base import EngineError
from bookminer.engines.mock import MockEngine
from bookminer.models import BookProgress, PageResult
from bookminer.pipeline import BookScanner
from PIL import Image


def make_progress(**overrides) -> BookProgress:
    values = dict(
        book_id="b", total_pages=2, processed_pages=0, last_page=0,
        start_time="t0", last_update="t0", total_tokens=0, results=[],
    )
    values.update(overrides)
    return BookProgress(**values)


def test_save_load_roundtrip(tmp_path):
    manager = CheckpointManager(tmp_path, "b")
    manager.save(make_progress())

    loaded = CheckpointManager(tmp_path, "b").load()

    assert loaded.book_id == "b"
    assert loaded.results == []
    assert loaded.last_update != "t0"


def test_add_result_updates_counters_and_persists(tmp_path):
    manager = CheckpointManager(tmp_path, "b")
    progress = make_progress()
    manager.add_result(progress, PageResult(
        page_number=1, filename="p1.jpg", status="success", text="ok", tokens_used=42,
    ))
    manager.add_result(progress, PageResult(
        page_number=2, filename="p2.jpg", status="error", error="boom",
    ))

    loaded = manager.load()

    assert (progress.processed_pages, progress.last_page, progress.total_tokens) == (1, 2, 42)
    assert [r["status"] for r in loaded.results] == ["success", "error"]
    assert loaded.total_tokens == 42


def test_resume_retries_only_failed_pages(tmp_path, monkeypatch):
    (tmp_path / "input").mkdir()
    for index in range(1, 4):
        Image.new("RGB", (200, 300), "white").save(tmp_path / "input" / f"p{index}.jpg")

    calls: list[int] = []
    failing = {2}
    original = MockEngine._call

    async def fake_call(self, image_path, prompt, page_num):
        calls.append(page_num)
        if page_num in failing:
            raise EngineError("mock failure", retryable=False)
        return await original(self, image_path, prompt, page_num)

    monkeypatch.setattr(MockEngine, "_call", fake_call)
    scanner = BookScanner(api_key=None, base_dir=tmp_path, provider="mock")

    asyncio.run(scanner.scan_book("b"))
    first_checkpoint = CheckpointManager(tmp_path / "checkpoints", "b").load()

    failing.clear()
    calls.clear()
    asyncio.run(scanner.scan_book("b"))
    final_checkpoint = CheckpointManager(tmp_path / "checkpoints", "b").load()

    assert [r["status"] for r in first_checkpoint.results] == ["success", "error", "success"]
    assert calls == [2], "resume must only re-process pages without a successful result"
    latest = {r["page_number"]: r for r in final_checkpoint.results}
    assert [latest[page]["status"] for page in (1, 2, 3)] == ["success"] * 3
    assert final_checkpoint.processed_pages == 3
    assert latest[1]["text"] == first_checkpoint.results[0]["text"]
    output = (tmp_path / "output" / "b.md").read_text(encoding="utf-8")
    assert output.count("<!-- PAGE 000") == 3

"""Checkpoint/resume: JSON после каждой страницы.

Перенесено из scanner.py без изменения логики.
"""

import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from .models import BookProgress, PageResult


class CheckpointManager:
    """Manages saving and loading processing progress"""

    def __init__(self, checkpoint_dir: Path, book_id: str):
        self.checkpoint_file = checkpoint_dir / f"{book_id}_checkpoint.json"
        self.book_id = book_id

    def load(self) -> Optional[BookProgress]:
        """Load existing checkpoint if available"""
        if not self.checkpoint_file.exists():
            return None

        try:
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return BookProgress(**data)
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            return None

    def save(self, progress: BookProgress):
        """Save current progress to checkpoint file atomically."""
        progress.last_update = datetime.now().isoformat()
        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = self.checkpoint_file.with_name(self.checkpoint_file.name + ".tmp")
        with open(tmp_file, 'w', encoding='utf-8') as f:
            json.dump(asdict(progress), f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, self.checkpoint_file)

    def add_result(self, progress: BookProgress, result: PageResult):
        """Add a page result and save checkpoint"""
        progress.results.append(asdict(result))
        progress.processed_pages = len([r for r in progress.results if r['status'] == 'success'])
        progress.last_page = result.page_number
        progress.total_tokens += result.tokens_used
        self.save(progress)


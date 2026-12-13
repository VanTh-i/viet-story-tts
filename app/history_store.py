"""JSON persistence for saved stories, reading positions, and custom voice profiles."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.config import HISTORY_FILE, SETTINGS_FILE, ensure_data_dirs


@dataclass
class StoryRecord:
    """Saved story entry with reading progress."""

    id: str
    title: str
    content: str
    last_chunk_index: int = 0
    total_chunks: int = 0
    engine: str = "edge"
    voice: str = ""
    updated_at: float = field(default_factory=time.time)


class HistoryStore:
    """Thread-safe JSON store for stories and user preferences."""

    def __init__(
        self,
        history_path: Path = HISTORY_FILE,
        settings_path: Path = SETTINGS_FILE,
    ) -> None:
        ensure_data_dirs()
        self._history_path = history_path
        self._settings_path = settings_path
        self._lock = threading.Lock()

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return default

    def _write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def list_stories(self) -> list[dict[str, Any]]:
        with self._lock:
            items = self._read_json(self._history_path, [])
            items.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
            return items

    def get_story(self, story_id: str) -> dict[str, Any] | None:
        with self._lock:
            items = self._read_json(self._history_path, [])
            for item in items:
                if item.get("id") == story_id:
                    return item
            return None

    def save_story(
        self,
        title: str,
        content: str,
        story_id: str | None = None,
        last_chunk_index: int = 0,
        total_chunks: int = 0,
        engine: str = "edge",
        voice: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            items: list[dict[str, Any]] = self._read_json(self._history_path, [])
            now = time.time()
            target_id = story_id or uuid.uuid4().hex[:12]
            clean_title = title.strip() or (content.strip().splitlines()[0][:50] if content.strip() else "Truyện mới")

            record = asdict(
                StoryRecord(
                    id=target_id,
                    title=clean_title,
                    content=content,
                    last_chunk_index=last_chunk_index,
                    total_chunks=total_chunks,
                    engine=engine,
                    voice=voice,
                    updated_at=now,
                )
            )

            updated = False
            for idx, item in enumerate(items):
                if item.get("id") == target_id:
                    items[idx] = record
                    updated = True
                    break
            if not updated:
                items.insert(0, record)

            self._write_json(self._history_path, items[:100])
            return record

    def update_progress(self, story_id: str, last_chunk_index: int, total_chunks: int | None = None) -> bool:
        with self._lock:
            items: list[dict[str, Any]] = self._read_json(self._history_path, [])
            for item in items:
                if item.get("id") == story_id:
                    item["last_chunk_index"] = last_chunk_index
                    if total_chunks is not None:
                        item["total_chunks"] = total_chunks
                    item["updated_at"] = time.time()
                    self._write_json(self._history_path, items)
                    return True
            return False

    def delete_story(self, story_id: str) -> bool:
        with self._lock:
            items: list[dict[str, Any]] = self._read_json(self._history_path, [])
            new_items = [item for item in items if item.get("id") != story_id]
            if len(new_items) == len(items):
                return False
            self._write_json(self._history_path, new_items)
            return True

    def get_settings(self) -> dict[str, Any]:
        with self._lock:
            return self._read_json(
                self._settings_path,
                {
                    "engine": "edge",
                    "voice": "vi-VN-HoaiMyNeural",
                    "speed": 1.0,
                    "pitch": 0,
                    "expand_numbers": True,
                    "max_chunk_chars": 220,
                    "pause_between_sentences": 0.25,
                },
            )

    def save_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self._read_json(self._settings_path, {})
            current.update(settings)
            self._write_json(self._settings_path, current)
            return current

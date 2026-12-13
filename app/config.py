"""Application configuration and directory paths."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("VIET_TTS_DATA_DIR", BASE_DIR / "data"))
MODELS_DIR = DATA_DIR / "models"
PIPER_MODELS_DIR = MODELS_DIR / "piper"
VOICES_DIR = DATA_DIR / "voices"
EXPORTS_DIR = DATA_DIR / "exports"
HISTORY_FILE = DATA_DIR / "history.json"
SETTINGS_FILE = DATA_DIR / "settings.json"

DEFAULT_HOST = os.environ.get("VIET_TTS_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("VIET_TTS_PORT", "8765"))

DEFAULT_PIPER_MODEL_ID = "vi_VN-vais1000-medium"
DEFAULT_PIPER_REPO = "rhasspy/piper-voices"
DEFAULT_PIPER_SUBPATH = "vi/vi_VN/vais1000/medium"

DEFAULT_EDGE_VOICE = "vi-VN-HoaiMyNeural"
DEFAULT_MAX_CHUNK_CHARS = 220


def ensure_data_dirs() -> None:
    """Create required runtime directories if they do not exist."""
    for path in (DATA_DIR, MODELS_DIR, PIPER_MODELS_DIR, VOICES_DIR, EXPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)

"""Registry of all available Vietnamese TTS engines."""

from __future__ import annotations

from app.engines.base import TTSEngine
from app.engines.edge_engine import EdgeTTSEngine
from app.engines.piper_engine import PiperTTSEngine
from app.engines.vieneu_engine import VieNeuTTSEngine


class EngineRegistry:
    """Holds singleton instances of online and offline TTS engines."""

    def __init__(self) -> None:
        self._engines: dict[str, TTSEngine] = {
            "edge": EdgeTTSEngine(),
            "piper": PiperTTSEngine(),
            "vieneu": VieNeuTTSEngine(),
        }

    def get(self, engine_id: str) -> TTSEngine:
        if engine_id not in self._engines:
            raise KeyError(f"Engine không hợp lệ: {engine_id}")
        return self._engines[engine_id]

    def all(self) -> list[TTSEngine]:
        return list(self._engines.values())

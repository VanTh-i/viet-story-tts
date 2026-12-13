"""API integration tests for FastAPI endpoints."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.engines.base import EngineStatus, SynthesisResult, TTSEngine, VoiceInfo
from app.history_store import HistoryStore
from app.server import create_app


class DummyEngine(TTSEngine):
    def __init__(self, engine_id: str, mode: str) -> None:
        self.engine_id = engine_id
        self.display_name = f"Dummy {engine_id}"
        self.mode = mode

    def status(self) -> EngineStatus:
        return EngineStatus(
            id=self.engine_id,
            name=self.display_name,
            mode=self.mode,
            available=True,
            loaded=True,
            device="TestDevice",
            description="Dummy",
        )

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="v_default", name="Default", engine=self.engine_id)]

    def synthesize(
        self,
        text: str,
        voice: str = "",
        speed: float = 1.0,
        pitch: int = 0,
        ref_audio: str | None = None,
    ) -> SynthesisResult:
        return SynthesisResult(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000)


class DummyRegistry:
    def __init__(self) -> None:
        self._items = {
            "edge": DummyEngine("edge", "online"),
            "piper": DummyEngine("piper", "offline"),
            "vieneu": DummyEngine("vieneu", "offline"),
        }

    def get(self, engine_id: str) -> TTSEngine:
        return self._items[engine_id]

    def all(self) -> list[TTSEngine]:
        return list(self._items.values())


def test_status_chunks_synthesize_and_history(tmp_path: Path):
    store = HistoryStore(
        history_path=tmp_path / "history.json",
        settings_path=tmp_path / "settings.json",
    )
    app = create_app(registry=DummyRegistry(), history=store)  # type: ignore[arg-type]

    with TestClient(app) as client:
        status_res = client.get("/api/status")
        assert status_res.status_code == 200
        data = status_res.json()
        assert len(data["engines"]) == 3

        chunks_res = client.post("/api/chunks", json={"text": "Xin chào. Hôm nay là ngày 13/12/2026."})
        assert chunks_res.status_code == 200
        assert len(chunks_res.json()["chunks"]) == 2

        synth_res = client.post(
            "/api/synthesize",
            json={"text": "Xin chào", "engine": "edge", "voice": "v_default"},
        )
        assert synth_res.status_code == 200
        assert synth_res.headers["content-type"].startswith("audio/wav")
        with wave.open(io.BytesIO(synth_res.content), "rb") as wf:
            assert wf.getframerate() == 24000

        saved = client.post(
            "/api/history",
            json={"title": "Truyện Test", "content": "Ngày xửa ngày xưa.", "total_chunks": 1},
        )
        assert saved.status_code == 200
        sid = saved.json()["id"]

        listed = client.get("/api/history").json()
        assert len(listed) == 1
        assert listed[0]["id"] == sid

        deleted = client.delete(f"/api/history/{sid}").json()
        assert deleted["deleted"] is True

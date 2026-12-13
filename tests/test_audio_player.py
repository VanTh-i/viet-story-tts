"""Unit tests for the lookahead StoryAudioPlayer and WAV exporter."""

from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np

from app.audio_player import PlaybackConfig, StoryAudioPlayer, export_chunks_to_wav
from app.engines.base import EngineStatus, SynthesisResult, TTSEngine, VoiceInfo
from app.text_processor import split_into_chunks


class FakeTTSEngine(TTSEngine):
    engine_id = "fake"
    display_name = "Fake TTS"
    mode = "offline"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def status(self) -> EngineStatus:
        return EngineStatus(
            id=self.engine_id,
            name=self.display_name,
            mode=self.mode,
            available=True,
            loaded=True,
            device="CPU",
            description="Fake engine for tests",
        )

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="v1", name="Voice 1", engine="fake")]

    def synthesize(
        self,
        text: str,
        voice: str = "",
        speed: float = 1.0,
        pitch: int = 0,
        ref_audio: str | None = None,
    ) -> SynthesisResult:
        self.calls.append(text)
        samples = np.full(1600, 0.1, dtype=np.float32)  # 0.1s at 16kHz
        return SynthesisResult(samples=samples, sample_rate=16000)


class RecordingSink:
    def __init__(self) -> None:
        self.played_lengths: list[int] = []

    def play_chunk(self, samples, sample_rate, should_stop, wait_if_paused) -> bool:
        if should_stop() or not wait_if_paused():
            return False
        time.sleep(0.02)
        if should_stop() or not wait_if_paused():
            return False
        self.played_lengths.append(len(samples))
        return True


def test_player_plays_all_chunks_and_reports_progress():
    engine = FakeTTSEngine()
    sink = RecordingSink()
    progress_events: list[tuple[str, int, int]] = []

    player = StoryAudioPlayer(
        get_engine=lambda _: engine,
        sink=sink,
        on_progress=lambda sid, idx, total: progress_events.append((sid, idx, total)),
        lookahead=2,
    )
    chunks = split_into_chunks("Câu một. Câu hai. Câu ba.")
    player.start(
        chunks,
        PlaybackConfig(engine_id="fake", voice="v1", pause_between_sentences=0.0, story_id="s1"),
    )

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        snap = player.snapshot()
        if snap["state"] == "completed":
            break
        time.sleep(0.02)

    assert player.snapshot()["state"] == "completed"
    assert len(sink.played_lengths) == 3
    assert len(engine.calls) == 3
    assert progress_events[-1] == ("s1", 2, 3)


def test_player_pause_resume_and_stop():
    engine = FakeTTSEngine()

    class SlowSink:
        def play_chunk(self, samples, sample_rate, should_stop, wait_if_paused) -> bool:
            for _ in range(10):
                if should_stop() or not wait_if_paused():
                    return False
                time.sleep(0.01)
            return True

    player = StoryAudioPlayer(get_engine=lambda _: engine, sink=SlowSink())
    chunks = split_into_chunks("Một. Hai. Ba. Bốn.")
    player.start(chunks, PlaybackConfig(engine_id="fake", pause_between_sentences=0.0))

    time.sleep(0.03)
    assert player.pause()["state"] == "paused"
    assert player.resume()["state"] == "playing"
    assert player.stop()["state"] == "idle"


def test_export_chunks_to_wav(tmp_path: Path):
    engine = FakeTTSEngine()
    chunks = split_into_chunks("Xin chào. Tạm biệt.")
    out = export_chunks_to_wav(
        chunks,
        engine,
        tmp_path / "book.wav",
        pause_between_sentences=0.1,
    )
    assert out.exists()
    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        # 2 * 1600 + 1600 (0.1s silence) = 4800 frames
        assert wf.getnframes() == 4800

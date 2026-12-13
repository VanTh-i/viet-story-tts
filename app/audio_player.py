"""Lookahead streaming audio player and audiobook exporter for Vietnamese story reading."""

from __future__ import annotations

import io
import threading
import time
import wave
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.engines.base import SynthesisResult, TTSEngine, apply_speed_resample
from app.text_processor import StoryChunk


@dataclass
class PlaybackConfig:
    """Configuration for a story playback session."""

    engine_id: str
    voice: str = ""
    speed: float = 1.0
    pitch: int = 0
    pause_between_sentences: float = 0.25
    ref_audio: str | None = None
    story_id: str | None = None


def encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float32 [-1, 1] samples into 16-bit PCM WAV bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class SpeakerSink:
    """Chunked speaker output using sounddevice so pause/stop/jump react in <50ms."""

    def play_chunk(
        self,
        samples: np.ndarray,
        sample_rate: int,
        should_stop: Callable[[], bool],
        wait_if_paused: Callable[[], bool],
    ) -> bool:
        """Play audio samples. Returns True if finished normally, False if interrupted."""
        if len(samples) == 0:
            return True

        import sounddevice as sd

        audio = np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32)
        frame_size = max(512, int(sample_rate * 0.04))  # ~40ms frames
        cursor = 0
        total = len(audio)

        with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
            while cursor < total:
                if should_stop():
                    return False
                if not wait_if_paused():
                    return False
                end = min(cursor + frame_size, total)
                stream.write(audio[cursor:end].reshape(-1, 1))
                cursor = end
        return True


class StoryAudioPlayer:
    """Coordinates lookahead TTS synthesis and speaker playback for long stories."""

    def __init__(
        self,
        get_engine: Callable[[str], TTSEngine],
        sink: SpeakerSink | None = None,
        on_state_change: Callable[[dict[str, Any]], None] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
        lookahead: int = 2,
    ) -> None:
        self._get_engine = get_engine
        self._sink = sink or SpeakerSink()
        self._on_state_change = on_state_change
        self._on_progress = on_progress
        self._lookahead = max(1, lookahead)

        self._lock = threading.RLock()
        self._generation = 0
        self._state = "idle"  # idle | loading | playing | paused | completed | error
        self._chunks: list[StoryChunk] = []
        self._current_index = 0
        self._config: PlaybackConfig | None = None
        self._error: str | None = None

        self._pause_event = threading.Event()
        self._pause_event.set()  # set == not paused
        self._worker_thread: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any]:
        """Return current playback state snapshot."""
        with self._lock:
            return {
                "state": self._state,
                "current_index": self._current_index,
                "total_chunks": len(self._chunks),
                "engine": self._config.engine_id if self._config else None,
                "voice": self._config.voice if self._config else None,
                "speed": self._config.speed if self._config else 1.0,
                "story_id": self._config.story_id if self._config else None,
                "error": self._error,
            }

    def _emit_state(self) -> None:
        if self._on_state_change:
            try:
                self._on_state_change(self.snapshot())
            except Exception:
                pass

    def start(
        self,
        chunks: list[StoryChunk],
        config: PlaybackConfig,
        start_index: int = 0,
    ) -> dict[str, Any]:
        """Start or restart reading chunks from start_index."""
        if not chunks:
            raise ValueError("Không có nội dung văn bản để đọc.")

        clamped_start = max(0, min(start_index, len(chunks) - 1))

        with self._lock:
            self._generation += 1
            gen = self._generation
            self._chunks = list(chunks)
            self._current_index = clamped_start
            self._config = config
            self._error = None
            self._state = "loading"
            self._pause_event.set()

            self._worker_thread = threading.Thread(
                target=self._run_loop,
                args=(gen, clamped_start, list(chunks), config),
                daemon=True,
                name=f"tts-player-{gen}",
            )
            self._worker_thread.start()

        self._emit_state()
        return self.snapshot()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self._state in ("playing", "loading"):
                self._pause_event.clear()
                self._state = "paused"
        self._emit_state()
        return self.snapshot()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if self._state == "paused":
                self._pause_event.set()
                self._state = "playing"
        self._emit_state()
        return self.snapshot()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._generation += 1
            self._pause_event.set()
            self._state = "idle"
            self._error = None
        self._emit_state()
        return self.snapshot()

    def jump_to(self, index: int) -> dict[str, Any]:
        with self._lock:
            if not self._chunks or not self._config:
                return self.snapshot()
            chunks = list(self._chunks)
            config = self._config
        return self.start(chunks=chunks, config=config, start_index=index)

    def _is_stale(self, gen: int) -> bool:
        with self._lock:
            return self._generation != gen

    def _wait_if_paused(self, gen: int) -> bool:
        while not self._pause_event.is_set():
            if self._is_stale(gen):
                return False
            time.sleep(0.03)
        return not self._is_stale(gen)

    def _sleep_interruptible(self, seconds: float, gen: int) -> bool:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            if self._is_stale(gen):
                return False
            if not self._wait_if_paused(gen):
                return False
            time.sleep(min(0.04, max(0.0, deadline - time.monotonic())))
        return not self._is_stale(gen)

    def _run_loop(
        self,
        gen: int,
        start_index: int,
        chunks: list[StoryChunk],
        config: PlaybackConfig,
    ) -> None:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tts-synth-{gen}")
        futures: dict[int, Future[SynthesisResult]] = {}

        def enqueue(idx: int) -> None:
            if idx < len(chunks) and idx not in futures:
                engine = self._get_engine(config.engine_id)
                futures[idx] = executor.submit(
                    engine.synthesize,
                    chunks[idx].normalized_text,
                    config.voice,
                    config.speed,
                    config.pitch,
                    config.ref_audio,
                )

        try:
            for offset in range(self._lookahead + 1):
                enqueue(start_index + offset)

            for idx in range(start_index, len(chunks)):
                if self._is_stale(gen):
                    return
                if not self._wait_if_paused(gen):
                    return

                with self._lock:
                    if self._generation != gen:
                        return
                    self._current_index = idx
                    if self._state != "paused":
                        self._state = "loading"
                self._emit_state()

                if config.story_id and self._on_progress:
                    try:
                        self._on_progress(config.story_id, idx, len(chunks))
                    except Exception:
                        pass

                enqueue(idx)
                for offset in range(1, self._lookahead + 1):
                    enqueue(idx + offset)

                result = futures.pop(idx).result()
                if self._is_stale(gen):
                    return
                if not self._wait_if_paused(gen):
                    return

                with self._lock:
                    if self._generation != gen:
                        return
                    self._state = "playing"
                self._emit_state()

                finished = self._sink.play_chunk(
                    result.samples,
                    result.sample_rate,
                    should_stop=lambda: self._is_stale(gen),
                    wait_if_paused=lambda: self._wait_if_paused(gen),
                )
                if not finished:
                    return

                if idx < len(chunks) - 1 and config.pause_between_sentences > 0:
                    if not self._sleep_interruptible(config.pause_between_sentences, gen):
                        return

            with self._lock:
                if self._generation == gen:
                    self._state = "completed"
                    if config.story_id and self._on_progress:
                        try:
                            self._on_progress(config.story_id, len(chunks) - 1, len(chunks))
                        except Exception:
                            pass
            self._emit_state()
        except Exception as exc:
            with self._lock:
                if self._generation == gen:
                    self._state = "error"
                    self._error = str(exc)
            self._emit_state()
        finally:
            for fut in futures.values():
                fut.cancel()
            executor.shutdown(wait=False, cancel_futures=True)


def export_chunks_to_wav(
    chunks: list[StoryChunk],
    engine: TTSEngine,
    output_path: Path,
    voice: str = "",
    speed: float = 1.0,
    pitch: int = 0,
    pause_between_sentences: float = 0.25,
    ref_audio: str | None = None,
) -> Path:
    """Synthesize all story chunks and concatenate them into a single WAV audiobook file."""
    if not chunks:
        raise ValueError("Không có nội dung để xuất audio.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    segments: list[np.ndarray] = []
    target_sr: int | None = None

    for idx, chunk in enumerate(chunks):
        res = engine.synthesize(
            chunk.normalized_text,
            voice=voice,
            speed=speed,
            pitch=pitch,
            ref_audio=ref_audio,
        )
        if len(res.samples) == 0:
            continue
        if target_sr is None:
            target_sr = res.sample_rate
        samples = res.samples
        if res.sample_rate != target_sr:
            new_len = max(1, int(round(len(samples) * target_sr / res.sample_rate)))
            x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)
        segments.append(samples)
        if idx < len(chunks) - 1 and pause_between_sentences > 0:
            segments.append(np.zeros(int(target_sr * pause_between_sentences), dtype=np.float32))

    if not segments or target_sr is None:
        raise RuntimeError("Không tạo được dữ liệu âm thanh nào.")

    combined = np.concatenate(segments)
    output_path.write_bytes(encode_wav_bytes(combined, target_sr))
    return output_path

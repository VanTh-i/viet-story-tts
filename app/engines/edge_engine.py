"""Online free Vietnamese TTS engine using Microsoft Edge neural voices (edge-tts)."""

from __future__ import annotations

import asyncio
import importlib.util

import miniaudio
import numpy as np

from app.config import DEFAULT_EDGE_VOICE
from app.engines.base import EngineStatus, SynthesisResult, TTSEngine, VoiceInfo

_EDGE_VOICES: list[VoiceInfo] = [
    VoiceInfo(
        id="vi-VN-HoaiMyNeural",
        name="Hoài My (Nữ - Miền Bắc)",
        engine="edge",
        gender="Nữ",
        region="Bắc",
        description="Giọng nữ tự nhiên, truyền cảm, phù hợp đọc truyện ngôn tình, đời thường.",
    ),
    VoiceInfo(
        id="vi-VN-NamMinhNeural",
        name="Nam Minh (Nam - Miền Bắc)",
        engine="edge",
        gender="Nam",
        region="Bắc",
        description="Giọng nam trầm ấm, rõ ràng, phù hợp truyện tiên hiệp, trinh thám, lịch sử.",
    ),
]


class EdgeTTSEngine(TTSEngine):
    """Online TTS engine powered by edge-tts (no API key or commercial billing)."""

    engine_id = "edge"
    display_name = "Edge TTS (Online Miễn phí)"
    mode = "online"

    def status(self) -> EngineStatus:
        available = importlib.util.find_spec("edge_tts") is not None
        return EngineStatus(
            id=self.engine_id,
            name=self.display_name,
            mode=self.mode,
            available=available,
            loaded=available,
            device="Cloud (Miễn phí)",
            description="Giọng neural tiếng Việt rất tự nhiên (Hoài My, Nam Minh). Cần Internet.",
            error=None if available else "Thiếu gói edge-tts",
        )

    def list_voices(self) -> list[VoiceInfo]:
        return list(_EDGE_VOICES)

    async def _synthesize_async(
        self,
        text: str,
        voice: str,
        speed: float,
        pitch: int,
    ) -> bytes:
        import edge_tts

        rate_pct = int(round((max(0.5, min(2.0, speed)) - 1.0) * 100))
        rate_str = f"{rate_pct:+d}%"
        pitch_clamped = int(max(-50, min(50, pitch)))
        pitch_str = f"{pitch_clamped:+d}Hz"

        communicate = edge_tts.Communicate(
            text=text,
            voice=voice or DEFAULT_EDGE_VOICE,
            rate=rate_str,
            pitch=pitch_str,
        )
        chunks: list[bytes] = []
        async for msg in communicate.stream():
            if msg.get("type") == "audio":
                chunks.append(msg["data"])
        return b"".join(chunks)

    def synthesize(
        self,
        text: str,
        voice: str = DEFAULT_EDGE_VOICE,
        speed: float = 1.0,
        pitch: int = 0,
        ref_audio: str | None = None,
    ) -> SynthesisResult:
        if not text.strip():
            return SynthesisResult(samples=np.zeros(0, dtype=np.float32), sample_rate=24000)

        import time

        chosen_voice = voice or DEFAULT_EDGE_VOICE
        mp3_bytes = b""
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                mp3_bytes = asyncio.run(self._synthesize_async(text, chosen_voice, speed, pitch))
                if mp3_bytes:
                    break
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.4 * (attempt + 1))

        if not mp3_bytes:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("Edge TTS không trả về dữ liệu âm thanh.")

        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
        )
        samples = np.asarray(decoded.samples, dtype=np.float32).copy()
        return SynthesisResult(samples=samples, sample_rate=decoded.sample_rate)

"""Offline fast Vietnamese TTS engine powered by Piper ONNX models."""

from __future__ import annotations

import importlib.util
import io
import threading
import wave
from pathlib import Path

import numpy as np

from app.config import (
    DEFAULT_PIPER_MODEL_ID,
    DEFAULT_PIPER_REPO,
    DEFAULT_PIPER_SUBPATH,
    PIPER_MODELS_DIR,
)
from app.engines.base import EngineStatus, SynthesisResult, TTSEngine, VoiceInfo


class PiperTTSEngine(TTSEngine):
    """Offline low-latency Vietnamese TTS using piper-tts and ONNX Runtime."""

    engine_id = "piper"
    display_name = "Piper TTS (Offline Nhanh)"
    mode = "offline"

    def __init__(self, models_dir: Path = PIPER_MODELS_DIR) -> None:
        self._models_dir = models_dir
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._loaded_voices: dict[str, object] = {}
        self._last_error: str | None = None

    def _discover_local_models(self) -> dict[str, Path]:
        models: dict[str, Path] = {}
        for onnx_path in sorted(self._models_dir.glob("*.onnx")):
            json_path = onnx_path.with_suffix(".onnx.json")
            if json_path.exists():
                models[onnx_path.stem] = onnx_path
        return models

    def _default_model_exists(self) -> bool:
        return (self._models_dir / f"{DEFAULT_PIPER_MODEL_ID}.onnx").exists() and (
            self._models_dir / f"{DEFAULT_PIPER_MODEL_ID}.onnx.json"
        ).exists()

    def ensure_default_model(self) -> Path:
        """Download the default Vietnamese Piper model from Hugging Face if missing."""
        onnx_path = self._models_dir / f"{DEFAULT_PIPER_MODEL_ID}.onnx"
        json_path = self._models_dir / f"{DEFAULT_PIPER_MODEL_ID}.onnx.json"
        if onnx_path.exists() and json_path.exists():
            return onnx_path

        from huggingface_hub import hf_hub_download

        for filename in (f"{DEFAULT_PIPER_MODEL_ID}.onnx", f"{DEFAULT_PIPER_MODEL_ID}.onnx.json"):
            hf_hub_download(
                repo_id=DEFAULT_PIPER_REPO,
                filename=f"{DEFAULT_PIPER_SUBPATH}/{filename}",
                local_dir=str(self._models_dir),
            )
            nested = self._models_dir / DEFAULT_PIPER_SUBPATH / filename
            target = self._models_dir / filename
            if nested.exists() and not target.exists():
                nested.replace(target)

        if not (onnx_path.exists() and json_path.exists()):
            raise RuntimeError("Không thể tải model Piper tiếng Việt từ Hugging Face.")
        return onnx_path

    def status(self) -> EngineStatus:
        available = importlib.util.find_spec("piper") is not None
        local_models = self._discover_local_models()
        has_model = len(local_models) > 0
        return EngineStatus(
            id=self.engine_id,
            name=self.display_name,
            mode=self.mode,
            available=available,
            loaded=len(self._loaded_voices) > 0,
            device="CPU / ONNX Runtime",
            description="Chạy 100% offline, phản hồi cực nhanh. Tự tải model tiếng Việt (~60MB) ở lần chạy đầu.",
            requires_download=not has_model,
            error=self._last_error if available else "Thiếu gói piper-tts",
            extra={"local_models": list(local_models.keys())},
        )

    def list_voices(self) -> list[VoiceInfo]:
        local_models = self._discover_local_models()
        voices: list[VoiceInfo] = []
        if DEFAULT_PIPER_MODEL_ID not in local_models:
            voices.append(
                VoiceInfo(
                    id=DEFAULT_PIPER_MODEL_ID,
                    name="VAIS-1000 Medium (Nữ - Tải tự động khi dùng)",
                    engine="piper",
                    gender="Nữ",
                    region="Bắc",
                    description="Model Piper tiếng Việt chuẩn, nhẹ (~60MB), đọc mượt và ổn định.",
                )
            )
        for model_id in local_models:
            label = (
                "VAIS-1000 Medium (Nữ - Offline sẵn sàng)"
                if model_id == DEFAULT_PIPER_MODEL_ID
                else f"{model_id} (Local ONNX)"
            )
            voices.append(
                VoiceInfo(
                    id=model_id,
                    name=label,
                    engine="piper",
                    description="Model Piper ONNX lưu cục bộ.",
                )
            )
        return voices

    def _get_voice(self, voice_id: str):
        from piper import PiperVoice

        target_id = voice_id or DEFAULT_PIPER_MODEL_ID
        with self._lock:
            if target_id in self._loaded_voices:
                return self._loaded_voices[target_id]

            local_models = self._discover_local_models()
            if target_id in local_models:
                model_path = local_models[target_id]
            elif target_id == DEFAULT_PIPER_MODEL_ID:
                model_path = self.ensure_default_model()
            else:
                raise FileNotFoundError(f"Không tìm thấy model Piper: {target_id}")

            loaded = PiperVoice.load(str(model_path))
            self._loaded_voices[target_id] = loaded
            return loaded

    def synthesize(
        self,
        text: str,
        voice: str = DEFAULT_PIPER_MODEL_ID,
        speed: float = 1.0,
        pitch: int = 0,
        ref_audio: str | None = None,
    ) -> SynthesisResult:
        if not text.strip():
            return SynthesisResult(samples=np.zeros(0, dtype=np.float32), sample_rate=22050)

        from piper import SynthesisConfig

        piper_voice = self._get_voice(voice)
        clamped_speed = max(0.5, min(2.0, speed))
        syn_config = SynthesisConfig(
            length_scale=1.0 / clamped_speed,
            sentence_silence=0.15,
        )

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            piper_voice.synthesize_wav(text, wav_file, syn_config=syn_config)

        buf.seek(0)
        with wave.open(buf, "rb") as wav_read:
            sr = wav_read.getframerate()
            pcm = np.frombuffer(wav_read.readframes(wav_read.getnframes()), dtype=np.int16)
        samples = (pcm.astype(np.float32) / 32768.0).copy()
        return SynthesisResult(samples=samples, sample_rate=sr)

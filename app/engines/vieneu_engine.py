"""Offline AI Vietnamese TTS engine powered by VieNeu-TTS v3 Turbo (GPU CUDA / CPU ONNX)."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import VOICES_DIR
from app.engines.base import EngineStatus, SynthesisResult, TTSEngine, VoiceInfo, apply_speed_resample

_CUSTOM_VOICES_META = VOICES_DIR / "cloned_voices.json"


class VieNeuTTSEngine(TTSEngine):
    """Offline neural Vietnamese TTS with GPU acceleration and zero-shot voice cloning."""

    engine_id = "vieneu"
    display_name = "VieNeu-TTS v3 Turbo (Offline AI GPU)"
    mode = "offline"

    def __init__(self, voices_dir: Path = VOICES_DIR) -> None:
        self._voices_dir = voices_dir
        self._voices_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self._voices_dir / "cloned_voices.json"
        self._lock = threading.Lock()
        self._model: Any = None
        self._last_error: str | None = None

    def _detect_device_label(self) -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return f"GPU CUDA ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
        return "CPU (ONNX Runtime)"

    def _load_custom_voice_records(self) -> dict[str, dict[str, str]]:
        if not self._meta_path.exists():
            return {}
        try:
            data = json.loads(self._meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_custom_voice_records(self, records: dict[str, dict[str, str]]) -> None:
        self._meta_path.parent.mkdir(parents=True, exist_ok=True)
        self._meta_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _read_bundled_preset_metadata(self) -> list[VoiceInfo]:
        """Read preset voice names without downloading/loading the full model yet."""
        spec = importlib.util.find_spec("vieneu")
        if spec is None or not spec.origin:
            return []
        assets_json = Path(spec.origin).parent / "assets" / "voices_v3_turbo.json"
        if not assets_json.exists():
            return []
        try:
            data = json.loads(assets_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

        presets: dict[str, dict[str, Any]] = data.get("presets", {})
        ordered = sorted(
            presets.items(),
            key=lambda kv: (kv[1].get("featured") is None, kv[1].get("featured") or 0),
        )
        voices: list[VoiceInfo] = []
        for name, entry in ordered:
            desc = entry.get("description", "")
            gender = entry.get("gender", "")
            prefix = "★ " if entry.get("featured") is not None else ""
            label = f"{prefix}{name}" + (f" — {desc}" if desc else "")
            voices.append(
                VoiceInfo(
                    id=name,
                    name=label,
                    engine="vieneu",
                    gender=gender,
                    description=desc or "Giọng preset VieNeu-TTS v3 Turbo (48kHz).",
                )
            )
        return voices

    def status(self) -> EngineStatus:
        available = importlib.util.find_spec("vieneu") is not None
        device = self._detect_device_label() if available else "Chưa cài đặt"
        return EngineStatus(
            id=self.engine_id,
            name=self.display_name,
            mode=self.mode,
            available=available,
            loaded=self._model is not None,
            device=device,
            description=(
                "Giọng AI tiếng Việt 48kHz siêu tự nhiên, chạy offline trên GPU/CPU, "
                "hỗ trợ clone giọng và thẻ cảm xúc [cười], [thở dài], [hắng giọng]."
            ),
            requires_download=self._model is None,
            error=self._last_error if available else "Thiếu gói vieneu",
        )

    def list_voices(self) -> list[VoiceInfo]:
        voices: list[VoiceInfo] = []
        custom = self._load_custom_voice_records()
        for name, meta in custom.items():
            voices.append(
                VoiceInfo(
                    id=name,
                    name=f"[Clone] {name}",
                    engine="vieneu",
                    description=meta.get("description", "Giọng nhân bản từ audio mẫu."),
                    is_cloned=True,
                )
            )
        voices.extend(self._read_bundled_preset_metadata())
        return voices

    def ensure_loaded(self):
        """Lazily initialize VieNeu-TTS v3 Turbo and enroll any saved custom voices."""
        with self._lock:
            if self._model is not None:
                return self._model

            from vieneu import Vieneu

            self._last_error = None
            try:
                tts = Vieneu(mode="v3turbo", device="auto", backend="auto")
                for name, meta in self._load_custom_voice_records().items():
                    audio_path = Path(meta.get("audio_path", ""))
                    if audio_path.exists():
                        tts.add_voice(
                            name=name,
                            ref_audio=str(audio_path),
                            denoise=True,
                            description=meta.get("description", "Giọng clone cá nhân"),
                        )
                self._model = tts
                return self._model
            except Exception as exc:
                self._last_error = str(exc)
                raise

    def add_cloned_voice(self, name: str, audio_bytes: bytes, filename: str) -> VoiceInfo:
        """Save reference audio clip and register a custom cloned voice."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tên giọng clone không được để trống.")

        ext = Path(filename).suffix.lower() or ".wav"
        safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in clean_name)
        target_path = self._voices_dir / f"{safe_stem}{ext}"
        target_path.write_bytes(audio_bytes)

        records = self._load_custom_voice_records()
        records[clean_name] = {
            "audio_path": str(target_path),
            "description": f"Giọng clone từ {Path(filename).name}",
        }
        self._save_custom_voice_records(records)

        if self._model is not None:
            self._model.add_voice(
                name=clean_name,
                ref_audio=str(target_path),
                denoise=True,
                description=records[clean_name]["description"],
            )

        return VoiceInfo(
            id=clean_name,
            name=f"[Clone] {clean_name}",
            engine="vieneu",
            description=records[clean_name]["description"],
            is_cloned=True,
        )

    def synthesize(
        self,
        text: str,
        voice: str = "",
        speed: float = 1.0,
        pitch: int = 0,
        ref_audio: str | None = None,
    ) -> SynthesisResult:
        if not text.strip():
            return SynthesisResult(samples=np.zeros(0, dtype=np.float32), sample_rate=48000)

        tts = self.ensure_loaded()
        with self._lock:
            kwargs: dict[str, Any] = {"text": text, "apply_watermark": False}
            if ref_audio:
                kwargs["ref_audio"] = ref_audio
            elif voice:
                kwargs["voice"] = voice
            wav = tts.infer(**kwargs)

        samples = np.asarray(wav, dtype=np.float32)
        if abs(speed - 1.0) >= 0.02:
            samples = apply_speed_resample(samples, speed)
        return SynthesisResult(samples=samples, sample_rate=int(getattr(tts, "sample_rate", 48000)))

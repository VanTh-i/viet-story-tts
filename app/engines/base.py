"""Base types and abstract interface for TTS engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VoiceInfo:
    """Metadata describing a selectable TTS voice."""

    id: str
    name: str
    engine: str
    gender: str = ""
    region: str = ""
    description: str = ""
    is_cloned: bool = False


@dataclass
class SynthesisResult:
    """Mono float32 audio buffer produced by a TTS engine."""

    samples: np.ndarray
    sample_rate: int


@dataclass
class EngineStatus:
    """Runtime status of a TTS engine for UI display."""

    id: str
    name: str
    mode: str  # "online" | "offline"
    available: bool
    loaded: bool
    device: str
    description: str
    requires_download: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class TTSEngine(ABC):
    """Abstract base class for Vietnamese TTS backends."""

    engine_id: str
    display_name: str
    mode: str  # "online" | "offline"

    @abstractmethod
    def status(self) -> EngineStatus:
        """Return availability and runtime details."""

    @abstractmethod
    def list_voices(self) -> list[VoiceInfo]:
        """Return available voices for this engine."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice: str = "",
        speed: float = 1.0,
        pitch: int = 0,
        ref_audio: str | None = None,
    ) -> SynthesisResult:
        """Synthesize text to a mono float32 waveform."""


def apply_speed_resample(samples: np.ndarray, speed: float) -> np.ndarray:
    """Adjust playback speed via linear resampling when an engine lacks native rate control."""
    if abs(speed - 1.0) < 0.02 or len(samples) == 0:
        return samples
    clamped = max(0.5, min(2.0, speed))
    target_len = max(1, int(round(len(samples) / clamped)))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)

"""Audio analysis and conservative, non-destructive level processing.

This module intentionally does not claim to perform AI restoration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


SUPPORTED_FORMATS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}


@dataclass(frozen=True)
class AudioAnalysis:
    duration_seconds: float
    sample_rate: int
    channels: int
    frames: int
    peak_dbfs: float
    rms_dbfs: float
    clipped_sample_fraction: float
    format: str
    subtype: str


def _dbfs(value: float) -> float:
    if value <= 0.0:
        return float("-inf")
    return float(20.0 * np.log10(value))


def load_audio(path: str | Path) -> tuple[np.ndarray, int, dict]:
    """Load audio as float32 without changing its sample rate or channel count."""
    source = Path(path)
    if source.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported audio format.")
    info = sf.info(str(source))
    data, sample_rate = sf.read(str(source), dtype="float32", always_2d=True)
    if data.size == 0 or data.shape[0] == 0:
        raise ValueError("Audio file contains no samples.")
    if not np.isfinite(data).all():
        raise ValueError("Audio contains invalid numeric samples.")
    return data, int(sample_rate), {
        "format": info.format,
        "subtype": info.subtype,
        "frames": int(info.frames),
    }


def analyze_audio(path: str | Path) -> AudioAnalysis:
    data, sample_rate, metadata = load_audio(path)
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
    clipped = float(np.mean(np.abs(data) >= 0.999))
    frames = metadata["frames"]
    return AudioAnalysis(
        duration_seconds=frames / sample_rate,
        sample_rate=sample_rate,
        channels=int(data.shape[1]),
        frames=frames,
        peak_dbfs=_dbfs(peak),
        rms_dbfs=_dbfs(rms),
        clipped_sample_fraction=clipped,
        format=metadata["format"],
        subtype=metadata["subtype"],
    )


def normalize_peak(
    input_path: str | Path,
    output_path: str | Path,
    target_peak_dbfs: float = -1.0,
) -> dict:
    """Write a new 24-bit PCM WAV using a conservative peak gain.

    This is level adjustment only. It does not repair clipping or restore
    missing signal content. The source file is never modified.
    """
    if not -12.0 <= target_peak_dbfs <= -0.1:
        raise ValueError("Target peak must be between -12.0 and -0.1 dBFS.")

    data, sample_rate, _ = load_audio(input_path)
    original_peak = float(np.max(np.abs(data)))
    if original_peak == 0.0:
        gain = 1.0
    else:
        target_linear = 10.0 ** (target_peak_dbfs / 20.0)
        gain = min(target_linear / original_peak, 4.0)

    processed = np.clip(data * gain, -1.0, 1.0)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), processed, sample_rate, format="WAV", subtype="PCM_24")

    return {
        "operation": "peak_normalization",
        "classification": "level_adjustment_not_ai_restoration",
        "target_peak_dbfs": target_peak_dbfs,
        "applied_gain_db": _dbfs(gain),
        "output_sample_rate": sample_rate,
        "output_channels": int(processed.shape[1]),
        "output_subtype": "PCM_24",
        "source_modified": False,
    }

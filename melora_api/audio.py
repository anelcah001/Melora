"""Audio analysis and conservative, non-destructive processing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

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
    dc_offset: float
    crest_factor_db: float
    stereo_correlation: float | None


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
    dc_offset = float(np.mean(data, dtype=np.float64))
    crest_factor_db = _dbfs(peak) - _dbfs(rms) if rms > 0.0 else 0.0
    stereo_correlation = None
    if data.shape[1] >= 2:
        left = data[:, 0].astype(np.float64)
        right = data[:, 1].astype(np.float64)
        if np.std(left) > 0.0 and np.std(right) > 0.0:
            stereo_correlation = float(np.corrcoef(left, right)[0, 1])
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
        dc_offset=dc_offset,
        crest_factor_db=crest_factor_db,
        stereo_correlation=stereo_correlation,
    )


def normalize_peak(
    input_path: str | Path,
    output_path: str | Path,
    target_peak_dbfs: float = -1.0,
) -> dict:
    """Write a new 24-bit PCM WAV; this is level adjustment, not restoration."""
    if not -12.0 <= target_peak_dbfs <= -0.1:
        raise ValueError("Target peak must be between -12.0 and -0.1 dBFS.")
    data, sample_rate, _ = load_audio(input_path)
    original_peak = float(np.max(np.abs(data)))
    target_linear = 10.0 ** (target_peak_dbfs / 20.0)
    gain = 1.0 if original_peak == 0.0 else min(target_linear / original_peak, 4.0)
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


def reduce_stationary_noise(
    input_path: str | Path,
    output_path: str | Path,
    noise_profile_seconds: float = 0.5,
    reduction_db: float = 8.0,
) -> dict:
    """Apply conservative STFT spectral gating using an initial noise-only profile.

    The selected profile segment must contain noise without wanted music.
    This DSP baseline targets relatively stationary noise; it is not a
    neural model and may produce musical-noise artefacts on complex material.
    """
    if not 0.1 <= noise_profile_seconds <= 5.0:
        raise ValueError("Noise profile must be between 0.1 and 5.0 seconds.")
    if not 0.0 <= reduction_db <= 18.0:
        raise ValueError("Noise reduction must be between 0 and 18 dB.")

    data, sample_rate, _ = load_audio(input_path)
    profile_frames = int(noise_profile_seconds * sample_rate)
    if profile_frames < 256 or profile_frames >= len(data):
        raise ValueError("Audio must be longer than the selected noise profile.")

    nperseg = min(2048, max(256, 2 ** int(np.floor(np.log2(len(data) // 2)))))
    noverlap = nperseg * 3 // 4
    profile = data[:profile_frames]
    output_channels = []

    # A bounded spectral floor prevents complete removal of frequency bins.
    floor = 10.0 ** (-reduction_db / 20.0)
    for channel in range(data.shape[1]):
        _, _, profile_spec = stft(
            profile[:, channel], fs=sample_rate, nperseg=nperseg,
            noverlap=min(noverlap, nperseg - 1), boundary="zeros",
        )
        _, _, spectrum = stft(
            data[:, channel], fs=sample_rate, nperseg=nperseg,
            noverlap=min(noverlap, nperseg - 1), boundary="zeros",
        )
        noise_magnitude = np.median(np.abs(profile_spec), axis=1, keepdims=True)
        magnitude = np.abs(spectrum)
        # Soft attenuation avoids the harsh binary gating of a hard threshold.
        mask = np.maximum(floor, 1.0 - (noise_magnitude / (magnitude + 1e-8)))
        restored_spectrum = spectrum * mask
        _, restored = istft(
            restored_spectrum, fs=sample_rate, nperseg=nperseg,
            noverlap=min(noverlap, nperseg - 1), boundary=True,
        )
        if len(restored) < len(data):
            restored = np.pad(restored, (0, len(data) - len(restored)))
        output_channels.append(restored[:len(data)])

    processed = np.column_stack(output_channels).astype(np.float32)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), processed, sample_rate, format="WAV", subtype="PCM_24")
    return {
        "operation": "stationary_spectral_noise_reduction",
        "classification": "experimental_dsp_not_ai_restoration",
        "noise_profile_seconds": noise_profile_seconds,
        "reduction_limit_db": reduction_db,
        "method": "soft_stft_spectral_gate",
        "output_sample_rate": sample_rate,
        "output_channels": int(processed.shape[1]),
        "output_subtype": "PCM_24",
        "source_modified": False,
        "caution": "Noise profile must contain noise only; listen for musical-noise artefacts.",
    }


def diagnose_audio(analysis: AudioAnalysis) -> list[dict]:
    """Return transparent measurement-based flags, not subjective quality judgements."""
    findings: list[dict] = []
    if analysis.clipped_sample_fraction > 0.0001:
        findings.append({
            "code": "possible_clipping",
            "severity": "warning",
            "message": "Samples are at or near digital full scale; inspect for clipping.",
        })
    if abs(analysis.dc_offset) > 0.01:
        findings.append({
            "code": "dc_offset",
            "severity": "warning",
            "message": "A measurable DC offset is present; review before processing.",
        })
    if analysis.stereo_correlation is not None and analysis.stereo_correlation < -0.2:
        findings.append({
            "code": "possible_stereo_phase_issue",
            "severity": "warning",
            "message": "Left and right channels are negatively correlated; check mono compatibility.",
        })
    if analysis.rms_dbfs < -60.0:
        findings.append({
            "code": "very_low_average_level",
            "severity": "info",
            "message": "Average signal level is very low; check gain staging and recording quality.",
        })
    return findings

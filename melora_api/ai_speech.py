"""Optional neural speech enhancement backend for Melora.

DeepFilterNet-RS is used only for speech/voice cleanup. It is not a music
source-separation or full-mix restoration model. Original files are never
modified; output is written as a new 24-bit WAV.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly\n\nMAX_AI_SPEECH_SECONDS = 180


def backend_status() -> dict:
    try:
        from deepfilternet_rs import Hush  # noqa: F401
    except Exception as exc:
        return {
            "available": False,
            "engine": "DeepFilterNet-RS",
            "task": "speech_enhancement",
            "reason": f"Optional AI runtime unavailable: {type(exc).__name__}",
        }
    return {
        "available": True,
        "engine": "DeepFilterNet-RS",
        "model": "Hush",
        "task": "speech_enhancement",
        "sample_rate_hz": 16000,
        "channels": "mono or stereo (processed channel-by-channel)",
        "classification": "neural_ai_inference",
    }


def _enhance_channel(channel: np.ndarray, model_rate: int) -> np.ndarray:
    from deepfilternet_rs import DeepFilterNet

    model = DeepFilterNet()
    if int(model.sample_rate) != model_rate:
        raise RuntimeError("The installed speech model has an unexpected sample rate.")
    frame_length = int(model.frame_length)
    if frame_length <= 0:
        raise RuntimeError("The installed speech model reported an invalid frame size.")
    chunks: list[np.ndarray] = []
    step = frame_length * 64
    finished = False
    try:
        for start in range(0, len(channel), step):
            block = np.ascontiguousarray(channel[start:start + step], dtype=np.float32)
            enhanced = model.push(block)
            if enhanced is not None and len(enhanced):
                chunks.append(np.asarray(enhanced, dtype=np.float32).reshape(-1))
        tail = model.finish()
        finished = True  # finish() flushes buffered samples and closes the stream.
        if tail is not None and len(tail):
            chunks.append(np.asarray(tail, dtype=np.float32).reshape(-1))
    finally:
        if not finished:
            close = getattr(model, "close", None)
            if callable(close):
                close()
    if not chunks:
        raise RuntimeError("The AI speech model returned no audio.")
    result = np.concatenate(chunks).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise RuntimeError("The AI speech model returned invalid samples.")
    return result


def restore_speech(input_path: str | Path, output_path: str | Path) -> dict:
    """Enhance speech with DeepFilterNet-RS and preserve the source layout/rate."""
    status = backend_status()
    if not status["available"]:
        raise RuntimeError(status["reason"])
    info = sf.info(str(input_path))\n    if info.duration > MAX_AI_SPEECH_SECONDS:\n        raise ValueError("AI speech enhancement is currently limited to 3 minutes per file on this server.")\n    data, source_rate = sf.read(str(input_path), dtype="float32", always_2d=True)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("Audio contains no valid samples.")
    if data.shape[1] not in (1, 2):
        raise ValueError("AI speech enhancement currently supports mono or stereo audio.")
    model_rate = 16000
    enhanced_channels = []
    for index in range(data.shape[1]):
        channel = data[:, index]
        if source_rate != model_rate:
            # Rational polyphase resampling avoids changing pitch or duration.
            from math import gcd
            divisor = gcd(source_rate, model_rate)
            model_input = resample_poly(channel, model_rate // divisor, source_rate // divisor)
        else:
            model_input = channel
        enhanced = _enhance_channel(np.asarray(model_input, dtype=np.float32), model_rate)
        if source_rate != model_rate:
            divisor = gcd(source_rate, model_rate)
            enhanced = resample_poly(
                enhanced, source_rate // divisor, model_rate // divisor
            ).astype(np.float32)
        # Compensate for model buffering/delay while retaining the exact source length.
        target_length = len(data)
        if len(enhanced) < target_length:
            enhanced = np.pad(enhanced, (0, target_length - len(enhanced)))
        enhanced_channels.append(enhanced[:target_length])
    output = np.column_stack(enhanced_channels).astype(np.float32)
    output = np.clip(output, -1.0, 1.0)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), output, source_rate, format="WAV", subtype="PCM_24")
    return {
        "operation": "ai_speech_enhancement",
        "classification": "neural_ai_inference",
        "engine": "DeepFilterNet-RS / Hush",
        "task": "speech_and_voice_noise_suppression",
        "source_sample_rate_hz": int(source_rate),
        "output_sample_rate_hz": int(source_rate),
        "channels": int(data.shape[1]),
        "duration_seconds": len(data) / source_rate,
        "output_subtype": "PCM_24",
        "source_modified": False,
        "caution": (
            "Designed for speech and voice recordings, not full music mixes. "
            "Listen for artifacts and compare with the untouched original."
        ),
    }

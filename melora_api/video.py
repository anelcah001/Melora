"""Memory-efficient experimental video sound restoration using FFmpeg."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}


def _run(command: list[str]) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Video processing exceeded the 30-minute limit.") from exc
    if result.returncode:
        message = (result.stderr or result.stdout or "FFmpeg processing failed.")[-2000:]
        raise RuntimeError(message)


def restore_video_audio(
    source: str | Path,
    output: str | Path,
    work_dir: str | Path,
    noise_profile_seconds: float = 0.5,
    reduction_db: float = 6.0,
) -> dict:
    """Denoise the soundtrack in FFmpeg's streaming pipeline and copy video unchanged.

    This avoids decoding the complete soundtrack into a large NumPy array.
    FFmpeg's afftdn is a conventional adaptive filter, not an AI model.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is not installed on this server.")
    source, output, work_dir = Path(source), Path(output), Path(work_dir)
    if source.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
        raise ValueError("Unsupported video format.")
    if not 0.1 <= noise_profile_seconds <= 5.0:
        raise ValueError("Noise profile must be between 0.1 and 5.0 seconds.")
    if not 0.0 <= reduction_db <= 18.0:
        raise ValueError("Noise reduction must be between 0 and 18 dB.")
    work_dir.mkdir(parents=True, exist_ok=True)

    # afftdn performs frame-based filtering inside FFmpeg, avoiding full-file
    # PCM extraction and the large in-memory STFT used by the original path.
    noise_floor = -25
    noise_reduction = max(0, min(18, reduction_db))
    audio_filter = f"afftdn=nf={noise_floor}:nr={noise_reduction}:tn=1"
    _run([
        "ffmpeg", "-y", "-i", str(source),
        "-map", "0:v?", "-map", "0:a:0",
        "-c:v", "copy", "-af", audio_filter,
        "-c:a", "aac", "-b:a", "192k",
        "-map_metadata", "0", "-movflags", "+faststart", str(output),
    ])
    return {
        "operation": "streaming_ffmpeg_adaptive_noise_reduction",
        "classification": "experimental_dsp_not_ai_restoration",
        "method": "FFmpeg afftdn adaptive spectral denoiser",
        "video_stream": "copied_without_re-encoding",
        "source_modified": False,
        "caution": (
            "Adaptive denoising is experimental and may alter wanted sound. "
            "Compare with the original before using the result."
        ),
    }

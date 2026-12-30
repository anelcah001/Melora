"""Experimental video sound restoration using FFmpeg and Melora's audio DSP baseline."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .audio import reduce_stationary_noise

SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}


def _run(command: list[str]) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Video processing exceeded the 15-minute limit.") from exc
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
    """Reduce stationary noise in a video's audio and copy its video stream unchanged.

    The beginning of the extracted soundtrack must contain noise only for the
    selected profile duration. This is an experimental DSP workflow, not AI.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is not installed on this server.")
    source, output, work_dir = Path(source), Path(output), Path(work_dir)
    if source.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
        raise ValueError("Unsupported video format.")
    work_dir.mkdir(parents=True, exist_ok=True)
    extracted = work_dir / "extracted-audio.wav"
    restored = work_dir / "restored-audio.wav"

    _run([
        "ffmpeg", "-y", "-i", str(source), "-map", "0:a:0", "-vn",
        "-ac", "2", "-ar", "48000", "-c:a", "pcm_s24le", str(extracted),
    ])
    report = reduce_stationary_noise(
        extracted, restored,
        noise_profile_seconds=noise_profile_seconds,
        reduction_db=reduction_db,
    )
    # The original video stream is stream-copied; only the audio is replaced.
    _run([
        "ffmpeg", "-y", "-i", str(source), "-i", str(restored),
        "-map", "0:v?", "-map", "1:a:0", "-map_metadata", "0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", str(output),
    ])
    return {
        "operation": "experimental_video_audio_noise_reduction",
        "classification": "experimental_dsp_not_ai_restoration",
        "video_stream": "copied_without_re-encoding",
        "audio_report": report,
        "source_modified": False,
        "caution": (
            "The opening segment must contain noise only. Listen carefully for "
            "speech or music damage; the audio is re-encoded as AAC."
        ),
    }

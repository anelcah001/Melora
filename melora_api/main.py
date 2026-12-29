"""Melora HTTP API."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .audio import (
    SUPPORTED_FORMATS,
    analyze_audio,\n    diagnose_audio,
    normalize_peak,
    reduce_stationary_noise,
)

app = FastAPI(
    title="Melora Audio Engine",
    version="0.2.0",
    description="Preservation-first audio analysis and processing API.",
)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


async def _save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise HTTPException(status_code=415, detail="Unsupported audio format.")
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds the 50 MB limit.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    handle, name = tempfile.mkstemp(suffix=suffix, prefix="melora-in-")
    os.close(handle)
    path = Path(name)
    path.write_bytes(data)
    return path


def _audio_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "melora-audio-engine", "version": app.version}


@app.post("/v1/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    source = await _save_upload(file)
    try:
        analysis = analyze_audio(source)\n        return {"analysis": analysis.__dict__, "diagnostics": diagnose_audio(analysis)}
    except (ValueError, RuntimeError) as exc:
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)


@app.post("/v1/restore/level")
async def restore_level(file: UploadFile = File(...), target_peak_dbfs: float = -1.0):
    source = await _save_upload(file)
    output = Path(tempfile.gettempdir()) / f"melora-{uuid4().hex}.wav"
    try:
        report = normalize_peak(source, output, target_peak_dbfs)
        return FileResponse(
            output, media_type="audio/wav", filename="melora-level-adjusted.wav",
            background=BackgroundTask(output.unlink, missing_ok=True),
            headers={"X-Melora-Operation": report["operation"]},
        )
    except (ValueError, RuntimeError) as exc:
        output.unlink(missing_ok=True)
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)


@app.post("/v1/restore/noise")
async def restore_noise(
    file: UploadFile = File(...),
    noise_profile_seconds: float = 0.5,
    reduction_db: float = 8.0,
):
    source = await _save_upload(file)
    output = Path(tempfile.gettempdir()) / f"melora-{uuid4().hex}.wav"
    try:
        report = reduce_stationary_noise(
            source, output, noise_profile_seconds=noise_profile_seconds,
            reduction_db=reduction_db,
        )
        return FileResponse(
            output, media_type="audio/wav", filename="melora-noise-reduced.wav",
            background=BackgroundTask(output.unlink, missing_ok=True),
            headers={
                "X-Melora-Operation": report["operation"],
                "X-Melora-Method": report["method"],
                "X-Melora-Classification": report["classification"],
                "X-Melora-Reduction-Limit-Db": str(report["reduction_limit_db"]),
                "X-Melora-Noise-Profile-Seconds": str(report["noise_profile_seconds"]),
            },
        )
    except (ValueError, RuntimeError) as exc:
        output.unlink(missing_ok=True)
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)


@app.post("/v1/compare")
async def compare_audio(original_file: UploadFile = File(...), processed_file: UploadFile = File(...)) -> dict:
    """Compare measured properties of two files; this is not a subjective quality score."""
    original = await _save_upload(original_file)
    processed = None
    try:
        processed = await _save_upload(processed_file)
        before = analyze_audio(original)
        after = analyze_audio(processed)
        return {
            "comparison_type": "measured_signal_metrics",
            "quality_score": None,
            "quality_score_note": "Melora does not infer subjective audio quality from these measurements.",
            "original": before.__dict__,
            "processed": after.__dict__,
            "changes": {
                "peak_db": after.peak_dbfs - before.peak_dbfs,
                "rms_db": after.rms_dbfs - before.rms_dbfs,
                "duration_seconds": after.duration_seconds - before.duration_seconds,
                "sample_rate_hz": after.sample_rate - before.sample_rate,
                "channels": after.channels - before.channels,
                "clipped_sample_fraction": (
                    after.clipped_sample_fraction - before.clipped_sample_fraction
                ),
            },
        }
    except (ValueError, RuntimeError) as exc:
        raise _audio_error(exc) from exc
    finally:
        original.unlink(missing_ok=True)
        if processed is not None:
            processed.unlink(missing_ok=True)

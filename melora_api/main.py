"""Melora HTTP API for audio and experimental video sound restoration."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .audio import (
    SUPPORTED_FORMATS,
    analyze_audio,
    diagnose_audio,
    normalize_peak,
    reduce_stationary_noise,
)
from .video import SUPPORTED_VIDEO_FORMATS, restore_video_audio

app = FastAPI(
    title="Melora Audio & Video Engine",
    version="0.3.0",
    description="Preservation-first audio analysis and experimental video sound processing.",
)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


@app.get("/", include_in_schema=False)
@app.get("/studio", include_in_schema=False)
def studio():
    if not WEB_INDEX.is_file():
        raise HTTPException(status_code=503, detail="Melora web studio is not packaged.")
    return FileResponse(WEB_INDEX, media_type="text/html")


async def _save_upload(upload: UploadFile, allowed: set[str], limit: int) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=415, detail="Unsupported media format.")
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="Upload exceeds the file size limit.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    handle, name = tempfile.mkstemp(suffix=suffix, prefix="melora-in-")
    os.close(handle)
    path = Path(name)
    path.write_bytes(data)
    return path


async def _save_audio(upload: UploadFile) -> Path:
    return await _save_upload(upload, SUPPORTED_FORMATS, MAX_UPLOAD_BYTES)


def _audio_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@app.get("/", include_in_schema=False)\ndef studio():\n    """Serve the Melora browser studio."""\n    return FileResponse(Path(__file__).resolve().parent.parent / "web" / "index.html")\n\n\n@app.get("/manifest.webmanifest", include_in_schema=False)\ndef manifest():\n    return FileResponse(Path(__file__).resolve().parent.parent / "web" / "manifest.webmanifest", media_type="application/manifest+json")\n\n\n@app.get("/sw.js", include_in_schema=False)\ndef service_worker():\n    return FileResponse(Path(__file__).resolve().parent.parent / "web" / "sw.js", media_type="application/javascript", headers={"Service-Worker-Allowed": "/"})\n\n\n@app.get("/icon.svg", include_in_schema=False)\ndef app_icon():\n    return FileResponse(Path(__file__).resolve().parent.parent / "web" / "icon.svg", media_type="image/svg+xml")\n\n\n@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "melora-audio-engine", "version": app.version}


@app.post("/v1/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    source = await _save_audio(file)
    try:
        analysis = analyze_audio(source)
        return {"analysis": analysis.__dict__, "diagnostics": diagnose_audio(analysis)}
    except (ValueError, RuntimeError) as exc:
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)


@app.post("/v1/restore/level")
async def restore_level(file: UploadFile = File(...), target_peak_dbfs: float = -1.0):
    source = await _save_audio(file)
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
    source = await _save_audio(file)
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
            },
        )
    except (ValueError, RuntimeError) as exc:
        output.unlink(missing_ok=True)
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)


@app.post("/v1/compare")
async def compare_audio(
    original_file: UploadFile = File(...), processed_file: UploadFile = File(...)
) -> dict:
    """Compare measured properties; this is not a subjective quality score."""
    original = await _save_audio(original_file)
    processed = None
    try:
        processed = await _save_audio(processed_file)
        before, after = analyze_audio(original), analyze_audio(processed)
        return {
            "comparison_type": "measured_signal_metrics",
            "quality_score": None,
            "quality_score_note": "Measurements are not a subjective quality judgement.",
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


@app.post("/v1/video/restore-audio")
async def restore_video(
    file: UploadFile = File(...),
    noise_profile_seconds: float = 0.5,
    reduction_db: float = 6.0,
):
    """Experimental video workflow: process soundtrack and copy original video stream."""
    source = await _save_upload(file, SUPPORTED_VIDEO_FORMATS, MAX_VIDEO_BYTES)
    work_dir = Path(tempfile.gettempdir()) / f"melora-video-{uuid4().hex}"
    work_dir.mkdir(parents=True, exist_ok=True)
    output = work_dir / "melora-video-restored.mp4"
    try:
        report = restore_video_audio(
            source, output, work_dir,
            noise_profile_seconds=noise_profile_seconds,
            reduction_db=reduction_db,
        )
        return FileResponse(
            output, media_type="video/mp4", filename="melora-video-restored.mp4",
            background=BackgroundTask(shutil.rmtree, work_dir, ignore_errors=True),
            headers={
                "X-Melora-Operation": report["operation"],
                "X-Melora-Classification": report["classification"],
                "X-Melora-Video-Stream": report["video_stream"],
            },
        )
    except (ValueError, RuntimeError) as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)

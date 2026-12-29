"""Melora HTTP API."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .audio import SUPPORTED_FORMATS, analyze_audio, normalize_peak

app = FastAPI(
    title="Melora Audio Engine",
    version="0.1.0",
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


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "melora-audio-engine", "version": app.version}


@app.post("/v1/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    source = await _save_upload(file)
    try:
        result = analyze_audio(source)
        return {"analysis": result.__dict__}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        source.unlink(missing_ok=True)


@app.post("/v1/restore/level")
async def restore_level(
    file: UploadFile = File(...),
    target_peak_dbfs: float = -1.0,
):
    source = await _save_upload(file)
    output = Path(tempfile.gettempdir()) / f"melora-{uuid4().hex}.wav"
    try:
        report = normalize_peak(source, output, target_peak_dbfs)
        return FileResponse(
            output,
            media_type="audio/wav",
            filename="melora-level-adjusted.wav",
            background=BackgroundTask(output.unlink, missing_ok=True),
            headers={"X-Melora-Operation": report["operation"]},
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        source.unlink(missing_ok=True)

"""Melora HTTP API for audio and experimental video sound restoration."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware

from .ai_speech import backend_status, restore_speech
from .audio import (
    SUPPORTED_FORMATS,
    analyze_audio,
    diagnose_audio,
    normalize_peak,
    reduce_stationary_noise,
)
from .video import SUPPORTED_VIDEO_FORMATS, restore_video_audio
from .music_ai import DEFAULT_PROMPT, music_engine_status, restore_full_mix

app = FastAPI(
    title="Melora Audio & Video Engine",
    version="0.4.0",
    description="Preservation-first audio analysis, neural speech enhancement and experimental video sound processing.",
)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Cache-Control", "no-store")
        return response


app.add_middleware(SecurityHeadersMiddleware)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
MAX_CHUNKED_VIDEO_BYTES = 200 * 1024 * 1024
MAX_VIDEO_CHUNK_BYTES = 5 * 1024 * 1024
UPLOAD_SESSION_TTL_SECONDS = 6 * 60 * 60
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "melora-chunked-uploads"
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@app.get("/", include_in_schema=False)
@app.get("/studio", include_in_schema=False)
def studio():
    path = WEB_DIR / "index.html"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="Melora web studio is not packaged.")
    return FileResponse(path, media_type="text/html")


@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest():
    return FileResponse(WEB_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
def service_worker():
    return FileResponse(
        WEB_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


@app.get("/icon.svg", include_in_schema=False)
def app_icon():
    return FileResponse(WEB_DIR / "icon.svg", media_type="image/svg+xml")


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


def _read_upload_manifest(folder: Path) -> dict:
    """Load a session manifest only while its fixed six-hour lifetime is valid."""
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail="Upload session not found or expired.")
    import time
    try:
        age = time.time() - manifest_path.stat().st_mtime
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Upload session not found or expired.") from exc
    if age > UPLOAD_SESSION_TTL_SECONDS:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(status_code=410, detail="Upload session expired. Start a new upload.")
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Upload session metadata is invalid.") from exc


async def _save_video_upload(upload: UploadFile) -> Path:
    """Stream a video upload to disk with a hard cap; avoid buffering 200 MB in RAM."""
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in SUPPORTED_VIDEO_FORMATS:
        raise HTTPException(status_code=415, detail="Unsupported video format.")
    handle, name = tempfile.mkstemp(suffix=suffix, prefix="melora-video-in-")
    os.close(handle)
    path = Path(name)
    total = 0
    try:
        with path.open("wb") as destination:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 200 MB upload limit.")
                destination.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise

async def _save_audio(upload: UploadFile) -> Path:
    return await _save_upload(upload, SUPPORTED_FORMATS, MAX_UPLOAD_BYTES)


def _audio_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "melora-audio-engine", "version": app.version, "build": os.getenv("RENDER_GIT_COMMIT", "unknown")[:12]}


@app.get("/v1/ai/status")
async def ai_status() -> dict:
    """Expose actual installed AI capabilities; never infer AI availability."""
    speech = backend_status()
    music = await music_engine_status()
    return {
        "ai_enabled": bool(speech["available"]),
        "engines": [speech],
        "music_restoration": music,
        "video_ai": {
            "available": bool(music.get("available")),
            "status": "soundtrack_ai_integrated" if music.get("available") else "music_provider_unavailable",
            "engine": "SonicMaster",
            "task": "video_soundtrack_restoration",
            "picture_stream": "copied_without_re-encoding",
            "external_processing": True,
            "note": "Melora extracts the soundtrack, restores it with SonicMaster, and remuxes it with the original video picture.",
            "reason": music.get("reason"),
        },
    }


@app.post("/v1/ai/restore/speech")
async def restore_speech_endpoint(file: UploadFile = File(...)):
    """Neural speech/voice enhancement; not intended for full music mixes."""
    source = await _save_audio(file)
    output = Path(tempfile.gettempdir()) / f"melora-ai-speech-{uuid4().hex}.wav"
    try:
        report = await run_in_threadpool(restore_speech, source, output)
        return FileResponse(
            output,
            media_type="audio/wav",
            filename="melora-ai-speech-enhanced.wav",
            background=BackgroundTask(output.unlink, missing_ok=True),
            headers={
                "X-Melora-Operation": report["operation"],
                "X-Melora-Classification": report["classification"],
                "X-Melora-Engine": report["engine"],
            },
        )
    except (ValueError, RuntimeError) as exc:
        output.unlink(missing_ok=True)
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)




@app.post("/v1/ai/restore/music")
async def restore_music_endpoint(
    file: UploadFile = File(...),
    prompt: str = DEFAULT_PROMPT,
):
    """Restore a complete music mix through Melora's authenticated GPU worker."""
    # Fail closed before persisting or forwarding the upload when the provider is unavailable.
    provider_status = await music_engine_status()
    if not provider_status.get("available"):
        raise HTTPException(
            status_code=503,
            detail=provider_status.get("reason") or "Full-mix music AI is unavailable.",
        )
    source = await _save_audio(file)
    output = Path(tempfile.gettempdir()) / f"melora-ai-music-{uuid4().hex}.wav"
    try:
        audio_bytes, content_type, report = await restore_full_mix(
            source, file.filename or "music.wav", prompt, provider_status=provider_status
        )
        output.write_bytes(audio_bytes)
        extension = ".flac" if content_type == "audio/flac" else ".wav"
        output_path = output.with_suffix(extension)
        if output_path != output:
            output.replace(output_path)
            output = output_path
        return FileResponse(
            output,
            media_type=content_type,
            filename=f"melora-ai-music-restored{extension}",
            background=BackgroundTask(output.unlink, missing_ok=True),
            headers={
                "X-Melora-Operation": "full_mix_music_restoration",
                "X-Melora-Classification": report["classification"],
                "X-Melora-Engine": report["engine"],
                "X-Melora-Model-Revision": str(report.get("model_revision", "provider-unspecified")),
                "X-Melora-Sample-Rate": str(report.get("sample_rate_hz", "provider-unspecified")),
                "X-Melora-Channels": str(report.get("channels", "provider-unspecified")),
                "X-Melora-Provider": str(report.get("provider", "private_worker")),
                "X-Melora-External-Processing": str(report.get("external_processing", False)).lower(),
            },
        )
    except RuntimeError as exc:
        output.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        source.unlink(missing_ok=True)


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
            output,
            media_type="audio/wav",
            filename="melora-level-adjusted.wav",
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
            source,
            output,
            noise_profile_seconds=noise_profile_seconds,
            reduction_db=reduction_db,
        )
        return FileResponse(
            output,
            media_type="audio/wav",
            filename="melora-noise-reduced.wav",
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
    original_file: UploadFile = File(...),
    processed_file: UploadFile = File(...),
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


@app.post("/v1/video/upload-sessions")
async def create_video_upload_session(payload: dict):
    """Create a disk-backed upload session for chunked large video transfer."""
    filename = str(payload.get("filename", ""))
    try:
        expected_size = int(payload.get("size", 0))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="A valid file size is required.")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_FORMATS:
        raise HTTPException(status_code=415, detail="Unsupported video format.")
    if expected_size <= 0 or expected_size > MAX_CHUNKED_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Videos must be between 1 byte and 200 MB.")
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    import time
    cutoff = time.time() - UPLOAD_SESSION_TTL_SECONDS
    for stale in UPLOAD_ROOT.iterdir():
        manifest = stale / "manifest.json"
        try:
            if stale.is_dir() and manifest.stat().st_mtime < cutoff:
                shutil.rmtree(stale, ignore_errors=True)
        except OSError:
            continue
    session_id = str(uuid4())
    folder = UPLOAD_ROOT / session_id
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "manifest.json").write_text(
        json.dumps({"filename": Path(filename).name, "size": expected_size, "suffix": suffix}),
        encoding="utf-8",
    )
    return {"session_id": session_id, "chunk_size": MAX_VIDEO_CHUNK_BYTES, "max_size": MAX_CHUNKED_VIDEO_BYTES}


@app.post("/v1/video/upload-sessions/{session_id}/chunks/{chunk_index}")
async def upload_video_chunk(session_id: str, chunk_index: int, file: UploadFile = File(...)):
    """Store one bounded chunk on disk; chunks are never accumulated in RAM."""
    try:
        safe_id = str(UUID(session_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid upload session.")
    folder = UPLOAD_ROOT / safe_id
    if chunk_index < 0:
        raise HTTPException(status_code=404, detail="Upload session or chunk not found.")
    manifest = _read_upload_manifest(folder)
    chunk_count = (manifest["size"] + MAX_VIDEO_CHUNK_BYTES - 1) // MAX_VIDEO_CHUNK_BYTES
    if chunk_index >= chunk_count:
        raise HTTPException(status_code=400, detail="Chunk index is outside the declared file.")
    expected_chunk_size = min(
        MAX_VIDEO_CHUNK_BYTES, manifest["size"] - chunk_index * MAX_VIDEO_CHUNK_BYTES
    )
    data = await file.read(MAX_VIDEO_CHUNK_BYTES + 1)
    if len(data) != expected_chunk_size:
        raise HTTPException(status_code=400, detail="Chunk size does not match the expected part size.")
    part = folder / f"{chunk_index:06d}.part"
    part.write_bytes(data)
    return {"uploaded": True, "chunk_index": chunk_index, "bytes": len(data)}


@app.delete("/v1/video/upload-sessions/{session_id}")
async def cancel_video_upload_session(session_id: str):
    """Explicitly discard an unfinished upload and all of its temporary chunks."""
    try:
        safe_id = str(UUID(session_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid upload session.")
    folder = UPLOAD_ROOT / safe_id
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Upload session not found.")
    shutil.rmtree(folder, ignore_errors=True)
    return {"deleted": True}


@app.post("/v1/video/upload-sessions/{session_id}/complete")
async def complete_video_upload_session(session_id: str, total_chunks: int):
    """Assemble chunks on disk, then restore video audio using FFmpeg streaming."""
    try:
        safe_id = str(UUID(session_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid upload session.")
    folder = UPLOAD_ROOT / safe_id
    if total_chunks < 1 or total_chunks > 110:
        raise HTTPException(status_code=400, detail="Invalid number of upload chunks.")
    manifest = _read_upload_manifest(folder)
    expected_total_chunks = (manifest["size"] + MAX_VIDEO_CHUNK_BYTES - 1) // MAX_VIDEO_CHUNK_BYTES
    if total_chunks != expected_total_chunks:
        raise HTTPException(status_code=400, detail="Chunk count does not match the declared upload size.")
    source = folder / f"source{manifest['suffix']}"
    written = 0
    try:
        with source.open("wb") as assembled:
            for index in range(total_chunks):
                part = folder / f"{index:06d}.part"
                if not part.is_file():
                    raise HTTPException(status_code=400, detail=f"Upload chunk {index + 1} is missing.")
                chunk_size = part.stat().st_size
                expected_part_size = min(
                    MAX_VIDEO_CHUNK_BYTES,
                    manifest["size"] - index * MAX_VIDEO_CHUNK_BYTES,
                )
                if chunk_size != expected_part_size:
                    raise HTTPException(status_code=400, detail=f"Upload chunk {index + 1} has an invalid size.")
                written += chunk_size
                if written > manifest["size"] or written > MAX_CHUNKED_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded data exceeds the declared file size.")
                with part.open("rb") as chunk:
                    shutil.copyfileobj(chunk, assembled, length=1024 * 1024)
                part.unlink(missing_ok=True)
        if written != manifest["size"]:
            raise HTTPException(status_code=400, detail="Uploaded file size does not match the original.")
        output = folder / "melora-video-restored.mp4"
        report = restore_video_audio(source, output, folder)
        return FileResponse(
            output, media_type="video/mp4", filename="melora-video-restored.mp4",
            background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True),
            headers={
                "X-Melora-Operation": report["operation"],
                "X-Melora-Classification": report["classification"],
                "X-Melora-Video-Stream": report["video_stream"],
            },
        )
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except (ValueError, RuntimeError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise _audio_error(exc) from exc


@app.post("/v1/video/restore-audio")
async def restore_video(
    file: UploadFile = File(...),
    noise_profile_seconds: float = 0.5,
    reduction_db: float = 6.0,
):
    """Experimental video workflow: process soundtrack and copy original video stream."""
    source = await _save_video_upload(file)
    work_dir = Path(tempfile.gettempdir()) / f"melora-video-{uuid4().hex}"
    work_dir.mkdir(parents=True, exist_ok=True)
    output = work_dir / "melora-video-restored.mp4"
    try:
        report = restore_video_audio(
            source,
            output,
            work_dir,
            noise_profile_seconds=noise_profile_seconds,
            reduction_db=reduction_db,
        )
        return FileResponse(
            output,
            media_type="video/mp4",
            filename="melora-video-restored.mp4",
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


@app.post("/v1/ai/restore/video")
async def restore_video_with_ai(file: UploadFile = File(...), prompt: str = DEFAULT_PROMPT):
    """Restore a video's soundtrack with SonicMaster and preserve its original picture."""
    provider_status = await music_engine_status()
    if not provider_status.get("available"):
        raise HTTPException(status_code=503, detail=provider_status.get("reason") or "SonicMaster is unavailable.")
    source = await _save_video_upload(file)
    work_dir = Path(tempfile.gettempdir()) / f"melora-video-ai-{uuid4().hex}"
    work_dir.mkdir(parents=True, exist_ok=True)
    extracted = work_dir / "extracted-audio.wav"
    restored = work_dir / "restored-audio.wav"
    output = work_dir / "melora-ai-video-restored.mp4"
    try:
        def extract_audio():
            import subprocess
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", str(source), "-map", "0:a:0", "-vn",
                 "-ac", "2", "-ar", "48000", "-c:a", "pcm_s24le", str(extracted)],
                capture_output=True, text=True, timeout=900, check=False,
            )
            if result.returncode:
                raise RuntimeError((result.stderr or "Could not extract the video's audio.")[-1200:])
        await run_in_threadpool(extract_audio)
        audio_bytes, _, report = await restore_full_mix(
            extracted, f"{Path(file.filename or 'video').stem}.wav",
            prompt, provider_status=provider_status,
        )
        restored.write_bytes(audio_bytes)
        def mux_video():
            import subprocess
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", str(source), "-i", str(restored),
                 "-map", "0:v?", "-map", "1:a:0", "-c:v", "copy",
                 "-c:a", "aac", "-b:a", "192k", "-map_metadata", "0",
                 "-movflags", "+faststart", str(output)],
                capture_output=True, text=True, timeout=1800, check=False,
            )
            if result.returncode:
                raise RuntimeError((result.stderr or "Could not combine restored audio and video.")[-1200:])
        await run_in_threadpool(mux_video)
        return FileResponse(
            output, media_type="video/mp4", filename="melora-ai-video-restored.mp4",
            background=BackgroundTask(shutil.rmtree, work_dir, ignore_errors=True),
            headers={
                "X-Melora-Operation": "sonicmaster_ai_video_soundtrack_restoration",
                "X-Melora-Classification": "neural_ai_inference",
                "X-Melora-Video-Stream": "copied_without_re-encoding",
                "X-Melora-Engine": str(report.get("engine", "SonicMaster")),
                "X-Melora-Provider": str(report.get("provider", "huggingface_public_zerogpu_demo")),
                "X-Melora-External-Processing": str(report.get("external_processing", True)).lower(),
            },
        )
    except (ValueError, RuntimeError, OSError) as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise _audio_error(exc) from exc
    finally:
        source.unlink(missing_ok=True)

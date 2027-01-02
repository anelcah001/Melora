"""Provider-neutral bridge to Melora's separately hosted full-mix music AI worker.

The main Render API remains lightweight. A SonicMaster-compatible GPU worker is
configured explicitly with MELORA_MUSIC_AI_URL and MELORA_MUSIC_AI_TOKEN.
No audio is sent anywhere when the worker is not configured.
"""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

import httpx

MODEL_NAME = "SonicMaster"
MAX_WORKER_OUTPUT_BYTES = 150 * 1024 * 1024
DEFAULT_PROMPT = (
    "Restore the full music mix naturally. Reduce recording artefacts while "
    "preserving the original instruments, vocals, bass, drums, transients, "
    "stereo image, musical balance and performance. Do not remix or invent parts."
)


def _worker_settings() -> tuple[str, str] | None:
    base_url = os.getenv("MELORA_MUSIC_AI_URL", "").strip().rstrip("/")
    token = os.getenv("MELORA_MUSIC_AI_TOKEN", "").strip()
    if not base_url or not token:
        return None
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        return None
    return base_url, token


async def music_engine_status() -> dict:
    """Return ready only when the configured worker confirms loaded model weights."""
    settings = _worker_settings()
    if settings is None:
        return {
            "available": False,
            "engine": MODEL_NAME,
            "model": MODEL_NAME,
            "task": "full_mix_music_restoration",
            "status": "worker_not_configured",
            "reason": (
                "The dedicated GPU worker is not configured. The existing Render "
                "service does not have the compute needed to host this model."
            ),
            "configuration_required": ["MELORA_MUSIC_AI_URL", "MELORA_MUSIC_AI_TOKEN"],
        }
    base_url, token = settings
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=3.0)) as client:
            response = await client.get(
                f"{base_url}/health",
                headers={"Authorization": f"Bearer {token}"},
            )
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError):
        return {
            "available": False,
            "engine": MODEL_NAME,
            "model": MODEL_NAME,
            "task": "full_mix_music_restoration",
            "status": "worker_unreachable",
            "reason": "The configured music worker did not return a valid health response.",
        }
    ready = (
        payload.get("status") == "ok"
        and payload.get("engine") == "sonicmaster"
        and payload.get("model_loaded") is True
    )
    return {
        "available": ready,
        "engine": MODEL_NAME,
        "model": payload.get("model", MODEL_NAME),
        "task": "full_mix_music_restoration",
        "status": "ready" if ready else "model_loading_or_unavailable",
        "device": payload.get("device"),
        "sample_rate_hz": 44100,
        "channels": 2,
        "max_chunk_seconds": 30,
        "classification": "neural_ai_inference",
        "reason": None if ready else "The worker is reachable but has not confirmed loaded model weights.",
    }


async def restore_full_mix(
    input_path: str | Path,
    filename: str,
    prompt: str = DEFAULT_PROMPT,
) -> tuple[bytes, str, dict]:
    """Send one source mix to the configured authenticated GPU worker."""
    status = await music_engine_status()
    if not status["available"]:
        raise RuntimeError(status.get("reason") or "Full-mix music AI is unavailable.")
    settings = _worker_settings()
    if settings is None:  # Defensive: environment may change between status and request.
        raise RuntimeError("Full-mix music AI worker is not configured.")
    base_url, token = settings
    path = Path(input_path)
    timeout = httpx.Timeout(1800.0, connect=10.0, write=120.0, read=1800.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            with path.open("rb") as audio_file:
                response = await client.post(
                    f"{base_url}/v1/restore",
                    headers={"Authorization": f"Bearer {token}"},
                    files={"file": (Path(filename).name, audio_file, "application/octet-stream")},
                    data={"prompt": prompt[:500], "num_inference_steps": "10"},
                )
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:500]
        raise RuntimeError(f"Music AI worker rejected the request: {detail}") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Music AI worker request failed: {type(exc).__name__}.") from exc

    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in {"audio/wav", "audio/x-wav", "audio/flac"}:
        raise RuntimeError("Music AI worker returned an unsupported output format.")
    output = response.content
    if not output or len(output) > MAX_WORKER_OUTPUT_BYTES:
        raise RuntimeError("Music AI worker returned an empty or oversized output.")
    report = {
        "engine": MODEL_NAME,
        "classification": "neural_ai_inference",
        "task": "full_mix_music_restoration",
        "model_revision": response.headers.get("x-model-revision", "worker-reported-unspecified"),
        "sample_rate_hz": response.headers.get("x-sample-rate-hz", "44100"),
        "channels": response.headers.get("x-audio-channels", "2"),
    }
    return output, content_type, report

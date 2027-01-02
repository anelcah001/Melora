"""Full-mix SonicMaster bridge via the official public Hugging Face ZeroGPU demo.

The demo is operated by AMAAI Lab, not Melora. When a user explicitly starts
AI music restoration, their uploaded audio is transferred to that public Space.
Do not silently use this provider for private or sensitive recordings.
"""
from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

MODEL_NAME = "SonicMaster"
SPACE_ID = "amaai-lab/SonicMaster"
SPACE_API = "https://huggingface.co/api/spaces/amaai-lab/SonicMaster"
SPACE_HOST = "https://amaai-lab-sonicmaster.hf.space"
SPACE_REVISION = "0a646b0ade90dc0e48dbe22ad753516b88882f68"
MAX_WORKER_OUTPUT_BYTES = 150 * 1024 * 1024
DEFAULT_PROMPT = (
    "Restore the full music mix naturally. Reduce recording artefacts while "
    "preserving the original instruments, vocals, bass, drums, transients, "
    "stereo image, musical balance and performance. Do not remix or invent parts."
)


def _worker_settings() -> tuple[str, str] | None:
    """Optional private worker override; never accept non-HTTPS endpoints."""
    base_url = os.getenv("MELORA_MUSIC_AI_URL", "").strip().rstrip("/")
    token = os.getenv("MELORA_MUSIC_AI_TOKEN", "").strip()
    if not base_url or not token:
        return None
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        return None
    return base_url, token


async def music_engine_status() -> dict:
    """Report public demo availability separately from model-weight readiness."""
    settings = _worker_settings()
    if settings is not None:
        base_url, token = settings
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=3.0)) as client:
                response = await client.get(
                    f"{base_url}/health",
                    headers={"Authorization": f"Bearer {token}"},
                )
                response.raise_for_status()
                payload = response.json()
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
                "provider": "private_worker",
                "classification": "neural_ai_inference",
                "reason": None if ready else "The private worker has not confirmed loaded model weights.",
            }
        except (httpx.HTTPError, ValueError):
            return {
                "available": False, "engine": MODEL_NAME,
                "task": "full_mix_music_restoration", "status": "worker_unreachable",
                "reason": "The configured private music worker did not return a valid health response.",
            }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=3.0)) as client:
            response = await client.get(SPACE_API)
            response.raise_for_status()
            payload = response.json()
        runtime = payload.get("runtime") or {}
        running = runtime.get("stage") == "RUNNING"
        domain_ready = any(
            item.get("domain") == "amaai-lab-sonicmaster.hf.space"
            and item.get("stage") == "READY"
            for item in runtime.get("domains", [])
        )
        available = bool(running and domain_ready and not payload.get("disabled", False))
        return {
            "available": available,
            "engine": MODEL_NAME,
            "model": MODEL_NAME,
            "task": "full_mix_music_restoration",
            "status": "demo_running_model_loads_on_first_request" if available else "public_demo_sleeping_or_unavailable",
            "provider": "huggingface_public_zerogpu_demo",
            "provider_url": "https://huggingface.co/spaces/amaai-lab/SonicMaster",
            "space_revision": runtime.get("sha") or payload.get("sha") or SPACE_REVISION,
            "hardware": (runtime.get("hardware") or {}).get("current"),
            "model_weights_loaded": None,
            "classification": "neural_ai_inference",
            "external_processing": True,
            "privacy_notice": "Audio is uploaded to the public Hugging Face SonicMaster Space for processing.",
            "reason": None if available else "The public SonicMaster demo is sleeping or unavailable.",
        }
    except (httpx.HTTPError, ValueError):
        return {
            "available": False,
            "engine": MODEL_NAME,
            "task": "full_mix_music_restoration",
            "status": "public_demo_status_unavailable",
            "provider": "huggingface_public_zerogpu_demo",
            "reason": "Could not verify the public SonicMaster demo status.",
        }


def _restore_via_public_space(input_path: str | Path, prompt: str, model_revision: str = SPACE_REVISION) -> tuple[bytes, str, dict]:
    """Blocking Gradio client call, run in a worker thread by the async wrapper."""
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise RuntimeError("The Gradio client dependency is not installed.") from exc

    source = Path(input_path)
    try:
        client = Client(SPACE_ID, verbose=False, download_files=tempfile.gettempdir())
        result = client.predict(
            audio_path=handle_file(str(source)),
            prompt=(prompt or DEFAULT_PROMPT)[:500],
            api_name="/enhance_audio_ui",
        )
    except Exception as exc:
        raise RuntimeError(f"The public SonicMaster demo failed: {type(exc).__name__}.") from exc

    if not isinstance(result, (tuple, list)) or len(result) < 1:
        raise RuntimeError("SonicMaster returned an unexpected result.")
    audio_result = result[0]
    message = str(result[1])[:500] if len(result) > 1 else ""
    if not audio_result:
        raise RuntimeError(message or "SonicMaster did not produce an output file.")

    downloaded_output = False
    if isinstance(audio_result, dict):
        output_value = audio_result.get("path")
        output_url = audio_result.get("url")
    elif isinstance(audio_result, (tuple, list)) and len(audio_result) == 2:
        # Some Gradio versions represent audio as (sample_rate, numpy array).
        import numpy as np
        import soundfile as sf
        sample_rate, samples = audio_result
        fd, output_name = tempfile.mkstemp(suffix=".wav", prefix="melora-sonicmaster-")
        os.close(fd)
        sf.write(output_name, np.asarray(samples), int(sample_rate))
        output_value = output_name
        output_url = None
        downloaded_output = True
    elif getattr(audio_result, "path", None):
        output_value = audio_result.path
        output_url = getattr(audio_result, "url", None)
    else:
        output_value = audio_result
        output_url = None

    if isinstance(output_value, str) and output_value.startswith(("http://", "https://")):
        output_url, output_value = output_value, None
    output_path = Path(output_value) if isinstance(output_value, (str, Path)) else None
    if output_path is None or not output_path.is_file():
        # Gradio sometimes returns a URL instead of a local cached filepath.
        # Restrict downloads to Hugging Face hosts to avoid arbitrary URL fetches.
        from urllib.parse import urlparse
        parsed = urlparse(str(output_url or ""))
        host = (parsed.hostname or "").lower()
        allowed_host = host == "huggingface.co" or host.endswith(".hf.space") or host.endswith(".hf.co")
        if parsed.scheme != "https" or not allowed_host:
            raise RuntimeError("SonicMaster output file was not available for download.")
        fd, output_name = tempfile.mkstemp(suffix=".wav", prefix="melora-sonicmaster-")
        os.close(fd)
        output_path = Path(output_name)
        downloaded_output = True
        try:
            with httpx.stream("GET", str(output_url), timeout=httpx.Timeout(90.0, connect=10.0)) as response:
                response.raise_for_status()
                written = 0
                with output_path.open("wb") as destination:
                    for chunk in response.iter_bytes(1024 * 1024):
                        written += len(chunk)
                        if written > MAX_WORKER_OUTPUT_BYTES:
                            raise RuntimeError("SonicMaster returned an oversized audio file.")
                        destination.write(chunk)
        except Exception:
            output_path.unlink(missing_ok=True)
            raise
    if not output_path.is_file():
        raise RuntimeError("SonicMaster output file was not available for download.")
    try:
        size = output_path.stat().st_size
        if size <= 44 or size > MAX_WORKER_OUTPUT_BYTES:
            raise RuntimeError("SonicMaster returned an empty or oversized audio file.")
        import soundfile as sf
        try:
            audio_info = sf.info(str(output_path))
        except (RuntimeError, OSError) as exc:
            raise RuntimeError("SonicMaster output is not a readable audio file.") from exc
        if audio_info.frames <= 0 or audio_info.samplerate <= 0 or audio_info.channels <= 0:
            raise RuntimeError("SonicMaster returned invalid audio metadata.")
        data = output_path.read_bytes()
        report = {
            "engine": MODEL_NAME,
            "classification": "neural_ai_inference",
            "task": "full_mix_music_restoration",
            "model_revision": model_revision,
            "sample_rate_hz": audio_info.samplerate,
            "channels": audio_info.channels,
            "provider": "huggingface_public_zerogpu_demo",
            "provider_message": message,
            "external_processing": True,
        }
        return data, "audio/wav", report
    finally:
        # Gradio downloads and tuple-converted results are temporary; remove them
        # after reading so repeated restorations do not fill the service disk.
        try:
            temp_root = Path(tempfile.gettempdir()).resolve()
            resolved_output = output_path.resolve()
            resolved_source = source.resolve()
            if resolved_output != resolved_source and resolved_output.is_relative_to(temp_root) and (downloaded_output or output_path.name.startswith("tmp")):
                output_path.unlink(missing_ok=True)
        except (OSError, RuntimeError):
            pass


async def restore_full_mix(
    input_path: str | Path,
    filename: str,
    prompt: str = DEFAULT_PROMPT,
) -> tuple[bytes, str, dict]:
    """Restore a full mix using the authorized public demo or private worker override."""
    status = await music_engine_status()
    if not status["available"]:
        raise RuntimeError(status.get("reason") or "Full-mix music AI is unavailable.")

    if status.get("provider") == "huggingface_public_zerogpu_demo":
        return await asyncio.to_thread(_restore_via_public_space, input_path, prompt, status.get("space_revision") or SPACE_REVISION)

    settings = _worker_settings()
    if settings is None:
        raise RuntimeError("Private music AI worker configuration disappeared.")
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
        "provider": "private_worker",
        "sample_rate_hz": response.headers.get("x-sample-rate-hz", "44100"),
        "channels": response.headers.get("x-audio-channels", "2"),
        "external_processing": False,
    }
    return output, content_type, report

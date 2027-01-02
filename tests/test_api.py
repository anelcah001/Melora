from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from melora_api.main import app

client = TestClient(app)


def _make_upload(path: Path) -> tuple[str, bytes, str]:
    sr = 16000
    rng = np.random.default_rng(19)
    noise = rng.normal(0, 0.02, int(sr * 0.25))
    t = np.arange(int(sr * 0.75)) / sr
    signal = 0.15 * np.sin(2 * np.pi * 330 * t)
    samples = np.concatenate([noise, signal + rng.normal(0, 0.02, len(t))])
    sf.write(path, samples.astype(np.float32), sr, subtype="PCM_16")
    return path.name, path.read_bytes(), "audio/wav"


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "melora-audio-engine"
    assert "build" in response.json()


def test_ai_status_reports_installed_capabilities_without_claiming_music_ai(monkeypatch) -> None:
    async def unavailable():
        return {"available": False, "status": "public_demo_status_unavailable", "task": "full_mix_music_restoration"}
    monkeypatch.setattr("melora_api.main.music_engine_status", unavailable)
    response = client.get("/v1/ai/status")
    assert response.status_code == 200
    payload = response.json()
    assert "ai_enabled" in payload
    assert payload["engines"][0]["task"] == "speech_enhancement"
    assert payload["music_restoration"]["available"] is False
    assert payload["music_restoration"]["status"] == "public_demo_status_unavailable"
    assert payload["music_restoration"]["task"] == "full_mix_music_restoration"
    assert payload["video_ai"]["available"] is False




def test_music_ai_endpoint_fails_closed_when_demo_is_unavailable(tmp_path: Path, monkeypatch) -> None:
    async def unavailable():
        return {"available": False, "status": "public_demo_status_unavailable", "reason": "demo offline"}
    monkeypatch.setattr("melora_api.main.music_engine_status", unavailable)
    name, content, mime = _make_upload(tmp_path / "music.wav")
    response = client.post(
        "/v1/ai/restore/music",
        files={"file": (name, content, mime)},
    )
    assert response.status_code == 503
    assert "demo offline" in response.json()["detail"].lower()


def test_ai_speech_endpoint_rejects_unsupported_extension() -> None:
    response = client.post(
        "/v1/ai/restore/speech",
        files={"file": ("voice.mp3", b"not-audio", "audio/mpeg")},
    )
    assert response.status_code == 415


def test_analyze_endpoint_accepts_wav(tmp_path: Path) -> None:
    name, content, mime = _make_upload(tmp_path / "input.wav")
    response = client.post("/v1/analyze", files={"file": (name, content, mime)})
    assert response.status_code == 200
    analysis = response.json()["analysis"]
    assert analysis["sample_rate"] == 16000
    assert analysis["channels"] == 1


def test_noise_endpoint_returns_wav_and_method_disclosure(tmp_path: Path) -> None:
    name, content, mime = _make_upload(tmp_path / "input.wav")
    response = client.post(
        "/v1/restore/noise?noise_profile_seconds=0.25&reduction_db=8",
        files={"file": (name, content, mime)},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.headers["x-melora-method"] == "soft_stft_spectral_gate"
    assert response.headers["x-melora-classification"] == "experimental_dsp_not_ai_restoration"
    assert len(response.content) > 44


def test_upload_rejects_unsupported_extension() -> None:
    response = client.post(
        "/v1/analyze",
        files={"file": ("track.mp3", b"not-audio", "audio/mpeg")},
    )
    assert response.status_code == 415


def test_compare_endpoint_reports_metrics_without_quality_score(tmp_path: Path) -> None:
    name_a, content_a, mime = _make_upload(tmp_path / "original.wav")
    name_b, content_b, _ = _make_upload(tmp_path / "processed.wav")
    response = client.post(
        "/v1/compare",
        files={
            "original_file": (name_a, content_a, mime),
            "processed_file": (name_b, content_b, mime),
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["comparison_type"] == "measured_signal_metrics"
    assert result["quality_score"] is None
    assert "peak_db" in result["changes"]



def test_studio_homepage_is_served() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "melora" in response.text.lower()


def test_video_endpoint_rejects_unsupported_extension() -> None:
    response = client.post(
        "/v1/video/restore-audio",
        files={"file": ("clip.avi", b"not-video", "video/x-msvideo")},
    )
    assert response.status_code == 415


def test_studio_route_serves_web_interface() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Melora Studio" in response.text
    assert "data-t=" in response.text


def test_chunked_video_upload_session_accepts_metadata_and_chunk(tmp_path: Path) -> None:
    response = client.post(
        "/v1/video/upload-sessions",
        json={"filename": "clip.mp4", "size": 1024},
    )
    assert response.status_code == 200
    assert response.json()["max_size"] == 200 * 1024 * 1024
    assert response.json()["chunk_size"] == 5 * 1024 * 1024
    session_id = response.json()["session_id"]
    chunk = client.post(
        f"/v1/video/upload-sessions/{session_id}/chunks/0",
        files={"file": ("chunk.part", b"x" * 1024, "application/octet-stream")},
    )
    assert chunk.status_code == 200
    assert chunk.json()["uploaded"] is True


def test_chunked_video_upload_limit_is_200_mb() -> None:
    from melora_api.main import MAX_CHUNKED_VIDEO_BYTES

    assert MAX_CHUNKED_VIDEO_BYTES == 200 * 1024 * 1024


def test_chunked_video_upload_rejects_oversized_declaration() -> None:
    response = client.post(
        "/v1/video/upload-sessions",
        json={"filename": "clip.mp4", "size": 600 * 1024 * 1024},
    )
    assert response.status_code == 413


def test_chunked_video_upload_detects_missing_chunk() -> None:
    response = client.post(
        "/v1/video/upload-sessions",
        json={"filename": "clip.mp4", "size": 1024},
    )
    assert response.status_code == 200
    session_id = response.json()["session_id"]
    complete = client.post(
        f"/v1/video/upload-sessions/{session_id}/complete?total_chunks=1"
    )
    assert complete.status_code == 400
    assert "missing" in complete.json()["detail"].lower()


def test_direct_video_upload_streams_and_restores_without_chunk_session(tmp_path, monkeypatch) -> None:
    from melora_api import main
    captured = {}
    def fake_restore(source, output, work_dir, **kwargs):
        captured["source"] = source.read_bytes()
        output.write_bytes(b"restored-video")
        return {"operation": "video_audio_restoration", "classification": "test", "video_stream": "copied"}
    monkeypatch.setattr(main, "restore_video_audio", fake_restore)
    monkeypatch.setattr(main, "MAX_VIDEO_BYTES", 1024)
    response = client.post(
        "/v1/video/restore-audio",
        files={"file": ("clip.mp4", b"video-payload", "video/mp4")},
    )
    assert response.status_code == 200
    assert response.content == b"restored-video"
    assert captured["source"] == b"video-payload"
    assert response.headers["x-melora-video-stream"] == "copied"

def test_direct_video_upload_enforces_streamed_size_limit(monkeypatch) -> None:
    from melora_api import main
    monkeypatch.setattr(main, "MAX_VIDEO_BYTES", 4)
    response = client.post(
        "/v1/video/restore-audio",
        files={"file": ("clip.mp4", b"12345", "video/mp4")},
    )
    assert response.status_code == 413
    assert "200 mb" in response.json()["detail"].lower()

def test_security_headers_are_set_on_api_responses() -> None:
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"


def test_chunked_upload_rejects_wrong_total_chunk_count() -> None:
    response = client.post(
        "/v1/video/upload-sessions",
        json={"filename": "clip.mp4", "size": 1024},
    )
    assert response.status_code == 200
    session_id = response.json()["session_id"]
    complete = client.post(
        f"/v1/video/upload-sessions/{session_id}/complete?total_chunks=2"
    )
    assert complete.status_code == 400
    assert "chunk count" in complete.json()["detail"].lower()


def test_chunked_video_upload_session_expires() -> None:
    import os
    import time
    from melora_api.main import UPLOAD_ROOT, UPLOAD_SESSION_TTL_SECONDS

    response = client.post(
        "/v1/video/upload-sessions",
        json={"filename": "clip.mp4", "size": 1024},
    )
    session_id = response.json()["session_id"]
    manifest = UPLOAD_ROOT / session_id / "manifest.json"
    old_time = time.time() - UPLOAD_SESSION_TTL_SECONDS - 10
    os.utime(manifest, (old_time, old_time))
    chunk = client.post(
        f"/v1/video/upload-sessions/{session_id}/chunks/0",
        files={"file": ("chunk.part", b"x" * 1024, "application/octet-stream")},
    )
    assert chunk.status_code == 410
    assert not (UPLOAD_ROOT / session_id).exists()


def test_chunked_video_upload_can_be_cancelled() -> None:
    from melora_api.main import UPLOAD_ROOT

    response = client.post(
        "/v1/video/upload-sessions",
        json={"filename": "clip.mp4", "size": 1024},
    )
    session_id = response.json()["session_id"]
    folder = UPLOAD_ROOT / session_id
    assert folder.exists()
    cancelled = client.delete(f"/v1/video/upload-sessions/{session_id}")
    assert cancelled.status_code == 200
    assert cancelled.json()["deleted"] is True
    assert not folder.exists()

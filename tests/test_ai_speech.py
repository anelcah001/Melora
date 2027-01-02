from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import soundfile as sf

from melora_api import ai_speech


def test_ai_speech_backend_reports_missing_runtime(monkeypatch):
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "deepfilternet_rs":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    status = ai_speech.backend_status()
    assert status["available"] is False
    assert status["task"] == "speech_enhancement"


def test_ai_speech_restoration_uses_hush_model_and_preserves_format(monkeypatch, tmp_path):
    fake_module = ModuleType("deepfilternet_rs")

    class FakeHush:
        sample_rate = 16000
        frame_length = 160

        def push(self, chunk):
            return chunk * 0.5

        def finish(self):
            return np.zeros(0, dtype=np.float32)

        def close(self):
            pass

    fake_module.Hush = FakeHush
    monkeypatch.setitem(sys.modules, "deepfilternet_rs", fake_module)

    source = tmp_path / "voice.wav"
    output = tmp_path / "voice-clean.wav"
    sr = 16000
    samples = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    sf.write(source, samples, sr)

    report = ai_speech.restore_speech(source, output)
    restored, restored_sr = sf.read(output, dtype="float32")

    assert report["classification"] == "neural_ai_inference"
    assert report["source_modified"] is False
    assert restored_sr == sr
    assert restored.shape == samples.shape
    assert sf.info(output).subtype == "PCM_24"
    assert source.exists()


def test_bundled_hush_model_smoke(tmp_path):
    try:
        from deepfilternet_rs import Hush
        assert Hush is not None
    except ImportError:
        return

    source = tmp_path / "voice-smoke.wav"
    output = tmp_path / "voice-smoke-clean.wav"
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    voice_like = (0.12 * np.sin(2 * np.pi * 180 * t) + 0.015 * np.sin(2 * np.pi * 700 * t))
    sf.write(source, voice_like.astype(np.float32), sr)

    report = ai_speech.restore_speech(source, output)
    restored, restored_sr = sf.read(output, dtype="float32")
    assert report["engine"] == "DeepFilterNet-RS / Hush"
    assert restored_sr == sr
    assert len(restored) == len(voice_like)
    assert np.isfinite(restored).all()

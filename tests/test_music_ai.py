from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import soundfile as sf

from melora_api.music_ai import _restore_via_public_space


def test_public_space_audio_result_is_downloaded_and_validated(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.wav"
    output = tmp_path / "restored.wav"
    sf.write(source, np.zeros(8000, dtype=np.float32), 16000)
    sf.write(output, np.zeros(8000, dtype=np.float32), 16000)

    class FakeClient:
        def __init__(self, space_id, **kwargs):
            assert space_id == "amaai-lab/SonicMaster"
            assert kwargs["download_files"]
        def predict(self, **kwargs):
            assert kwargs["api_name"] == "/enhance_audio_ui"
            return {"path": str(output)}, "processed"

    fake_module = SimpleNamespace(
        Client=FakeClient,
        handle_file=lambda path: path,
    )
    monkeypatch.setitem(sys.modules, "gradio_client", fake_module)

    data, mime, report = _restore_via_public_space(source, "restore naturally", "revision-test")

    assert data[:4] == b"RIFF"
    assert mime == "audio/wav"
    assert report["model_revision"] == "revision-test"
    assert report["sample_rate_hz"] == 16000
    assert report["channels"] == 1
    assert report["external_processing"] is True
    assert source.is_file()
    assert not output.exists()


def test_public_space_numpy_audio_result_is_converted_to_wav(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.wav"
    sf.write(source, np.zeros(8000, dtype=np.float32), 16000)

    class FakeClient:
        def __init__(self, space_id, **kwargs):
            pass
        def predict(self, **kwargs):
            samples = (0.05 * np.sin(2 * np.pi * 220 * np.arange(8000) / 16000)).astype(np.float32)
            return (16000, samples), "processed"

    fake_module = SimpleNamespace(Client=FakeClient, handle_file=lambda path: path)
    monkeypatch.setitem(sys.modules, "gradio_client", fake_module)

    data, mime, report = _restore_via_public_space(source, "restore naturally", "revision-numpy")

    assert data[:4] == b"RIFF"
    assert mime == "audio/wav"
    assert report["model_revision"] == "revision-numpy"
    assert report["sample_rate_hz"] == 16000
    assert report["channels"] == 1
    assert source.is_file()



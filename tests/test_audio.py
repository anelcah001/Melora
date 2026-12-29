from pathlib import Path

import numpy as np
import soundfile as sf

from melora_api.audio import analyze_audio, normalize_peak


def make_test_wav(path: Path, amplitude: float = 0.25) -> None:
    sample_rate = 44100
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    samples = amplitude * np.sin(2 * np.pi * 220 * t)
    sf.write(path, samples, sample_rate, subtype="PCM_16")


def test_analysis_reports_basic_audio_properties(tmp_path: Path) -> None:
    source = tmp_path / "tone.wav"
    make_test_wav(source)
    result = analyze_audio(source)

    assert result.sample_rate == 44100
    assert result.channels == 1
    assert result.duration_seconds == 1.0
    assert result.peak_dbfs < 0
    assert result.rms_dbfs < result.peak_dbfs
    assert result.clipped_sample_fraction == 0.0


def test_level_normalization_writes_new_file_and_preserves_source(tmp_path: Path) -> None:
    source = tmp_path / "original.wav"
    output = tmp_path / "adjusted.wav"
    make_test_wav(source, amplitude=0.1)
    original_bytes = source.read_bytes()

    report = normalize_peak(source, output, -1.0)

    assert output.exists()
    assert source.read_bytes() == original_bytes
    assert report["source_modified"] is False
    info = sf.info(output)
    assert info.subtype == "PCM_24"
    assert info.samplerate == 44100


def test_invalid_target_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "original.wav"
    output = tmp_path / "adjusted.wav"
    make_test_wav(source)

    try:
        normalize_peak(source, output, 0.0)
    except ValueError as exc:
        assert "between -12.0 and -0.1" in str(exc)
    else:
        raise AssertionError("Expected invalid target to be rejected.")

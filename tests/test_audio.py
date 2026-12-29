from pathlib import Path

import numpy as np
import soundfile as sf

from melora_api.audio import analyze_audio, diagnose_audio, normalize_peak, reduce_stationary_noise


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
    assert sf.info(output).subtype == "PCM_24"
    assert sf.info(output).samplerate == 44100


def test_invalid_target_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "original.wav"
    make_test_wav(source)
    try:
        normalize_peak(source, tmp_path / "out.wav", 0.0)
    except ValueError as exc:
        assert "between -12.0 and -0.1" in str(exc)
    else:
        raise AssertionError("Expected invalid target to be rejected.")


def test_noise_reduction_preserves_length_channels_and_source(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(7)
    profile = rng.normal(0, 0.025, int(sr * 0.25))
    t = np.arange(int(sr * 0.75)) / sr
    wanted = 0.2 * np.sin(2 * np.pi * 440 * t)
    noisy_tail = wanted + rng.normal(0, 0.025, len(t))
    samples = np.concatenate([profile, noisy_tail]).astype(np.float32)
    source, output = tmp_path / "noisy.wav", tmp_path / "cleaned.wav"
    sf.write(source, samples, sr)
    original = source.read_bytes()

    report = reduce_stationary_noise(source, output, 0.25, 10.0)
    result, result_sr = sf.read(output)
    assert result_sr == sr
    assert len(result) == len(samples)
    assert source.read_bytes() == original
    assert report["source_modified"] is False
    assert sf.info(output).subtype == "PCM_24"


def test_noise_reduction_rejects_profile_longer_than_audio(tmp_path: Path) -> None:
    source = tmp_path / "short.wav"
    make_test_wav(source)
    try:
        reduce_stationary_noise(source, tmp_path / "out.wav", 5.0, 8.0)
    except ValueError as exc:
        assert "longer than the selected noise profile" in str(exc)
    else:
        raise AssertionError("Expected an invalid profile to be rejected.")


def test_analysis_reports_dc_offset_and_mono_stereo_field(tmp_path: Path) -> None:
    source = tmp_path / "offset.wav"
    sr = 8000
    samples = 0.1 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr) + 0.03
    sf.write(source, samples.astype(np.float32), sr)
    result = analyze_audio(source)
    assert abs(result.dc_offset - 0.03) < 0.002
    assert result.crest_factor_db > 0
    assert result.stereo_correlation is None


def test_analysis_reports_stereo_correlation(tmp_path: Path) -> None:
    source = tmp_path / "stereo.wav"
    sr = 8000
    t = np.arange(sr) / sr
    left = 0.2 * np.sin(2 * np.pi * 300 * t)
    right = left.copy()
    sf.write(source, np.column_stack([left, right]).astype(np.float32), sr)
    result = analyze_audio(source)
    assert result.channels == 2
    assert result.stereo_correlation is not None
    assert abs(result.stereo_correlation - 1.0) < 1e-5


def test_diagnostics_flag_dc_offset_without_claiming_restoration(tmp_path: Path) -> None:
    source = tmp_path / "dc.wav"
    sr = 8000
    samples = 0.1 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr) + 0.04
    sf.write(source, samples.astype(np.float32), sr)
    findings = diagnose_audio(analyze_audio(source))
    assert any(item["code"] == "dc_offset" for item in findings)

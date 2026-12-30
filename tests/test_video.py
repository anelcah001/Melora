from pathlib import Path
from types import SimpleNamespace

from melora_api import video


def test_video_pipeline_copies_original_picture_and_creates_new_output(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"original-video")
    output = tmp_path / "restored.mp4"
    work = tmp_path / "work"
    commands = []

    monkeypatch.setattr(video.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def fake_run(command, **kwargs):
        commands.append(command)
        target = Path(command[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"processed-media")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(video.subprocess, "run", fake_run)
    monkeypatch.setattr(
        video,
        "reduce_stationary_noise",
        lambda source, destination, **kwargs: {
            "operation": "test_noise_reduction",
            "source_modified": False,
        },
    )

    report = video.restore_video_audio(source, output, work)

    assert output.read_bytes() == b"processed-media"
    assert source.read_bytes() == b"original-video"
    assert report["source_modified"] is False
    assert report["video_stream"] == "copied_without_re-encoding"
    assert "-c:v" in commands[1]
    assert commands[1][commands[1].index("-c:v") + 1] == "copy"


def test_video_pipeline_rejects_unsupported_format(tmp_path, monkeypatch):
    source = tmp_path / "clip.avi"
    source.write_bytes(b"not-a-supported-video")
    monkeypatch.setattr(video.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    try:
        video.restore_video_audio(source, tmp_path / "out.mp4", tmp_path / "work")
    except ValueError as exc:
        assert "Unsupported video format" in str(exc)
    else:
        raise AssertionError("Expected unsupported video format to be rejected.")

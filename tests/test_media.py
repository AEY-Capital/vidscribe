"""End-to-end checks on tiny generated videos. No network and no Whisper model needed."""
import json
import subprocess

import pytest

from vidscribe import cli


def make(path, *args):
    subprocess.run([cli.FFMPEG, "-y", "-loglevel", "error", *args, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture
def silent(tmp_path):
    """Two seconds of black, then two seconds of white, without an audio track."""
    return make(tmp_path / "silent.mp4", "-f", "lavfi", "-i", "color=black:s=320x180:r=10:d=2",
                "-f", "lavfi", "-i", "color=white:s=320x180:r=10:d=2", "-filter_complex", "[0][1]concat=n=2:v=1:a=0")


def test_has_audio(tmp_path, silent):
    tone = make(tmp_path / "tone.mp4", "-f", "lavfi", "-i", "color=black:s=320x180:r=10:d=1",
                "-f", "lavfi", "-i", "sine=d=1")
    assert cli.has_audio(tone)
    assert not cli.has_audio(silent)


def test_one_frame_per_view(tmp_path, silent):
    assert [int(t) for t, _ in cli.frames(silent, tmp_path)] == [0, 2]


def test_silent_video_skips_whisper(tmp_path, silent, monkeypatch):
    monkeypatch.setattr(cli, "whisper", lambda *a, **k: pytest.fail("Whisper must not run without audio"))
    cli.main([str(silent), "--out", str(tmp_path / "out")])
    out = tmp_path / "out" / "silent"
    transcript = json.loads((out / "transcript.json").read_text(encoding="utf8"))
    assert transcript == {"source": "none (video has no audio track)", "language": None, "segments": []}
    assert not (out / "transcript.srt").exists()


def test_unreadable_file_is_an_error(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video")
    with pytest.raises(SystemExit, match="could not read"):
        cli.main([str(broken), "--out", str(tmp_path / "out")])


def test_neighbouring_subtitles_are_exported(tmp_path, silent):
    (tmp_path / "silent.en.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nhello\n", encoding="utf8")
    cli.main([str(silent), "--out", str(tmp_path / "out")])
    transcript = json.loads((tmp_path / "out" / "silent" / "transcript.json").read_text(encoding="utf8"))
    assert transcript["language"] == "en"
    assert transcript["segments"] == [{"start": 1, "text": "hello"}]

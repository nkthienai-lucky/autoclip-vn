"""Kiểm tra hậu kỳ âm thanh (`audiomix.py`) và ngưỡng QA ±1 LU."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from autoclip_vn import audiomix, media, qa

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


def _make_wav(path: Path, expr: str, dur: float) -> Path:
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", expr,
        "-t", f"{dur}", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(path),
    ], check=True)
    return path


def _make_mp4(path: Path, audio_expr: str, dur: float, *, w: int = 1080, h: int = 1920) -> Path:
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color=c=blue:s={w}x{h}:r=30:d={dur}",
        "-f", "lavfi", "-i", audio_expr,
        "-t", f"{dur}", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", str(path),
    ], check=True)
    return path


@needs_ffmpeg
def test_measure_loudness_parses_json(tmp_path):
    wav = _make_wav(tmp_path / "quiet.wav", "sine=f=440:r=48000,volume=-10dB", 4.0)
    m = audiomix.measure_loudness(wav)
    assert set(m) == {"input_i", "input_tp", "input_lra", "input_thresh", "target_offset"}
    assert -35.0 <= m["input_i"] <= -25.0


@needs_ffmpeg
def test_finalize_hits_target_within_1lu(tmp_path):
    src = _make_mp4(tmp_path / "in.mp4", "sine=f=440:r=48000,volume=-12dB", 12.0)
    before = media.video_info(src)
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(src, out)
    assert -15.0 <= rep.lufs <= -13.0
    assert rep.true_peak <= -1.0
    assert rep.passes >= 2
    after = media.video_info(out)
    assert (after["width"], after["height"]) == (before["width"], before["height"]) == (1080, 1920)
    assert abs(after["duration"] - before["duration"]) < 0.2


@needs_ffmpeg
def test_finalize_loud_input_not_clipping(tmp_path):
    src = _make_mp4(tmp_path / "loud.mp4", "sine=f=440:r=48000,volume=20dB", 8.0)
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(src, out)
    assert rep.true_peak <= -1.0
    assert -15.0 <= rep.lufs <= -13.0


@needs_ffmpeg
def test_finalize_converges_on_short_clip(tmp_path):
    src = _make_mp4(tmp_path / "short.mp4", "sine=f=440:r=48000,volume=-28dB", 3.0)
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(src, out)
    assert 2 <= rep.passes <= 4
    assert (-15.0 <= rep.lufs <= -13.0) or len(rep.warnings) == 1
    assert rep.true_peak <= -1.0


def test_qa_tolerance_is_1lu(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "video_info", lambda p: {"width": 1080, "height": 1920, "duration": 10.0, "has_audio": True})

    def fake_run(cmd, **kw):
        stderr = "I: -12.5 LUFS\nPeak: -1.5 dBFS\n"
        return subprocess.CompletedProcess(cmd, 0, "", stderr)

    monkeypatch.setattr(qa.subprocess, "run", fake_run)
    r_bad = qa.check(tmp_path / "v.mp4", 10.0)
    assert not r_bad["ok"] and any("LUFS" in i for i in r_bad["issues"])

    monkeypatch.setattr(qa.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, "", "I: -13.5 LUFS\nPeak: -1.5 dBFS\n"))
    assert qa.check(tmp_path / "v.mp4", 10.0)["ok"]

    monkeypatch.setattr(qa.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, "", "I: -14.0 LUFS\nPeak: -0.8 dBFS\n"))
    r_peak = qa.check(tmp_path / "v.mp4", 10.0)
    assert not r_peak["ok"] and any("dBFS" in i for i in r_peak["issues"])


@needs_ffmpeg
def test_audio_final_atomic(tmp_path, monkeypatch):
    src = _make_mp4(tmp_path / "atomic.mp4", "sine=f=440:r=48000,volume=-20dB", 3.0)
    orig_bytes = src.read_bytes()
    real_run = audiomix._run_ffmpeg
    calls = {"n": 0}

    def boom(cmd):
        calls["n"] += 1
        if str(cmd[-1]).endswith(".mp4") and ".part" in str(cmd[-1]):
            Path(cmd[-1]).write_bytes(b"partial")
            raise media.FFmpegError("simulated crash")
        return real_run(cmd)

    monkeypatch.setattr(audiomix, "_run_ffmpeg", boom)
    with pytest.raises(media.FFmpegError):
        audiomix.finalize(src, src)
    assert src.read_bytes() == orig_bytes
    assert not list(tmp_path.glob(".*.part*"))


@needs_ffmpeg
def test_media_has_filter():
    assert media.has_filter("loudnorm") is True
    assert media.has_filter("nonexistent_xyz_filter") is False

"""Kiểm tra trộn nhạc nền: ducking theo giọng, lặp có crossfade, fade-out cuối, chống clip, ghi giấy phép."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from autoclip_vn import audiomix, musiclib, settings

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


def _make_wav(path: Path, expr: str, dur: float) -> Path:
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", expr,
        "-t", f"{dur}", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(path),
    ], check=True)
    return path


def _make_mp4(path: Path, audio_expr: str, dur: float) -> Path:
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"color=c=black:s=1080x1920:r=30:d={dur}",
        "-f", "lavfi", "-i", audio_expr,
        "-t", f"{dur}", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", str(path),
    ], check=True)
    return path


def _rms_db(path: Path, ss: float, t: float) -> float:
    proc = subprocess.run([
        "ffmpeg", "-hide_banner", "-ss", f"{ss}", "-t", f"{t}", "-i", str(path),
        "-af", "astats=metadata=0:reset=0", "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    vals = re.findall(r"RMS level dB:\s*(-?[\d.]+|-inf)", proc.stderr)
    return -100.0 if not vals or vals[-1] == "-inf" else float(vals[-1])


def _track(path: Path, dur: float) -> musiclib.Track:
    return musiclib.Track(
        path=path, title="Nhạc thử", artist="Nhạc sĩ", license="CC0-1.0",
        source_url="https://example.com/cc0", attribution="CC0", duration=dur,
    )


@needs_ffmpeg
def test_music_ducks_under_voice(tmp_path):
    # Giọng: 0..6s có tiếng (sine 0dB -> ~-20dBFS), 6..12s im lặng hoàn toàn. Nhạc: liên tục 12s.
    voice_expr = "aevalsrc='if(lt(t,6),0.5*sin(2*PI*300*t),0)':s=48000:c=stereo"
    src = _make_mp4(tmp_path / "voice.mp4", voice_expr, 12.0)
    mus = _make_wav(tmp_path / "mus.wav", "sine=f=1100:r=48000,volume=10dB", 15.0)
    # Tách chỉ phần nhạc đã qua ducking bằng cách dựng với giọng + nhạc rồi lọc band-pass quanh 1100Hz
    # (300Hz của giọng nằm ngoài band-pass 900..1300Hz)
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(
        src, out, mix=audiomix.MixSpec(music=audiomix.MusicPick(_track(mus, 15.0), False), music_db=-12.0),
    )
    assert -15.0 <= rep.lufs <= -13.0 and rep.true_peak <= -1.0

    # Đo riêng phần nhạc quanh 1100 Hz trong [1..5s] (có giọng) vs [7..11s] (không giọng)
    def mus_band_rms(ss: float, dur: float) -> float:
        p = subprocess.run([
            "ffmpeg", "-hide_banner", "-ss", f"{ss}", "-t", f"{dur}", "-i", str(out),
            "-af", "bandpass=f=1100:width_type=h:w=200,astats=metadata=0:reset=0", "-f", "null", "-",
        ], capture_output=True, text=True, check=True)
        vals = re.findall(r"RMS level dB:\s*(-?[\d.]+|-inf)", p.stderr)
        return -100.0 if not vals or vals[-1] == "-inf" else float(vals[-1])

    under_voice = mus_band_rms(1.5, 3.5)
    solo_music = mus_band_rms(7.5, 3.5)
    assert solo_music - under_voice >= 8.0, f"solo={solo_music} vs under_voice={under_voice}"


@needs_ffmpeg
def test_music_shorter_than_clip_loops(tmp_path):
    # Giọng rất nhỏ (-40dB) để không kích hoạt im lặng, nhạc 5.2s trên clip 12s -> looped=True, không hở im lặng
    src = _make_mp4(tmp_path / "clip.mp4", "sine=f=440:r=48000,volume=-18dB", 12.0)
    mus = _make_wav(tmp_path / "short.wav", "sine=f=220:r=48000,volume=0dB", 5.2)
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(
        src, out, mix=audiomix.MixSpec(music=audiomix.MusicPick(_track(mus, 5.2), True), music_db=-14.0),
    )
    assert rep.music is not None and rep.music["looped"] is True
    # Không có đoạn im lặng > 0.5s ở bản trộn cuối
    proc = subprocess.run([
        "ffmpeg", "-hide_banner", "-i", str(out), "-af", "silencedetect=n=-45dB:d=0.5", "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    assert "silence_start:" not in proc.stderr


@needs_ffmpeg
def test_music_longer_than_clip_fades_out(tmp_path):
    # Giọng im lặng hoàn toàn -> kiểm chứng phần nhạc 60s trên clip 12s fade out ở cuối (< -40 dBFS)
    src = _make_mp4(tmp_path / "quiet.mp4", "anullsrc=r=48000:cl=stereo", 12.0)
    mus = _make_wav(tmp_path / "long.wav", "sine=f=220:r=48000,volume=10dB", 60.0)
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(
        src, out, mix=audiomix.MixSpec(music=audiomix.MusicPick(_track(mus, 60.0), False), music_db=-10.0),
    )
    assert rep.music is not None and rep.music["looped"] is False
    tail_rms = _rms_db(out, 11.7, 0.3)
    assert tail_rms < -30.0  # fade-out cuối dốc xuống im lặng


@needs_ffmpeg
def test_mix_no_clipping(tmp_path):
    src = _make_mp4(tmp_path / "loud.mp4", "sine=f=440:r=48000,volume=20dB", 8.0)
    mus = _make_wav(tmp_path / "loudm.wav", "sine=f=220:r=48000,volume=20dB", 10.0)
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(
        src, out, mix=audiomix.MixSpec(music=audiomix.MusicPick(_track(mus, 10.0), False), music_db=-6.0),
    )
    assert rep.true_peak <= -1.0
    assert -15.0 <= rep.lufs <= -13.0


@needs_ffmpeg
def test_no_tracks_warns_and_continues(tmp_path, monkeypatch):
    mdir = tmp_path / "empty_music"
    mdir.mkdir()
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    cfg = settings.save({"music": {"dir": str(mdir), "volume_db": -18}})
    pick, warns = audiomix.prepare_music(cfg, {"music": True}, 12.0, "seed1")
    assert pick is None and len(warns) == 1 and "nhạc nền" in warns[0]
    src = _make_mp4(tmp_path / "v.mp4", "sine=f=440:r=48000,volume=-10dB", 8.0)
    rep = audiomix.finalize(src, tmp_path / "o.mp4", mix=audiomix.MixSpec(music=pick))
    assert -15.0 <= rep.lufs <= -13.0 and rep.music is None


@needs_ffmpeg
def test_music_license_recorded(tmp_path):
    src = _make_mp4(tmp_path / "v.mp4", "sine=f=440:r=48000,volume=-10dB", 8.0)
    mus = _make_wav(tmp_path / "m.wav", "sine=f=220:r=48000", 10.0)
    out = tmp_path / "o.mp4"
    rep = audiomix.finalize(
        src, out, mix=audiomix.MixSpec(music=audiomix.MusicPick(_track(mus, 10.0), False), music_db=-18.0),
    )
    assert set(rep.music or {}) == {"file", "title", "artist", "license", "source_url", "attribution",
                                    "used_seconds", "looped"}
    assert rep.music["license"] == "CC0-1.0" and rep.music["file"] == "m.wav"

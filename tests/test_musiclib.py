"""Kiểm tra musiclib: quét manifest, kiểm bảo mật symlink/traversal, chọn track xác định."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from autoclip_vn import musiclib, settings

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


def _make_tone(path: Path, dur: float = 8.0) -> Path:
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=f=330:d={dur}:sample_rate=44100",
        "-c:a", "pcm_s16le", str(path),
    ], check=True)
    return path


def _lic(path: Path, **kw) -> None:
    data = {"title": "Nhạc nền", "artist": "AI", "license": "CC0-1.0", "source_url": "https://example.com/1",
            "attribution": "CC0", **kw}
    path.with_name(path.name + ".license.json").write_text(json.dumps(data), encoding="utf-8")


def test_scan_empty_or_missing(tmp_path):
    assert musiclib.scan("") == musiclib.ScanResult([], [])
    assert musiclib.scan(tmp_path / "khong_ton_tai") == musiclib.ScanResult([], [])
    empty = tmp_path / "empty"
    empty.mkdir()
    assert musiclib.scan(empty) == musiclib.ScanResult([], [])


@needs_ffmpeg
def test_scan_valid_missing_corrupt_and_short(tmp_path):
    ok = _make_tone(tmp_path / "ok.wav", 8.0)
    _lic(ok, title="Bài chuẩn", license="CC-BY-4.0")

    no_lic = _make_tone(tmp_path / "nolic.wav", 8.0)
    bad_json = _make_tone(tmp_path / "badjson.wav", 8.0)
    bad_json.with_name(bad_json.name + ".license.json").write_text("{hỏng", encoding="utf-8")

    empty_lic = _make_tone(tmp_path / "emptylic.wav", 8.0)
    _lic(empty_lic, license="   ")

    short = _make_tone(tmp_path / "short.wav", 2.0)
    _lic(short)

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not audio")
    _lic(corrupt)

    res = musiclib.scan(tmp_path)
    assert [t.path.name for t in res.tracks] == ["ok.wav"]
    assert res.tracks[0].license == "CC-BY-4.0" and res.tracks[0].title == "Bài chuẩn"
    rej = dict(res.rejected)
    assert "thiếu" in rej["nolic.wav"]
    assert "thiếu" in rej["badjson.wav"]
    assert "thiếu" in rej["emptylic.wav"]
    assert "5 s" in rej["short.wav"]
    assert "giải mã" in rej["corrupt.wav"]


@needs_ffmpeg
def test_scan_supports_bulk_licenses_json(tmp_path):
    a = _make_tone(tmp_path / "a.wav", 10.0)
    b = _make_tone(tmp_path / "b.wav", 10.0)
    (tmp_path / "LICENSES.json").write_text(json.dumps([
        {"file": "a.wav", "title": "Track A", "license": "CC0"},
        {"file": "b.wav", "title": "Track B", "license": ""},
    ]), encoding="utf-8")
    res = musiclib.scan(tmp_path)
    assert [t.path.name for t in res.tracks] == ["a.wav"]
    assert dict(res.rejected)["b.wav"] == "thiếu giấy phép"


@needs_ffmpeg
def test_scan_rejects_external_symlink_and_pick_rejects_traversal(tmp_path):
    outside = _make_tone(tmp_path / "outside.wav", 8.0)
    _lic(outside)
    mdir = tmp_path / "music"
    mdir.mkdir()
    link = mdir / "evil.wav"
    link.symlink_to(outside)
    _lic(link)
    res = musiclib.scan(mdir)
    assert res.tracks == []
    assert dict(res.rejected)["evil.wav"] == "liên kết ra ngoài thư mục"

    t_long = musiclib.Track(mdir / "long.wav", "L", "", "CC0", "", "", 30.0)
    t_short = musiclib.Track(mdir / "short.wav", "S", "", "CC0", "", "", 10.0)
    assert musiclib.pick([t_short, t_long], 20.0) == t_long
    assert musiclib.pick([t_short, t_long], 20.0, seed="abc") == musiclib.pick([t_short, t_long], 20.0, seed="abc")
    assert musiclib.pick([t_short, t_long], 20.0, name="../evil.wav") is None
    assert musiclib.pick([t_short, t_long], 20.0, name="missing.wav") is None
    assert musiclib.pick([t_short, t_long], 20.0, name="short.wav") == t_short


def test_settings_music_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    cfg = settings.save({"music": {"dir": str(tmp_path), "volume_db": -20}})
    assert cfg["music"] == {"dir": str(tmp_path), "volume_db": -20}
    with pytest.raises(ValueError):
        settings.save({"music": {"volume_db": 5}})

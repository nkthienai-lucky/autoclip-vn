"""Kiểm tra TTS lồng tiếng AI: fallback, chống rò khoá bí mật, ducking giọng gốc, disclosure idempotent, API/CLI."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autoclip_vn import audiomix, settings, tts
from autoclip_vn.studio import db

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


def _write_tone_wav(path: Path, dur: float = 2.0, freq: float = 880.0, vol: str = "10dB") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=f={freq}:r=22050,volume={vol}",
        "-t", f"{dur}", "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(path),
    ], check=True)
    return path


class _OkProvider:
    name = "stub_ok"

    def __init__(self, dur: float = 2.0):
        self.dur = dur

    def available(self) -> bool:
        return True

    def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None:
        _write_tone_wav(out_wav, dur=self.dur)


class _FailProvider:
    def __init__(self, name: str = "primary", exc: Exception | None = None):
        self.name = name
        self.exc = exc or tts.TTSError("boom")

    def available(self) -> bool:
        return True

    def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None:
        raise self.exc


class _EmptyProvider:
    name = "empty"

    def available(self) -> bool:
        return True

    def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"")


@needs_ffmpeg
def test_primary_ok_sets_disclosure(tmp_path):
    res = tts.synthesize("Xin chào các bạn", "vi", tmp_path, {"provider": "api"}, providers=[_OkProvider(2.0)])
    assert res.wav is not None and res.wav.is_file()
    assert res.provider == "stub_ok" and res.fallback_from is None
    assert res.disclosure == tts.AI_VOICE_NOTE


@needs_ffmpeg
def test_primary_fail_falls_back(tmp_path):
    res = tts.synthesize("Xin chào", "vi", tmp_path, {}, providers=[_FailProvider("primary"), _OkProvider(1.5)])
    assert res.wav is not None and res.wav.is_file()
    assert res.provider == "stub_ok" and res.fallback_from == "primary"
    assert res.warnings and res.disclosure == tts.AI_VOICE_NOTE


def test_all_fail_never_raises(tmp_path):
    res = tts.synthesize(
        "Xin chào", "vi", tmp_path, {},
        providers=[_FailProvider("p1", RuntimeError("oops")), _FailProvider("p2", OSError("io"))],
    )
    assert res.wav is None and res.disclosure is None and res.warnings


def test_empty_wav_rejected(tmp_path):
    res = tts.synthesize("Xin chào", "vi", tmp_path, {}, providers=[_EmptyProvider()])
    assert res.wav is None and res.disclosure is None


def test_secret_never_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    cfg = settings.save({"tts": {"provider": "api", "base_url": "https://tts.example.com/v1",
                                 "api_key": "sk-SECRET-999", "model": "tts-1"}})
    pub = settings.public(cfg)
    assert pub["tts"]["api_key"] == "***"
    with caplog.at_level(logging.DEBUG):
        res = tts.synthesize(
            "Test bảo mật", "vi", tmp_path / "out", cfg["tts"],
            providers=[_FailProvider("api", RuntimeError("fail with sk-SECRET-999 and Bearer sk-SECRET-999"))],
        )
    assert res.wav is None
    joined = "\n".join(res.warnings) + str(res) + caplog.text
    assert "sk-SECRET-999" not in joined


@needs_ffmpeg
def test_openai_provider_http_errors(tmp_path):
    wav_bytes = _write_tone_wav(tmp_path / "ref.wav", 1.0).read_bytes()

    for code in (401, 500):
        tr = httpx.MockTransport(lambda req, c=code: httpx.Response(c, text="bad sk-SECRET-KEY"))
        p = tts.OpenAICompatProvider("https://tts.example.com/v1", "sk-SECRET-KEY", "tts-1", transport=tr)
        with pytest.raises(tts.TTSError) as ei:
            p.synth("Xin chào", "vi", tmp_path / f"e_{code}.wav")
        assert "sk-SECRET-KEY" not in str(ei.value)

    tr_timeout = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("timeout sk-SECRET-KEY")))
    p_to = tts.OpenAICompatProvider("https://tts.example.com/v1", "sk-SECRET-KEY", "tts-1", transport=tr_timeout)
    with pytest.raises(tts.TTSError) as ei2:
        p_to.synth("Xin chào", "vi", tmp_path / "to.wav")
    assert "sk-SECRET-KEY" not in str(ei2.value)

    tr_json = httpx.MockTransport(lambda req: httpx.Response(200, headers={"content-type": "application/json"},
                                                             text='{"error":"no"}'))
    p_js = tts.OpenAICompatProvider("https://tts.example.com/v1", "sk-SECRET-KEY", "tts-1", transport=tr_json)
    with pytest.raises(tts.TTSError):
        p_js.synth("Xin chào", "vi", tmp_path / "js.wav")

    tr_ok = httpx.MockTransport(lambda req: httpx.Response(200, headers={"content-type": "audio/wav"},
                                                           content=wav_bytes))
    p_ok = tts.OpenAICompatProvider("https://tts.example.com/v1", "sk-SECRET-KEY", "tts-1", transport=tr_ok)
    out = tmp_path / "ok.wav"
    p_ok.synth("Xin chào", "vi", out)
    assert out.is_file() and out.stat().st_size == len(wav_bytes)


def test_unavailable_local_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(tts.shutil, "which", lambda name: None)
    assert tts.EspeakProvider().available() is False
    assert tts.PiperProvider(str(tmp_path / "m.onnx")).available() is False
    res = tts.synthesize("Xin chào", "vi", tmp_path, {"provider": "espeak", "fallback": "none"})
    assert res.wav is None and res.disclosure is None


def test_script_for_modes():
    assert tts.script_for("hook", "ignored", ("Vế một", "vế hai")) == "Vế một vế hai"
    long_txt = "a\x00b\nc " * 200
    out = tts.script_for("text", long_txt)
    assert len(out) <= 600 and "\x00" not in out and "\n" not in out


@needs_ffmpeg
def test_voice_mix_ducks_original(tmp_path):
    # Giọng gốc: sine 300 Hz liên tục 8s; TTS: sine 1200 Hz dài 2.5s đặt ở t=0.5s
    src = tmp_path / "src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=8",
        "-f", "lavfi", "-i", "sine=f=300:r=48000,volume=5dB",
        "-t", "8", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", str(src),
    ], check=True)
    voice = _write_tone_wav(tmp_path / "tts.wav", dur=2.5, freq=1200.0, vol="12dB")
    out = tmp_path / "out.mp4"
    rep = audiomix.finalize(src, out, mix=audiomix.MixSpec(voice_wav=voice, voice_at=0.5, voice_max_s=5.0))
    assert -15.0 <= rep.lufs <= -13.0 and rep.true_peak <= -1.0

    def band300(ss: float, dur: float) -> float:
        p = subprocess.run([
            "ffmpeg", "-hide_banner", "-ss", f"{ss}", "-t", f"{dur}", "-i", str(out),
            "-af", "bandpass=f=300:width_type=h:w=120,astats=metadata=0:reset=0", "-f", "null", "-",
        ], capture_output=True, text=True, check=True)
        vals = re.findall(r"RMS level dB:\s*(-?[\d.]+|-inf)", p.stderr)
        return -100.0 if not vals or vals[-1] == "-inf" else float(vals[-1])

    during_tts = band300(0.8, 1.8)
    after_tts = band300(4.5, 2.5)
    assert after_tts - during_tts >= 8.0, f"after={after_tts} vs during={during_tts}"


def test_disclosure_in_caption_and_result(tmp_path):
    cap = tmp_path / "caption.txt"
    cap.write_text("Nội dung hay #nhac\n", encoding="utf-8")
    tts.append_disclosure(cap)
    tts.append_disclosure(cap)
    txt = cap.read_text(encoding="utf-8")
    assert txt.count(tts.AI_VOICE_NOTE) == 1


def test_settings_tts_roundtrip_and_api_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.delenv("AUTOCLIP_TOKEN", raising=False)

    cfg = settings.save({"tts": {"provider": "api", "base_url": "https://a.example/v1",
                                 "api_key": "sk-1", "model": "tts-1", "fallback": "espeak"}})
    assert cfg["tts"]["api_key"] == "sk-1"
    with pytest.raises(ValueError):
        settings.save({"tts": {"provider": "invalid"}})
    cfg2 = settings.save({"tts": {"base_url": "https://b.example/v1"}})
    assert cfg2["tts"]["api_key"] == ""

    from autoclip_vn.studio import app as appmod
    from autoclip_vn import cli as climod

    monkeypatch.setattr(tts, "synthesize", lambda text, lang, d, c: tts.TTSResult(
        wav=Path(d) / "x.wav", provider="stub", seconds=1.2, fallback_from=None, disclosure=tts.AI_VOICE_NOTE))
    # Cho /api/tts/test: tạo file giả khi synthesize chạy
    def fake_synth(text, lang, d, c):
        p = Path(d) / "x.wav"
        p.write_bytes(b"RIFF" + b"\x00" * 60)
        return tts.TTSResult(wav=p, provider="stub", seconds=1.2, fallback_from=None, disclosure=tts.AI_VOICE_NOTE)

    monkeypatch.setattr(tts, "synthesize", fake_synth)
    r = TestClient(appmod.app).post("/api/tts/test")
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["provider"] == "stub"

    out_wav = tmp_path / "say.wav"
    res = CliRunner().invoke(climod.app, ["tts", "say", "Xin chào", "--out", str(out_wav)])
    assert res.exit_code == 0, res.output
    assert out_wav.is_file() and tts.AI_VOICE_NOTE in res.output

"""Kiểm thử runtime ONNX (không PyTorch), MDX-Net STFT/iSTFT, FCPE decoder, CLI models & /api/system."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autoclip_vn import config
from autoclip_vn.analysis import onnx_ai, vocals


def test_onnx_providers_respects_force_cpu_and_settings(monkeypatch, tmp_path):
    monkeypatch.setattr("autoclip_vn.settings.SETTINGS_PATH", tmp_path / "settings.json", raising=False)
    monkeypatch.setattr("autoclip_vn.settings.load", lambda: {"device": "auto"})
    monkeypatch.setattr(onnx_ai, "onnx_has_cuda", lambda: True)
    assert onnx_ai.onnx_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    with config.force_cpu():
        assert onnx_ai.onnx_providers() == ["CPUExecutionProvider"]

    monkeypatch.setattr("autoclip_vn.settings.load", lambda: {"device": "cpu"})
    assert onnx_ai.onnx_providers() == ["CPUExecutionProvider"]


def test_separate_vocals_onnx_roundtrip_zero_torch(monkeypatch, tmp_path):
    sr = 44100
    t = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    mix = tmp_path / "mix44k.wav"
    sf.write(str(mix), np.stack([sig, sig], axis=1), sr)

    fake_model = tmp_path / "mdx.onnx"
    fake_model.write_bytes(b"onnx")

    class _In:
        name = "input"

    class _FakeSess:
        def get_inputs(self):
            return [_In()]

        def run(self, _out, feed):
            x = feed["input"]
            assert x.shape == (1, 4, onnx_ai.MDX_DIM_F, onnx_ai.MDX_DIM_T)
            return [x * 0.5]

    monkeypatch.setattr(onnx_ai, "_session", lambda _p: _FakeSess())
    out_wav = tmp_path / "vocals.wav"
    got = onnx_ai.separate_vocals_onnx(mix, out_wav, start=0.5, duration=2.0, model_path=fake_model)

    assert got == out_wav
    data, out_sr = sf.read(str(out_wav), always_2d=True)
    assert out_sr == 44100
    assert data.shape == (sr * 2, 2)
    assert float(np.sqrt(np.mean(data**2))) > 0.03


def test_predict_fcpe_onnx_decoder_exact_frequency(monkeypatch, tmp_path):
    sr = 16000
    n_sec = 1.5
    t = np.linspace(0, n_sec, int(sr * n_sec), endpoint=False, dtype=np.float32)
    y = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    n_frames = len(y) // 160

    fake_model = tmp_path / "fcpe.onnx"
    fake_model.write_bytes(b"onnx")
    _, _, cent_table = onnx_ai._fcpe_tables()
    target_cent = 1200.0 * np.log2(440.0 / 10.0)
    peak_bin = int(np.argmin(np.abs(cent_table - target_cent)))

    class _In:
        name = "mel"

    class _FakeSess:
        def get_inputs(self):
            return [_In()]

        def run(self, _out, feed):
            mel = feed["mel"]
            assert mel.ndim == 3 and mel.shape[2] == onnx_ai.FCPE_N_MELS
            b, frames, _ = mel.shape
            lat = np.zeros((b, frames, onnx_ai.FCPE_OUT_DIMS), dtype=np.float32)
            lat[:, :, peak_bin] = 0.95
            return [lat]

    monkeypatch.setattr(onnx_ai, "_session", lambda _p: _FakeSess())
    f0, conf = onnx_ai.predict_fcpe_onnx(y, sr, n_frames, model_path=fake_model)

    assert len(f0) == len(conf) == n_frames
    voiced = f0 > 0
    assert np.mean(voiced) > 0.95
    assert float(np.median(f0[voiced])) == pytest.approx(440.0, abs=8.0)


@pytest.mark.skipif(
    not (onnx_ai.onnx_available() and onnx_ai.mdx_vocal_path().is_file() and onnx_ai.fcpe_onnx_path().is_file()),
    reason="Cần cài onnxruntime và model ONNX thật trong assets/models/",
)
def test_real_onnx_pipeline_works_without_torch(monkeypatch, tmp_path):
    """Chạy separate_vocals + compute_pitch bằng model ONNX thật khi chặn hẳn torch/demucs/torchfcpe."""
    sr = 44100
    dur = 2.5
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    f_inst = 440.0 * (2.0 ** ((0.25 * np.sin(2.0 * np.pi * 5.5 * t)) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
    sig = sum(a * np.sin(k * phase) for k, a in ((1, 0.45), (2, 0.35), (3, 0.25), (4, 0.18), (5, 0.12)))
    sig = (sig * 0.25 * np.clip(t / 0.1, 0, 1) * np.clip((dur - t) / 0.1, 0, 1)).astype(np.float32)
    sf.write(str(tmp_path / "mix44k.wav"), np.stack([sig, sig], axis=1), sr)

    real_import = builtins.__import__

    def no_torch(name, *a, **k):
        if name.startswith(("torch", "demucs")):
            raise ImportError(f"blocked for pure-ONNX test: {name}")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    voc = vocals.separate_vocals(tmp_path / "v.mp4", tmp_path, start=0.0, duration=dur)
    assert sf.info(str(voc)).duration == pytest.approx(dur, abs=0.05)

    ts, f0, conf = vocals.compute_pitch(voc, start=0.0, duration=dur)
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert len(ts) == len(f0) == len(conf) and len(ts) >= 220
    voiced = f0[f0 > 0]
    assert len(voiced) > 100
    assert float(np.median(voiced)) == pytest.approx(440.0, abs=15.0)


def test_cli_models_status_and_api_system(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from typer.testing import CliRunner

    from autoclip_vn import cli
    from autoclip_vn.studio import app as studio_app

    r = CliRunner().invoke(cli.app, ["models", "status"])
    assert r.exit_code == 0, r.output
    assert "ONNX Runtime" in r.output

    monkeypatch.setattr(studio_app, "ROOT", tmp_path)
    c = TestClient(studio_app.app)
    resp = c.get("/api/system")
    assert resp.status_code == 200
    data = resp.json()
    for key in ("onnx", "onnx_gpu", "mdx_onnx", "fcpe_onnx", "swift_f0"):
        assert key in data and isinstance(data[key], bool)

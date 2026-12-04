"""Tests cho Remote GPU (Kaggle/Colab/Server), đổi tài khoản và gpu_worker."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from autoclip_vn import gpu_worker, settings
from autoclip_vn.analysis import lyrics, remote_gpu, vocals
from autoclip_vn.config import ROOT
from autoclip_vn.models import Word
from autoclip_vn.studio import app as studio_app


def _make_wav(path: Path, sr: int = 16000, sec: float = 0.25, ch: int = 1) -> Path:
    n = int(sr * sec)
    t = np.linspace(0.0, sec, n, endpoint=False)
    sig = 0.1 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    data = np.stack([sig] * ch, axis=1) if ch > 1 else sig
    sf.write(str(path), data, sr)
    return path


@pytest.fixture()
def isolated_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "DATA", tmp_path)
    return tmp_path


def test_profile_crud_permissions_and_token_redaction(isolated_data: Path):
    st0 = remote_gpu.public_state()
    assert st0 == {"enabled": False, "active_id": "", "profiles": []}

    with pytest.raises(ValueError):
        remote_gpu.upsert_profile(name="bad", url="ftp://not-http", provider="kaggle")
    with pytest.raises(ValueError):
        remote_gpu.upsert_profile(name="bad", url="https://ok.trycloudflare.com", provider="unknown")

    st1 = remote_gpu.upsert_profile(
        name="Kaggle Acc A",
        provider="kaggle",
        url="https://acc-a.trycloudflare.com/",
        token="tok-secret-a",
        note="con 28h",
    )
    assert len(st1["profiles"]) == 1
    p_a = st1["profiles"][0]
    assert p_a["url"] == "https://acc-a.trycloudflare.com"
    assert p_a["has_token"] is True
    assert "token" not in p_a
    assert st1["active_id"] == p_a["id"]

    # File permissions 0600 on POSIX
    mode = stat.S_IMODE(remote_gpu.remote_gpu_path().stat().st_mode)
    assert mode == 0o600

    # Edit without token preserves existing token
    remote_gpu.upsert_profile(
        profile_id=p_a["id"],
        name="Kaggle Acc A (renamed)",
        provider="kaggle",
        url="https://acc-a2.trycloudflare.com",
        token="",
        note="edited",
    )
    raw = remote_gpu.load_state()
    assert raw["profiles"][0]["token"] == "tok-secret-a"
    assert raw["profiles"][0]["name"] == "Kaggle Acc A (renamed)"

    # Add Acc B and switch back and forth
    st2 = remote_gpu.upsert_profile(
        name="Kaggle Acc B",
        provider="kaggle",
        url="https://acc-b.trycloudflare.com",
        token="tok-secret-b",
    )
    p_b = [p for p in st2["profiles"] if p["id"] != p_a["id"]][0]
    assert st2["active_id"] == p_b["id"]

    st3 = remote_gpu.set_config(enabled=True, active_id=p_a["id"])
    assert st3["enabled"] is True
    assert st3["active_id"] == p_a["id"]

    # Safety guard: inside pytest without opt-in env, active_profile stays None
    assert remote_gpu.active_profile() is None

    # Delete active falls back to remaining profile
    st4 = remote_gpu.delete_profile(p_a["id"])
    assert len(st4["profiles"]) == 1
    assert st4["active_id"] == p_b["id"]

    st5 = remote_gpu.delete_profile(p_b["id"])
    assert st5 == {"enabled": False, "active_id": "", "profiles": []}


def test_worker_auth_and_remote_offload_e2e(isolated_data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTOCLIP_WORKER_TOKEN", "super-worker-secret")
    monkeypatch.setenv("AUTOCLIP_ALLOW_REMOTE_IN_TEST", "1")
    monkeypatch.delenv("AUTOCLIP_DISABLE_REMOTE_GPU", raising=False)

    tc = TestClient(gpu_worker.worker_app)

    def asgi_forward(req: httpx.Request) -> httpx.Response:
        path = req.url.raw_path.decode("ascii")
        r = tc.request(req.method, path, headers=dict(req.headers), content=req.read())
        return httpx.Response(r.status_code, headers=r.headers, content=r.content, request=req)

    monkeypatch.setattr(
        remote_gpu,
        "_http_client",
        lambda timeout=120.0: httpx.Client(transport=httpx.MockTransport(asgi_forward), timeout=timeout),
    )

    # Auth check: missing/invalid token returns 401
    assert tc.get("/health").status_code == 401
    assert tc.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok_health = tc.get("/health", headers={"Authorization": "Bearer super-worker-secret"})
    assert ok_health.status_code == 200
    assert ok_health.json()["ok"] is True

    # Configure active profile in remote_gpu
    st = remote_gpu.upsert_profile(
        name="Kaggle Worker Mock",
        provider="kaggle",
        url="https://mock-worker.trycloudflare.com",
        token="super-worker-secret",
    )
    remote_gpu.set_config(enabled=True, active_id=st["active_id"])

    hres = remote_gpu.test_profile(st["active_id"])
    assert hres["ok"] is True
    assert "device" in hres

    # Mock heavy AI stages inside worker and verify round-trip
    def fake_separate(video: Path, work: Path, start=None, duration=None) -> Path:
        out = work / "vocals.wav"
        _make_wav(out, sr=44100, sec=0.2, ch=2)
        return out

    def fake_pitch(v: Path, model: str = "tiny", start: float = 0.0, duration=None, *, mix=None):
        t = np.asarray([0.0, 0.01, 0.02], dtype=np.float64)
        f0 = np.asarray([220.0, 221.0, 0.0], dtype=np.float32)
        cf = np.asarray([0.95, 0.92, 0.1], dtype=np.float32)
        return t, f0, cf

    def fake_whisper(wav: Path, model_size: str = "medium", device: str = "auto"):
        return [Word(w="xin", start=0.1, end=0.4), Word(w="chào", start=0.45, end=0.9)], "cuda"

    monkeypatch.setattr(vocals, "separate_vocals", fake_separate)
    monkeypatch.setattr(vocals, "compute_pitch", fake_pitch)
    monkeypatch.setattr(lyrics, "words_from_whisper_ex", fake_whisper)

    mix = _make_wav(tmp_path / "mix44k.wav", sr=44100, sec=0.2, ch=2)
    out_vocals = tmp_path / "out_vocals.wav"
    assert remote_gpu.separate_vocals_remote(mix, out_vocals) is True
    assert out_vocals.is_file() and out_vocals.stat().st_size > 44

    pitch_res = remote_gpu.compute_pitch_remote(out_vocals)
    assert pitch_res is not None
    times, f0, conf = pitch_res
    assert np.allclose(times, [0.0, 0.01, 0.02])
    assert np.allclose(f0, [220.0, 221.0, 0.0])
    assert np.allclose(conf, [0.95, 0.92, 0.1])

    asr_res = remote_gpu.transcribe_remote(mix, model_size="medium")
    assert asr_res is not None
    words, dev = asr_res
    assert dev == "cuda"
    assert [(w.w, w.start, w.end) for w in words] == [("xin", 0.1, 0.4), ("chào", 0.45, 0.9)]


def test_remote_gpu_unreachable_falls_back_gracefully(isolated_data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTOCLIP_ALLOW_REMOTE_IN_TEST", "1")
    monkeypatch.delenv("AUTOCLIP_DISABLE_REMOTE_GPU", raising=False)

    def broken_client(timeout: float = 120.0):
        def handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Kaggle session stopped", request=req)

        return httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout)

    monkeypatch.setattr(remote_gpu, "_http_client", broken_client)
    st = remote_gpu.upsert_profile(
        name="Dead Kaggle",
        provider="kaggle",
        url="https://dead-kaggle.trycloudflare.com",
        token="tok",
    )
    remote_gpu.set_config(enabled=True, active_id=st["active_id"])

    mix = _make_wav(tmp_path / "mix.wav")
    assert remote_gpu.separate_vocals_remote(mix, tmp_path / "vocals.wav") is False
    assert remote_gpu.compute_pitch_remote(mix) is None
    assert remote_gpu.transcribe_remote(mix) is None
    t_res = remote_gpu.test_profile(st["active_id"])
    assert t_res["ok"] is False


def test_studio_remote_gpu_endpoints_and_notebooks(isolated_data: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "load", lambda: {"access_token": ""})
    client = TestClient(studio_app.app)

    r = client.get("/api/remote-gpu")
    assert r.status_code == 200
    assert r.json()["profiles"] == []

    r_add = client.post(
        "/api/remote-gpu/profiles",
        json={
            "name": "Kaggle Acc 1",
            "provider": "kaggle",
            "url": "https://k1.trycloudflare.com",
            "token": "tok-1",
            "note": "Acc chinh",
        },
    )
    assert r_add.status_code == 200
    p1 = r_add.json()["profiles"][0]
    assert p1["has_token"] is True
    assert "token" not in p1

    r_add2 = client.post(
        "/api/remote-gpu/profiles",
        json={
            "name": "Kaggle Acc 2",
            "provider": "kaggle",
            "url": "https://k2.trycloudflare.com",
            "token": "tok-2",
        },
    )
    assert r_add2.status_code == 200
    p2 = [p for p in r_add2.json()["profiles"] if p["id"] != p1["id"]][0]

    r_cfg = client.put("/api/remote-gpu/config", json={"enabled": True, "active_id": p1["id"]})
    assert r_cfg.status_code == 200
    assert r_cfg.json()["enabled"] is True
    assert r_cfg.json()["active_id"] == p1["id"]

    # Notebooks download whitelist & traversal rejection
    for nb in ("kaggle_gpu_worker.ipynb", "kaggle_studio.ipynb"):
        nb_file = ROOT / "notebooks" / nb
        assert nb_file.is_file()
        parsed = json.loads(nb_file.read_text(encoding="utf-8"))
        assert parsed["nbformat"] == 4
        assert len(parsed["cells"]) >= 2

        resp = client.get(f"/api/notebooks/{nb}")
        assert resp.status_code == 200
        assert json.loads(resp.text)["nbformat"] == 4

    assert client.get("/api/notebooks/unknown.ipynb").status_code == 404
    assert client.get("/api/notebooks/..%2Fpyproject.toml").status_code == 404

    r_del = client.delete(f"/api/remote-gpu/profiles/{p2['id']}")
    assert r_del.status_code == 200
    assert len(r_del.json()["profiles"]) == 1

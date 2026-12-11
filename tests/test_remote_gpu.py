"""Tests cho Remote GPU (Kaggle/Colab/Server), đổi tài khoản và gpu_worker."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from autoclip_vn import gpu_worker, settings
from autoclip_vn.analysis import kaggle_api, lyrics, modal_api, remote_gpu, vocals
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

    def fake_pitch(v: Path, model: str = "tiny", start: float = 0.0, duration=None, *, mix=None, gate: bool = True):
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


def test_kaggle_api_auth_script_and_callback(isolated_data: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Credential parsing (raw kaggle.json vs KGAT_ token)
    u, k = kaggle_api.parse_kaggle_credentials("", '{"username":"thien","key":"legacy123"}')
    assert (u, k) == ("thien", "legacy123")
    assert "Authorization" in kaggle_api._auth_kwargs("thien", "KGAT_abc123")["headers"]
    assert kaggle_api._auth_kwargs("thien", "legacy123")["auth"] == ("thien", "legacy123")

    # 2. Generated worker script compiles cleanly as valid Python
    script = kaggle_api.build_worker_script(
        callback_url="https://cb.trycloudflare.com/cb/gpu-1",
        callback_secret="sec-xyz",
        worker_token="wtok-123",
    )
    compile(script, "<kaggle_worker_script>", "exec")
    assert "AUTOCLIP_WORKER_TOKEN" in script
    assert '"idle_minutes": 15' in script
    assert "gpufake" not in script

    # 3. Mock Kaggle REST API push + status
    seen_reqs: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_reqs.append(req)
        if req.url.path.endswith("/kernels/push"):
            body = json.loads(req.content.decode("utf-8"))
            assert body["enableGpu"] is True
            assert body["enableInternet"] is True
            assert body["kernelType"] == "script"
            assert body["slug"] == "thien/autoclip-vn-gpu-worker"
            return httpx.Response(200, json={"ref": "thien/autoclip-vn-gpu-worker", "versionNumber": 1})
        if req.url.path.endswith("/kernels/status"):
            return httpx.Response(200, json={"status": "complete", "failureMessage": ""})
        return httpx.Response(404)

    monkeypatch.setattr(
        kaggle_api,
        "_kaggle_client",
        lambda timeout=30.0: httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout),
    )

    push_out = kaggle_api.push_worker_kernel("thien", "KGAT_livekey", "autoclip-vn-gpu-worker", script)
    assert push_out["ref"] == "thien/autoclip-vn-gpu-worker"
    assert seen_reqs[0].headers["authorization"] == "Bearer KGAT_livekey"
    st_out = kaggle_api.get_kernel_status("thien", "KGAT_livekey", "autoclip-vn-gpu-worker")
    assert st_out["status"] == "complete"

    # 4. Worker /shutdown auth
    monkeypatch.setenv("AUTOCLIP_WORKER_TOKEN", "wtok-shutdown")
    monkeypatch.setenv("AUTOCLIP_WORKER_NO_EXIT", "1")
    wtc = TestClient(gpu_worker.worker_app)
    assert wtc.post("/shutdown").status_code == 401
    r_shut = wtc.post("/shutdown", headers={"Authorization": "Bearer wtok-shutdown"})
    assert r_shut.status_code == 200 and r_shut.json()["stopping"] is True

    # 5. Ephemeral callback server security & auto-activation
    st = remote_gpu.upsert_profile(
        name="Kaggle API Acc",
        provider="kaggle",
        kaggle_username="thien",
        kaggle_key="KGAT_livekey",
        kernel_slug="autoclip-vn-gpu-worker",
    )
    pid = st["active_id"]
    p0 = st["profiles"][0]
    assert p0["has_kaggle_key"] is True
    assert "kaggle_key" not in p0
    assert p0["url"] == ""

    def fake_on_ready(payload: dict):
        remote_gpu.update_profile_runtime(
            pid,
            enable_and_activate=True,
            url=str(payload["url"]),
            token="auto-wtok",
            last_ok=True,
            last_gpu=str(payload.get("gpu") or ""),
            launch_state="ready",
            launch_message="Connected",
        )

    srv, port, done = kaggle_api._start_callback_server(pid, "cb-secret-123", fake_on_ready)
    try:
        base = f"http://127.0.0.1:{port}"
        assert httpx.post(f"{base}/wrong", json={"secret": "cb-secret-123"}).status_code == 404
        assert httpx.post(f"{base}/cb/{pid}", json={"secret": "bad"}).status_code == 403
        ok = httpx.post(
            f"{base}/cb/{pid}",
            json={"secret": "cb-secret-123", "url": "https://t4-live.trycloudflare.com", "gpu": "Tesla T4"},
        )
        assert ok.status_code == 200 and done.is_set()
    finally:
        srv.shutdown()
        srv.server_close()

    after = remote_gpu.public_state()
    assert after["enabled"] is True
    assert after["active_id"] == pid
    assert after["profiles"][0]["url"] == "https://t4-live.trycloudflare.com"
    assert after["profiles"][0]["last_gpu"] == "Tesla T4"
    assert after["profiles"][0]["has_token"] is True

    # 6. Studio API endpoints for 1-click Kaggle start & stop
    monkeypatch.setattr(settings, "load", lambda: {"access_token": ""})
    monkeypatch.setattr(kaggle_api, "launch_kaggle_profile", lambda p: remote_gpu.update_profile_runtime(p, launch_state="queued"))
    monkeypatch.setattr(kaggle_api, "stop_kaggle_profile", lambda p: remote_gpu.update_profile_runtime(p, launch_state="stopped"))
    stc = TestClient(studio_app.app)
    r_kstart = stc.post(f"/api/remote-gpu/kaggle/start/{pid}")
    assert r_kstart.status_code == 200
    assert r_kstart.json()["profiles"][0]["launch_state"] == "queued"
    r_kstop = stc.post(f"/api/remote-gpu/kaggle/stop/{pid}")
    assert r_kstop.status_code == 200
    assert r_kstop.json()["profiles"][0]["launch_state"] == "stopped"


def test_public_tunnel_falls_back_from_cloudflared_429(monkeypatch: pytest.MonkeyPatch):
    class DummyProc:
        def poll(self):
            return None

    monkeypatch.delenv("AUTOCLIP_TUNNEL_PROVIDER", raising=False)
    monkeypatch.setattr(gpu_worker, "_has_local_cloudflared", lambda: True)
    monkeypatch.setattr(
        gpu_worker,
        "start_cloudflared_tunnel",
        lambda port, timeout=15.0: (_ for _ in ()).throw(RuntimeError("status 429")),
    )
    monkeypatch.setattr(
        gpu_worker,
        "start_pinggy_tunnel",
        lambda port, timeout=20.0: (DummyProc(), "https://fast.run.pinggy-free.link"),
    )
    monkeypatch.setattr(
        gpu_worker,
        "start_localhost_run_tunnel",
        lambda port, timeout=20.0: (DummyProc(), "https://abc123.lhr.life"),
    )
    proc, url = gpu_worker.start_public_tunnel(8765)
    assert isinstance(proc, DummyProc)
    assert url == "https://fast.run.pinggy-free.link"

    # Also falls back to localhost.run if pinggy fails too
    monkeypatch.setattr(
        gpu_worker,
        "start_pinggy_tunnel",
        lambda port, timeout=20.0: (_ for _ in ()).throw(RuntimeError("pinggy down")),
    )
    _, url2 = gpu_worker.start_public_tunnel(8765)
    assert url2 == "https://abc123.lhr.life"


def test_accelerators_tpu_idle_usage_and_health_telemetry(isolated_data: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Idle minutes & accelerator validation
    with pytest.raises(ValueError):
        remote_gpu.normalize_accelerator("invalid_xpu")
    with pytest.raises(ValueError):
        remote_gpu.normalize_idle_minutes(3)
    with pytest.raises(ValueError):
        remote_gpu.normalize_idle_minutes(240)
    assert remote_gpu.normalize_idle_minutes(0) == 0
    assert remote_gpu.normalize_idle_minutes("22") == 22

    assert remote_gpu.normalize_accelerator("gpu_t4") == "gpu_t4x2"
    assert remote_gpu.normalize_accelerator("gpu_p100") == "gpu_t4x2"

    for acc_id in ("gpu_t4", "gpu_t4x2", "gpu_p100", "tpu_vm"):
        scr = kaggle_api.build_worker_script(
            callback_url="https://cb.pinggy.link/cb/p1",
            callback_secret="sec",
            worker_token="wtok",
            idle_minutes=20,
            accelerator=acc_id,
        )
        compile(scr, f"<kaggle_{acc_id}>", "exec")
        assert '"idle_minutes": 20' in scr
        assert '--no-deps "faster-whisper>=1.1.0"' in scr

    # 2. Push TPU kernel + 400 retry fallback without machineShape
    calls: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/kernels/push"):
            body = json.loads(req.content.decode("utf-8"))
            calls.append(body)
            if "machineShape" in body:
                return httpx.Response(400, json={"message": "Unsupported machineShape"})
            return httpx.Response(200, json={"ref": "thien/tpu-worker", "versionNumber": 2})
        return httpx.Response(404)

    monkeypatch.setattr(
        kaggle_api,
        "_kaggle_client",
        lambda timeout=30.0: httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout),
    )
    out = kaggle_api.push_worker_kernel("thien", "KGAT_livekey", "tpu-worker", "print('hi')", accelerator="tpu_vm")
    assert out["ref"] == "thien/tpu-worker"
    assert len(calls) == 2
    assert calls[0]["enableGpu"] is False and calls[0]["enableTpu"] is True and calls[0]["machineShape"] == "TpuV5E8"
    assert "machineShape" not in calls[1] and calls[1]["enableTpu"] is True

    # 3. Weekly GPU vs TPU usage tracking & reset via Studio endpoint
    st = remote_gpu.upsert_profile(
        name="Kaggle TPU",
        provider="kaggle",
        kaggle_username="thien",
        kaggle_key="KGAT_tpu",
        accelerator="tpu_vm",
        idle_minutes=25,
    )
    pid = st["active_id"]
    prof0 = st["profiles"][0]
    assert prof0["accelerator"] == "tpu_vm"
    assert prof0["quota_pool"] == "tpu"
    assert prof0["weekly_limit_hours"] == 20
    assert prof0["idle_minutes"] == 25

    import time as _time
    remote_gpu.update_profile_runtime(
        pid,
        enable_and_activate=True,
        launch_state="ready",
        url="https://tpu.pinggy.link",
        session_started_at=int(_time.time()) - 1800,
        session_last_sync=int(_time.time()) - 1800,
        session_quota_pool="tpu",
    )
    st_after = remote_gpu.public_state()
    assert st_after["profiles"][0]["tpu_hours_week"] >= 0.49
    assert st_after["profiles"][0]["gpu_hours_week"] == 0.0

    monkeypatch.setattr(settings, "load", lambda: {"access_token": ""})
    stc = TestClient(studio_app.app)
    r_rg = stc.get("/api/remote-gpu")
    assert r_rg.status_code == 200
    assert len(r_rg.json()["accelerators"]) == 2
    assert {a["id"] for a in r_rg.json()["accelerators"]} == {"gpu_t4x2", "tpu_vm"}
    r_rst = stc.post(f"/api/remote-gpu/usage/reset/{pid}")
    assert r_rst.status_code == 200
    assert r_rst.json()["profiles"][0]["tpu_hours_week"] == 0.0

    # 4. /health reports uptime & idle_remaining_s without resetting idle counter
    monkeypatch.setenv("AUTOCLIP_WORKER_TOKEN", "wtok-h")
    monkeypatch.setattr(gpu_worker, "_idle_limit_s", 900.0)
    monkeypatch.setattr(gpu_worker, "_last_activity", gpu_worker.time.monotonic() - 120.0)
    monkeypatch.setattr(gpu_worker, "_requests_handled", 3)
    wtc = TestClient(gpu_worker.worker_app)
    h1 = wtc.get("/health", headers={"Authorization": "Bearer wtok-h"}).json()
    h2 = wtc.get("/health", headers={"Authorization": "Bearer wtok-h"}).json()
    assert h1["idle_limit_s"] == 900
    assert h1["idle_s"] >= 120 and h2["idle_s"] >= 120
    assert 0 <= h1["idle_remaining_s"] <= 785
    assert h1["requests_handled"] == 3 and h2["requests_handled"] == 3

    # 5. Graceful shutdown stops registered server & tunnel without orphan process
    class FakeSrv:
        should_exit = False

    class FakeTun:
        pid = -1
        stopped = False

        def poll(self):
            return None if not self.stopped else 0

        def terminate(self):
            self.stopped = True

        def kill(self):
            self.stopped = True

    fsrv, ftun = FakeSrv(), FakeTun()
    monkeypatch.setenv("AUTOCLIP_WORKER_NO_EXIT", "1")
    monkeypatch.setattr(gpu_worker, "_runtime_server", fsrv)
    monkeypatch.setattr(gpu_worker, "_runtime_tunnel", ftun)
    assert wtc.post("/shutdown", headers={"Authorization": "Bearer wtok-h"}).status_code == 200
    assert fsrv.should_exit is True and ftun.stopped is True


def test_security_flac_and_regression_guards(isolated_data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os

    # 1. follow_redirects=False on both remote client & kaggle API client
    assert remote_gpu._http_client(timeout=10.0).follow_redirects is False
    assert kaggle_api._kaggle_client(timeout=10.0).follow_redirects is False

    # 2. test_profile must not leak stored bearer token or mutate state on cross-origin URL override
    st = remote_gpu.upsert_profile(
        name="Origin Guard",
        provider="kaggle",
        url="https://trusted-worker.pinggy.link",
        token="top-secret-worker-token",
        idle_minutes=15,
    )
    pid = st["active_id"]
    remote_gpu.update_profile_runtime(pid, last_ok=True, last_idle_remaining_s=720)
    seen_auth: list[str] = []

    def ssrf_handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization", ""))
        return httpx.Response(200, json={"ok": True, "device": "cuda"})

    monkeypatch.setattr(
        remote_gpu,
        "_http_client",
        lambda timeout=15.0: httpx.Client(transport=httpx.MockTransport(ssrf_handler), timeout=timeout),
    )
    res_cross = remote_gpu.test_profile(pid, url="https://evil-attacker.example.com")
    assert res_cross["ok"] is True
    assert seen_auth == [""]

    # Cross-origin URL override also leaves stored last_idle_remaining_s untouched; explicit None clears it
    assert remote_gpu.get_profile(pid)["last_idle_remaining_s"] == 720
    remote_gpu.update_profile_runtime(pid, last_idle_remaining_s=None)
    assert remote_gpu.get_profile(pid)["last_idle_remaining_s"] is None

    # 3. _stop_tunnel_proc never kills our own PGID and uses proc.terminate()
    class SamePgProc:
        pid = 999999
        terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.terminated = True

    sp = SamePgProc()
    killed_pgs: list[int] = []
    monkeypatch.setattr(os, "getpgid", lambda pid: os.getpgrp(), raising=False)
    monkeypatch.setattr(os, "killpg", lambda pg, sig: killed_pgs.append(pg), raising=False)
    gpu_worker._stop_tunnel_proc(sp)
    assert sp.terminated is True and killed_pgs == []

    # 4. FLAC slice encoding + invalid non-audio payload rejection
    wav_in = _make_wav(tmp_path / "long_src.wav", sr=44100, sec=3.0, ch=2)
    encoded, mime, was_sliced = remote_gpu._encode_audio_slice(wav_in, tmp_path, start=1.0, duration=1.0)
    assert was_sliced is True
    assert mime in ("audio/flac", "audio/wav")
    assert remote_gpu._is_valid_audio_payload(encoded.read_bytes()) is True
    assert remote_gpu._is_valid_audio_payload(b"<html>502 bad gateway</html>") is False

    # Worker /separate-vocals rejecting non-audio payload gracefully falls back without writing garbage
    monkeypatch.setenv("AUTOCLIP_ALLOW_REMOTE_IN_TEST", "1")
    monkeypatch.delenv("AUTOCLIP_DISABLE_REMOTE_GPU", raising=False)
    remote_gpu.set_config(enabled=True, active_id=pid)
    remote_gpu.update_profile_runtime(pid, enable_and_activate=True, url="https://mock.pinggy.link", token="tok")

    def bad_audio_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"NOT_AUDIO_GARBAGE", headers={"content-type": "text/html"})

    monkeypatch.setattr(
        remote_gpu,
        "_http_client",
        lambda timeout=120.0: httpx.Client(transport=httpx.MockTransport(bad_audio_handler), timeout=timeout),
    )
    out_bad = tmp_path / "bad_vocals.wav"
    assert remote_gpu.separate_vocals_remote(wav_in, out_bad, start=0.5, duration=1.0) is False
    assert not out_bad.exists()

    # 5. _window_name handles duration=None without crash
    assert vocals._window_name(12.5, None) == "vocals_12.50_end.wav"

    # 6. get_kernel_error_tail uses cleaned API key from raw kaggle.json
    captured_auth: list[Any] = []

    def err_handler(req: httpx.Request) -> httpx.Response:
        captured_auth.append(req.headers.get("authorization"))
        return httpx.Response(200, json={"log": json.dumps([{"stream_name": "stderr", "data": "BOOM"}])})

    monkeypatch.setattr(
        kaggle_api,
        "_kaggle_client",
        lambda timeout=20.0: httpx.Client(transport=httpx.MockTransport(err_handler), timeout=timeout),
    )
    tail = kaggle_api.get_kernel_error_tail("", '{"username":"thien","key":"legacy123"}', "autoclip-vn-gpu-worker")
    assert "BOOM" in tail
    assert captured_auth and str(captured_auth[0]).startswith("Basic ")

    # 7. _without_remote tracks _active_requests to block idle shutdown while busy
    assert gpu_worker._active_requests == 0
    with gpu_worker._without_remote():
        assert gpu_worker._active_requests == 1
    assert gpu_worker._active_requests == 0

    # 8. words_from_whisper_ex retries once without VAD when first VAD pass returns [] on rms > 1e-3
    from autoclip_vn.models import Word as _Word
    vad_calls: list[bool] = []

    class _FakeSeg:
        no_speech_prob = 0.05
        avg_logprob = -0.2
        text = "nỗi đau"

        class _W:
            word = "nỗi"
            start = 0.2
            end = 0.55

        words = [_W()]

    class _FakeModel:
        def transcribe(self, audio, language="vi", **kw):
            vad_calls.append(bool(kw.get("vad_filter")))
            return ([] if kw.get("vad_filter") else [_FakeSeg()]), None

    monkeypatch.setattr(lyrics, "_get_whisper_model", lambda m, d, c: _FakeModel())
    monkeypatch.setattr(lyrics, "_load_whisper_audio", lambda p: np.ones(16000, dtype=np.float32) * 0.1)
    monkeypatch.setenv("AUTOCLIP_DISABLE_REMOTE_GPU", "1")
    w_list, w_dev = lyrics.words_from_whisper_ex(wav_in, model_size="medium", device="cpu")
    assert w_dev == "cpu"
    assert vad_calls == [True, False]
    assert len(w_list) == 1 and w_list[0].w == "nỗi"


def test_modal_credentials_script_cost_and_studio_api(isolated_data: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Credential parsing: direct, JSON, and ~/.modal.toml
    assert remote_gpu.parse_modal_credentials("ak-12345678", "as-secret123") == ("ak-12345678", "as-secret123")
    assert remote_gpu.parse_modal_credentials('{"token_id":"ak-json1","token_secret":"as-json2"}', "") == (
        "ak-json1",
        "as-json2",
    )
    toml_txt = '[default]\ntoken_id = "ak-toml99"\ntoken_secret = "as-toml88"\nactive = true\n'
    assert remote_gpu.parse_modal_credentials(toml_txt, "") == ("ak-toml99", "as-toml88")

    # 2. Modal GPU & scaledown_window validation
    assert remote_gpu.normalize_accelerator("L4", provider="modal") == "modal_l4"
    assert remote_gpu.normalize_accelerator("modal_a10g", provider="modal") == "modal_a10g"
    with pytest.raises(ValueError):
        remote_gpu.normalize_accelerator("gpu_t4x2", provider="modal")
    assert remote_gpu.normalize_idle_minutes("", provider="modal") == 5
    assert remote_gpu.normalize_idle_minutes(20, provider="modal") == 20
    with pytest.raises(ValueError):
        remote_gpu.normalize_idle_minutes(25, provider="modal")
    with pytest.raises(ValueError):
        remote_gpu.normalize_idle_minutes(0, provider="modal")

    # 3. Generated Modal v1.0+ app script compiles cleanly (local & git clone modes) without hardcoded secrets
    for local_mode in (True, False):
        scr = modal_api.build_modal_app_script(
            app_name="My Modal Worker!",
            gpu="modal_l4",
            idle_minutes=10,
            local_source=local_mode,
        )
        compile(scr, f"<modal_script_{local_mode}>", "exec")
        assert "APP_NAME = 'my-modal-worker'" in scr
        assert "GPU_TYPE = 'L4'" in scr
        assert "SCALEDOWN_S = 600" in scr
        assert "--no-deps" in scr
        assert "autoclip-vn-models" in scr
        assert "AUTOCLIP_DEPLOY_WORKER_TOKEN" in scr
        assert "@modal.concurrent(max_inputs=4)" in scr
        assert "@modal.asgi_app()" in scr

    # Standalone script syntax check
    standalone = (ROOT / "notebooks" / "modal_gpu_worker.py").read_text(encoding="utf-8")
    compile(standalone, "<modal_gpu_worker.py>", "exec")

    # 4. ANSI URL extraction
    ansi_log = "\x1b[32m✓ Created web function worker_app => https://kym--autoclip-vn-gpu-worker-worker-app.modal.run\x1b[0m"
    assert modal_api._extract_modal_url(ansi_log) == "https://kym--autoclip-vn-gpu-worker-worker-app.modal.run"

    # 5. Upsert Modal profile, redaction, serverless usage (no idle wall-clock accrual / auto-expiry)
    st = remote_gpu.upsert_profile(
        name="Modal L4 Test",
        provider="modal",
        modal_token_id="ak-abcdef123456",
        modal_token_secret="as-topsecretvalue",
        modal_app_name="AutoClip Modal Test",
        accelerator="modal_l4",
        idle_minutes=5,
    )
    pid = st["active_id"]
    p0 = st["profiles"][0]
    assert p0["provider"] == "modal"
    assert p0["has_modal_token"] is True
    assert p0["modal_token_id_hint"] == "ak-abc…"
    assert "modal_token_secret" not in p0 and "modal_token_id" not in p0
    assert p0["modal_app_name"] == "autoclip-modal-test"

    import time as _time
    old_ts = int(_time.time()) - 3600
    remote_gpu.update_profile_runtime(
        pid,
        enable_and_activate=True,
        launch_state="ready",
        url="https://kym--autoclip-modal-test-worker-app.modal.run",
        last_ok=True,
        last_checked=old_ts,
        session_started_at=old_ts,
        session_last_sync=old_ts,
    )
    st_public = remote_gpu.public_state()
    p_pub = st_public["profiles"][0]
    assert p_pub["launch_state"] == "ready"
    assert p_pub["modal_cost_usd_month"] == 0.0

    # Active AI request accrues ~elapsed_s cost
    remote_gpu._note_remote_success(pid, elapsed_s=30.0)
    p_after = remote_gpu.public_state()["profiles"][0]
    assert p_after["modal_hours_month"] > 0.0
    assert p_after["modal_cost_usd_month"] > 0.0

    # 6. Studio API endpoints: metadata, mocked deploy/stop, reset usage, and standalone script download
    monkeypatch.setattr(settings, "load", lambda: {"access_token": ""})
    stc = TestClient(studio_app.app)
    rg = stc.get("/api/remote-gpu")
    assert rg.status_code == 200
    j = rg.json()
    assert len(j["modal_accelerators"]) == 4
    assert isinstance(j["modal_sdk_installed"], bool)

    rst = stc.post(f"/api/remote-gpu/usage/reset/{pid}")
    assert rst.status_code == 200
    assert rst.json()["profiles"][0]["modal_cost_usd_month"] == 0.0

    nb = stc.get("/api/notebooks/modal_gpu_worker.py")
    assert nb.status_code == 200 and "@modal.asgi_app()" in nb.text

    class FakeModalProc:
        def __init__(self, lines: list[str], rc: int = 0):
            self.stdout = iter(lines)
            self._rc = rc

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc

        def terminate(self):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(modal_api, "find_modal_cmd", lambda: ["modal"])
    monkeypatch.setattr(
        modal_api.subprocess,
        "Popen",
        lambda *a, **kw: FakeModalProc(["✓ Deployed https://kym--autoclip-modal-test-worker-app.modal.run\n"], rc=0),
    )
    r_start = stc.post(f"/api/remote-gpu/modal/start/{pid}")
    assert r_start.status_code == 200
    # Wait briefly for background deploy watcher thread to record ready URL
    for _ in range(30):
        cur = remote_gpu.get_profile(pid)
        if cur and cur.get("launch_state") == "ready":
            break
        _time.sleep(0.05)
    cur = remote_gpu.get_profile(pid)
    assert cur is not None and cur["launch_state"] == "ready"
    assert cur["url"] == "https://kym--autoclip-modal-test-worker-app.modal.run"

    stop_cmds: list[list[str]] = []
    # Không phụ thuộc Modal CLI cài sẵn trên máy (CI không có): giả lập SDK đã cài để đi qua nhánh `modal app stop`.
    monkeypatch.setattr(modal_api, "is_modal_installed", lambda: True)
    monkeypatch.setattr(modal_api, "find_modal_cmd", lambda: ["modal"])
    monkeypatch.setattr(
        modal_api.subprocess,
        "run",
        lambda cmd, **kw: stop_cmds.append(list(cmd)),
    )
    r_stop = stc.post(f"/api/remote-gpu/modal/stop/{pid}")
    assert r_stop.status_code == 200
    assert r_stop.json()["profiles"][0]["launch_state"] == "stopped"
    assert any(cmd[-4:] == ["app", "stop", "-y", "autoclip-modal-test"] for cmd in stop_cmds)

    # 7. Modal SDK install & token verification endpoints
    state_installed = {"ok": False}
    install_cmds: list[list[str]] = []

    class _FakeRunRes:
        def __init__(self, rc: int = 0, stdout: str = "", stderr: str = ""):
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    def fake_install_run(cmd, **kw):
        install_cmds.append(list(cmd))
        state_installed["ok"] = True
        return _FakeRunRes(0, "Installed modal 1.7.0")

    monkeypatch.setattr(modal_api, "is_modal_installed", lambda: state_installed["ok"])
    monkeypatch.setattr(modal_api, "_modal_version", lambda: "1.7.0")
    monkeypatch.setattr(modal_api.subprocess, "run", fake_install_run)
    r_inst = stc.post("/api/remote-gpu/modal/install-sdk")
    assert r_inst.status_code == 200 and r_inst.json()["modal_sdk_installed"] is True
    assert r_inst.json()["already_installed"] is False
    assert install_cmds and "modal>=1.0" in install_cmds[0]

    # Missing token returns 422
    r_v_missing = stc.post("/api/remote-gpu/modal/verify-token", json={"modal_token_id": "ak-only"})
    assert r_v_missing.status_code == 422

    # Valid stored token + failure secret redaction
    monkeypatch.setattr(
        modal_api.subprocess,
        "run",
        lambda cmd, **kw: _FakeRunRes(0, "ap-123"),
    )
    r_v_ok = stc.post("/api/remote-gpu/modal/verify-token", json={"id": pid})
    assert r_v_ok.status_code == 200 and r_v_ok.json()["ok"] is True

    monkeypatch.setattr(
        modal_api.subprocess,
        "run",
        lambda cmd, **kw: _FakeRunRes(1, "", "Auth failed for secret as-secretleak99"),
    )
    r_v_fail = stc.post(
        "/api/remote-gpu/modal/verify-token",
        json={"modal_token_id": "ak-12345678", "modal_token_secret": "as-secretleak99"},
    )
    assert r_v_fail.status_code == 200 and r_v_fail.json()["ok"] is False
    assert "as-secretleak99" not in r_v_fail.json()["error"]


def test_phase1_redact_profile_non_kaggle_modal_clears_quota_fields():
    from autoclip_vn.analysis import remote_gpu

    for prov in ("colab", "server"):
        redacted = remote_gpu._redact_profile(
            {
                "id": f"{prov}_1",
                "provider": prov,
                "name": prov.upper(),
                "accelerator": "nvidia-tesla-t4",
                "accelerator_label": "stale-label",
                "quota_pool": "gpu",
                "weekly_limit_hours": 30.0,
            }
        )
        assert redacted["accelerator_label"] == ""
        assert redacted["quota_pool"] == ""
        assert redacted["weekly_limit_hours"] == 0


def test_phase1_modal_redact_secrets_strips_ansi_escapes():
    from autoclip_vn.analysis import modal_api

    cleaned = modal_api._redact_secrets("\x1b[31merr as-secret999\x1b[0m", ["as-secret999"])
    assert "\x1b[" not in cleaned
    assert "as-secret999" not in cleaned
    assert "***" in cleaned


def test_phase1_modal_note_remote_success_no_warm_gap_double_count(isolated_data: Path, monkeypatch):
    t0 = 1_700_000_000
    monkeypatch.setattr(remote_gpu.time, "time", lambda: t0)
    st = remote_gpu.upsert_profile(
        name="Modal L4",
        provider="modal",
        url="https://demo--worker.modal.run",
        accelerator="modal_l4",
        idle_minutes=5,
    )
    pid = st["active_id"]

    # First call: no prev_checked -> billed_s = max(1, 20.0, 0) = 20s
    remote_gpu._note_remote_success(pid, elapsed_s=20.0)
    p1 = remote_gpu.get_profile(pid)
    assert p1["modal_active_seconds_month"] == pytest.approx(20.0, abs=0.5)

    # Second call 30s later (within 5m warm window), elapsed_s=20s -> warm_gap_s=30s -> adds max(1, 20, 30)=30s (total 50s, not 70s)
    monkeypatch.setattr(remote_gpu.time, "time", lambda: t0 + 30)
    remote_gpu._note_remote_success(pid, elapsed_s=20.0)
    p2 = remote_gpu.get_profile(pid)
    assert p2["modal_active_seconds_month"] == pytest.approx(50.0, abs=0.5)


def test_phase1_stop_profile_worker_unreachable_clears_last_error(isolated_data: Path, monkeypatch):
    st = remote_gpu.upsert_profile(
        name="Kaggle T4",
        provider="kaggle",
        url="https://nonexistent.invalid",
        token="tok",
    )
    pid = st["active_id"]
    remote_gpu.update_profile_runtime(pid, last_ok=False, last_error="Không kết nối được")

    def broken_client(timeout: float = 15.0):
        def handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("[Errno -2] Name or service not known", request=req)

        return httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout)

    monkeypatch.setattr(remote_gpu, "_http_client", broken_client)
    res = remote_gpu.stop_profile_worker(pid)
    assert res["active_id"] == pid
    assert len(res["profiles"]) == 1
    assert res["profiles"][0]["launch_state"] == "stopped"
    assert res["profiles"][0]["last_error"] == ""
    prof = remote_gpu.get_profile(pid)
    assert prof["launch_state"] == "stopped"
    assert prof["last_error"] == ""
    assert "[Errno -2]" not in prof["launch_message"]
    assert "đã đóng trước đó" in prof["launch_message"]


def test_phase1_separate_vocals_remote_http_404_trips_error(isolated_data: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOCLIP_ALLOW_REMOTE_IN_TEST", "1")
    monkeypatch.delenv("AUTOCLIP_DISABLE_REMOTE_GPU", raising=False)
    st = remote_gpu.upsert_profile(
        name="Kaggle HTTP404",
        provider="kaggle",
        url="https://worker.example.com",
        token="tok",
    )
    pid = st["active_id"]
    remote_gpu.set_config(enabled=True, active_id=pid)
    remote_gpu.update_profile_runtime(pid, last_ok=True)
    mix = _make_wav(tmp_path / "in.wav")

    def http_404_client(timeout: float = 120.0):
        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"detail": "Not Found"}, request=req)

        return httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout)

    monkeypatch.setattr(remote_gpu, "_http_client", http_404_client)
    ok = remote_gpu.separate_vocals_remote(mix, tmp_path / "out_vocals.wav")
    assert ok is False
    prof = remote_gpu.get_profile(pid)
    assert prof["last_ok"] is False
    assert "404" in prof["last_error"]



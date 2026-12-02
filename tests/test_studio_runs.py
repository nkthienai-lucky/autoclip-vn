import asyncio
import json
import os

import pytest
from fastapi.testclient import TestClient

from autoclip_vn import settings
from autoclip_vn.res import Budget
from autoclip_vn.studio import db, worker


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    from autoclip_vn.studio import app as appmod

    appmod._fails.clear()
    appmod._lease_clients.clear()
    appmod._shutting_down.clear()
    appmod.worker._stop.clear()
    return TestClient(appmod.app), appmod


class FakeRequest:
    def __init__(self):
        self.gone = False

    async def is_disconnected(self):
        return self.gone


def test_events_require_auth_when_token_set(client):
    c, _ = client
    c.put("/api/settings", json={"access_token": "abc"})
    assert c.get("/api/events").status_code == 401
    assert c.get("/api/jobs/1/events").status_code == 401
    assert c.get("/api/resources").status_code == 401
    assert c.get("/api/jobs/1/runs").status_code == 401


def test_events_route_headers_and_404(client):
    c, appmod = client
    assert c.get("/api/jobs/99/events").status_code == 404
    r = asyncio.run(appmod.events(FakeRequest()))
    assert r.media_type == "text/event-stream"
    assert r.headers["cache-control"] == "no-cache" and r.headers["x-accel-buffering"] == "no"


def test_events_stream_emits_changes_only_and_stops_on_disconnect(client):
    _, appmod = client
    jid = db.create("notcao", "x", {})

    async def scenario():
        req = FakeRequest()
        gen = appmod.event_stream(req, poll=0.05, keepalive=0.3)
        first = await asyncio.wait_for(gen.__anext__(), 2)
        assert first.startswith(": connected")
        # không đổi gì -> chỉ có keepalive, không có data
        quiet = await asyncio.wait_for(gen.__anext__(), 2)
        assert quiet.startswith(": keepalive")
        await asyncio.to_thread(db.update, jid, status="running", stage="asr", progress=0.4)
        ev = await asyncio.wait_for(gen.__anext__(), 2)
        assert ev.startswith("data: ")
        d = json.loads(ev[6:])
        assert d == {"job": jid, "kind": "notcao", "status": "running", "stage": "asr", "progress": 0.4}
        # cập nhật lại cùng giá trị -> không phát sự kiện mới (chỉ keepalive)
        await asyncio.to_thread(db.update, jid, status="running", stage="asr", progress=0.4)
        nxt = await asyncio.wait_for(gen.__anext__(), 2)
        assert nxt.startswith(": keepalive")
        req.gone = True
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(gen.__anext__(), 2)

    asyncio.run(scenario())


def test_single_job_stream_ends_on_terminal(client):
    _, appmod = client
    a, b = db.create("notcao", "x", {}), db.create("notcao", "y", {})

    async def scenario():
        gen = appmod.event_stream(FakeRequest(), b, poll=0.05)
        await asyncio.wait_for(gen.__anext__(), 2)
        await asyncio.to_thread(db.update, a, status="running")  # job khác: bị lọc
        await asyncio.to_thread(db.update, b, status="done", progress=1.0)
        ev = json.loads((await asyncio.wait_for(gen.__anext__(), 2))[6:])
        assert ev["job"] == b and ev["status"] == "done"
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(gen.__anext__(), 2)

    asyncio.run(scenario())


def test_runs_recorded_per_stage_with_cached_flag(client):
    c, _ = client
    jid = db.create("notcao", "x", {})
    db.record_run(jid, "ingest", "done", False, 1.5)
    db.record_run(jid, "lyrics", "done", True, 0.0)
    runs = c.get(f"/api/jobs/{jid}/runs").json()
    assert [(r["stage"], r["status"], r["cached"]) for r in runs] == [("ingest", "done", False), ("lyrics", "done", True)]
    assert runs[0]["seconds"] == 1.5 and runs[0]["started"] and runs[0]["finished"]
    assert c.get("/api/jobs/999/runs").status_code == 404


def test_resources_endpoint_shape_without_nvml(client, monkeypatch):
    c, appmod = client
    import autoclip_vn.sched as sched

    def no_nvml(*a, **k):
        return Budget(gpu_mb=0, cpu_threads=3, ram_mb=1000, net=4, nvenc=3, gpu_total_mb=0, ram_total_mb=2000)

    monkeypatch.setattr(sched, "read_budget", no_nvml)
    monkeypatch.setattr(sched.LeaseClient.__init__, "__defaults__", (no_nvml,))
    r = c.get("/api/resources")
    assert r.status_code == 200
    d = r.json()
    assert d["budget"]["gpu_mb"] == 0 and d["budget"]["nvml"] is False
    assert d["leases"] == [] and d["usage"]["gpu_mb"] == 0 and "max_jobs" in d


def test_resources_with_fake_budget_and_lease(client):
    c, appmod = client
    from autoclip_vn.sched import LeaseClient
    from autoclip_vn.res import Res

    b = Budget(gpu_mb=5000, cpu_threads=6, ram_mb=8000, net=4, nvenc=3, gpu_total_mb=6000, ram_total_mb=9000)
    db.conn()
    lc = LeaseClient(settings.DATA / "studio.db", budget=lambda: b)
    appmod._lease_clients[str(settings.DATA / "studio.db")] = lc
    with lc.acquire(Res(gpu_mb=1000, cpu_threads=2), job_id=7, stage="demucs"):
        d = c.get("/api/resources").json()
    assert d["budget"]["nvml"] is True and d["budget"]["gpu_mb"] == 5000
    assert d["usage"]["gpu_mb"] == 1000 and d["usage"]["cpu_threads"] == 2
    assert d["leases"][0]["stage"] == "demucs" and d["leases"][0]["job_id"] == 7


@pytest.mark.parametrize("cores,gpu,want", [(16, True, 4), (8, True, 2), (2, True, 1), (64, True, 4),
                                            (16, False, 2), (8, False, 1), (4, False, 1), (64, False, 2)])
def test_max_jobs_zero_means_auto(client, monkeypatch, cores, gpu, want):
    from autoclip_vn import config

    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    monkeypatch.setattr(config, "torch_device", lambda: "cuda" if gpu else "cpu")
    settings.save({"max_jobs": 0})
    assert worker.max_jobs() == want
    settings.save({"max_jobs": 3})
    assert worker.max_jobs() == 3


@pytest.mark.parametrize("v", [0, 1, 8])
def test_settings_accept_max_jobs_0_to_8(client, v):
    c, _ = client
    assert c.put("/api/settings", json={"max_jobs": v}).json()["max_jobs"] == v
    assert c.put("/api/settings", json={"max_jobs": 9}).status_code == 422
    assert c.put("/api/settings", json={"max_jobs": -1}).status_code == 422


def test_events_stream_exits_on_shutdown(client):
    _, appmod = client

    async def run_flag(trigger):
        gen = appmod.event_stream(FakeRequest(), poll=0.05, keepalive=10.0)
        first = await asyncio.wait_for(gen.__anext__(), 2)
        assert first.startswith(": connected")
        trigger()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(gen.__anext__(), 1)

    asyncio.run(run_flag(appmod._shutting_down.set))
    appmod._shutting_down.clear()
    asyncio.run(run_flag(appmod.worker._stop.set))
    appmod.worker._stop.clear()


def test_cli_serve_passes_graceful_shutdown_timeout(monkeypatch, tmp_path):
    import uvicorn
    from typer.testing import CliRunner

    from autoclip_vn.cli import app as cli_app

    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setenv("AUTOCLIP_BIND", "")
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(kw))
    r = CliRunner().invoke(cli_app, ["serve"])
    assert r.exit_code == 0
    assert seen["timeout_graceful_shutdown"] == 2


def test_ui_resources_bar_does_not_double_count_leased_vram():
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "autoclip_vn" / "studio" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "b.gpu_mb+u.gpu_mb" not in html
    assert "item('VRAM',u.gpu_mb,b.gpu_mb,' MB')" in html

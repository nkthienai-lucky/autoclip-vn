"""Kiểm thử API /api/discover* và CLI `discover` (chỉ giả lập, không mạng)."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from autoclip_vn import cli, config, settings
from autoclip_vn.studio import app as studio_app, db
from tests.discover_stubs import FakeSearcher, make_video


@pytest.fixture()
def studio_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(config, "llm_config", lambda: config.LLMConfig("", "", ""))
    # Không khởi động worker nền thật trong test API
    monkeypatch.setattr(studio_app.worker, "start", lambda: None)
    monkeypatch.setattr(studio_app.worker, "stop", lambda: None)
    fake = FakeSearcher(
        {
            "nhac chill": [
                make_video("a1", title="Tình ca chiều mưa", view_count=600_000, like_count=30_000),
                make_video("a2", title="Gió thoảng đêm khuya", view_count=200_000, like_count=10_000),
            ],
            "nhac chill live": [
                make_video("a3", title="Ánh sao trên cao", view_count=900_000, like_count=45_000),
            ],
        },
        urls={
            "https://www.youtube.com/playlist?list=PL99": [
                make_video("u1", title="Bài hát Playlist 1"),
                make_video("u2", title="Bài hát khác biệt hoàn toàn"),
            ]
        },
    )
    monkeypatch.setattr(studio_app, "_searcher", lambda: fake)
    monkeypatch.setattr(cli, "_discover_searcher", lambda: fake)
    return TestClient(studio_app.app), fake


def test_discover_url_ssrf_guard(studio_env):
    c, _ = studio_env
    for bad in [
        "file:///etc/passwd",
        "http://127.0.0.1:8765/api/jobs",
        "https://localhost/watch?v=1",
        "https://169.254.169.254/latest/meta-data",
        "https://evil.example.com/watch?v=1",
    ]:
        r = c.post("/api/discover", json={"url": bad})
        assert r.status_code == 422, bad

    r_both = c.post("/api/discover", json={"topic": "x", "url": "https://www.youtube.com/watch?v=1"})
    assert r_both.status_code == 422


def test_discover_api_flow_and_auth_guard(studio_env):
    c, _ = studio_env
    r = c.post("/api/discover", json={"topic": "nhac chill"})
    assert r.status_code == 200
    body = r.json()
    did = body["id"]
    cids = [x["id"] for x in body["candidates"]]
    assert len(cids) == 3

    assert len(c.get("/api/discover").json()) == 1
    assert c.get(f"/api/discover/{did}").json()["id"] == did
    assert c.get("/api/discover/9999").status_code == 404

    r_no_ack = c.post(
        f"/api/discover/{did}/approve",
        json={"candidate_ids": [cids[0]], "kind": "chorus", "copyright_confirmed": False},
    )
    assert r_no_ack.status_code == 422

    r_app = c.post(
        f"/api/discover/{did}/approve",
        json={"candidate_ids": [cids[0], cids[1]], "kind": "chorus", "options": {"duration": 35}, "copyright_confirmed": True},
    )
    assert r_app.status_code == 200
    assert len(r_app.json()["job_ids"]) == 2
    assert len(db.list_jobs(["queued"])) == 2

    r_rej = c.post(f"/api/discover/{did}/reject", json={"candidate_ids": [cids[2]]})
    assert r_rej.status_code == 200 and r_rej.json()["rejected"] == 1

    # Bật access_token -> toàn bộ /api/discover* phải chặn 401 khi thiếu auth
    settings.save({"access_token": "tok-d5"})
    assert c.get("/api/discover").status_code == 401
    assert c.post("/api/discover", json={"topic": "nhac chill"}).status_code == 401
    r_auth = c.get("/api/discover", headers={"Authorization": "Bearer tok-d5"})
    assert r_auth.status_code == 200

    assert c.delete(f"/api/discover/{did}", headers={"Authorization": "Bearer tok-d5"}).status_code == 200
    assert c.get(f"/api/discover/{did}", headers={"Authorization": "Bearer tok-d5"}).status_code == 404


def test_discover_cli_flow(studio_env):
    _, _ = studio_env
    runner = CliRunner()
    res = runner.invoke(cli.app, ["discover", "search", "nhac chill", "--json"])
    assert res.exit_code == 0, res.output
    assert '"video_id": "a1"' in res.output

    # Lấy id discovery vừa tạo
    dids = db.list_jobs(["queued"])
    assert dids == []

    # Không có --yes ở stdin không tương tác -> mã thoát 2
    r_deny = runner.invoke(cli.app, ["discover", "approve", "1", "--kind", "chorus", "--ids", "1"])
    assert r_deny.exit_code == 2

    r_ok = runner.invoke(cli.app, ["discover", "approve", "1", "--kind", "chorus", "--ids", "1,2", "--yes"])
    assert r_ok.exit_code == 0, r_ok.output
    assert len(db.list_jobs(["queued"])) == 2

    r_rej = runner.invoke(cli.app, ["discover", "reject", "1", "--ids", "3"])
    assert r_rej.exit_code == 0

    r_list = runner.invoke(cli.app, ["discover", "list"])
    assert r_list.exit_code == 0
    r_show = runner.invoke(cli.app, ["discover", "show", "1"])
    assert r_show.exit_code == 0 and '"a1"' in r_show.output

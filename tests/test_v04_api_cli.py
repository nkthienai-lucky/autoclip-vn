"""Kiểm thử Wave 3F: các API endpoint mới & CLI subcommands (`doctor`, `mcp`, `run` viral_clips)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autoclip_vn import ai_usage, cli, settings
from autoclip_vn.studio import app as appmod, db


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN", "AUTOCLIP_BIND"):
        monkeypatch.delenv(k, raising=False)
    appmod._fails.clear()
    return TestClient(appmod.app)


def test_public_whitelist_includes_v04_fields():
    raw = {
        "id": 1,
        "kind": "viral_clips",
        "status": "done",
        "started": 100.0,
        "finished": 105.0,
        "result": {
            "timings": {"ingest": 1.0},
            "children": [2, 3],
            "candidates_count": 4,
            "review_required": True,
            "fallback_source": "rms",
            "secret_internal": "should_be_stripped",
        },
    }
    pub = appmod._public(raw)
    assert pub["result"] == {
        "timings": {"ingest": 1.0},
        "children": [2, 3],
        "candidates_count": 4,
        "review_required": True,
        "fallback_source": "rms",
    }


def test_brand_kits_crud_and_validation(client):
    r = client.get("/api/brand-kits")
    assert r.status_code == 200
    d = r.json()
    assert d["active_brand_kit"] == ""
    assert d["brand_kits"] == []
    assert len(d["defaults"]) >= 3
    assert "hormozi" in d["styles"]

    kit = {
        "id": "my-kit",
        "name": "Kênh Demo",
        "caption_style": "hormozi",
        "primary_color": "#FFFFFF",
        "accent_color": "#F59E0B",
        "outline_color": "#0B1020",
        "font_family": "Be Vietnam Pro",
        "font_scale": 1.1,
        "y_offset_pct": -5,
    }
    put_r = client.put("/api/brand-kits", json={"brand_kits": [kit], "active_brand_kit": "my-kit"})
    assert put_r.status_code == 200
    assert put_r.json()["ok"] is True
    assert put_r.json()["active_brand_kit"] == "my-kit"
    assert len(put_r.json()["brand_kits"]) == 1

    bad_r = client.put("/api/brand-kits", json={
        "brand_kits": [{**kit, "primary_color": "not-a-hex"}],
        "active_brand_kit": "",
    })
    assert bad_r.status_code == 422

    del_r = client.delete("/api/brand-kits/my-kit")
    assert del_r.status_code == 200
    assert del_r.json()["active_brand_kit"] == ""
    assert del_r.json()["brand_kits"] == []

    assert client.delete("/api/brand-kits/missing-kit").status_code == 404


def test_usage_ai_and_doctor_endpoints(client, monkeypatch):
    ai_usage.record_usage(
        "hook",
        provider="openai",
        model="gpt-4o-mini",
        prompt_tokens=1000,
        completion_tokens=500,
        latency_ms=120,
        ok=True,
    )
    r = client.get("/api/usage/ai?days=7")
    assert r.status_code == 200
    u = r.json()
    assert u["days"] == 7
    assert u["calls"] == 1
    assert u["total_tokens"] == 1500
    assert u["est_cost_usd"] > 0

    fake_doc = {"ok": True, "summary": {"ok": 5, "warn": 1, "fail": 0}, "checks": []}
    monkeypatch.setattr(appmod.doctor, "run_doctor", lambda: fake_doc)
    dr = client.get("/api/doctor")
    assert dr.status_code == 200
    assert dr.json() == fake_doc


def test_upload_subtitles_and_media(client, monkeypatch):
    r_srt = client.post(
        "/api/upload",
        files={"file": ("bai_hat.srt", "1\n00:00:00,000 --> 00:00:02,000\nXin chào\n".encode("utf-8-sig"), "text/plain")},
    )
    assert r_srt.status_code == 200
    body_srt = r_srt.json()
    assert body_srt["kind"] == "sub"
    assert Path(body_srt["path"]).is_file()

    r_vtt = client.post(
        "/api/upload",
        files={"file": ("sub.vtt", b"WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHi\n", "text/vtt")},
    )
    assert r_vtt.status_code == 200
    assert r_vtt.json()["kind"] == "sub"

    r_mp4 = client.post("/api/upload", files={"file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")})
    assert r_mp4.status_code == 200
    assert r_mp4.json()["kind"] == "media"

    r_m3u8 = client.post("/api/upload", files={"file": ("x.m3u8", b"#EXTM3U", "text/plain")})
    assert r_m3u8.status_code == 415

    r_bad_utf8 = client.post("/api/upload", files={"file": ("bad.srt", b"\xff\xfe\xfa\xfb", "text/plain")})
    assert r_bad_utf8.status_code == 422

    monkeypatch.setattr(appmod, "MAX_SUB_UPLOAD", 32)
    r_big = client.post("/api/upload", files={"file": ("big.srt", b"a" * 64, "text/plain")})
    assert r_big.status_code == 413


def test_discover_content_type(client, monkeypatch):
    captured: dict = {}

    def fake_discover(*, topic=None, url=None, searcher=None, filters=None, per_query=15, max_items=50, content_type="music"):
        captured["topic"] = topic
        captured["filters"] = filters
        captured["content_type"] = content_type
        return {"id": 1, "status": "done", "candidates": []}

    monkeypatch.setattr(appmod.discover_service, "discover", fake_discover)
    r = client.post("/api/discover", json={"topic": "podcast khởi nghiệp", "content_type": "podcast"})
    assert r.status_code == 200
    assert captured["content_type"] == "podcast"
    assert captured["filters"].content_type == "podcast"
    assert captured["filters"].max_dur == 14400.0

    r_flt = client.post(
        "/api/discover",
        json={"topic": "talkshow", "filters": {"content_type": "general", "max_dur": 3600}},
    )
    assert r_flt.status_code == 200
    assert captured["content_type"] == "general"
    assert captured["filters"].max_dur == 3600.0

    r_bad = client.post("/api/discover", json={"topic": "test", "content_type": "invalid_type"})
    assert r_bad.status_code == 422


def test_posts_category_and_privacy_fields(client, tmp_path):
    out_dir = tmp_path / "out" / "proj1"
    out_dir.mkdir(parents=True)
    (out_dir / "video.mp4").write_bytes(b"mp4")
    (out_dir / "cover.jpg").write_bytes(b"jpg")
    jid = db.create("single", "ytsearch1:demo", {}, out_dir=str(out_dir), title="Demo")
    db.update(jid, status="done")

    r = client.post(
        "/api/posts",
        json={
            "job_id": jid,
            "platform": "youtube",
            "title": "Video test",
            "category_id": "22",
            "privacy_status": "unlisted",
        },
    )
    assert r.status_code == 200
    post = r.json()
    assert post["category_id"] == "22"
    assert post["privacy_status"] == "unlisted"

    pr = client.patch(
        f"/api/posts/{post['id']}",
        json={"category_id": "24", "privacy_status": "public"},
    )
    assert pr.status_code == 200
    assert pr.json()["category_id"] == "24"
    assert pr.json()["privacy_status"] == "public"

    bad_pr = client.patch(f"/api/posts/{post['id']}", json={"privacy_status": "secret_only"})
    assert bad_pr.status_code == 422


def test_job_candidates_list_and_render(client):
    assert client.get("/api/jobs/9999/candidates").status_code == 404
    assert client.post("/api/jobs/9999/candidates/render", json={"candidate_ids": [1]}).status_code == 404

    parent_opts = {
        "style": "hormozi",
        "brand_kit_id": "hormozi-pink",
        "multi_layout": "split",
        "aspect": "4:5",
        "custom_srt": "",
        "brand": "KÊNH TEST",
        "tagline": "PODCAST",
    }
    pid = db.create("viral_clips", "ytsearch1:podcast", parent_opts, title="Podcast dài")
    saved = db.save_clip_candidates(
        pid,
        [
            {
                "idx": 0,
                "start": 12.5,
                "end": 44.5,
                "score": 8.9,
                "title": "Đoạn hay 1",
                "reason": "Hook mạnh",
                "meta": {
                    "card_dark": "BÍ MẬT",
                    "card_highlight": "THÀNH CÔNG",
                    "caption": "Caption 1",
                    "hashtags": ["#podcast", "#viral"],
                },
            },
            {
                "idx": 1,
                "start": 120.0,
                "end": 165.0,
                "score": 8.1,
                "title": "Đoạn hay 2",
                "reason": "Story rõ",
                "meta": {
                    "card_dark": "CÂU CHUYỆN",
                    "card_highlight": "ĐẮT GIÁ",
                    "caption": "Caption 2",
                    "hashtags": ["#shorts"],
                },
            },
        ],
    )
    listed = client.get(f"/api/jobs/{pid}/candidates")
    assert listed.status_code == 200
    assert listed.json()["parent_job_id"] == pid
    assert len(listed.json()["candidates"]) == 2

    cid1 = saved[0]["id"]
    rr = client.post(f"/api/jobs/{pid}/candidates/render", json={"candidate_ids": [cid1]})
    assert rr.status_code == 200
    body = rr.json()
    assert body["ok"] is True
    assert len(body["job_ids"]) == 1

    child = db.get(body["job_ids"][0])
    assert child is not None
    assert child["kind"] == "single"
    assert child["parent"] == pid
    assert child["options"]["start"] == 12.5
    assert child["options"]["forced_end"] == 44.5
    assert child["options"]["forced_title"] == "Đoạn hay 1"
    assert child["options"]["card_dark"] == "BÍ MẬT"
    assert child["options"]["card_highlight"] == "THÀNH CÔNG"
    assert child["options"]["forced_caption"] == "Caption 1"
    assert child["options"]["forced_hashtags"] == ["#podcast", "#viral"]
    assert child["options"]["out_suffix"] == "c1"
    assert child["options"]["style"] == "hormozi"
    assert child["options"]["brand_kit_id"] == "hormozi-pink"
    assert child["options"]["multi_layout"] == "split"
    assert child["options"]["aspect"] == "4:5"
    assert child["options"]["brand"] == "KÊNH TEST"

    # Đã queued -> render lại cùng candidate phải bị từ chối 409
    rr_dup = client.post(f"/api/jobs/{pid}/candidates/render", json={"candidate_ids": [cid1]})
    assert rr_dup.status_code == 409

    # Candidate không tồn tại -> 404
    assert client.post(f"/api/jobs/{pid}/candidates/render", json={"candidate_ids": [99999]}).status_code == 404


def test_new_endpoints_inherit_auth_middleware(client):
    client.put("/api/settings", json={"access_token": "tok-v04"})
    for method, path in (
        ("GET", "/api/brand-kits"),
        ("PUT", "/api/brand-kits"),
        ("DELETE", "/api/brand-kits/x"),
        ("GET", "/api/usage/ai"),
        ("GET", "/api/doctor"),
        ("GET", "/api/jobs/1/candidates"),
        ("POST", "/api/jobs/1/candidates/render"),
    ):
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} expected 401, got {resp.status_code}"


def test_cli_doctor_json_subprocess(tmp_path):
    env = {
        **os.environ,
        "AUTOCLIP_DATA": str(tmp_path / "data"),
        "AUTOCLIP_OUT": str(tmp_path / "out"),
        "AUTOCLIP_WORK": str(tmp_path / "work"),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "autoclip_vn.cli", "doctor", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
    )
    rep = json.loads(proc.stdout)
    assert "ok" in rep and "summary" in rep and "checks" in rep
    expected_rc = 1 if rep["summary"]["fail"] > 0 else 0
    assert proc.returncode == expected_rc


def test_cli_mcp_subprocess_clean_jsonrpc_stdout(tmp_path):
    env = {
        **os.environ,
        "AUTOCLIP_DATA": str(tmp_path / "data"),
        "AUTOCLIP_OUT": str(tmp_path / "out"),
        "AUTOCLIP_WORK": str(tmp_path / "work"),
    }
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "autoclip_list_concepts", "arguments": {}}},
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "autoclip_vn.cli", "mcp"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 3  # notification không trả response
    parsed = [json.loads(line) for line in lines]
    assert [m["id"] for m in parsed] == [1, 2, 3]
    assert all(m.get("jsonrpc") == "2.0" for m in parsed)
    tool_names = {t["name"] for t in parsed[1]["result"]["tools"]}
    assert "autoclip_doctor" in tool_names
    assert parsed[2]["result"]["isError"] is False


def test_cli_run_viral_clips_compatibility(monkeypatch, tmp_path):
    from autoclip_vn import engine

    calls: list[tuple[str, str, dict]] = []

    def fake_run_job(kind, source, opts, **kw):
        calls.append((kind, source, opts))
        return {"title": "Podcast Demo", "candidates": [], "child_job_ids": [], "review_before_render": True}

    monkeypatch.setattr(engine, "run_job", fake_run_job)
    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        [
            "run",
            "viral",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "-o",
            "max_clips=3",
            "-o",
            "review_before_render=true",
            "--work-dir",
            str(tmp_path / "w"),
            "--out-dir",
            str(tmp_path / "o"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(calls) == 1
    assert calls[0][0] == "viral_clips"
    assert calls[0][2]["max_clips"] == 3
    assert calls[0][2]["review_before_render"] is True

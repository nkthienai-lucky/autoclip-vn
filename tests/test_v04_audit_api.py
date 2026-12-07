"""Unit tests cho các bản vá audit HTTP Studio API trong `autoclip_vn/studio/app.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autoclip_vn import editing, settings
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
from autoclip_vn.publish.service import PublishConflictError
from autoclip_vn.studio import app as appmod, db, jobs_service


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setenv("AUTOCLIP_OUT", str(tmp_path / "out"))
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN", "AUTOCLIP_BIND"):
        monkeypatch.delenv(k, raising=False)
    appmod._fails.clear()
    return TestClient(appmod.app)


def _sample_plan(src: Path) -> EditPlan:
    w = Window(start=5.0, end=20.0, score=1.0, features={})
    seg = Segment(
        id="s1",
        window=w,
        title="Đoạn 1",
        subtitle="",
        start=0.0,
        clips=[Clip(id="c1", src_in=5.0, src_out=20.0, start=0.0, crop=Crop(mode="center"))],
    )
    return EditPlan(
        source_path=str(src),
        style="hormozi",
        brand_kit_fp="fp-abc123",
        segments=[seg],
        hook_card=HookCard(dark="Vế 1", highlight="Vế 2"),
        brand=Brand(name="KÊNH TEST", tagline="TAG"),
        lines=[LyricLine(text="Xin chào", start=0.5, end=2.0)],
        lyrics_source="whisper",
    )


def test_candidates_render_delegates_and_maps_exceptions(client, monkeypatch):
    not_found_exc = getattr(jobs_service, "CandidateNotFoundError", None) or type(
        "CandidateNotFoundError", (LookupError,), {}
    )
    conflict_exc = getattr(jobs_service, "CandidateConflictError", None) or type(
        "CandidateConflictError", (RuntimeError,), {}
    )
    validation_exc = getattr(jobs_service, "CandidateValidationError", None) or type(
        "CandidateValidationError", (ValueError,), {}
    )
    monkeypatch.setattr(jobs_service, "CandidateNotFoundError", not_found_exc, raising=False)
    monkeypatch.setattr(jobs_service, "CandidateConflictError", conflict_exc, raising=False)
    monkeypatch.setattr(jobs_service, "CandidateValidationError", validation_exc, raising=False)

    calls: list[tuple[int, list[int] | None, dict | None]] = []

    def fake_render(job_id: int, candidate_ids=None, overrides=None):
        calls.append((job_id, candidate_ids, overrides))
        if job_id == 404:
            raise not_found_exc("Không tìm thấy job")
        if job_id == 409:
            raise conflict_exc("Đã xếp hàng render")
        if job_id == 422:
            raise validation_exc("Danh sách ứng viên rỗng")
        return {"ok": True, "job_ids": [101, 102]}

    monkeypatch.setattr(jobs_service, "render_clip_candidates", fake_render, raising=False)

    r_ok = client.post(
        "/api/jobs/12/candidates/render",
        json={"candidate_ids": [1, 2], "overrides": {"style": "hormozi", "aspect": "4:5"}},
    )
    assert r_ok.status_code == 200
    assert r_ok.json() == {"ok": True, "job_ids": [101, 102]}
    assert calls[-1] == (12, [1, 2], {"style": "hormozi", "aspect": "4:5"})

    assert client.post("/api/jobs/404/candidates/render", json={"candidate_ids": [1]}).status_code == 404
    assert client.post("/api/jobs/409/candidates/render", json={"candidate_ids": [1]}).status_code == 409
    assert client.post("/api/jobs/422/candidates/render", json={"candidate_ids": []}).status_code == 422


def test_get_job_candidates_uses_status_list_and_fallback_source(client, monkeypatch):
    pid = db.create("viral_clips", "ytsearch1:pod", {}, title="Podcast")
    db.update(pid, status="done", result={"fallback_source": "rms", "candidates_count": 1})
    pid_no_res = db.create("viral_clips", "ytsearch1:pod2", {}, title="Podcast 2")

    seen_ids: list[int] = []

    def fake_list_with_status(parent_job_id: int):
        seen_ids.append(parent_job_id)
        return [{"id": 7, "idx": 0, "status": "queued", "child_job_id": 99, "child_status": "running"}]

    monkeypatch.setattr(db, "list_clip_candidates_with_status", fake_list_with_status, raising=False)

    r = client.get(f"/api/jobs/{pid}/candidates")
    assert r.status_code == 200
    body = r.json()
    assert body["parent_job_id"] == pid
    assert body["fallback_source"] == "rms"
    assert body["candidates"][0]["child_status"] == "running"
    assert seen_ids[-1] == pid

    r2 = client.get(f"/api/jobs/{pid_no_res}/candidates")
    assert r2.status_code == 200
    assert r2.json()["fallback_source"] == ""


def test_get_plan_returns_doc_style_and_brand_kit_fields(client, tmp_path):
    out_dir = tmp_path / "out" / "proj_plan"
    out_dir.mkdir(parents=True)
    plan = _sample_plan(tmp_path / "src.mp4")
    (out_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    jid = db.create("single", "ytsearch1:demo", {}, out_dir=str(out_dir), title="Plan Demo")
    db.update(jid, status="done")

    for url in (f"/api/jobs/{jid}/plan", f"/api/projects/{jid}/plan"):
        resp = client.get(url)
        assert resp.status_code == 200
        data = resp.json()
        assert data["doc"] == editing.plan_to_doc(plan)
        assert data["style"] == "hormozi"
        assert data["brand_kit_id"] == ""
        assert data["brand_kit_fp"] == "fp-abc123"
        assert data["layout"] == "fill"
        assert len(data["segments"]) == 1


def test_list_jobs_clamps_limit(client, monkeypatch):
    seen_limits: list[int] = []

    def fake_list_jobs(status=None, kinds=None, limit=200):
        seen_limits.append(limit)
        return []

    monkeypatch.setattr(db, "list_jobs", fake_list_jobs)

    assert client.get("/api/jobs?limit=0").status_code == 200
    assert client.get("/api/jobs?limit=-25").status_code == 200
    assert client.get("/api/jobs?limit=9999").status_code == 200
    assert client.get("/api/jobs?limit=42").status_code == 200
    assert seen_limits == [1, 1, 500, 42]


def test_sse_snapshot_uses_list_job_snapshots(client, monkeypatch):
    called: list[int] = []

    def fail_list_jobs(*_a, **_kw):
        raise AssertionError("_snapshot không được gọi db.list_jobs")

    def fake_snapshots(limit: int = 200):
        called.append(limit)
        return [{"id": 5, "kind": "single", "status": "running", "stage": "render", "progress": 0.4}]

    monkeypatch.setattr(db, "list_jobs", fail_list_jobs)
    monkeypatch.setattr(db, "list_job_snapshots", fake_snapshots, raising=False)

    snap = appmod._snapshot(None)
    assert called == [200]
    assert snap == {5: {"job": 5, "kind": "single", "status": "running", "stage": "render", "progress": 0.4}}


def test_job_log_tail_seek_large_file_and_cap(client, tmp_path):
    jid = 77
    log_p = db.log_path(jid)
    # File > 700 KB (lớn hơn ngưỡng 512 KB) để ép seek ngược và cắt dòng đầu bị xén
    lines = [f"line-{i:05d}-" + ("x" * 60) for i in range(11000)]
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert log_p.stat().st_size > 700 * 1024

    r = client.get(f"/api/jobs/{jid}/log?tail=5")
    assert r.status_code == 200
    assert r.text.splitlines() == lines[-5:]

    # Một dòng khổng lồ > 600 KB không có '\n': bị chặn đọc tối đa ~512 KB và giải mã UTF-8 an toàn
    big_jid = 78
    big_p = db.log_path(big_jid)
    big_p.write_bytes(b"\xff" + (b"a" * (600 * 1024)))
    r_big = client.get(f"/api/jobs/{big_jid}/log?tail=10")
    assert r_big.status_code == 200
    assert len(r_big.content) <= 512 * 1024

    assert client.get("/api/jobs/999999/log").text == ""


def test_job_caption_and_library_errors_replace(client, tmp_path):
    out_dir = tmp_path / "out" / "proj_cap"
    out_dir.mkdir(parents=True)
    (out_dir / "video.mp4").write_bytes(b"mp4")
    (out_dir / "caption.txt").write_bytes(b"Caption loi \xff\xfe #shorts")
    jid = db.create("single", "ytsearch1:cap", {}, out_dir=str(out_dir), title="Cap Test")
    db.update(jid, status="done")

    r_cap = client.get(f"/api/jobs/{jid}/caption")
    assert r_cap.status_code == 200
    assert "Caption loi" in r_cap.text
    assert "\ufffd" in r_cap.text

    r_lib = client.get("/api/library")
    assert r_lib.status_code == 200
    assert len(r_lib.json()) == 1
    assert "\ufffd" in r_lib.json()[0]["caption"]

    (out_dir / "caption.txt").unlink()
    assert client.get(f"/api/jobs/{jid}/caption").status_code == 404


def test_upload_subtitle_validation_srt_vtt_and_invalid(client):
    for endpoint in ("/api/upload-subtitle", "/api/upload"):
        r_srt = client.post(
            endpoint,
            files={"file": ("ok.srt", "1\n00:00:00,000 --> 00:00:02,000\nXin chào\n".encode("utf-8-sig"), "text/plain")},
        )
        assert r_srt.status_code == 200
        assert r_srt.json()["kind"] == "sub"

        r_vtt = client.post(
            endpoint,
            files={"file": ("ok.vtt", b"WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello VTT\n", "text/vtt")},
        )
        assert r_vtt.status_code == 200
        assert r_vtt.json()["kind"] == "sub"

        r_empty_vtt = client.post(
            endpoint,
            files={"file": ("empty.vtt", b"WEBVTT\n\n", "text/vtt")},
        )
        assert r_empty_vtt.status_code == 422

        r_garbage = client.post(
            endpoint,
            files={"file": ("bad.srt", b"day khong phai file phu de\n", "text/plain")},
        )
        assert r_garbage.status_code == 422

        r_bad_utf8 = client.post(
            endpoint,
            files={"file": ("bad_utf8.srt", b"\xff\xfe\xfa\xfb", "text/plain")},
        )
        assert r_bad_utf8.status_code == 422

    r_bad_ext = client.post(
        "/api/upload-subtitle",
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert r_bad_ext.status_code == 415


def test_settings_test_llm_and_stt_redaction_and_language(client, monkeypatch):
    client.put(
        "/api/settings",
        json={
            "llm": {"base_url": "https://llm.example/v1", "api_key": "sk-llm-secret-999", "model": "gpt-4o-mini"},
            "stt": {
                "provider": "api",
                "base_url": "https://stt.example/v1",
                "api_key": "sk-stt-secret-888",
                "model": "whisper-1",
                "language": "auto",
            },
        },
    )

    def fail_llm(url, **kw):
        raise RuntimeError("Upstream 401 with key sk-llm-secret-999")

    monkeypatch.setattr(appmod.httpx, "post", fail_llm)
    r_llm = client.post("/api/settings/test-llm")
    assert r_llm.status_code == 502
    assert "sk-llm-secret-999" not in r_llm.text
    assert "***" in r_llm.text

    seen_data: list[dict] = []

    class _OkResp:
        def raise_for_status(self):
            return None

    def capture_stt(url, **kw):
        seen_data.append(dict(kw["data"]))
        return _OkResp()

    monkeypatch.setattr(appmod.httpx, "post", capture_stt)
    r_stt_auto = client.post("/api/settings/test-stt")
    assert r_stt_auto.status_code == 200
    assert seen_data[-1] == {"model": "whisper-1"}
    assert "language" not in seen_data[-1]

    client.put("/api/settings", json={"stt": {"language": "vi"}})
    r_stt_vi = client.post("/api/settings/test-stt")
    assert r_stt_vi.status_code == 200
    assert seen_data[-1] == {"model": "whisper-1", "language": "vi"}

    def fail_stt(url, **kw):
        raise RuntimeError("Bearer sk-stt-secret-888 rejected")

    monkeypatch.setattr(appmod.httpx, "post", fail_stt)
    r_stt_err = client.post("/api/settings/test-stt")
    assert r_stt_err.status_code == 502
    assert "sk-stt-secret-888" not in r_stt_err.text
    assert "***" in r_stt_err.text


def test_posts_endpoints_map_publish_conflict_to_409(client, monkeypatch):
    def raise_conflict(*_a, **_kw):
        raise PublishConflictError("Bài đăng đang được xử lý")

    monkeypatch.setattr(appmod, "create_post", raise_conflict)
    monkeypatch.setattr(appmod, "update_post_fields", raise_conflict)
    monkeypatch.setattr(appmod, "delete_post", raise_conflict)
    monkeypatch.setattr(appmod, "approve_post", raise_conflict)
    monkeypatch.setattr(appmod, "build_export_pack", raise_conflict)
    monkeypatch.setattr(appmod, "publish_post", raise_conflict)

    assert client.post("/api/posts", json={"job_id": 1, "platform": "export"}).status_code == 409
    assert client.patch("/api/posts/1", json={"title": "Mới"}).status_code == 409
    assert client.delete("/api/posts/1").status_code == 409
    assert client.post("/api/posts/1/approve", json={"copyright_ack": True}).status_code == 409
    assert client.post("/api/posts/1/export-pack").status_code == 409
    assert client.post("/api/posts/1/publish").status_code == 409

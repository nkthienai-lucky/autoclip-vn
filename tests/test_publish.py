"""Kiểm thử D6 Basic: secrets (0600), duyệt bản quyền, export pack ZIP, YouTube/TikTok connectors, API/CLI/guard."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest
from typer.testing import CliRunner

from autoclip_vn import cli, settings
from autoclip_vn.publish import (
    PublishError,
    TikTokConnector,
    YouTubeShortsConnector,
    approve_post,
    build_export_pack,
    connector_status,
    create_post,
    publish_post,
    save_secret,
    schedule_post,
)
from autoclip_vn.publish import secrets as pub_secrets, store as pub_store
from autoclip_vn.studio import app as studio_app, db


@pytest.fixture()
def pub_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(studio_app.worker, "start", lambda: None)
    monkeypatch.setattr(studio_app.worker, "stop", lambda: None)

    out_dir = tmp_path / "out" / "proj_demo"
    out_dir.mkdir(parents=True)
    (out_dir / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42DEMO_VIDEO")
    (out_dir / "cover.jpg").write_bytes(b"\xff\xd8\xff\xe0DEMO_COVER")
    (out_dir / "caption.txt").write_text("Giai điệu dịu êm\n\n#nhacviet #ballad", encoding="utf-8")
    (out_dir / "subtitles_en.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nGentle melody\n", encoding="utf-8")

    jid = db.create("chorus", "https://www.youtube.com/watch?v=demo1", {}, out_dir=str(out_dir), title="Bài Demo")
    db.update(jid, status="done", result={"qa": {"ok": True}})
    return tmp_path, jid, out_dir


def test_secrets_mode_600_masking_and_redaction(pub_env):
    tmp_path, _, _ = pub_env
    st = save_secret("youtube", {
        "client_id": "cid-123",
        "client_secret": "csec-verysecret999",
        "refresh_token": "rtok-secret888",
        "account_name": "@DemoMusic",
    })
    p = pub_secrets.secrets_path()
    assert p.is_file() and (os.stat(p).st_mode & 0o777) == 0o600
    assert st["youtube"]["configured"] is True
    assert st["youtube"]["has_refresh_token"] is True
    assert st["youtube"]["account_name"] == "@DemoMusic"
    assert "csec-verysecret999" not in json.dumps(st)
    assert "rtok-secret888" not in json.dumps(st)
    assert not settings.SETTINGS_FILE.exists() or "verysecret999" not in settings.SETTINGS_FILE.read_text()

    red = pub_secrets.redact("HTTP 401 Bearer abcdef123456 with csec-verysecret999")
    assert "verysecret999" not in red and "abcdef123456" not in red


def test_approval_gate_export_pack_and_schedule(pub_env):
    _, jid, _ = pub_env
    post = create_post(jid, platform="export")
    assert post["status"] == "draft"
    assert post["title"] == "Bài Demo"
    assert post["hashtags"] == ["nhacviet", "ballad"]

    # Chưa duyệt / chưa xác nhận bản quyền -> từ chối cả export pack lẫn publish
    with pytest.raises(ValueError, match="copyright_ack|chưa được duyệt"):
        build_export_pack(post["id"])
    with pytest.raises(ValueError, match="copyright_ack|chưa được duyệt"):
        publish_post(post["id"])
    with pytest.raises(ValueError, match="copyright_ack"):
        approve_post(post["id"], copyright_ack=False)

    # Hẹn lịch trước khi duyệt vẫn giữ status=draft; sau khi duyệt chuyển scheduled
    s_post = schedule_post(post["id"], "2026-12-25T12:00:00Z")
    assert s_post["status"] == "draft" and s_post["scheduled_at"] is not None

    app = approve_post(post["id"], copyright_ack=True)
    assert app["status"] == "scheduled" and app["copyright_ack"] is True and app["approved_at"] is not None

    pack = build_export_pack(post["id"])
    assert pack.is_file() and pack.suffix == ".zip"
    with zipfile.ZipFile(pack) as zf:
        names = set(zf.namelist())
        assert {"video.mp4", "cover.jpg", "caption.txt", "subtitles_en.srt", "metadata.json"} <= names
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        assert meta["post_id"] == post["id"] and meta["copyright_ack"] is True

    pub = publish_post(post["id"])
    assert pub["status"] == "published" and pub["export_path"] == str(pack)


def test_youtube_and_tiktok_connectors_with_mock_transport(pub_env):
    _, jid, _ = pub_env
    save_secret("youtube", {
        "client_id": "yt-cid",
        "client_secret": "yt-secret-xyz",
        "refresh_token": "yt-rtok-xyz",
    })
    save_secret("tiktok", {"access_token": "tk-tok-secret-999"})

    def yt_handler(req: httpx.Request) -> httpx.Response:
        if "oauth2.googleapis.com" in str(req.url):
            return httpx.Response(200, json={"access_token": "ya29-fresh-token"})
        if req.method == "POST":
            return httpx.Response(200, headers={"Location": "https://upload.youtube.local/session/1"})
        if req.method == "PUT":
            return httpx.Response(200, json={"id": "ytShort777"})
        return httpx.Response(404)

    p_yt = create_post(jid, platform="youtube", title="Điệp khúc cực cháy")
    approve_post(p_yt["id"], copyright_ack=True)
    done_yt = publish_post(p_yt["id"], connector=YouTubeShortsConnector(transport=httpx.MockTransport(yt_handler)))
    assert done_yt["status"] == "published"
    assert done_yt["remote_id"] == "ytShort777"
    assert done_yt["remote_url"] == "https://www.youtube.com/shorts/ytShort777"

    # TikTok lỗi 401 phản hồi lại chính token bí mật -> phải bị ẩn hoàn toàn trong error DB
    def tk_fail(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="invalid Bearer tk-tok-secret-999")

    p_tk = create_post(jid, platform="tiktok")
    approve_post(p_tk["id"], copyright_ack=True)
    with pytest.raises(PublishError) as exc:
        publish_post(p_tk["id"], connector=TikTokConnector(transport=httpx.MockTransport(tk_fail)))
    assert "tk-tok-secret-999" not in str(exc.value)
    failed = pub_store.get_post(p_tk["id"])
    assert failed is not None and failed["status"] == "failed" and "tk-tok-secret-999" not in failed["error"]


def test_publish_api_cli_and_serve_auth_guard(pub_env, monkeypatch):
    _, jid, _ = pub_env
    c = TestClient(studio_app.app)

    r_create = c.post("/api/posts", json={"job_id": jid, "platform": "export", "title": "API Clip"})
    assert r_create.status_code == 200
    pid = r_create.json()["id"]

    # Chưa duyệt -> export-pack & publish đều bị 422
    assert c.post(f"/api/posts/{pid}/export-pack").status_code == 422
    assert c.post(f"/api/posts/{pid}/publish").status_code == 422

    assert c.post(f"/api/posts/{pid}/approve", json={"copyright_ack": False}).status_code == 422
    assert c.post(f"/api/posts/{pid}/approve", json={"copyright_ack": True}).status_code == 200

    r_zip = c.post(f"/api/posts/{pid}/export-pack")
    assert r_zip.status_code == 200 and r_zip.json()["file"] == f"publish_pack_{pid}.zip"
    r_dl = c.get(f"/api/posts/{pid}/export-pack")
    assert r_dl.status_code == 200 and r_dl.content[:2] == b"PK"

    r_pub = c.post(f"/api/posts/{pid}/publish")
    assert r_pub.status_code == 200 and r_pub.json()["status"] == "published"

    r_conn = c.put("/api/publish/connectors/tiktok", json={"access_token": "tok-live-abc", "account_name": "@tk"})
    assert r_conn.status_code == 200 and r_conn.json()["tiktok"]["configured"] is True
    assert "tok-live-abc" not in r_conn.text

    r_st = c.get("/api/stats/summary")
    assert r_st.status_code == 200 and r_st.json()["published"] == 1 and r_st.json()["done_jobs"] == 1

    # Bảo vệ access_token cho các route /api/posts* & /api/stats/summary & /api/publish/*
    settings.save({"access_token": "d6-secret-tok"})
    assert c.get("/api/posts").status_code == 401
    assert c.get("/api/stats/summary").status_code == 401
    assert c.get("/api/publish/connectors").status_code == 401
    assert c.get("/api/posts", headers={"Authorization": "Bearer d6-secret-tok"}).status_code == 200

    # CLI publish & serve auth guard
    import uvicorn

    calls: list[str] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: calls.append(kw.get("host", "")))
    runner = CliRunner()
    settings.save({"_clear": ["access_token"]})
    try:
        res_refuse = runner.invoke(cli.app, ["serve", "--host", "0.0.0.0"])
        assert res_refuse.exit_code == 2 and not calls
        res_local = runner.invoke(cli.app, ["serve", "--host", "127.0.0.1"])
        assert res_local.exit_code == 0 and calls == ["127.0.0.1"]
    finally:
        os.environ.pop("AUTOCLIP_BIND", None)

    res_cli = runner.invoke(cli.app, ["publish", "stats"])
    assert res_cli.exit_code == 0 and '"published": 1' in res_cli.output
    res_list = runner.invoke(cli.app, ["publish", "list"])
    assert res_list.exit_code == 0 and "API Clip" in res_list.output


def test_publish_list_due_and_atomic_claim_race(tmp_path, monkeypatch):
    import threading

    from autoclip_vn.publish import service as pub_service

    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)

    out_dir = tmp_path / "out" / "proj_due"
    out_dir.mkdir(parents=True)
    (out_dir / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42DEMO_VIDEO")
    jid = db.create("chorus", "https://www.youtube.com/watch?v=due1", {}, out_dir=str(out_dir), title="Due Clip")
    db.update(jid, status="done", result={"qa": {"ok": True}})

    now = 1_750_000_000.0

    # 1. Unapproved scheduled post must be excluded by due=True
    p_unapproved = create_post(jid, platform="export", title="Unapproved", scheduled_at=now - 60)
    assert p_unapproved["status"] == "draft"

    # 2. Approved future post must be excluded when scheduled_at > now
    p_future = create_post(jid, platform="export", title="Future", scheduled_at=now + 300)
    approve_post(p_future["id"], copyright_ack=True)

    # 3. Approved unscheduled post must be excluded by due=True
    p_unsched = create_post(jid, platform="export", title="ApprovedOnly")
    approve_post(p_unsched["id"], copyright_ack=True)

    # 4. Approved due posts ordered (scheduled_at ASC, id ASC)
    p_due_later = create_post(jid, platform="export", title="DueLater", scheduled_at=now - 10)
    approve_post(p_due_later["id"], copyright_ack=True)
    p_due_first = create_post(jid, platform="export", title="DueFirst", scheduled_at=now - 100)
    approve_post(p_due_first["id"], copyright_ack=True)
    p_due_tie = create_post(jid, platform="export", title="DueTie", scheduled_at=now - 10)
    approve_post(p_due_tie["id"], copyright_ack=True)

    with pytest.raises(ValueError):
        pub_store.list_posts(status="draft", due=True, now=now)

    due_rows = pub_store.list_posts(status="scheduled", due=True, now=now)
    assert [r["id"] for r in due_rows] == [p_due_first["id"], p_due_later["id"], p_due_tie["id"]]
    # Empty status with due=True enforces scheduled due filtering as well
    due_rows_empty_status = pub_store.list_posts(due=True, now=now)
    assert [r["id"] for r in due_rows_empty_status] == [p_due_first["id"], p_due_later["id"], p_due_tie["id"]]

    # 5. claim_for_publish guards unapproved / not-due / concurrent race / already published
    assert pub_store.claim_for_publish(p_unapproved["id"]) is None
    assert pub_store.claim_for_publish(p_future["id"], require_due_now=now) is None
    assert pub_store.claim_for_publish(p_unsched["id"], require_due_now=now) is None

    claimed = pub_store.claim_for_publish(p_due_first["id"], require_due_now=now)
    assert claimed is not None and claimed["status"] == "publishing"
    # Second claim on publishing row returns None
    assert pub_store.claim_for_publish(p_due_first["id"], require_due_now=now) is None
    assert pub_store.claim_for_publish(p_due_first["id"]) is None

    # publish_post on publishing row raises PublishConflictError (subclass of ValueError)
    with pytest.raises(pub_service.PublishConflictError) as exc_pub:
        publish_post(p_due_first["id"])
    assert isinstance(exc_pub.value, ValueError)

    # publish_post with require_due_now on future post raises PublishConflictError
    with pytest.raises(pub_service.PublishConflictError):
        publish_post(p_future["id"], require_due_now=now)

    # publish_post on unapproved post raises plain ValueError (not PublishConflictError)
    with pytest.raises(ValueError) as exc_unapp:
        publish_post(p_unapproved["id"])
    assert not isinstance(exc_unapp.value, pub_service.PublishConflictError)

    # Multi-thread claim race on p_due_later -> strictly one winner
    winners: list[dict | None] = []
    barrier = threading.Barrier(4)

    def _race():
        barrier.wait()
        winners.append(pub_store.claim_for_publish(p_due_later["id"], require_due_now=now))

    threads = [threading.Thread(target=_race) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(1 for w in winners if w is not None) == 1

    # recover_stale_publishing moves publishing rows to failed (both standalone and with conn=)
    recovered = pub_store.recover_stale_publishing()
    recovered_ids = {r["id"] for r in recovered}
    assert recovered_ids == {p_due_first["id"], p_due_later["id"]}
    for r in recovered:
        assert r["status"] == "failed"
        assert r["error"] == "Server dừng giữa chừng khi đang đăng"

    # Explicit conn= inside db.transaction() must not nest transactions
    with db.transaction() as c:
        pub_store.update_post(p_due_tie["id"], conn=c, status="publishing")
        rec2 = pub_store.recover_stale_publishing(conn=c)
        assert [r["id"] for r in rec2] == [p_due_tie["id"]]
    assert pub_store.get_post(p_due_tie["id"])["status"] == "failed"

    # Published row cannot be claimed again and publish_post raises PublishConflictError
    p_done = create_post(jid, platform="export", title="DoneOnce")
    approve_post(p_done["id"], copyright_ack=True)
    pub = publish_post(p_done["id"])
    assert pub["status"] == "published"
    assert pub_store.claim_for_publish(p_done["id"]) is None
    with pytest.raises(pub_service.PublishConflictError):
        publish_post(p_done["id"])

    # Canceled approved row cannot be claimed and publish_post raises PublishConflictError
    p_canceled = create_post(jid, platform="export", title="CanceledPost")
    approve_post(p_canceled["id"], copyright_ack=True)
    pub_service.cancel_post(p_canceled["id"])
    assert pub_store.claim_for_publish(p_canceled["id"]) is None
    with pytest.raises(pub_service.PublishConflictError):
        publish_post(p_canceled["id"])

    # Failure in build_export_pack() inside publish_post marks status='failed' instead of leaving 'publishing'
    p_exp_fail = create_post(jid, platform="export", title="ExportFail")
    approve_post(p_exp_fail["id"], copyright_ack=True)
    monkeypatch.setattr(pub_service, "build_export_pack", lambda pid: (_ for _ in ()).throw(OSError("disk-full")))
    with pytest.raises(PublishError, match="disk-full"):
        publish_post(p_exp_fail["id"])
    assert pub_store.get_post(p_exp_fail["id"])["status"] == "failed"

    # Failure in secrets.get_secret() inside publish_post marks status='failed' instead of leaving 'publishing'
    p_sec_fail = create_post(jid, platform="youtube", title="SecFail")
    approve_post(p_sec_fail["id"], copyright_ack=True)
    monkeypatch.setattr(pub_secrets, "get_secret", lambda plat: (_ for _ in ()).throw(RuntimeError("vault-secret-boom")))
    with pytest.raises(PublishError, match="vault-secret-boom"):
        publish_post(p_sec_fail["id"])
    assert pub_store.get_post(p_sec_fail["id"])["status"] == "failed"

    # Missing video.mp4 during publish_post restores approved/scheduled rather than leaving 'publishing'
    p_missing_vid = create_post(jid, platform="export", title="MissingVid", scheduled_at=now - 5)
    approve_post(p_missing_vid["id"], copyright_ack=True)
    (out_dir / "video.mp4").unlink()
    with pytest.raises(ValueError, match="video.mp4"):
        publish_post(p_missing_vid["id"])
    assert pub_store.get_post(p_missing_vid["id"])["status"] == "scheduled"


def test_audit_fixes_export_pack_srt_plan_defaults_and_oauth_precedence(pub_env, monkeypatch):
    tmp_root, _, _ = pub_env
    out_dir = tmp_root / "out" / "proj_subs"
    out_dir.mkdir(parents=True)
    (out_dir / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42DEMO_VIDEO")
    (out_dir / "cover.jpg").write_bytes(b"\xff\xd8\xff\xe0DEMO_COVER")
    (out_dir / "caption.txt").write_text("Điệp khúc bùng nổ #nhacviet #vpop", encoding="utf-8")
    (out_dir / "subs.vi.srt").write_text("1\n00:00:00,000 --> 00:00:01,500\nXin chào\n", encoding="utf-8")
    (out_dir / "plan.json").write_text(
        json.dumps({"caption": "Từ EditPlan", "hashtags": ["editplan"]}),
        encoding="utf-8",
    )

    jid = db.create("chorus", "https://youtube.com/watch?v=subs1", {}, out_dir=str(out_dir), title="Bài hát thử")
    db.update(jid, status="done")
    p = create_post(jid, platform="export")
    assert "nhacviet" in p["hashtags"] and "vpop" in p["hashtags"]
    approve_post(p["id"], copyright_ack=True)
    pack = build_export_pack(p["id"])
    with zipfile.ZipFile(pack) as zf:
        assert "subs.vi.srt" in zf.namelist()

    # EditPlan top-level fallback when caption.txt missing
    (out_dir / "caption.txt").unlink()
    p2 = create_post(jid, platform="export")
    assert p2["description"] == "Từ EditPlan"
    assert p2["hashtags"] == ["editplan"]

    # YouTubeShortsConnector prefers refresh_token over stale static access_token
    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_ID", "cid-pref")
    seen_auth: list[str] = []

    def _yt_handler(req: httpx.Request) -> httpx.Response:
        if "oauth2.googleapis.com/token" in str(req.url):
            return httpx.Response(200, json={"access_token": "ya29.fresh-token", "expires_in": 3600})
        if "uploadType=resumable" in str(req.url):
            seen_auth.append(req.headers.get("authorization", ""))
            return httpx.Response(200, headers={"Location": "https://upload.example.com/sess1"})
        return httpx.Response(200, json={"id": "yt_short_99"})

    conn = YouTubeShortsConnector(transport=httpx.MockTransport(_yt_handler))
    res = conn.publish(
        pub_store.get_post(p["id"]) and __import__("autoclip_vn.publish.models", fromlist=["Post"]).Post(
            id=1, job_id=jid, platform="youtube", title="Demo", description="", hashtags=[],
        ),
        out_dir / "video.mp4",
        {
            "client_id": "cid-pref",
            "refresh_token": "1//valid-rtok-abcdefg",
            "access_token": "ya29.stale-manual-tok",
        },
    )
    assert res.remote_id == "yt_short_99"
    assert seen_auth == ["Bearer ya29.fresh-token"]


def test_post_category_and_privacy_status_and_migration(pub_env):
    import json as _json
    import sqlite3

    from autoclip_vn.publish import service as pub_service
    from autoclip_vn.publish.models import VALID_PRIVACY_STATUSES, Post, PostCreateIn, PostPatchIn

    _, jid, out_dir = pub_env
    assert VALID_PRIVACY_STATUSES == ("private", "unlisted", "public")

    # Defaults preserved
    p_def = create_post(jid, platform="youtube", title="Default Music")
    assert p_def["category_id"] == "10"
    assert p_def["privacy_status"] == "private"

    # Custom category_id and privacy_status
    p_pod = create_post(jid, platform="youtube", title="Podcast Clip", category_id="22", privacy_status="public")
    assert p_pod["category_id"] == "22"
    assert p_pod["privacy_status"] == "public"

    # Update via update_post_fields
    p_upd = pub_service.update_post_fields(p_pod["id"], category_id="27", privacy_status="unlisted")
    assert p_upd["category_id"] == "27"
    assert p_upd["privacy_status"] == "unlisted"

    with pytest.raises(ValueError, match="privacy_status"):
        create_post(jid, platform="youtube", privacy_status="secret")
    with pytest.raises(ValueError, match="privacy_status"):
        pub_service.update_post_fields(p_pod["id"], privacy_status="friends_only")

    # Pydantic schema defaults & fields
    ci = PostCreateIn(job_id=jid)
    assert ci.category_id == "10" and ci.privacy_status == "private"
    pi = PostPatchIn(category_id="24", privacy_status="public")
    assert pi.category_id == "24" and pi.privacy_status == "public"

    # YouTubeShortsConnector sends post.category_id and post.privacy_status
    captured_meta: list[dict] = []

    def _yt_handler(req: httpx.Request) -> httpx.Response:
        if "oauth2.googleapis.com" in str(req.url):
            return httpx.Response(200, json={"access_token": "ya29.tok"})
        if "uploadType=resumable" in str(req.url):
            captured_meta.append(_json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, headers={"Location": "https://upload.example.com/s2"})
        return httpx.Response(200, json={"id": "yt_pod_42"})

    save_secret("youtube", {"client_id": "cid", "client_secret": "csec", "refresh_token": "rtok-12345"})
    approve_post(p_pod["id"], copyright_ack=True)
    pub_done = publish_post(p_pod["id"], connector=YouTubeShortsConnector(transport=httpx.MockTransport(_yt_handler)))
    assert pub_done["remote_id"] == "yt_pod_42"
    assert captured_meta[0]["snippet"]["categoryId"] == "27"
    assert captured_meta[0]["status"]["privacyStatus"] == "unlisted"

    # Fallback when Post has empty category_id / privacy_status
    conn = YouTubeShortsConnector(transport=httpx.MockTransport(_yt_handler))
    conn.publish(
        Post(id=1, job_id=jid, platform="youtube", title="Fallback", description="", category_id="", privacy_status=""),  # type: ignore[arg-type]
        out_dir / "video.mp4",
        {"access_token": "ya29.tok"},
    )
    assert captured_meta[1]["snippet"]["categoryId"] == "10"
    assert captured_meta[1]["status"]["privacyStatus"] == "private"

    # Legacy table migration via ensure_schema
    legacy = sqlite3.connect(":memory:")
    legacy.row_factory = sqlite3.Row
    legacy.executescript(
        """
        CREATE TABLE posts (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          job_id INTEGER NOT NULL,
          platform TEXT NOT NULL,
          title TEXT NOT NULL DEFAULT '',
          description TEXT NOT NULL DEFAULT '',
          hashtags_json TEXT NOT NULL DEFAULT '[]',
          scheduled_at REAL,
          status TEXT NOT NULL DEFAULT 'draft',
          copyright_ack INTEGER NOT NULL DEFAULT 0,
          approved_at REAL,
          published_at REAL,
          remote_id TEXT NOT NULL DEFAULT '',
          remote_url TEXT NOT NULL DEFAULT '',
          export_path TEXT NOT NULL DEFAULT '',
          error TEXT NOT NULL DEFAULT '',
          created_at REAL NOT NULL,
          updated_at REAL NOT NULL
        );
        INSERT INTO posts(job_id, platform, title, created_at, updated_at) VALUES (1, 'youtube', 'Old', 1.0, 1.0);
        """
    )
    pub_store.ensure_schema(legacy)
    cols = {r["name"] for r in legacy.execute("PRAGMA table_info(posts)")}
    assert {"category_id", "privacy_status"} <= cols
    row = legacy.execute("SELECT * FROM posts WHERE id=1").fetchone()
    d = pub_store._row_to_dict(row)
    assert d["category_id"] == "10" and d["privacy_status"] == "private"


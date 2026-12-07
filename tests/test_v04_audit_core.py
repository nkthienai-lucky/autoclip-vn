"""Kiểm thử Wave audit-fix: atomic claim, publish lock, SSRF/redaction, MCP hardening & SQLite/Worker perf."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from autoclip_vn import mcp_server, sched, settings
from autoclip_vn.discover import expand as discover_expand, store as discover_store
from autoclip_vn.publish import connectors, models as pub_models, secrets as pub_secrets, service as pub_service, store as pub_store
from autoclip_vn.studio import db, jobs_service, worker as worker_mod
from autoclip_vn.webhooks import security as wh_security


@pytest.fixture()
def core_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "DATA", data_dir)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data_dir / "settings.json")
    monkeypatch.setattr(settings, "_corrupt", False)
    monkeypatch.setenv("AUTOCLIP_OUT", str(out_dir))
    monkeypatch.setattr(db, "_conn", None)
    with wh_security._secret_cache_lock:
        wh_security._secret_cache_key = None
        wh_security._secret_cache_values = ()
        wh_security._secret_cache_re = wh_security._TOKEN_PAT
    yield tmp_path, data_dir, out_dir
    if db._conn is not None:
        db._conn.close()
        monkeypatch.setattr(db, "_conn", None)


def test_db_atomic_claim_indexes_whitelist_cascade_and_snapshots(core_env):
    _, data_dir, _ = core_env
    conn = db.conn()

    idx_names = {
        r["name"]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
    }
    assert "idx_jobs_parent" in idx_names
    assert "idx_jobs_outdir_status" in idx_names
    assert "idx_posts_status_sched" in idx_names

    pid = db.create(
        "viral_clips",
        "ytsearch1:podcast",
        {"style": "hormozi", "brand_kit_id": "kit-1", "huge_blob": "x" * 2000},
        title="Parent Podcast",
    )
    cands = db.save_clip_candidates(
        pid,
        [
            {"idx": 0, "start": 5.0, "end": 35.0, "score": 9.1, "title": "Clip 1"},
            {"idx": 1, "start": 40.0, "end": 72.0, "score": 8.4, "title": "Clip 2"},
        ],
    )
    child1 = db.create("single", "ytsearch1:podcast", {}, parent=pid, title="Child 1")
    child2 = db.create("single", "ytsearch1:podcast", {}, parent=pid, title="Child 2")

    assert db.claim_clip_candidate(cands[0]["id"], child1) is True
    assert db.claim_clip_candidate(cands[0]["id"], child2) is False

    db.update(child1, status="done", started=100.0, finished=112.5, result={"big": "data"})
    with_st = db.list_clip_candidates_with_status(pid)
    assert len(with_st) == 2
    assert with_st[0]["child_status"] == "done"
    assert with_st[1]["child_status"] is None

    with pytest.raises(ValueError, match="Cột jobs không hợp lệ"):
        db.update(pid, bad_column="nope")

    snaps = db.list_job_snapshots(limit=10)
    by_id = {s["id"]: s for s in snaps}
    assert by_id[child1]["elapsed"] == 12.5
    assert "options" not in by_id[child1]
    assert "result" not in by_id[child1]

    db.delete(pid)
    assert db.get(pid) is None
    assert db.list_clip_candidates(pid) == []
    assert (data_dir / "studio.db").is_file()


def test_render_clip_candidates_validation_concurrency_and_overrides(core_env):
    _, data_dir, _ = core_env
    uploads = data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    srt_ok = uploads / "ok.srt"
    srt_ok.write_text("1\n00:00:00,000 --> 00:00:02,000\nXin chao\n", encoding="utf-8")

    with pytest.raises(jobs_service.CandidateNotFoundError):
        jobs_service.render_clip_candidates(999999)

    chorus_id = db.create("chorus", "ytsearch1:song", {})
    with pytest.raises(jobs_service.CandidateValidationError):
        jobs_service.render_clip_candidates(chorus_id)

    pid = db.create(
        "viral_clips",
        "ytsearch1:talk",
        {
            "max_clips": 4,
            "min_clip_s": 15,
            "style": "modern",
            "brand_kit_id": "bk-1",
            "multi_layout": "follow",
            "aspect": "4:5",
            "brand": "KÊNH A",
            "tagline": "TAG A",
        },
        title="Talkshow",
    )
    cands = db.save_clip_candidates(
        pid,
        [
            {
                "idx": 0,
                "start": 10.0,
                "end": 42.0,
                "score": 9.0,
                "title": "Đoạn 1",
                "meta": {"card_dark": "ĐẦU", "card_highlight": "CUỐI", "caption": "Cap 1", "hashtags": ["#a"]},
            },
            {"idx": 1, "start": 60.0, "end": 95.0, "score": 8.2, "title": "Đoạn 2"},
        ],
    )

    # Từ chối override không hợp lệ (đường dẫn SRT ngoài uploads hoặc trường nội bộ giả mạo)
    with pytest.raises(jobs_service.CandidateValidationError):
        jobs_service.render_clip_candidates(pid, [cands[0]["id"]], overrides={"custom_srt": "/etc/passwd"})
    with pytest.raises(jobs_service.CandidateValidationError):
        jobs_service.render_clip_candidates(pid, [cands[0]["id"]], overrides={"forced_end": 9999.0})
    with pytest.raises(jobs_service.CandidateNotFoundError):
        jobs_service.render_clip_candidates(pid, [888888])

    # Render candidate 1 với overrides hợp lệ
    res1 = jobs_service.render_clip_candidates(
        pid,
        [cands[0]["id"]],
        overrides={"style": "hormozi", "custom_srt": str(srt_ok)},
    )
    assert res1["ok"] is True
    assert res1["job_ids"] == res1["ids"]
    assert len(res1["job_ids"]) == 1
    child1 = db.get(res1["job_ids"][0])
    assert child1 is not None
    assert child1["options"]["style"] == "hormozi"
    assert child1["options"]["aspect"] == "4:5"
    assert child1["options"]["multi_layout"] == "follow"
    assert child1["options"]["brand_kit_id"] == "bk-1"
    assert child1["options"]["custom_srt"] == str(srt_ok.resolve())
    assert child1["options"]["forced_end"] == 42.0
    assert child1["options"]["forced_title"] == "Đoạn 1"
    assert child1["options"]["forced_caption"] == "Cap 1"
    assert child1["options"]["forced_hashtags"] == ["#a"]
    assert child1["options"]["out_suffix"] == "c1"
    assert child1["options"]["clip_candidate_id"] == cands[0]["id"]

    # Đã claim -> conflict 409
    with pytest.raises(jobs_service.CandidateConflictError):
        jobs_service.render_clip_candidates(pid, [cands[0]["id"]])

    # Race hai luồng cùng gọi candidate_ids=None trên candidate còn lại -> chỉ 1 thành công
    barrier = threading.Barrier(2)
    outcomes: list[object] = []

    def _race():
        barrier.wait()
        try:
            outcomes.append(jobs_service.render_clip_candidates(pid, None))
        except Exception as exc:  # noqa: BLE001
            outcomes.append(exc)

    t1 = threading.Thread(target=_race)
    t2 = threading.Thread(target=_race)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    wins = [o for o in outcomes if isinstance(o, dict)]
    conflicts = [o for o in outcomes if isinstance(o, jobs_service.CandidateConflictError)]
    assert len(wins) == 1 and len(conflicts) == 1
    assert len(wins[0]["job_ids"]) == 1

    # Không còn pending -> CandidateConflictError
    with pytest.raises(jobs_service.CandidateConflictError):
        jobs_service.render_clip_candidates(pid, None)


def test_publish_status_lock_when_publishing_and_missing_row(core_env, monkeypatch):
    _, _, out_dir = core_env
    proj = out_dir / "p1"
    proj.mkdir(parents=True)
    (proj / "video.mp4").write_bytes(b"mp4")
    jid = db.create("single", "ytsearch1:abc", {}, out_dir=str(proj), title="Clip")
    db.update(jid, status="done")

    post = pub_service.create_post(jid, platform="export", title="Clip")
    pub_service.approve_post(post["id"], copyright_ack=True)
    claimed = pub_store.claim_for_publish(post["id"])
    assert claimed is not None and claimed["status"] == "publishing"

    with pytest.raises(pub_service.PublishConflictError):
        pub_service.approve_post(post["id"], copyright_ack=True)
    with pytest.raises(pub_service.PublishConflictError):
        pub_service.schedule_post(post["id"], time.time() + 3600)
    with pytest.raises(pub_service.PublishConflictError):
        pub_service.cancel_post(post["id"])
    with pytest.raises(pub_service.PublishConflictError):
        pub_service.delete_post(post["id"])
    with pytest.raises(pub_service.PublishConflictError):
        pub_service.update_post_fields(post["id"], title="New Title")

    # publish_post xử lý an toàn nếu row bị xoá giữa chừng trước update cuối
    post2 = pub_service.create_post(jid, platform="export", title="Clip 2")
    pub_service.approve_post(post2["id"], copyright_ack=True)
    real_update = pub_store.update_post

    def fake_update(pid, *, conn=None, **fields):
        if fields.get("status") == "published":
            return None
        return real_update(pid, conn=conn, **fields)

    monkeypatch.setattr(pub_store, "update_post", fake_update)
    with pytest.raises(connectors.PublishError, match="không còn tồn tại"):
        pub_service.publish_post(post2["id"])


def test_security_redaction_patterns_cache_and_settings_ssrf(core_env, monkeypatch):
    _, data_dir, _ = core_env
    text = (
        "groq=gsk_1234567890abcdef "
        "google=AIzaSyA1234567890abcdefghijk "
        "dash=ak-abcdef1234567890"
    )
    red = wh_security.redact_all(text)
    assert "gsk_1234567890abcdef" not in red
    assert "AIzaSyA1234567890abcdefghijk" not in red
    assert "ak-abcdef1234567890" not in red
    assert red == "groq=*** google=*** dash=***"

    # Cache hit & invalidation khi settings.json thay đổi hoặc monkeypatch
    settings.save({"llm": {"api_key": "custom-secret-alpha-1"}})
    assert wh_security.redact_all("leak custom-secret-alpha-1") == "leak ***"
    calls = 0
    orig_collect = wh_security._collect_base_secrets

    def counting_collect():
        nonlocal calls
        calls += 1
        return orig_collect()

    monkeypatch.setattr(wh_security, "_collect_base_secrets", counting_collect)
    assert wh_security.redact_all("leak custom-secret-alpha-1") == "leak ***"
    assert wh_security.redact_all("leak custom-secret-alpha-1") == "leak ***"
    assert calls == 0  # cache hit khi fingerprint không đổi

    alt_settings = data_dir / "settings_alt.json"
    alt_settings.write_text(
        json.dumps({"llm": {"api_key": "custom-secret-beta-2"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "SETTINGS_FILE", alt_settings)
    assert wh_security.redact_all("leak custom-secret-beta-2") == "leak ***"
    assert calls == 1

    # settings.py chặn link-local/metadata nhưng vẫn cho phép localhost/127.0.0.1/::1/RFC1918
    for bad_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://[fe80::1]/v1",
        "http://metadata.google.internal/computeMetadata/v1",
        "https://metadata.goog/v1",
    ):
        for sect in ("llm", "stt", "tts"):
            with pytest.raises(ValueError):
                settings.save({sect: {"base_url": bad_url}})

    for ok_url in (
        "http://localhost:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
        "http://192.168.1.50:11434/v1",
        "http://10.0.0.8:8000/v1",
    ):
        saved = settings.save({"llm": {"base_url": ok_url}})
        assert saved["llm"]["base_url"] == ok_url


def test_connectors_upload_url_validation_and_streaming(core_env, tmp_path):
    vid = tmp_path / "big.mp4"
    payload = b"ABCD" * 200_000  # ~800 KB (> 1 chunk)
    vid.write_bytes(payload)

    post_yt = pub_models.Post(id=1, job_id=1, platform="youtube", title="Demo", description="Desc")
    post_tk = pub_models.Post(id=2, job_id=1, platform="tiktok", title="Demo", description="Desc")

    # Helper kiểm tra strict *.googleapis.com cho YouTube khi transport=None
    assert connectors._validate_upload_url(
        "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=1",
        allowed_suffixes=(".googleapis.com",),
    ).startswith("https://www.googleapis.com/")
    with pytest.raises(connectors.PublishError):
        connectors._validate_upload_url(
            "https://evil.example.com/upload",
            allowed_suffixes=(".googleapis.com",),
        )
    with pytest.raises(connectors.PublishError):
        connectors._validate_upload_url(
            "http://www.googleapis.com/upload",
            allowed_suffixes=(".googleapis.com",),
        )

    # MockTransport trả Location nguy hiểm (http / metadata) -> phải bị chặn
    for bad_loc in ("http://169.254.169.254/upload", "http://127.0.0.1:9999/up"):
        yt_bad = connectors.YouTubeShortsConnector(
            transport=httpx.MockTransport(
                lambda req, loc=bad_loc: httpx.Response(200, headers={"Location": loc})
            )
        )
        with pytest.raises(connectors.PublishError):
            yt_bad.publish(post_yt, vid, {"access_token": "ya29.tok-demo-123"})

        tk_bad = connectors.TikTokConnector(
            transport=httpx.MockTransport(
                lambda req, loc=bad_loc: httpx.Response(
                    200,
                    json={"data": {"publish_id": "p1", "upload_url": loc}},
                )
            )
        )
        with pytest.raises(connectors.PublishError):
            tk_bad.publish(post_tk, vid, {"access_token": "act-tk-demo-123"})

    # Streaming upload gửi đúng toàn bộ byte & Content-Length mà không gọi Path.read_bytes
    seen_yt: list[bytes] = []
    seen_tk: list[bytes] = []

    def yt_ok(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, headers={"Location": "https://www.googleapis.com/upload/s1"})
        seen_yt.append(req.content)
        assert req.headers.get("content-length") == str(len(payload))
        return httpx.Response(200, json={"id": "yt123"})

    def tk_ok(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(
                200,
                json={"data": {"publish_id": "tk123", "upload_url": "https://open-upload.tiktokapis.com/u1"}},
            )
        seen_tk.append(req.content)
        assert req.headers.get("content-length") == str(len(payload))
        return httpx.Response(200, json={})

    res_yt = connectors.YouTubeShortsConnector(transport=httpx.MockTransport(yt_ok)).publish(
        post_yt, vid, {"access_token": "ya29.tok-demo-123"}
    )
    res_tk = connectors.TikTokConnector(transport=httpx.MockTransport(tk_ok)).publish(
        post_tk, vid, {"access_token": "act-tk-demo-123"}
    )
    assert res_yt.remote_id == "yt123" and seen_yt == [payload]
    assert res_tk.remote_id == "tk123" and seen_tk == [payload]


def test_mcp_hardening_limits_bool_notifications_discover_and_main(core_env, monkeypatch):
    # 1. Notification (không có key "id") -> không trả response kể cả với ping/tools/call
    assert mcp_server.handle_message({"jsonrpc": "2.0", "method": "ping"}) is None
    assert mcp_server.handle_message(
        {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "autoclip_list_concepts", "arguments": {}}}
    ) is None

    # 2. Từ chối bool ở các tham số int
    for tool_name, bad_args in (
        ("autoclip_discover", {"topic": "nhac", "limit": True}),
        ("autoclip_list_jobs", {"limit": False}),
        ("autoclip_get_job", {"job_id": True}),
        ("autoclip_render_candidates", {"parent_job_id": True, "candidate_ids": [1]}),
        ("autoclip_render_candidates", {"parent_job_id": 1, "candidate_ids": [False]}),
        ("autoclip_list_library", {"limit": True}),
        ("autoclip_export_pack", {"post_id": True}),
        ("autoclip_ai_usage", {"days": False}),
    ):
        resp = mcp_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": bad_args},
            }
        )
        assert resp is not None
        assert resp["result"]["isError"] is True

    # 3. _tool_discover chỉ nhận HTTPS YouTube URL
    seen_disc: list[str] = []
    monkeypatch.setattr(
        mcp_server.discover_service,
        "discover",
        lambda **kw: (seen_disc.append(str(kw.get("url"))) or {"ok": True, "candidates": []}),
    )
    bad_disc = mcp_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "autoclip_discover", "arguments": {"source_url": "https://evil.example.com/list"}},
        }
    )
    assert bad_disc is not None and bad_disc["result"]["isError"] is True
    http_disc = mcp_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "autoclip_discover", "arguments": {"source_url": "http://www.youtube.com/watch?v=1"}},
        }
    )
    assert http_disc is not None and http_disc["result"]["isError"] is True
    ok_disc = mcp_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "autoclip_discover", "arguments": {"source_url": "https://youtu.be/dQw4w9WgXcQ"}},
        }
    )
    assert ok_disc is not None and ok_disc["result"]["isError"] is False
    assert seen_disc == ["https://youtu.be/dQw4w9WgXcQ"]

    # 4. MAX_LINE_BYTES limit trong serve() -> lỗi -32600 và vẫn xử lý dòng tiếp theo
    huge_line = '{"jsonrpc":"2.0","id":9,"method":"ping","pad":"' + ("a" * (mcp_server.MAX_LINE_BYTES + 100)) + '"}'
    in_buf = io.StringIO(huge_line + "\n" + json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}) + "\n")
    out_buf = io.StringIO()
    mcp_server.serve(in_buf, out_buf)
    out_msgs = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert len(out_msgs) == 2
    assert out_msgs[0]["error"]["code"] == -32600
    assert out_msgs[1] == {"jsonrpc": "2.0", "id": 10, "result": {}}

    # 5. main() bảo vệ fd-1 khi gọi qua python -m autoclip_vn.mcp_server
    import os
    import subprocess

    env = {
        **os.environ,
        "AUTOCLIP_DATA": str(core_env[1]),
        "AUTOCLIP_OUT": str(core_env[2]),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "autoclip_vn.mcp_server"],
        input=json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip()) == {"jsonrpc": "2.0", "id": 7, "result": {}}


def test_sched_worker_reuse_discover_left_join_and_expand_fold(core_env, monkeypatch):
    _, data_dir, _ = core_env

    # 1. LeaseClient.close()
    lc = sched.LeaseClient(data_dir / "studio.db")
    assert lc._c() is not None
    lc.close()
    assert lc._conns == []

    # 2. Worker tái sử dụng 1 LeaseClient và close() khi stop()
    w = worker_mod.Worker()
    w.start()
    try:
        c1 = w._leases()
        c2 = w._leases()
        assert c1 is c2
    finally:
        w.stop()
    assert w._lease_client is None
    assert c1._conns == []

    # 3. list_discoveries dùng 1 query LEFT JOIN ... GROUP BY (không N+1)
    d1 = discover_store.create_discovery("nhạc 1", "", ["nhạc 1"], "offline", {}, [])
    d2 = discover_store.create_discovery("nhạc 2", "", ["nhạc 2"], "offline", {}, [])
    d3 = discover_store.create_discovery("nhạc 3", "", ["nhạc 3"], "offline", {}, [])
    discover_store.add_candidates(
        d1,
        [
            {"video_id": "v1", "url": "https://youtu.be/v1", "title": "V1", "status": "pending"},
            {"video_id": "v2", "url": "https://youtu.be/v2", "title": "V2", "status": "approved"},
        ],
    )
    discover_store.add_candidates(
        d2,
        [{"video_id": "v3", "url": "https://youtu.be/v3", "title": "V3", "status": "rejected"}],
    )

    executed: list[str] = []
    db.conn().set_trace_callback(executed.append)
    try:
        items = discover_store.list_discoveries(limit=10)
    finally:
        db.conn().set_trace_callback(None)

    selects = [q for q in executed if q.strip().upper().startswith("SELECT")]
    assert len(selects) == 1
    by_id = {it["id"]: it for it in items}
    assert by_id[d1]["counts"] == {"pending": 1, "approved": 1}
    assert by_id[d2]["counts"] == {"rejected": 1}
    assert by_id[d3]["counts"] == {}

    # 4. discover/expand.py so sánh dấu tiếng Việt qua _fold(suf) not in low
    kws = discover_expand.offline_keywords("Chia sẻ kinh nghiệm", n=6, content_type="podcast")
    assert "Chia sẻ kinh nghiệm chia sẻ" not in kws
    kws_no_acc = discover_expand.offline_keywords("Chia se kinh nghiem", n=6, content_type="podcast")
    assert all(not k.lower().endswith("chia sẻ") for k in kws_no_acc)
    kws_gen = discover_expand.offline_keywords("Tong hop kinh nghiem", n=6, content_type="general")
    assert all(not k.lower().endswith("tổng hợp") for k in kws_gen)

"""Kiểm thử package autoclip_vn.webhooks (SSRF, redaction, HMAC/replay, SQLite outbox & idempotency)."""

from __future__ import annotations

import hashlib
import http.server
import json
import re
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest

from autoclip_vn import settings
from autoclip_vn.analysis import remote_gpu
from autoclip_vn.publish import secrets as pub_secrets
from autoclip_vn.studio import db
from autoclip_vn.webhooks import (
    WEBHOOK_EVENTS,
    PinnedSyncBackend,
    WebhookConflictError,
    WebhookNotFoundError,
    claim_due,
    clear_replay_cache,
    create_test_delivery,
    create_webhook,
    delete_webhook,
    enqueue_event,
    get_webhook,
    idem_abort,
    idem_begin,
    idem_complete,
    list_deliveries,
    list_webhooks,
    mark_delivery_result,
    prune_old,
    redact_all,
    reset_stale_delivering,
    retry_delivery,
    sign_payload,
    truncate_redacted,
    update_webhook,
    validate_resolved_ip,
    validate_webhook_url,
    verify_inbound_hmac,
)


@pytest.fixture()
def wh_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data_dir)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data_dir / "settings.json")
    monkeypatch.setattr(settings, "_corrupt", False)
    monkeypatch.setattr(db, "_conn", None)
    clear_replay_cache()
    yield data_dir
    if db._conn is not None:
        try:
            db._conn.close()
        finally:
            db._conn = None
    clear_replay_cache()


def test_webhook_crud_secret_redaction_and_cascade(wh_env: Path):
    # Blank secret -> auto-generated 64-hex secret returned once on create
    created = create_webhook(
        name="n8n-local",
        url="http://127.0.0.1:5678/webhook/autoclip-events",
        events=["job.done", "post.published"],
    )
    wid = created["id"]
    assert re.fullmatch(r"[0-9a-f]{64}", created["secret"])
    assert created["has_secret"] is True
    assert created["enabled"] is True
    assert created["events"] == ["job.done", "post.published"]

    # Reject short manual secret (< 16 chars) and invalid events
    with pytest.raises(ValueError):
        create_webhook("bad-sec", "http://127.0.0.1:5678/hook", ["job.done"], secret="short15chars!!")
    with pytest.raises(ValueError):
        create_webhook("bad-evt", "http://127.0.0.1:5678/hook", ["unknown.event"])
    with pytest.raises(ValueError):
        create_webhook("empty-evt", "http://127.0.0.1:5678/hook", [])

    # list_webhooks & get_webhook mask secret as "***"
    listed = list_webhooks()
    assert len(listed) == 1
    assert listed[0]["secret"] == "***"
    assert listed[0]["has_secret"] is True
    fetched = get_webhook(wid)
    assert fetched is not None
    assert fetched["secret"] == "***"

    # rotate_secret returns fresh 64-hex secret once, then masked afterwards
    rotated = update_webhook(wid, rotate_secret=True)
    assert rotated is not None
    assert re.fullmatch(r"[0-9a-f]{64}", rotated["secret"])
    assert rotated["secret"] != created["secret"]
    assert get_webhook(wid)["secret"] == "***"  # type: ignore[index]

    # Enqueue directly and inside an outer db.transaction() (no nested transaction error)
    d1 = enqueue_event("job.done", {"job_id": 1, "status": "done"})
    assert len(d1) == 1
    with db.transaction() as c:
        d2 = enqueue_event("post.published", {"post_id": 2}, conn=c)
        d3 = enqueue_event("job.failed", {"job_id": 3}, conn=c)  # not subscribed
    assert len(d2) == 1
    assert d3 == []

    # Test delivery helper sets delivering + max_attempts=1 and validates parent
    td = create_test_delivery(wid, json.dumps({"event": "webhook.test"}))
    assert td["event"] == "webhook.test"
    assert td["status"] == "delivering"
    assert td["max_attempts"] == 1
    with pytest.raises((ValueError, LookupError)):
        create_test_delivery(999999, "{}")

    # Retry state checks (not-found vs conflict vs allowed)
    with pytest.raises(WebhookNotFoundError):
        retry_delivery(999999)
    with pytest.raises(WebhookConflictError):
        retry_delivery(td["id"])  # delivering cannot be retried

    mark_delivery_result(d1[0], status="failed", attempts=1, next_attempt_at=time.time() + 5, error="503")
    update_webhook(wid, enabled=False)
    with pytest.raises(WebhookConflictError):
        retry_delivery(d1[0])  # disabled parent cannot be retried

    update_webhook(wid, enabled=True)
    retried = retry_delivery(d1[0])
    assert retried["status"] == "pending"
    assert retried["attempts"] == 0
    assert retried["error"] == ""

    assert len(list_deliveries(webhook_id=wid, limit=20)) == 3

    # Delete removes webhook and cascades / cleans deliveries atomically
    assert delete_webhook(wid) is True
    assert delete_webhook(wid) is False
    assert get_webhook(wid) is None
    assert list_deliveries(webhook_id=wid) == []
    assert "job.done" in WEBHOOK_EVENTS and "webhook.test" in WEBHOOK_EVENTS


def test_ssrf_blocks_metadata_unwraps_ipv6_and_dns_rebinding(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AUTOCLIP_WEBHOOK_BLOCK_PRIVATE", raising=False)

    # Blocked URLs / schemes / userinfo / metadata / IPv6 wrappers
    bad_urls = [
        "http://169.254.169.254/latest/meta-data/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/",
        "http://[64:ff9b::169.254.169.254]/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
        "http://user@host/webhook",
        "http://@host/webhook",
        "http://ok.com\\@169.254.169.254/",
        "http://example.com/has space",
        "https://example.com/" + "a" * 490,
    ]
    for bad in bad_urls:
        with pytest.raises(ValueError, match=r".+"):
            validate_webhook_url(bad)

    # Direct IP unwrap checks (including Teredo & 6to4)
    for bad_ip in (
        "169.254.169.254",
        "fd00:ec2::254",
        "100.100.100.200",
        "::ffff:169.254.169.254",
        "64:ff9b::169.254.169.254",
        "2002:a9fe:a9fe::",
        "2001:0000:4136:e378:8000:63bf:5601:5601",
        "0.0.0.0",
        "fe80::1",
    ):
        with pytest.raises(ValueError):
            validate_resolved_ip(bad_ip)

    # Default allows loopback & Docker bridge private IPs
    assert validate_webhook_url("http://127.0.0.1:5678/webhook/autoclip") == "http://127.0.0.1:5678/webhook/autoclip"
    assert validate_webhook_url("http://172.17.0.1:5678/webhook/autoclip") == "http://172.17.0.1:5678/webhook/autoclip"
    validate_resolved_ip("::1", "localhost")

    # Strict mode blocks private, loopback, and CGNAT 100.64.0.1
    monkeypatch.setenv("AUTOCLIP_WEBHOOK_BLOCK_PRIVATE", "1")
    for blocked_in_strict in (
        "http://127.0.0.1:5678/hook",
        "http://172.17.0.1:5678/hook",
        "http://100.64.0.1/hook",
        "http://[::1]:5678/hook",
    ):
        with pytest.raises(ValueError):
            validate_webhook_url(blocked_in_strict)
    validate_resolved_ip("93.184.216.34", "example.com")
    monkeypatch.delenv("AUTOCLIP_WEBHOOK_BLOCK_PRIVATE", raising=False)

    # DNS rebinding TOCTOU: passes at validation time (93.184.216.34), blocked at connect_tcp (169.254.169.254)
    resolved_ip = ["93.184.216.34"]
    gai_calls = 0

    def fake_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        nonlocal gai_calls
        gai_calls += 1
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (resolved_ip[0], int(port)))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    assert validate_webhook_url("https://rebind.example.com/hook") == "https://rebind.example.com/hook"

    resolved_ip[0] = "169.254.169.254"
    backend = PinnedSyncBackend()
    with pytest.raises(ValueError):
        backend.connect_tcp("rebind.example.com", 443, timeout=1.0, sni_hostname="rebind.example.com")

    # Single DNS lookup inside connect_tcp to a local HTTP server (plus verify sni_hostname kwarg accepted)
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        resolved_ip[0] = "127.0.0.1"
        gai_calls = 0
        transport = httpx.HTTPTransport(trust_env=False)
        transport._pool._network_backend = PinnedSyncBackend()
        with httpx.Client(transport=transport, trust_env=False) as client:
            resp = client.post(f"http://rebind.example.com:{port}/hook", content=b"{}")
        assert resp.status_code == 200
        assert gai_calls == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_redact_all_masks_remote_gpu_and_truncated_boundary(wh_env: Path):
    pub_secrets.save_secret("youtube", {
        "client_id": "yt-cid-1234",
        "client_secret": "yt-csec-secret-9999",
        "refresh_token": "yt-rtok-secret-8888",
        "account_name": "@SafeDisplayName",
    })
    pub_secrets.save_secret("tiktok", {
        "access_token": "tt-atok-secret-33334444",
    })
    settings.save({
        "access_token": "adm-tok-0123456789abcdef",
        "llm": {"api_key": "sk-llm-secret-11112222"},
        "stt": {"api_key": "stt-secret-22223333"},
        "tts": {"api_key": "tts-secret-44445555"},
        "webhook": {"inbound_secret": "inb-secret-0123456789abcdef"},
    })
    remote_gpu.upsert_profile(
        name="Modal GPU",
        provider="modal",
        accelerator="modal_t4",
        idle_minutes=5,
        modal_token_id="ak-modalid12345",
        modal_token_secret="as-modal-secret-zyxwvut9876",
    )
    remote_gpu.upsert_profile(
        name="Kaggle GPU",
        provider="kaggle",
        kaggle_username="kuser",
        kaggle_key="kgat_kaggle_secret_55556666",
    )
    remote_gpu.upsert_profile(
        name="Colab Worker",
        provider="colab",
        url="https://colab-worker.trycloudflare.com",
        token="rgpu-worker-token-77778888",
    )

    # All secrets masked; short/empty/"***" extra junk ignored; display name untouched
    raw = (
        "yt=yt-csec-secret-9999 rtok=yt-rtok-secret-8888 tt=tt-atok-secret-33334444 "
        "adm=adm-tok-0123456789abcdef llm=sk-llm-secret-11112222 "
        "stt=stt-secret-22223333 tts=tts-secret-44445555 inb=inb-secret-0123456789abcdef "
        "modal=as-modal-secret-zyxwvut9876 kag=kgat_kaggle_secret_55556666 "
        "worker=rgpu-worker-token-77778888 wh=wh-extra-secret-4321 acct=@SafeDisplayName"
    )
    red = redact_all(raw, extra=("", "***", "a", "wh-extra-secret-4321"))
    for leaked in (
        "yt-csec-secret-9999",
        "yt-rtok-secret-8888",
        "tt-atok-secret-33334444",
        "adm-tok-0123456789abcdef",
        "sk-llm-secret-11112222",
        "stt-secret-22223333",
        "tts-secret-44445555",
        "inb-secret-0123456789abcdef",
        "as-modal-secret-zyxwvut9876",
        "kgat_kaggle_secret_55556666",
        "rgpu-worker-token-77778888",
        "wh-extra-secret-4321",
    ):
        assert leaked not in red
    assert "@SafeDisplayName" in red

    # Secret straddling offset 490..520 MUST be masked BEFORE slicing to 500 chars
    straddle_err = ("x" * 490) + "kgat_kaggle_secret_55556666" + " trailing text"
    truncated = truncate_redacted(straddle_err, limit=500)
    assert len(truncated) <= 500
    assert "kgat_" not in truncated
    assert "5555" not in truncated
    assert truncated.endswith("*** trailing text"[: len(truncated) - 490])

    # Also verify mark_delivery_result redacts BEFORE 500-char slicing
    wh = create_webhook("hook", "http://127.0.0.1:5678/wh", ["job.done"], secret="wh-secret-1234567890abcd")
    dids = enqueue_event("job.done", {"job_id": 1})
    claim_due(limit=1)
    straddle_resp = ("r" * 492) + "wh-secret-1234567890abcd" + " end"
    updated = mark_delivery_result(
        dids[0],
        status="dead",
        attempts=1,
        http_status=400,
        response_excerpt=straddle_resp,
        error=("e" * 490) + "as-modal-secret-zyxwvut9876",
        extra_secrets=(wh["secret"],),
    )
    assert updated is not None
    assert "wh-secret" not in updated["response_excerpt"]
    assert "as-modal" not in updated["error"]
    assert len(updated["response_excerpt"]) <= 500
    assert len(updated["error"]) <= 500


def test_hmac_signing_replay_cache_and_idempotency_state_machine(wh_env: Path):
    secret = "inbound-secret-1234567890"
    body = b'{"action":"create_job","payload":{"sources":["ytsearch1:nhac"]}}'
    now = 1796350000.0
    ts = int(now)

    sig = sign_payload(secret, ts, body)
    assert re.fullmatch(r"sha256=[0-9a-f]{64}", sig)

    # Wrong signature must not pollute replay cache for subsequent valid request
    ok_bad, _ = verify_inbound_hmac(secret, str(ts), "sha256=" + ("0" * 64), body, now=now)
    assert ok_bad is False

    # Valid signature passes once
    ok1, _ = verify_inbound_hmac(secret, str(ts), sig, body, now=now + 10)
    assert ok1 is True

    # Identical (ts, sig) within 600s fails replay check
    ok2, reason2 = verify_inbound_hmac(secret, str(ts), sig, body, now=now + 100)
    assert ok2 is False
    assert reason2

    # Drift > 300s rejected
    ok3, _ = verify_inbound_hmac(secret, str(ts), sign_payload(secret, ts, body), body, now=now + 301)
    assert ok3 is False

    # Bad header formats rejected
    assert verify_inbound_hmac(secret, "not-digits", sig, body, now=now)[0] is False
    assert verify_inbound_hmac(secret, str(ts), "sha256=BADHEX", body, now=now)[0] is False
    assert verify_inbound_hmac(secret, None, sig, body, now=now)[0] is False

    # 2-phase idempotency state machine
    h1 = hashlib.sha256(b"payload-1").hexdigest()
    h2 = hashlib.sha256(b"payload-2").hexdigest()
    assert idem_begin("key-1", "create_job", h1, now=now) == ("new", 0, "")
    assert idem_begin("key-1", "create_job", h1, now=now + 5) == ("in_progress", 409, "")
    assert idem_begin("key-1", "create_job", h2, now=now + 5) == ("conflict", 409, "")
    assert idem_begin("key-1", "discover", h1, now=now + 5) == ("conflict", 409, "")

    idem_complete("key-1", 200, '{"ok":true}', now=now + 6)
    assert idem_begin("key-1", "create_job", h1, now=now + 10) == ("completed", 200, '{"ok":true}')
    assert idem_begin("key-1", "create_job", h2, now=now + 10) == ("conflict", 409, "")

    # Abort removes in_progress only
    idem_abort("key-1")
    assert idem_begin("key-1", "create_job", h1, now=now + 11) == ("completed", 200, '{"ok":true}')
    assert idem_begin("key-2", "discover", h1, now=now) == ("new", 0, "")
    idem_abort("key-2")
    assert idem_begin("key-2", "discover", h1, now=now + 1) == ("new", 0, "")

    # Expired completed key can be reused after 86400s
    assert idem_begin("key-1", "create_job", h1, now=now + 86407) == ("new", 0, "")

    # prune_old removes old delivered/dead + expired idempotency, NEVER pending/failed/delivering
    wh = create_webhook("prune-hook", "http://127.0.0.1:5678/wh", ["*"], secret="prune-secret-1234567890")
    old_ts = now - 40 * 86400
    d_pend = enqueue_event("job.done", {"id": 1}, now=old_ts)[0]
    d_fail = enqueue_event("job.done", {"id": 2}, now=old_ts)[0]
    d_deliv = enqueue_event("job.done", {"id": 3}, now=old_ts)[0]
    d_done_old = enqueue_event("job.done", {"id": 4}, now=old_ts)[0]
    d_dead_old = enqueue_event("job.done", {"id": 5}, now=old_ts)[0]

    # Transition rows appropriately
    claimed = claim_due(limit=5, now=old_ts)
    assert len(claimed) == 5
    mark_delivery_result(d_fail, status="failed", attempts=1, next_attempt_at=old_ts + 5)
    mark_delivery_result(d_done_old, status="delivered", attempts=1, delivered_at=old_ts)
    mark_delivery_result(d_dead_old, status="dead", attempts=3)
    # Leave d_deliv in 'delivering'; reset d_pend via reset_stale_delivering check
    with db.transaction() as c:
        c.execute("UPDATE webhook_deliveries SET status='pending' WHERE id=?", (d_pend,))

    prune_old(now=now)
    remaining_ids = {row["id"] for row in list_deliveries(webhook_id=wh["id"], limit=100)}
    assert {d_pend, d_fail, d_deliv}.issubset(remaining_ids)
    assert d_done_old not in remaining_ids
    assert d_dead_old not in remaining_ids

    # Stale delivering resets back to pending on recovery
    assert reset_stale_delivering(now=now) == 1
    statuses = {row["id"]: row["status"] for row in list_deliveries(webhook_id=wh["id"], limit=100)}
    assert statuses[d_deliv] == "pending"


def test_dispatcher_backoff_retry_and_4096_cap(wh_env: Path, monkeypatch: pytest.MonkeyPatch):
    from autoclip_vn.webhooks import dispatcher

    # 1. Payload builders: build_job_data & build_post_data
    out_dir = wh_env.parent / "out_job"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "video.mp4").write_bytes(b"mp4")
    (out_dir / "cover.jpg").write_bytes(b"jpg")

    settings.save({"access_token": "adm-tok-secret-job-999"})
    done_job = {
        "id": 11,
        "kind": "notcao",
        "source": "https://www.youtube.com/watch?v=abc",
        "title": "Nốt cao G5",
        "status": "done",
        "started": 100.0,
        "finished": 112.5,
        "out_dir": str(out_dir),
        "error": "",
        "result": {"hook": "  Lên nốt G5 cực gắt  ", "qa": {"ok": True}, "timings": {"render": 4.2}},
    }
    jd = dispatcher.build_job_data(done_job)
    assert jd["job_id"] == 11
    assert jd["video_url"] == "/files/11/video.mp4"
    assert jd["cover_url"] == "/files/11/cover.jpg"
    assert jd["hook"] == "Lên nốt G5 cực gắt"
    assert jd["qa"] == {"ok": True}
    assert jd["timings"] == {"render": 4.2}
    assert jd["elapsed"] == 12.5

    # Dict hook -> "", analyze/export/proxy -> video_url=None, missing files -> None
    dict_hook_job = {
        **done_job,
        "id": 12,
        "kind": "analyze",
        "result": {"hook": {"dark": "D", "highlight": "H"}},
    }
    jd_an = dispatcher.build_job_data(dict_hook_job)
    assert jd_an["video_url"] is None
    assert jd_an["hook"] == ""
    assert dispatcher.build_job_data({**done_job, "id": 14, "kind": "export"})["video_url"] is None
    assert dispatcher.build_job_data({**done_job, "id": 15, "kind": "proxy"})["video_url"] is None

    no_files_job = {
        **done_job,
        "id": 13,
        "kind": "chorus",
        "out_dir": str(wh_env.parent / "missing_dir"),
        "error": "failed with adm-tok-secret-job-999",
        "result": None,
    }
    jd_miss = dispatcher.build_job_data(no_files_job)
    assert jd_miss["video_url"] is None
    assert jd_miss["cover_url"] is None
    assert jd_miss["hook"] == ""
    assert "adm-tok-secret-job-999" not in jd_miss["error"]

    pd_exp = dispatcher.build_post_data({
        "id": 7,
        "job_id": 11,
        "platform": "export",
        "title": "Post ZIP",
        "status": "published",
        "copyright_ack": True,
        "export_path": str(out_dir / "publish_pack_7.zip"),
        "error": "err adm-tok-secret-job-999",
    })
    assert pd_exp["export_url"] == "/api/posts/7/export-pack"
    assert "adm-tok-secret-job-999" not in pd_exp["error"]
    pd_yt = dispatcher.build_post_data({
        "id": 8,
        "job_id": 11,
        "platform": "youtube",
        "title": "Post YT",
        "status": "published",
        "copyright_ack": True,
        "export_path": "",
    })
    assert pd_yt["export_url"] is None

    # 2. HTTP 200 -> delivered + verify headers & envelope
    secret = "wh-dispatch-secret-0123456789abcdef"
    wh = create_webhook("dispatch-hook", "http://127.0.0.1:5678/webhook", ["*"], secret=secret)
    captured_reqs: list[tuple[dict[str, str], bytes]] = []

    def ok_handler(req: httpx.Request) -> httpx.Response:
        captured_reqs.append(({k.lower(): v for k, v in req.headers.items()}, req.content))
        return httpx.Response(200, json={"received": True})

    now0 = 1796350000.0
    d_ok_id = enqueue_event("job.done", {"job_id": 1}, now=now0)[0]
    assert dispatcher.dispatch_due(transport=httpx.MockTransport(ok_handler), now=now0) == 1
    row_ok = list_deliveries(webhook_id=wh["id"], limit=10)[0]
    assert row_ok["id"] == d_ok_id
    assert row_ok["status"] == "delivered"
    assert row_ok["http_status"] == 200
    assert row_ok["attempts"] == 1
    assert row_ok["delivered_at"] == now0
    hdrs, body = captured_reqs[-1]
    assert hdrs["x-autoclip-event"] == "job.done"
    assert hdrs["x-autoclip-delivery"] == row_ok["delivery_uuid"]
    assert hdrs["x-autoclip-timestamp"] == str(int(now0))
    assert hdrs["x-autoclip-signature"] == sign_payload(secret, int(now0), body)
    assert hdrs["user-agent"] == "autoclip-vn-webhook/1.0"

    # 3. 503 -> +5s (attempt 1), Timeout -> +30s (attempt 2), 503 -> dead (attempt 3); fresh timestamp & sig, same delivery UUID
    seen_attempts: list[tuple[str, str, str]] = []
    attempt_mode = ["503"]

    def flaky_handler(req: httpx.Request) -> httpx.Response:
        seen_attempts.append((
            req.headers["X-AutoClip-Delivery"],
            req.headers["X-AutoClip-Timestamp"],
            req.headers["X-AutoClip-Signature"],
        ))
        if attempt_mode[0] == "timeout":
            raise httpx.ReadTimeout("timed out", request=req)
        return httpx.Response(503, text="upstream down")

    flaky_tr = httpx.MockTransport(flaky_handler)
    d_retry_id = enqueue_event("job.failed", {"job_id": 2}, now=now0)[0]

    assert dispatcher.dispatch_due(transport=flaky_tr, now=now0) == 1
    r1 = [r for r in list_deliveries(webhook_id=wh["id"], limit=20) if r["id"] == d_retry_id][0]
    assert r1["status"] == "failed" and r1["attempts"] == 1 and r1["next_attempt_at"] == now0 + 5.0

    # Due check before +5s should claim 0
    assert dispatcher.dispatch_due(transport=flaky_tr, now=now0 + 4.9) == 0

    attempt_mode[0] = "timeout"
    t2 = now0 + 5.0
    assert dispatcher.dispatch_due(transport=flaky_tr, now=t2) == 1
    r2 = [r for r in list_deliveries(webhook_id=wh["id"], limit=20) if r["id"] == d_retry_id][0]
    assert r2["status"] == "failed" and r2["attempts"] == 2 and r2["next_attempt_at"] == t2 + 30.0

    attempt_mode[0] = "503"
    t3 = t2 + 30.0
    assert dispatcher.dispatch_due(transport=flaky_tr, now=t3) == 1
    r3 = [r for r in list_deliveries(webhook_id=wh["id"], limit=20) if r["id"] == d_retry_id][0]
    assert r3["status"] == "dead" and r3["attempts"] == 3

    assert len(seen_attempts) == 3
    # Delivery UUID preserved, timestamp & signature refreshed on each attempt
    assert len({a[0] for a in seen_attempts}) == 1
    assert seen_attempts[0][1] == str(int(now0))
    assert seen_attempts[1][1] == str(int(t2))
    assert seen_attempts[2][1] == str(int(t3))
    assert len({a[2] for a in seen_attempts}) == 3

    # 4. 404 & 302 redirect (follow_redirects=False) go straight to dead; SSRF & invalid port go straight to dead
    update_webhook(wh["id"], enabled=False)
    redirect_followed = False

    def perm_handler(req: httpx.Request) -> httpx.Response:
        nonlocal redirect_followed
        if str(req.url).endswith("/redir-target"):
            redirect_followed = True
            return httpx.Response(200)
        if "404" in str(req.url):
            return httpx.Response(404, text="not found")
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/redir-target"})

    perm_tr = httpx.MockTransport(perm_handler)
    wh_404 = create_webhook("hook-404", "http://127.0.0.1:5678/404", ["post.approved"], secret=secret)
    wh_302 = create_webhook("hook-302", "http://127.0.0.1:5678/302", ["post.approved"], secret=secret)
    enqueue_event("post.approved", {"post_id": 99}, now=now0)
    assert dispatcher.dispatch_due(transport=perm_tr, now=now0) == 2
    assert redirect_followed is False
    assert list_deliveries(webhook_id=wh_404["id"], limit=5)[0]["status"] == "dead"
    assert list_deliveries(webhook_id=wh_302["id"], limit=5)[0]["status"] == "dead"

    # SSRF (when AUTOCLIP_WEBHOOK_BLOCK_PRIVATE=1 enabled after webhook creation) goes straight to dead
    with monkeypatch.context() as mp:
        mp.setenv("AUTOCLIP_WEBHOOK_BLOCK_PRIVATE", "1")
        d_ssrf = enqueue_event("post.approved", {"post_id": 101}, now=now0)
        assert len(d_ssrf) == 2
        assert dispatcher.dispatch_due(transport=perm_tr, now=now0) == 2
        for wid_p in (wh_404["id"], wh_302["id"]):
            assert list_deliveries(webhook_id=wid_p, limit=5)[0]["status"] == "dead"

    # 408 / 429 are transient and follow [5, 30] retry backoff; 10s monotonic deadline triggers timeout retry
    update_webhook(wh_404["id"], enabled=False)
    update_webhook(wh_302["id"], enabled=False)
    update_webhook(wh["id"], enabled=True)

    d_429 = enqueue_event("job.done", {"job_id": 429}, now=now0)[0]
    assert dispatcher.dispatch_due(transport=httpx.MockTransport(lambda r: httpx.Response(429, text="slow down")), now=now0) == 1
    r_429 = [r for r in list_deliveries(webhook_id=wh["id"], limit=20) if r["id"] == d_429][0]
    assert r_429["status"] == "failed" and r_429["next_attempt_at"] == now0 + 5.0
    # Clear d_429 before next subtest
    mark_delivery_result(d_429, status="dead", attempts=3)

    # Monotonic wall-clock 10.0s deadline enforcement on trickle stream
    mono_vals = iter([100.0, 100.1, 110.5, 110.5])
    with monkeypatch.context() as mp:
        mp.setattr(time, "monotonic", lambda: next(mono_vals, 110.5))
        d_slow = enqueue_event("job.done", {"job_id": 910}, now=now0)[0]
        assert dispatcher.dispatch_due(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"slow")), now=now0) == 1
    r_slow = [r for r in list_deliveries(webhook_id=wh["id"], limit=20) if r["id"] == d_slow][0]
    assert r_slow["status"] == "failed" and r_slow["next_attempt_at"] == now0 + 5.0
    mark_delivery_result(d_slow, status="dead", attempts=3)

    # 5. trust_env=False ignores HTTP_PROXY & 64 KiB stream stops reading after <= 4096 bytes + redacts straddling secret
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:19999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:19999")
    bytes_yielded = 0

    class _LargeStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal bytes_yielded
            first = ("x" * 490) + secret + ("y" * 1024)
            chunk1 = first.encode("utf-8")[:1024]
            bytes_yielded += len(chunk1)
            yield chunk1
            for _ in range(63):
                bytes_yielded += 1024
                yield b"z" * 1024

    def big_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_LargeStream())

    d_big = enqueue_event("post.published", {"post_id": 100}, now=now0)[0]
    assert dispatcher.dispatch_due(transport=httpx.MockTransport(big_handler), now=now0) >= 1
    big_row = [r for r in list_deliveries(limit=50) if r["id"] == d_big][0]
    assert bytes_yielded <= 4096
    assert big_row["status"] == "delivered"
    assert len(big_row["response_excerpt"]) <= 500
    assert secret not in big_row["response_excerpt"]

    # 6. Synchronous test_webhook_now() creates delivering + max_attempts=1 and finalizes without Worker double-send
    test_calls = 0

    def test_handler(req: httpx.Request) -> httpx.Response:
        nonlocal test_calls
        test_calls += 1
        # During the HTTP call, row in DB is 'delivering' with max_attempts=1 so Worker._loop() claim_due skips it
        assert claim_due(limit=10, now=now0) == []
        return httpx.Response(503, text="unavailable")

    td = dispatcher.test_webhook_now(wh["id"], transport=httpx.MockTransport(test_handler), now=now0)
    assert test_calls == 1
    assert td["event"] == "webhook.test"
    assert td["max_attempts"] == 1
    assert td["status"] == "dead"  # failed on max_attempts=1 goes straight to dead, never pending/failed

    def ok_test_handler(req: httpx.Request) -> httpx.Response:
        nonlocal test_calls
        test_calls += 1
        return httpx.Response(200, text="pong")

    td_ok = dispatcher.test_webhook_now(wh["id"], transport=httpx.MockTransport(ok_test_handler), now=now0)
    assert test_calls == 2
    assert td_ok["status"] == "delivered"
    assert td_ok["http_status"] == 200
    assert td_ok["response_excerpt"] == "pong"

    # Unexpected BaseException/RuntimeError in send_delivery still finalizes test delivery out of 'delivering'
    with monkeypatch.context() as mp:
        mp.setattr(dispatcher, "send_delivery", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            dispatcher.test_webhook_now(wh["id"], now=now0)
    latest_test = list_deliveries(webhook_id=wh["id"], limit=1)[0]
    assert latest_test["event"] == "webhook.test"
    assert latest_test["status"] == "dead"

    # Out-of-range port goes straight to dead without retry
    with db.transaction() as c:
        c.execute("UPDATE webhooks SET url=? WHERE id=?", ("http://127.0.0.1:99999/badport", wh["id"]))
    d_badport = enqueue_event("job.done", {"job_id": 99999}, now=now0)[0]
    assert dispatcher.dispatch_due(now=now0) == 1
    r_bp = [r for r in list_deliveries(webhook_id=wh["id"], limit=20) if r["id"] == d_badport][0]
    assert r_bp["status"] == "dead" and r_bp["attempts"] == 1


def test_event_hooks_and_crash_recovery(wh_env: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import sys

    from autoclip_vn.discover import service as disc_service, store as disc_store
    from autoclip_vn.publish import service as pub_service, store as pub_store
    from autoclip_vn.publish.connectors import PublishResult
    from autoclip_vn.studio.worker import Worker

    wh = create_webhook("all-events", "http://127.0.0.1:5678/events", ["*"], secret="all-events-secret-0123456789")

    def events_seen() -> list[dict]:
        return list(reversed(list_deliveries(webhook_id=wh["id"], limit=100)))

    # 1. discover.approve() -> discover.approved (atomic inside transaction)
    did = disc_store.create_discovery("nhac tre", "", ["nhac tre"], "rule", {}, [], status="done")
    disc_store.add_candidates(did, [{
        "video_id": "vid1",
        "url": "https://www.youtube.com/watch?v=vid1",
        "title": "Bai 1",
        "uploader": "U",
        "channel": "C",
        "license": "cc",
        "duration": 180.0,
        "views": 1000,
        "likes": 100,
        "has_subs": False,
        "lang": "vi",
        "score": 0.9,
        "score_parts": {},
        "status": "pending",
        "reason": "",
    }])
    cid = disc_store.get_discovery(did)["candidates"][0]["id"]  # type: ignore[index]
    app_res = disc_service.approve(did, [cid], "chorus", {})
    assert len(app_res["job_ids"]) == 1
    ev_disc = [d for d in events_seen() if d["event"] == "discover.approved"]
    assert len(ev_disc) == 1
    disc_payload = json.loads(ev_disc[0]["payload_json"])
    assert disc_payload["data"] == {
        "discovery_id": did,
        "kind": "chorus",
        "job_ids": app_res["job_ids"],
        "batch": app_res["batch"],
        "count": 1,
    }
    # Re-approving already approved candidate skips all and enqueues nothing
    app_empty = disc_service.approve(did, [cid], "chorus", {})
    assert app_empty["job_ids"] == []
    assert len([d for d in events_seen() if d["event"] == "discover.approved"]) == 1

    # 2. Worker.cancel() queued path -> job.canceled
    w = Worker()
    jid_queued = app_res["job_ids"][0]
    assert w.cancel(jid_queued) is True
    assert db.get(jid_queued)["status"] == "canceled"  # type: ignore[index]
    assert [d for d in events_seen() if d["event"] == "job.canceled"]

    # 3. Worker._launch() OSError -> job.failed
    jid_launch_err = db.create("analyze", "ytsearch1:fail", {})
    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(OSError("no binary")))
        assert w._launch(db.get(jid_launch_err)) is False  # type: ignore[arg-type]
    assert db.get(jid_launch_err)["status"] == "failed"  # type: ignore[index]
    assert any(
        d["event"] == "job.failed" and json.loads(d["payload_json"])["data"]["job_id"] == jid_launch_err
        for d in events_seen()
    )

    # 4. Worker._pump() finish: done, failed (with remote_gpu secret straddling byte 500), and canceled
    out_dir = wh_env.parent / "pump_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42DEMO")
    (out_dir / "cover.jpg").write_bytes(b"\xff\xd8\xff\xe0COVER")

    jid_done = db.create("notcao", "https://www.youtube.com/watch?v=done1", {}, out_dir=str(out_dir))
    db.claim(jid_done)
    res_json = json.dumps({"title": "Done Clip", "out_dir": str(out_dir), "hook": "Len not C5", "qa": {"ok": True}, "timings": {"all": 1.2}})
    proc_done = subprocess.Popen(
        [sys.executable, "-c", f"print('@@RESULT ' + {res_json!r})"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    w.procs[jid_done] = proc_done
    w._pump(db.get(jid_done), proc_done)  # type: ignore[arg-type]
    ev_done = [
        json.loads(d["payload_json"])
        for d in events_seen()
        if d["event"] == "job.done" and json.loads(d["payload_json"])["data"]["job_id"] == jid_done
    ]
    assert len(ev_done) == 1
    assert ev_done[0]["data"]["video_url"] == f"/files/{jid_done}/video.mp4"
    assert ev_done[0]["data"]["cover_url"] == f"/files/{jid_done}/cover.jpg"
    assert ev_done[0]["data"]["hook"] == "Len not C5"

    remote_gpu.upsert_profile(
        name="Kag",
        provider="kaggle",
        kaggle_username="u",
        kaggle_key="kgat_pump_secret_490_520_xyz",
    )
    jid_fail = db.create("chorus", "ytsearch1:failpump", {})
    db.claim(jid_fail)
    err_straddle = ("e" * 490) + "kgat_pump_secret_490_520_xyz" + " end"
    proc_fail = subprocess.Popen(
        [sys.executable, "-c", f"import json; print('@@ERROR ' + json.dumps({err_straddle!r}))"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    w.procs[jid_fail] = proc_fail
    w._pump(db.get(jid_fail), proc_fail)  # type: ignore[arg-type]
    assert "kgat_pump_secret" not in (db.get(jid_fail)["error"] or "")  # type: ignore[index]
    ev_fail = [
        json.loads(d["payload_json"])
        for d in events_seen()
        if d["event"] == "job.failed" and json.loads(d["payload_json"])["data"]["job_id"] == jid_fail
    ]
    assert len(ev_fail) == 1
    assert "kgat_pump_secret" not in ev_fail[0]["data"]["error"]

    # _pump canceled path -> job.canceled
    jid_pump_cancel = db.create("chorus", "ytsearch1:cancelpump", {})
    db.claim(jid_pump_cancel)
    proc_cancel = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.05)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    w.procs[jid_pump_cancel] = proc_cancel
    w.canceled.add(jid_pump_cancel)
    w._pump(db.get(jid_pump_cancel), proc_cancel)  # type: ignore[arg-type]
    assert db.get(jid_pump_cancel)["status"] == "canceled"  # type: ignore[index]
    assert any(
        d["event"] == "job.canceled" and json.loads(d["payload_json"])["data"]["job_id"] == jid_pump_cancel
        for d in events_seen()
    )

    # 5. db.reset_orphans() -> job.failed
    jid_orphan = db.create("chorus", "ytsearch1:orphan", {}, title="OrphanJob")
    db.claim(jid_orphan)
    db.reset_orphans()
    assert db.get(jid_orphan)["status"] == "failed"  # type: ignore[index]
    assert any(
        d["event"] == "job.failed" and json.loads(d["payload_json"])["data"]["job_id"] == jid_orphan
        for d in events_seen()
    )

    # 6. publish.approve_post() -> post.approved; publish_post() -> post.published (export + youtube) & post.failed
    p_exp = pub_service.create_post(jid_done, platform="export", title="Export Clip")
    pub_service.approve_post(p_exp["id"], copyright_ack=True)
    assert any(
        d["event"] == "post.approved" and json.loads(d["payload_json"])["data"]["post_id"] == p_exp["id"]
        for d in events_seen()
    )
    pub_done = pub_service.publish_post(p_exp["id"])
    assert pub_done["status"] == "published"
    ev_pub = [
        json.loads(d["payload_json"])
        for d in events_seen()
        if d["event"] == "post.published" and json.loads(d["payload_json"])["data"]["post_id"] == p_exp["id"]
    ]
    assert len(ev_pub) == 1
    assert ev_pub[0]["data"]["export_url"] == f"/api/posts/{p_exp['id']}/export-pack"

    pub_secrets.save_secret("youtube", {"client_id": "cid", "client_secret": "csec", "refresh_token": "rtok"})
    p_yt = pub_service.create_post(jid_done, platform="youtube", title="YT Clip")
    pub_service.approve_post(p_yt["id"], copyright_ack=True)

    class _OkYTConnector:
        def publish(self, post, video_path, creds):
            return PublishResult(remote_id="yt123", remote_url="https://www.youtube.com/shorts/yt123")

    pub_service.publish_post(p_yt["id"], connector=_OkYTConnector())  # type: ignore[arg-type]
    ev_yt_pub = [
        json.loads(d["payload_json"])
        for d in events_seen()
        if d["event"] == "post.published" and json.loads(d["payload_json"])["data"]["post_id"] == p_yt["id"]
    ]
    assert len(ev_yt_pub) == 1
    assert ev_yt_pub[0]["data"]["remote_id"] == "yt123"
    assert ev_yt_pub[0]["data"]["export_url"] is None

    pub_secrets.save_secret("tiktok", {"access_token": "tt-fail-secret-123456"})
    p_tk = pub_service.create_post(jid_done, platform="tiktok", title="TikTok Fail")
    pub_service.approve_post(p_tk["id"], copyright_ack=True)

    class _FailConnector:
        def publish(self, post, video_path, creds):
            raise RuntimeError("tiktok rejected Bearer tt-fail-secret-123456")

    with pytest.raises(pub_service.PublishError):
        pub_service.publish_post(p_tk["id"], connector=_FailConnector())  # type: ignore[arg-type]
    ev_pfail = [
        json.loads(d["payload_json"])
        for d in events_seen()
        if d["event"] == "post.failed" and json.loads(d["payload_json"])["data"]["post_id"] == p_tk["id"]
    ]
    assert len(ev_pfail) == 1
    assert "tt-fail-secret-123456" not in ev_pfail[0]["data"]["error"]

    # 7. Worker.start() crash recovery (delivering -> pending, in_progress cleared, publishing -> failed + post.failed, NO re-upload)
    update_webhook(wh["id"], enabled=False)
    received_paths: list[str] = []

    class _HookSrv(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0") or 0)
            _ = self.rfile.read(ln)
            received_paths.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _HookSrv)
    srv_port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        wh_live = create_webhook("live-srv", f"http://127.0.0.1:{srv_port}/cb", ["post.failed", "job.done"], secret="live-secret-0123456789")
        # Stale 'delivering' delivery row
        stale_deliv_id = enqueue_event("job.done", {"job_id": 777})[0]
        with db.transaction() as c:
            c.execute("UPDATE webhook_deliveries SET status='delivering' WHERE id=?", (stale_deliv_id,))
        # Stale 'in_progress' idempotency key
        assert idem_begin("stuck-idem-key", "create_job", "hash-abc") == ("new", 0, "")
        # Stale 'publishing' post (must NOT be re-uploaded on start())
        p_stuck = pub_service.create_post(jid_done, platform="youtube", title="Stuck Upload")
        pub_service.approve_post(p_stuck["id"], copyright_ack=True)
        assert pub_store.claim_for_publish(p_stuck["id"]) is not None

        upload_calls = 0

        def fail_if_uploaded(*a, **kw):
            nonlocal upload_calls
            upload_calls += 1
            return PublishResult(remote_id="nope", remote_url="")

        monkeypatch.setattr("autoclip_vn.publish.connectors.YouTubeShortsConnector.publish", fail_if_uploaded)

        w2 = Worker()
        assert w2._wh_executor is None  # created in start(), not __init__
        w2.start()
        try:
            assert w2._wh_executor is not None
            assert upload_calls == 0
            stuck_after = pub_store.get_post(p_stuck["id"])
            assert stuck_after is not None and stuck_after["status"] == "failed"
            assert stuck_after["error"] == "Server dừng giữa chừng khi đang đăng"
            # Stuck idempotency key was cleared
            assert idem_begin("stuck-idem-key", "create_job", "hash-abc") == ("new", 0, "")

            # Wait briefly for Worker._loop() + _wh_executor to deliver both stale delivering & post.failed
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                rows = list_deliveries(webhook_id=wh_live["id"], limit=20)
                if len(rows) >= 2 and all(r["status"] == "delivered" for r in rows):
                    break
                time.sleep(0.05)

            live_rows = list_deliveries(webhook_id=wh_live["id"], limit=20)
            assert any(r["id"] == stale_deliv_id and r["status"] == "delivered" for r in live_rows)
            assert any(r["event"] == "post.failed" and r["status"] == "delivered" for r in live_rows)
            assert upload_calls == 0
        finally:
            w2.stop()

        assert w2._wh_executor is None
        assert w2._thread is None

        # Backpressure check: with 2 inflight non-done futures, _loop does not claim pending deliveries
        from concurrent.futures import Future, ThreadPoolExecutor
        import autoclip_vn.webhooks as wh_mod

        w_bp = Worker()
        w_bp._wh_executor = ThreadPoolExecutor(max_workers=2)
        f1: Future[object] = Future()
        f2: Future[object] = Future()
        w_bp._wh_inflight = {f1, f2}
        claim_calls: list[int] = []

        def spy_claim_due(limit=10, *, now=None):
            claim_calls.append(limit)
            return []

        d_bp = enqueue_event("job.done", {"job_id": 888})[0]
        with monkeypatch.context() as mp:
            mp.setattr(wh_mod, "claim_due", spy_claim_due)
            mp.setattr(w_bp._stop, "wait", lambda timeout=None: (w_bp._stop.set(), True)[1])
            w_bp._loop()
        assert claim_calls == []  # wh_slots == max(0, 2 - 2) == 0 -> claim_due skipped
        assert [r for r in list_deliveries(webhook_id=wh_live["id"], limit=20) if r["id"] == d_bp][0]["status"] == "pending"
        f1.set_result(None)
        f2.set_result(None)
        w_bp._wh_executor.shutdown(wait=True)

        # Clean restart (TestClient pattern) + verify stop() joins _thread BEFORE shutting down _wh_executor
        w2.start()
        assert w2._wh_executor is not None
        stop_order: list[str] = []
        orig_join = w2._thread.join  # type: ignore[union-attr]
        orig_shutdown = w2._wh_executor.shutdown

        def tracked_join(timeout=None):
            stop_order.append("join")
            return orig_join(timeout=timeout)

        def tracked_shutdown(wait=True, *, cancel_futures=False):
            stop_order.append(f"shutdown:{wait}:{cancel_futures}")
            return orig_shutdown(wait=wait, cancel_futures=cancel_futures)

        with monkeypatch.context() as mp:
            mp.setattr(w2._thread, "join", tracked_join)
            mp.setattr(w2._wh_executor, "shutdown", tracked_shutdown)
            w2.stop()
        assert stop_order == ["join", "shutdown:False:True"]
        assert w2._wh_executor is None
    finally:
        srv.shutdown()
        srv.server_close()


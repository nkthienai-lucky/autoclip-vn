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
    SSRFError,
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
        "http://example.com:0/hook",
        "http://127.0.0.1:0/hook",
        "http://example.com:99999/hook",
        "http://127.0.0.1:99999/hook",
        "http://example.com:99999999999/hook",
        "http://127.0.0.1:99999999999/hook",
    ]
    for bad in bad_urls:
        with pytest.raises(SSRFError, match=r".+"):
            validate_webhook_url(bad)

    # Custom max_length=2000 allows signed CDN URLs (> 500 and <= 2000 chars)
    long_ok_url = "https://example.com/media.mp4?token=" + ("a" * 600)
    assert len(long_ok_url) > 500
    with pytest.raises(SSRFError):
        validate_webhook_url(long_ok_url)
    assert validate_webhook_url(long_ok_url, max_length=2000) == long_ok_url
    with pytest.raises(SSRFError):
        validate_webhook_url("https://example.com/" + ("a" * 2000), max_length=2000)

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


# ---------- Task 4: FastAPI Endpoints, guard() Hardening & Inbound /api/webhooks/trigger ----------


@pytest.fixture()
def api_env(wh_env: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from autoclip_vn.studio import app as appmod

    appmod._fails.clear()
    for env_var in (
        "AUTOCLIP_TOKEN",
        "AUTOCLIP_INBOUND_SECRET",
        "AUTOCLIP_BIND",
        "AUTOCLIP_ALLOW_HOSTS",
        "AUTOCLIP_WEBHOOK_BLOCK_PRIVATE",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(appmod.worker, "start", lambda: None)
    monkeypatch.setattr(appmod.worker, "stop", lambda: None)
    client = TestClient(appmod.app)
    yield client, wh_env, appmod
    appmod._fails.clear()


def _signed_headers(secret: str, body: bytes, ts: int | None = None) -> dict[str, str]:
    t = int(time.time()) if ts is None else int(ts)
    return {
        "Content-Type": "application/json",
        "X-AutoClip-Timestamp": str(t),
        "X-AutoClip-Signature": sign_payload(secret, t, body),
    }


def test_guard_host_hardening_and_allow_hosts(api_env, monkeypatch: pytest.MonkeyPatch):
    client, _data, _appmod = api_env

    # Malformed & userinfo/@ smuggling Host headers must fail cleanly (400/403), never 500
    assert client.get("/api/jobs", headers={"Host": "localhost@evil.com"}).status_code in (400, 403)
    assert client.get("/api/jobs", headers={"Host": "evil.com@localhost:8765"}).status_code in (400, 403)
    for bad_host in ("[::1", "localhost:99999", "localhost:abc", "bad host", "localhost/evil", "bad\x00host"):
        r_bad = client.get("/api/jobs", headers={"Host": bad_host})
        assert r_bad.status_code in (400, 403), bad_host

    # Loopback bind keeps localhost / 127.0.0.1 / [::1] working and blocks foreign Host
    monkeypatch.setenv("AUTOCLIP_BIND", "127.0.0.1")
    assert client.get("/api/jobs", headers={"Host": "localhost:8765"}).status_code == 200
    assert client.get("/api/jobs", headers={"Host": "[::1]:8765"}).status_code == 200
    assert client.get("/api/jobs", headers={"Host": "evil.com"}).status_code == 403

    # AUTOCLIP_ALLOW_HOSTS enforced even when AUTOCLIP_BIND=0.0.0.0; strips * and :port
    monkeypatch.setenv("AUTOCLIP_BIND", "0.0.0.0")
    monkeypatch.setenv("AUTOCLIP_ALLOW_HOSTS", "host.docker.internal:8765, n8n, *")
    assert client.get("/api/jobs", headers={"Host": "host.docker.internal:8765"}).status_code == 200
    assert client.get("/api/jobs", headers={"Host": "n8n:8765"}).status_code == 200
    assert client.get("/api/jobs", headers={"Host": "evil.com"}).status_code == 403
    assert client.get("/api/jobs", headers={"Host": "localhost:8765"}).status_code == 403

    # Wildcard-only AUTOCLIP_ALLOW_HOSTS="*" must fail-closed, never allow everything
    monkeypatch.setenv("AUTOCLIP_ALLOW_HOSTS", "*")
    assert client.get("/api/jobs", headers={"Host": "evil.com"}).status_code == 403

    # Case-insensitive Origin vs Host check on mutating methods
    monkeypatch.setenv("AUTOCLIP_ALLOW_HOSTS", "host.docker.internal,n8n")
    r_ok_origin = client.post(
        "/api/jobs",
        headers={"Host": "Host.Docker.Internal:8765", "Origin": "http://host.docker.internal:8765"},
        json={"kind": "chorus", "sources": ["ytsearch1:origin ok"]},
    )
    assert r_ok_origin.status_code == 200
    assert (
        client.post(
            "/api/jobs",
            headers={"Host": "host.docker.internal:8765", "Origin": "http://evil.com"},
            json={"kind": "chorus", "sources": ["ytsearch1:bad origin"]},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/jobs",
            headers={"Host": "host.docker.internal:8765", "Origin": "null"},
            json={"kind": "chorus", "sources": ["ytsearch1:null origin"]},
        ).status_code
        == 403
    )


def test_outbound_webhook_api_lifecycle(api_env, monkeypatch: pytest.MonkeyPatch):
    import inspect
    from autoclip_vn.webhooks import dispatcher

    client, _data, appmod = api_env

    # Ensure test route is sync def (threadpool) so sync HTTP never stalls asyncio event loop
    test_route = next(
        r for r in appmod.app.routes if getattr(r, "path", "") == "/api/webhooks/{wid}/test"
    )
    assert not inspect.iscoroutinefunction(test_route.endpoint)

    # Create returns plaintext secret once + Cache-Control: no-store
    r_create = client.post(
        "/api/webhooks",
        json={
            "name": "n8n-events",
            "url": "http://127.0.0.1:5678/webhook/autoclip-events",
            "events": ["job.done", "webhook.test"],
            "enabled": True,
        },
    )
    assert r_create.status_code == 200
    assert r_create.headers.get("cache-control") == "no-store"
    created = r_create.json()
    wid = created["id"]
    orig_secret = created["secret"]
    assert re.fullmatch(r"[0-9a-f]{64}", orig_secret)
    assert created["has_secret"] is True

    # SSRF / out-of-range port / bad event / short secret rejected with 422 (never 500 OverflowError)
    for bad_ssrf_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://example.com:0/hook",
        "http://127.0.0.1:0/hook",
        "http://example.com:99999/hook",
        "http://127.0.0.1:99999/hook",
        "http://example.com:99999999999/hook",
        "http://127.0.0.1:99999999999/hook",
    ):
        assert (
            client.post(
                "/api/webhooks",
                json={"name": "ssrf", "url": bad_ssrf_url, "events": ["job.done"]},
            ).status_code
            == 422
        ), bad_ssrf_url
    assert (
        client.post(
            "/api/webhooks",
            json={"name": "bad-ev", "url": "http://127.0.0.1:5678/hook", "events": ["bad.event"]},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/webhooks",
            json={"name": "short-sec", "url": "http://127.0.0.1:5678/hook", "events": ["job.done"], "secret": "short"},
        ).status_code
        == 422
    )

    # GET masks secret as "***"
    r_list = client.get("/api/webhooks")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert len(listed) == 1
    assert listed[0]["secret"] == "***"
    assert listed[0]["has_secret"] is True

    # PATCH ignoring "***" secret preserves existing secret without 422
    r_patch_mask = client.patch(f"/api/webhooks/{wid}", json={"name": "n8n-renamed", "secret": "***"})
    assert r_patch_mask.status_code == 200
    assert r_patch_mask.json()["name"] == "n8n-renamed"
    assert r_patch_mask.json()["secret"] == "***"
    assert get_webhook(wid, include_secret=True)["secret"] == orig_secret  # type: ignore[index]

    # PATCH rotate_secret returns fresh secret once + Cache-Control: no-store
    r_rot = client.patch(f"/api/webhooks/{wid}", json={"rotate_secret": True})
    assert r_rot.status_code == 200
    assert r_rot.headers.get("cache-control") == "no-store"
    rotated_secret = r_rot.json()["secret"]
    assert re.fullmatch(r"[0-9a-f]{64}", rotated_secret)
    assert rotated_secret != orig_secret
    assert client.get("/api/webhooks").json()[0]["secret"] == "***"
    assert client.patch("/api/webhooks/999999", json={"name": "missing"}).status_code == 404

    # POST /api/webhooks/{wid}/test uses synchronous transport and records webhook.test delivery
    seen_reqs: list[httpx.Request] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        seen_reqs.append(request)
        return httpx.Response(200, text="accepted")

    monkeypatch.setattr(dispatcher, "_build_pinned_transport", lambda: httpx.MockTransport(mock_handler))
    r_test = client.post(f"/api/webhooks/{wid}/test")
    assert r_test.status_code == 200
    test_deliv = r_test.json()
    assert test_deliv["event"] == "webhook.test"
    assert test_deliv["status"] == "delivered"
    assert test_deliv["http_status"] == 200
    assert test_deliv["max_attempts"] == 1
    assert len(seen_reqs) == 1
    req_ts = seen_reqs[0].headers["x-autoclip-timestamp"]
    req_sig = seen_reqs[0].headers["x-autoclip-signature"]
    assert req_sig == sign_payload(rotated_secret, int(req_ts), seen_reqs[0].content)
    assert client.post("/api/webhooks/999999/test").status_code == 404

    # Deliveries list & retry semantics
    r_delivs = client.get(f"/api/webhooks/deliveries?webhook_id={wid}&limit=20")
    assert r_delivs.status_code == 200
    assert len(r_delivs.json()) == 1
    # Retrying 'delivered' returns 409
    assert client.post(f"/api/webhooks/deliveries/{test_deliv['id']}/retry").status_code == 409
    assert client.post("/api/webhooks/deliveries/999999/retry").status_code == 404

    # Enqueue failed & dead deliveries; disabled parent -> 409, enabled parent -> pending
    did_fail = enqueue_event("job.done", {"job_id": 10})[0]
    mark_delivery_result(did_fail, status="failed", attempts=1, next_attempt_at=time.time() + 30, error="503")
    did_dead = enqueue_event("job.done", {"job_id": 11})[0]
    mark_delivery_result(did_dead, status="dead", attempts=3, error="404")

    assert client.patch(f"/api/webhooks/{wid}", json={"enabled": False}).status_code == 200
    assert client.post(f"/api/webhooks/deliveries/{did_fail}/retry").status_code == 409

    assert client.patch(f"/api/webhooks/{wid}", json={"enabled": True}).status_code == 200
    r_retry_fail = client.post(f"/api/webhooks/deliveries/{did_fail}/retry")
    assert r_retry_fail.status_code == 200
    assert r_retry_fail.json()["status"] == "pending"
    assert r_retry_fail.json()["attempts"] == 0

    r_retry_dead = client.post(f"/api/webhooks/deliveries/{did_dead}/retry")
    assert r_retry_dead.status_code == 200
    assert r_retry_dead.json()["status"] == "pending"

    # Delete cascades deliveries
    assert client.delete(f"/api/webhooks/{wid}").status_code == 200
    assert client.delete(f"/api/webhooks/{wid}").status_code == 404
    assert client.get(f"/api/webhooks/deliveries?webhook_id={wid}").json() == []


def test_inbound_trigger_4state_auth_rate_limit_and_stream_cap(api_env):
    import asyncio

    client, _data, appmod = api_env
    url = "/api/webhooks/trigger"
    body_no_idem = json.dumps({"action": "create_job", "payload": {"kind": "chorus", "sources": ["ytsearch1:s4"]}}).encode()
    body_with_idem = json.dumps({
        "action": "create_job",
        "idempotency_key": "auth-test-key-1",
        "payload": {"kind": "chorus", "sources": ["ytsearch1:s3"]},
    }).encode()
    sec = "inbound-secret-0123456789"
    tok = "studio-admin-token-xyz"

    # State 4: access_token == "", inbound_secret == "" -> open on localhost, EXCEPT sending signature fails 401
    r_open = client.post(url, content=body_no_idem, headers={"Content-Type": "application/json"})
    assert r_open.status_code == 200
    r_sig_unset = client.post(url, content=body_with_idem, headers=_signed_headers(sec, body_with_idem))
    assert r_sig_unset.status_code == 401

    # State 3: access_token == "", inbound_secret != "" -> Path B HMAC mandatory even on localhost
    appmod._fails.clear()
    settings.save({"webhook": {"inbound_secret": sec}})
    assert client.post(url, content=body_with_idem, headers={"Content-Type": "application/json"}).status_code == 401
    assert client.post(url, content=body_with_idem, headers=_signed_headers("wrong-secret-01234567", body_with_idem)).status_code == 401

    hdrs_s3 = _signed_headers(sec, body_with_idem, ts=int(time.time()))
    assert client.post(url, content=body_with_idem, headers=hdrs_s3).status_code == 200
    # Replaying exact same (ts, sig) rejected by 600s replay cache -> 401
    assert client.post(url, content=body_with_idem, headers=hdrs_s3).status_code == 401

    # State 2: access_token != "", inbound_secret == "" -> Path A only (HMAC headers rejected 401)
    appmod._fails.clear()
    settings.save({"access_token": tok, "_clear": ["webhook.inbound_secret"]})
    assert client.post(url, content=body_no_idem, headers={"Content-Type": "application/json"}).status_code == 401
    assert client.post(url, content=body_with_idem, headers=_signed_headers(sec, body_with_idem)).status_code == 401
    assert (
        client.post(
            url,
            content=body_no_idem,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {tok}",
                "X-AutoClip-Signature": "sha256=" + ("0" * 64),
            },
        ).status_code
        == 401
    )
    assert (
        client.post(
            url,
            content=body_no_idem,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
        ).status_code
        == 200
    )

    # State 1: access_token != "", inbound_secret != "" -> Path A OR Path B; cookie cannot mask invalid HMAC
    appmod._fails.clear()
    settings.save({"webhook": {"inbound_secret": sec}})
    # Path A with explicit idempotency_key also enforces idempotency state machine
    body_path_a_idem = json.dumps({
        "action": "create_job",
        "idempotency_key": "path-a-idem-1",
        "payload": {"kind": "chorus", "sources": ["ytsearch1:pathA"]},
    }).encode()
    r_pa1 = client.post(
        url,
        content=body_path_a_idem,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
    )
    assert r_pa1.status_code == 200
    r_pa2 = client.post(
        url,
        content=body_path_a_idem,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
    )
    assert r_pa2.status_code == 200
    assert r_pa2.headers.get("x-idempotent-replay") == "true"
    assert r_pa2.json() == r_pa1.json()
    body_s1 = json.dumps({
        "action": "create_job",
        "idempotency_key": "auth-s1-key",
        "payload": {"kind": "chorus", "sources": ["ytsearch1:s1"]},
    }).encode()
    assert client.post(url, content=body_s1, headers=_signed_headers(sec, body_s1, ts=int(time.time()) + 1)).status_code == 200
    assert client.post(url, content=body_s1, headers={"Content-Type": "application/json"}).status_code == 401
    # Even after /api/login sets session cookie, bad HMAC header must still return 401
    assert client.post("/api/login", json={"token": tok}).status_code == 200
    assert client.post(url, content=body_s1, headers=_signed_headers("wrong-secret-01234567", body_s1)).status_code == 401

    # Corrupt settings.json -> fail-closed (503/401) even with valid Bearer or HMAC
    orig_settings_text = settings.SETTINGS_FILE.read_text(encoding="utf-8")
    bak_path = settings.SETTINGS_FILE.with_suffix(".bak")
    orig_bak_text = bak_path.read_text(encoding="utf-8") if bak_path.exists() else None
    try:
        settings.SETTINGS_FILE.write_text("{corrupt-json", encoding="utf-8")
        if bak_path.exists():
            bak_path.write_text("{corrupt-bak", encoding="utf-8")
        r_corrupt = client.post(
            url,
            content=body_no_idem,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
        )
        assert r_corrupt.status_code == 503
    finally:
        settings.SETTINGS_FILE.write_text(orig_settings_text, encoding="utf-8")
        if orig_bak_text is not None:
            bak_path.write_text(orig_bak_text, encoding="utf-8")
        settings.load()

    # Exact 262144-byte boundary succeeds; 262145 bytes and chunked > 256 KiB return 413 early
    appmod._fails.clear()
    valid_prefix = b'{"action":"create_job","payload":{"kind":"chorus","sources":["ytsearch1:exact"]}}'
    exact_256k = valid_prefix + (b" " * (262144 - len(valid_prefix)))
    assert len(exact_256k) == 262144
    assert (
        client.post(
            url,
            content=exact_256k,
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        ).status_code
        == 200
    )
    over_1 = exact_256k + b" "
    assert (
        client.post(
            url,
            content=over_1,
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        ).status_code
        == 413
    )

    async def run_stream_cap():
        pulled_chunks = 0

        async def huge_chunks():
            nonlocal pulled_chunks
            for _ in range(10):
                pulled_chunks += 1
                yield b"a" * 65536  # 64 KiB * 10 = 640 KiB total

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=appmod.app),
            base_url="http://testserver",
        ) as ac:
            resp = await ac.post(
                url,
                content=huge_chunks(),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            )
            return resp.status_code, pulled_chunks

    status_413, pulled = asyncio.run(run_stream_cap())
    assert status_413 == 413
    assert pulled <= 5  # aborted right after crossing 262144 bytes, never buffered all 10 chunks

    # IP brute-force rate limit: 5 wrong attempts -> 6th returns 429
    appmod._fails.clear()
    for _ in range(5):
        r_fail = client.post(url, content=body_s1, headers=_signed_headers("bad-secret-0123456789", body_s1))
        assert r_fail.status_code == 401
    r_429 = client.post(
        url,
        content=body_no_idem,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
    )
    assert r_429.status_code == 429


def test_inbound_trigger_idempotency_and_5_actions(api_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from autoclip_vn import config
    from autoclip_vn.publish import service as pub_service, store as pub_store
    from autoclip_vn.studio import app as appmod_ref
    from tests.discover_stubs import FakeSearcher, make_video

    client, data_dir, appmod = api_env
    sec = "inbound-secret-0123456789"
    tok = "studio-admin-token-xyz"
    settings.save({"access_token": tok, "webhook": {"inbound_secret": sec}})

    fake = FakeSearcher(
        {
            "nhac chill": [
                make_video("v1", title="Tình ca chiều mưa", view_count=600_000, like_count=30_000),
                make_video("v2", title="Gió thoảng đêm khuya", view_count=200_000, like_count=10_000),
            ],
            "nhac chill live": [
                make_video("v3", title="Ánh sao trên cao", view_count=900_000, like_count=45_000),
            ],
        }
    )
    monkeypatch.setattr(config, "llm_config", lambda: config.LLMConfig("", "", ""))
    monkeypatch.setattr(appmod_ref, "_searcher", lambda: fake)

    base_ts = int(time.time())
    step = 0

    def post_hmac(payload_obj: dict):
        nonlocal step
        step += 1
        raw = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
        return client.post("/api/webhooks/trigger", content=raw, headers=_signed_headers(sec, raw, ts=base_ts + step))

    # 1. discover: missing idempotency_key over HMAC -> 422
    r_no_idem_disc = post_hmac({"action": "discover", "payload": {"topic": "nhac chill"}})
    assert r_no_idem_disc.status_code == 422

    disc_req = {"action": "discover", "idempotency_key": "disc-idem-1", "payload": {"topic": "nhac chill"}}
    r_disc1 = post_hmac(disc_req)
    assert r_disc1.status_code == 200
    d_body = r_disc1.json()
    did = d_body["id"]
    cids = [c["id"] for c in d_body["candidates"]]
    assert len(cids) == 3

    # Replay same idempotency_key + identical {action, payload} (with fresh ts/sig) -> X-Idempotent-Replay: true
    r_disc_replay = post_hmac(disc_req)
    assert r_disc_replay.status_code == 200
    assert r_disc_replay.headers.get("x-idempotent-replay") == "true"
    assert r_disc_replay.json()["id"] == did

    # Changed payload with same idempotency_key -> 409 Conflict
    r_disc_conflict = post_hmac({
        "action": "discover",
        "idempotency_key": "disc-idem-1",
        "payload": {"topic": "different topic"},
    })
    assert r_disc_conflict.status_code == 409

    # Concurrent in_progress -> 409 + Retry-After: 5
    inflight_payload = {"kind": "chorus", "sources": ["ytsearch1:inflight"]}
    inflight_canon = json.dumps({"action": "create_job", "payload": inflight_payload}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    inflight_hash = hashlib.sha256(inflight_canon.encode("utf-8")).hexdigest()
    assert idem_begin("inflight-key-1", "create_job", inflight_hash) == ("new", 0, "")
    r_inflight = post_hmac({"action": "create_job", "idempotency_key": "inflight-key-1", "payload": inflight_payload})
    assert r_inflight.status_code == 409
    assert r_inflight.headers.get("retry-after") == "5"

    # 2. create_job: rejects arbitrary host disk paths; allows ytsearch1 & DATA/uploads; errors do not cache
    outside_mp4 = tmp_path / "outside.mp4"
    outside_mp4.write_bytes(b"fake-mp4")
    r_passwd = post_hmac({
        "action": "create_job",
        "idempotency_key": "cj-err-passwd",
        "payload": {"kind": "chorus", "sources": ["/etc/passwd"]},
    })
    assert r_passwd.status_code == 422
    assert idem_begin("cj-err-passwd", "create_job", "check-free") == ("new", 0, "")  # error was aborted
    idem_abort("cj-err-passwd")

    assert post_hmac({
        "action": "create_job",
        "idempotency_key": "cj-err-outside",
        "payload": {"kind": "chorus", "sources": [str(outside_mp4)]},
    }).status_code == 422

    assert post_hmac({
        "action": "create_job",
        "idempotency_key": "cj-err-ssrf",
        "payload": {"kind": "chorus", "sources": ["http://169.254.169.254/latest/meta-data"]},
    }).status_code == 422

    assert post_hmac({
        "action": "create_job",
        "idempotency_key": "cj-err-srcb",
        "payload": {"kind": "compare", "sources": ["ytsearch1:a"], "options": {"source_b": str(outside_mp4)}},
    }).status_code == 422

    uploads_dir = data_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    up_mp4 = uploads_dir / "sample.mp4"
    up_mp4.write_bytes(b"fake-mp4")

    r_cj_ok = post_hmac({
        "action": "create_job",
        "idempotency_key": "cj-ok-1",
        "payload": {"kind": "chorus", "sources": ["ytsearch1:nhac chill", str(up_mp4)]},
    })
    assert r_cj_ok.status_code == 200
    assert len(r_cj_ok.json()["ids"]) == 2

    # Signed CDN HTTPS URL > 500 and <= 2000 chars accepted by _check_remote_source & create_job
    long_cdn_url = "https://cdn.example.com/assets/video.mp4?sig=" + ("a" * 650)
    assert 500 < len(long_cdn_url) <= 2000
    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", int(port)))],
        )
        assert appmod_ref._check_remote_source(long_cdn_url) == long_cdn_url
        r_cj_long = post_hmac({
            "action": "create_job",
            "idempotency_key": "cj-ok-long-url",
            "payload": {"kind": "chorus", "sources": [long_cdn_url]},
        })
        assert r_cj_long.status_code == 200
        assert len(r_cj_long.json()["ids"]) == 1
    assert post_hmac({
        "action": "create_job",
        "idempotency_key": "cj-err-too-long-url",
        "payload": {"kind": "chorus", "sources": ["https://cdn.example.com/" + ("a" * 1990)]},
    }).status_code == 422

    # 3. approve_discover: enforces copyright_confirmed=True explicitly
    assert post_hmac({
        "action": "approve_discover",
        "idempotency_key": "app-no-flag",
        "payload": {"discovery_id": did, "candidate_ids": [cids[0]], "kind": "chorus"},
    }).status_code == 422
    assert post_hmac({
        "action": "approve_discover",
        "idempotency_key": "app-false",
        "payload": {"discovery_id": did, "candidate_ids": [cids[0]], "kind": "chorus", "copyright_confirmed": False},
    }).status_code == 422

    r_app = post_hmac({
        "action": "approve_discover",
        "idempotency_key": "app-ok",
        "payload": {"discovery_id": did, "candidate_ids": [cids[0]], "kind": "chorus", "copyright_confirmed": True},
    })
    assert r_app.status_code == 200
    assert len(r_app.json()["job_ids"]) == 1

    # 4. publish_post: enforces copyright_ack & rejects double-claim (409)
    out_dir = tmp_path / "proj_pub"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "video.mp4").write_bytes(b"video")
    jid_done = db.create("chorus", "ytsearch1:done", {}, out_dir=str(out_dir), title="DoneClip")
    db.update(jid_done, status="done")

    p_unapproved = pub_service.create_post(jid_done, platform="export", title="Unapproved")
    assert post_hmac({
        "action": "publish_post",
        "idempotency_key": "pub-unapproved",
        "payload": {"post_id": p_unapproved["id"]},
    }).status_code == 422

    pub_service.approve_post(p_unapproved["id"], copyright_ack=True)
    r_pub_ok = post_hmac({
        "action": "publish_post",
        "idempotency_key": "pub-ok-1",
        "payload": {"post_id": p_unapproved["id"]},
    })
    assert r_pub_ok.status_code == 200
    assert r_pub_ok.json()["status"] == "published"

    # Double claim (new idempotency_key on already-published post) -> 409 (both trigger & REST endpoint)
    assert post_hmac({
        "action": "publish_post",
        "idempotency_key": "pub-dup-409",
        "payload": {"post_id": p_unapproved["id"]},
    }).status_code == 409
    assert (
        client.post(
            f"/api/posts/{p_unapproved['id']}/publish",
            headers={"Authorization": f"Bearer {tok}"},
        ).status_code
        == 409
    )

    # 404 & 502 error mapping parity between REST /api/posts/{pid}/publish and trigger publish_post
    assert post_hmac({
        "action": "publish_post",
        "idempotency_key": "pub-missing-404",
        "payload": {"post_id": 999999},
    }).status_code == 404
    assert (
        client.post(
            "/api/posts/999999/publish",
            headers={"Authorization": f"Bearer {tok}"},
        ).status_code
        == 404
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            appmod_ref,
            "publish_post",
            lambda _pid: (_ for _ in ()).throw(pub_service.PublishError("upstream 502")),
        )
        assert post_hmac({
            "action": "publish_post",
            "idempotency_key": "pub-err-502",
            "payload": {"post_id": p_unapproved["id"]},
        }).status_code == 502
        assert (
            client.post(
                f"/api/posts/{p_unapproved['id']}/publish",
                headers={"Authorization": f"Bearer {tok}"},
            ).status_code
            == 502
        )

    # 5. publish_due_posts: atomic claim, skips raced post without double upload, redacts errors
    now = time.time()
    p_due1 = pub_service.create_post(jid_done, platform="export", title="Due 1", scheduled_at=now - 120)
    pub_service.approve_post(p_due1["id"], copyright_ack=True)

    p_due_raced = pub_service.create_post(jid_done, platform="youtube", title="Due Raced", scheduled_at=now - 60)
    pub_service.approve_post(p_due_raced["id"], copyright_ack=True)

    p_due_fail = pub_service.create_post(jid_done, platform="youtube", title="Due Fail", scheduled_at=now - 30)
    pub_service.approve_post(p_due_fail["id"], copyright_ack=True)

    p_future = pub_service.create_post(jid_done, platform="export", title="Future", scheduled_at=now + 3600)
    pub_service.approve_post(p_future["id"], copyright_ack=True)

    p_unack = pub_service.create_post(jid_done, platform="export", title="Unack Due", scheduled_at=now - 10)

    pub_secrets.save_secret("youtube", {"client_id": "cid", "client_secret": "csec", "refresh_token": "yt-secret-due-xyz"})

    orig_build_pack = pub_service.build_export_pack
    yt_called_for: list[int] = []

    def build_and_race(pid: int) -> Path:
        if pid == p_due1["id"]:
            # Simulate concurrent caller claiming p_due_raced right before loop reaches it
            assert pub_store.claim_for_publish(p_due_raced["id"]) is not None
        return orig_build_pack(pid)

    def fake_yt_publish(self, post, video_path, creds):
        yt_called_for.append(post.id)
        raise RuntimeError("upload failed with yt-secret-due-xyz")

    monkeypatch.setattr(pub_service, "build_export_pack", build_and_race)
    monkeypatch.setattr("autoclip_vn.publish.connectors.YouTubeShortsConnector.publish", fake_yt_publish)

    r_due = post_hmac({
        "action": "publish_due_posts",
        "idempotency_key": "due-run-1",
        "payload": {"limit": 10},
    })
    assert r_due.status_code == 200
    due_res = r_due.json()
    assert due_res["ok"] is True
    assert due_res["checked"] == 3
    assert due_res["published_ids"] == [p_due1["id"]]
    assert due_res["skipped_ids"] == [p_due_raced["id"]]
    assert len(due_res["failed"]) == 1
    assert due_res["failed"][0]["post_id"] == p_due_fail["id"]
    assert "yt-secret-due-xyz" not in due_res["failed"][0]["error"]
    # p_due_raced was NEVER uploaded by publish_due_posts because claim_for_publish blocked it
    assert p_due_raced["id"] not in yt_called_for
    assert pub_store.get_post(p_future["id"])["status"] == "scheduled"  # type: ignore[index]
    assert pub_store.get_post(p_unack["id"])["status"] == "draft"  # type: ignore[index]


def test_get_posts_due_query(api_env, tmp_path: Path):
    from autoclip_vn.publish import service as pub_service, store as pub_store

    client, _data, _appmod = api_env

    assert client.get("/api/posts?status=draft&due=1").status_code == 422
    assert client.get("/api/posts?status=approved&due=1").status_code == 422

    out_dir = tmp_path / "proj_posts_due"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "video.mp4").write_bytes(b"video")
    jid = db.create("chorus", "ytsearch1:dueq", {}, out_dir=str(out_dir))
    db.update(jid, status="done")

    now = time.time()
    p_late_due = pub_service.create_post(jid, platform="export", title="Late Due", scheduled_at=now - 10)
    pub_service.approve_post(p_late_due["id"], copyright_ack=True)

    p_early_due = pub_service.create_post(jid, platform="export", title="Early Due", scheduled_at=now - 120)
    pub_service.approve_post(p_early_due["id"], copyright_ack=True)

    p_future = pub_service.create_post(jid, platform="export", title="Future", scheduled_at=now + 600)
    pub_service.approve_post(p_future["id"], copyright_ack=True)

    p_no_sched = pub_service.create_post(jid, platform="export", title="No Sched")
    pub_service.approve_post(p_no_sched["id"], copyright_ack=True)

    p_unapproved_due = pub_service.create_post(jid, platform="export", title="Unapproved Due", scheduled_at=now - 60)
    # Bypass approve_post to simulate malformed scheduled row without copyright_ack
    pub_store.update_post(p_unapproved_due["id"], status="scheduled", copyright_ack=0, approved_at=None)

    r_due = client.get("/api/posts?status=scheduled&due=1")
    assert r_due.status_code == 200
    assert [p["id"] for p in r_due.json()] == [p_early_due["id"], p_late_due["id"]]

    r_due_all = client.get("/api/posts?due=1")
    assert r_due_all.status_code == 200
    assert [p["id"] for p in r_due_all.json()] == [p_early_due["id"], p_late_due["id"]]


def test_docker_compose_dockerfile_and_tunnel_script_constraints(tmp_path: Path):
    import os
    import stat
    import subprocess

    root = Path(__file__).resolve().parents[1]

    # 1. Dockerfile must copy notebooks/ alongside assets/ for /api/notebooks/{name}
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY assets ./assets" in dockerfile
    assert "COPY notebooks ./notebooks" in dockerfile

    # 2. docker-compose.n8n.yml constraints (PyYAML-free line/section checks)
    compose_path = root / "docker-compose.n8n.yml"
    assert compose_path.is_file()
    compose = compose_path.read_text(encoding="utf-8")

    m_n8n = re.search(r"(?ms)^  n8n:\n(.*?)(?=^  \S|\Z)", compose)
    m_auto = re.search(r"(?ms)^  autoclip:\n(.*?)(?=^\S|\Z)", compose)
    assert m_n8n is not None, "Missing n8n service in docker-compose.n8n.yml"
    assert m_auto is not None, "Missing autoclip service in docker-compose.n8n.yml"

    n8n_block = m_n8n.group(1)
    auto_block = m_auto.group(1)

    assert "docker.n8n.io/n8nio/n8n:latest" in n8n_block
    assert "host.docker.internal:host-gateway" in n8n_block
    assert "127.0.0.1:5678:5678" in n8n_block
    assert "n8n_data" in n8n_block
    assert "NODE_FUNCTION_ALLOW_BUILTIN=crypto" in n8n_block
    assert "N8N_BLOCK_ENV_ACCESS_IN_NODE=false" in n8n_block
    assert "N8N_SECURE_COOKIE=false" in n8n_block
    assert "AUTOCLIP_BASE_URL" in n8n_block
    assert "AUTOCLIP_INBOUND_SECRET" in n8n_block
    assert "AUTOCLIP_WEBHOOK_SECRET" in n8n_block
    assert "TELEGRAM_ALLOWED_CHAT_IDS" in n8n_block
    assert "AUTOCLIP_TOKEN" not in n8n_block

    assert re.search(r'profiles:\s*\[\s*["\']?full["\']?\s*\]', auto_block)
    assert "127.0.0.1:8765:8765" in auto_block
    assert "AUTOCLIP_TOKEN=${AUTOCLIP_TOKEN:?required}" in auto_block
    assert "AUTOCLIP_INBOUND_SECRET" in auto_block
    assert "AUTOCLIP_ALLOW_HOSTS=autoclip,localhost,127.0.0.1" in auto_block

    # 3. .env.n8n.example documents required variables
    env_ex = (root / ".env.n8n.example").read_text(encoding="utf-8")
    for key in (
        "AUTOCLIP_TOKEN=",
        "AUTOCLIP_INBOUND_SECRET=",
        "AUTOCLIP_WEBHOOK_SECRET=",
        "AUTOCLIP_BASE_URL=",
        "TELEGRAM_ALLOWED_CHAT_IDS=",
    ):
        assert key in env_ex

    # 4. scripts/tunnel.sh executable & fail-closed safety gate for autoclip
    tunnel = root / "scripts" / "tunnel.sh"
    assert tunnel.is_file()
    assert os.access(tunnel, os.X_OK)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    cf_log = tmp_path / "cf_args.txt"
    fake_cf = fake_bin / "cloudflared"
    fake_cf.write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> {str(cf_log)!r}\n", encoding="utf-8")
    fake_cf.chmod(fake_cf.stat().st_mode | stat.S_IXUSR)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    base_env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "AUTOCLIP_DATA": str(data_dir),
    }

    # Empty data_dir & no env vars -> fail-closed
    r_empty = subprocess.run([str(tunnel), "autoclip"], env=base_env, capture_output=True, text=True)
    assert r_empty.returncode != 0
    assert not cf_log.exists()

    # Token only, missing inbound_secret -> fail-closed
    r_tok_only = subprocess.run(
        [str(tunnel), "autoclip"],
        env={**base_env, "AUTOCLIP_TOKEN": "tok-123456"},
        capture_output=True,
        text=True,
    )
    assert r_tok_only.returncode != 0
    assert not cf_log.exists()

    # Short inbound_secret (< 16 chars) -> fail-closed
    r_short_sec = subprocess.run(
        [str(tunnel), "autoclip"],
        env={**base_env, "AUTOCLIP_TOKEN": "tok-123456", "AUTOCLIP_INBOUND_SECRET": "too-short"},
        capture_output=True,
        text=True,
    )
    assert r_short_sec.returncode != 0
    assert not cf_log.exists()

    # Corrupt settings.json -> fail-closed
    (data_dir / "settings.json").write_text("{corrupt", encoding="utf-8")
    r_corrupt = subprocess.run([str(tunnel), "autoclip"], env=base_env, capture_output=True, text=True)
    assert r_corrupt.returncode != 0
    assert not cf_log.exists()

    # Valid settings.json (access_token + inbound_secret >= 16) -> launches cloudflared on 8765
    (data_dir / "settings.json").write_text(
        json.dumps({"access_token": "tok-settings", "webhook": {"inbound_secret": "sec-0123456789abcdef"}}),
        encoding="utf-8",
    )
    r_ok_auto = subprocess.run([str(tunnel), "autoclip"], env=base_env, capture_output=True, text=True)
    assert r_ok_auto.returncode == 0, r_ok_auto.stderr
    assert "tunnel --url http://127.0.0.1:8765" in cf_log.read_text(encoding="utf-8")
    assert "AUTOCLIP_ALLOW_HOSTS=" in r_ok_auto.stderr
    assert "trycloudflare.com" in r_ok_auto.stderr
    assert "403" in r_ok_auto.stderr

    make_readme = (root / "integrations" / "make" / "README.md").read_text(encoding="utf-8")
    assert "AUTOCLIP_ALLOW_HOSTS=" in make_readme
    assert "403" in make_readme

    # n8n target -> launches cloudflared on 5678
    r_ok_n8n = subprocess.run([str(tunnel), "n8n"], env=base_env, capture_output=True, text=True)
    assert r_ok_n8n.returncode == 0, r_ok_n8n.stderr
    assert "tunnel --url http://127.0.0.1:5678" in cf_log.read_text(encoding="utf-8")


# ---------- Task 7: n8n Workflows & Make.com Free Blueprints Schema + HMAC Parity ----------


def test_n8n_workflows_schema_and_security():
    root = Path(__file__).resolve().parents[1]
    n8n_dir = root / "integrations" / "n8n"
    expected_files = (
        "01-telegram-ai-agent-trigger.json",
        "02-job-completed-sheets-notify.json",
        "03-daily-discover-and-scheduled-publish.json",
    )
    assert (n8n_dir / "README.md").is_file()

    seen_wf_ids: set[str] = set()
    seen_webhook_ids: set[str] = set()
    seen_unid_tag_names: set[str] = set()
    workflows: dict[str, dict] = {}

    for fname in expected_files:
        fpath = n8n_dir / fname
        assert fpath.is_file(), f"Missing {fpath}"
        raw_text = fpath.read_text(encoding="utf-8")

        # Security: no $vars (paid feature), no AUTOCLIP_TOKEN, no hardcoded hex secrets
        assert "$vars" not in raw_text, f"$vars forbidden in {fname}"
        assert "AUTOCLIP_TOKEN" not in raw_text, f"AUTOCLIP_TOKEN forbidden in {fname}"
        assert not re.search(r"sha256=[0-9a-f]{64}", raw_text), f"Hardcoded signature in {fname}"

        wf = json.loads(raw_text)
        assert isinstance(wf, dict)
        assert isinstance(wf.get("id"), str) and wf["id"].strip()
        assert wf["id"] not in seen_wf_ids
        seen_wf_ids.add(wf["id"])
        assert isinstance(wf.get("name"), str) and wf["name"].strip()
        assert wf.get("active") is False
        assert wf.get("settings", {}).get("executionOrder") == "v1"
        assert isinstance(wf.get("connections"), dict)

        # Prevent SQLITE_CONSTRAINT: UNIQUE constraint failed: tag_entity.name on batch import
        for tag in wf.get("tags", []):
            if isinstance(tag, dict) and not tag.get("id"):
                tname = str(tag.get("name", ""))
                assert tname not in seen_unid_tag_names, f"Duplicate un-ID'd tag {tname!r} in {fname}"
                seen_unid_tag_names.add(tname)

        nodes = wf.get("nodes")
        assert isinstance(nodes, list) and nodes

        node_names: set[str] = set()
        for node in nodes:
            assert isinstance(node.get("id"), str) and node["id"].strip()
            assert isinstance(node.get("name"), str) and node["name"].strip()
            node_names.add(node["name"])
            assert isinstance(node.get("type"), str) and node["type"].strip()
            assert isinstance(node.get("typeVersion"), (int, float))
            assert isinstance(node.get("position"), list) and len(node["position"]) == 2
            assert isinstance(node.get("parameters"), dict)
            if node["type"] in (
                "n8n-nodes-base.telegram",
                "n8n-nodes-base.telegramTrigger",
                "n8n-nodes-base.googleSheets",
            ) and not node.get("credentials"):
                assert node.get("disabled") is True, (
                    f"Credential-dependent node {node['name']!r} in {fname} must be disabled by default"
                )
            if node["type"] == "n8n-nodes-base.webhook":
                wh_id = node.get("webhookId")
                assert isinstance(wh_id, str) and wh_id.strip(), f"Missing webhookId in {fname}"
                assert wh_id not in seen_webhook_ids, f"Duplicate webhookId {wh_id}"
                seen_webhook_ids.add(wh_id)

        # Every connection key references a valid node name
        for src_name, branches in wf["connections"].items():
            assert src_name in node_names
            for outputs in branches.values():
                for group in outputs:
                    for edge in group:
                        assert edge["node"] in node_names

        workflows[fname] = wf

    # Workflow 1: dual entry (disabled Telegram Trigger + active /webhook/autoclip-intake), HMAC + concept rules
    wf1 = workflows["01-telegram-ai-agent-trigger.json"]
    wf1_nodes = {n["name"]: n for n in wf1["nodes"]}
    tg_triggers = [n for n in wf1["nodes"] if n["type"] == "n8n-nodes-base.telegramTrigger"]
    assert len(tg_triggers) == 1
    assert tg_triggers[0].get("disabled") is True

    wh1_nodes = [n for n in wf1["nodes"] if n["type"] == "n8n-nodes-base.webhook"]
    assert len(wh1_nodes) == 1
    assert wh1_nodes[0].get("disabled") is not True
    assert wh1_nodes[0]["parameters"].get("path") == "autoclip-intake"
    assert wh1_nodes[0]["parameters"].get("httpMethod") == "POST"

    wf1_codes = [n for n in wf1["nodes"] if n["type"] == "n8n-nodes-base.code"]
    wf1_js = "\n".join(n["parameters"].get("jsCode", "") for n in wf1_codes)
    for token in (
        "$env.AUTOCLIP_INBOUND_SECRET",
        "$env.TELEGRAM_ALLOWED_CHAT_IDS",
        "idempotency_key",
        "X-AutoClip-Timestamp",
        "X-AutoClip-Signature",
        "sha256=",
        "notcao",
        "lyricvideo",
        "sources",
    ):
        assert token in wf1_js, f"Missing {token!r} in Workflow 1 Code nodes"

    wf1_http = [n for n in wf1["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"]
    assert any(
        "$env.AUTOCLIP_BASE_URL" in str(n["parameters"].get("url", ""))
        and "/api/webhooks/trigger" in str(n["parameters"].get("url", ""))
        for n in wf1_http
    )

    # Workflow 2: Webhook v2 rawBody + getBinaryDataBuffer + timingSafeEqual + Respond 200 BEFORE Sheets/Telegram
    wf2 = workflows["02-job-completed-sheets-notify.json"]
    wh2_nodes = [n for n in wf2["nodes"] if n["type"] == "n8n-nodes-base.webhook"]
    assert len(wh2_nodes) == 1
    wh2 = wh2_nodes[0]
    assert wh2["typeVersion"] >= 2
    assert wh2["parameters"].get("path") == "autoclip-events"
    assert wh2["parameters"].get("httpMethod") == "POST"
    assert wh2["parameters"].get("responseMode") == "responseNode"
    assert wh2["parameters"].get("options", {}).get("rawBody") is True

    wf2_codes = [n for n in wf2["nodes"] if n["type"] == "n8n-nodes-base.code"]
    wf2_js = "\n".join(n["parameters"].get("jsCode", "") for n in wf2_codes)
    for token in (
        "getBinaryDataBuffer(0, 'data')",
        "x-autoclip-timestamp",
        "x-autoclip-signature",
        "300",
        "/^sha256=[0-9a-f]{64}$/i",
        "Buffer.byteLength",
        "crypto.timingSafeEqual",
        "$env.AUTOCLIP_WEBHOOK_SECRET",
        "$env.AUTOCLIP_PUBLIC_URL",
        "$env.AUTOCLIP_BASE_URL",
    ):
        assert token in wf2_js, f"Missing {token!r} in Workflow 2 Code nodes"

    wf2_by_name = {n["name"]: n for n in wf2["nodes"]}
    respond_nodes = [n for n in wf2["nodes"] if n["type"] == "n8n-nodes-base.respondToWebhook"]
    assert len(respond_nodes) >= 2
    resp_200 = next(
        n for n in respond_nodes
        if str(n["parameters"].get("options", {}).get("responseCode", 200)) == "200"
        or "200" in n["name"]
    )
    resp_401 = next(
        n for n in respond_nodes
        if str(n["parameters"].get("options", {}).get("responseCode", "")) == "401"
    )
    assert resp_401["parameters"]["options"]["responseCode"] == 401

    # Graph check: Respond 200 must execute BEFORE Google Sheets and Telegram (and be reachable without them)
    conns2 = wf2["connections"]

    def downstream_of(start_name: str, blocked: set[str] | None = None) -> set[str]:
        visited: set[str] = set()
        stack = [start_name]
        while stack:
            cur = stack.pop()
            if cur in visited or (blocked and cur in blocked):
                continue
            visited.add(cur)
            for out_groups in conns2.get(cur, {}).values():
                for grp in out_groups:
                    for edge in grp:
                        stack.append(edge["node"])
        return visited

    slow_nodes = {
        n["name"]
        for n in wf2["nodes"]
        if n["type"] in ("n8n-nodes-base.googleSheets", "n8n-nodes-base.telegram")
    }
    assert len(slow_nodes) >= 2
    reach_without_slow = downstream_of(wh2["name"], blocked=slow_nodes)
    assert resp_200["name"] in reach_without_slow
    reach_after_200 = downstream_of(resp_200["name"])
    assert slow_nodes.issubset(reach_after_200)
    assert any("/files/" in str(n.get("parameters", {}).get("content", "")) for n in wf2["nodes"] if n["type"] == "n8n-nodes-base.stickyNote")

    sheets_node = next(n for n in wf2["nodes"] if n["type"] == "n8n-nodes-base.googleSheets")
    doc_val = str(sheets_node["parameters"]["documentId"]["value"])
    assert "$env.GOOGLE_SHEETS_URL" in doc_val and "$env.GOOGLE_SHEETS_ID" in doc_val
    assert "/spreadsheets\\/d\\/" in doc_val
    schema_ids = [col["id"] for col in sheets_node["parameters"]["columns"]["schema"]]
    assert schema_ids == [
        "delivery_id",
        "event",
        "timestamp",
        "job_id",
        "post_id",
        "kind",
        "title",
        "status",
        "video_url",
        "error",
    ]

    # Workflow 3: 5-min publish_due_posts + 08:00 discover crons, 120000 ms timeout
    wf3 = workflows["03-daily-discover-and-scheduled-publish.json"]
    sched_nodes = [n for n in wf3["nodes"] if n["type"] == "n8n-nodes-base.scheduleTrigger"]
    assert len(sched_nodes) == 2
    sched_dump = json.dumps(sched_nodes)
    assert "minutes" in sched_dump
    assert '"minutesInterval": 5' in sched_dump
    assert '"triggerAtHour": 8' in sched_dump

    wf3_http = [n for n in wf3["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"]
    assert len(wf3_http) >= 2
    for req_node in wf3_http:
        assert req_node["parameters"].get("options", {}).get("timeout") == 120000
        assert "/api/webhooks/trigger" in str(req_node["parameters"].get("url", ""))

    wf3_js = "\n".join(n["parameters"].get("jsCode", "") for n in wf3["nodes"] if n["type"] == "n8n-nodes-base.code")
    for token in (
        "publish_due_posts",
        "discover",
        "c.status === 'pending'",
        ".slice(0, 5)",
        "$env.AUTOCLIP_INBOUND_SECRET",
    ):
        assert token in wf3_js, f"Missing {token!r} in Workflow 3 Code nodes"


def test_make_blueprints_schema_and_hmac_parity(api_env):
    import hmac
    from autoclip_vn.webhooks import dispatcher

    root = Path(__file__).resolve().parents[1]
    make_dir = root / "integrations" / "make"
    bp_files = (
        "01-outbound-events-sheets-telegram.blueprint.json",
        "02-inbound-trigger-create-job.blueprint.json",
    )

    readme_path = make_dir / "README.md"
    assert readme_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    for expected_doc in ("1.000", "2 active", "15", "5 MB", "512 MB", "7 ngày"):
        assert expected_doc in readme_text, f"Missing Make Free limit note {expected_doc!r}"

    def _collect_modules(flow_list: list[dict]) -> list[dict]:
        out: list[dict] = []
        for mod in flow_list:
            out.append(mod)
            for route in mod.get("routes", []):
                out.extend(_collect_modules(route.get("flow", [])))
        return out

    blueprints: dict[str, dict] = {}
    for fname in bp_files:
        fpath = make_dir / fname
        assert fpath.is_file(), f"Missing {fpath}"
        raw_text = fpath.read_text(encoding="utf-8")
        assert "$vars" not in raw_text
        assert "AUTOCLIP_TOKEN" not in raw_text
        assert not re.search(r"sha256=[0-9a-f]{64}", raw_text)

        bp = json.loads(raw_text)
        assert isinstance(bp.get("name"), str) and bp["name"].strip()
        assert isinstance(bp.get("flow"), list) and bp["flow"]
        meta = bp.get("metadata")
        assert isinstance(meta, dict) and meta.get("version") == 1
        assert isinstance(meta.get("scenario"), dict)

        mods = _collect_modules(bp["flow"])
        mod_names = [m["module"] for m in mods]
        assert not any(
            m.startswith("code:") or "custom-js" in m or "python" in m for m in mod_names
        ), f"Paid code module forbidden in {fname}"

        def _collect_strings(obj) -> list[str]:
            if isinstance(obj, str):
                return [obj]
            if isinstance(obj, list):
                return [s for item in obj for s in _collect_strings(item)]
            if isinstance(obj, dict):
                return [s for v in obj.values() for s in _collect_strings(v)]
            return []

        all_strings = "\n".join(_collect_strings(bp))
        assert "sha256(" in all_strings and '"hex"' in all_strings and '"text"' in all_strings
        assert "sha256=" in all_strings

        # Make IML guards: never use '+' inside {{...}} expressions (arithmetic only in IML),
        # and never use text:contain with '|' pipe patterns (not regex OR in Make)
        for s in _collect_strings(bp):
            for expr in re.findall(r"\{\{(.*?)\}\}", s):
                assert "+" not in expr, f"Invalid '+' in Make IML expression in {fname}: {expr!r}"
        for mod in mods:
            for cond_group in mod.get("filter", {}).get("conditions", []):
                for cond in cond_group:
                    assert not (cond.get("o") == "text:contain" and "|" in str(cond.get("b", ""))), (
                        f"Broken pipe text:contain filter in {fname}: {cond!r}"
                    )

        blueprints[fname] = bp

    bp1_all_mods = _collect_modules(blueprints["01-outbound-events-sheets-telegram.blueprint.json"]["flow"])
    bp1_mods = [m["module"] for m in bp1_all_mods]
    assert "gateway:CustomWebHook" in bp1_mods
    assert "builtin:BasicRouter" in bp1_mods
    assert "gateway:WebhookRespond" in bp1_mods
    assert "json:ParseJSON" in bp1_mods
    assert any(m.startswith("google-sheets:") for m in bp1_mods)
    assert any(m.startswith("telegram:") for m in bp1_mods)

    bp1_text = "\n".join(_collect_strings(blueprints["01-outbound-events-sheets-telegram.blueprint.json"]))
    assert 'map(1.headers; "value"; "name"; "x-autoclip-timestamp")' in bp1_text
    assert 'map(1.headers; "value"; "name"; "x-autoclip-signature")' in bp1_text
    for event_sink in ("google-sheets:addRow", "telegram:SendMessage"):
        sink_mod = next(m for m in bp1_all_mods if m["module"] == event_sink)
        cond_blocks = sink_mod["filter"]["conditions"]
        assert len(cond_blocks) == 4
        assert all(len(grp) == 1 and grp[0]["o"] == "text:equal" for grp in cond_blocks)

    bp2_mods = [m["module"] for m in _collect_modules(blueprints["02-inbound-trigger-create-job.blueprint.json"]["flow"])]
    assert "gateway:CustomWebHook" in bp2_mods
    assert "util:SetMultipleVariables" in bp2_mods
    assert "http:ActionSendData" in bp2_mods
    assert "gateway:WebhookRespond" in bp2_mods
    bp2_http = next(m for m in _collect_modules(blueprints["02-inbound-trigger-create-job.blueprint.json"]["flow"]) if m["module"] == "http:ActionSendData")
    assert "/api/webhooks/trigger" in str(bp2_http.get("mapper", {}).get("url", ""))
    assert bp2_http.get("mapper", {}).get("parseResponse") is False

    # Live HMAC parity matching Make's built-in sha256(ts + "." + body; "hex"; secret; "text")
    def make_sha256_hex(text: str, secret: str) -> str:
        return hmac.new(secret.encode("utf-8"), text.encode("utf-8"), hashlib.sha256).hexdigest()

    client, _data_dir, _appmod = api_env
    inbound_secret = "make-inbound-secret-0123456789"
    settings.save({"webhook": {"inbound_secret": inbound_secret}})

    body_str = json.dumps(
        {
            "action": "create_job",
            "idempotency_key": "make-bp2-test-key-1",
            "payload": {"kind": "chorus", "sources": ["ytsearch1:nhac tre"]},
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    ts_str = str(int(time.time()))
    make_sig = "sha256=" + make_sha256_hex(f"{ts_str}.{body_str}", inbound_secret)
    r_in = client.post(
        "/api/webhooks/trigger",
        content=body_str.encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-AutoClip-Timestamp": ts_str,
            "X-AutoClip-Signature": make_sig,
        },
    )
    assert r_in.status_code == 200, r_in.text
    assert r_in.json()["ok"] is True
    assert len(r_in.json()["ids"]) == 1

    # Replay same idempotency_key with fresh ts + Make signature -> X-Idempotent-Replay: true
    ts_str2 = str(int(ts_str) + 1)
    make_sig2 = "sha256=" + make_sha256_hex(f"{ts_str2}.{body_str}", inbound_secret)
    r_rep = client.post(
        "/api/webhooks/trigger",
        content=body_str.encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-AutoClip-Timestamp": ts_str2,
            "X-AutoClip-Signature": make_sig2,
        },
    )
    assert r_rep.status_code == 200
    assert r_rep.headers.get("x-idempotent-replay") == "true"

    # Outbound parity: Make verification formula matches dispatcher.send_delivery() signed headers
    out_secret = "make-outbound-secret-0123456789"
    wh = create_webhook("make-out", "https://hook.eu2.make.com/test123", ["job.done"], secret=out_secret)
    captured: list[tuple[dict[str, str], bytes]] = []

    def cap_handler(req: httpx.Request) -> httpx.Response:
        captured.append(({k.lower(): v for k, v in req.headers.items()}, req.content))
        return httpx.Response(200, json={"ok": True})

    did = enqueue_event("job.done", {"job_id": 77, "status": "done"})[0]
    row = [r for r in claim_due(limit=10) if r["id"] == did][0]
    res = dispatcher.send_delivery(row, transport=httpx.MockTransport(cap_handler))
    assert res["status"] == "delivered"
    assert len(captured) == 1
    out_hdrs, out_bytes = captured[0]
    expected_make_sig = "sha256=" + make_sha256_hex(
        f"{out_hdrs['x-autoclip-timestamp']}.{out_bytes.decode('utf-8')}",
        out_secret,
    )
    assert out_hdrs["x-autoclip-signature"] == expected_make_sig


def test_webhook_ui_snippets_and_mobile_css():
    root = Path(__file__).resolve().parents[1]
    html = (root / "autoclip_vn" / "studio" / "static" / "index.html").read_text(encoding="utf-8")

    m_make = re.search(r"const makeSnippet='([^']+)';", html)
    assert m_make is not None, "Missing makeSnippet in index.html"
    make_snippet = m_make.group(1)
    assert "map(1.headers" in make_snippet
    assert "1.value" in make_snippet
    assert "1.rawBody" not in make_snippet
    for expr in re.findall(r"\{\{(.*?)\}\}", make_snippet):
        assert "+" not in expr, f"Invalid '+' in makeSnippet Make IML: {expr!r}"

    m_n8n = re.search(r"const n8nSnippet=\[(.*?)\]\.join\('\\n'\);", html, re.S)
    assert m_n8n is not None, "Missing n8nSnippet in index.html"
    n8n_block = m_n8n.group(1)
    assert "Webhook v2" in n8n_block
    assert "rawBody: true" in n8n_block
    assert "getBinaryDataBuffer(0, 'data')" in n8n_block

    m_640 = re.search(r"@media\(max-width:640px\)\{(.*?)\n\}", html, re.S)
    assert m_640 is not None
    assert "#wh_card .wh-ep-main{flex:0 0 auto}" in m_640.group(1)


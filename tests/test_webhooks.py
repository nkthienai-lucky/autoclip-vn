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

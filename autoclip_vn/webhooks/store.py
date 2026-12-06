"""Kho SQLite Outbox, CRUD webhook, lịch sử giao gửi và máy trạng thái idempotency 2 pha."""

from __future__ import annotations

import json
import logging
import secrets
import sqlite3
import time
import uuid
from collections.abc import Iterable
from typing import Any

from .security import redact_all, truncate_redacted
from .ssrf import validate_webhook_url

_LOG = logging.getLogger(__name__)

WEBHOOK_EVENTS: tuple[str, ...] = (
    "job.done",
    "job.failed",
    "job.canceled",
    "discover.approved",
    "post.approved",
    "post.published",
    "post.failed",
    "webhook.test",
)
_VALID_EVENTS = frozenset(WEBHOOK_EVENTS) | {"*"}
_DELIVERY_STATUSES = frozenset({"pending", "delivering", "delivered", "failed", "dead"})
_TERMINAL_DELIVERY_STATUSES = frozenset({"delivered", "failed", "dead"})

IDEM_IN_PROGRESS_TTL = 600.0
IDEM_COMPLETED_TTL = 86400.0
_PRUNE_RETENTION_SECONDS = 30 * 86400.0

WEBHOOKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS webhooks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL DEFAULT '',
  url TEXT NOT NULL,
  secret TEXT NOT NULL DEFAULT '',
  events_json TEXT NOT NULL DEFAULT '[]',
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  delivery_uuid TEXT NOT NULL UNIQUE,
  webhook_id INTEGER NOT NULL REFERENCES webhooks(id) ON DELETE CASCADE,
  event TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  next_attempt_at REAL NOT NULL,
  http_status INTEGER,
  latency_ms INTEGER,
  response_excerpt TEXT NOT NULL DEFAULT '',
  error TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  delivered_at REAL
);
CREATE INDEX IF NOT EXISTS wh_deliv_due ON webhook_deliveries(status, next_attempt_at);
CREATE INDEX IF NOT EXISTS wh_deliv_wh ON webhook_deliveries(webhook_id, id DESC);

CREATE TABLE IF NOT EXISTS webhook_idempotency (
  key TEXT PRIMARY KEY,
  action TEXT NOT NULL,
  request_hash TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'completed',
  status_code INTEGER NOT NULL DEFAULT 0,
  response_json TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS wh_idem_exp ON webhook_idempotency(expires_at);
"""


class WebhookNotFoundError(LookupError, ValueError):
    """Không tìm thấy webhook hoặc bản ghi giao gửi (tương ứng HTTP 404)."""


class WebhookConflictError(ValueError):
    """Trạng thái không hợp lệ hoặc webhook cha đang tắt (tương ứng HTTP 409)."""


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Tạo các bảng webhooks/outbox/idempotency trên kết nối studio.db."""
    conn.executescript(WEBHOOKS_SCHEMA)


def _db():
    from ..studio import db

    return db


def _validate_name(name: str | None) -> str:
    if name is None:
        return ""
    if not isinstance(name, str):
        raise ValueError("Tên webhook phải là chuỗi")
    clean = name.strip()
    if len(clean) > 120:
        raise ValueError("Tên webhook tối đa 120 ký tự")
    return clean


def _validate_events(events: Iterable[str]) -> list[str]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise ValueError("events phải là danh sách sự kiện")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in events:
        if not isinstance(item, str):
            raise ValueError("Tên sự kiện phải là chuỗi")
        ev = item.strip()
        if ev not in _VALID_EVENTS:
            raise ValueError(f"Sự kiện webhook không hợp lệ: {ev!r}")
        if ev not in seen:
            seen.add(ev)
            cleaned.append(ev)
    if not cleaned:
        raise ValueError("Phải chọn ít nhất một sự kiện webhook (hoặc '*')")
    return cleaned


def _validate_secret(secret: str | None, *, generate_if_blank: bool) -> str:
    if secret is None:
        raw = ""
    elif isinstance(secret, str):
        raw = secret.strip()
    else:
        raise ValueError("Webhook secret phải là chuỗi")

    if not raw:
        if generate_if_blank:
            return secrets.token_hex(32)
        return ""
    if len(raw) < 16:
        raise ValueError("Webhook secret phải có ít nhất 16 ký tự (hoặc để trống để tự sinh)")
    if len(raw) > 256:
        raise ValueError("Webhook secret tối đa 256 ký tự")
    return raw


def _webhook_row(r: sqlite3.Row, *, include_secret: bool = False) -> dict[str, Any]:
    raw_secret = str(r["secret"] or "")
    return {
        "id": int(r["id"]),
        "name": str(r["name"] or ""),
        "url": str(r["url"]),
        "secret": raw_secret if include_secret else ("***" if raw_secret else ""),
        "has_secret": bool(raw_secret),
        "events": json.loads(r["events_json"] or "[]"),
        "enabled": bool(r["enabled"]),
        "created_at": float(r["created_at"]),
        "updated_at": float(r["updated_at"]),
    }


def _delivery_row(r: sqlite3.Row) -> dict[str, Any]:
    keys = r.keys()
    wh_name = str(r["webhook_name"] or "") if "webhook_name" in keys else ""
    return {
        "id": int(r["id"]),
        "delivery_uuid": str(r["delivery_uuid"]),
        "webhook_id": int(r["webhook_id"]),
        "webhook_name": wh_name,
        "event": str(r["event"]),
        "payload_json": str(r["payload_json"]),
        "status": str(r["status"]),
        "attempts": int(r["attempts"]),
        "max_attempts": int(r["max_attempts"]),
        "next_attempt_at": float(r["next_attempt_at"]),
        "http_status": int(r["http_status"]) if r["http_status"] is not None else None,
        "latency_ms": int(r["latency_ms"]) if r["latency_ms"] is not None else None,
        "response_excerpt": str(r["response_excerpt"] or ""),
        "error": str(r["error"] or ""),
        "created_at": float(r["created_at"]),
        "delivered_at": float(r["delivered_at"]) if r["delivered_at"] is not None else None,
    }


def create_webhook(
    name: str,
    url: str,
    events: list[str],
    enabled: bool = True,
    secret: str = "",
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Tạo outbound webhook mới; tự sinh secret 64 hex nếu bỏ trống và trả plaintext 1 lần."""
    clean_name = _validate_name(name)
    clean_url = validate_webhook_url(url)
    clean_events = _validate_events(events)
    clean_secret = _validate_secret(secret, generate_if_blank=True)
    ts = time.time() if now is None else float(now)

    with _db().transaction() as c:
        cur = c.execute(
            "INSERT INTO webhooks (name, url, secret, events_json, enabled, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                clean_name,
                clean_url,
                clean_secret,
                json.dumps(clean_events, ensure_ascii=False),
                1 if enabled else 0,
                ts,
                ts,
            ),
        )
        wid = int(cur.lastrowid)
        row = c.execute("SELECT * FROM webhooks WHERE id=?", (wid,)).fetchone()
    assert row is not None
    return _webhook_row(row, include_secret=True)


def list_webhooks() -> list[dict[str, Any]]:
    """Liệt kê tất cả webhook (luôn che secret thành '***')."""
    db = _db()
    with db._lock:
        rows = db.conn().execute("SELECT * FROM webhooks ORDER BY id ASC").fetchall()
    return [_webhook_row(r, include_secret=False) for r in rows]


def get_webhook(wid: int, *, include_secret: bool = False) -> dict[str, Any] | None:
    """Lấy thông tin webhook theo ID (mặc định che secret)."""
    db = _db()
    with db._lock:
        row = db.conn().execute("SELECT * FROM webhooks WHERE id=?", (int(wid),)).fetchone()
    return _webhook_row(row, include_secret=include_secret) if row is not None else None


def update_webhook(
    wid: int,
    name: str | None = None,
    url: str | None = None,
    events: list[str] | None = None,
    enabled: bool | None = None,
    *,
    secret: str | None = None,
    rotate_secret: bool = False,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Cập nhật webhook; nếu rotate_secret=True hoặc cấp secret mới thì trả secret mới 1 lần."""
    updates: dict[str, Any] = {}
    reveal_secret = False

    if name is not None:
        updates["name"] = _validate_name(name)
    if url is not None:
        updates["url"] = validate_webhook_url(url)
    if events is not None:
        updates["events_json"] = json.dumps(_validate_events(events), ensure_ascii=False)
    if enabled is not None:
        updates["enabled"] = 1 if enabled else 0

    if rotate_secret:
        updates["secret"] = secrets.token_hex(32)
        reveal_secret = True
    elif secret is not None:
        clean_sec = _validate_secret(secret, generate_if_blank=False)
        if clean_sec:
            updates["secret"] = clean_sec
            reveal_secret = True

    ts = time.time() if now is None else float(now)
    with _db().transaction() as c:
        existing = c.execute("SELECT * FROM webhooks WHERE id=?", (int(wid),)).fetchone()
        if existing is None:
            return None
        if updates:
            updates["updated_at"] = ts
            sets = ", ".join(f"{k}=?" for k in updates)
            c.execute(f"UPDATE webhooks SET {sets} WHERE id=?", (*updates.values(), int(wid)))
            row = c.execute("SELECT * FROM webhooks WHERE id=?", (int(wid),)).fetchone()
        else:
            row = existing
    assert row is not None
    return _webhook_row(row, include_secret=reveal_secret)


def delete_webhook(wid: int) -> bool:
    """Xoá webhook và toàn bộ lịch sử giao gửi liên quan trong cùng transaction."""
    with _db().transaction() as c:
        c.execute("DELETE FROM webhook_deliveries WHERE webhook_id=?", (int(wid),))
        cur = c.execute("DELETE FROM webhooks WHERE id=?", (int(wid),))
        return cur.rowcount == 1


def enqueue_event(
    event: str,
    data: dict[str, Any],
    *,
    conn: sqlite3.Connection | None = None,
    now: float | None = None,
) -> list[int]:
    """Ghi sự kiện vào outbox webhook_deliveries; dùng lại conn nếu caller đang mở db.transaction()."""
    if event not in WEBHOOK_EVENTS:
        raise ValueError(f"Sự kiện webhook không hợp lệ: {event!r}")
    if not isinstance(data, dict):
        raise ValueError("data sự kiện phải là dict JSON")

    clean_data = dict(data)
    if isinstance(clean_data.get("error"), str) and clean_data["error"]:
        clean_data["error"] = redact_all(clean_data["error"])

    ts = time.time() if now is None else float(now)

    def _run(c: sqlite3.Connection) -> list[int]:
        hooks = c.execute("SELECT id, events_json FROM webhooks WHERE enabled=1 ORDER BY id ASC").fetchall()
        inserted_ids: list[int] = []
        for hook in hooks:
            subscribed = json.loads(hook["events_json"] or "[]")
            if "*" not in subscribed and event not in subscribed:
                continue
            delivery_uuid = str(uuid.uuid4())
            envelope = {
                "id": delivery_uuid,
                "event": event,
                "timestamp": ts,
                "source": "autoclip-vn",
                "data": clean_data,
            }
            cur = c.execute(
                "INSERT INTO webhook_deliveries "
                "(delivery_uuid, webhook_id, event, payload_json, status, attempts, max_attempts, "
                "next_attempt_at, created_at) VALUES (?, ?, ?, ?, 'pending', 0, 3, ?, ?)",
                (
                    delivery_uuid,
                    int(hook["id"]),
                    event,
                    json.dumps(envelope, ensure_ascii=False),
                    ts,
                    ts,
                ),
            )
            inserted_ids.append(int(cur.lastrowid))
        try:
            from ..integrations import outbox as _outbox

            _outbox.enqueue_from_tx(c, event, clean_data, ts)
        except Exception:  # noqa: BLE001
            _LOG.warning("Không thể đưa sự kiện %s vào automation_outbox", event, exc_info=True)
        return inserted_ids

    if conn is not None:
        return _run(conn)
    with _db().transaction() as c:
        return _run(c)


def create_test_delivery(
    wid: int,
    payload_json: str,
    *,
    delivery_uuid: str | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Chèn bản ghi webhook.test ở trạng thái delivering (max_attempts=1) để gửi thử đồng bộ không trùng."""
    ts = time.time() if now is None else float(now)
    duuid = delivery_uuid or str(uuid.uuid4())
    with _db().transaction() as c:
        wh = c.execute("SELECT id, name FROM webhooks WHERE id=?", (int(wid),)).fetchone()
        if wh is None:
            raise WebhookNotFoundError(f"Không tìm thấy webhook #{wid}")
        cur = c.execute(
            "INSERT INTO webhook_deliveries "
            "(delivery_uuid, webhook_id, event, payload_json, status, attempts, max_attempts, "
            "next_attempt_at, created_at) VALUES (?, ?, 'webhook.test', ?, 'delivering', 0, 1, ?, ?)",
            (duuid, int(wid), payload_json, ts, ts),
        )
        did = int(cur.lastrowid)
        row = c.execute(
            "SELECT d.*, w.name AS webhook_name FROM webhook_deliveries d "
            "JOIN webhooks w ON w.id = d.webhook_id WHERE d.id=?",
            (did,),
        ).fetchone()
    assert row is not None
    return _delivery_row(row)


def claim_due(limit: int = 10, *, now: float | None = None) -> list[dict[str, Any]]:
    """Nhận nguyên tử tối đa `limit` bản ghi đến hạn trên webhook đang bật sang trạng thái delivering."""
    if limit <= 0:
        return []
    ts = time.time() if now is None else float(now)
    with _db().transaction() as c:
        rows = c.execute(
            "SELECT d.*, w.name AS webhook_name "
            "FROM webhook_deliveries d JOIN webhooks w ON w.id = d.webhook_id "
            "WHERE w.enabled = 1 AND d.status IN ('pending', 'failed') AND d.next_attempt_at <= ? "
            "ORDER BY d.next_attempt_at ASC, d.id ASC LIMIT ?",
            (ts, int(limit)),
        ).fetchall()
        if not rows:
            return []
        ids = [int(r["id"]) for r in rows]
        placeholders = ",".join("?" * len(ids))
        c.execute(f"UPDATE webhook_deliveries SET status='delivering' WHERE id IN ({placeholders})", ids)
        updated_rows = c.execute(
            f"SELECT d.*, w.name AS webhook_name FROM webhook_deliveries d "
            f"JOIN webhooks w ON w.id = d.webhook_id WHERE d.id IN ({placeholders}) "
            f"ORDER BY d.next_attempt_at ASC, d.id ASC",
            ids,
        ).fetchall()
    return [_delivery_row(r) for r in updated_rows]


def mark_delivery_result(
    delivery_id: int,
    *,
    status: str,
    attempts: int,
    next_attempt_at: float | None = None,
    http_status: int | None = None,
    latency_ms: int | None = None,
    response_excerpt: str = "",
    error: str = "",
    delivered_at: float | None = None,
    extra_secrets: Iterable[str] = (),
) -> dict[str, Any] | None:
    """Cập nhật kết quả giao gửi (luôn redact secret TRƯỚC khi cắt 500 ký tự)."""
    if status not in _TERMINAL_DELIVERY_STATUSES:
        raise ValueError(f"Trạng thái giao gửi không hợp lệ: {status!r}")

    safe_excerpt = truncate_redacted(response_excerpt, extra=extra_secrets, limit=500)
    safe_error = truncate_redacted(error, extra=extra_secrets, limit=500)

    with _db().transaction() as c:
        cur = c.execute(
            "UPDATE webhook_deliveries SET status=?, attempts=?, "
            "next_attempt_at=COALESCE(?, next_attempt_at), "
            "http_status=?, latency_ms=?, response_excerpt=?, error=?, delivered_at=? "
            "WHERE id=?",
            (
                status,
                int(attempts),
                next_attempt_at,
                http_status,
                latency_ms,
                safe_excerpt,
                safe_error,
                delivered_at,
                int(delivery_id),
            ),
        )
        if cur.rowcount == 0:
            return None
        row = c.execute(
            "SELECT d.*, w.name AS webhook_name FROM webhook_deliveries d "
            "LEFT JOIN webhooks w ON w.id = d.webhook_id WHERE d.id=?",
            (int(delivery_id),),
        ).fetchone()
    return _delivery_row(row) if row is not None else None


def reset_stale_delivering(*, now: float | None = None) -> int:
    """Phục hồi các bản ghi bị treo ở trạng thái delivering sau khi server crash."""
    ts = time.time() if now is None else float(now)
    with _db().transaction() as c:
        cur = c.execute(
            "UPDATE webhook_deliveries SET status='pending', next_attempt_at=? WHERE status='delivering'",
            (ts,),
        )
        return int(cur.rowcount)


def clear_stale_in_progress() -> int:
    """Xoá các khoá idempotency còn treo in_progress khi khởi động lại server."""
    with _db().transaction() as c:
        cur = c.execute("DELETE FROM webhook_idempotency WHERE state='in_progress'")
        return int(cur.rowcount)


def list_deliveries(webhook_id: int | None = None, limit: int = 20) -> list[dict[str, Any]]:
    """Liệt kê lịch sử giao gửi gần nhất (giới hạn 1..100)."""
    clamped = max(1, min(int(limit), 100))
    q = (
        "SELECT d.*, w.name AS webhook_name "
        "FROM webhook_deliveries d LEFT JOIN webhooks w ON w.id = d.webhook_id "
    )
    args: list[Any] = []
    if webhook_id is not None:
        q += "WHERE d.webhook_id = ? "
        args.append(int(webhook_id))
    q += "ORDER BY d.id DESC LIMIT ?"
    args.append(clamped)

    db = _db()
    with db._lock:
        rows = db.conn().execute(q, args).fetchall()
    return [_delivery_row(r) for r in rows]


def retry_delivery(delivery_id: int, *, now: float | None = None) -> dict[str, Any]:
    """Đưa bản ghi failed/dead về pending nếu webhook cha tồn tại và đang bật."""
    ts = time.time() if now is None else float(now)
    with _db().transaction() as c:
        info = c.execute(
            "SELECT d.id, d.status, w.id AS parent_id, w.enabled AS parent_enabled "
            "FROM webhook_deliveries d LEFT JOIN webhooks w ON w.id = d.webhook_id "
            "WHERE d.id=?",
            (int(delivery_id),),
        ).fetchone()
        if info is None:
            raise WebhookNotFoundError(f"Không tìm thấy bản ghi giao gửi #{delivery_id}")
        if info["parent_id"] is None or not bool(info["parent_enabled"]):
            raise WebhookConflictError("Webhook cha không tồn tại hoặc đang tắt")

        cur = c.execute(
            "UPDATE webhook_deliveries "
            "SET status='pending', attempts=0, next_attempt_at=?, error='', "
            "http_status=NULL, latency_ms=NULL, response_excerpt='', delivered_at=NULL "
            "WHERE id=? AND status IN ('failed','dead')",
            (ts, int(delivery_id)),
        )
        if cur.rowcount == 0:
            raise WebhookConflictError(f"Chỉ gửi lại được bản ghi failed/dead (hiện tại: {info['status']})")

        row = c.execute(
            "SELECT d.*, w.name AS webhook_name FROM webhook_deliveries d "
            "JOIN webhooks w ON w.id = d.webhook_id WHERE d.id=?",
            (int(delivery_id),),
        ).fetchone()
    assert row is not None
    return _delivery_row(row)


def prune_old(now: float | None = None) -> None:
    """Cắt tỉa giao gửi đã kết thúc quá hạn và khoá idempotency hết hạn (không bao giờ xoá pending/failed/delivering)."""
    ts = time.time() if now is None else float(now)
    cutoff = ts - _PRUNE_RETENTION_SECONDS
    with _db().transaction() as c:
        c.execute(
            "DELETE FROM webhook_deliveries "
            "WHERE status IN ('delivered','dead') "
            "AND (created_at < ? OR id NOT IN (SELECT id FROM webhook_deliveries ORDER BY id DESC LIMIT 500))",
            (cutoff,),
        )
        c.execute("DELETE FROM webhook_idempotency WHERE expires_at <= ?", (ts,))


def idem_begin(
    key: str,
    action: str,
    req_hash: str,
    *,
    now: float | None = None,
) -> tuple[str, int, str]:
    """Pha 1 của máy trạng thái idempotency: trả ('new'|'completed'|'in_progress'|'conflict', status_code, response_json)."""
    if not isinstance(key, str) or not key or len(key) > 128:
        raise ValueError("idempotency_key phải có độ dài 1..128 ký tự")
    ts = time.time() if now is None else float(now)

    with _db().transaction() as c:
        c.execute("DELETE FROM webhook_idempotency WHERE expires_at <= ?", (ts,))
        row = c.execute(
            "SELECT action, request_hash, state, status_code, response_json "
            "FROM webhook_idempotency WHERE key=?",
            (key,),
        ).fetchone()
        if row is not None:
            if row["action"] != action or row["request_hash"] != req_hash:
                return "conflict", 409, ""
            if row["state"] == "completed":
                return "completed", int(row["status_code"]), str(row["response_json"] or "")
            return "in_progress", 409, ""

        c.execute(
            "INSERT INTO webhook_idempotency "
            "(key, action, request_hash, state, status_code, response_json, created_at, expires_at) "
            "VALUES (?, ?, ?, 'in_progress', 0, '', ?, ?)",
            (key, action, req_hash, ts, ts + IDEM_IN_PROGRESS_TTL),
        )
    return "new", 0, ""


def idem_complete(
    key: str,
    status_code: int,
    response_json: str,
    *,
    now: float | None = None,
) -> None:
    """Pha 2 thành công: chốt kết quả idempotency với TTL 24 giờ."""
    ts = time.time() if now is None else float(now)
    with _db().transaction() as c:
        c.execute(
            "UPDATE webhook_idempotency "
            "SET state='completed', status_code=?, response_json=?, expires_at=? "
            "WHERE key=?",
            (int(status_code), str(response_json), ts + IDEM_COMPLETED_TTL, key),
        )


def idem_abort(key: str) -> None:
    """Pha 2 thất bại: giải phóng khoá in_progress để caller có thể retry an toàn."""
    with _db().transaction() as c:
        c.execute("DELETE FROM webhook_idempotency WHERE key=? AND state='in_progress'", (key,))

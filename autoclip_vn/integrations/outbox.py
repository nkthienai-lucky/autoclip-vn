"""Hàng đợi SQLite automation_outbox, trạng thái automation_state và worker gửi tách biệt lỗi."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx

from .. import settings
from ..publish.secrets import get_integration_secret, sensitive_values
from ..webhooks.security import redact_all, truncate_redacted
from . import sheets_logger

RETRY_DELAYS: tuple[float, ...] = (5.0, 30.0)
_PRUNE_RETENTION_SECONDS = 7 * 86400.0
_PRUNE_MAX_ROWS = 500

AUTOMATION_OUTBOX_SCHEMA = """
CREATE TABLE IF NOT EXISTS automation_outbox (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  delivery_uuid TEXT NOT NULL UNIQUE,
  event TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  targets_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  next_attempt_at REAL NOT NULL,
  last_error TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  finished_at REAL
);
CREATE INDEX IF NOT EXISTS auto_outbox_due ON automation_outbox(status, next_attempt_at);

CREATE TABLE IF NOT EXISTS automation_state (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL DEFAULT '',
  updated_at REAL NOT NULL
);
"""


def _db():
    from ..studio import db

    return db


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Khởi tạo bảng automation_outbox và automation_state trên kết nối SQLite hiện có."""
    conn.executescript(AUTOMATION_OUTBOX_SCHEMA)


def get_state(key: str, *, conn: sqlite3.Connection | None = None) -> str:
    """Đọc giá trị trạng thái bền vững từ bảng automation_state (mặc định chuỗi rỗng)."""
    if conn is not None:
        row = conn.execute("SELECT value FROM automation_state WHERE key=?", (key,)).fetchone()
        return str(row["value"]) if row is not None else ""
    db = _db()
    with db._lock:
        row = db.conn().execute("SELECT value FROM automation_state WHERE key=?", (key,)).fetchone()
    return str(row["value"]) if row is not None else ""


def set_state(
    key: str,
    value: str,
    *,
    conn: sqlite3.Connection | None = None,
    now: float | None = None,
) -> None:
    """Ghi/cập nhật giá trị trạng thái bền vững trong automation_state."""
    ts = time.time() if now is None else float(now)
    sql = (
        "INSERT INTO automation_state (key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at"
    )
    params = (str(key), str(value), ts)
    if conn is not None:
        conn.execute(sql, params)
        return
    with _db().transaction() as c:
        c.execute(sql, params)


def _event_matches(event: str, notify_events: str) -> bool:
    raw = (notify_events or "").strip()
    if not raw:
        return False
    if raw == "*":
        return True
    allowed = {part.strip() for part in raw.split(",") if part.strip()}
    return event in allowed


def _parse_chat_ids(raw_chats: str) -> list[str]:
    parts = [p.strip() for p in (raw_chats or "").split(",") if p.strip()]
    return list(dict.fromkeys(parts))


def _valid_sheet_id(raw_id: str) -> str:
    s = (raw_id or "").strip()
    if not s:
        return ""
    try:
        return sheets_logger.extract_sheet_id(s)
    except ValueError:
        return ""


def enqueue_from_tx(
    conn: sqlite3.Connection,
    event: str,
    clean_data: dict[str, Any],
    ts: float,
) -> int | None:
    """Chèn bản ghi automation_outbox dùng CHÍNH connection `conn` (không bao giờ mở db.transaction())."""
    from ..webhooks.store import WEBHOOK_EVENTS

    if event not in WEBHOOK_EVENTS:
        return None
    if settings.corrupt():
        return None
    cfg = settings.load()
    if settings.corrupt():
        return None

    auto = cfg.get("automation") if isinstance(cfg.get("automation"), dict) else {}

    matched_chats: list[str] = []
    if bool(auto.get("telegram_enabled")) and _event_matches(
        event, str(auto.get("telegram_notify_events") or "")
    ):
        matched_chats = _parse_chat_ids(str(auto.get("telegram_chat_ids") or ""))

    sheets_target = "skip"
    if bool(auto.get("google_sheets_enabled")) and _valid_sheet_id(
        str(auto.get("google_sheets_id") or "")
    ):
        sheets_target = "pending"

    if not matched_chats and sheets_target == "skip":
        return None

    delivery_uuid = str(uuid.uuid4())
    timestamp = float(ts)
    envelope = {
        "id": delivery_uuid,
        "event": event,
        "timestamp": timestamp,
        "source": "autoclip-vn",
        "data": dict(clean_data),
    }
    targets = {
        "telegram_chats": {cid: "pending" for cid in matched_chats},
        "sheets": sheets_target,
    }
    cur = conn.execute(
        "INSERT INTO automation_outbox "
        "(delivery_uuid, event, payload_json, targets_json, status, attempts, max_attempts, "
        "next_attempt_at, last_error, created_at) "
        "VALUES (?, ?, ?, ?, 'pending', 0, 3, ?, '', ?)",
        (
            delivery_uuid,
            event,
            json.dumps(envelope, ensure_ascii=False),
            json.dumps(targets, ensure_ascii=False),
            timestamp,
            timestamp,
        ),
    )
    return int(cur.lastrowid)


def _outbox_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        payload = json.loads(d.get("payload_json") or "{}")
        d["payload"] = payload if isinstance(payload, dict) else {}
    except ValueError:
        d["payload"] = {}
    try:
        targets = json.loads(d.get("targets_json") or "{}")
        d["targets"] = targets if isinstance(targets, dict) else {}
    except ValueError:
        d["targets"] = {}
    return d


def claim_due_outbox(limit: int = 5, *, now: float | None = None) -> list[dict[str, Any]]:
    """Chiếm nguyên tử tối đa `limit` bản ghi đến hạn sang trạng thái processing."""
    if limit <= 0:
        return []
    ts = time.time() if now is None else float(now)
    with _db().transaction() as c:
        rows = c.execute(
            "SELECT * FROM automation_outbox "
            "WHERE status='pending' AND next_attempt_at <= ? "
            "ORDER BY next_attempt_at ASC, id ASC LIMIT ?",
            (ts, int(limit)),
        ).fetchall()
        if not rows:
            return []
        ids = [int(r["id"]) for r in rows]
        placeholders = ",".join("?" * len(ids))
        c.execute(f"UPDATE automation_outbox SET status='processing' WHERE id IN ({placeholders})", ids)
        updated = c.execute(
            f"SELECT * FROM automation_outbox WHERE id IN ({placeholders}) "
            f"ORDER BY next_attempt_at ASC, id ASC",
            ids,
        ).fetchall()
    return [_outbox_row(r) for r in updated]


def reset_stale_processing() -> int:
    """Đưa các bản ghi kẹt ở trạng thái processing về pending sau khi khởi động lại."""
    with _db().transaction() as c:
        cur = c.execute("UPDATE automation_outbox SET status='pending' WHERE status='processing'")
        return int(cur.rowcount)


def format_event_message(envelope: dict[str, Any]) -> str:
    """Định dạng tin nhắn plain text cho sự kiện AutoClip (dùng khi telegram_bot chưa có/fallback)."""
    env = envelope if isinstance(envelope, dict) else {}
    event = str(env.get("event") or "")
    data = env.get("data") if isinstance(env.get("data"), dict) else {}
    lines = [f"[AutoClip-VN] {event}"]
    title = str(data.get("title") or "").strip()
    if title:
        lines.append(f"Tiêu đề: {title}")
    kind = str(data.get("kind") or data.get("platform") or "").strip()
    if kind:
        lines.append(f"Loại: {kind}")
    if data.get("job_id") is not None:
        lines.append(f"Job #{data['job_id']}")
    if data.get("post_id") is not None:
        lines.append(f"Post #{data['post_id']}")
    status = str(data.get("status") or "").strip()
    if status:
        lines.append(f"Trạng thái: {status}")
    url = str(data.get("remote_url") or data.get("video_url") or data.get("export_url") or "").strip()
    if url:
        lines.append(f"Link: {url}")
    err = str(data.get("error") or "").strip()
    if err:
        lines.append(f"Lỗi: {redact_all(err)}")
    return "\n".join(lines)[:3900]


def _resolve_tg_module():
    try:
        from . import telegram_bot

        return telegram_bot
    except ImportError:
        return None


def _dispatch_telegram_targets(
    telegram_chats: dict[str, str],
    envelope: dict[str, Any],
    *,
    bot_token: str,
    extra_secrets: tuple[str, ...],
    tg_transport: httpx.BaseTransport | None,
    tg_sender: Callable[[str, str, str], Any] | None,
    errors: list[str],
) -> None:
    pending_chats = [cid for cid, st in telegram_chats.items() if st == "pending"]
    if not pending_chats:
        return

    tg_mod = _resolve_tg_module()
    if tg_mod is not None and hasattr(tg_mod, "format_event_message"):
        text = tg_mod.format_event_message(envelope)
    else:
        text = format_event_message(envelope)

    if tg_sender is not None:
        send_fn = tg_sender
    elif not bot_token:
        for cid in pending_chats:
            telegram_chats[cid] = "failed"
        errors.append("telegram: Chưa cấu hình bot_token")
        return
    elif tg_mod is not None and hasattr(tg_mod, "send_text"):
        send_fn = lambda tok, cid, msg: tg_mod.send_text(tok, cid, msg, transport=tg_transport)
    else:
        errors.append("telegram: module telegram_bot chưa sẵn sàng")
        return

    for cid in pending_chats:
        try:
            send_fn(bot_token, cid, text)
        except Exception as exc:  # noqa: BLE001
            is_perm = bool(getattr(exc, "permanent", False))
            telegram_chats[cid] = "failed" if is_perm else "pending"
            errors.append(f"telegram[{cid}]: {redact_all(str(exc), extra=extra_secrets)}")
        else:
            telegram_chats[cid] = "done"


def _dispatch_sheets_target(
    sheets_state: str,
    sheet_id_raw: str,
    envelope: dict[str, Any],
    *,
    sheets_enabled: bool = True,
    extra_secrets: tuple[str, ...],
    sheets_transport: httpx.BaseTransport | None,
    sheets_sender: Callable[[str, dict[str, Any]], Any] | None,
    errors: list[str],
) -> str:
    if sheets_state != "pending":
        return sheets_state
    if not sheets_enabled:
        return "skip"

    try:
        sheet_id = sheets_logger.extract_sheet_id(sheet_id_raw)
    except ValueError as exc:
        errors.append(f"sheets: {redact_all(str(exc), extra=extra_secrets)}")
        return "failed"

    try:
        if sheets_sender is not None:
            sheets_sender(sheet_id, envelope)
        else:
            sheets_logger.append_event_row(sheet_id, envelope, transport=sheets_transport)
    except Exception as exc:  # noqa: BLE001
        is_perm = bool(getattr(exc, "permanent", False))
        errors.append(f"sheets: {redact_all(str(exc), extra=extra_secrets)}")
        return "failed" if is_perm else "pending"
    return "done"


def dispatch_outbox_item(
    item: dict[str, Any],
    *,
    now: float | None = None,
    tg_transport: httpx.BaseTransport | None = None,
    sheets_transport: httpx.BaseTransport | None = None,
    tg_sender: Callable[[str, str, str], Any] | None = None,
    sheets_sender: Callable[[str, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Gửi một bản ghi outbox và cập nhật độc lập trạng thái từng chat_id Telegram & Google Sheets."""
    ts = time.time() if now is None else float(now)

    envelope = item.get("payload")
    if not isinstance(envelope, dict):
        try:
            parsed = json.loads(item.get("payload_json") or "{}")
            envelope = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            envelope = {}

    raw_targets = item.get("targets")
    if not isinstance(raw_targets, dict):
        try:
            parsed_t = json.loads(item.get("targets_json") or "{}")
            raw_targets = parsed_t if isinstance(parsed_t, dict) else {}
        except ValueError:
            raw_targets = {}

    telegram_chats: dict[str, str] = {
        str(k): str(v) for k, v in (raw_targets.get("telegram_chats") or {}).items()
    }
    sheets_state = str(raw_targets.get("sheets") or "skip")

    cfg = settings.load()
    auto = cfg.get("automation") if isinstance(cfg.get("automation"), dict) else {}
    tg_secret = get_integration_secret("telegram")
    yt_secret = get_integration_secret("youtube")
    bot_token = str(tg_secret.get("bot_token") or "").strip()
    extra_secrets = tuple(
        ([bot_token] if bot_token else []) + list(sensitive_values(yt_secret))
    )

    errors: list[str] = []
    _dispatch_telegram_targets(
        telegram_chats,
        envelope,
        bot_token=bot_token,
        extra_secrets=extra_secrets,
        tg_transport=tg_transport,
        tg_sender=tg_sender,
        errors=errors,
    )
    sheets_state = _dispatch_sheets_target(
        sheets_state,
        str(auto.get("google_sheets_id") or "") if bool(auto.get("google_sheets_enabled")) else "",
        envelope,
        sheets_enabled=bool(auto.get("google_sheets_enabled")),
        extra_secrets=extra_secrets,
        sheets_transport=sheets_transport,
        sheets_sender=sheets_sender,
        errors=errors,
    )

    new_attempts = int(item.get("attempts", 0)) + 1
    max_attempts = max(1, int(item.get("max_attempts", 3)))
    active_states = list(telegram_chats.values()) + ([sheets_state] if sheets_state != "skip" else [])
    has_pending = any(s == "pending" for s in active_states)
    all_failed = bool(active_states) and all(s == "failed" for s in active_states)

    next_attempt_at = float(item.get("next_attempt_at", ts))
    finished_at: float | None = None
    if not has_pending:
        new_status = "dead" if all_failed else "done"
        finished_at = ts
    elif new_attempts < max_attempts:
        idx = min(new_attempts - 1, len(RETRY_DELAYS) - 1)
        new_status = "pending"
        next_attempt_at = ts + RETRY_DELAYS[idx]
    else:
        new_status = "dead"
        finished_at = ts

    safe_err = truncate_redacted("; ".join(errors), extra=extra_secrets, limit=500) if errors else ""
    new_targets = {"telegram_chats": telegram_chats, "sheets": sheets_state}

    with _db().transaction() as c:
        c.execute(
            "UPDATE automation_outbox SET targets_json=?, status=?, attempts=?, "
            "next_attempt_at=?, last_error=?, finished_at=? WHERE id=?",
            (
                json.dumps(new_targets, ensure_ascii=False),
                new_status,
                new_attempts,
                next_attempt_at,
                safe_err,
                finished_at,
                int(item["id"]),
            ),
        )
        row = c.execute("SELECT * FROM automation_outbox WHERE id=?", (int(item["id"]),)).fetchone()
    assert row is not None
    return _outbox_row(row)


def dispatch_due_outbox(
    limit: int = 5,
    *,
    now: float | None = None,
    tg_transport: httpx.BaseTransport | None = None,
    sheets_transport: httpx.BaseTransport | None = None,
    tg_sender: Callable[[str, str, str], Any] | None = None,
    sheets_sender: Callable[[str, dict[str, Any]], Any] | None = None,
) -> int:
    """Chiếm và gửi tối đa `limit` bản ghi outbox đến hạn; trả về số bản ghi đã xử lý."""
    items = claim_due_outbox(limit=limit, now=now)
    ts = time.time() if now is None else float(now)
    for item in items:
        try:
            dispatch_outbox_item(
                item,
                now=now,
                tg_transport=tg_transport,
                sheets_transport=sheets_transport,
                tg_sender=tg_sender,
                sheets_sender=sheets_sender,
            )
        except Exception as exc:  # noqa: BLE001
            new_attempts = int(item.get("attempts", 0)) + 1
            max_attempts = max(1, int(item.get("max_attempts", 3)))
            safe_err = truncate_redacted(str(exc), limit=500)
            if new_attempts < max_attempts:
                idx = min(new_attempts - 1, len(RETRY_DELAYS) - 1)
                new_status = "pending"
                next_at = ts + RETRY_DELAYS[idx]
                finished_at = None
            else:
                new_status = "dead"
                next_at = float(item.get("next_attempt_at", ts))
                finished_at = ts
            with _db().transaction() as c:
                c.execute(
                    "UPDATE automation_outbox SET status=?, attempts=?, next_attempt_at=?, last_error=?, finished_at=? WHERE id=?",
                    (new_status, new_attempts, next_at, safe_err, finished_at, int(item["id"])),
                )
    return len(items)


def prune_old_outbox(now: float | None = None) -> int:
    """Xoá bản ghi done/dead quá 7 ngày hoặc vượt quá 500 bản ghi mới nhất."""
    ts = time.time() if now is None else float(now)
    cutoff = ts - _PRUNE_RETENTION_SECONDS
    with _db().transaction() as c:
        cur = c.execute(
            "DELETE FROM automation_outbox "
            "WHERE status IN ('done', 'dead') "
            "AND (COALESCE(finished_at, created_at) < ? "
            "OR id NOT IN (SELECT id FROM automation_outbox ORDER BY id DESC LIMIT ?))",
            (cutoff, _PRUNE_MAX_ROWS),
        )
        return int(cur.rowcount)


def outbox_summary() -> dict[str, Any]:
    """Tóm tắt số lượng hàng đợi automation_outbox và lỗi gần nhất (đã redact)."""
    db = _db()
    counts = {"pending": 0, "processing": 0, "done": 0, "dead": 0}
    with db._lock:
        c = db.conn()
        for row in c.execute("SELECT status, COUNT(*) AS cnt FROM automation_outbox GROUP BY status"):
            st = str(row["status"])
            if st in counts:
                counts[st] = int(row["cnt"])
        latest_row = c.execute(
            "SELECT status, event, last_error FROM automation_outbox "
            "WHERE status IN ('done', 'dead', 'pending') ORDER BY id DESC LIMIT 1"
        ).fetchone()
    if latest_row is not None and str(latest_row["last_error"] or ""):
        last_error = redact_all(str(latest_row["last_error"] or ""))
        last_error_event = str(latest_row["event"] or "")
    else:
        last_error = ""
        last_error_event = ""
    return {
        **counts,
        "last_error": last_error,
        "last_error_event": last_error_event,
    }

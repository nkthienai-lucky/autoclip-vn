"""Kho SQLite cho hàng đợi đăng (`posts`) dùng chung kết nối studio.db."""

from __future__ import annotations

import json
import sqlite3
import time

from .models import PLATFORMS, STATUSES, VALID_PRIVACY_STATUSES

PUBLISH_SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id INTEGER NOT NULL,
  platform TEXT NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  description TEXT NOT NULL DEFAULT '',
  hashtags_json TEXT NOT NULL DEFAULT '[]',
  category_id TEXT NOT NULL DEFAULT '10',
  privacy_status TEXT NOT NULL DEFAULT 'private',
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
CREATE INDEX IF NOT EXISTS posts_status ON posts(status);
CREATE INDEX IF NOT EXISTS posts_job_id ON posts(job_id);
CREATE INDEX IF NOT EXISTS idx_posts_status_sched ON posts(status, scheduled_at);
"""


def ensure_schema(c: sqlite3.Connection) -> None:
    c.executescript(PUBLISH_SCHEMA)
    cols = {r["name"] for r in c.execute("PRAGMA table_info(posts)")}
    for col, ddl in (
        ("category_id", "category_id TEXT NOT NULL DEFAULT '10'"),
        ("privacy_status", "privacy_status TEXT NOT NULL DEFAULT 'private'"),
    ):
        if col not in cols:
            try:
                c.execute(f"ALTER TABLE posts ADD COLUMN {ddl}")
            except sqlite3.OperationalError as e:
                if "duplicate column name" not in str(e):
                    raise


def _db():
    from ..studio import db

    return db


def _row_to_dict(r: sqlite3.Row) -> dict:
    keys = set(r.keys())
    return {
        "id": int(r["id"]),
        "job_id": int(r["job_id"]),
        "platform": str(r["platform"]),
        "title": str(r["title"] or ""),
        "description": str(r["description"] or ""),
        "hashtags": json.loads(r["hashtags_json"] or "[]"),
        "category_id": str(r["category_id"] or "10") if "category_id" in keys else "10",
        "privacy_status": str(r["privacy_status"] or "private") if "privacy_status" in keys else "private",
        "scheduled_at": r["scheduled_at"],
        "status": str(r["status"]),
        "copyright_ack": bool(r["copyright_ack"]),
        "approved_at": r["approved_at"],
        "published_at": r["published_at"],
        "remote_id": str(r["remote_id"] or ""),
        "remote_url": str(r["remote_url"] or ""),
        "export_path": str(r["export_path"] or ""),
        "error": str(r["error"] or ""),
        "created_at": float(r["created_at"]),
        "updated_at": float(r["updated_at"]),
    }


def create_post(
    job_id: int,
    platform: str,
    title: str,
    description: str,
    hashtags: list[str],
    scheduled_at: float | None = None,
    category_id: str = "10",
    privacy_status: str = "private",
) -> dict:
    if platform not in PLATFORMS:
        raise ValueError(f"Nền tảng phải thuộc {PLATFORMS}")
    cat_id = (str(category_id or "10").strip() or "10")[:20]
    priv = str(privacy_status or "private").strip() or "private"
    if priv not in VALID_PRIVACY_STATUSES:
        raise ValueError(f"privacy_status phải thuộc {VALID_PRIVACY_STATUSES}")
    db = _db()
    now = time.time()
    with db._lock:
        c = db.conn()
        cur = c.execute(
            "INSERT INTO posts(job_id, platform, title, description, hashtags_json, category_id, privacy_status,"
            " scheduled_at, status, copyright_ack, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'draft', 0, ?, ?)",
            (
                int(job_id),
                platform,
                title,
                description,
                json.dumps(hashtags, ensure_ascii=False),
                cat_id,
                priv,
                scheduled_at,
                now,
                now,
            ),
        )
        c.commit()
        pid = int(cur.lastrowid)
    out = get_post(pid)
    assert out is not None
    return out


def get_post(pid: int, *, conn: sqlite3.Connection | None = None) -> dict | None:
    if conn is not None:
        row = conn.execute("SELECT * FROM posts WHERE id=?", (int(pid),)).fetchone()
        return _row_to_dict(row) if row is not None else None
    db = _db()
    with db._lock:
        row = db.conn().execute("SELECT * FROM posts WHERE id=?", (int(pid),)).fetchone()
        return _row_to_dict(row) if row is not None else None


def list_posts(
    status: str = "",
    platform: str = "",
    limit: int = 100,
    *,
    due: bool = False,
    now: float | None = None,
) -> list[dict]:
    db = _db()
    clauses: list[str] = []
    args: list = []
    if due:
        if status and status != "scheduled":
            raise ValueError(f"Lọc bài đến hạn (due=True) chỉ hỗ trợ status='scheduled', nhận: {status}")
        ts = time.time() if now is None else float(now)
        clauses.extend([
            "status='scheduled'",
            "copyright_ack=1",
            "approved_at IS NOT NULL",
            "scheduled_at IS NOT NULL",
            "scheduled_at <= ?",
        ])
        args.append(ts)
        order_by = "ORDER BY scheduled_at ASC, id ASC"
    else:
        if status:
            if status not in STATUSES:
                raise ValueError(f"Trạng thái không hợp lệ: {status}")
            clauses.append("status=?")
            args.append(status)
        order_by = "ORDER BY id DESC"
    if platform:
        if platform not in PLATFORMS:
            raise ValueError(f"Nền tảng không hợp lệ: {platform}")
        clauses.append("platform=?")
        args.append(platform)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    args.append(max(1, min(500, int(limit))))
    with db._lock:
        rows = db.conn().execute(f"SELECT * FROM posts {where} {order_by} LIMIT ?", args).fetchall()
        return [_row_to_dict(r) for r in rows]


_UPDATABLE = frozenset({
    "platform",
    "title",
    "description",
    "hashtags_json",
    "category_id",
    "privacy_status",
    "scheduled_at",
    "status",
    "copyright_ack",
    "approved_at",
    "published_at",
    "remote_id",
    "remote_url",
    "export_path",
    "error",
})


def update_post(pid: int, *, conn: sqlite3.Connection | None = None, **fields) -> dict | None:
    if not fields:
        return get_post(pid, conn=conn)
    if "hashtags" in fields:
        fields["hashtags_json"] = json.dumps(list(fields.pop("hashtags") or []), ensure_ascii=False)
    bad = set(fields) - _UPDATABLE
    if bad:
        raise ValueError(f"Trường không thể cập nhật: {sorted(bad)}")
    if "category_id" in fields:
        fields["category_id"] = (str(fields["category_id"] or "10").strip() or "10")[:20]
    if "privacy_status" in fields:
        priv = str(fields["privacy_status"] or "private").strip() or "private"
        if priv not in VALID_PRIVACY_STATUSES:
            raise ValueError(f"privacy_status phải thuộc {VALID_PRIVACY_STATUSES}")
        fields["privacy_status"] = priv
    fields["updated_at"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    vals = [*fields.values(), int(pid)]

    def _apply(c: sqlite3.Connection) -> dict | None:
        cur = c.execute(f"UPDATE posts SET {cols} WHERE id=?", vals)
        if cur.rowcount == 0:
            return None
        row = c.execute("SELECT * FROM posts WHERE id=?", (int(pid),)).fetchone()
        return _row_to_dict(row) if row is not None else None

    if conn is not None:
        return _apply(conn)
    with _db().transaction() as c:
        return _apply(c)


def claim_for_publish(pid: int, *, require_due_now: float | None = None) -> dict | None:
    """Chiếm quyền đăng bài nguyên tử (`status='publishing'`); trả `None` nếu không đủ điều kiện hoặc đã bị claim."""
    now = time.time()
    sql = (
        "UPDATE posts SET status='publishing', error='', updated_at=? "
        "WHERE id=? AND copyright_ack=1 AND approved_at IS NOT NULL "
        "AND status NOT IN ('publishing','published','canceled')"
    )
    args: list = [now, int(pid)]
    if require_due_now is not None:
        sql += " AND status='scheduled' AND scheduled_at IS NOT NULL AND scheduled_at <= ?"
        args.append(float(require_due_now))
    with _db().transaction() as c:
        cur = c.execute(sql, args)
        if cur.rowcount == 0:
            return None
        row = c.execute("SELECT * FROM posts WHERE id=?", (int(pid),)).fetchone()
        return _row_to_dict(row) if row is not None else None


def recover_stale_publishing(*, conn: sqlite3.Connection | None = None) -> list[dict]:
    """Đưa các bài kẹt `status='publishing'` sau khi server tắt đột ngột về `failed`."""
    err_msg = "Server dừng giữa chừng khi đang đăng"
    now = time.time()

    def _run(c: sqlite3.Connection) -> list[dict]:
        rows = c.execute("SELECT id FROM posts WHERE status='publishing' ORDER BY id ASC").fetchall()
        if not rows:
            return []
        ids = [int(r["id"]) for r in rows]
        marks = ",".join("?" * len(ids))
        c.execute(
            f"UPDATE posts SET status='failed', error=?, updated_at=? WHERE id IN ({marks}) AND status='publishing'",
            (err_msg, now, *ids),
        )
        updated = c.execute(f"SELECT * FROM posts WHERE id IN ({marks}) ORDER BY id ASC", ids).fetchall()
        return [_row_to_dict(r) for r in updated]

    if conn is not None:
        return _run(conn)
    with _db().transaction() as c:
        return _run(c)


def delete_post(pid: int, *, conn: sqlite3.Connection | None = None) -> bool:
    if conn is not None:
        cur = conn.execute("DELETE FROM posts WHERE id=?", (int(pid),))
        return cur.rowcount > 0
    db = _db()
    with db._lock:
        c = db.conn()
        cur = c.execute("DELETE FROM posts WHERE id=?", (int(pid),))
        c.commit()
        return cur.rowcount > 0


def stats_summary() -> dict:
    db = _db()
    with db._lock:
        c = db.conn()
        total_jobs = int(c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
        done_jobs = int(c.execute("SELECT COUNT(*) FROM jobs WHERE status='done'").fetchone()[0])
        by_status_rows = c.execute("SELECT status, COUNT(*) AS n FROM posts GROUP BY status").fetchall()
        by_plat_rows = c.execute("SELECT platform, COUNT(*) AS n FROM posts GROUP BY platform").fetchall()
        approved_n = int(c.execute("SELECT COUNT(*) FROM posts WHERE approved_at IS NOT NULL").fetchone()[0])
        total_posts = int(c.execute("SELECT COUNT(*) FROM posts").fetchone()[0])

    by_status = {s: 0 for s in STATUSES}
    for r in by_status_rows:
        by_status[str(r["status"])] = int(r["n"])
    by_platform = {p: 0 for p in PLATFORMS}
    for r in by_plat_rows:
        by_platform[str(r["platform"])] = int(r["n"])
    return {
        "total_jobs": total_jobs,
        "done_jobs": done_jobs,
        "total_posts": total_posts,
        "approved_posts": approved_n,
        "approval_rate": round(approved_n / total_posts, 3) if total_posts else 0.0,
        "by_status": by_status,
        "by_platform": by_platform,
        "published": by_status["published"],
        "scheduled": by_status["scheduled"],
        "pending_approval": by_status["draft"],
    }

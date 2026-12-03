"""Kho SQLite cho hàng đợi đăng (`posts`) dùng chung kết nối studio.db."""

from __future__ import annotations

import json
import sqlite3
import time

from .models import PLATFORMS, STATUSES

PUBLISH_SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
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
CREATE INDEX IF NOT EXISTS posts_status ON posts(status);
CREATE INDEX IF NOT EXISTS posts_job_id ON posts(job_id);
"""


def ensure_schema(c: sqlite3.Connection) -> None:
    c.executescript(PUBLISH_SCHEMA)


def _db():
    from ..studio import db

    return db


def _row_to_dict(r: sqlite3.Row) -> dict:
    return {
        "id": int(r["id"]),
        "job_id": int(r["job_id"]),
        "platform": str(r["platform"]),
        "title": str(r["title"] or ""),
        "description": str(r["description"] or ""),
        "hashtags": json.loads(r["hashtags_json"] or "[]"),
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
) -> dict:
    if platform not in PLATFORMS:
        raise ValueError(f"Nền tảng phải thuộc {PLATFORMS}")
    db = _db()
    now = time.time()
    with db._lock:
        c = db.conn()
        cur = c.execute(
            "INSERT INTO posts(job_id, platform, title, description, hashtags_json, scheduled_at,"
            " status, copyright_ack, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'draft', 0, ?, ?)",
            (
                int(job_id),
                platform,
                title,
                description,
                json.dumps(hashtags, ensure_ascii=False),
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


def get_post(pid: int) -> dict | None:
    db = _db()
    with db._lock:
        row = db.conn().execute("SELECT * FROM posts WHERE id=?", (int(pid),)).fetchone()
        return _row_to_dict(row) if row is not None else None


def list_posts(status: str = "", platform: str = "", limit: int = 100) -> list[dict]:
    db = _db()
    clauses: list[str] = []
    args: list = []
    if status:
        if status not in STATUSES:
            raise ValueError(f"Trạng thái không hợp lệ: {status}")
        clauses.append("status=?")
        args.append(status)
    if platform:
        if platform not in PLATFORMS:
            raise ValueError(f"Nền tảng không hợp lệ: {platform}")
        clauses.append("platform=?")
        args.append(platform)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    args.append(max(1, min(500, int(limit))))
    with db._lock:
        rows = db.conn().execute(f"SELECT * FROM posts {where} ORDER BY id DESC LIMIT ?", args).fetchall()
        return [_row_to_dict(r) for r in rows]


_UPDATABLE = frozenset({
    "platform",
    "title",
    "description",
    "hashtags_json",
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


def update_post(pid: int, **fields) -> dict | None:
    if not fields:
        return get_post(pid)
    if "hashtags" in fields:
        fields["hashtags_json"] = json.dumps(list(fields.pop("hashtags") or []), ensure_ascii=False)
    bad = set(fields) - _UPDATABLE
    if bad:
        raise ValueError(f"Trường không thể cập nhật: {sorted(bad)}")
    fields["updated_at"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    vals = [*fields.values(), int(pid)]
    db = _db()
    with db._lock:
        c = db.conn()
        cur = c.execute(f"UPDATE posts SET {cols} WHERE id=?", vals)
        c.commit()
        if cur.rowcount == 0:
            return None
    return get_post(pid)


def delete_post(pid: int) -> bool:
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

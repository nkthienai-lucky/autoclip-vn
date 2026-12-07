"""Kho SQLite cho tìm nguồn (`discoveries`, `candidates`) dùng chung kết nối studio.db."""

from __future__ import annotations

import json
import sqlite3
import time

from .models import Status

DISCOVER_SCHEMA = """
CREATE TABLE IF NOT EXISTS discoveries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  topic TEXT DEFAULT '',
  source_url TEXT DEFAULT '',
  keywords TEXT NOT NULL DEFAULT '[]',
  keyword_source TEXT DEFAULT '',
  filters TEXT NOT NULL DEFAULT '{}',
  created REAL NOT NULL,
  warnings TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'done'
);
CREATE TABLE IF NOT EXISTS candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  discovery_id INTEGER NOT NULL,
  video_id TEXT NOT NULL,
  url TEXT NOT NULL,
  title TEXT NOT NULL,
  uploader TEXT DEFAULT '',
  channel TEXT DEFAULT '',
  license TEXT DEFAULT '',
  duration REAL,
  views INTEGER,
  likes INTEGER,
  has_subs INTEGER DEFAULT 0,
  lang TEXT DEFAULT '',
  score REAL DEFAULT 0,
  score_parts TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  reason TEXT DEFAULT '',
  job_id INTEGER,
  decided REAL,
  UNIQUE(discovery_id, video_id)
);
CREATE INDEX IF NOT EXISTS cand_disc_status ON candidates(discovery_id, status);
CREATE INDEX IF NOT EXISTS cand_video_id ON candidates(video_id);
"""


def ensure_schema(c: sqlite3.Connection) -> None:
    c.executescript(DISCOVER_SCHEMA)


def _db():
    from ..studio import db

    return db


def create_discovery(
    topic: str,
    source_url: str,
    keywords: list[str],
    keyword_source: str,
    filters: dict,
    warnings: list[str],
    status: str = "done",
) -> int:
    db = _db()
    with db._lock:
        c = db.conn()
        cur = c.execute(
            "INSERT INTO discoveries(topic, source_url, keywords, keyword_source, filters, created, warnings, status)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                topic,
                source_url,
                json.dumps(keywords, ensure_ascii=False),
                keyword_source,
                json.dumps(filters, ensure_ascii=False),
                time.time(),
                json.dumps(warnings, ensure_ascii=False),
                status,
            ),
        )
        c.commit()
        return int(cur.lastrowid)


def add_candidates(did: int, rows: list[dict]) -> int:
    if not rows:
        return 0
    db = _db()
    inserted = 0
    with db._lock:
        c = db.conn()
        for r in rows:
            cur = c.execute(
                "INSERT OR IGNORE INTO candidates(discovery_id, video_id, url, title, uploader, channel, license,"
                " duration, views, likes, has_subs, lang, score, score_parts, status, reason, job_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    did,
                    r["video_id"],
                    r["url"],
                    r["title"],
                    r.get("uploader", ""),
                    r.get("channel", ""),
                    r.get("license", ""),
                    r.get("duration"),
                    r.get("views"),
                    r.get("likes"),
                    1 if r.get("has_subs") else 0,
                    r.get("lang", ""),
                    float(r.get("score") or 0.0),
                    json.dumps(r.get("score_parts") or {}, ensure_ascii=False),
                    r.get("status", "pending"),
                    r.get("reason", ""),
                    r.get("job_id"),
                ),
            )
            inserted += cur.rowcount
        c.commit()
    return inserted


def _cand_row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["has_subs"] = bool(d.get("has_subs"))
    d["score_parts"] = json.loads(d.get("score_parts") or "{}")
    d["already_used"] = d.get("reason") == "already_used"
    return d


def _disc_row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["keywords"] = json.loads(d.get("keywords") or "[]")
    d["filters"] = json.loads(d.get("filters") or "{}")
    d["warnings"] = json.loads(d.get("warnings") or "[]")
    return d


def get_discovery(did: int) -> dict | None:
    db = _db()
    with db._lock:
        c = db.conn()
        row = c.execute("SELECT * FROM discoveries WHERE id=?", (did,)).fetchone()
        if row is None:
            return None
        out = _disc_row(row)
        cands = c.execute(
            "SELECT * FROM candidates WHERE discovery_id=? ORDER BY score DESC, id ASC", (did,)
        ).fetchall()
        out["candidates"] = [_cand_row(r) for r in cands]
        return out


def list_discoveries(limit: int = 50) -> list[dict]:
    db = _db()
    with db._lock:
        c = db.conn()
        rows = c.execute(
            "SELECT d.*, c.status AS cand_status, COUNT(c.id) AS cand_count "
            "FROM (SELECT * FROM discoveries ORDER BY id DESC LIMIT ?) d "
            "LEFT JOIN candidates c ON c.discovery_id = d.id "
            "GROUP BY d.id, c.status "
            "ORDER BY d.id DESC",
            (limit,),
        ).fetchall()
    by_id: dict[int, dict] = {}
    order: list[int] = []
    for r in rows:
        did = int(r["id"])
        if did not in by_id:
            d = _disc_row(r)
            d.pop("cand_status", None)
            d.pop("cand_count", None)
            d["counts"] = {}
            d["total"] = 0
            by_id[did] = d
            order.append(did)
        st = r["cand_status"]
        cnt = int(r["cand_count"] or 0)
        if st is not None and cnt > 0:
            by_id[did]["counts"][str(st)] = cnt
            by_id[did]["total"] += cnt
    return [by_id[did] for did in order]


def set_status(did: int, candidate_ids: list[int], status: Status, reason: str = "") -> int:
    if not candidate_ids:
        return 0
    db = _db()
    now = time.time()
    changed = 0
    with db._lock:
        c = db.conn()
        for cid in candidate_ids:
            cur = c.execute(
                "UPDATE candidates SET status=?, reason=?, decided=? WHERE discovery_id=? AND id=?",
                (status, reason, now, did, int(cid)),
            )
            changed += cur.rowcount
        c.commit()
    return changed


def seen_video_ids() -> set[str]:
    db = _db()
    with db._lock:
        rows = db.conn().execute("SELECT DISTINCT video_id FROM candidates").fetchall()
        return {str(r[0]) for r in rows if r[0]}


def seen_titles() -> set[str]:
    db = _db()
    with db._lock:
        rows = db.conn().execute("SELECT DISTINCT title FROM candidates").fetchall()
        return {str(r[0]) for r in rows if r[0]}


def delete_discovery(did: int) -> bool:
    db = _db()
    with db._lock:
        c = db.conn()
        c.execute("DELETE FROM candidates WHERE discovery_id=?", (did,))
        cur = c.execute("DELETE FROM discoveries WHERE id=?", (did,))
        c.commit()
        return cur.rowcount > 0

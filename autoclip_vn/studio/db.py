"""Kho công việc/dự án (SQLite)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .. import settings
from ..ai_usage import ensure_schema as _ensure_ai_usage_schema
from ..discover.store import ensure_schema as _ensure_discover_schema
from ..integrations.outbox import ensure_schema as _ensure_outbox_schema
from ..publish.store import ensure_schema as _ensure_publish_schema
from ..sched import ensure_schema as _ensure_sched_schema
from ..webhooks.store import ensure_schema as _ensure_webhooks_schema

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL, source TEXT NOT NULL, options TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'queued',   -- queued | running | done | failed | canceled
  stage TEXT DEFAULT '', marks INTEGER DEFAULT 0, progress REAL DEFAULT 0,
  title TEXT DEFAULT '', out_dir TEXT DEFAULT '', result TEXT DEFAULT '', error TEXT DEFAULT '',
  batch TEXT DEFAULT '', parent INTEGER, created REAL, started REAL, finished REAL, pid INTEGER DEFAULT 0,
  fp TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_parent ON jobs(parent);
CREATE INDEX IF NOT EXISTS idx_jobs_outdir_status ON jobs(out_dir, status);
CREATE TABLE IF NOT EXISTS edit_head (
  project TEXT PRIMARY KEY, rev INTEGER NOT NULL, head INTEGER NOT NULL,
  plan_fp TEXT                              -- băm plan.json đã thấy lần cuối
);
CREATE TABLE IF NOT EXISTS edit_log (
  project TEXT, seq INTEGER, state TEXT NOT NULL, label TEXT DEFAULT '', ts REAL, PRIMARY KEY(project,seq)
);
CREATE TABLE IF NOT EXISTS drafts (
  project TEXT, name TEXT, state TEXT NOT NULL, updated REAL, PRIMARY KEY(project,name)
);
CREATE TABLE IF NOT EXISTS clip_candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  parent_job_id INTEGER NOT NULL,
  idx INTEGER NOT NULL,
  start REAL NOT NULL,
  end REAL NOT NULL,
  score REAL NOT NULL DEFAULT 0,
  title TEXT NOT NULL DEFAULT '',
  reason TEXT NOT NULL DEFAULT '',
  meta_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  child_job_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_clip_cand_parent ON clip_candidates(parent_job_id, idx);
"""


def _chmod_600(path: Path) -> None:
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except OSError:
        pass


def conn() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            settings.DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                os.chmod(settings.DATA, 0o700)
            except OSError:
                pass
            db_path = settings.DATA / "studio.db"
            c = sqlite3.connect(db_path, check_same_thread=False, timeout=30)
            try:
                c.row_factory = sqlite3.Row
                for attempt in range(6):
                    try:
                        c.execute("PRAGMA busy_timeout=30000")
                        c.execute("PRAGMA foreign_keys=ON")
                        c.execute("PRAGMA journal_mode=WAL")
                        break
                    except sqlite3.OperationalError as e:
                        msg = str(e).lower()
                        if ("locked" in msg or "busy" in msg) and attempt < 5:
                            time.sleep(0.05 * (attempt + 1))
                            continue
                        raise
                c.executescript(SCHEMA)
                _ensure_sched_schema(c)
                _ensure_discover_schema(c)
                _ensure_publish_schema(c)
                _ensure_webhooks_schema(c)
                _ensure_outbox_schema(c)
                _ensure_ai_usage_schema(c)
                cols = {r["name"] for r in c.execute("PRAGMA table_info(jobs)")}
                for col, ddl in (("pid", "pid INTEGER DEFAULT 0"),  # di trú từ bản cũ
                                 ("fp", "fp TEXT")):  # vân tay nguồn (đặt khi ingest xong) để gc biết artifact nào đang dùng
                    if col not in cols:
                        try:
                            c.execute(f"ALTER TABLE jobs ADD COLUMN {ddl}")
                        except sqlite3.OperationalError as e:  # tiến trình khác (Studio/CLI) vừa thêm
                            if "duplicate column name" not in str(e):
                                raise
                if "plan_fp" not in {r["name"] for r in c.execute("PRAGMA table_info(edit_head)")}:
                    try:
                        c.execute("ALTER TABLE edit_head ADD COLUMN plan_fp TEXT")
                    except sqlite3.OperationalError as e:
                        if "duplicate column name" not in str(e):
                            raise
            except BaseException:
                c.close()
                raise
            for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
                _chmod_600(p)
            _conn = c
        return _conn


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """Giao dịch ghi `BEGIN IMMEDIATE`: đọc-so-ghi nguyên tử giữa các luồng và tiến trình (WAL + busy_timeout)."""
    with _lock:
        c = conn()
        if c.in_transaction:
            raise RuntimeError("Không hỗ trợ lồng db.transaction()")
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    d["options"] = json.loads(d["options"] or "{}")
    d["result"] = json.loads(d["result"]) if d["result"] else None
    return d


_UPDATABLE_JOB_COLS = frozenset({
    "kind",
    "source",
    "options",
    "status",
    "stage",
    "marks",
    "progress",
    "title",
    "out_dir",
    "result",
    "error",
    "batch",
    "parent",
    "created",
    "started",
    "finished",
    "pid",
    "fp",
})


def create(kind: str, source: str, options: dict, batch: str = "", parent: int | None = None,
           out_dir: str = "", title: str = "", *, conn: sqlite3.Connection | None = None) -> int:
    opts_json = json.dumps(options, ensure_ascii=False)
    now = time.time()
    if conn is not None:
        cur = conn.execute(
            "INSERT INTO jobs(kind,source,options,batch,parent,out_dir,title,created) VALUES(?,?,?,?,?,?,?,?)",
            (kind, source, opts_json, batch, parent, out_dir, title, now),
        )
        return int(cur.lastrowid)
    with _lock:
        c = globals()["conn"]()
        cur = c.execute(
            "INSERT INTO jobs(kind,source,options,batch,parent,out_dir,title,created) VALUES(?,?,?,?,?,?,?,?)",
            (kind, source, opts_json, batch, parent, out_dir, title, now),
        )
        c.commit()
        return int(cur.lastrowid)


def get(job_id: int) -> dict | None:
    with _lock:
        return _row(conn().execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


def update(job_id: int, **fields: Any) -> None:
    if not fields:
        return
    bad = set(fields) - _UPDATABLE_JOB_COLS
    if bad:
        raise ValueError(f"Cột jobs không hợp lệ để cập nhật: {sorted(bad)}")
    for k in ("options", "result"):
        if k in fields and not isinstance(fields[k], str):
            fields[k] = json.dumps(fields[k], ensure_ascii=False)
    sets = ",".join(f"{k}=?" for k in fields)
    with _lock:
        conn().execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), job_id))
        conn().commit()


def list_jobs(status: list[str] | None = None, kinds: list[str] | None = None, limit: int = 200) -> list[dict]:
    q, args = "SELECT * FROM jobs WHERE 1=1", []
    if status:
        q += f" AND status IN ({','.join('?' * len(status))})"
        args += status
    if kinds:
        q += f" AND kind IN ({','.join('?' * len(kinds))})"
        args += kinds
    q += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    with _lock:
        return [_row(r) for r in conn().execute(q, args).fetchall()]  # type: ignore[misc]


def list_job_snapshots(limit: int = 200) -> list[dict[str, Any]]:
    """Đọc snapshot nhẹ cho SSE/danh sách công khai (không select/giải mã options và result)."""
    with _lock:
        rows = conn().execute(
            "SELECT id, kind, status, stage, marks, progress, title, out_dir, error, "
            "batch, parent, created, started, finished, pid, fp "
            "FROM jobs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    now = time.time()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["elapsed"] = round((d["finished"] or now) - d["started"], 1) if d.get("started") else 0
        out.append(d)
    return out


def queued(limit: int) -> list[dict]:
    with _lock:
        rows = conn().execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id LIMIT ?", (limit,)).fetchall()
        return [_row(r) for r in rows]  # type: ignore[misc]


def delete(job_id: int) -> None:
    with transaction() as c:
        c.execute("DELETE FROM clip_candidates WHERE parent_job_id=?", (int(job_id),))
        c.execute("DELETE FROM jobs WHERE id=?", (int(job_id),))


def claim(job_id: int) -> bool:
    """Chuyển queued -> running nguyên tử; False nếu job đã bị huỷ/đổi trạng thái (tránh ghi đè lệnh huỷ)."""
    with _lock:
        cur = conn().execute("UPDATE jobs SET status='running', started=?, stage='khởi động', marks=0, progress=0 "
                             "WHERE id=? AND status='queued'", (time.time(), job_id))
        conn().commit()
        return cur.rowcount == 1


def out_dir_busy(out_dir: str, exclude: int | None = None) -> bool:
    """Có job nào khác đang chạy trên cùng thư mục kết quả không."""
    if not out_dir:
        return False
    with _lock:
        row = conn().execute("SELECT 1 FROM jobs WHERE out_dir=? AND status='running' AND id!=? LIMIT 1",
                             (out_dir, exclude or -1)).fetchone()
        return row is not None


def pending_job(kind: str, out_dir: str) -> int | None:
    """Job cùng loại, cùng thư mục kết quả đang chờ hoặc đang chạy (để không xếp trùng)."""
    with _lock:
        row = conn().execute("SELECT id FROM jobs WHERE kind=? AND out_dir=? AND status IN ('queued','running') "
                             "ORDER BY id LIMIT 1", (kind, out_dir)).fetchone()
        return int(row["id"]) if row else None


def reset_orphans() -> None:
    """Job đang chạy khi server tắt đột ngột -> kill tiến trình con còn sống rồi đánh dấu lỗi."""
    from .. import platform_compat
    from ..sched import LeaseClient
    from ..webhooks import dispatcher, store as wh_store

    with _lock:
        pids = conn().execute("SELECT id, pid FROM jobs WHERE status='running' AND pid>0").fetchall()
    for r in pids:
        cmd = platform_compat.process_cmdline(r["pid"])
        if "autoclip_vn.studio.runner" in cmd:
            platform_compat.terminate_process_tree(r["pid"], force=(os.name == "nt"))

    now = time.time()
    with transaction() as c:
        orphans = c.execute("SELECT * FROM jobs WHERE status='running' ORDER BY id ASC").fetchall()
        if orphans:
            c.execute(
                "UPDATE jobs SET status='failed', error='Server dừng giữa chừng', finished=? "
                "WHERE status='running'",
                (now,),
            )
            for r in orphans:
                job_dict = _row(r)
                assert job_dict is not None
                job_dict["status"] = "failed"
                job_dict["error"] = "Server dừng giữa chừng"
                job_dict["finished"] = now
                wh_store.enqueue_event(
                    "job.failed",
                    dispatcher.build_job_data(job_dict),
                    conn=c,
                    now=now,
                )
    lc = LeaseClient(settings.DATA / "studio.db")
    try:
        lc.reap()
    finally:
        lc.close()


def record_run(job_id: int | None, stage: str, status: str, cached: bool, seconds: float) -> int:
    now = time.time()
    with _lock:
        cur = conn().execute(
            "INSERT INTO runs(job_id,stage,status,cached,started,finished,seconds) VALUES(?,?,?,?,?,?,?)",
            (job_id, stage, status, 1 if cached else 0, now - seconds, now, seconds))
        conn().commit()
        return int(cur.lastrowid)


def list_runs(job_id: int) -> list[dict]:
    with _lock:
        rows = conn().execute("SELECT * FROM runs WHERE job_id=? ORDER BY id", (job_id,)).fetchall()
        out = [dict(r) for r in rows]
    for d in out:
        d["cached"] = bool(d["cached"])
    return out


def log_path(job_id: int) -> Path:
    d = settings.DATA / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{job_id}.log"


def save_clip_candidates(parent_job_id: int, rows: list[dict]) -> list[dict]:
    with transaction() as c:
        c.execute("DELETE FROM clip_candidates WHERE parent_job_id=?", (int(parent_job_id),))
        for idx, r in enumerate(rows):
            c.execute(
                "INSERT INTO clip_candidates(parent_job_id, idx, start, end, score, title, reason, meta_json, status, child_job_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    int(parent_job_id),
                    int(r.get("idx", idx)),
                    float(r["start"]),
                    float(r["end"]),
                    float(r.get("score") or 0.0),
                    str(r.get("title") or "")[:200],
                    str(r.get("reason") or "")[:400],
                    json.dumps(r.get("meta") or {}, ensure_ascii=False),
                    str(r.get("status") or "pending"),
                    r.get("child_job_id"),
                ),
            )
    return list_clip_candidates(parent_job_id)


def _decode_candidates(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["meta"] = json.loads(d.pop("meta_json") or "{}")
        except ValueError:
            d["meta"] = {}
        out.append(d)
    return out


def list_clip_candidates(parent_job_id: int, *, conn: sqlite3.Connection | None = None) -> list[dict]:
    sql = "SELECT * FROM clip_candidates WHERE parent_job_id=? ORDER BY idx ASC, id ASC"
    if conn is not None:
        rows = conn.execute(sql, (int(parent_job_id),)).fetchall()
    else:
        with _lock:
            rows = globals()["conn"]().execute(sql, (int(parent_job_id),)).fetchall()
    return _decode_candidates(rows)


def list_clip_candidates_with_status(parent_job_id: int) -> list[dict[str, Any]]:
    """Liệt kê ứng viên kèm child_status từ jobs qua LEFT JOIN."""
    with _lock:
        rows = conn().execute(
            "SELECT c.*, j.status AS child_status "
            "FROM clip_candidates c "
            "LEFT JOIN jobs j ON j.id = c.child_job_id "
            "WHERE c.parent_job_id=? "
            "ORDER BY c.idx ASC, c.id ASC",
            (int(parent_job_id),),
        ).fetchall()
    return _decode_candidates(rows)


def claim_clip_candidate(cand_id: int, child_job_id: int, *, conn: sqlite3.Connection | None = None) -> bool:
    """Chiếm ứng viên nguyên tử (pending & child_job_id IS NULL -> queued); trả False nếu đã bị nhận."""
    sql = (
        "UPDATE clip_candidates SET status='queued', child_job_id=? "
        "WHERE id=? AND status='pending' AND child_job_id IS NULL"
    )
    if conn is not None:
        cur = conn.execute(sql, (int(child_job_id), int(cand_id)))
        return bool(cur.rowcount == 1)
    with transaction() as c:
        cur = c.execute(sql, (int(child_job_id), int(cand_id)))
        return bool(cur.rowcount == 1)


def mark_clip_candidate_queued(candidate_id: int, child_job_id: int) -> None:
    with transaction() as c:
        c.execute(
            "UPDATE clip_candidates SET status='queued', child_job_id=? WHERE id=?",
            (int(child_job_id), int(candidate_id)),
        )


def list_child_jobs(parent_job_id: int) -> list[dict]:
    with _lock:
        rows = conn().execute(
            "SELECT * FROM jobs WHERE parent=? ORDER BY id ASC", (int(parent_job_id),)
        ).fetchall()
    return [d for r in rows if (d := _row(r)) is not None]

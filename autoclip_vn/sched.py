"""Bộ lập lịch lease liên tiến trình: mọi tiến trình/CLI cùng xin tài nguyên qua một file SQLite (WAL)."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable

from . import settings
from .res import DIMS, Budget, Res

__all__ = ["Res", "Budget", "read_budget", "LeaseClient", "Lease", "ResourceError", "CancelledError", "SCHEMA"]

POLL = 0.05
REAP_EVERY = 1.0
BUDGET_TTL = 0.25
VRAM_RESERVE_MB = 400
DEFAULT_NVENC = 3
DEFAULT_NET = 4

# DDL dùng chung với studio/db.py (một nơi duy nhất để khỏi lệch).
SCHEMA = """
CREATE TABLE IF NOT EXISTS leases (
  id INTEGER PRIMARY KEY AUTOINCREMENT, pid INTEGER NOT NULL, job_id INTEGER, stage TEXT DEFAULT '',
  gpu_mb INTEGER DEFAULT 0, cpu_threads INTEGER DEFAULT 0, ram_mb INTEGER DEFAULT 0,
  net INTEGER DEFAULT 0, nvenc INTEGER DEFAULT 0, created REAL
);
CREATE TABLE IF NOT EXISTS lease_waiters (
  id INTEGER PRIMARY KEY AUTOINCREMENT, pid INTEGER NOT NULL, job_id INTEGER, stage TEXT DEFAULT '',
  gpu_mb INTEGER DEFAULT 0, cpu_threads INTEGER DEFAULT 0, ram_mb INTEGER DEFAULT 0,
  net INTEGER DEFAULT 0, nvenc INTEGER DEFAULT 0, created REAL
);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER, stage TEXT NOT NULL, status TEXT NOT NULL,
  cached INTEGER DEFAULT 0, started REAL, finished REAL, seconds REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS runs_job ON runs(job_id);
"""


class ResourceError(RuntimeError):
    """Yêu cầu lớn hơn ngân sách tối đa: không bao giờ cấp được."""


class CancelledError(Exception):
    """Đang chờ lease thì bị huỷ."""


def read_budget() -> Budget:
    """Ngân sách toàn cục hiện tại. Không bao giờ ném lỗi: NVML hỏng/thiếu -> gpu_mb=0."""
    gpu_free = gpu_total = 0
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
            gpu_free = max(0, int(info.free) // 2**20 - VRAM_RESERVE_MB)
            gpu_total = max(0, int(info.total) // 2**20 - VRAM_RESERVE_MB)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except BaseException as e:  # noqa: BLE001 - mọi lỗi NVML (kể cả thiếu thư viện) => không có GPU
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        gpu_free = gpu_total = 0
    nvenc = DEFAULT_NVENC
    try:
        cfg = settings.load()
        n = int(cfg.get("nvenc_sessions", 0) or 0)
        if n > 0:
            nvenc = n
    except Exception:
        pass
    try:
        import psutil  # type: ignore

        ram = int(psutil.virtual_memory().available) // 2**20
    except Exception:
        ram = _meminfo_available_mb()
    return Budget(gpu_mb=gpu_free, cpu_threads=max(1, (os.cpu_count() or 2) - 1), ram_mb=ram,
                  net=DEFAULT_NET, nvenc=nvenc, gpu_total_mb=gpu_total)


def _meminfo_available_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 1 << 30  # không rõ -> không giới hạn RAM


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # zombie coi như đã chết
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


class Lease:
    def __init__(self, client: "LeaseClient", lease_id: int, res: Res) -> None:
        self._client, self.id, self.res = client, lease_id, res
        self._released = False
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._client._delete_lease(self.id)

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class LeaseClient:
    def __init__(self, db_path: Path, budget: Callable[[], Budget] = read_budget) -> None:
        self.db_path = Path(db_path)
        self.budget = budget
        self._local = threading.local()
        self._cache: tuple[float, Budget] | None = None
        self._cache_lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._c()  # tạo bảng ngay

    # ---- kết nối riêng cho mỗi (tiến trình, luồng) ----
    def _c(self) -> sqlite3.Connection:
        loc = self._local
        if getattr(loc, "pid", None) != os.getpid() or getattr(loc, "conn", None) is None:
            c = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA busy_timeout=30000")
            c.executescript(SCHEMA)
            loc.conn, loc.pid = c, os.getpid()
        return loc.conn

    def _tx(self, fn: Callable[[sqlite3.Connection], object]) -> object:
        c = self._c()
        c.execute("BEGIN IMMEDIATE")
        try:
            out = fn(c)
            c.execute("COMMIT")
            return out
        except BaseException:
            try:
                c.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    def _budget(self, fresh: bool = False) -> Budget:
        with self._cache_lock:
            now = time.monotonic()
            if fresh or self._cache is None or now - self._cache[0] > BUDGET_TTL:
                self._cache = (now, self.budget())
            return self._cache[1]

    # ---- cấp phát ----
    @staticmethod
    def _check_possible(res: Res, b: Budget) -> None:
        for d in DIMS:
            need = getattr(res, d)
            if need < 0:
                raise ValueError(f"{d} không được âm")
            cap = getattr(b, d)
            if d == "gpu_mb":
                if b.gpu_total_mb < 0:
                    continue  # không rõ tổng VRAM: chỉ chờ (VRAM bị chiếm ngoài có thể giải phóng)
                cap = b.gpu_total_mb
            if need > cap:
                raise ResourceError(f"yêu cầu {d}={need} lớn hơn ngân sách tối đa {cap}")

    def acquire(self, res: Res, *, job_id: int | None, stage: str, timeout: float | None = None,
                cancel: threading.Event | None = None) -> Lease:
        self._check_possible(res, self._budget(fresh=True))
        deadline = None if timeout is None else time.monotonic() + timeout
        pid = os.getpid()
        vals = tuple(getattr(res, d) for d in DIMS)
        wid: int | None = None
        last_reap = time.monotonic()
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise CancelledError("đã huỷ khi chờ tài nguyên")
                b = self._budget()
                self._check_possible(res, b)

                def attempt(c: sqlite3.Connection) -> int | None:
                    nonlocal wid
                    if wid is None:
                        cur = c.execute(
                            "INSERT INTO lease_waiters(pid,job_id,stage,gpu_mb,cpu_threads,ram_mb,net,nvenc,created)"
                            " VALUES(?,?,?,?,?,?,?,?,?)", (pid, job_id, stage, *vals, time.time()))
                        wid = int(cur.lastrowid)
                    used = {d: 0 for d in DIMS}
                    row = c.execute("SELECT COALESCE(SUM(gpu_mb),0) g,COALESCE(SUM(cpu_threads),0) c,"
                                    "COALESCE(SUM(ram_mb),0) r,COALESCE(SUM(net),0) n,COALESCE(SUM(nvenc),0) v "
                                    "FROM leases").fetchone()
                    for d, k in zip(DIMS, ("g", "c", "r", "n", "v")):
                        used[d] = row[k]
                    free = {d: getattr(b, d) - used[d] for d in DIMS}
                    # Thứ tự ưu tiên: job_id thấp trước (NULL cuối), rồi FIFO theo id.
                    ahead = c.execute(
                        "SELECT id,gpu_mb,cpu_threads,ram_mb,net,nvenc FROM lease_waiters "
                        "ORDER BY job_id IS NULL, job_id, id").fetchall()
                    blocked: set[str] = set()  # chiều mà một người chờ đứng trước không đủ -> giữ chỗ cho họ
                    for w in ahead:
                        if w["id"] == wid:
                            break
                        fits = True
                        for d in DIMS:
                            if w[d] > free[d]:
                                fits = False
                                if w[d] > 0:
                                    blocked.add(d)
                        if fits:
                            for d in DIMS:
                                free[d] -= w[d]
                    if any(getattr(res, d) > free[d] or (getattr(res, d) > 0 and d in blocked) for d in DIMS):
                        return None
                    cur = c.execute(
                        "INSERT INTO leases(pid,job_id,stage,gpu_mb,cpu_threads,ram_mb,net,nvenc,created)"
                        " VALUES(?,?,?,?,?,?,?,?,?)", (pid, job_id, stage, *vals, time.time()))
                    c.execute("DELETE FROM lease_waiters WHERE id=?", (wid,))
                    wid = None
                    return int(cur.lastrowid)

                lid = self._tx(attempt)
                if lid is not None:
                    return Lease(self, int(lid), res)  # type: ignore[arg-type]
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise TimeoutError(f"hết thời gian chờ tài nguyên cho {stage!r}")
                if now - last_reap >= REAP_EVERY:
                    self.reap()
                    last_reap = now
                nap = POLL if deadline is None else min(POLL, max(0.0, deadline - now))
                if cancel is not None:
                    if cancel.wait(nap):
                        raise CancelledError("đã huỷ khi chờ tài nguyên")
                else:
                    time.sleep(nap)
        finally:
            if wid is not None:
                try:
                    self._tx(lambda c: c.execute("DELETE FROM lease_waiters WHERE id=?", (wid,)))
                except sqlite3.Error:
                    pass

    def _delete_lease(self, lease_id: int) -> None:
        self._tx(lambda c: c.execute("DELETE FROM leases WHERE id=?", (lease_id,)))

    def reap(self) -> int:
        """Xoá lease (và người chờ) của pid đã chết; trả số lease đã dọn."""
        def run(c: sqlite3.Connection) -> int:
            n = 0
            for r in c.execute("SELECT DISTINCT pid FROM leases").fetchall():
                if not _pid_alive(r["pid"]):
                    n += c.execute("DELETE FROM leases WHERE pid=?", (r["pid"],)).rowcount
            for r in c.execute("SELECT DISTINCT pid FROM lease_waiters").fetchall():
                if not _pid_alive(r["pid"]):
                    c.execute("DELETE FROM lease_waiters WHERE pid=?", (r["pid"],))
            return n

        return int(self._tx(run))  # type: ignore[arg-type]

    def usage(self) -> dict:
        c = self._c()
        held = {d: int(c.execute(f"SELECT COALESCE(SUM({d}),0) FROM leases").fetchone()[0]) for d in DIMS}
        leases = [dict(r) for r in c.execute("SELECT * FROM leases ORDER BY id")]
        waiting = int(c.execute("SELECT COUNT(*) FROM lease_waiters").fetchone()[0])
        b = self._budget(fresh=True)
        return {"held": held, "leases": leases, "waiting": waiting,
                "budget": {d: getattr(b, d) for d in DIMS}}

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
  net INTEGER DEFAULT 0, nvenc INTEGER DEFAULT 0, created REAL, start_time INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS lease_waiters (
  id INTEGER PRIMARY KEY AUTOINCREMENT, pid INTEGER NOT NULL, job_id INTEGER, stage TEXT DEFAULT '',
  gpu_mb INTEGER DEFAULT 0, cpu_threads INTEGER DEFAULT 0, ram_mb INTEGER DEFAULT 0,
  net INTEGER DEFAULT 0, nvenc INTEGER DEFAULT 0, created REAL, start_time INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER, stage TEXT NOT NULL, status TEXT NOT NULL,
  cached INTEGER DEFAULT 0, started REAL, finished REAL, seconds REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS runs_job ON runs(job_id);
"""


def ensure_schema(c: sqlite3.Connection) -> None:
    """Tạo bảng nếu thiếu và di trú bản cũ (thêm start_time; 0 = không rõ -> chỉ so pid)."""
    c.executescript(SCHEMA)
    for t in ("leases", "lease_waiters"):
        if "start_time" not in {r[1] for r in c.execute(f"PRAGMA table_info({t})")}:
            try:
                c.execute(f"ALTER TABLE {t} ADD COLUMN start_time INTEGER DEFAULT 0")
            except sqlite3.OperationalError as e:  # tiến trình khác vừa thêm
                if "duplicate column name" not in str(e):
                    raise


class ResourceError(RuntimeError):
    """Yêu cầu lớn hơn ngân sách tối đa: không bao giờ cấp được."""


class CancelledError(Exception):
    """Đang chờ lease thì bị huỷ."""


def _start_time(pid: int) -> int:
    """Thời điểm tiến trình khởi động (jiffies từ boot trên Linux hoặc epoch*100 qua psutil); 0 nếu không đọc được."""
    try:
        import psutil  # type: ignore

        return max(1, int(psutil.Process(int(pid)).create_time() * 100))
    except Exception:
        pass
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return 0


def _with_descendants(pids: set[int]) -> set[int]:
    if not pids:
        return set()
    try:
        import psutil  # type: ignore

        out = set(pids)
        for pid in pids:
            try:
                for ch in psutil.Process(int(pid)).children(recursive=True):
                    out.add(int(ch.pid))
            except Exception:
                pass
        return out
    except Exception:
        pass
    kids: dict[int, list[int]] = {}
    try:
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    ppid = int((d / "stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    continue
                kids.setdefault(ppid, []).append(int(d.name))
    except OSError:
        return set(pids)
    out, todo = set(pids), list(pids)
    while todo:
        for k in kids.get(todo.pop(), ()):
            if k not in out:
                out.add(k)
                todo.append(k)
    return out


def _nvml_external_mb(pynvml, handle, used_mb: int, held_gpu_mb: int, lease_pids: set[int]) -> int:
    """VRAM do tiến trình KHÔNG thuộc lease chiếm.

    1) Theo từng tiến trình (nvmlDeviceGetComputeRunningProcesses): cộng usedGpuMemory của pid giữ lease
       và con cháu của chúng; external = used - ours. Chỉ dùng khi NVML trả dữ liệu đầy đủ (WSL2 thường trả rỗng).
    2) Dự phòng heuristic: external = max(0, used - tổng gpu_mb đã cấp). Vùng lạc quan: khi stage đã được cấp
       nhưng chưa nạp hết model, used còn nhỏ hơn phần đã cấp nên external bị đánh giá thấp (có thể cấp dư
       cho tới khi stage nạp xong); ngược lại không bao giờ đánh giá cao external.
    """
    try:
        procs = list(pynvml.nvmlDeviceGetComputeRunningProcesses(handle))
        usable = bool(procs) and all(getattr(p, "usedGpuMemory", None) is not None for p in procs)
    except Exception:
        procs, usable = [], False
    if usable:
        ours_pids = _with_descendants(lease_pids)
        ours = sum(int(p.usedGpuMemory) for p in procs if int(p.pid) in ours_pids) // 2**20
        return max(0, used_mb - ours)
    return max(0, used_mb - held_gpu_mb)


_warned_gpu = False
_warn_lock = threading.Lock()


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _warn_no_gpu_once(why: str) -> None:
    """Cảnh báo một lần mỗi tiến trình: torch thấy CUDA nhưng NVML không cho ngân sách GPU (mọi bước GPU sẽ rơi về CPU)."""
    global _warned_gpu
    if _warned_gpu or not _cuda_available():
        return
    with _warn_lock:
        if _warned_gpu:
            return
        _warned_gpu = True
    import sys

    print(f"[warn] Không đọc được VRAM qua NVML ({why}) nên mọi bước GPU sẽ chạy bản CPU. "
          f"Cài nvidia-ml-py (pynvml) để dùng GPU.", file=sys.stderr, flush=True)


def read_budget(held_gpu_mb: int = 0, held_ram_mb: int = 0, lease_pids: set[int] | frozenset[int] = frozenset()
                ) -> Budget:
    """Ngân sách dành cho lease (đã trừ phần ngoài chiếm). Không bao giờ ném lỗi: NVML hỏng/thiếu -> gpu_mb=0.

    held_*/lease_pids: tổng đã cấp và pid đang giữ lease (LeaseClient truyền vào) để không trừ hai lần phần
    tài nguyên mà chính các lease đã thực sự chiếm.
    """
    gpu_cap = gpu_total = 0
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(h)
            total_mb, used_mb = int(info.total) // 2**20, int(info.used) // 2**20
            ext = _nvml_external_mb(pynvml, h, used_mb, held_gpu_mb, set(lease_pids))
            gpu_total = max(0, total_mb - VRAM_RESERVE_MB)
            gpu_cap = max(0, total_mb - ext - VRAM_RESERVE_MB)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except BaseException as e:  # noqa: BLE001 - mọi lỗi NVML (kể cả thiếu thư viện) => không có GPU
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        gpu_cap = gpu_total = 0
        _warn_no_gpu_once(type(e).__name__)
    else:
        if gpu_total == 0:
            _warn_no_gpu_once("tổng VRAM = 0")
    nvenc = DEFAULT_NVENC
    try:
        n = int(settings.load().get("nvenc_sessions", 0) or 0)
        if n > 0:
            nvenc = n
    except Exception:
        pass
    ram_total, ram_avail = _ram_mb()
    if ram_total > 0:
        # Giống VRAM: chỉ trừ phần ngoài chiếm (used - đã cấp), không trừ hai lần phần lease đã dùng.
        ram_ext = max(0, ram_total - ram_avail - held_ram_mb)
        ram_cap = max(0, ram_total - ram_ext)
    else:
        ram_total, ram_cap = -1, 1 << 30
    return Budget(gpu_mb=gpu_cap, cpu_threads=max(1, (os.cpu_count() or 2) - 1), ram_mb=ram_cap,
                  net=DEFAULT_NET, nvenc=nvenc, gpu_total_mb=gpu_total, ram_total_mb=ram_total)


def _ram_mb() -> tuple[int, int]:
    """(tổng, khả dụng) MB; (0,0) nếu không rõ."""
    from . import platform_compat

    return platform_compat.system_ram_mb()


def _pid_alive(pid: int, start_time: int = 0) -> bool:
    """Còn sống thật sự? start_time != 0 và khác thời điểm khởi động hiện tại => pid đã bị dùng lại."""
    from . import platform_compat

    if pid <= 0:
        return False
    if start_time:
        cur = _start_time(pid)
        if cur and cur != start_time:
            return False
    return platform_compat.is_pid_alive(pid)


class Lease:
    def __init__(self, client: "LeaseClient", lease_id: int, res: Res) -> None:
        self._client, self.id, self.res = client, lease_id, res
        self._released = False
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._client._delete_lease(self.id)  # ném lỗi => chưa đánh dấu, gọi lại được
            self._released = True

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        try:
            self.release()
        except Exception:
            if exc_type is None:
                raise  # đang có ngoại lệ gốc thì không che nó


class LeaseClient:
    def __init__(self, db_path: Path, budget: Callable[[], Budget] = read_budget) -> None:
        self.db_path = Path(db_path)
        self.budget = budget
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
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
            for attempt in range(100):  # tạo DB lần đầu từ nhiều tiến trình cùng lúc: đổi journal_mode có thể báo locked ngay
                try:
                    c.execute("PRAGMA journal_mode=WAL")
                    c.execute("PRAGMA busy_timeout=30000")
                    ensure_schema(c)
                    break
                except sqlite3.OperationalError as e:
                    if "locked" not in str(e) or attempt == 99:
                        raise
                    time.sleep(0.1)
            loc.conn, loc.pid = c, os.getpid()
            with self._conns_lock:
                self._conns.append(c)
        return loc.conn

    def close(self) -> None:
        """Đóng toàn bộ kết nối SQLite đã mở bởi LeaseClient này."""
        with self._conns_lock:
            conns = self._conns
            self._conns = []
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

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
                self._cache = (now, self._call_budget())
            return self._cache[1]

    def _call_budget(self) -> Budget:
        if self.budget is read_budget:  # mặc định: cho biết phần lease đã giữ để không trừ hai lần
            c = self._c()
            row = c.execute("SELECT COALESCE(SUM(gpu_mb),0),COALESCE(SUM(ram_mb),0) FROM leases").fetchone()
            pids = {r[0] for r in c.execute("SELECT DISTINCT pid FROM leases")}
            return read_budget(int(row[0]), int(row[1]), pids)
        return self.budget()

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
            elif d == "ram_mb" and b.ram_total_mb >= 0:
                cap = b.ram_total_mb  # RAM khả dụng dao động tạm thời: chỉ tổng RAM mới là trần cứng
            if need > cap:
                raise ResourceError(f"yêu cầu {d}={need} lớn hơn ngân sách tối đa {cap}")

    def acquire(self, res: Res, *, job_id: int | None, stage: str, timeout: float | None = None,
                cancel: threading.Event | None = None) -> Lease:
        """Xin lease. Người gọi nên luôn truyền timeout (timeout=None chờ vô hạn)."""
        self._check_possible(res, self._budget(fresh=True))
        deadline = None if timeout is None else time.monotonic() + timeout
        pid = os.getpid()
        st = _start_time(pid)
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
                            "INSERT INTO lease_waiters(pid,job_id,stage,gpu_mb,cpu_threads,ram_mb,net,nvenc,created,start_time)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?)", (pid, job_id, stage, *vals, time.time(), st))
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
                        "INSERT INTO leases(pid,job_id,stage,gpu_mb,cpu_threads,ram_mb,net,nvenc,created,start_time)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?)", (pid, job_id, stage, *vals, time.time(), st))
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
        """Xoá lease (và người chờ) của tiến trình đã chết/pid bị dùng lại; trả số lease đã dọn."""
        def run(c: sqlite3.Connection) -> int:
            n = 0
            for r in c.execute("SELECT DISTINCT pid,start_time FROM leases").fetchall():
                if not _pid_alive(r["pid"], r["start_time"]):
                    n += c.execute("DELETE FROM leases WHERE pid=? AND start_time=?",
                                   (r["pid"], r["start_time"])).rowcount
            for r in c.execute("SELECT DISTINCT pid,start_time FROM lease_waiters").fetchall():
                if not _pid_alive(r["pid"], r["start_time"]):
                    c.execute("DELETE FROM lease_waiters WHERE pid=? AND start_time=?",
                              (r["pid"], r["start_time"]))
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

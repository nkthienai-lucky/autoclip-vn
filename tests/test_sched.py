import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from autoclip_vn import settings
from autoclip_vn.res import Budget, Res
from autoclip_vn import sched
from autoclip_vn.sched import CancelledError, LeaseClient, ResourceError, read_budget

ROOT = Path(__file__).resolve().parents[1]


def bud(**kw):
    base = dict(gpu_mb=3000, cpu_threads=4, ram_mb=100000, net=4, nvenc=3, gpu_total_mb=3000)
    base.update(kw)
    return lambda: Budget(**base)


CHILD = textwrap.dedent("""
    import sys, time, os
    from pathlib import Path
    from autoclip_vn.res import Budget, Res
    from autoclip_vn.sched import LeaseClient
    db, log, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    c = LeaseClient(Path(db), lambda: Budget(3000, 4, 100000, 4, 3, 3000))
    with c.acquire(Res(gpu_mb=1500), job_id=n, stage="g", timeout=60):
        t0 = time.monotonic()
        time.sleep(0.3)
        t1 = time.monotonic()
    with open(log, "a") as f:
        f.write(f"{t0} {t1} 1500\\n")
""")


def test_two_processes_never_exceed_gpu_budget(tmp_path):
    db, log = tmp_path / "s.db", tmp_path / "log.txt"
    LeaseClient(db, bud())
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, str(db), str(log), str(i)], cwd=ROOT, env=env)
             for i in range(4)]
    for p in procs:
        assert p.wait(timeout=60) == 0
    iv = [tuple(map(float, ln.split())) for ln in log.read_text().splitlines()]
    assert len(iv) == 4
    ev = sorted([(a, 1500) for a, _, _ in iv] + [(b, -1500) for _, b, _ in iv], key=lambda e: (e[0], e[1]))
    cur = peak = 0
    for _, d in ev:
        cur += d
        peak = max(peak, cur)
    assert peak <= 3000
    assert LeaseClient(db, bud()).usage()["held"]["gpu_mb"] == 0


def test_external_vram_consumer_blocks_gpu_stage(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud(gpu_mb=300, gpu_total_mb=8000))
    with pytest.raises(TimeoutError):
        c.acquire(Res(gpu_mb=2000), job_id=1, stage="x", timeout=0.2)
    with c.acquire(Res(cpu_threads=2), job_id=1, stage="y", timeout=0.2) as lease:
        assert lease.res.cpu_threads == 2
    assert c.usage()["waiting"] == 0


def test_reap_dead_pid_lease(tmp_path):
    db = tmp_path / "s.db"
    c = LeaseClient(db, bud(cpu_threads=2))
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    dead = p.pid
    c._c().execute("INSERT INTO leases(pid,job_id,stage,gpu_mb,cpu_threads,ram_mb,net,nvenc,created)"
                   " VALUES(?,?,?,?,?,?,?,?,?)", (dead, 1, "s", 0, 2, 0, 0, 0, time.time()))
    with pytest.raises(TimeoutError):
        c.acquire(Res(cpu_threads=2), job_id=2, stage="a", timeout=0.1)
    assert c.reap() == 1
    c.acquire(Res(cpu_threads=2), job_id=2, stage="a", timeout=0.5).release()
    assert c.reap() == 0


def test_waiting_acquire_reaps_dead_holder(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud(cpu_threads=1))
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    c._c().execute("INSERT INTO leases(pid,job_id,stage,cpu_threads,created) VALUES(?,?,?,?,?)",
                   (p.pid, 1, "s", 1, time.time()))
    t0 = time.monotonic()
    c.acquire(Res(cpu_threads=1), job_id=2, stage="a", timeout=5).release()
    assert time.monotonic() - t0 < 3


def test_request_larger_than_budget_fails_fast(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud())
    for res in (Res(cpu_threads=99), Res(gpu_mb=5000), Res(nvenc=9)):
        t0 = time.monotonic()
        with pytest.raises(ResourceError):
            c.acquire(res, job_id=1, stage="x")
        assert time.monotonic() - t0 < 0.1


def test_cancel_event_aborts_waiting(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud(cpu_threads=1))
    hold = c.acquire(Res(cpu_threads=1), job_id=1, stage="h")
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(CancelledError):
        c.acquire(Res(cpu_threads=1), job_id=2, stage="w", cancel=cancel)
    assert time.monotonic() - t0 <= 0.3
    assert c.usage()["waiting"] == 0
    hold.release()


def test_priority_low_job_id_first(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud(cpu_threads=1))
    hold = c.acquire(Res(cpu_threads=1), job_id=0, stage="h")
    order: list[int] = []

    def run(job):
        with c.acquire(Res(cpu_threads=1), job_id=job, stage="w", timeout=10):
            order.append(job)
            time.sleep(0.05)

    ts = []
    for job in (9, 5, 7):  # đến theo thứ tự 9,5,7 -> phải chạy 5,7,9
        t = threading.Thread(target=run, args=(job,))
        t.start()
        ts.append(t)
        time.sleep(0.1)
    hold.release()
    for t in ts:
        t.join(10)
    assert order == [5, 7, 9]


def test_big_waiter_not_starved_by_small_ones(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud(cpu_threads=2))
    h1 = c.acquire(Res(cpu_threads=1), job_id=1, stage="h")
    got: list[str] = []

    def big():
        with c.acquire(Res(cpu_threads=2), job_id=2, stage="big", timeout=10):
            got.append("big")

    t = threading.Thread(target=big)
    t.start()
    time.sleep(0.15)
    with pytest.raises(TimeoutError):  # nhỏ đến sau không được chen ngang người chờ lớn
        c.acquire(Res(cpu_threads=1), job_id=3, stage="small", timeout=0.2)
    h1.release()
    t.join(10)
    assert got == ["big"]


def test_lease_context_manager_and_idempotent_release(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud())
    with c.acquire(Res(cpu_threads=2), job_id=1, stage="x") as lease:
        assert c.usage()["held"]["cpu_threads"] == 2
    lease.release()
    assert c.usage()["held"]["cpu_threads"] == 0


def test_read_budget_never_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setitem(sys.modules, "pynvml", None)  # import -> ImportError
    b = read_budget()
    assert b.gpu_mb == 0 and b.net == 4 and b.cpu_threads >= 1 and b.nvenc == 3

    class Boom:
        def nvmlInit(self):
            raise RuntimeError("no driver")

    monkeypatch.setitem(sys.modules, "pynvml", Boom())
    assert read_budget().gpu_mb == 0


def test_read_budget_nvml_free_minus_reserve(monkeypatch):
    class Info:
        free, total, used = 5000 * 2**20, 8000 * 2**20, 3000 * 2**20

    class Fake:
        nvmlInit = staticmethod(lambda: None)
        nvmlShutdown = staticmethod(lambda: None)
        nvmlDeviceGetHandleByIndex = staticmethod(lambda i: object())
        nvmlDeviceGetMemoryInfo = staticmethod(lambda h: Info())
        nvmlDeviceGetComputeRunningProcesses = staticmethod(lambda h: [])

    monkeypatch.setitem(sys.modules, "pynvml", Fake())
    b = read_budget()
    assert b.gpu_mb == 4600 and b.gpu_total_mb == 7600


def test_read_budget_nvenc_override(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    settings.save({"nvenc_sessions": 5})
    assert read_budget().nvenc == 5


def test_runs_table_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    from autoclip_vn.studio import db

    monkeypatch.setattr(db, "_conn", None)
    rid = db.record_run(7, "stt", "done", True, 1.5)
    db.record_run(8, "x", "failed", False, 0.1)
    runs = db.list_runs(7)
    assert [r["id"] for r in runs] == [rid] and runs[0]["cached"] is True
    assert runs[0]["seconds"] == 1.5 and runs[0]["stage"] == "stt" and runs[0]["finished"] >= runs[0]["started"]
    db._conn.close()
    monkeypatch.setattr(db, "_conn", None)


class FakeNvml:
    """NVML mô phỏng: used = phần ngoài chiếm + phần các lease đã nạp thật."""

    def __init__(self, total_mb=8000, external_mb=0, loaded_mb=0, procs=()):
        self.total, self.external, self.loaded, self.procs = total_mb, external_mb, loaded_mb, list(procs)

    def nvmlInit(self): pass
    def nvmlShutdown(self): pass
    def nvmlDeviceGetHandleByIndex(self, i): return object()

    def nvmlDeviceGetMemoryInfo(self, h):
        used = (self.external + self.loaded) * 2**20
        return type("I", (), {"total": self.total * 2**20, "used": used, "free": self.total * 2**20 - used})()

    def nvmlDeviceGetComputeRunningProcesses(self, h): return self.procs


def test_vram_not_double_counted_when_lease_loaded(tmp_path, monkeypatch):
    nv = FakeNvml(total_mb=8000)
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(sched, "_ram_mb", lambda: (0, 0))
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    c = LeaseClient(tmp_path / "s.db")  # budget mặc định = read_budget
    a = c.acquire(Res(gpu_mb=3000, cpu_threads=0), job_id=1, stage="a", timeout=1)
    nv.loaded = 3000  # stage A đã nạp model: NVML free giảm đúng bằng phần đã cấp
    c._cache = None
    b = c.acquire(Res(gpu_mb=3000, cpu_threads=0), job_id=2, stage="b", timeout=0.5)  # thật sự còn đủ
    b.release()
    # nay có consumer ngoài chiếm 5000 + A thật dùng 1500 -> chỉ còn 2600 cho lease, B(3000) phải bị chặn
    a.release()
    nv.external, nv.loaded = 5000, 0
    c._cache = None
    a2 = c.acquire(Res(gpu_mb=1500, cpu_threads=0), job_id=1, stage="a", timeout=1)
    nv.loaded = 1500  # A2 nạp model xong
    c._cache = None
    with pytest.raises(TimeoutError):
        c.acquire(Res(gpu_mb=3000, cpu_threads=0), job_id=2, stage="b", timeout=0.3)
    c.acquire(Res(gpu_mb=1000, cpu_threads=0), job_id=2, stage="c", timeout=0.5).release()
    a2.release()


def test_vram_per_process_path(monkeypatch):
    proc = lambda pid, mb: type("P", (), {"pid": pid, "usedGpuMemory": mb * 2**20})()  # noqa: E731
    nv = FakeNvml(total_mb=8000, external_mb=5000, loaded_mb=3000,
                  procs=[proc(os.getpid(), 3000), proc(2**22 + 5, 5000)])
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(sched, "_ram_mb", lambda: (0, 0))
    # lease khai 1000 nhưng tiến trình thật dùng 3000: theo từng tiến trình external=5000 -> cap=2600 (heuristic cho 600)
    assert read_budget(1000, 0, {os.getpid()}).gpu_mb == 2600
    # NVML không trả dữ liệu từng tiến trình (WSL2) -> heuristic: external = 8000-1000
    nv.procs = []
    assert read_budget(3000, 0, {os.getpid()}).gpu_mb == 8000 - 5000 - 400


def test_ram_dip_waits_not_resource_error(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud(ram_mb=50, ram_total_mb=1000))
    with pytest.raises(TimeoutError):
        c.acquire(Res(ram_mb=500), job_id=1, stage="x", timeout=0.2)
    c2 = LeaseClient(tmp_path / "t.db", bud(ram_mb=50, ram_total_mb=300))
    with pytest.raises(ResourceError):
        c2.acquire(Res(ram_mb=500), job_id=1, stage="x", timeout=0.2)


def test_ram_budget_excludes_own_leases(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setattr(sched, "_ram_mb", lambda: (16000, 4000))
    b = read_budget(0, 2000, frozenset())
    assert b.ram_total_mb == 16000 and b.ram_mb == 16000 - (16000 - 4000 - 2000)


def test_pid_reuse_start_time_mismatch_is_reaped(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud())
    me = os.getpid()
    cx = c._c()
    cx.execute("INSERT INTO leases(pid,job_id,stage,cpu_threads,created,start_time) VALUES(?,?,?,?,?,?)",
               (me, 1, "dead", 1, time.time(), 1))
    cx.execute("INSERT INTO lease_waiters(pid,job_id,stage,cpu_threads,created,start_time) VALUES(?,?,?,?,?,?)",
               (me, 1, "dead", 1, time.time(), 1))
    assert c.reap() == 1
    assert c.usage()["waiting"] == 0
    with c.acquire(Res(cpu_threads=1), job_id=1, stage="live", timeout=1):  # start_time thật khớp -> không bị dọn
        assert c.reap() == 0
        assert len(c.usage()["leases"]) == 1


def test_old_schema_migrated(tmp_path):
    import sqlite3

    db = tmp_path / "s.db"
    k = sqlite3.connect(db)
    k.execute("CREATE TABLE leases (id INTEGER PRIMARY KEY AUTOINCREMENT, pid INTEGER NOT NULL, job_id INTEGER,"
              " stage TEXT, gpu_mb INTEGER, cpu_threads INTEGER, ram_mb INTEGER, net INTEGER, nvenc INTEGER, created REAL)")
    k.commit(); k.close()
    LeaseClient(db, bud()).acquire(Res(), job_id=1, stage="x", timeout=1).release()


def test_release_failure_keeps_lease_releasable(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud())
    lease = c.acquire(Res(cpu_threads=1), job_id=1, stage="x")
    real = c._delete_lease
    calls = []

    def flaky(i):
        calls.append(i)
        if len(calls) == 1:
            raise sqlite3_error()
        real(i)

    import sqlite3
    sqlite3_error = sqlite3.OperationalError
    c._delete_lease = flaky
    with pytest.raises(sqlite3.OperationalError):
        lease.release()
    assert c.usage()["held"]["cpu_threads"] == 1
    lease.release()
    assert c.usage()["held"]["cpu_threads"] == 0


def test_exit_does_not_mask_original_exception(tmp_path):
    c = LeaseClient(tmp_path / "s.db", bud())

    def boom(i):
        raise RuntimeError("release failed")

    with pytest.raises(ValueError):
        with c.acquire(Res(cpu_threads=1), job_id=1, stage="x") as lease:
            c._delete_lease = boom
            raise ValueError("orig")
    del c._delete_lease
    lease.release()


def test_nvml_unavailable_warns_once(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setattr(sched, "_cuda_available", lambda: True)
    monkeypatch.setattr(sched, "_warned_gpu", False)
    read_budget()
    read_budget()
    err = capsys.readouterr().err
    assert err.count("NVML") == 1 and "nvidia-ml-py" in err


def test_no_warning_without_cuda(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setattr(sched, "_cuda_available", lambda: False)
    monkeypatch.setattr(sched, "_warned_gpu", False)
    read_budget()
    assert capsys.readouterr().err == ""


def test_warning_flag_is_thread_safe(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setattr(sched, "_cuda_available", lambda: True)
    monkeypatch.setattr(sched, "_warned_gpu", False)
    ths = [threading.Thread(target=read_budget) for _ in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert capsys.readouterr().err.count("NVML") == 1


def test_ensure_schema_reraises_non_duplicate_operational_error():
    import sqlite3

    class FakeConn:
        def executescript(self, sql):
            pass

        def execute(self, sql):
            if sql.startswith("PRAGMA"):
                return []
            raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        sched.ensure_schema(FakeConn())  # type: ignore[arg-type]

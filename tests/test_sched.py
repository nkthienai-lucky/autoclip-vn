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
    assert peak == 3000  # có song song thật, không tuần tự hoá thừa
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


def test_read_budget_never_raises(monkeypatch):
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
        free, total = 5000 * 2**20, 8000 * 2**20

    class Fake:
        nvmlInit = staticmethod(lambda: None)
        nvmlShutdown = staticmethod(lambda: None)
        nvmlDeviceGetHandleByIndex = staticmethod(lambda i: object())
        nvmlDeviceGetMemoryInfo = staticmethod(lambda h: Info())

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

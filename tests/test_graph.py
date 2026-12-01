import threading
import time

import pytest

from autoclip_vn import graph as G
from autoclip_vn.graph import Ctx, Graph, Stage
from autoclip_vn.res import Budget, Res
from autoclip_vn.sched import CancelledError, LeaseClient
from autoclip_vn.trace import Tracer


@pytest.fixture
def runs(monkeypatch):
    rec = []
    monkeypatch.setattr(G.db, "record_run", lambda *a: rec.append(a) or 1)
    return rec


def client(tmp_path, **kw):
    base = dict(gpu_mb=3000, cpu_threads=8, ram_mb=100000, net=4, nvenc=3, gpu_total_mb=3000)
    base.update(kw)
    return LeaseClient(tmp_path / "l.db", lambda: Budget(**base))


def test_independent_stages_overlap(tmp_path, runs):
    bar = threading.Barrier(2, timeout=5)
    order = []

    def a(c): bar.wait(); order.append("a"); return 1
    def b(c): bar.wait(); order.append("b"); return 2
    def d(c): order.append("d"); return c.results["a"] + c.results["b"]

    g = Graph([Stage("a", a), Stage("b", b), Stage("d", d, deps=("a", "b"))])
    out = g.run(Ctx(job_id=1), client(tmp_path), Tracer())
    assert out == {"a": 1, "b": 2, "d": 3}
    assert order[-1] == "d"
    assert {r[1] for r in runs} == {"a", "b", "d"}


def test_cycle_dup_and_missing_dep_rejected():
    f = lambda c: None
    with pytest.raises(ValueError, match="vòng"):
        Graph([Stage("a", f, deps=("b",)), Stage("b", f, deps=("a",))])
    with pytest.raises(ValueError, match="không tồn tại"):
        Graph([Stage("a", f, deps=("zz",))])
    with pytest.raises(ValueError, match="trùng"):
        Graph([Stage("a", f), Stage("a", f)])


def test_gpu_stage_falls_back_to_cpu_when_vram_busy(tmp_path, runs):
    calls = []
    s = Stage("g", lambda c: calls.append("gpu"), res=Res(gpu_mb=1000),
              cpu_fallback=lambda c: calls.append("cpu") or "x", cpu_res=Res(cpu_threads=2))
    out = Graph([s]).run(Ctx(), client(tmp_path, gpu_mb=0, gpu_total_mb=0), Tracer(), gpu_wait_s=0.2)
    assert calls == ["cpu"] and out["g"] == "x"


def test_gpu_timeout_falls_back_when_busy_not_impossible(tmp_path, runs):
    lc = client(tmp_path)
    calls = []
    s = Stage("g", lambda c: calls.append("gpu"), res=Res(gpu_mb=2000),
              cpu_fallback=lambda c: calls.append("cpu"))
    with lc.acquire(Res(gpu_mb=2000), job_id=0, stage="hog", timeout=1):
        Graph([s]).run(Ctx(), lc, Tracer(), gpu_wait_s=0.2, gpu_max_wait_s=0.5)  # chờ có giới hạn rồi mới rơi về CPU
    assert calls == ["cpu"]


def test_gpu_without_fallback_reraises(tmp_path, runs):
    s = Stage("g", lambda c: None, res=Res(gpu_mb=1000))
    from autoclip_vn.sched import ResourceError
    with pytest.raises(ResourceError):
        Graph([s]).run(Ctx(), client(tmp_path, gpu_mb=0, gpu_total_mb=0), Tracer())


def test_failure_cancels_pending_and_reraises(tmp_path, runs):
    lc = client(tmp_path)
    ran = []

    class Boom(Exception):
        pass

    def b(c): raise Boom("b")
    def cc(c): ran.append("c")

    g = Graph([Stage("b", b, res=Res(cpu_threads=2)), Stage("c", cc, deps=("b",))])
    with pytest.raises(Boom):
        g.run(Ctx(job_id=3), lc, Tracer())
    assert ran == []
    assert lc.usage()["held"]["cpu_threads"] == 0
    assert [(r[1], r[2]) for r in runs] == [("b", "error")]


def test_failure_lets_running_sibling_observe_cancel(tmp_path, runs):
    lc = client(tmp_path)
    started = threading.Event()
    seen = []

    def slow(c):
        started.set()
        seen.append(c.cancel.wait(5))

    def bad(c):
        assert started.wait(5)
        raise KeyError("x")

    with pytest.raises(KeyError):
        Graph([Stage("slow", slow), Stage("bad", bad)]).run(Ctx(), lc, Tracer())
    assert seen == [True]
    assert lc.usage()["held"]["cpu_threads"] == 0


def test_cancel_event_stops_new_stages(tmp_path, runs):
    ctx = Ctx()
    ran = []

    def a(c): ran.append("a"); c.cancel.set()
    g = Graph([Stage("a", a), Stage("b", lambda c: ran.append("b"), deps=("a",))])
    with pytest.raises(CancelledError):
        g.run(ctx, client(tmp_path), Tracer())
    assert ran == ["a"]


def test_cached_recorded_and_tracer_propagates(tmp_path, runs):
    from autoclip_vn import trace
    t = Tracer()
    seen = []

    def a(c): trace.current().cached("a"); seen.append(trace.current() is t)
    def b(c): c.cached.add("b")
    def d(c): seen.append(trace.current() is t)

    with trace.run() as _:
        trace.use(t)
        Graph([Stage("a", a), Stage("b", b), Stage("d", d)]).run(Ctx(job_id=1), client(tmp_path), t)
    assert seen == [True, True] or seen.count(True) == 2
    cached = {r[1]: r[3] for r in runs}
    assert cached == {"a": True, "b": True, "d": False}


def test_max_parallel_respected(tmp_path, runs):
    cur = [0]; peak = [0]; lk = threading.Lock()

    def f(c):
        with lk:
            cur[0] += 1; peak[0] = max(peak[0], cur[0])
        time.sleep(0.05)
        with lk:
            cur[0] -= 1

    Graph([Stage(f"s{i}", f) for i in range(6)]).run(Ctx(), client(tmp_path), Tracer(), max_parallel=2)
    assert peak[0] == 2


def test_sibling_cancelled_recorded_as_cancelled_not_error(tmp_path, runs):
    started = threading.Event()

    def slow(c):
        started.set()
        c.cancel.wait(5)
        raise CancelledError("sibling failed")

    def bad(c):
        assert started.wait(5)
        raise KeyError("x")

    with pytest.raises(KeyError):
        Graph([Stage("slow", slow), Stage("bad", bad)]).run(Ctx(), client(tmp_path), Tracer())
    assert {r[1]: r[2] for r in runs} == {"slow": "cancelled", "bad": "error"}


def test_abnormal_scheduler_exit_sets_cancel_before_shutdown(tmp_path, runs, monkeypatch):
    ctx = Ctx()
    seen = []
    started = threading.Event()

    def worker(c):
        started.set()
        seen.append(c.cancel.wait(5))

    real_wait = G.wait

    def boom(*a, **kw):
        assert started.wait(5)
        raise KeyboardInterrupt

    monkeypatch.setattr(G, "wait", boom)
    with pytest.raises(KeyboardInterrupt):
        Graph([Stage("w", worker)]).run(ctx, client(tmp_path), Tracer())
    assert seen == [True] and ctx.cancel.is_set()
    monkeypatch.setattr(G, "wait", real_wait)


def test_dynamic_res_decides_at_run_time(tmp_path, runs):
    calls = []
    s = Stage("g", lambda c: calls.append("gpu"), res=lambda c: Res(cpu_threads=1) if c.opts == "cached" else Res(gpu_mb=1000),
              cpu_fallback=lambda c: calls.append("cpu"), cpu_res=Res(cpu_threads=2))
    Graph([s]).run(Ctx(opts="cached"), client(tmp_path, gpu_mb=0, gpu_total_mb=0), Tracer(), gpu_wait_s=0.2)
    assert calls == ["gpu"]  # không xin GPU nên không phải chờ rồi rơi về CPU


def test_fallback_logs_one_line(tmp_path, runs, capsys):
    s = Stage("vocals", lambda c: None, res=Res(gpu_mb=1000), cpu_fallback=lambda c: None)
    Graph([s]).run(Ctx(), client(tmp_path, gpu_mb=0, gpu_total_mb=0), Tracer())
    out = capsys.readouterr().out
    assert out.count("[fallback] vocals -> CPU (") == 1


def test_waiter_waits_for_sibling_gpu_lease_then_gets_gpu(tmp_path, runs, capsys):
    lc = client(tmp_path)
    calls = []
    s = Stage("w", lambda c: calls.append("gpu"), res=Res(gpu_mb=2000), cpu_fallback=lambda c: calls.append("cpu"))
    hog = lc.acquire(Res(gpu_mb=2000), job_id=0, stage="sibling", timeout=1)
    threading.Timer(0.8, hog.release).start()
    t0 = time.monotonic()
    Graph([s]).run(Ctx(), lc, Tracer(), gpu_wait_s=0.2, gpu_max_wait_s=5)
    assert calls == ["gpu"] and time.monotonic() - t0 >= 0.7  # chờ qua nhiều lát 0.2s, không rơi về CPU
    assert "[fallback]" not in capsys.readouterr().out


def test_wait_is_bounded_when_sibling_holds_too_long(tmp_path, runs):
    lc = client(tmp_path)
    calls = []
    s = Stage("w", lambda c: calls.append("gpu"), res=Res(gpu_mb=2000), cpu_fallback=lambda c: calls.append("cpu"))
    with lc.acquire(Res(gpu_mb=2000), job_id=0, stage="sibling", timeout=1):
        t0 = time.monotonic()
        Graph([s]).run(Ctx(), lc, Tracer(), gpu_wait_s=0.2, gpu_max_wait_s=0.6)
    assert calls == ["cpu"] and 0.5 <= time.monotonic() - t0 < 3


def test_no_gpu_holder_means_external_consumer_so_fast_fallback(tmp_path, runs):
    lc = client(tmp_path, gpu_mb=500)  # VRAM thiếu nhưng không lease nào giữ: người ngoài chiếm
    calls = []
    s = Stage("w", lambda c: calls.append("gpu"), res=Res(gpu_mb=2000), cpu_fallback=lambda c: calls.append("cpu"))
    t0 = time.monotonic()
    Graph([s]).run(Ctx(), lc, Tracer(), gpu_wait_s=0.2, gpu_max_wait_s=30)
    assert calls == ["cpu"] and time.monotonic() - t0 < 3


def _fake_nvml_and_torch(monkeypatch, state):
    import sys
    import types

    nv = types.SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None, nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(
            total=8000 * 2**20, used=(300 + state["leftover"] + state["running"]) * 2**20),
        nvmlDeviceGetComputeRunningProcesses=lambda h: [])  # WSL: không có dữ liệu theo tiến trình
    cuda = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
                                 empty_cache=lambda: state.update(leftover=0) or state.__setitem__("emptied", state["emptied"] + 1))
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


def _two_gpu_stages(state, seen):
    def first(c):
        state["running"] = 2500
        state["leftover"] = 3000  # allocator giữ lại sau khi bước xong
        state["running"] = 0
        return 1

    def second(c):
        seen.append("gpu")

    return Graph([Stage("first", first, res=Res(gpu_mb=2500), cpu_fallback=lambda c: None),
                  Stage("second", second, deps=("first",), res=Res(gpu_mb=5000),
                        cpu_fallback=lambda c: seen.append("cpu"))])


def test_finished_stage_cache_is_freed_so_not_seen_as_external(tmp_path, runs, monkeypatch):
    state = {"leftover": 0, "running": 0, "emptied": 0}
    _fake_nvml_and_torch(monkeypatch, state)
    seen = []
    lc = LeaseClient(tmp_path / "l.db")  # ngân sách thật từ NVML giả
    _two_gpu_stages(state, seen).run(Ctx(), lc, Tracer(), gpu_wait_s=0.3, gpu_max_wait_s=0.3)
    assert seen == ["gpu"] and state["emptied"] >= 1


def test_without_cache_cleanup_leftover_is_misread_as_external(tmp_path, runs, monkeypatch):
    """Tái hiện lỗi cũ: bỏ dọn cache thì phần allocator còn lại bị coi là người ngoài và bước sau rơi về CPU."""
    state = {"leftover": 0, "running": 0, "emptied": 0}
    _fake_nvml_and_torch(monkeypatch, state)
    monkeypatch.setattr(G, "_free_gpu_cache", lambda: None)
    seen = []
    lc = LeaseClient(tmp_path / "l.db")
    _two_gpu_stages(state, seen).run(Ctx(), lc, Tracer(), gpu_wait_s=0.3, gpu_max_wait_s=0.3)
    assert seen == ["cpu"]

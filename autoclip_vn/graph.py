"""Thực thi đồ thị bước song song, nhận biết tài nguyên (lease qua LeaseClient).

Quy tắc GPU -> CPU (bước có cpu_fallback và xin gpu_mb > 0):
  1. Xin lease theo lát gpu_wait_s. Hết lát mà VRAM vẫn thiếu:
     - nếu CÒN lease GPU đang được giữ (bước anh em / job khác): đây là chờ hợp lệ, tiếp tục chờ tới gpu_max_wait_s;
     - nếu KHÔNG ai giữ lease GPU (VRAM bị tiến trình ngoài chiếm) hoặc quá gpu_max_wait_s: rơi về bản CPU
       và ghi một dòng "[fallback] <bước> -> CPU (<lý do>)".
  2. ResourceError (yêu cầu vượt tổng VRAM) rơi về CPU ngay.
  3. Bước chạy GPU xong luôn gc.collect() + torch.cuda.empty_cache() TRƯỚC khi nhả lease, để vùng đệm của
     allocator không bị bộ lập lịch (đọc NVML tổng, không theo tiến trình trên WSL) coi là "người ngoài" chiếm VRAM.
"""

from __future__ import annotations

import gc
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import trace
from .res import Res
from .sched import CancelledError, LeaseClient, ResourceError
from .store import Store
from .studio import db
from .threads import bind_stage_cap
from .trace import StageEvent, Tracer

__all__ = ["Ctx", "Stage", "Graph"]


@dataclass
class Ctx:
    results: dict[str, Any] = field(default_factory=dict)
    opts: Any = None
    source: str = ""
    single_pass: bool = False  # nội bộ: lấy mẫu một lượt cho cắt cảnh+mặt (opt-in)
    store: Store | None = None
    work: Path = Path(".")
    out_dir: Path = Path(".")
    cancel: threading.Event = field(default_factory=threading.Event)
    source_fp: str = ""
    threads: int = 1
    job_id: int | None = None
    cached: set[str] = field(default_factory=set)  # bước tự báo đã dùng cache


@dataclass
class Stage:
    name: str
    fn: Callable[[Ctx], Any]
    deps: tuple[str, ...] = ()
    res: Res | Callable[[Ctx], Res] = Res()  # callable: quyết định lúc chạy (vd cache đã có thì không cần GPU)
    cpu_fallback: Callable[[Ctx], Any] | None = None
    cpu_res: Res = Res()


def _free_gpu_cache() -> None:
    """Trả vùng đệm CUDA của bước vừa xong (không import torch nếu chưa ai nạp)."""
    try:
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001  dọn dẹp không được làm hỏng bước
        pass


def _acquire(leases: LeaseClient, res: Res, ctx: Ctx, s: Stage, gpu_wait_s: float, gpu_max_wait_s: float):
    if not (res.gpu_mb > 0 and s.cpu_fallback):
        return leases.acquire(res, job_id=ctx.job_id, stage=s.name, cancel=ctx.cancel, timeout=None)
    deadline = time.monotonic() + gpu_max_wait_s
    while True:
        try:
            return leases.acquire(res, job_id=ctx.job_id, stage=s.name, cancel=ctx.cancel, timeout=gpu_wait_s)
        except TimeoutError:
            held = leases.usage()["held"]["gpu_mb"]
            if held <= 0 or time.monotonic() >= deadline:
                raise  # không ai giữ GPU (người ngoài chiếm) hoặc chờ quá lâu


class Graph:
    def __init__(self, stages: list[Stage]) -> None:
        self.stages: dict[str, Stage] = {}
        for s in stages:
            if s.name in self.stages:
                raise ValueError(f"trùng tên bước: {s.name!r}")
            self.stages[s.name] = s
        for s in stages:
            for d in s.deps:
                if d not in self.stages:
                    raise ValueError(f"bước {s.name!r} phụ thuộc bước không tồn tại: {d!r}")
        # Kahn: phát hiện vòng
        indeg = {n: len(s.deps) for n, s in self.stages.items()}
        todo = [n for n, k in indeg.items() if k == 0]
        seen = 0
        while todo:
            n = todo.pop()
            seen += 1
            for m, s in self.stages.items():
                if n in s.deps:
                    indeg[m] -= 1
                    if indeg[m] == 0:
                        todo.append(m)
        if seen != len(self.stages):
            cyc = sorted(n for n, k in indeg.items() if k > 0)
            raise ValueError(f"đồ thị có vòng phụ thuộc quanh: {cyc}")

    def run(self, ctx: Ctx, leases: LeaseClient, tracer: Tracer, max_parallel: int = 4,
            gpu_wait_s: float = 5.0, gpu_max_wait_s: float = 120.0) -> dict[str, Any]:
        cached_seen: set[str] = set()
        cached_lock = threading.Lock()
        orig_sink = tracer.sink

        def sink(ev: StageEvent) -> None:
            if ev.status == "cached":
                with cached_lock:
                    cached_seen.add(ev.name)
            if orig_sink is not None:
                orig_sink(ev)

        def execute(s: Stage) -> Any:
            t0 = time.perf_counter()
            status = "done"
            try:
                fn, res = s.fn, (s.res(ctx) if callable(s.res) else s.res)
                lease = None
                try:
                    try:
                        lease = _acquire(leases, res, ctx, s, gpu_wait_s, gpu_max_wait_s)
                    except (TimeoutError, ResourceError) as e:
                        if res.gpu_mb <= 0 or s.cpu_fallback is None:
                            raise
                        reason = "hết thời gian chờ VRAM" if isinstance(e, TimeoutError) else str(e)
                        print(f"[fallback] {s.name} -> CPU ({reason})", flush=True)  # vào log của job
                        fn, res = s.cpu_fallback, s.cpu_res
                        lease = leases.acquire(res, job_id=ctx.job_id, stage=s.name, cancel=ctx.cancel)
                    if ctx.cancel.is_set():
                        raise CancelledError("đã huỷ")
                    if res.cpu_threads > 0:
                        with bind_stage_cap(res.cpu_threads):
                            return fn(ctx)
                    return fn(ctx)
                finally:
                    if lease is not None:
                        if res.gpu_mb > 0:
                            _free_gpu_cache()
                        lease.release()
            except BaseException as e:
                # Bị huỷ (do bước anh em lỗi hoặc người dùng) khác với lỗi của chính bước này.
                status = "cancelled" if isinstance(e, CancelledError) and ctx.cancel.is_set() else "error"
                raise
            finally:
                dt = round(time.perf_counter() - t0, 3)
                with cached_lock:
                    was_cached = s.name in cached_seen or s.name in ctx.cached
                try:
                    db.record_run(ctx.job_id, s.name, status, was_cached, dt)
                except Exception:
                    pass  # ghi lịch sử không được làm hỏng bước

        tracer.sink = sink
        first_exc: BaseException | None = None
        done: set[str] = set()
        running: dict[Future, str] = {}
        started: set[str] = set()
        pool = ThreadPoolExecutor(max_workers=max(1, max_parallel), thread_name_prefix="graph")
        clean = False
        try:
            while True:
                if first_exc is None and not ctx.cancel.is_set():
                    for n, s in self.stages.items():
                        if len(running) >= max(1, max_parallel):
                            break
                        if n in started or not all(d in done for d in s.deps):
                            continue
                        started.add(n)
                        fut = pool.submit(trace.bind(execute), s)  # bind riêng cho từng lần nộp
                        running[fut] = n
                if not running:
                    clean = True
                    break
                fin, _ = wait(list(running), timeout=0.1, return_when=FIRST_COMPLETED)
                for f in fin:
                    n = running.pop(f)
                    try:
                        ctx.results[n] = f.result()
                        done.add(n)
                    except BaseException as e:  # noqa: BLE001
                        if first_exc is None:
                            first_exc = e
                            ctx.cancel.set()
        finally:
            if not clean or first_exc is not None:  # thoát bất thường (Ctrl-C, lỗi nội bộ): báo các bước đang chạy dừng
                ctx.cancel.set()
            pool.shutdown(wait=True)
            tracer.sink = orig_sink
        if first_exc is not None:
            raise first_exc
        if len(done) != len(self.stages):
            raise CancelledError("đã huỷ trước khi chạy hết các bước")
        return ctx.results

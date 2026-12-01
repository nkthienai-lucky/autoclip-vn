"""Theo dõi giai đoạn theo từng lần chạy (thay Timer/TIMER/ON_STAGE toàn cục): mỗi thread/job một Tracer."""

from __future__ import annotations

import contextvars
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterator, Literal, NamedTuple


class StageEvent(NamedTuple):
    name: str
    status: Literal["start", "done", "cached", "error"]
    seconds: float


class Tracer:
    def __init__(self, sink: Callable[[StageEvent], None] | None = None, plan: list[str] | None = None) -> None:
        self.sink = sink
        self.plan = list(plan) if plan else []
        self.timings: dict[str, float] = {}
        self._done: set[str] = set()
        self._lock = threading.Lock()

    def _emit(self, ev: StageEvent) -> None:
        if self.sink is not None:
            self.sink(ev)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self._emit(StageEvent(name, "start", 0.0))
        t0 = time.perf_counter()
        try:
            yield
        except BaseException:
            self._emit(StageEvent(name, "error", round(time.perf_counter() - t0, 2)))
            raise
        dt = time.perf_counter() - t0
        with self._lock:
            self.timings[name] = round(self.timings.get(name, 0.0) + dt, 2)
            self._done.add(name)
            total = self.timings[name]
        self._emit(StageEvent(name, "done", total))

    def cached(self, name: str) -> None:
        with self._lock:
            self.timings.setdefault(name, 0.0)
            self._done.add(name)
        self._emit(StageEvent(name, "cached", 0.0))

    def progress(self) -> float:
        if not self.plan:
            return 0.0
        with self._lock:
            n = len(self._done.intersection(self.plan))
        return min(0.97, n / len(self.plan))


_current: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar("autoclip_tracer", default=None)


def use(t: Tracer) -> Tracer:
    """Cài tracer tường minh cho ngữ cảnh hiện tại (runner/CLI)."""
    _current.set(t)
    return t


def current() -> Tracer:
    """Tracer đang cài; nếu chưa có trả một Tracer tạm (không sink), KHÔNG lưu vào ngữ cảnh."""
    t = _current.get()
    return t if t is not None else Tracer()


@contextmanager
def run(plan: list[str] | None = None) -> Iterator[Tracer]:
    """Một lần chạy: dùng Tracer đã cài tường minh bằng use(); nếu không, cài Tracer mới trong suốt lời gọi
    (timings theo từng lần gọi, không cộng dồn)."""
    t = _current.get()
    if t is not None:
        yield t
        return
    t = Tracer(plan=plan)
    token = _current.set(t)
    try:
        yield t
    finally:
        _current.reset(token)


def bind(fn: Callable) -> Callable:
    """Gói fn để chạy trong bản sao ngữ cảnh chụp tại lúc bind (thread/ThreadPoolExecutor không tự kế thừa
    ContextVar trong Python 3.12). Worker của Graph PHẢI dùng bind() để ghi vào Tracer của lần chạy cha."""
    ctx = contextvars.copy_context()

    def wrapper(*a, **kw):
        return ctx.run(fn, *a, **kw)

    return wrapper


@contextmanager
def installed(t: Tracer) -> Iterator[Tracer]:
    """Cài t làm tracer hiện tại trong khối with rồi khôi phục (engine dùng cho mỗi lần chạy job)."""
    token = _current.set(t)
    try:
        yield t
    finally:
        _current.reset(token)


def explicit() -> Tracer | None:
    """Tracer đã cài tường minh bởi người gọi (use/installed), hoặc None."""
    return _current.get()

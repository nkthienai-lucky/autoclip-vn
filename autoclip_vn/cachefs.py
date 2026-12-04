"""Ghi cache an toàn: file tạm -> rename nguyên tử, khoá giữa các tiến trình (nhiều job cùng nguồn)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt


def _acquire_fd(lf, *, nonblocking: bool, shared: bool) -> None:
    if fcntl is not None:
        mode = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (fcntl.LOCK_NB if nonblocking else 0)
        fcntl.flock(lf, mode)
    else:  # Windows fallback (byte-range exclusive lock)
        lf.seek(0, os.SEEK_END)
        if lf.tell() == 0:
            lf.write(" ")
            lf.flush()
        lf.seek(0)
        msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK if nonblocking else msvcrt.LK_LOCK, 1)


def _release_fd(lf) -> None:
    if fcntl is not None:
        fcntl.flock(lf, fcntl.LOCK_UN)
    else:
        try:
            lf.seek(0)
            msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


@contextmanager
def locked(target: Path) -> Iterator[None]:
    """Khoá độc quyền theo file đích (khoá nằm ở <thư mục>/.locks để không lẫn vào glob)."""
    d = target.parent / ".locks"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / (target.name + ".lock"), "w") as lf:
        if fcntl is not None:
            _acquire_fd(lf, nonblocking=False, shared=False)
        else:
            while True:
                try:
                    _acquire_fd(lf, nonblocking=True, shared=False)
                    break
                except OSError:
                    time.sleep(0.02)
        try:
            yield
        finally:
            _release_fd(lf)


class LockBusy(RuntimeError):
    """Đợi khoá thư mục quá lâu."""


@contextmanager
def dir_lock(directory: Path, name: str, *, wait: float, busy: str, shared: bool = False) -> Iterator[None]:
    """Khoá giữa các tiến trình theo thư mục (file ở <thư mục>/.locks). Đợi tối đa `wait` giây rồi ném
    LockBusy(busy). Không tạo `directory` nếu nó chưa có."""
    d = Path(directory) / ".locks"
    d.mkdir(exist_ok=True)
    with open(d / f"{name}.lock", "a+") as lf:  # đóng file = nhả khoá
        deadline = time.monotonic() + wait
        while True:
            try:
                _acquire_fd(lf, nonblocking=True, shared=shared)
                break
            except (BlockingIOError, OSError):
                if time.monotonic() >= deadline:
                    raise LockBusy(busy) from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _release_fd(lf)


@contextmanager
def plan_lock(out_dir: Path, shared: bool = False) -> Iterator[None]:
    """Khoá ngắn quanh việc thay plan.json (ghi: độc quyền; đồng bộ bản nháp đọc: dùng chung)."""
    with dir_lock(out_dir, "plan", wait=10.0, shared=shared, busy="plan.json đang được ghi, hãy thử lại"):
        yield


def _tmp(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{os.getpid()}.part{path.suffix}")


def atomic_replace(path: Path, fn: Callable[[Path], object]) -> Path:
    """Gọi fn(tmp) để ghi file tạm (cùng đuôi), rồi đổi tên thành path. Huỷ giữa chừng không để lại file cụt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path):
        tmp = _tmp(path)
        try:
            fn(tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def build_once(path: Path, fn: Callable[[Path], object], valid: Callable[[Path], bool] | None = None) -> Path:
    """Như atomic_replace nhưng bỏ qua nếu file đã có và hợp lệ (job khác vừa dựng xong thì dùng lại)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path):
        if path.exists() and (valid is None or valid(path)):
            return path
        tmp = _tmp(path)
        try:
            fn(tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return path

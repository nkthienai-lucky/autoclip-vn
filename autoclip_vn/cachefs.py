"""Ghi cache an toàn: file tạm -> rename nguyên tử, khoá giữa các tiến trình (nhiều job cùng nguồn)."""

from __future__ import annotations

import fcntl
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def locked(target: Path) -> Iterator[None]:
    """Khoá độc quyền theo file đích (khoá nằm ở <thư mục>/.locks để không lẫn vào glob)."""
    d = target.parent / ".locks"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / (target.name + ".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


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

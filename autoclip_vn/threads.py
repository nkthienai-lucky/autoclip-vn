"""Giới hạn số luồng theo từng thư viện (OpenCV, torch, BLAS, ffmpeg, Whisper). n <= 0 nghĩa là không giới hạn."""
from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager

ENV = "AUTOCLIP_CPU_THREADS"
_stage_cap: contextvars.ContextVar[int] = contextvars.ContextVar("autoclip_stage_cpu_cap", default=0)


def configured() -> int:
    """Số luồng cấu hình qua AUTOCLIP_CPU_THREADS; 0 nếu chưa đặt hoặc không hợp lệ."""
    try:
        return max(0, int(os.environ.get(ENV, "0")))
    except ValueError:
        return 0


@contextmanager
def bind_stage_cap(n: int):
    """Giới hạn luồng tạm thời theo lease của bước (chỉ dùng khi chưa đặt AUTOCLIP_CPU_THREADS)."""
    tok = _stage_cap.set(max(0, int(n)))
    try:
        yield
    finally:
        _stage_cap.reset(tok)


def effective() -> int:
    """Số luồng hiệu lực: ưu tiên AUTOCLIP_CPU_THREADS, sau đó cap của lease bước."""
    return configured() or _stage_cap.get()


def apply_thread_caps(n: int) -> None:
    """Biến OMP/MKL/OPENBLAS chỉ ảnh hưởng thư viện import SAU đó và tiến trình con, nên phải gọi ở đầu tiến trình, trước các import nặng."""
    if n <= 0:
        return
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(n)
    try:
        import cv2

        cv2.setNumThreads(n)
    except ImportError:
        pass
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass


def ffmpeg_global_args(n: int) -> list[str]:
    """Chỉ các cờ thật sự toàn cục (filter); đặt ngay sau `ffmpeg -y -v error`."""
    return ["-filter_threads", str(n), "-filter_complex_threads", str(n)] if n > 0 else []


def input_thread_args(n: int) -> list[str]:
    """`-threads` là tuỳ chọn theo từng input: phải đặt ngay trước MỖI `-i`."""
    return ["-threads", str(n)] if n > 0 else []


def whisper_cpu_threads(n: int) -> int:
    return n if n > 0 else 0

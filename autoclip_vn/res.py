"""Mô tả tài nguyên dùng chung cho đồ thị tác vụ (graph) và bộ lập lịch (sched)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Res:
    gpu_mb: int = 0
    cpu_threads: int = 1
    ram_mb: int = 0
    net: int = 0
    nvenc: int = 0


@dataclass
class Budget:
    gpu_mb: int
    cpu_threads: int
    ram_mb: int
    net: int
    nvenc: int
    # Tổng VRAM tối đa có thể cấp (không phụ thuộc người khác đang chiếm). -1 = không rõ -> không từ chối nhanh theo GPU.
    gpu_total_mb: int = -1
    # Tổng RAM tối đa có thể cấp. -1 = không rõ -> kiểm tra nhanh dùng ram_mb.
    ram_total_mb: int = -1


DIMS = ("gpu_mb", "cpu_threads", "ram_mb", "net", "nvenc")

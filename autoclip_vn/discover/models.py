"""Mô hình dữ liệu cho tìm nguồn tự động."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Status = Literal["pending", "approved", "rejected"]


@dataclass(frozen=True)
class Video:
    id: str
    title: str
    url: str
    duration: float | None
    view_count: int | None
    like_count: int | None
    uploader: str
    channel: str
    license: str
    has_subs: bool
    lang: str
    age_limit: int
    available: bool
    upload_date: str
    query: str = ""

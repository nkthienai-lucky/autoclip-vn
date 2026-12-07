"""Mô hình dữ liệu cho hàng đợi đăng (D6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

Platform = Literal["youtube", "tiktok", "export"]
PostStatus = Literal["draft", "approved", "scheduled", "publishing", "published", "failed", "canceled"]
PrivacyStatus = Literal["private", "unlisted", "public"]

PLATFORMS: tuple[str, ...] = ("youtube", "tiktok", "export")
STATUSES: tuple[str, ...] = ("draft", "approved", "scheduled", "publishing", "published", "failed", "canceled")
CONNECTOR_PLATFORMS: tuple[str, ...] = ("youtube", "tiktok")
VALID_PRIVACY_STATUSES: tuple[str, ...] = ("private", "unlisted", "public")


@dataclass
class Post:
    id: int
    job_id: int
    platform: str
    title: str
    description: str
    hashtags: list[str] = field(default_factory=list)
    scheduled_at: float | None = None
    status: str = "draft"
    copyright_ack: bool = False
    approved_at: float | None = None
    published_at: float | None = None
    remote_id: str = ""
    remote_url: str = ""
    export_path: str = ""
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    category_id: str = "10"
    privacy_status: PrivacyStatus = "private"


class PostCreateIn(BaseModel):
    job_id: int
    platform: str = "export"
    title: str = ""
    description: str = ""
    hashtags: list[str] | str | None = None
    scheduled_at: str | float | int | None = None
    category_id: str = "10"
    privacy_status: PrivacyStatus = "private"


class PostPatchIn(BaseModel):
    title: str | None = None
    description: str | None = None
    hashtags: list[str] | str | None = None
    scheduled_at: str | float | int | None = None
    category_id: str | None = None
    privacy_status: PrivacyStatus | None = None


@dataclass
class PublishResult:
    remote_id: str
    remote_url: str = ""
    raw: dict = field(default_factory=dict)

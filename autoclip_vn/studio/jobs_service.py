"""Dịch vụ dùng chung cho tạo job (HTTP Studio, Webhook inbound, Telegram Bot)."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import settings, webhooks
from ..concepts import registry
from . import db
from .validate import check_source, clean_options

_YTSEARCH_RE = re.compile(r"^ytsearch([1-5]):.{1,200}$", re.S)
_HTTP_URL_RE = re.compile(r"^https?://\S{3,2000}$")
_MAX_BATCH_SOURCES = 50


class JobValidationError(ValueError):
    """Lỗi kiểm tra đầu vào tạo job kèm HTTP status_code phù hợp."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def check_remote_source(src: str) -> str:
    """Chặn đường dẫn đĩa tuỳ ý khi tạo job qua webhook: chỉ nhận ytsearch1..5, URL hợp lệ (SSRF) hoặc tệp trong uploads."""
    if _YTSEARCH_RE.match(src):
        return src
    if _HTTP_URL_RE.match(src):
        return webhooks.validate_webhook_url(src, max_length=2000, block_private=True)
    uploads_dir = (settings.DATA / "uploads").resolve()
    resolved = Path(src).resolve()
    if resolved == uploads_dir or not resolved.is_relative_to(uploads_dir) or not resolved.is_file():
        raise ValueError(
            f"Nguồn từ webhook chỉ cho phép ytsearch1..5, URL http(s) hợp lệ hoặc tệp trong uploads: {src[:80]}"
        )
    return str(resolved)


def create_jobs_payload(
    kind: str,
    sources_raw: list[str],
    options: dict | None = None,
    *,
    restrict_remote_sources: bool = False,
    source_validator: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Kiểm tra nguồn/tuỳ chọn, gắn brand/tagline mặc định và ghi batch job vào SQLite."""
    validator = source_validator or (check_remote_source if restrict_remote_sources else None)
    try:
        raw_sources = [str(x) for x in sources_raw if str(x).strip()]
        if validator is not None:
            raw_sources = [validator(s.strip()) for s in raw_sources]
        sources = [check_source(x) for x in raw_sources]
        raw_opts = dict(options or {})
        if validator is not None and isinstance(raw_opts.get("source_b"), str) and raw_opts["source_b"].strip():
            raw_opts["source_b"] = validator(raw_opts["source_b"].strip())
        opts = clean_options(kind, raw_opts, sources)
    except ValueError as e:
        raise JobValidationError(str(e), status_code=422) from e

    if not sources:
        raise JobValidationError(
            "Chưa có nguồn",
            status_code=422 if (restrict_remote_sources or source_validator is not None) else 400,
        )
    if len(sources) > _MAX_BATCH_SOURCES:
        raise JobValidationError("Tối đa 50 nguồn mỗi lần", status_code=400)

    canon_kind = registry.get(kind).kind
    b = settings.load()["brand"]
    if canon_kind != "analyze":
        opts.setdefault("brand", b["name"])
    if canon_kind in ("chorus", "single", "viral_clips"):
        opts.setdefault("tagline", b["tagline"])

    batch = uuid.uuid4().hex[:8] if len(sources) > 1 else ""
    ids = [db.create(canon_kind, s, opts, batch=batch) for s in sources]
    return {"ids": ids, "batch": batch}


create_jobs = create_jobs_payload

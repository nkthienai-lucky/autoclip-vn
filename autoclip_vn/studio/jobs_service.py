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


class CandidateNotFoundError(LookupError):
    """Không tìm thấy job gốc hoặc ứng viên clip."""


class CandidateConflictError(RuntimeError):
    """Ứng viên đã được xếp hàng hoặc đang render bởi yêu cầu khác."""


class CandidateValidationError(ValueError):
    """Dữ liệu đầu vào render ứng viên không hợp lệ."""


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


def _parse_candidate_id(raw: Any) -> int:
    if isinstance(raw, bool):
        raise CandidateValidationError("candidate_ids phải chứa số nguyên hợp lệ")
    if isinstance(raw, int):
        return int(raw)
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    if isinstance(raw, str) and raw.strip().lstrip("-").isdigit():
        return int(raw.strip())
    raise CandidateValidationError("candidate_ids phải chứa số nguyên hợp lệ")


def render_clip_candidates(
    job_id: int,
    candidate_ids: list[int] | None = None,
    overrides: dict[str, Any] | None = None,
    *,
    allowed_kinds: tuple[str, ...] = ("viral_clips",),
) -> dict[str, Any]:
    """Tạo các job con kind='single' và claim clip_candidates nguyên tử trong một giao dịch SQLite."""
    if overrides is not None and not isinstance(overrides, dict):
        raise CandidateValidationError("overrides phải là đối tượng JSON")

    req_ids: list[int] | None = None
    if candidate_ids is not None:
        if not isinstance(candidate_ids, list):
            raise CandidateValidationError("candidate_ids phải là danh sách số nguyên")
        req_ids = []
        seen_ids: set[int] = set()
        for raw_cid in candidate_ids:
            cid = _parse_candidate_id(raw_cid)
            if cid not in seen_ids:
                seen_ids.add(cid)
                req_ids.append(cid)
        if not req_ids:
            raise CandidateValidationError("Chưa chọn ứng viên để render")

    single_spec = registry.get("single")
    allowed_keys = {o.name for o in single_spec.options} - {"start", "duration"}
    brand_cfg = settings.load().get("brand") or {}

    with db.transaction() as c:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (int(job_id),)).fetchone()
        parent = db._row(row)
        if parent is None:
            raise CandidateNotFoundError(f"Không tìm thấy job #{job_id}")
        if parent.get("kind") not in allowed_kinds:
            kinds_s = ", ".join(allowed_kinds)
            raise CandidateValidationError(
                f"Job #{job_id} có kind='{parent.get('kind')}', chỉ hỗ trợ render ứng viên từ: {kinds_s}"
            )
        source = str(parent.get("source") or "").strip()
        if not source:
            raise CandidateValidationError(f"Job gốc #{job_id} không có source")

        all_cands = db.list_clip_candidates(int(job_id), conn=c)
        by_id = {int(cand["id"]): cand for cand in all_cands}

        selected: list[dict[str, Any]] = []
        if req_ids is not None:
            for cid in req_ids:
                cand = by_id.get(cid)
                if cand is None:
                    raise CandidateNotFoundError(f"Không tìm thấy ứng viên #{cid}")
                if cand.get("status") != "pending" or cand.get("child_job_id") is not None:
                    raise CandidateConflictError(f"Ứng viên #{cid} đã được xếp hàng render")
                selected.append(cand)
        else:
            selected = [
                cand
                for cand in all_cands
                if cand.get("status") == "pending" and cand.get("child_job_id") is None
            ]
            if not selected:
                if all_cands:
                    raise CandidateConflictError(f"Tất cả ứng viên của job #{job_id} đã được render")
                raise CandidateValidationError(f"Job #{job_id} không có clip_candidates nào")

        parent_opts = parent.get("options") if isinstance(parent.get("options"), dict) else {}
        base_opts: dict[str, Any] = {k: v for k, v in parent_opts.items() if k in allowed_keys}
        if brand_cfg.get("name") and not base_opts.get("brand"):
            base_opts["brand"] = brand_cfg["name"]
        if brand_cfg.get("tagline") and not base_opts.get("tagline"):
            base_opts["tagline"] = brand_cfg["tagline"]

        prepared: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for cand in selected:
            meta = cand.get("meta") if isinstance(cand.get("meta"), dict) else {}
            start = max(0.0, float(cand["start"]))
            end = max(start, float(cand["end"]))
            dur = round(max(10.0, min(120.0, end - start)), 3)

            opts = dict(base_opts)
            if meta.get("card_dark"):
                opts["card_dark"] = str(meta["card_dark"])
            if meta.get("card_highlight"):
                opts["card_highlight"] = str(meta["card_highlight"])
            if overrides:
                opts.update(overrides)
            opts["start"] = start
            opts["duration"] = dur
            try:
                clean_opts = clean_options("single", opts, [source])
            except ValueError as exc:
                raise CandidateValidationError(str(exc)) from exc

            # Gán các trường nội bộ tin cậy sau clean_options để overrides không thể giả mạo.
            clean_opts["forced_end"] = end
            clean_opts["out_suffix"] = f"c{int(cand.get('idx', 0)) + 1}"
            clean_opts["clip_candidate_id"] = int(cand["id"])
            if cand.get("title"):
                clean_opts["forced_title"] = str(cand["title"])[:200]
            if meta.get("caption"):
                clean_opts["forced_caption"] = str(meta["caption"])
            if isinstance(meta.get("hashtags"), list):
                clean_opts["forced_hashtags"] = list(meta["hashtags"])
            prepared.append((cand, clean_opts))

        batch = uuid.uuid4().hex[:8] if len(prepared) > 1 else ""
        job_ids: list[int] = []
        jobs: list[dict[str, Any]] = []
        for cand, clean_opts in prepared:
            title = str(cand.get("title") or "")[:200]
            child_id = db.create(
                "single",
                source,
                clean_opts,
                batch=batch,
                parent=int(job_id),
                title=title,
                conn=c,
            )
            if not db.claim_clip_candidate(int(cand["id"]), child_id, conn=c):
                raise CandidateConflictError(f"Ứng viên #{cand['id']} đã được xếp hàng render")
            job_ids.append(child_id)
            jobs.append({"id": child_id, "candidate_id": int(cand["id"]), "title": title})

    return {
        "ok": True,
        "parent_job_id": int(job_id),
        "job_ids": job_ids,
        "ids": job_ids,
        "batch": batch,
        "jobs": jobs,
    }

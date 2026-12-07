"""Điều phối tìm nguồn: mở rộng từ khoá -> tìm metadata -> lọc/chấm điểm -> lưu chờ duyệt -> duyệt tạo job."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, replace
from typing import Callable

from .. import config, webhooks
from ..concepts import registry
from ..studio import db, validate
from . import expand, rank, store
from .expand import ChatFn
from .models import Video
from .rank import MAX_DUR_LONG, PER_QUERY, QUERY_GAP, VALID_CONTENT_TYPES, Filters
from .search import SearchError, Searcher

_YT_ID = re.compile(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{6,})")


def _url_key(url: str) -> str:
    m = _YT_ID.search(url or "")
    return f"yt:{m.group(1)}" if m else (url or "").strip().rstrip("/")


def _existing_job_keys() -> set[str]:
    keys: set[str] = set()
    for j in db.list_jobs(["done", "queued", "running"], limit=500):
        src = str(j.get("source") or "").strip()
        if src:
            keys.add(_url_key(src))
            keys.add(src)
    return keys


def discover(
    topic: str | None = None,
    url: str | None = None,
    *,
    searcher: Searcher,
    chat: ChatFn | None = None,
    filters: Filters | None = None,
    per_query: int = PER_QUERY,
    max_items: int = 50,
    sleep: Callable[[float], None] = time.sleep,
    content_type: str = "music",
) -> dict:
    if content_type not in VALID_CONTENT_TYPES:
        raise ValueError(f"content_type phải thuộc {VALID_CONTENT_TYPES}")
    has_topic = bool(topic and topic.strip())
    has_url = bool(url and url.strip())
    if has_topic == has_url:
        raise ValueError("Cần đúng một trong chủ đề (topic) hoặc liên kết (url)")
    if filters is None:
        f = Filters(content_type=content_type)  # type: ignore[arg-type]
    elif content_type != "music" and filters.content_type == "music":
        new_max = filters.max_dur if getattr(filters, "_explicit_max_dur", True) else MAX_DUR_LONG
        f = replace(filters, content_type=content_type, max_dur=new_max)  # type: ignore[arg-type]
    else:
        f = filters
    f_dict = asdict(f)

    if has_topic:
        clean_topic = topic.strip()  # type: ignore[union-attr]
        keywords, kw_source = expand.expand_keywords(
            clean_topic, config.llm_config(), chat=chat, content_type=f.content_type
        )
        source_url = ""
    else:
        clean_topic = ""
        source_url = url.strip()  # type: ignore[union-attr]
        keywords, kw_source = [], "url"

    raw_videos: list[Video] = []
    errors: list[dict] = []
    calls_made = 0
    calls_failed = 0

    if has_topic:
        lim = max(1, min(30, int(per_query)))
        for idx, q in enumerate(keywords):
            if idx > 0:
                sleep(QUERY_GAP)
            calls_made += 1
            try:
                raw_videos.extend(searcher.search(q, lim))
            except SearchError as e:
                calls_failed += 1
                errors.append({"query": q, "kind": e.kind, "message": str(e)})
    else:
        lim = max(1, min(200, int(max_items)))
        calls_made += 1
        try:
            raw_videos.extend(searcher.expand_url(source_url, lim))
        except SearchError as e:
            calls_failed += 1
            errors.append({"query": source_url, "kind": e.kind, "message": str(e)})

    if calls_made > 0 and calls_failed == calls_made:
        warns = [f"Tất cả {calls_made} truy vấn tìm kiếm đều gặp lỗi ({errors[0]['kind']})."]
        did = store.create_discovery(clean_topic, source_url, keywords, kw_source, f_dict, warns, status="failed")
        return {
            "id": did,
            "status": "failed",
            "keywords": keywords,
            "keyword_source": kw_source,
            "candidates": [],
            "rejected_count": {},
            "warnings": warns,
            "errors": errors,
        }

    prev_ids = store.seen_video_ids()
    prev_titles = store.seen_titles()
    ranked = rank.rank(raw_videos, f, keywords or [clean_topic], seen_ids=prev_ids, seen_titles=prev_titles)

    rejected_count: dict[str, int] = {}
    seen_before_n = 0
    for r in ranked.rejected:
        if r.reason == "duplicate" and r.video_id in prev_ids:
            rejected_count["seen_before"] = rejected_count.get("seen_before", 0) + 1
            seen_before_n += 1
        else:
            rejected_count[r.reason] = rejected_count.get(r.reason, 0) + 1

    warnings = list(ranked.warnings)
    if seen_before_n > 0:
        warnings.append(f"Bỏ qua {seen_before_n} video đã thấy ở lần tìm trước.")

    used_keys = _existing_job_keys()
    rows: list[dict] = []
    for v, sc, parts in ranked.kept:
        already_used = (_url_key(v.url) in used_keys) or (v.url in used_keys)
        rows.append({
            "video_id": v.id,
            "url": v.url,
            "title": v.title,
            "uploader": v.uploader,
            "channel": v.channel,
            "license": v.license,
            "duration": v.duration,
            "views": v.view_count,
            "likes": v.like_count,
            "has_subs": v.has_subs,
            "lang": v.lang,
            "score": sc,
            "score_parts": parts,
            "status": "rejected" if already_used else "pending",
            "reason": "already_used" if already_used else "",
        })

    did = store.create_discovery(clean_topic, source_url, keywords, kw_source, f_dict, warnings, status="done")
    store.add_candidates(did, rows)
    saved = store.get_discovery(did)
    assert saved is not None
    return {
        "id": did,
        "status": "done",
        "keywords": keywords,
        "keyword_source": kw_source,
        "candidates": saved["candidates"],
        "rejected_count": rejected_count,
        "warnings": warnings,
        "errors": errors,
    }


def approve(did: int, candidate_ids: list[int], kind: str, options: dict | None = None) -> dict:
    c = registry.get(kind)
    if c.needs_second_source:
        raise ValueError("concept cần hai nguồn, không dùng được cho duyệt hàng loạt")
    clean_opts = validate.clean_options(kind, options or {})
    if not candidate_ids:
        raise ValueError("Chưa chọn ứng viên nào để duyệt")
    if len(candidate_ids) > 50:
        raise ValueError("Tối đa 50 ứng viên mỗi lần duyệt")

    unique_ids = list(dict.fromkeys(int(x) for x in candidate_ids))
    now = time.time()
    job_ids: list[int] = []
    skipped: list[dict] = []

    with db.transaction() as conn:
        disc = conn.execute("SELECT id FROM discoveries WHERE id=?", (did,)).fetchone()
        if disc is None:
            raise ValueError(f"Không tìm thấy lần tìm #{did}")
        valid_rows: list[tuple[int, str]] = []
        for cid in unique_ids:
            row = conn.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
            if row is None or int(row["discovery_id"]) != did:
                skipped.append({"id": cid, "reason": "không thuộc lần tìm này"})
                continue
            if row["status"] == "approved" or row["job_id"] is not None:
                skipped.append({"id": cid, "reason": "đã duyệt trước đó"})
                continue
            if row["status"] != "pending":
                skipped.append({"id": cid, "reason": f"trạng thái '{row['status']}' không thể duyệt"})
                continue
            try:
                src = validate.check_source(row["url"])
            except ValueError as e:
                skipped.append({"id": cid, "reason": str(e)})
                continue
            valid_rows.append((cid, src))

        batch = uuid.uuid4().hex[:8] if len(valid_rows) > 1 else ""
        from .. import settings

        brand_cfg = settings.load().get("brand") or {}
        job_opts = dict(clean_opts)
        if brand_cfg.get("name") and not job_opts.get("brand"):
            job_opts["brand"] = brand_cfg["name"]
        if brand_cfg.get("tagline") and not job_opts.get("tagline"):
            job_opts["tagline"] = brand_cfg["tagline"]
        opt_json = json.dumps(job_opts, ensure_ascii=False)
        for cid, src in valid_rows:
            cur = conn.execute(
                "INSERT INTO jobs(kind, source, options, status, batch, created) VALUES (?, ?, ?, 'queued', ?, ?)",
                (kind, src, opt_json, batch, now),
            )
            jid = int(cur.lastrowid)
            conn.execute(
                "UPDATE candidates SET status='approved', job_id=?, decided=? WHERE id=? AND status='pending'",
                (jid, now, cid),
            )
            job_ids.append(jid)
        if job_ids:
            webhooks.enqueue_event(
                "discover.approved",
                {
                    "discovery_id": int(did),
                    "kind": kind,
                    "job_ids": list(job_ids),
                    "batch": batch,
                    "count": len(job_ids),
                },
                conn=conn,
                now=now,
            )

    if job_ids:
        try:
            from ..integrations import integration_manager

            integration_manager.notify_outbox()
        except Exception:  # noqa: BLE001
            pass

    return {"job_ids": job_ids, "batch": batch, "skipped": skipped}


def reject(did: int, candidate_ids: list[int]) -> int:
    return store.set_status(did, candidate_ids, "rejected", reason="manual")

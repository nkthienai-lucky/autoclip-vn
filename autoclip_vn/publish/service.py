"""Dịch vụ hàng đợi đăng: duyệt bắt buộc bản quyền, đóng gói ZIP sẵn sàng đăng, và đẩy lên kênh."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .. import webhooks
from ..studio import db
from . import secrets, store
from .connectors import PublishConnector, PublishError, TikTokConnector, YouTubeShortsConnector
from .models import PLATFORMS, VALID_PRIVACY_STATUSES, Post

_HASHTAG_CLEAN = re.compile(r"[^\w\u00C0-\u1EF9]+", re.U)


class PublishConflictError(ValueError):
    """Bài đăng đang được xử lý, đã đăng, đã huỷ, hoặc chưa đến hạn."""


def _job_project(job_id: int) -> tuple[dict, Path]:
    j = db.get(int(job_id))
    if not j:
        raise ValueError(f"Không tìm thấy job #{job_id}")
    if j.get("status") != "done":
        raise ValueError(f"Job #{job_id} chưa hoàn thành ({j.get('status')})")
    out_dir = Path(j.get("out_dir") or "")
    if not out_dir.is_dir() or not (out_dir / "video.mp4").is_file():
        raise ValueError(f"Job #{job_id} không còn video.mp4 trong thư mục kết quả")
    return j, out_dir


def _clean_hashtags(raw: list[str] | str | None) -> list[str]:
    if raw is None:
        return []
    items = re.split(r"[\s,]+", raw) if isinstance(raw, str) else list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        s = _HASHTAG_CLEAN.sub("", str(it or "").lstrip("#").strip())
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s[:60])
        if len(out) >= 30:
            break
    return out


def _defaults_from_project(job: dict, out_dir: Path) -> tuple[str, str, list[str]]:
    title = str(job.get("title") or out_dir.name or f"Clip #{job['id']}").strip()[:150]
    desc = ""
    tags: list[str] = []
    cap_p = out_dir / "caption.txt"
    if cap_p.is_file():
        lines = cap_p.read_text(encoding="utf-8", errors="replace").splitlines()
        body_lines: list[str] = []
        for ln in lines:
            found_tags = re.findall(r"#([^\s#]+)", ln)
            if found_tags:
                tags.extend(found_tags)
            if not ln.strip().startswith("#"):
                body_lines.append(ln)
        desc = "\n".join(body_lines).strip()
    plan_p = out_dir / "plan.json"
    if plan_p.is_file():
        try:
            plan = json.loads(plan_p.read_text(encoding="utf-8"))
            meta = plan.get("meta") if isinstance(plan.get("meta"), dict) else {}
            plan_title = plan.get("title") or meta.get("title")
            if plan_title:
                title = str(plan_title).strip()[:150]
            plan_cap = plan.get("caption") or meta.get("caption")
            if not desc and plan_cap:
                desc = str(plan_cap).strip()
            plan_tags = plan.get("hashtags") if isinstance(plan.get("hashtags"), list) else meta.get("hashtags")
            if not tags and isinstance(plan_tags, list):
                tags = list(plan_tags)
        except (OSError, ValueError):
            pass
    return title, desc, _clean_hashtags(tags)


def parse_schedule(val: str | float | int | None) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        ts = float(val)
    else:
        s = str(val).strip()
        if not s:
            return None
        try:
            ts = float(s)
        except ValueError:
            try:
                iso = s[:-1] + "+00:00" if s.endswith("Z") else s
                dt = datetime.fromisoformat(iso)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                ts = dt.timestamp()
            except ValueError as e:
                raise ValueError(f"Thời gian hẹn không hợp lệ: {s}") from e
    if ts < 1_577_836_800 or ts > 4_102_444_800:  # 2020..2100
        raise ValueError("Thời gian hẹn nằm ngoài khoảng hợp lệ (2020..2100)")
    return ts


def create_post(
    job_id: int,
    platform: str = "export",
    title: str = "",
    description: str = "",
    hashtags: list[str] | str | None = None,
    scheduled_at: str | float | int | None = None,
    category_id: str = "10",
    privacy_status: str = "private",
) -> dict:
    if platform not in PLATFORMS:
        raise ValueError(f"Nền tảng phải thuộc {PLATFORMS}")
    clean_priv = str(privacy_status or "private").strip() or "private"
    if clean_priv not in VALID_PRIVACY_STATUSES:
        raise ValueError(f"privacy_status phải thuộc {VALID_PRIVACY_STATUSES}")
    clean_cat = (str(category_id or "10").strip() or "10")[:20]
    job, out_dir = _job_project(job_id)
    d_title, d_desc, d_tags = _defaults_from_project(job, out_dir)
    clean_title = (title.strip() or d_title)[:200]
    clean_desc = (description.strip() if description and description.strip() else d_desc)[:2200]
    clean_tags = _clean_hashtags(hashtags) if hashtags is not None else d_tags
    sched_ts = parse_schedule(scheduled_at)
    return store.create_post(
        job_id,
        platform,
        clean_title,
        clean_desc,
        clean_tags,
        sched_ts,
        category_id=clean_cat,
        privacy_status=clean_priv,
    )


def _require_post(post_id: int) -> dict:
    p = store.get_post(post_id)
    if p is None:
        raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
    return p


def _require_approved(p: dict) -> None:
    if not p.get("copyright_ack") or p.get("approved_at") is None:
        raise ValueError("Bài đăng chưa được duyệt hoặc chưa xác nhận bản quyền (approved_at + copyright_ack).")
    if p.get("status") == "canceled":
        raise ValueError("Bài đăng đã bị huỷ.")


def approve_post(post_id: int, *, copyright_ack: bool) -> dict:
    now = time.time()
    with db.transaction() as conn:
        p = store.get_post(post_id, conn=conn)
        if p is None:
            raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
        if p["status"] == "publishing":
            raise PublishConflictError(f"Bài đăng #{post_id} đang được đăng, không thể duyệt lại")
        if p["status"] == "canceled":
            raise ValueError("Bài đăng đã bị huỷ.")
        if not copyright_ack:
            raise ValueError("Bắt buộc xác nhận bản quyền (copyright_ack=True) khi duyệt bài đăng.")
        next_status = "scheduled" if p.get("scheduled_at") is not None else "approved"
        if p["status"] == "published":
            next_status = "published"
        out = store.update_post(
            post_id,
            conn=conn,
            copyright_ack=1,
            approved_at=p.get("approved_at") or now,
            status=next_status,
            error="",
        )
        if out is None:
            raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
        webhooks.enqueue_event("post.approved", webhooks.build_post_data(out), conn=conn, now=now)
    try:
        from ..integrations import integration_manager

        integration_manager.notify_outbox()
    except Exception:  # noqa: BLE001
        pass
    return out


def _apply_schedule(conn, p: dict, scheduled_at: str | float | int | None) -> dict:
    if p["status"] == "publishing":
        raise PublishConflictError(f"Bài đăng #{p['id']} đang được đăng, không thể hẹn lịch")
    if p["status"] in ("published", "canceled"):
        raise ValueError(f"Không thể hẹn lịch bài ở trạng thái '{p['status']}'")
    ts = parse_schedule(scheduled_at)
    next_status = p["status"]
    if p.get("approved_at") is not None and p.get("copyright_ack"):
        next_status = "scheduled" if ts is not None else "approved"
    out = store.update_post(p["id"], conn=conn, scheduled_at=ts, status=next_status)
    if out is None:
        raise ValueError(f"Không tìm thấy bài đăng #{p['id']}")
    return out


def schedule_post(post_id: int, scheduled_at: str | float | int | None) -> dict:
    with db.transaction() as conn:
        p = store.get_post(post_id, conn=conn)
        if p is None:
            raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
        return _apply_schedule(conn, p, scheduled_at)


def update_post_fields(
    post_id: int,
    *,
    title: str | None = None,
    description: str | None = None,
    hashtags: list[str] | str | None = None,
    scheduled_at: str | float | int | None = ...,  # type: ignore[assignment]
    category_id: str | None = None,
    privacy_status: str | None = None,
) -> dict:
    patch: dict = {}
    if title is not None:
        patch["title"] = title.strip()[:200]
    if description is not None:
        patch["description"] = description.strip()[:2200]
    if hashtags is not None:
        patch["hashtags"] = _clean_hashtags(hashtags)
    if category_id is not None:
        patch["category_id"] = (str(category_id).strip() or "10")[:20]
    if privacy_status is not None:
        priv = str(privacy_status).strip()
        if priv not in VALID_PRIVACY_STATUSES:
            raise ValueError(f"privacy_status phải thuộc {VALID_PRIVACY_STATUSES}")
        patch["privacy_status"] = priv
    with db.transaction() as conn:
        p = store.get_post(post_id, conn=conn)
        if p is None:
            raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
        if p["status"] == "publishing":
            raise PublishConflictError(f"Bài đăng #{post_id} đang được đăng, không thể chỉnh sửa")
        if patch:
            updated = store.update_post(post_id, conn=conn, **patch)
            if updated is None:
                raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
            p = updated
        if scheduled_at is not ...:
            p = _apply_schedule(conn, p, scheduled_at)
        return p


def build_export_pack(post_id: int) -> Path:
    p = _require_post(post_id)
    _require_approved(p)
    _, out_dir = _job_project(p["job_id"])
    dest = out_dir / f"publish_pack_{post_id}.zip"
    tmp = out_dir / f".publish_pack_{post_id}.{uuid.uuid4().hex}.part"

    metadata = {
        "post_id": p["id"],
        "job_id": p["job_id"],
        "platform": p["platform"],
        "title": p["title"],
        "description": p["description"],
        "hashtags": p["hashtags"],
        "category_id": p.get("category_id") or "10",
        "privacy_status": p.get("privacy_status") or "private",
        "scheduled_at": p["scheduled_at"],
        "approved_at": p["approved_at"],
        "copyright_ack": p["copyright_ack"],
    }
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_dir / "video.mp4", "video.mp4")
            if (out_dir / "cover.jpg").is_file():
                zf.write(out_dir / "cover.jpg", "cover.jpg")
            cap_text = (p["description"] or "")
            if p["hashtags"]:
                tags_line = " ".join(f"#{t.lstrip('#')}" for t in p["hashtags"])
                cap_text = f"{p['title']}\n\n{cap_text}\n\n{tags_line}".strip()
            elif (out_dir / "caption.txt").is_file() and not cap_text:
                cap_text = (out_dir / "caption.txt").read_text(encoding="utf-8", errors="replace")
            else:
                cap_text = f"{p['title']}\n\n{cap_text}".strip()
            zf.writestr("caption.txt", cap_text.encode("utf-8"))
            srt_files: dict[str, Path] = {}
            for pat in ("subs.*.srt", "subtitles*.srt"):
                for srt in out_dir.glob(pat):
                    if srt.is_file():
                        srt_files[srt.name] = srt
            for name in sorted(srt_files):
                zf.write(srt_files[name], name)
            zf.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    store.update_post(post_id, export_path=str(dest))
    return dest


def publish_post(
    post_id: int,
    *,
    connector: PublishConnector | None = None,
    transport: httpx.BaseTransport | None = None,
    require_due_now: float | None = None,
) -> dict:
    p = store.claim_for_publish(post_id, require_due_now=require_due_now)
    if p is None:
        cur = store.get_post(post_id)
        if cur is None:
            raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
        if not cur.get("copyright_ack") or cur.get("approved_at") is None:
            raise ValueError("Bài đăng chưa được duyệt hoặc chưa xác nhận bản quyền (approved_at + copyright_ack).")
        if cur["status"] in ("publishing", "published", "canceled"):
            raise PublishConflictError(f"Bài đăng #{post_id} đang ở trạng thái '{cur['status']}', không thể đăng")
        if require_due_now is not None:
            raise PublishConflictError(f"Bài đăng #{post_id} chưa đến hạn hoặc không ở trạng thái hẹn giờ")
        raise PublishConflictError(f"Bài đăng #{post_id} đang được xử lý bởi tiến trình khác")

    try:
        _, out_dir = _job_project(p["job_id"])
    except BaseException:
        prev_status = "scheduled" if p.get("scheduled_at") is not None else "approved"
        store.update_post(post_id, status=prev_status)
        raise
    video_path = out_dir / "video.mp4"

    creds: dict[str, str] = {}
    update_fields: dict = {}
    try:
        if p["platform"] == "export":
            pack = build_export_pack(post_id)
            update_fields = {"export_path": str(pack)}
        else:
            creds = secrets.get_secret(p["platform"])
            if connector is None:
                if p["platform"] == "youtube":
                    connector = YouTubeShortsConnector(transport=transport)
                elif p["platform"] == "tiktok":
                    connector = TikTokConnector(transport=transport)
                else:
                    raise ValueError(f"Nền tảng không hỗ trợ kết nối trực tiếp: {p['platform']}")

            post_obj = Post(
                id=p["id"],
                job_id=p["job_id"],
                platform=p["platform"],
                title=p["title"],
                description=p["description"],
                hashtags=list(p["hashtags"]),
                scheduled_at=p["scheduled_at"],
                status="publishing",
                copyright_ack=bool(p["copyright_ack"]),
                approved_at=p["approved_at"],
                category_id=p.get("category_id") or "10",
                privacy_status=p.get("privacy_status") or "private",
            )
            res = connector.publish(post_obj, video_path, creds)
            update_fields = {"remote_id": res.remote_id, "remote_url": res.remote_url}
    except Exception as e:  # noqa: BLE001
        extra_vals = secrets.sensitive_values(creds)
        msg = webhooks.redact_all(str(e), extra=extra_vals)
        err_ts = time.time()
        with db.transaction() as conn:
            failed_post = store.update_post(post_id, conn=conn, status="failed", error=msg)
            if failed_post is not None:
                webhooks.enqueue_event("post.failed", webhooks.build_post_data(failed_post), conn=conn, now=err_ts)
        try:
            from ..integrations import integration_manager

            integration_manager.notify_outbox()
        except Exception:  # noqa: BLE001
            pass
        raise PublishError(msg) from e

    pub_ts = time.time()
    with db.transaction() as conn:
        out = store.update_post(
            post_id,
            conn=conn,
            status="published",
            published_at=pub_ts,
            error="",
            **update_fields,
        )
        if out is None:
            raise PublishError(f"Bài đăng #{post_id} không còn tồn tại trong cơ sở dữ liệu")
        webhooks.enqueue_event("post.published", webhooks.build_post_data(out), conn=conn, now=pub_ts)
    try:
        from ..integrations import integration_manager

        integration_manager.notify_outbox()
    except Exception:  # noqa: BLE001
        pass
    return out


def cancel_post(post_id: int) -> dict:
    with db.transaction() as conn:
        p = store.get_post(post_id, conn=conn)
        if p is None:
            raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
        if p["status"] == "publishing":
            raise PublishConflictError(f"Bài đăng #{post_id} đang được đăng, không thể huỷ")
        if p["status"] == "published":
            raise ValueError("Bài đã đăng, không thể huỷ")
        out = store.update_post(post_id, conn=conn, status="canceled")
        if out is None:
            raise ValueError(f"Không tìm thấy bài đăng #{post_id}")
        return out


def delete_post(post_id: int) -> bool:
    with db.transaction() as conn:
        p = store.get_post(post_id, conn=conn)
        if p is None:
            return False
        if p["status"] == "publishing":
            raise PublishConflictError(f"Bài đăng #{post_id} đang được đăng, không thể xoá")
        return store.delete_post(post_id, conn=conn)

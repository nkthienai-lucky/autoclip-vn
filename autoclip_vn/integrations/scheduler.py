"""Bộ lập lịch nhẹ nội bộ: tự động đăng bài đến hạn và Daily Discover mỗi ngày một lần."""

from __future__ import annotations

from datetime import datetime
import inspect
import threading
import time
from typing import Any

import httpx

from .. import settings
from ..discover import service as discover_service
from ..discover.search import YtDlpSearcher
from ..publish import service as pub_service, store as pub_store
from ..publish.secrets import get_integration_secret
from ..webhooks.security import redact_all, truncate_redacted
from . import outbox, telegram_bot

_publish_lock = threading.Lock()
_discover_lock = threading.Lock()
_DISCOVER_RETRY_COOLDOWN = 1800.0

_STATE_LAST_PUBLISH_CHECK = "scheduler_last_publish_check"
_STATE_LAST_PUBLISH_ERROR = "scheduler_last_publish_error"
_STATE_LAST_DISCOVER_DATE = "daily_discover_last_date"
_STATE_LAST_DISCOVER_AT = "scheduler_last_discover_at"
_STATE_LAST_DISCOVER_ATTEMPT = "scheduler_last_discover_attempt"
_STATE_LAST_DISCOVER_STATUS = "scheduler_last_discover_status"
_STATE_LAST_DISCOVER_ERROR = "scheduler_last_discover_error"


def _parse_float(raw: str) -> float:
    try:
        return float(raw) if raw else 0.0
    except ValueError:
        return 0.0


def _format_discover_summary(
    topic: str,
    top_pending: list[dict[str, Any]],
    total_pending: int,
    *,
    bot_token: str = "",
) -> str:
    lines = [f"[AutoClip-VN] Daily Discover: {topic}"]
    if not top_pending:
        lines.append("Không tìm thấy video mới nào đang chờ duyệt.")
    else:
        lines.append(f"Có {total_pending} video chờ duyệt (top {len(top_pending)}):")
        for idx, cand in enumerate(top_pending, start=1):
            title = str(cand.get("title") or cand.get("url") or f"Video #{idx}").strip()
            score = cand.get("score")
            score_txt = f" ({score:.1f}đ)" if isinstance(score, (int, float)) else ""
            url = str(cand.get("url") or "").strip()
            lines.append(f"{idx}. {title}{score_txt}")
            if url:
                lines.append(f"   {url}")
    extra = (bot_token,) if bot_token else ()
    return truncate_redacted("\n".join(lines), extra=extra, limit=telegram_bot.MAX_TEXT_LENGTH)


def _run_publish_due_impl(
    *,
    now: float | None = None,
    limit: int = 20,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    now_ts = time.time() if now is None else float(now)
    posts = pub_store.list_posts(status="scheduled", limit=limit, due=True, now=now_ts)

    published_ids: list[int] = []
    skipped_ids: list[int] = []
    errors: list[dict[str, Any]] = []

    for post in posts:
        if stop_event is not None and stop_event.is_set():
            break
        pid = int(post["id"])
        try:
            pub_service.publish_post(pid, require_due_now=now_ts)
            published_ids.append(pid)
        except pub_service.PublishConflictError:
            skipped_ids.append(pid)
        except (pub_service.PublishError, ValueError) as exc:
            errors.append({"post_id": pid, "error": redact_all(str(exc))})
        except Exception as exc:  # noqa: BLE001
            errors.append({"post_id": pid, "error": redact_all(str(exc))})

    outbox.set_state(_STATE_LAST_PUBLISH_CHECK, str(now_ts), now=now_ts)
    last_err = "; ".join(f"#{e['post_id']}: {e['error']}" for e in errors[:3]) if errors else ""
    outbox.set_state(_STATE_LAST_PUBLISH_ERROR, truncate_redacted(last_err, limit=500), now=now_ts)

    return {
        "ok": True,
        "checked": len(posts),
        "published": len(published_ids),
        "published_ids": published_ids,
        "skipped_ids": skipped_ids,
        "errors": errors,
        "now": now_ts,
    }


def run_publish_due(
    *,
    now: float | None = None,
    limit: int = 20,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Đăng các bài đã hẹn giờ, đã duyệt bản quyền và đến hạn (bắt lỗi từng bài)."""
    with _publish_lock:
        return _run_publish_due_impl(now=now, limit=limit, stop_event=stop_event)


def _send_discover_telegram(
    auto: dict[str, Any],
    topic: str,
    top_pending: list[dict[str, Any]],
    total_pending: int,
    *,
    tg_transport: httpx.BaseTransport | None = None,
) -> tuple[int, list[str]]:
    if not bool(auto.get("telegram_enabled")):
        return 0, []
    tg_secret = get_integration_secret("telegram")
    bot_token = str(tg_secret.get("bot_token") or "").strip()
    chat_ids = outbox._parse_chat_ids(str(auto.get("telegram_chat_ids") or ""))
    if not bot_token or not chat_ids:
        return 0, []

    msg = _format_discover_summary(topic, top_pending, total_pending, bot_token=bot_token)
    sent_count = 0
    errors: list[str] = []
    for cid in chat_ids:
        try:
            telegram_bot.send_text(bot_token, cid, msg, transport=tg_transport)
            sent_count += 1
        except (telegram_bot.TelegramApiError, ValueError, Exception) as exc:  # noqa: BLE001
            errors.append(redact_all(str(exc), extra=(bot_token,)))
    return sent_count, errors


def _run_daily_discover_impl(
    *,
    force: bool = False,
    respect_cooldown: bool = False,
    stop_event: threading.Event | None = None,
    searcher: Any = None,
    tg_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    cfg = settings.load()
    if settings.corrupt():
        return {"ok": False, "skipped": True, "reason": "settings_corrupt", "status": "skipped"}

    auto = cfg.get("automation") if isinstance(cfg.get("automation"), dict) else {}
    topic = str(auto.get("daily_discover_topic") or "").strip()
    now_dt = datetime.now()
    today = now_dt.strftime("%Y-%m-%d")

    now_ts = time.time()
    if not force:
        if not bool(auto.get("daily_discover_enabled")):
            return {"ok": True, "skipped": True, "reason": "disabled", "status": "skipped"}
        if not topic:
            return {"ok": True, "skipped": True, "reason": "missing_topic", "status": "skipped"}
        target_hour = int(auto.get("daily_discover_hour") or 0)
        target_minute = int(auto.get("daily_discover_minute") or 0)
        if (now_dt.hour, now_dt.minute) < (target_hour, target_minute):
            return {
                "ok": True,
                "skipped": True,
                "reason": "before_schedule_time",
                "status": "skipped",
                "today": today,
            }
        if outbox.get_state(_STATE_LAST_DISCOVER_DATE) == today:
            return {
                "ok": True,
                "skipped": True,
                "reason": "already_ran_today",
                "status": "skipped",
                "today": today,
            }
        if respect_cooldown:
            last_attempt = _parse_float(outbox.get_state(_STATE_LAST_DISCOVER_ATTEMPT))
            if last_attempt and (now_ts - last_attempt) < _DISCOVER_RETRY_COOLDOWN:
                return {
                    "ok": True,
                    "skipped": True,
                    "reason": "retry_cooldown",
                    "status": "skipped",
                    "today": today,
                }
    elif not topic:
        return {"ok": False, "skipped": True, "reason": "missing_topic", "status": "skipped"}

    ev = stop_event if stop_event is not None else threading.Event()
    srch = searcher if searcher is not None else YtDlpSearcher()
    outbox.set_state(_STATE_LAST_DISCOVER_ATTEMPT, str(now_ts), now=now_ts)

    try:
        res = discover_service.discover(
            topic=topic,
            searcher=srch,
            sleep=ev.wait,
        )
    except Exception as exc:  # noqa: BLE001
        safe_err = truncate_redacted(str(exc), limit=500)
        outbox.set_state(_STATE_LAST_DISCOVER_AT, str(now_ts), now=now_ts)
        outbox.set_state(_STATE_LAST_DISCOVER_STATUS, "error", now=now_ts)
        outbox.set_state(_STATE_LAST_DISCOVER_ERROR, safe_err, now=now_ts)
        return {"ok": False, "skipped": False, "status": "error", "error": safe_err}

    status = str((res or {}).get("status") or "")
    outbox.set_state(_STATE_LAST_DISCOVER_AT, str(now_ts), now=now_ts)
    outbox.set_state(_STATE_LAST_DISCOVER_STATUS, status, now=now_ts)

    if status != "done":
        warns = (res or {}).get("warnings") or []
        err_msg = truncate_redacted(
            str(warns[0] if warns else f"discover kết thúc với trạng thái {status}"),
            limit=500,
        )
        outbox.set_state(_STATE_LAST_DISCOVER_ERROR, err_msg, now=now_ts)
        return {
            "ok": False,
            "skipped": False,
            "status": status,
            "discovery_id": (res or {}).get("id"),
            "pending_count": 0,
            "notified_count": 0,
            "warnings": warns,
        }

    outbox.set_state(_STATE_LAST_DISCOVER_DATE, today, now=now_ts)
    outbox.set_state(_STATE_LAST_DISCOVER_ERROR, "", now=now_ts)

    all_pending = [
        c
        for c in ((res or {}).get("candidates") or [])
        if isinstance(c, dict) and c.get("status") == "pending"
    ]
    top_pending = all_pending[:8]
    tg_sent, tg_errors = _send_discover_telegram(
        auto,
        topic,
        top_pending,
        len(all_pending),
        tg_transport=tg_transport,
    )

    return {
        "ok": True,
        "skipped": False,
        "status": "done",
        "discovery_id": (res or {}).get("id"),
        "pending_count": len(all_pending),
        "notified_count": len(top_pending),
        "telegram_sent": tg_sent,
        "telegram_errors": tg_errors,
    }


def run_daily_discover(
    *,
    force: bool = False,
    stop_event: threading.Event | None = None,
    searcher: Any = None,
    tg_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Chạy tìm kiếm chủ đề hằng ngày (mỗi ngày local tối đa 1 lần trừ khi force=True)."""
    with _discover_lock:
        return _run_daily_discover_impl(
            force=force,
            stop_event=stop_event,
            searcher=searcher,
            tg_transport=tg_transport,
        )


def run_tick(*, stop_event: threading.Event | None = None) -> dict[str, Any]:
    """Thực hiện 1 nhịp kiểm tra lịch (auto-publish theo chu kỳ và daily discover)."""
    if stop_event is not None and stop_event.is_set():
        return {"ok": True, "stopped": True}

    cfg = settings.load()
    if settings.corrupt():
        return {"ok": False, "reason": "settings_corrupt"}

    auto = cfg.get("automation") if isinstance(cfg.get("automation"), dict) else {}
    now_ts = time.time()

    publish_res: dict[str, Any] | None = None
    if bool(auto.get("auto_publish_enabled")):
        with _publish_lock:
            last_check = _parse_float(outbox.get_state(_STATE_LAST_PUBLISH_CHECK))
            interval_sec = max(1, int(auto.get("auto_publish_interval_min") or 5)) * 60.0
            if now_ts - last_check >= interval_sec:
                if "stop_event" in inspect.signature(_run_publish_due_impl).parameters:
                    publish_res = _run_publish_due_impl(now=now_ts, limit=20, stop_event=stop_event)
                else:
                    publish_res = _run_publish_due_impl(now=now_ts, limit=20)

    discover_res: dict[str, Any] | None = None
    if bool(auto.get("daily_discover_enabled")) and not (
        stop_event is not None and stop_event.is_set()
    ):
        with _discover_lock:
            discover_res = _run_daily_discover_impl(force=False, respect_cooldown=True, stop_event=stop_event)

    return {
        "ok": True,
        "now": now_ts,
        "publish_due": publish_res,
        "daily_discover": discover_res,
    }


def scheduler_status() -> dict[str, Any]:
    """Trả về trạng thái cấu hình và các lần chạy gần nhất của scheduler (đã redact)."""
    cfg = settings.load()
    auto = cfg.get("automation") if isinstance(cfg.get("automation"), dict) else {}

    last_pub_ts = _parse_float(outbox.get_state(_STATE_LAST_PUBLISH_CHECK))
    last_disc_ts = _parse_float(outbox.get_state(_STATE_LAST_DISCOVER_AT))

    return {
        "auto_publish_enabled": bool(auto.get("auto_publish_enabled")),
        "auto_publish_interval_min": int(auto.get("auto_publish_interval_min") or 5),
        "last_publish_check": last_pub_ts or None,
        "last_publish_error": redact_all(outbox.get_state(_STATE_LAST_PUBLISH_ERROR)),
        "daily_discover_enabled": bool(auto.get("daily_discover_enabled")),
        "daily_discover_hour": int(auto.get("daily_discover_hour") or 0),
        "daily_discover_minute": int(auto.get("daily_discover_minute") or 0),
        "daily_discover_topic": str(auto.get("daily_discover_topic") or ""),
        "daily_discover_last_date": outbox.get_state(_STATE_LAST_DISCOVER_DATE),
        "last_discover_at": last_disc_ts or None,
        "last_discover_status": outbox.get_state(_STATE_LAST_DISCOVER_STATUS),
        "last_discover_error": redact_all(outbox.get_state(_STATE_LAST_DISCOVER_ERROR)),
    }

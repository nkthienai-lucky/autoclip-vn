"""Xây dựng payload an toàn và gửi outbound webhook kèm retry backoff & giới hạn stream."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from .security import redact_all, sign_payload
from .ssrf import PinnedSyncBackend, SSRFError, validate_webhook_url
from .store import (
    WebhookNotFoundError,
    claim_due,
    create_test_delivery,
    get_webhook,
    mark_delivery_result,
)

RETRY_DELAYS: tuple[float, ...] = (5.0, 30.0)
MAX_RESPONSE_BYTES = 4096
DELIVERY_TIMEOUT_SECONDS = 10.0
USER_AGENT = "autoclip-vn-webhook/1.0"
_NON_VIDEO_KINDS = frozenset({"analyze", "export", "proxy"})
_MAX_HOOK_CHARS = 300


def _parse_result(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _normalize_hook(raw_hook: Any) -> str:
    if isinstance(raw_hook, str):
        return raw_hook.strip()[:_MAX_HOOK_CHARS]
    return ""


def build_job_data(job: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hoá trường an toàn cho sự kiện `job.*` (kiểm tra file thực tế và che secret)."""
    jid = int(job["id"])
    kind = str(job.get("kind") or "")
    out_dir_str = str(job.get("out_dir") or "").strip()
    out_dir = Path(out_dir_str) if out_dir_str else None
    result = _parse_result(job.get("result"))

    video_url: str | None = None
    cover_url: str | None = None
    if out_dir is not None:
        if kind not in _NON_VIDEO_KINDS and (out_dir / "video.mp4").is_file():
            video_url = f"/files/{jid}/video.mp4"
        if (out_dir / "cover.jpg").is_file():
            cover_url = f"/files/{jid}/cover.jpg"

    started = job.get("started")
    finished = job.get("finished")
    elapsed = round(max(0.0, float(finished or time.time()) - float(started)), 1) if started else 0.0
    raw_error = str(job.get("error") or "")

    return {
        "job_id": jid,
        "kind": kind,
        "source": str(job.get("source") or ""),
        "title": str(job.get("title") or ""),
        "status": str(job.get("status") or ""),
        "elapsed": elapsed,
        "error": redact_all(raw_error) if raw_error else "",
        "video_url": video_url,
        "cover_url": cover_url,
        "hook": _normalize_hook(result.get("hook")),
        "qa": result.get("qa") if isinstance(result.get("qa"), dict) else None,
        "timings": result.get("timings") if isinstance(result.get("timings"), dict) else None,
    }


def build_post_data(post: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hoá trường an toàn cho sự kiện `post.*` (che secret trong error)."""
    pid = int(post["id"])
    export_path = str(post.get("export_path") or "").strip()
    raw_error = str(post.get("error") or "")
    return {
        "post_id": pid,
        "job_id": int(post["job_id"]),
        "platform": str(post.get("platform") or ""),
        "title": str(post.get("title") or ""),
        "status": str(post.get("status") or ""),
        "copyright_ack": bool(post.get("copyright_ack")),
        "scheduled_at": post.get("scheduled_at"),
        "published_at": post.get("published_at"),
        "remote_id": str(post.get("remote_id") or ""),
        "remote_url": str(post.get("remote_url") or ""),
        "export_url": f"/api/posts/{pid}/export-pack" if export_path else None,
        "error": redact_all(raw_error) if raw_error else "",
    }


def _build_pinned_transport() -> httpx.HTTPTransport:
    tr = httpx.HTTPTransport(trust_env=False)
    tr._pool._network_backend = PinnedSyncBackend()
    return tr


def _read_capped_body(resp: httpx.Response, deadline: float) -> str:
    buf = bytearray()
    for chunk in resp.iter_bytes(chunk_size=1024):
        if time.monotonic() > deadline:
            raise httpx.ReadTimeout("Quá thời gian đọc phản hồi webhook 10s")
        if not chunk:
            continue
        need = MAX_RESPONSE_BYTES - len(buf)
        if need > 0:
            buf.extend(chunk[:need])
        if len(buf) >= MAX_RESPONSE_BYTES:
            break
    return bytes(buf).decode("utf-8", errors="replace")


def _record_failure(
    delivery_row: dict[str, Any],
    *,
    secret: str,
    base_ts: float,
    latency_ms: int | None,
    http_status: int | None,
    response_excerpt: str,
    error: str,
    permanent: bool,
) -> dict[str, Any]:
    attempts = int(delivery_row.get("attempts", 0)) + 1
    max_attempts = max(1, int(delivery_row.get("max_attempts", 3)))
    if not permanent and attempts < max_attempts:
        idx = min(attempts - 1, len(RETRY_DELAYS) - 1)
        next_at: float | None = base_ts + RETRY_DELAYS[idx]
        status = "failed"
    else:
        next_at = None
        status = "dead"

    updated = mark_delivery_result(
        int(delivery_row["id"]),
        status=status,
        attempts=attempts,
        next_attempt_at=next_at,
        http_status=http_status,
        latency_ms=latency_ms,
        response_excerpt=response_excerpt,
        error=error,
        delivered_at=None,
        extra_secrets=(secret,),
    )
    if updated is not None:
        return updated
    return {
        **delivery_row,
        "status": status,
        "attempts": attempts,
        "http_status": http_status,
        "latency_ms": latency_ms,
    }


def send_delivery(
    delivery_row: dict[str, Any],
    *,
    transport: httpx.BaseTransport | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Gửi một bản ghi outbox qua HTTP POST đã ghim IP (SSRF-safe) và cập nhật kết quả/backoff."""
    base_ts = time.time() if now is None else float(now)
    delivery_id = int(delivery_row["id"])
    wh = get_webhook(int(delivery_row["webhook_id"]), include_secret=True)
    if wh is None:
        return _record_failure(
            delivery_row,
            secret="",
            base_ts=base_ts,
            latency_ms=0,
            http_status=None,
            response_excerpt="",
            error="Webhook không còn tồn tại",
            permanent=True,
        )

    url = str(wh["url"])
    secret = str(wh.get("secret") or "")
    body_bytes = str(delivery_row["payload_json"]).encode("utf-8")
    ts_int = int(base_ts)
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "User-Agent": USER_AGENT,
        "X-AutoClip-Event": str(delivery_row["event"]),
        "X-AutoClip-Delivery": str(delivery_row["delivery_uuid"]),
        "X-AutoClip-Timestamp": str(ts_int),
        "X-AutoClip-Signature": sign_payload(secret, ts_int, body_bytes),
    }

    start_mono = time.monotonic()
    deadline = start_mono + DELIVERY_TIMEOUT_SECONDS

    try:
        validate_webhook_url(url)
        parsed_port = httpx.URL(url).port
        if parsed_port is not None and not (1 <= parsed_port <= 65535):
            raise SSRFError(f"Cổng URL webhook không hợp lệ: {parsed_port}")

        client_transport = transport if transport is not None else _build_pinned_transport()
        with httpx.Client(
            transport=client_transport,
            trust_env=False,
            follow_redirects=False,
            timeout=DELIVERY_TIMEOUT_SECONDS,
        ) as client:
            with client.stream("POST", url, content=body_bytes, headers=headers) as resp:
                if time.monotonic() > deadline:
                    raise httpx.ReadTimeout("Quá thời gian phản hồi webhook 10s")
                excerpt = _read_capped_body(resp, deadline)
                latency_ms = max(0, int((time.monotonic() - start_mono) * 1000))
                code = int(resp.status_code)

        if 200 <= code < 300:
            attempts = int(delivery_row.get("attempts", 0)) + 1
            updated = mark_delivery_result(
                delivery_id,
                status="delivered",
                attempts=attempts,
                http_status=code,
                latency_ms=latency_ms,
                response_excerpt=excerpt,
                error="",
                delivered_at=base_ts,
                extra_secrets=(secret,),
            )
            return updated if updated is not None else {
                **delivery_row,
                "status": "delivered",
                "attempts": attempts,
                "http_status": code,
                "latency_ms": latency_ms,
                "delivered_at": base_ts,
            }

        if 300 <= code < 400:
            return _record_failure(
                delivery_row,
                secret=secret,
                base_ts=base_ts,
                latency_ms=latency_ms,
                http_status=code,
                response_excerpt=excerpt,
                error=f"Chuyển hướng HTTP {code} bị từ chối",
                permanent=True,
            )

        is_transient_http = code in (408, 429) or code >= 500
        return _record_failure(
            delivery_row,
            secret=secret,
            base_ts=base_ts,
            latency_ms=latency_ms,
            http_status=code,
            response_excerpt=excerpt,
            error=f"HTTP {code}",
            permanent=not is_transient_http,
        )

    except (SSRFError, OverflowError, httpx.InvalidURL) as exc:
        latency_ms = max(0, int((time.monotonic() - start_mono) * 1000))
        return _record_failure(
            delivery_row,
            secret=secret,
            base_ts=base_ts,
            latency_ms=latency_ms,
            http_status=None,
            response_excerpt="",
            error=str(exc) or type(exc).__name__,
            permanent=True,
        )
    except (httpx.TimeoutException, httpx.RequestError, OSError) as exc:
        latency_ms = max(0, int((time.monotonic() - start_mono) * 1000))
        return _record_failure(
            delivery_row,
            secret=secret,
            base_ts=base_ts,
            latency_ms=latency_ms,
            http_status=None,
            response_excerpt="",
            error=f"{type(exc).__name__}: {exc}",
            permanent=False,
        )
    except Exception as exc:  # noqa: BLE001
        latency_ms = max(0, int((time.monotonic() - start_mono) * 1000))
        return _record_failure(
            delivery_row,
            secret=secret,
            base_ts=base_ts,
            latency_ms=latency_ms,
            http_status=None,
            response_excerpt="",
            error=f"{type(exc).__name__}: {exc}",
            permanent=False,
        )


def dispatch_due(
    *,
    transport: httpx.BaseTransport | None = None,
    now: float | None = None,
    limit: int = 10,
) -> int:
    """Nhận các bản ghi đến hạn và gửi đồng bộ trên thread hiện tại (trả về số lượt đã gửi)."""
    rows = claim_due(limit=limit, now=now)
    for row in rows:
        send_delivery(row, transport=transport, now=now)
    return len(rows)


def test_webhook_now(
    wid: int,
    *,
    transport: httpx.BaseTransport | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Gửi thử đồng bộ sự kiện `webhook.test` (max_attempts=1) và luôn chốt trạng thái kết thúc."""
    wh = get_webhook(int(wid), include_secret=True)
    if wh is None:
        raise WebhookNotFoundError(f"Không tìm thấy webhook #{wid}")

    ts = time.time() if now is None else float(now)
    duuid = str(uuid.uuid4())
    envelope = {
        "id": duuid,
        "event": "webhook.test",
        "timestamp": ts,
        "source": "autoclip-vn",
        "data": {
            "webhook_id": int(wh["id"]),
            "webhook_name": str(wh.get("name") or ""),
            "message": "Kiểm tra kết nối webhook từ Autoclip Studio",
        },
    }
    delivery = create_test_delivery(
        int(wid),
        json.dumps(envelope, ensure_ascii=False),
        delivery_uuid=duuid,
        now=ts,
    )

    result: dict[str, Any] | None = None
    try:
        result = send_delivery(delivery, transport=transport, now=ts)
        return result
    finally:
        if result is None:
            try:
                mark_delivery_result(
                    int(delivery["id"]),
                    status="dead",
                    attempts=1,
                    error="Lỗi nội bộ khi gửi thử webhook",
                    extra_secrets=(str(wh.get("secret") or ""),),
                )
            except Exception:  # noqa: BLE001
                pass

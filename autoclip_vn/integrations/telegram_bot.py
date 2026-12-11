"""Bot Telegram 2 chiều (long-polling getUpdates, ghép đôi private chat, lệnh an toàn & chống SSRF)."""

from __future__ import annotations

import hmac
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx

from .. import settings, webhooks
from ..publish.secrets import clear_integration_secret, get_integration_secret, save_integration_secret
from ..studio import db, jobs_service
from ..webhooks.security import redact_all, truncate_redacted
from . import outbox

TELEGRAM_API_BASE = "https://api.telegram.org"
MAX_TEXT_LENGTH = 3900
PAIRING_TTL_SECONDS = 300.0

_BOT_TOKEN_RE = re.compile(r"^\d{5,15}:[A-Za-z0-9_-]{20,64}$")
_METHOD_RE = re.compile(r"^[A-Za-z]+$")
_CHAT_ID_RE = re.compile(r"^-?\d{1,20}$")
_YTSEARCH_RE = re.compile(r"^ytsearch([1-5]):.{1,200}$", re.S)
_HTTP_URL_RE = re.compile(r"^https?://\S{3,2000}$")

_COMMAND_KINDS: dict[str, str] = {
    "/clip": "chorus",
    "/notcao": "notcao",
    "/lyric": "lyricvideo",
    "/lyricvideo": "lyricvideo",
}

_pair_lock = threading.Lock()
_active_pairing: dict[str, Any] | None = None


class TelegramApiError(RuntimeError):
    """Lỗi thao tác Telegram Bot API (phân biệt permanent vs transient để outbox retry an toàn)."""

    def __init__(self, message: str, *, permanent: bool = False, status_code: int = 0) -> None:
        super().__init__(message)
        self.permanent = bool(permanent)
        self.status_code = int(status_code)


def validate_bot_token(token: str) -> str:
    """Xác thực định dạng Bot Token Telegram trước khi ghép vào URL API."""
    if not isinstance(token, str):
        raise ValueError("Bot token Telegram phải là chuỗi")
    tok = token.strip()
    if not _BOT_TOKEN_RE.fullmatch(tok):
        raise ValueError("Bot token Telegram không hợp lệ (định dạng <id>:<secret>)")
    return tok


def validate_telegram_source(src: str) -> str:
    """Chỉ cho phép ytsearch1..5:<từ khoá> hoặc URL http(s) công khai (luôn chặn IP nội bộ/private & file đĩa)."""
    if not isinstance(src, str):
        raise ValueError("Nguồn qua Telegram phải là chuỗi")
    s = src.strip()
    if not s or "\x00" in s:
        raise ValueError("Nguồn qua Telegram không hợp lệ")
    if _YTSEARCH_RE.match(s):
        query = s.split(":", 1)[1].strip()
        if not query:
            raise ValueError("Từ khoá ytsearch không được để trống")
        return s
    if _HTTP_URL_RE.match(s):
        return webhooks.validate_webhook_url(s, max_length=2000, block_private=True)
    raise ValueError(
        "Nguồn qua Telegram chỉ cho phép link http(s) công khai hoặc ytsearch1..5:<từ khoá>"
    )


def _parse_chat_ids(raw_chats: str) -> list[str]:
    parts = [p.strip() for p in (raw_chats or "").split(",") if p.strip()]
    return list(dict.fromkeys(parts))


def _api_url(bot_token: str, method: str) -> str:
    tok = validate_bot_token(bot_token)
    if not _METHOD_RE.fullmatch(method):
        raise ValueError(f"Phương thức Telegram API không hợp lệ: {method!r}")
    return f"{TELEGRAM_API_BASE}/bot{tok}/{method}"


def _telegram_call(
    bot_token: str,
    method: str,
    *,
    http_method: str = "POST",
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
) -> Any:
    tok = validate_bot_token(bot_token)
    url = _api_url(tok, method)
    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            resp = client.request(http_method, url, params=params, json=json_body)
    except httpx.HTTPError as exc:
        safe_msg = redact_all(f"Lỗi kết nối Telegram ({method}): {exc}", extra=(tok,))
        raise TelegramApiError(safe_msg, permanent=False, status_code=0) from exc

    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {}

    if resp.status_code >= 400 or (isinstance(data, dict) and data.get("ok") is False):
        err_code = (
            int(data.get("error_code") or resp.status_code or 400)
            if isinstance(data, dict)
            else int(resp.status_code)
        )
        raw_desc = (
            str(data.get("description") or resp.text or "")
            if isinstance(data, dict)
            else str(resp.text or "")
        )
        safe_desc = truncate_redacted(raw_desc, extra=(tok,), limit=300)
        permanent = 400 <= err_code < 500 and err_code not in (408, 429)
        raise TelegramApiError(
            f"Telegram API lỗi ({err_code}): {safe_desc or 'yêu cầu thất bại'}",
            permanent=permanent,
            status_code=err_code,
        )

    return data.get("result") if isinstance(data, dict) else data


def delete_webhook(
    bot_token: str,
    *,
    drop_pending_updates: bool = False,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
) -> bool:
    """Gỡ webhook Telegram cũ trước khi chạy long-polling (tránh 409 Conflict)."""
    res = _telegram_call(
        bot_token,
        "deleteWebhook",
        json_body={"drop_pending_updates": bool(drop_pending_updates)},
        transport=transport,
        timeout=timeout,
    )
    return bool(res) if res is not None else True


def connect_bot(bot_token: str, *, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """Xác minh Bot Token bằng getMe, lưu secret và bật automation.telegram_enabled."""
    global _active_pairing

    tok = validate_bot_token(bot_token)
    me = _telegram_call(tok, "getMe", http_method="GET", transport=transport, timeout=15.0)
    if not isinstance(me, dict) or not me.get("id"):
        raise TelegramApiError("Telegram getMe không trả về thông tin bot hợp lệ", permanent=True, status_code=502)

    bot_id = str(me["id"]).strip()
    bot_username = str(me.get("username") or "").strip()
    if outbox.get_state("telegram_last_bot_id") != bot_id:
        outbox.set_state("telegram_last_update_id", "")
        outbox.set_state("telegram_last_bot_id", bot_id)

    with _pair_lock:
        _active_pairing = None

    save_integration_secret("telegram", {"bot_token": tok, "bot_username": bot_username})
    settings.save({"automation": {"telegram_enabled": True}})
    return {
        "connected": True,
        "bot_username": bot_username,
        "bot_id": me.get("id"),
        "first_name": str(me.get("first_name") or ""),
    }


def create_pairing_code(*, now: float | None = None) -> dict[str, Any]:
    """Tạo mã ghép đôi một lần (TTL 300s, tối đa 1 mã hoạt động) và deep link private chat."""
    global _active_pairing

    tg = get_integration_secret("telegram")
    bot_token = str(tg.get("bot_token") or "").strip()
    if not bot_token:
        raise TelegramApiError(
            "Chưa kết nối Telegram Bot — hãy dán Bot Token và bấm Kết nối trước.",
            permanent=True,
            status_code=400,
        )
    bot_username = str(tg.get("bot_username") or "").strip()
    ts = time.time() if now is None else float(now)
    code = secrets.token_urlsafe(12)

    with _pair_lock:
        _active_pairing = {"code": code, "expires_at": ts + PAIRING_TTL_SECONDS}

    deep_link = f"https://t.me/{bot_username}?start={code}" if bot_username else ""
    return {
        "code": code,
        "bot_username": bot_username,
        "deep_link": deep_link,
        "expires_in": int(PAIRING_TTL_SECONDS),
    }


def _verify_and_consume_pairing_code(
    candidate: str,
    *,
    now: float | None = None,
    consume: bool = True,
) -> bool:
    global _active_pairing

    cand = (candidate or "").strip()
    if not cand:
        return False
    ts = time.time() if now is None else float(now)
    with _pair_lock:
        if _active_pairing is None:
            return False
        if ts > float(_active_pairing["expires_at"]):
            _active_pairing = None
            return False
        expected = str(_active_pairing["code"])
        if hmac.compare_digest(cand.encode("utf-8"), expected.encode("utf-8")):
            if consume:
                _active_pairing = None
            return True
        return False


def _clear_pairing_code_if_matches(candidate: str) -> None:
    global _active_pairing

    cand = (candidate or "").strip()
    with _pair_lock:
        if _active_pairing is not None and hmac.compare_digest(
            cand.encode("utf-8"), str(_active_pairing["code"]).encode("utf-8")
        ):
            _active_pairing = None


def _add_paired_chat_id(chat_id: str) -> None:
    """Thêm chat_id vào settings.automation.telegram_chat_ids an toàn khi ghi đồng thời."""
    with settings._lock:
        cfg = settings.load()
        raw_ids = str((cfg.get("automation") or {}).get("telegram_chat_ids") or "")
        existing = _parse_chat_ids(raw_ids)
        if chat_id not in existing:
            existing.append(chat_id)
            settings.save({"automation": {"telegram_chat_ids": ",".join(existing)}})


def send_text(
    bot_token: str,
    chat_id: str,
    text: str,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Gửi tin nhắn plain text (không dùng parse_mode, cắt tối đa 3900 ký tự)."""
    tok = validate_bot_token(bot_token)
    cid = str(chat_id or "").strip()
    if not _CHAT_ID_RE.fullmatch(cid):
        raise TelegramApiError("chat_id Telegram không hợp lệ", permanent=True, status_code=400)

    clean_text = truncate_redacted(str(text or ""), extra=(tok,), limit=MAX_TEXT_LENGTH)
    res = _telegram_call(
        tok,
        "sendMessage",
        json_body={"chat_id": cid, "text": clean_text},
        transport=transport,
        timeout=timeout,
    )
    return res if isinstance(res, dict) else {}


def send_test_message(*, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """Gửi tin nhắn thử tới tất cả chat_id đã ghép đôi (trả 422 nếu chưa có chat_id)."""
    tg = get_integration_secret("telegram")
    bot_token = str(tg.get("bot_token") or "").strip()
    if not bot_token:
        raise TelegramApiError("Chưa kết nối Telegram Bot.", permanent=True, status_code=400)

    auto = settings.load().get("automation") or {}
    chat_ids = _parse_chat_ids(str(auto.get("telegram_chat_ids") or ""))
    if not chat_ids:
        raise TelegramApiError(
            "Chưa có Chat ID nào được ghép đôi — hãy bấm Tạo link ghép đôi và gửi /start trong chat riêng với bot.",
            permanent=True,
            status_code=422,
        )

    msg = "AutoClip Studio: Kết nối Telegram Bot hoạt động bình thường!"
    for cid in chat_ids:
        send_text(bot_token, cid, msg, transport=transport)
    return {"ok": True, "sent_to": chat_ids, "count": len(chat_ids)}


def disconnect_bot() -> bool:
    """Ngắt kết nối Telegram Bot: xóa secret và tắt automation.telegram_enabled."""
    global _active_pairing

    existed = clear_integration_secret("telegram")
    settings.save({"automation": {"telegram_enabled": False}})
    with _pair_lock:
        _active_pairing = None
    return existed


def format_event_message(envelope: dict[str, Any]) -> str:
    """Định dạng sự kiện AutoClip thành tin nhắn plain text <= 3900 ký tự."""
    env = envelope if isinstance(envelope, dict) else {}
    event = str(env.get("event") or "")
    data = env.get("data") if isinstance(env.get("data"), dict) else {}

    lines = [f"[AutoClip-VN] {event}"]
    title = str(data.get("title") or "").strip()
    if title:
        lines.append(f"Tiêu đề: {title}")
    kind = str(data.get("kind") or data.get("platform") or "").strip()
    if kind:
        lines.append(f"Loại: {kind}")
    if data.get("job_id") is not None:
        lines.append(f"Job #{data['job_id']}")
    elif isinstance(data.get("job_ids"), list) and data["job_ids"]:
        lines.append(f"Jobs: {', '.join(str(x) for x in data['job_ids'][:10])}")
    if data.get("post_id") is not None:
        lines.append(f"Post #{data['post_id']}")
    status = str(data.get("status") or "").strip()
    if status:
        lines.append(f"Trạng thái: {status}")
    url = str(data.get("remote_url") or data.get("video_url") or data.get("export_url") or "").strip()
    if url:
        lines.append(f"Link: {url}")
    err = str(data.get("error") or "").strip()
    if err:
        lines.append(f"Lỗi: {redact_all(err)}")
    return truncate_redacted("\n".join(lines), limit=MAX_TEXT_LENGTH)


def telegram_status() -> dict[str, Any]:
    """Trả về trạng thái Telegram Bot (đã che bot_token)."""
    tg = get_integration_secret("telegram")
    cfg = settings.load()
    auto = cfg.get("automation") if isinstance(cfg.get("automation"), dict) else {}
    try:
        raw_uid = outbox.get_state("telegram_last_update_id")
    except sqlite3.Error:
        raw_uid = ""
    last_uid = int(raw_uid) if raw_uid.isascii() and raw_uid.isdigit() else 0

    return {
        "connected": bool(tg.get("bot_token")),
        "enabled": bool(auto.get("telegram_enabled")),
        "bot_username": str(tg.get("bot_username") or ""),
        "chat_ids": _parse_chat_ids(str(auto.get("telegram_chat_ids") or "")),
        "notify_events": str(auto.get("telegram_notify_events") or ""),
        "last_update_id": last_uid,
    }


def _parse_command(text: str, bot_username: str) -> tuple[str, str, bool]:
    """Tách lệnh (/cmd@bot -> /cmd) và phần đối số; trả về (cmd, arg, addressed_other_bot)."""
    if not text.startswith("/"):
        return "", text, False
    parts = text.split(None, 1)
    raw_cmd = parts[0]
    arg = parts[1].strip() if len(parts) > 1 else ""
    cmd_body = raw_cmd[1:]
    if "@" in cmd_body:
        cmd_name, mentioned = cmd_body.split("@", 1)
        if bot_username and mentioned.lower() != bot_username.lower():
            return "", "", True
    else:
        cmd_name = cmd_body
    return "/" + cmd_name.lower(), arg, False


def _handle_start_command(
    bot_token: str,
    chat_id: str,
    chat_type: str,
    arg: str,
    *,
    transport: httpx.BaseTransport | None,
    now: float | None,
) -> dict[str, Any]:
    if chat_type != "private":
        send_text(
            bot_token,
            chat_id,
            "Ghép đôi chỉ hỗ trợ trong chat riêng (private chat) với bot, không dùng trong nhóm.",
            transport=transport,
        )
        return {"action": "pair_rejected", "reason": "not_private", "chat_id": chat_id}

    if not arg:
        send_text(
            bot_token,
            chat_id,
            f"Chào bạn! Chat ID của bạn là {chat_id}. Hãy bấm Tạo link ghép đôi trong AutoClip Studio hoặc gửi /start <mã>.",
            transport=transport,
        )
        return {"action": "pair_rejected", "reason": "missing_code", "chat_id": chat_id}

    if not _verify_and_consume_pairing_code(arg, now=now, consume=False):
        send_text(
            bot_token,
            chat_id,
            f"Mã ghép đôi không hợp lệ hoặc đã hết hạn. Hãy tạo mã mới trong AutoClip Studio. (Chat ID: {chat_id})",
            transport=transport,
        )
        return {"action": "pair_rejected", "reason": "invalid_or_expired", "chat_id": chat_id}

    try:
        _add_paired_chat_id(chat_id)
    except ValueError as exc:
        send_text(
            bot_token,
            chat_id,
            truncate_redacted(f"Không lưu được Chat ID ghép đôi: {exc}", extra=(bot_token,), limit=500),
            transport=transport,
        )
        return {"action": "pair_error", "reason": "save_failed", "chat_id": chat_id}

    _clear_pairing_code_if_matches(arg)
    send_text(
        bot_token,
        chat_id,
        f"Đã kết nối thành công với AutoClip Studio! (Chat ID: {chat_id})\nGửi /help để xem danh sách lệnh.",
        transport=transport,
    )
    return {"action": "paired", "chat_id": chat_id}


def _help_text() -> str:
    return (
        "AutoClip Studio Bot — Lệnh hỗ trợ:\n"
        "/clip <link hoặc ytsearch1:từ khoá> — Tạo video chorus\n"
        "/notcao <link hoặc ytsearch1:từ khoá> — Tạo video Đo nốt cao\n"
        "/lyric <link hoặc ytsearch1:từ khoá> — Tạo Lyric video\n"
        "/discover <chủ đề> — Tìm nguồn video YouTube theo chủ đề\n"
        "/publish <post_id> — Đăng hoặc xuất gói bài đã duyệt\n"
        "/status — Xem số job đang chạy / đang chờ\n"
        "/queue — Xem chi tiết các job trong hàng đợi\n"
        "/help — Xem hướng dẫn\n"
        "(Hoặc dán trực tiếp link YouTube / ytsearch1:... để tạo job chorus)"
    )


def _handle_status_command(
    bot_token: str,
    chat_id: str,
    *,
    transport: httpx.BaseTransport | None,
) -> dict[str, Any]:
    running_jobs = db.list_jobs(["running"], limit=200)
    queued_jobs = db.list_jobs(["queued"], limit=200)
    lines = [
        "Trạng thái AutoClip Studio:",
        f"- Đang chạy: {len(running_jobs)}",
        f"- Đang chờ: {len(queued_jobs)}",
    ]
    for job in running_jobs[:5]:
        label = str(job.get("title") or job.get("kind") or "job")
        lines.append(f"  • #{job['id']} [{job.get('kind')}] {label}")
    send_text(bot_token, chat_id, "\n".join(lines), transport=transport)
    return {
        "action": "status",
        "running": len(running_jobs),
        "queued": len(queued_jobs),
        "chat_id": chat_id,
    }


def _handle_queue_command(
    bot_token: str,
    chat_id: str,
    *,
    transport: httpx.BaseTransport | None,
) -> dict[str, Any]:
    active = db.list_jobs(["running", "queued"], limit=20)
    if not active:
        send_text(bot_token, chat_id, "Hàng đợi hiện đang trống.", transport=transport)
        return {"action": "queue", "count": 0, "chat_id": chat_id}
    lines = [f"Hàng đợi hiện có {len(active)} job:"]
    for job in active[:10]:
        label = str(job.get("title") or job.get("source") or job.get("kind") or "job")[:60]
        lines.append(f"• #{job['id']} [{job.get('status')}] ({job.get('kind')}) {label}")
    send_text(bot_token, chat_id, "\n".join(lines), transport=transport)
    return {"action": "queue", "count": len(active), "chat_id": chat_id}


def _handle_discover_command(
    bot_token: str,
    chat_id: str,
    arg: str,
    *,
    transport: httpx.BaseTransport | None,
) -> dict[str, Any]:
    topic = (arg or "").strip()
    if not topic:
        send_text(bot_token, chat_id, "Cách dùng: /discover <chủ đề hoặc tên ca sĩ>", transport=transport)
        return {"action": "discover_usage", "chat_id": chat_id}
    from ..discover import service as discover_service
    from ..discover.search import YtDlpSearcher

    try:
        res = discover_service.discover(topic=topic, searcher=YtDlpSearcher())
    except Exception as exc:  # noqa: BLE001
        msg = redact_all(f"Tìm nguồn lỗi: {exc}")
        send_text(bot_token, chat_id, msg, transport=transport)
        return {"action": "discover_error", "error": msg, "chat_id": chat_id}

    cands = res.get("candidates") or []
    lines = [f"Discovery #{res['id']} — {topic} ({len(cands)} ứng viên):"]
    for c in cands[:5]:
        lines.append(f"• ID {c['id']} (điểm {c.get('score', 0)}): {str(c.get('title') or '')[:60]}")
    if cands:
        lines.append("Mở Studio -> Tìm nguồn để duyệt bản quyền và đưa vào hàng đợi.")
    send_text(bot_token, chat_id, "\n".join(lines), transport=transport)
    return {"action": "discover", "discovery_id": res["id"], "count": len(cands), "chat_id": chat_id}


def _handle_publish_command(
    bot_token: str,
    chat_id: str,
    arg: str,
    *,
    transport: httpx.BaseTransport | None,
) -> dict[str, Any]:
    raw_id = (arg or "").strip().lstrip("#")
    if not raw_id.isdigit():
        send_text(bot_token, chat_id, "Cách dùng: /publish <post_id>", transport=transport)
        return {"action": "publish_usage", "chat_id": chat_id}
    post_id = int(raw_id)
    from ..publish import service as publish_service

    try:
        post = publish_service.publish_post(post_id)
    except Exception as exc:  # noqa: BLE001
        msg = redact_all(f"Không đăng được bài #{post_id}: {exc}")
        send_text(bot_token, chat_id, msg, transport=transport)
        return {"action": "publish_error", "post_id": post_id, "error": msg, "chat_id": chat_id}

    target = post.get("remote_url") or post.get("export_path") or post.get("status")
    send_text(bot_token, chat_id, f"Đã xử lý bài #{post_id} -> {target}", transport=transport)
    return {"action": "publish", "post_id": post_id, "status": post.get("status"), "chat_id": chat_id}


def _handle_job_command(
    bot_token: str,
    chat_id: str,
    kind: str,
    arg: str,
    msg_date: Any,
    *,
    cmd: str,
    transport: httpx.BaseTransport | None,
    now: float | None,
    stale_after: float,
) -> dict[str, Any]:
    cur_now = time.time() if now is None else float(now)
    if (
        stale_after > 0
        and isinstance(msg_date, (int, float))
        and not isinstance(msg_date, bool)
        and float(msg_date) < cur_now - float(stale_after)
    ):
        return {"action": "skipped_stale", "kind": kind, "chat_id": chat_id}

    if not arg:
        send_text(
            bot_token,
            chat_id,
            f"Thiếu link hoặc từ khoá. Ví dụ: {cmd or '/clip'} https://youtube.com/watch?v=... hoặc ytsearch1:tên bài hát",
            transport=transport,
        )
        return {"action": "job_rejected", "reason": "missing_source", "kind": kind, "chat_id": chat_id}

    try:
        created = jobs_service.create_jobs_payload(
            kind,
            [arg],
            {},
            source_validator=validate_telegram_source,
        )
    except ValueError as exc:
        safe_err = redact_all(str(exc), extra=(bot_token,))
        send_text(bot_token, chat_id, f"Không thể tạo job ({kind}): {safe_err}", transport=transport)
        return {"action": "job_rejected", "reason": safe_err, "kind": kind, "chat_id": chat_id}

    job_id = created["ids"][0]
    send_text(
        bot_token,
        chat_id,
        f"Đã xếp hàng job #{job_id} ({kind})!\nNguồn: {arg}",
        transport=transport,
    )
    return {"action": "job_created", "job_id": job_id, "kind": kind, "chat_id": chat_id}


def handle_update(
    update: dict[str, Any],
    bot_token: str,
    *,
    bot_username: str = "",
    transport: httpx.BaseTransport | None = None,
    now: float | None = None,
    stale_after: float = 300.0,
) -> dict[str, Any]:
    """Xử lý 1 update Telegram (ghép đôi private chat, allowlist, lệnh an toàn & chống SSRF)."""
    msg = update.get("message") if isinstance(update, dict) else None
    if not isinstance(msg, dict):
        return {"action": "ignored", "reason": "no_message"}

    chat = msg.get("chat")
    if not isinstance(chat, dict) or chat.get("id") is None:
        return {"action": "ignored", "reason": "no_chat"}

    chat_id = str(chat["id"])
    chat_type = str(chat.get("type") or "").strip().lower()
    text = str(msg.get("text") or "").strip()
    if not text:
        return {"action": "ignored", "reason": "empty_text"}

    cmd, arg, other_bot = _parse_command(text, bot_username)
    if other_bot:
        return {"action": "ignored", "reason": "other_bot"}

    if cmd == "/start":
        return _handle_start_command(
            bot_token,
            chat_id,
            chat_type,
            arg,
            transport=transport,
            now=now,
        )

    auto = settings.load().get("automation") or {}
    allowed_chats = set(_parse_chat_ids(str(auto.get("telegram_chat_ids") or "")))
    if chat_id not in allowed_chats:
        return {"action": "ignored", "reason": "unauthorized", "chat_id": chat_id}

    if cmd == "/help":
        send_text(bot_token, chat_id, _help_text(), transport=transport)
        return {"action": "help", "chat_id": chat_id}

    if cmd == "/status":
        return _handle_status_command(bot_token, chat_id, transport=transport)

    if cmd == "/queue":
        return _handle_queue_command(bot_token, chat_id, transport=transport)

    if cmd == "/discover":
        return _handle_discover_command(bot_token, chat_id, arg, transport=transport)

    if cmd == "/publish":
        return _handle_publish_command(bot_token, chat_id, arg, transport=transport)

    if cmd in _COMMAND_KINDS:
        return _handle_job_command(
            bot_token,
            chat_id,
            _COMMAND_KINDS[cmd],
            arg,
            msg.get("date"),
            cmd=cmd,
            transport=transport,
            now=now,
            stale_after=stale_after,
        )

    if not cmd:
        if _HTTP_URL_RE.match(arg) or _YTSEARCH_RE.match(arg):
            return _handle_job_command(
                bot_token,
                chat_id,
                "chorus",
                arg,
                msg.get("date"),
                cmd="",
                transport=transport,
                now=now,
                stale_after=stale_after,
            )
        send_text(
            bot_token,
            chat_id,
            "Gửi link http(s)://..., ytsearch1:từ khoá, hoặc /help để xem hướng dẫn.",
            transport=transport,
        )
        return {"action": "hint", "chat_id": chat_id}

    send_text(bot_token, chat_id, "Lệnh không hỗ trợ. Gửi /help để xem danh sách lệnh.", transport=transport)
    return {"action": "unknown_command", "command": cmd, "chat_id": chat_id}


def poll_once(
    bot_token: str,
    *,
    offset: int = 0,
    poll_timeout: int = 10,
    http_timeout: float = 15.0,
    bot_username: str = "",
    transport: httpx.BaseTransport | None = None,
    stale_after: float = 300.0,
    now: float | None = None,
    should_continue: Callable[[], bool] | None = None,
) -> int:
    """Thực hiện 1 chu kỳ getUpdates, kiểm tra `should_continue`, lưu `telegram_last_update_id` sau mỗi update hợp lệ."""
    saved = outbox.get_state("telegram_last_update_id")
    cur_saved = int(saved) if saved.isascii() and saved.isdigit() else 0
    if offset > 0:
        next_offset = int(offset)
    else:
        next_offset = cur_saved + 1 if cur_saved > 0 else 0

    updates = _telegram_call(
        bot_token,
        "getUpdates",
        http_method="POST",
        json_body={
            "offset": next_offset,
            "timeout": int(poll_timeout),
            "allowed_updates": ["message"],
        },
        transport=transport,
        timeout=http_timeout,
    )
    if should_continue is not None and not should_continue():
        return next_offset
    if not isinstance(updates, list):
        return next_offset

    for upd in updates:
        if should_continue is not None and not should_continue():
            break
        if not isinstance(upd, dict):
            continue
        uid = upd.get("update_id")
        try:
            handle_update(
                upd,
                bot_token,
                bot_username=bot_username,
                transport=transport,
                now=now,
                stale_after=stale_after,
            )
        except TelegramApiError as exc:
            if not getattr(exc, "permanent", False):
                continue
        except Exception:  # noqa: BLE001
            continue

        if isinstance(uid, int) and not isinstance(uid, bool):
            if should_continue is not None and not should_continue():
                break
            if uid > cur_saved:
                outbox.set_state("telegram_last_update_id", str(uid))
                cur_saved = uid
            next_offset = max(next_offset, uid + 1)

    return next_offset

"""Luồng 1-Click Google Desktop OAuth + PKCE (S256) và quản lý phiên kết nối YouTube/Sheets."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import secrets
import threading
import time
from collections import OrderedDict
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
from fastapi import Request

from .. import settings
from ..publish.secrets import (
    clear_integration_secret,
    get_integration_secret,
    replace_secret,
    secrets_path,
    sensitive_values,
)
from ..webhooks.security import redact_all
from .google_defaults import resolve_google_client

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
CALLBACK_PATH = "/api/integrations/google/callback"

SCOPE_YOUTUBE_UPLOAD = "https://www.googleapis.com/auth/youtube.upload"
SCOPE_USERINFO_EMAIL = "https://www.googleapis.com/auth/userinfo.email"
SCOPE_SHEETS = "https://www.googleapis.com/auth/spreadsheets"
_YOUTUBE_SCOPES = frozenset({
    SCOPE_YOUTUBE_UPLOAD,
    "https://www.googleapis.com/auth/youtube",
    "https://www.googleapis.com/auth/youtube.force-ssl",
})

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_STATES = 10
_STATE_TTL = 600.0

_pkce_lock = threading.Lock()
_pkce_states: OrderedDict[str, dict[str, Any]] = OrderedDict()
_token_cache_lock = threading.Lock()
_token_cache: dict[tuple[str, str, str], tuple[str, float]] = {}

_CALLBACK_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'",
    "Content-Type": "text/html; charset=utf-8",
}

_OAUTH_ERROR_MESSAGES: dict[str, str] = {
    "access_denied": "Bạn đã hủy cấp quyền truy cập Google.",
    "invalid_request": "Yêu cầu ủy quyền Google không hợp lệ.",
    "unauthorized_client": "Google OAuth Client chưa được phép thực hiện yêu cầu này.",
    "unsupported_response_type": "Phương thức phản hồi OAuth không được hỗ trợ.",
    "invalid_scope": "Phạm vi quyền (scope) yêu cầu không hợp lệ.",
    "server_error": "Máy chủ Google OAuth đang gặp sự cố. Vui lòng thử lại.",
    "temporarily_unavailable": "Dịch vụ Google OAuth tạm thời gián đoạn. Vui lòng thử lại.",
}


class GoogleAuthError(RuntimeError):
    """Lỗi khi trao đổi hoặc làm mới token Google OAuth (đã redact bí mật)."""

    def __init__(self, message: str, *, status_code: int = 0, permanent: bool = False) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.permanent = bool(permanent)


def validate_public_url(raw: str) -> str:
    """Kiểm tra `AUTOCLIP_PUBLIC_URL`: chỉ cho phép http(s):// có host hợp lệ, không userinfo/query/fragment."""
    if not isinstance(raw, str):
        raise ValueError("AUTOCLIP_PUBLIC_URL phải là chuỗi URL hợp lệ")
    s = raw.strip()
    if not s:
        raise ValueError("AUTOCLIP_PUBLIC_URL không được để trống")
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in s):
        raise ValueError("AUTOCLIP_PUBLIC_URL chứa ký tự khoảng trắng hoặc điều khiển không hợp lệ")
    if "?" in s or "#" in s:
        raise ValueError("AUTOCLIP_PUBLIC_URL không được chứa query hoặc fragment")

    try:
        parsed = urlparse(s)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("AUTOCLIP_PUBLIC_URL không đúng định dạng URL") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("AUTOCLIP_PUBLIC_URL phải bắt đầu bằng http:// hoặc https://")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("AUTOCLIP_PUBLIC_URL không được chứa thông tin đăng nhập (user:pass)")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError("AUTOCLIP_PUBLIC_URL không được chứa query, params hoặc fragment")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValueError("AUTOCLIP_PUBLIC_URL thiếu hostname hợp lệ")

    host_fmt = f"[{hostname}]" if ":" in hostname else hostname
    default_port = 443 if scheme == "https" else 80
    port_fmt = f":{port}" if port is not None and port != default_port else ""
    path = (parsed.path or "").rstrip("/")
    return f"{scheme}://{host_fmt}{port_fmt}{path}"


def _parse_host_parts(raw_host: str) -> tuple[str, int | None]:
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F or c in ("@", "/", "\\", "?", "#") for c in raw_host):
        raise ValueError("Header Host không hợp lệ")
    try:
        parsed = urlparse("//" + raw_host)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Header Host không hợp lệ") from exc
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError("Header Host không hợp lệ")
    if parsed.path or parsed.params or parsed.query or parsed.fragment:
        raise ValueError("Header Host không hợp lệ")
    return hostname.lower().rstrip("."), port


def build_redirect_uri(request: Request) -> str:
    """Xác định `redirect_uri` khớp `window.location.origin` cho loopback hoặc `AUTOCLIP_PUBLIC_URL`."""
    scheme = (getattr(request.url, "scheme", None) or "http").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Scheme không hợp lệ: {scheme}")

    raw_host = (request.headers.get("host") or "").strip()
    if raw_host:
        hostname, port = _parse_host_parts(raw_host)
    else:
        url_host = (getattr(request.url, "hostname", None) or "").strip().lower().rstrip(".")
        if not url_host:
            raise ValueError("Thiếu Host trong request")
        hostname = url_host
        port = getattr(request.url, "port", None)

    if hostname in _LOOPBACK_HOSTS:
        host_fmt = f"[{hostname}]" if ":" in hostname else hostname
        default_port = 443 if scheme == "https" else 80
        port_fmt = f":{port}" if port is not None and port != default_port else ""
        return f"{scheme}://{host_fmt}{port_fmt}{CALLBACK_PATH}"

    raw_pub = os.getenv("AUTOCLIP_PUBLIC_URL", "").strip()
    if not raw_pub:
        raise ValueError("Request không từ loopback và chưa cấu hình AUTOCLIP_PUBLIC_URL")
    pub_url = validate_public_url(raw_pub)
    pub_host = (urlparse(pub_url).hostname or "").lower().rstrip(".")
    if hostname != pub_host:
        raise ValueError("Host của request không khớp với AUTOCLIP_PUBLIC_URL")
    return f"{pub_url}{CALLBACK_PATH}"


def _prune_pkce_states_locked(now: float) -> None:
    expired = [k for k, v in _pkce_states.items() if now - float(v.get("created_at", 0.0)) > _STATE_TTL]
    for k in expired:
        _pkce_states.pop(k, None)


def start_oauth(
    redirect_uri: str,
    *,
    include_sheets: bool = True,
    custom_client_id: str | None = None,
    custom_client_secret: str | None = None,
) -> dict[str, str]:
    """Khởi tạo phiên Google Desktop OAuth + PKCE (S256) và trả về `{auth_url, state}`."""
    eff_cid = (custom_client_id or "").strip() or None
    eff_csec = (custom_client_secret or "").strip() if custom_client_secret is not None else None
    if eff_cid is None:
        saved = get_integration_secret("youtube")
        if saved.get("use_custom_client") == "1" and saved.get("client_id"):
            eff_cid = saved["client_id"]
            if not eff_csec:
                eff_csec = saved.get("client_secret", "")
    elif not eff_csec:
        saved = get_integration_secret("youtube")
        if saved.get("client_id") == eff_cid:
            eff_csec = saved.get("client_secret", "")

    client_id, client_secret, use_custom = resolve_google_client(eff_cid, eff_csec)
    if not client_id:
        raise ValueError("Chưa cấu hình Google OAuth Client ID (mặc định hoặc tùy chỉnh).")

    scopes = [SCOPE_YOUTUBE_UPLOAD, SCOPE_USERINFO_EMAIL]
    if include_sheets:
        scopes.append(SCOPE_SHEETS)

    state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")

    now = time.time()
    with _pkce_lock:
        _prune_pkce_states_locked(now)
        while len(_pkce_states) >= _MAX_STATES:
            _pkce_states.popitem(last=False)
        _pkce_states[state] = {
            "code_verifier": code_verifier,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "client_secret": client_secret,
            "use_custom_client": bool(use_custom),
            "requested_scopes": scopes,
            "created_at": now,
        }

    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(scopes),
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
    }
    return {"auth_url": f"{GOOGLE_AUTH_URL}?{urlencode(params)}", "state": state}


def _safe_json_for_script(payload: dict[str, Any]) -> str:
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _render_callback_html(*, ok: bool, error: str = "", email: str = "") -> str:
    title = "Đã kết nối Google thành công" if ok else "Ủy quyền Google thất bại"
    detail = f"Tài khoản: {email}" if (ok and email) else ("Cửa sổ này sẽ tự đóng sau giây lát." if ok else error)
    payload = _safe_json_for_script({
        "type": "autoclip-oauth-done",
        "provider": "google",
        "ok": bool(ok),
        "error": error,
        "email": email,
    })
    heading_color = "#22c55e" if ok else "#ef4444"
    return (
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;"
        "display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:24px}"
        ".card{max-width:440px;background:#1e293b;border:1px solid #334155;border-radius:12px;"
        "padding:24px;text-align:center}"
        f"h1{{font-size:18px;margin:0 0 10px;color:{heading_color}}}"
        "p{font-size:14px;line-height:1.5;color:#cbd5e1;margin:0}</style></head><body>"
        f"<div class='card'><h1>{html.escape(title)}</h1>"
        f"<p>{html.escape(detail)}</p></div>"
        "<script>(function(){"
        f"var data={payload};"
        "try{if(window.opener){window.opener.postMessage(data,window.location.origin);}}catch(e){}"
        "setTimeout(function(){try{window.close();}catch(e){}},1200);"
        "})();</script></body></html>"
    )


def _fetch_userinfo_email(client: httpx.Client, access_token: str) -> str:
    try:
        resp = client.get(GOOGLE_USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"})
        if resp.status_code < 400 and resp.content:
            data = resp.json()
            if isinstance(data, dict):
                return str(data.get("email") or "").strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def handle_callback(
    code: str | None,
    state: str | None,
    error: str | None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
) -> tuple[int, str, dict]:
    """Xử lý Google OAuth callback: xác thực `state` single-use trước, chống XSS, lưu secret không kèm `access_token`."""
    state_key = (state or "").strip()
    now = time.time()
    entry: dict[str, Any] | None = None
    with _pkce_lock:
        _prune_pkce_states_locked(now)
        if state_key:
            entry = _pkce_states.pop(state_key, None)

    if entry is None:
        return (
            400,
            _render_callback_html(
                ok=False,
                error="Phiên ủy quyền không hợp lệ hoặc đã hết hạn. Vui lòng thử lại từ AutoClip Studio.",
            ),
            dict(_CALLBACK_HEADERS),
        )

    if error:
        msg = _OAUTH_ERROR_MESSAGES.get(str(error).strip(), "Ủy quyền Google thất bại. Vui lòng thử lại.")
        return 400, _render_callback_html(ok=False, error=msg), dict(_CALLBACK_HEADERS)

    clean_code = (code or "").strip()
    if not clean_code:
        return 400, _render_callback_html(ok=False, error="Thiếu mã xác thực từ Google."), dict(_CALLBACK_HEADERS)

    csec = str(entry.get("client_secret") or "")
    extra_secrets = tuple(x for x in (csec, str(entry.get("code_verifier") or ""), clean_code) if x)
    form_data: dict[str, str] = {
        "client_id": entry["client_id"],
        "code": clean_code,
        "code_verifier": entry["code_verifier"],
        "redirect_uri": entry["redirect_uri"],
        "grant_type": "authorization_code",
    }
    if csec:
        form_data["client_secret"] = csec

    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            resp = client.post(GOOGLE_TOKEN_URL, data=form_data)
            if resp.status_code >= 400:
                detail = redact_all(resp.text, extra=extra_secrets)[:200]
                status = 400 if resp.status_code < 500 else 502
                return (
                    status,
                    _render_callback_html(
                        ok=False,
                        error=f"Đổi mã Google OAuth thất bại (HTTP {resp.status_code}): {detail or 'lỗi phản hồi'}",
                    ),
                    dict(_CALLBACK_HEADERS),
                )
            tok_data = resp.json() if resp.content else {}
            if not isinstance(tok_data, dict):
                tok_data = {}
            access_token = str(tok_data.get("access_token") or "").strip()
            if not access_token:
                return (
                    502,
                    _render_callback_html(ok=False, error="Google OAuth không trả về access_token."),
                    dict(_CALLBACK_HEADERS),
                )
            email = _fetch_userinfo_email(client, access_token)
    except httpx.HTTPError as exc:
        safe_err = redact_all(f"Lỗi kết nối Google OAuth: {exc}", extra=extra_secrets)
        return 502, _render_callback_html(ok=False, error=safe_err), dict(_CALLBACK_HEADERS)
    except ValueError:
        return (
            502,
            _render_callback_html(ok=False, error="Phản hồi JSON từ Google OAuth không hợp lệ."),
            dict(_CALLBACK_HEADERS),
        )

    if "scope" in tok_data and tok_data["scope"] is not None:
        granted_scopes = [s for s in str(tok_data["scope"]).split() if s]
    else:
        granted_scopes = list(entry.get("requested_scopes") or [])

    prior = get_integration_secret("youtube")
    prior_email = str(prior.get("email") or "").strip()
    same_client = prior.get("client_id") == entry["client_id"]
    same_account = same_client and (not email or not prior_email or email.lower() == prior_email.lower())
    refresh_token = str(tok_data.get("refresh_token") or "").strip()
    if not refresh_token and same_account:
        refresh_token = str(prior.get("refresh_token") or "").strip()
    if not refresh_token:
        return (
            400,
            _render_callback_html(
                ok=False,
                error="Google không trả về refresh_token (hoặc tài khoản Google đã thay đổi). Hãy thu hồi quyền ứng dụng trong Google Account rồi kết nối lại.",
            ),
            dict(_CALLBACK_HEADERS),
        )

    if not email and same_client:
        email = prior_email

    secret_payload: dict[str, str] = {
        "client_id": entry["client_id"],
        "refresh_token": refresh_token,
        "scopes": " ".join(granted_scopes),
    }
    if csec:
        secret_payload["client_secret"] = csec
    if entry.get("use_custom_client"):
        secret_payload["use_custom_client"] = "1"
    if email:
        secret_payload["email"] = email
        secret_payload["account_name"] = email

    replace_secret("youtube", secret_payload)
    clear_token_cache()
    if SCOPE_SHEETS not in granted_scopes:
        try:
            cur_auto = settings.load().get("automation") or {}
            if cur_auto.get("google_sheets_enabled"):
                settings.save({"automation": {"google_sheets_enabled": False}})
        except ValueError:
            pass
    return 200, _render_callback_html(ok=True, email=email), dict(_CALLBACK_HEADERS)


def clear_token_cache(creds: dict[str, str] | None = None) -> None:
    """Xoá bộ nhớ đệm Google access_token (toàn bộ hoặc theo cặp client_id/refresh_token)."""
    with _token_cache_lock:
        if creds is None:
            _token_cache.clear()
            return
        cid = str(creds.get("client_id") or "").strip()
        rtok = str(creds.get("refresh_token") or "").strip()
        _token_cache.pop((str(secrets_path()), cid, rtok), None)


def refresh_google_access_token(
    creds: dict[str, str],
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
    _client: httpx.Client | None = None,
    use_cache: bool = True,
) -> str:
    """Làm mới `access_token` từ `refresh_token` (`client_secret` tùy chọn khi rỗng)."""
    cid = str((creds or {}).get("client_id") or "").strip()
    csec = str((creds or {}).get("client_secret") or "").strip()
    rtok = str((creds or {}).get("refresh_token") or "").strip()
    if not (cid and rtok):
        raise GoogleAuthError(
            "Thiếu thông tin Google OAuth (refresh_token hoặc client_id).",
            status_code=401,
            permanent=True,
        )

    cache_key = (str(secrets_path()), cid, rtok)
    if use_cache:
        with _token_cache_lock:
            cached = _token_cache.get(cache_key)
            if cached and time.monotonic() < cached[1]:
                return cached[0]

    form: dict[str, str] = {
        "client_id": cid,
        "refresh_token": rtok,
        "grant_type": "refresh_token",
    }
    if csec:
        form["client_secret"] = csec

    extra = sensitive_values(creds)
    try:
        if _client is not None:
            resp = _client.post(GOOGLE_TOKEN_URL, data=form)
        else:
            with httpx.Client(transport=transport, timeout=timeout) as client:
                resp = client.post(GOOGLE_TOKEN_URL, data=form)
    except httpx.HTTPError as exc:
        msg = redact_all(f"Không làm mới được Google token: {exc}", extra=extra)
        raise GoogleAuthError(msg, status_code=0, permanent=False) from exc

    if resp.status_code >= 400:
        if resp.status_code in (400, 401, 403):
            clear_token_cache(creds)
        body = redact_all(resp.text, extra=extra)[:300]
        permanent = resp.status_code in (400, 401, 403)
        raise GoogleAuthError(
            f"Google OAuth thất bại (HTTP {resp.status_code}): {body or 'lỗi phản hồi API'}",
            status_code=resp.status_code,
            permanent=permanent,
        )

    try:
        data = resp.json() if resp.content else {}
    except ValueError as exc:
        raise GoogleAuthError("Google OAuth trả về JSON không hợp lệ", status_code=502, permanent=False) from exc

    new_tok = str((data or {}).get("access_token") or "").strip() if isinstance(data, dict) else ""
    if not new_tok:
        raise GoogleAuthError("Google OAuth không trả về access_token", status_code=502, permanent=False)
    if use_cache:
        raw_exp = (data or {}).get("expires_in", 3600) if isinstance(data, dict) else 3600
        try:
            ttl = max(0.0, min(3000.0, float(raw_exp) - 120.0))
        except (TypeError, ValueError):
            ttl = 3000.0
        if ttl > 0.0:
            with _token_cache_lock:
                _token_cache[cache_key] = (new_tok, time.monotonic() + ttl)
    return new_tok


def google_status() -> dict[str, Any]:
    """Trả về trạng thái kết nối Google OAuth & Google Sheets đã ẩn toàn bộ bí mật."""
    creds = get_integration_secret("youtube")
    cfg = settings.load()
    auto = cfg.get("automation") or {}

    scopes = [s for s in str(creds.get("scopes") or "").split() if s]
    has_refresh = bool(creds.get("refresh_token") and creds.get("client_id"))
    has_access = bool(creds.get("access_token"))
    connected = has_refresh or has_access

    has_youtube = bool(connected and (not scopes or any(s in _YOUTUBE_SCOPES for s in scopes)))
    has_sheets = bool(connected and SCOPE_SHEETS in scopes)

    def_cid, _, _ = resolve_google_client()
    email = str(creds.get("email") or "")
    account_name = str(creds.get("account_name") or email)

    return {
        "connected": connected,
        "email": email,
        "account_name": account_name,
        "scopes": scopes,
        "has_youtube": has_youtube,
        "has_sheets": has_sheets,
        "has_default_client": bool(def_cid),
        "using_custom_client": creds.get("use_custom_client") == "1",
        "sheets_enabled": bool(auto.get("google_sheets_enabled", False)),
        "sheets_id": str(auto.get("google_sheets_id") or ""),
        "sheets_url": str(auto.get("google_sheets_url") or ""),
    }


def disconnect_google(*, transport: httpx.BaseTransport | None = None, timeout: float = 5.0) -> bool:
    """Thu hồi token Google (best-effort), xóa secret `'youtube'` và tắt `google_sheets_enabled`."""
    creds = get_integration_secret("youtube")
    token_to_revoke = str(creds.get("refresh_token") or creds.get("access_token") or "").strip()
    if token_to_revoke:
        try:
            with httpx.Client(transport=transport, timeout=timeout) as client:
                client.post(GOOGLE_REVOKE_URL, data={"token": token_to_revoke})
        except Exception:  # noqa: BLE001
            pass

    existed = clear_integration_secret("youtube")
    clear_token_cache(creds)
    try:
        settings.save({"automation": {"google_sheets_enabled": False}})
    except ValueError:
        pass
    return existed

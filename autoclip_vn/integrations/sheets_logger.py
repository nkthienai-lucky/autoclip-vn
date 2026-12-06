"""Ghi nhật ký sự kiện AutoClip lên Google Sheets (RAW mode chống Formula Injection, tự tạo tab thiếu)."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse

import httpx

from .. import settings
from ..publish.secrets import get_integration_secret, sensitive_values
from ..webhooks.security import redact_all
from .google_oauth import (
    GoogleAuthError,
    clear_token_cache,
    refresh_google_access_token,
)

SHEETS_API_BASE = "https://sheets.googleapis.com/v4/spreadsheets"
SHEET_TAB_NAME = "AutoClipEvents"
SPREADSHEET_TITLE = "AutoClip-VN — Nhật ký sự kiện"
SHEETS_HEADERS: tuple[str, ...] = (
    "delivery_id",
    "event",
    "timestamp",
    "job_id",
    "post_id",
    "kind",
    "title",
    "status",
    "video_url",
    "error",
)

_SHEET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,128}$")
_SHEET_URL_RE = re.compile(r"/spreadsheets/d/([A-Za-z0-9_-]{10,128})(?=[/?#]|$)")
_GOOGLE_SHEETS_HOSTS = frozenset({"docs.google.com", "sheets.google.com"})


class SheetsError(RuntimeError):
    """Lỗi thao tác Google Sheets API (phân biệt permanent vs transient để outbox retry an toàn)."""

    def __init__(self, message: str, *, permanent: bool = False, status_code: int = 0) -> None:
        super().__init__(message)
        self.permanent = bool(permanent)
        self.status_code = int(status_code)


def extract_sheet_id(raw_url_or_id: str) -> str:
    """Trích xuất và xác thực chặt Google Sheet ID (`[A-Za-z0-9_-]{10,128}`) chống Path Injection."""
    if not isinstance(raw_url_or_id, str):
        raise ValueError("Google Sheet ID hoặc URL phải là chuỗi")
    s = raw_url_or_id.strip()
    if not s:
        raise ValueError("Thiếu Google Sheet ID hoặc URL")

    if s.lower().startswith(("http://", "https://")) or "/spreadsheets/d/" in s:
        if s.lower().startswith(("http://", "https://")):
            try:
                parsed = urlparse(s)
            except ValueError as exc:
                raise ValueError("URL Google Sheet không hợp lệ") from exc
            host = (parsed.hostname or "").strip().lower()
            if host not in _GOOGLE_SHEETS_HOSTS:
                raise ValueError("URL phải thuộc docs.google.com hoặc sheets.google.com")
        match = _SHEET_URL_RE.search(s)
        if not match:
            raise ValueError("Không trích xuất được Google Sheet ID từ URL")
        candidate = match.group(1)
    else:
        candidate = s

    if not _SHEET_ID_RE.fullmatch(candidate):
        raise ValueError("Google Sheet ID không hợp lệ (chỉ chấp nhận 10..128 ký tự A-Za-z0-9_-)")
    return candidate


def _acquire_access_token(
    creds: dict[str, str],
    *,
    transport: httpx.BaseTransport | None,
    timeout: float,
    client: httpx.Client | None = None,
) -> str:
    if creds.get("refresh_token") and creds.get("client_id"):
        try:
            return refresh_google_access_token(
                creds,
                transport=transport,
                timeout=timeout,
                _client=client,
                use_cache=(transport is None),
            )
        except GoogleAuthError as exc:
            if exc.permanent:
                raise SheetsError(
                    "Phiên đăng nhập Google đã hết hạn/bị thu hồi — hãy bấm Kết nối lại Google.",
                    permanent=True,
                    status_code=exc.status_code or 401,
                ) from exc
            raise SheetsError(str(exc), permanent=False, status_code=exc.status_code) from exc

    tok = str(creds.get("access_token") or "").strip()
    if tok:
        return tok

    raise SheetsError(
        "Chưa kết nối tài khoản Google — hãy bấm Kết nối Google trước.",
        permanent=True,
        status_code=401,
    )


def _map_sheets_http_error(
    resp: httpx.Response,
    creds: dict[str, str],
    *,
    extra_secrets: tuple[str, ...] = (),
) -> SheetsError:
    status = int(resp.status_code)
    extra = tuple(sensitive_values(creds)) + tuple(extra_secrets)
    detail = redact_all(resp.text, extra=extra)[:200]

    if status == 403:
        return SheetsError(
            "Không có quyền ghi Google Sheet (403) — kiểm tra quyền Editor trên bảng tính hoặc dung lượng Google Drive đã đầy/quá giới hạn.",
            permanent=True,
            status_code=403,
        )
    if status == 404:
        return SheetsError(
            "Không tìm thấy Google Sheet (404) — kiểm tra lại link hoặc Sheet ID.",
            permanent=True,
            status_code=404,
        )
    if status == 401:
        return SheetsError(
            "Phiên đăng nhập Google đã hết hạn hoặc bị thu hồi (401) — hãy bấm Kết nối lại Google.",
            permanent=True,
            status_code=401,
        )
    if status == 400:
        return SheetsError(
            f"Yêu cầu Google Sheets không hợp lệ (400): {detail or 'dữ liệu/range không hợp lệ'}",
            permanent=True,
            status_code=400,
        )
    if status in (408, 429) or status >= 500:
        return SheetsError(
            f"Google Sheets tạm thời quá tải hoặc lỗi máy chủ (HTTP {status}): {detail or 'thử lại sau'}",
            permanent=False,
            status_code=status,
        )
    return SheetsError(
        f"Lỗi Google Sheets API (HTTP {status}): {detail or 'yêu cầu thất bại'}",
        permanent=400 <= status < 500,
        status_code=status,
    )


def _bold_header_row(
    client: httpx.Client,
    sheet_id: str,
    tab_id: int,
    token: str,
) -> None:
    try:
        client.post(
            f"{SHEETS_API_BASE}/{sheet_id}:batchUpdate",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "requests": [
                    {
                        "repeatCell": {
                            "range": {
                                "sheetId": int(tab_id),
                                "startRowIndex": 0,
                                "endRowIndex": 1,
                                "startColumnIndex": 0,
                                "endColumnIndex": len(SHEETS_HEADERS),
                            },
                            "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
                            "fields": "userEnteredFormat.textFormat.bold",
                        }
                    }
                ]
            },
        )
    except httpx.HTTPError:
        pass


def _write_header_row(
    client: httpx.Client,
    sheet_id: str,
    token: str,
    creds: dict[str, str],
) -> None:
    hdr_resp = client.put(
        f"{SHEETS_API_BASE}/{sheet_id}/values/{SHEET_TAB_NAME}!A1:J1?valueInputOption=RAW",
        headers={"Authorization": f"Bearer {token}"},
        json={"majorDimension": "ROWS", "values": [list(SHEETS_HEADERS)]},
    )
    if hdr_resp.status_code >= 400:
        raise _map_sheets_http_error(hdr_resp, creds, extra_secrets=(token,))


def _ensure_events_tab(
    client: httpx.Client,
    sheet_id: str,
    token: str,
    creds: dict[str, str],
) -> None:
    batch_resp = client.post(
        f"{SHEETS_API_BASE}/{sheet_id}:batchUpdate",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "requests": [
                {
                    "addSheet": {
                        "properties": {
                            "title": SHEET_TAB_NAME,
                            "gridProperties": {"frozenRowCount": 1},
                        }
                    }
                }
            ]
        },
    )
    tab_id: int | None = None
    if batch_resp.status_code >= 400:
        if "already exists" not in batch_resp.text.lower():
            raise _map_sheets_http_error(batch_resp, creds, extra_secrets=(token,))
    else:
        try:
            bjson = batch_resp.json() if batch_resp.content else {}
            replies = bjson.get("replies") if isinstance(bjson, dict) else None
            if isinstance(replies, list) and replies and isinstance(replies[0], dict):
                prop = (replies[0].get("addSheet") or {}).get("properties") or {}
                if isinstance(prop.get("sheetId"), int):
                    tab_id = prop["sheetId"]
        except ValueError:
            tab_id = None

    _write_header_row(client, sheet_id, token, creds)
    if tab_id is not None:
        _bold_header_row(client, sheet_id, tab_id, token)


def _cell(val: Any) -> str:
    return "" if val is None else str(val)


def _envelope_to_row(envelope: dict[str, Any], creds: dict[str, str]) -> list[str]:
    env = envelope if isinstance(envelope, dict) else {}
    data = env.get("data") if isinstance(env.get("data"), dict) else {}

    delivery_id = _cell(env.get("id") if env.get("id") is not None else env.get("delivery_id"))
    event = _cell(env.get("event"))
    timestamp = _cell(env.get("timestamp"))

    raw_job_id = data.get("job_id")
    if raw_job_id is None:
        job_ids = data.get("job_ids")
        if isinstance(job_ids, list) and job_ids:
            raw_job_id = job_ids[0]
        else:
            raw_job_id = ""
    job_id = _cell(raw_job_id)

    post_id = _cell(data.get("post_id")) if data.get("post_id") is not None else ""
    kind = _cell(data.get("kind") or data.get("platform") or "")
    title = _cell(data.get("title") or "")
    status = _cell(data.get("status") or "")
    video_url = _cell(data.get("remote_url") or data.get("video_url") or data.get("export_url") or "")
    raw_err = _cell(data.get("error") or "")
    error = redact_all(raw_err, extra=sensitive_values(creds)) if raw_err else ""

    return [delivery_id, event, timestamp, job_id, post_id, kind, title, status, video_url, error]


def create_events_spreadsheet(
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
) -> dict[str, str]:
    """Tạo Google Sheet `AutoClip-VN — Nhật ký sự kiện`, ghi header `AutoClipEvents` và lưu vào settings."""
    creds = get_integration_secret("youtube")
    token = ""
    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            token = _acquire_access_token(creds, transport=transport, timeout=timeout, client=client)
            resp = client.post(
                SHEETS_API_BASE,
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "properties": {"title": SPREADSHEET_TITLE},
                    "sheets": [
                        {
                            "properties": {
                                "sheetId": 0,
                                "title": SHEET_TAB_NAME,
                                "gridProperties": {"frozenRowCount": 1},
                            }
                        }
                    ],
                },
            )
            if resp.status_code >= 400:
                raise _map_sheets_http_error(resp, creds, extra_secrets=(token,))
            try:
                data = resp.json() if resp.content else {}
            except ValueError as exc:
                raise SheetsError(
                    "Google Sheets trả về JSON không hợp lệ",
                    permanent=False,
                    status_code=502,
                ) from exc
            if not isinstance(data, dict):
                data = {}
            raw_sid = str(data.get("spreadsheetId") or "").strip()
            try:
                sid = extract_sheet_id(raw_sid)
            except ValueError as exc:
                raise SheetsError(
                    "Google Sheets không trả về spreadsheetId hợp lệ",
                    permanent=False,
                    status_code=502,
                ) from exc

            surl = str(data.get("spreadsheetUrl") or f"https://docs.google.com/spreadsheets/d/{sid}/edit").strip()
            tab_id = 0
            sheets_list = data.get("sheets")
            if isinstance(sheets_list, list) and sheets_list and isinstance(sheets_list[0], dict):
                prop = sheets_list[0].get("properties") or {}
                if isinstance(prop.get("sheetId"), int):
                    tab_id = prop["sheetId"]

            _write_header_row(client, sid, token, creds)
            _bold_header_row(client, sid, tab_id, token)
    except httpx.HTTPError as exc:
        extra = tuple(sensitive_values(creds)) + ((token,) if token else ())
        raise SheetsError(
            redact_all(f"Lỗi mạng khi tạo Google Sheet: {exc}", extra=extra),
            permanent=False,
            status_code=0,
        ) from exc

    settings.save(
        {
            "automation": {
                "google_sheets_enabled": True,
                "google_sheets_id": sid,
                "google_sheets_url": surl,
            }
        }
    )
    return {"sheet_id": sid, "sheet_url": surl, "title": SPREADSHEET_TITLE}


def append_event_row(
    sheet_id: str,
    envelope: dict[str, Any],
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Ghi 1 dòng sự kiện với `valueInputOption=RAW` và tự tạo tab `AutoClipEvents` nếu thiếu."""
    sid = extract_sheet_id(sheet_id)
    creds = get_integration_secret("youtube")
    row = _envelope_to_row(envelope, creds)
    append_url = f"{SHEETS_API_BASE}/{sid}/values/{SHEET_TAB_NAME}!A:J:append?valueInputOption=RAW&insertDataOption=INSERT_ROWS"
    body = {"majorDimension": "ROWS", "values": [row]}

    token = ""
    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            token = _acquire_access_token(creds, transport=transport, timeout=timeout, client=client)
            resp = client.post(
                append_url,
                headers={"Authorization": f"Bearer {token}"},
                json=body,
            )
            if resp.status_code == 401 and creds.get("refresh_token"):
                clear_token_cache(creds)
                token = _acquire_access_token(creds, transport=transport, timeout=timeout, client=client)
                resp = client.post(
                    append_url,
                    headers={"Authorization": f"Bearer {token}"},
                    json=body,
                )
            if resp.status_code == 400 and "unable to parse range" in resp.text.lower():
                _ensure_events_tab(client, sid, token, creds)
                resp = client.post(
                    append_url,
                    headers={"Authorization": f"Bearer {token}"},
                    json=body,
                )
            if resp.status_code >= 400:
                raise _map_sheets_http_error(resp, creds, extra_secrets=(token,))
            res_json = resp.json() if resp.content else {}
    except httpx.HTTPError as exc:
        extra = tuple(sensitive_values(creds)) + ((token,) if token else ())
        raise SheetsError(
            redact_all(f"Lỗi mạng khi ghi Google Sheets: {exc}", extra=extra),
            permanent=False,
            status_code=0,
        ) from exc
    except ValueError:
        res_json = {}

    updated_range = ""
    if isinstance(res_json, dict):
        updates = res_json.get("updates")
        if isinstance(updates, dict):
            updated_range = str(updates.get("updatedRange") or "")
    return {"ok": True, "sheet_id": sid, "updated_range": updated_range}


def test_sheets_connection(
    *,
    sheet_url_or_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Ghi một dòng kiểm thử (`event="webhook.test"`) lên Google Sheet đã cấu hình."""
    raw = (sheet_url_or_id or "").strip()
    if not raw:
        auto = (settings.load().get("automation") or {})
        raw = str(auto.get("google_sheets_id") or auto.get("google_sheets_url") or "").strip()
    if not raw:
        raise SheetsError("Chưa cấu hình Google Sheet ID hoặc URL.", permanent=True, status_code=400)

    sid = extract_sheet_id(raw)
    delivery_id = str(uuid.uuid4())
    envelope = {
        "id": delivery_id,
        "event": "webhook.test",
        "timestamp": time.time(),
        "source": "autoclip-vn",
        "data": {
            "kind": "test",
            "title": "Kiểm tra kết nối AutoClip Studio",
            "status": "ok",
            "error": "",
        },
    }
    res = append_event_row(sid, envelope, transport=transport)
    return {**res, "delivery_id": delivery_id}

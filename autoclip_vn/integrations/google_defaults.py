"""Cấu hình Google Desktop OAuth Client mặc định, biến môi trường và custom override."""

from __future__ import annotations

import os

DEFAULT_GOOGLE_CLIENT_ID = ""
DEFAULT_GOOGLE_CLIENT_SECRET = ""


def resolve_google_client(
    custom_client_id: str | None = None,
    custom_client_secret: str | None = None,
) -> tuple[str, str, bool]:
    """Trả về `(client_id, client_secret, using_custom)` theo thứ tự ưu tiên:
    1. Custom override từ người dùng.
    2. Biến môi trường `AUTOCLIP_GOOGLE_CLIENT_ID` / `AUTOCLIP_GOOGLE_CLIENT_SECRET`.
    3. Hằng số mặc định `DEFAULT_GOOGLE_CLIENT_ID` / `DEFAULT_GOOGLE_CLIENT_SECRET`.
    """
    cid = (custom_client_id or "").strip()
    csec = (custom_client_secret or "").strip()
    if cid:
        return cid, csec, True

    env_id = os.getenv("AUTOCLIP_GOOGLE_CLIENT_ID", "").strip()
    env_sec = os.getenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", "").strip()
    if env_id:
        return env_id, env_sec, False

    return DEFAULT_GOOGLE_CLIENT_ID.strip(), DEFAULT_GOOGLE_CLIENT_SECRET.strip(), False

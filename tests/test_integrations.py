"""Kiểm thử Task 1: Secrets đa namespace thread-safe, settings automation.* và redaction."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from autoclip_vn import settings
from autoclip_vn.integrations.google_defaults import resolve_google_client
from autoclip_vn.publish import secrets as pub_secrets
from autoclip_vn.publish.models import CONNECTOR_PLATFORMS
from autoclip_vn.webhooks import security as wh_security


@pytest.fixture()
def int_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data_dir)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data_dir / "settings.json")
    monkeypatch.setattr(settings, "_corrupt", False)
    return data_dir


def test_secrets_namespaces_threadsafe_replace_and_redaction(int_env: Path):
    assert CONNECTOR_PLATFORMS == ("youtube", "tiktok")
    assert set(pub_secrets.SECRET_NAMESPACES) == {"youtube", "tiktok", "telegram"}

    # Lưu YouTube trước, sau đó lưu Telegram không được làm mất YouTube và ngược lại
    pub_secrets.save_secret(
        "youtube",
        {
            "client_id": "yt-cid-1",
            "client_secret": "GOCSPX-oldsecret00",
            "access_token": "ya29-stale-access-token",
            "refresh_token": "1//oldrefreshtoken0123456789",
            "account_name": "@OldChannel",
        },
    )
    tg = pub_secrets.save_integration_secret(
        "telegram",
        {"bot_token": "123456:ABCdefGHIjklMNOpqrsTUVwxyz1234", "bot_username": "AutoClipVNBot"},
    )
    assert tg["bot_username"] == "AutoClipVNBot"
    assert pub_secrets.get_secret("youtube")["access_token"] == "ya29-stale-access-token"
    assert "telegram" not in pub_secrets.load_secrets()  # backward compat cho CONNECTOR_PLATFORMS

    # Sai namespace / sai key cho namespace phải raise ValueError
    with pytest.raises(ValueError):
        pub_secrets.save_secret("youtube", {"bot_token": "x"})
    with pytest.raises(ValueError):
        pub_secrets.save_secret("telegram", {"bot_token": "x"})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pub_secrets.save_integration_secret("telegram", {"client_id": "x"})

    # replace_secret xóa sạch access_token cũ và giữ nguyên sibling namespace "telegram"
    replaced = pub_secrets.replace_secret(
        "youtube",
        {
            "client_id": "cid",
            "client_secret": "GOCSPX-abc123xyz99",
            "refresh_token": "1//refreshtokenvalue0123456789",
            "use_custom_client": "1",
            "email": "u@example.com",
        },
    )
    assert "access_token" not in replaced
    yt_saved = pub_secrets.get_secret("youtube")
    assert "access_token" not in yt_saved
    assert yt_saved["email"] == "u@example.com"
    assert yt_saved["use_custom_client"] == "1"
    assert pub_secrets.get_integration_secret("telegram")["bot_token"] == "123456:ABCdefGHIjklMNOpqrsTUVwxyz1234"

    # connector_status()["youtube"]["configured"] là True ngay cả khi thiếu client_secret
    pub_secrets.replace_secret(
        "youtube",
        {
            "client_id": "cid-no-secret",
            "refresh_token": "1//refreshtokenvalue0123456789",
            "use_custom_client": "1",
        },
    )
    st = pub_secrets.connector_status()
    assert st["youtube"]["configured"] is True
    assert st["youtube"]["has_refresh_token"] is True

    # sensitive_values bỏ qua NON_SENSITIVE_KEYS và chuỗi ngắn < 4, sắp xếp dài trước
    sv = pub_secrets.sensitive_values(
        {
            "client_id": "cid-1234",
            "client_secret": "GOCSPX-abc123xyz99",
            "use_custom_client": "1",
            "email": "u@example.com",
            "account_name": "@MyChan",
            "scopes": "youtube.upload",
            "bot_username": "AutoClipVNBot",
        }
    )
    assert sv == ("GOCSPX-abc123xyz99", "cid-1234")

    # redact che token Google/Telegram và không bao giờ thay "1" trong "HTTP 401"
    red = pub_secrets.redact(
        "HTTP 401 GOCSPX-abc123xyz99 123456:ABCdefGHIjklMNOpqrsTUVwxyz1234",
        extra=("1",),
    )
    assert red == "HTTP 401 *** ***"

    # webhooks.redact_all cũng quét telegram namespace và bỏ qua NON_SENSITIVE_KEYS
    wh_red = wh_security.redact_all(
        "HTTP 401 bot123456:ABCdefGHIjklMNOpqrsTUVwxyz1234 1//refreshtokenvalue0123456789 u@example.com"
    )
    assert wh_red == "HTTP 401 *** *** u@example.com"

    # Connectors không bao giờ làm hỏng "HTTP 401" khi creds có use_custom_client="1"
    import httpx
    from autoclip_vn.publish.connectors import PublishError, TikTokConnector, YouTubeShortsConnector
    from autoclip_vn.publish.models import Post

    vid = int_env.parent / "demo.mp4"
    vid.write_bytes(b"mp4")
    post_yt = Post(id=1, job_id=1, platform="youtube", title="Demo", description="Desc")
    yt_conn = YouTubeShortsConnector(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad Bearer ya29-secret-tok-123"))
    )
    with pytest.raises(PublishError) as yt_exc:
        yt_conn.publish(post_yt, vid, {"access_token": "ya29-secret-tok-123", "use_custom_client": "1"})
    assert "HTTP 401" in str(yt_exc.value) and "ya29-secret-tok-123" not in str(yt_exc.value)

    post_tk = Post(id=2, job_id=1, platform="tiktok", title="Demo", description="Desc")
    tk_conn = TikTokConnector(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad act_tiktok_secret_999"))
    )
    with pytest.raises(PublishError) as tk_exc:
        tk_conn.publish(post_tk, vid, {"access_token": "act_tiktok_secret_999", "use_custom_client": "1"})
    assert "HTTP 401" in str(tk_exc.value) and "act_tiktok_secret_999" not in str(tk_exc.value)

    # Secret cắt ngang biên 300 ký tự trong _http_err phải được redact TRƯỚC khi cắt [:300]
    straddle_secret = "GOCSPX-straddle300secret99"
    straddle_body = ("e" * 292) + straddle_secret + " trailing"
    yt_straddle = YouTubeShortsConnector(
        transport=httpx.MockTransport(lambda req: httpx.Response(400, text=straddle_body))
    )
    with pytest.raises(PublishError) as straddle_exc:
        yt_straddle.publish(post_yt, vid, {"access_token": "ya29-valid-tok-123", "client_secret": straddle_secret})
    assert "GOCSPX-" not in str(straddle_exc.value)
    assert "straddle300" not in str(straddle_exc.value)
    assert str(straddle_exc.value).endswith("*** trai")

    # clear_secret chỉ xóa platform chỉ định, giữ telegram
    assert pub_secrets.clear_secret("youtube") is True
    assert pub_secrets.get_secret("youtube") == {}
    assert pub_secrets.get_integration_secret("telegram")["bot_username"] == "AutoClipVNBot"
    assert pub_secrets.clear_integration_secret("telegram") is True
    assert pub_secrets.get_integration_secret("telegram") == {}

    # Quyền file 0600 và thread-safety khi ghi đồng thời từ nhiều luồng
    p = pub_secrets.secrets_path()
    assert (os.stat(p).st_mode & 0o777) == 0o600

    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def _worker(idx: int) -> None:
        try:
            barrier.wait()
            for j in range(10):
                if idx % 2 == 0:
                    pub_secrets.save_integration_secret("telegram", {"bot_token": f"10000{idx}:ABCdefGHIjklMNOpqrsTUVwxyz_{j:02d}"})
                else:
                    pub_secrets.save_secret("youtube", {"client_id": f"cid-{idx}-{j}"})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert "youtube" in raw and "telegram" in raw


def test_settings_automation_defaults_and_validation(int_env: Path):
    cfg = settings.load()
    auto = cfg["automation"]
    assert auto["google_sheets_enabled"] is False
    assert auto["telegram_enabled"] is False
    assert auto["auto_publish_enabled"] is False
    assert auto["daily_discover_enabled"] is False
    assert auto["auto_publish_interval_min"] == 5
    assert auto["daily_discover_hour"] == 8
    assert auto["daily_discover_minute"] == 0
    assert auto["telegram_notify_events"] == "job.done,job.failed,post.published,post.failed"

    # Từ chối bool/int sai kiểu và định dạng không hợp lệ
    for bad_patch in (
        {"automation": {"auto_publish_enabled": "yes"}},
        {"automation": {"auto_publish_enabled": 1}},
        {"automation": {"auto_publish_interval_min": True}},
        {"automation": {"auto_publish_interval_min": 0}},
        {"automation": {"auto_publish_interval_min": 61}},
        {"automation": {"daily_discover_hour": 24}},
        {"automation": {"daily_discover_minute": 60}},
        {"automation": {"google_sheets_id": "../bad"}},
        {"automation": {"telegram_chat_ids": "abc"}},
        {"automation": {"telegram_notify_events": "bad.event"}},
    ):
        with pytest.raises(ValueError):
            settings.save(bad_patch)

    # Chấp nhận chat_ids hợp lệ và tự trích xuất google_sheets_id từ Sheets URL khi id còn trống
    saved = settings.save(
        {
            "automation": {
                "telegram_chat_ids": "5828613954, -100123456",
                "google_sheets_url": "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit#gid=0",
            }
        }
    )
    assert saved["automation"]["telegram_chat_ids"] == "5828613954,-100123456"
    assert saved["automation"]["google_sheets_id"] == "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"


def test_resolve_google_client_precedence(monkeypatch: pytest.MonkeyPatch):
    from autoclip_vn.integrations import google_defaults

    monkeypatch.setattr(google_defaults, "DEFAULT_GOOGLE_CLIENT_ID", "def-cid")
    monkeypatch.setattr(google_defaults, "DEFAULT_GOOGLE_CLIENT_SECRET", "def-csec")
    monkeypatch.delenv("AUTOCLIP_GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", raising=False)

    # 3. Module defaults
    assert resolve_google_client() == ("def-cid", "def-csec", False)

    # 2. Env vars override module defaults
    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_ID", "env-cid")
    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", "env-csec")
    assert resolve_google_client() == ("env-cid", "env-csec", False)

    # 1. Custom params override env vars & defaults
    assert resolve_google_client("custom-cid", "custom-csec") == ("custom-cid", "custom-csec", True)


def _make_request(scheme: str = "http", host: str = "127.0.0.1:8765", path: str = "/api/integrations/google/start"):
    from starlette.requests import Request

    headers = [(b"host", host.encode("latin-1"))] if host else []
    scope = {
        "type": "http",
        "method": "POST",
        "scheme": scheme,
        "path": path,
        "headers": headers,
        "query_string": b"",
    }
    return Request(scope)


def test_google_oauth_pkce_redirect_and_granular_scopes(int_env: Path, monkeypatch: pytest.MonkeyPatch):
    import base64
    import hashlib
    from urllib.parse import parse_qs, urlparse

    import httpx
    from autoclip_vn.integrations import google_oauth
    from autoclip_vn.publish.connectors import YouTubeShortsConnector
    from autoclip_vn.publish.models import Post

    # validate_public_url
    assert google_oauth.validate_public_url("https://studio.example.com/") == "https://studio.example.com"
    for bad_url in (
        "",
        "ftp://studio.example.com",
        "https://user:pass@studio.example.com",
        "https://studio.example.com?x=1",
        "https://studio.example.com#frag",
    ):
        with pytest.raises(ValueError):
            google_oauth.validate_public_url(bad_url)

    # build_redirect_uri: từ chối non-loopback khi chưa có AUTOCLIP_PUBLIC_URL
    monkeypatch.delenv("AUTOCLIP_PUBLIC_URL", raising=False)
    with pytest.raises(ValueError):
        google_oauth.build_redirect_uri(_make_request(host="evil.example.com"))

    # IPv6 loopback có và không có port (không bao giờ ra :None)
    assert (
        google_oauth.build_redirect_uri(_make_request(host="[::1]:8765"))
        == "http://[::1]:8765/api/integrations/google/callback"
    )
    ipv6_no_port = google_oauth.build_redirect_uri(_make_request(host="[::1]"))
    assert ipv6_no_port == "http://[::1]/api/integrations/google/callback"
    assert ":None" not in ipv6_no_port
    assert (
        google_oauth.build_redirect_uri(_make_request(scheme="http", host="127.0.0.1:80"))
        == "http://127.0.0.1/api/integrations/google/callback"
    )

    # AUTOCLIP_PUBLIC_URL chỉ dùng khi host khớp hoặc giữ nguyên loopback
    monkeypatch.setenv("AUTOCLIP_PUBLIC_URL", "https://studio.example.com")
    with pytest.raises(ValueError):
        google_oauth.build_redirect_uri(_make_request(host="other.example.com"))
    assert (
        google_oauth.build_redirect_uri(_make_request(scheme="http", host="studio.example.com"))
        == "https://studio.example.com/api/integrations/google/callback"
    )
    assert (
        google_oauth.build_redirect_uri(_make_request(host="127.0.0.1:8765"))
        == "http://127.0.0.1:8765/api/integrations/google/callback"
    )

    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_ID", "cid-desktop-1")
    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", "GOCSPX-desktop-secret-1")

    redir = google_oauth.build_redirect_uri(_make_request(host="127.0.0.1:8765"))
    started = google_oauth.start_oauth(redir, include_sheets=True)
    parsed_auth = urlparse(started["auth_url"])
    q = parse_qs(parsed_auth.query)
    assert q["code_challenge_method"] == ["S256"]
    assert q["access_type"] == ["offline"]
    assert q["prompt"] == ["consent"]
    assert q["include_granted_scopes"] == ["true"]
    assert "https://www.googleapis.com/auth/spreadsheets" in q["scope"][0]

    captured_token_forms: list[dict[str, str]] = []
    token_responses = [
        # Lần 1: user bỏ tick Google Sheets -> chỉ trả youtube.upload + userinfo.email
        {
            "access_token": "ya29-short-lived-1",
            "refresh_token": "1//refresh-token-first-123456",
            "scope": "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/userinfo.email",
        },
        # Lần 2: re-consent cùng client_id nhưng Google không trả refresh_token mới
        {
            "access_token": "ya29-short-lived-2",
            "scope": (
                "https://www.googleapis.com/auth/youtube.upload "
                "https://www.googleapis.com/auth/userinfo.email "
                "https://www.googleapis.com/auth/spreadsheets"
            ),
        },
    ]

    def oauth_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com" and req.url.path == "/token":
            form = {k: v[0] for k, v in parse_qs(req.content.decode("utf-8")).items()}
            captured_token_forms.append(form)
            return httpx.Response(200, json=token_responses.pop(0))
        if req.url.host == "www.googleapis.com" and req.url.path == "/oauth2/v2/userinfo":
            return httpx.Response(200, json={"email": "creator@example.com"})
        if req.url.host == "oauth2.googleapis.com" and req.url.path == "/revoke":
            return httpx.Response(200, text="")
        return httpx.Response(404)

    transport = httpx.MockTransport(oauth_handler)
    code_1, html_1, hdrs_1 = google_oauth.handle_callback("auth-code-1", started["state"], None, transport=transport)
    assert code_1 == 200
    assert hdrs_1.get("Cache-Control") == "no-store"
    assert hdrs_1.get("X-Frame-Options") == "DENY"
    assert "default-src 'none'" in hdrs_1.get("Content-Security-Policy", "")
    assert "autoclip-oauth-done" in html_1

    # Kiểm tra code_verifier gửi lên /token khớp S256 code_challenge
    form_1 = captured_token_forms[0]
    assert form_1["client_secret"] == "GOCSPX-desktop-secret-1"
    expected_chal = (
        base64.urlsafe_b64encode(hashlib.sha256(form_1["code_verifier"].encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert expected_chal == q["code_challenge"][0]

    st1 = google_oauth.google_status()
    assert st1["connected"] is True
    assert st1["has_youtube"] is True
    assert st1["has_sheets"] is False
    assert st1["email"] == "creator@example.com"
    saved_yt = pub_secrets.get_integration_secret("youtube")
    assert saved_yt["refresh_token"] == "1//refresh-token-first-123456"
    assert "access_token" not in saved_yt

    # Re-consent không trả refresh_token mới -> giữ nguyên refresh_token cũ cùng client_id
    started_2 = google_oauth.start_oauth(redir, include_sheets=True)
    code_2, _, _ = google_oauth.handle_callback("auth-code-2", started_2["state"], None, transport=transport)
    assert code_2 == 200
    st2 = google_oauth.google_status()
    assert st2["has_sheets"] is True
    assert pub_secrets.get_integration_secret("youtube")["refresh_token"] == "1//refresh-token-first-123456"

    # refresh_google_access_token & YouTubeShortsConnector hỗ trợ refresh không có client_secret (Desktop PKCE/test)
    refresh_forms: list[dict[str, str]] = []

    def refresh_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com" and req.url.path == "/token":
            refresh_forms.append({k: v[0] for k, v in parse_qs(req.content.decode("utf-8")).items()})
            return httpx.Response(200, json={"access_token": "ya29-no-secret-fresh"})
        if req.method == "POST":
            return httpx.Response(200, headers={"Location": "https://upload.youtube.local/s/1"})
        if req.method == "PUT":
            return httpx.Response(200, json={"id": "ytNoSec123"})
        return httpx.Response(404)

    rt_transport = httpx.MockTransport(refresh_handler)
    tok = google_oauth.refresh_google_access_token(
        {"client_id": "cid-pkce-only", "refresh_token": "1//rtok-pkce-only-12345"},
        transport=rt_transport,
    )
    assert tok == "ya29-no-secret-fresh"
    assert "client_secret" not in refresh_forms[0]

    vid = int_env.parent / "pkce.mp4"
    vid.write_bytes(b"mp4")
    res_yt = YouTubeShortsConnector(transport=rt_transport).publish(
        Post(id=9, job_id=1, platform="youtube", title="PKCE", description="Desc"),
        vid,
        {"client_id": "cid-pkce-only", "refresh_token": "1//rtok-pkce-only-12345"},
    )
    assert res_yt.remote_id == "ytNoSec123"

    # disconnect_google xóa secret và tắt google_sheets_enabled
    settings.save({"automation": {"google_sheets_enabled": True}})
    assert google_oauth.disconnect_google(transport=transport) is True
    assert pub_secrets.get_integration_secret("youtube") == {}
    assert settings.load()["automation"]["google_sheets_enabled"] is False


def test_google_oauth_callback_xss_and_single_use_state(int_env: Path, monkeypatch: pytest.MonkeyPatch):
    from autoclip_vn.integrations import google_oauth

    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_ID", "cid-xss")
    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", "GOCSPX-xss-secret-1")

    xss_payload = "</script><img src=x onerror=alert(1)>"
    status_bad, html_bad, hdrs_bad = google_oauth.handle_callback(
        code="c",
        state="bad",
        error=xss_payload,
    )
    assert status_bad == 400
    assert hdrs_bad.get("Cache-Control") == "no-store"
    assert hdrs_bad.get("X-Frame-Options") == "DENY"
    assert "default-src 'none'" in hdrs_bad.get("Content-Security-Policy", "")
    assert "</script><img" not in html_bad
    assert "onerror" not in html_bad
    assert "alert(1)" not in html_bad

    # State hợp lệ + error chứa XSS -> vẫn trả 400 không phản chiếu raw error, và dùng lại lần 2 phải fail
    started = google_oauth.start_oauth("http://127.0.0.1:8765/api/integrations/google/callback")
    s1, h1, _ = google_oauth.handle_callback(code=None, state=started["state"], error=xss_payload)
    assert s1 == 400
    assert "onerror" not in h1
    assert "</script><img" not in h1

    # Single-use: dùng lại state lần 2 phải bị từ chối
    s2, h2, _ = google_oauth.handle_callback(code="c", state=started["state"], error=None)
    assert s2 == 400
    assert "onerror" not in h2


def test_sheets_logger_raw_mapping_autocreate_and_errors(int_env: Path):
    import httpx
    from autoclip_vn.integrations import sheets_logger

    pub_secrets.replace_secret(
        "youtube",
        {
            "client_id": "cid-sheets",
            "client_secret": "GOCSPX-sheets-sec-99",
            "refresh_token": "1//sheets-rtok-0123456789",
            "scopes": "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/spreadsheets",
        },
    )

    # extract_sheet_id
    sid = "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"
    assert (
        sheets_logger.extract_sheet_id(
            f"https://docs.google.com/spreadsheets/d/{sid}/edit#gid=0"
        )
        == sid
    )
    assert sheets_logger.extract_sheet_id(sid) == sid
    for bad_sid in ("../bad", "abc?foo=1", "short", f"https://evil.com/spreadsheets/d/{sid}"):
        with pytest.raises(ValueError):
            sheets_logger.extract_sheet_id(bad_sid)

    assert len(sheets_logger.SHEETS_HEADERS) == 10
    assert sheets_logger.SHEETS_HEADERS == (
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

    # create_events_spreadsheet
    create_calls: list[tuple[str, str, dict]] = []

    def create_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com" and req.url.path == "/token":
            return httpx.Response(200, json={"access_token": "ya29-sheets-tok"})
        body = json.loads(req.content.decode("utf-8")) if req.content else {}
        create_calls.append((req.method, str(req.url), body))
        if req.method == "POST" and req.url.path == "/v4/spreadsheets":
            return httpx.Response(
                200,
                json={
                    "spreadsheetId": sid,
                    "spreadsheetUrl": f"https://docs.google.com/spreadsheets/d/{sid}/edit",
                    "sheets": [{"properties": {"sheetId": 0, "title": "AutoClipEvents"}}],
                },
            )
        return httpx.Response(200, json={})

    created = sheets_logger.create_events_spreadsheet(transport=httpx.MockTransport(create_handler))
    assert created["sheet_id"] == sid
    assert settings.load()["automation"]["google_sheets_enabled"] is True
    assert settings.load()["automation"]["google_sheets_id"] == sid
    put_hdr = [c for c in create_calls if c[0] == "PUT" and "A1:J1" in c[1]]
    assert len(put_hdr) == 1
    assert "valueInputOption=RAW" in put_hdr[0][1]
    assert put_hdr[0][2]["values"] == [list(sheets_logger.SHEETS_HEADERS)]

    # append_event_row: 400 Unable to parse range -> auto-create AutoClipEvents tab + retry once
    append_attempts = 0
    captured_rows: list[tuple[str, list[str]]] = []

    def append_handler(req: httpx.Request) -> httpx.Response:
        nonlocal append_attempts
        if req.url.host == "oauth2.googleapis.com" and req.url.path == "/token":
            return httpx.Response(200, json={"access_token": "ya29-sheets-tok"})
        body = json.loads(req.content.decode("utf-8")) if req.content else {}
        if req.method == "POST" and ":append" in req.url.path:
            append_attempts += 1
            if append_attempts == 1:
                return httpx.Response(
                    400,
                    json={"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Unable to parse range: AutoClipEvents!A:J"}},
                )
            captured_rows.append((str(req.url), body["values"][0]))
            return httpx.Response(200, json={"updates": {"updatedRange": "AutoClipEvents!A2:J2"}})
        if req.method == "POST" and ":batchUpdate" in req.url.path:
            return httpx.Response(200, json={"replies": [{"addSheet": {"properties": {"sheetId": 42}}}]})
        if req.method == "PUT" and "A1:J1" in req.url.path:
            captured_rows.append((str(req.url), body["values"][0]))
            return httpx.Response(200, json={})
        return httpx.Response(404)

    tr_append = httpx.MockTransport(append_handler)
    # post.* với formula injection attempt
    sheets_logger.append_event_row(
        sid,
        {
            "id": "deliv-post-1",
            "event": "post.published",
            "timestamp": 1700000001,
            "data": {
                "post_id": 12,
                "job_id": 5,
                "platform": "youtube",
                "title": '=IMPORTXML("https://evil.example/x","//a")',
                "status": "published",
                "remote_url": "https://www.youtube.com/shorts/abc",
                "error": "",
            },
        },
        transport=tr_append,
    )
    assert append_attempts == 2
    assert captured_rows[0][1] == list(sheets_logger.SHEETS_HEADERS)
    post_url, post_row = captured_rows[1]
    assert "valueInputOption=RAW" in post_url
    assert "insertDataOption=INSERT_ROWS" in post_url
    assert post_row == [
        "deliv-post-1",
        "post.published",
        "1700000001",
        "5",
        "12",
        "youtube",
        '=IMPORTXML("https://evil.example/x","//a")',
        "published",
        "https://www.youtube.com/shorts/abc",
        "",
    ]

    # job.* & discover.approved mapping
    sheets_logger.append_event_row(
        sid,
        {
            "id": "deliv-job-1",
            "event": "job.done",
            "timestamp": 1700000002,
            "data": {
                "job_id": 8,
                "kind": "chorus",
                "title": "Điệp khúc",
                "status": "done",
                "video_url": "/files/8/video.mp4",
                "error": "",
            },
        },
        transport=tr_append,
    )
    assert captured_rows[-1][1] == [
        "deliv-job-1",
        "job.done",
        "1700000002",
        "8",
        "",
        "chorus",
        "Điệp khúc",
        "done",
        "/files/8/video.mp4",
        "",
    ]

    sheets_logger.append_event_row(
        sid,
        {
            "id": "deliv-disc-1",
            "event": "discover.approved",
            "timestamp": 1700000003,
            "data": {
                "discovery_id": 3,
                "kind": "notcao",
                "job_ids": [21, 22],
                "count": 2,
            },
        },
        transport=tr_append,
    )
    assert captured_rows[-1][1] == [
        "deliv-disc-1",
        "discover.approved",
        "1700000003",
        "21",
        "",
        "notcao",
        "",
        "",
        "",
        "",
    ]

    # test_sheets_connection gửi webhook.test
    test_res = sheets_logger.test_sheets_connection(transport=tr_append)
    assert test_res["ok"] is True
    assert captured_rows[-1][1][1] == "webhook.test"

    # 403 PERMISSION_DENIED -> SheetsError(permanent=True) với hướng dẫn Drive/quyền tiếng Việt
    def err_403_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "ya29-sheets-tok"})
        return httpx.Response(403, json={"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "Forbidden"}})

    with pytest.raises(sheets_logger.SheetsError) as exc_403:
        sheets_logger.append_event_row(
            sid,
            {"id": "d403", "event": "webhook.test", "timestamp": 1, "data": {}},
            transport=httpx.MockTransport(err_403_handler),
        )
    assert exc_403.value.permanent is True
    assert exc_403.value.status_code == 403
    assert "Drive" in str(exc_403.value) or "quyền" in str(exc_403.value)

    # 429 -> transient (permanent=False)
    def err_429_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "ya29-sheets-tok"})
        return httpx.Response(429, text="Rate Limit Exceeded")

    with pytest.raises(sheets_logger.SheetsError) as exc_429:
        sheets_logger.append_event_row(
            sid,
            {"id": "d429", "event": "webhook.test", "timestamp": 1, "data": {}},
            transport=httpx.MockTransport(err_429_handler),
        )
    assert exc_429.value.permanent is False
    assert exc_429.value.status_code == 429


@pytest.fixture()
def int_db_env(int_env: Path, monkeypatch: pytest.MonkeyPatch):
    from autoclip_vn.studio import db

    monkeypatch.setattr(db, "_conn", None)
    yield int_env
    if db._conn is not None:
        try:
            db._conn.close()
        finally:
            db._conn = None


def test_jobs_service_validation_and_custom_validator(int_db_env: Path):
    from autoclip_vn.studio import db, jobs_service

    with pytest.raises(jobs_service.JobValidationError) as exc_empty:
        jobs_service.create_jobs_payload("chorus", ["  "])
    assert exc_empty.value.status_code == 400

    with pytest.raises(jobs_service.JobValidationError) as exc_remote_empty:
        jobs_service.create_jobs_payload("chorus", [], restrict_remote_sources=True)
    assert exc_remote_empty.value.status_code == 422

    # Custom source_validator (như validate_telegram_source) được áp dụng cho cả source lẫn source_b
    seen: list[str] = []

    def only_yt(src: str) -> str:
        seen.append(src)
        if not src.startswith("ytsearch1:"):
            raise ValueError("chỉ cho phép ytsearch1")
        return src

    res = jobs_service.create_jobs_payload(
        "chorus",
        ["ytsearch1:son tung"],
        {"brand": "Kênh Test"},
        source_validator=only_yt,
    )
    assert len(res["ids"]) == 1
    assert seen == ["ytsearch1:son tung"]
    job = db.get(res["ids"][0])
    assert job is not None
    assert job["source"] == "ytsearch1:son tung"

    with pytest.raises(jobs_service.JobValidationError) as exc_bad_src:
        jobs_service.create_jobs_payload(
            "chorus",
            ["/etc/passwd"],
            source_validator=only_yt,
        )
    assert exc_bad_src.value.status_code == 422


def test_enqueue_event_hooks_outbox_inside_transaction_with_zero_webhooks(
    int_db_env: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from autoclip_vn import webhooks
    from autoclip_vn.integrations import outbox
    from autoclip_vn.studio import db

    sid = "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"

    # Mặc định cả Telegram và Sheets đều tắt -> không chèn automation_outbox
    with db.transaction() as c:
        ids_off = webhooks.enqueue_event("job.done", {"job_id": 1, "status": "done"}, conn=c, now=100.0)
    assert ids_off == []
    assert db.conn().execute("SELECT COUNT(*) FROM automation_outbox").fetchone()[0] == 0

    # Bật Sheets (không có bất kỳ webhook nào trong bảng webhooks) -> chèn 1 dòng pending
    settings.save(
        {
            "automation": {
                "google_sheets_enabled": True,
                "google_sheets_id": sid,
                "telegram_enabled": True,
                "telegram_chat_ids": "5828613954",
                "telegram_notify_events": "job.done,post.published",
            }
        }
    )
    with db.transaction() as c:
        ids_on = webhooks.enqueue_event("job.done", {"job_id": 1, "status": "done"}, conn=c, now=200.0)
    assert ids_on == []
    rows = db.conn().execute("SELECT * FROM automation_outbox ORDER BY id ASC").fetchall()
    assert len(rows) == 1
    assert rows[0]["status"] == "pending"
    assert rows[0]["event"] == "job.done"
    targets = json.loads(rows[0]["targets_json"])
    assert targets == {"telegram_chats": {"5828613954": "pending"}, "sheets": "pending"}

    # Sự kiện không nằm trong telegram_notify_events -> chỉ bật sheets, telegram_chats rỗng
    with db.transaction() as c:
        ids_filtered = webhooks.enqueue_event("job.failed", {"job_id": 2, "status": "failed"}, conn=c, now=210.0)
    assert ids_filtered == []
    rows2 = db.conn().execute("SELECT * FROM automation_outbox ORDER BY id ASC").fetchall()
    assert len(rows2) == 2
    targets2 = json.loads(rows2[1]["targets_json"])
    assert targets2 == {"telegram_chats": {}, "sheets": "pending"}

    # Khi settings.corrupt() là True -> bỏ qua an toàn, không chèn dòng và không rollback transaction gốc
    monkeypatch.setattr(settings, "_corrupt", True)
    with db.transaction() as c:
        ids_corrupt = webhooks.enqueue_event("job.done", {"job_id": 3, "status": "done"}, conn=c, now=220.0)
    assert ids_corrupt == []
    assert db.conn().execute("SELECT COUNT(*) FROM automation_outbox").fetchone()[0] == 2
    monkeypatch.setattr(settings, "_corrupt", False)

    # Trực tiếp outbox.enqueue_from_tx với sự kiện ngoài WEBHOOK_EVENTS -> bỏ qua
    with db.transaction() as c:
        assert outbox.enqueue_from_tx(c, "invalid.event", {"x": 1}, 230.0) is None
    assert db.conn().execute("SELECT COUNT(*) FROM automation_outbox").fetchone()[0] == 2


def test_outbox_isolates_sheets_failure_and_per_chat_id(int_db_env: Path):
    import httpx
    from autoclip_vn import webhooks
    from autoclip_vn.integrations import outbox
    from autoclip_vn.studio import db

    sid = "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"
    pub_secrets.replace_secret(
        "youtube",
        {
            "client_id": "cid-outbox",
            "client_secret": "GOCSPX-outbox-sec-99",
            "refresh_token": "1//outbox-rtok-0123456789",
            "scopes": "https://www.googleapis.com/auth/spreadsheets",
        },
    )
    pub_secrets.save_integration_secret(
        "telegram",
        {"bot_token": "123456:ABCdefGHIjklMNOpqrsTUVwxyz1234", "bot_username": "AutoClipVNBot"},
    )
    settings.save(
        {
            "automation": {
                "google_sheets_enabled": True,
                "google_sheets_id": sid,
                "telegram_enabled": True,
                "telegram_chat_ids": "1001,1002",
                "telegram_notify_events": "*",
            }
        }
    )

    with db.transaction() as c:
        webhooks.enqueue_event(
            "job.done",
            {"job_id": 42, "kind": "chorus", "title": "Bài hát Test", "status": "done"},
            conn=c,
            now=1000.0,
        )

    tg_calls: list[tuple[str, str]] = []
    chat2_fail = True

    class TransientTelegramError(RuntimeError):
        permanent = False

    def fake_tg_sender(token: str, chat_id: str, text: str) -> None:
        assert token == "123456:ABCdefGHIjklMNOpqrsTUVwxyz1234"
        assert "Bài hát Test" in text
        tg_calls.append((chat_id, text))
        if chat_id == "1002" and chat2_fail:
            raise TransientTelegramError("HTTP 503 Service Unavailable")

    sheets_calls = 0

    def sheets_403_handler(req: httpx.Request) -> httpx.Response:
        nonlocal sheets_calls
        if req.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "ya29-outbox-tok"})
        sheets_calls += 1
        return httpx.Response(403, json={"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "Forbidden"}})

    sheets_tr = httpx.MockTransport(sheets_403_handler)

    # Lần 1 (t=1000.0): chat 1001 done, chat 1002 transient (pending), Sheets 403 permanent (failed)
    claimed_1 = outbox.claim_due_outbox(now=1000.0)
    assert len(claimed_1) == 1
    res_1 = outbox.dispatch_outbox_item(
        claimed_1[0],
        now=1000.0,
        tg_sender=fake_tg_sender,
        sheets_transport=sheets_tr,
    )
    assert res_1["status"] == "pending"
    assert res_1["attempts"] == 1
    assert res_1["next_attempt_at"] == pytest.approx(1005.0)
    assert res_1["targets"] == {
        "telegram_chats": {"1001": "done", "1002": "pending"},
        "sheets": "failed",
    }
    assert sheets_calls == 1
    assert [c[0] for c in tg_calls] == ["1001", "1002"]

    # Chưa tới backoff 5s -> không claim được
    assert outbox.claim_due_outbox(now=1004.9) == []

    # Lần 2 (t=1005.0): chat 1002 vẫn 503 -> backoff bước 2 là 30s (1035.0), không gọi lại 1001 hay Sheets
    claimed_2 = outbox.claim_due_outbox(now=1005.0)
    assert len(claimed_2) == 1
    res_2 = outbox.dispatch_outbox_item(
        claimed_2[0],
        now=1005.0,
        tg_sender=fake_tg_sender,
        sheets_transport=sheets_tr,
    )
    assert res_2["status"] == "pending"
    assert res_2["attempts"] == 2
    assert res_2["next_attempt_at"] == pytest.approx(1035.0)
    assert sheets_calls == 1
    assert [c[0] for c in tg_calls] == ["1001", "1002", "1002"]

    # Lần 3 (t=1035.0): chat 1002 thành công -> dòng hoàn tất "done", KHÔNG gửi trùng 1001 và KHÔNG retry Sheets
    chat2_fail = False
    assert outbox.claim_due_outbox(now=1034.0) == []
    claimed_3 = outbox.claim_due_outbox(now=1035.0)
    assert len(claimed_3) == 1
    res_3 = outbox.dispatch_outbox_item(
        claimed_3[0],
        now=1035.0,
        tg_sender=fake_tg_sender,
        sheets_transport=sheets_tr,
    )
    assert res_3["status"] == "done"
    assert res_3["attempts"] == 3
    assert res_3["finished_at"] == pytest.approx(1035.0)
    assert res_3["targets"] == {
        "telegram_chats": {"1001": "done", "1002": "done"},
        "sheets": "failed",
    }
    assert sheets_calls == 1
    assert [c[0] for c in tg_calls] == ["1001", "1002", "1002", "1002"]


def test_outbox_reset_stale_processing_and_prune(int_db_env: Path):
    from autoclip_vn.integrations import outbox
    from autoclip_vn.studio import db

    outbox.set_state("telegram_last_update_id", "999", now=100.0)
    assert outbox.get_state("telegram_last_update_id") == "999"
    assert outbox.get_state("missing_key") == ""

    now = 1_000_000.0
    old_ts = now - (8 * 86400.0)
    with db.transaction() as c:
        c.execute(
            "INSERT INTO automation_outbox "
            "(delivery_uuid, event, payload_json, targets_json, status, attempts, max_attempts, "
            "next_attempt_at, last_error, created_at, finished_at) "
            "VALUES "
            "('u-proc', 'job.done', '{}', '{\"telegram_chats\":{},\"sheets\":\"pending\"}', 'processing', 0, 3, ?, '', ?, NULL),"
            "('u-old-done', 'job.done', '{}', '{}', 'done', 1, 3, ?, '', ?, ?),"
            "('u-old-dead', 'job.failed', '{}', '{}', 'dead', 3, 3, ?, 'err', ?, ?),"
            "('u-fresh-done', 'job.done', '{}', '{}', 'done', 1, 3, ?, '', ?, ?)",
            (now, now, old_ts, old_ts, old_ts, old_ts, old_ts, old_ts, now, now, now),
        )

    reset_count = outbox.reset_stale_processing()
    assert reset_count == 1
    row_proc = db.conn().execute("SELECT status FROM automation_outbox WHERE delivery_uuid='u-proc'").fetchone()
    assert row_proc is not None and row_proc["status"] == "pending"

    pruned = outbox.prune_old_outbox(now=now)
    assert pruned == 2
    remaining = {
        r["delivery_uuid"]
        for r in db.conn().execute("SELECT delivery_uuid FROM automation_outbox").fetchall()
    }
    assert remaining == {"u-proc", "u-fresh-done"}

    summary = outbox.outbox_summary()
    assert summary["pending"] == 1
    assert summary["done"] == 1
    assert summary["dead"] == 0


def test_telegram_token_validation_and_error_redaction(int_db_env: Path):
    import httpx
    from autoclip_vn.integrations import telegram_bot

    for bad_token in (
        "",
        "not-a-token",
        "12345:abc/../getUpdates",
        "1234:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234",  # < 5 digits
        "123456:short",
        "123456:valid_part_with space_123456",
    ):
        with pytest.raises(ValueError):
            telegram_bot.validate_bot_token(bad_token)

    fake_token = "987654321:ABCdefGHIjklMNOpqrsTUVwxyz12345"

    def net_err_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            f"Cannot reach https://api.telegram.org/bot{fake_token}/getMe",
            request=req,
        )

    with pytest.raises(telegram_bot.TelegramApiError) as net_exc:
        telegram_bot.connect_bot(fake_token, transport=httpx.MockTransport(net_err_handler))
    assert net_exc.value.permanent is False
    assert fake_token not in str(net_exc.value)
    assert "ABCdefGHIjklMNOpqrsTUVwxyz12345" not in str(net_exc.value)

    def http_401_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"ok": False, "error_code": 401, "description": f"Unauthorized for bot{fake_token}"},
        )

    with pytest.raises(telegram_bot.TelegramApiError) as auth_exc:
        telegram_bot.connect_bot(fake_token, transport=httpx.MockTransport(http_401_handler))
    assert auth_exc.value.permanent is True
    assert auth_exc.value.status_code == 401
    assert fake_token not in str(auth_exc.value)

    # Thành công: lưu secret telegram (giữ nguyên youtube) và bật automation.telegram_enabled
    pub_secrets.save_secret("youtube", {"client_id": "keep-yt-cid"})

    def ok_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/getMe"):
            return httpx.Response(200, json={"ok": True, "result": {"id": 999, "username": "MyAutoClipBot", "first_name": "AutoClip"}})
        return httpx.Response(404)

    res = telegram_bot.connect_bot(fake_token, transport=httpx.MockTransport(ok_handler))
    assert res["connected"] is True
    assert res["bot_username"] == "MyAutoClipBot"
    assert "bot_token" not in res
    assert pub_secrets.get_integration_secret("telegram")["bot_token"] == fake_token
    assert pub_secrets.get_secret("youtube")["client_id"] == "keep-yt-cid"
    assert settings.load()["automation"]["telegram_enabled"] is True

    st = telegram_bot.telegram_status()
    assert st["connected"] is True
    assert st["bot_username"] == "MyAutoClipBot"
    assert "bot_token" not in st


def test_telegram_private_chat_pairing_only(int_db_env: Path):
    import httpx
    from autoclip_vn.integrations import telegram_bot

    fake_token = "987654321:ABCdefGHIjklMNOpqrsTUVwxyz12345"
    pub_secrets.save_integration_secret(
        "telegram",
        {"bot_token": fake_token, "bot_username": "MyAutoClipBot"},
    )
    settings.save({"automation": {"telegram_enabled": True, "telegram_chat_ids": ""}})

    # Chưa có chat_id -> send_test_message báo lỗi 422
    with pytest.raises(telegram_bot.TelegramApiError) as no_chat_exc:
        telegram_bot.send_test_message()
    assert no_chat_exc.value.status_code == 422

    pair = telegram_bot.create_pairing_code(now=1000.0)
    code = pair["code"]
    assert pair["bot_username"] == "MyAutoClipBot"
    assert pair["deep_link"] == f"https://t.me/MyAutoClipBot?start={code}"
    assert pair["expires_in"] == 300

    sent_msgs: list[dict] = []

    def tg_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sendMessage"):
            body = json.loads(req.content.decode("utf-8"))
            sent_msgs.append(body)
            return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent_msgs)}})
        return httpx.Response(404)

    tr = httpx.MockTransport(tg_handler)

    # /start <code> từ group chat bị từ chối, không thêm chat.id và KHÔNG tiêu hủy mã
    grp_res = telegram_bot.handle_update(
        {
            "update_id": 10,
            "message": {
                "message_id": 1,
                "date": 1010,
                "chat": {"id": -100999888, "type": "group"},
                "text": f"/start {code}",
            },
        },
        fake_token,
        bot_username="MyAutoClipBot",
        transport=tr,
        now=1010.0,
    )
    assert grp_res["action"] == "pair_rejected"
    assert settings.load()["automation"]["telegram_chat_ids"] == ""

    # Mã hết hạn sau 300s không dùng được (tạo lại mã mới để test private pairing & concurrent settings)
    expired_res = telegram_bot.handle_update(
        {
            "update_id": 11,
            "message": {
                "message_id": 2,
                "date": 1305,
                "chat": {"id": 5828613954, "type": "private"},
                "text": f"/start {code}",
            },
        },
        fake_token,
        bot_username="MyAutoClipBot",
        transport=tr,
        now=1305.0,
    )
    assert expired_res["action"] == "pair_rejected"
    assert settings.load()["automation"]["telegram_chat_ids"] == ""

    pair2 = telegram_bot.create_pairing_code(now=2000.0)
    code2 = pair2["code"]
    # Tạo mã mới thay thế mã cũ (tối đa 1 mã hoạt động)
    pair3 = telegram_bot.create_pairing_code(now=2001.0)
    code3 = pair3["code"]
    assert code3 != code2
    replaced_res = telegram_bot.handle_update(
        {
            "update_id": 110,
            "message": {
                "message_id": 20,
                "date": 2002,
                "chat": {"id": 5828613954, "type": "private"},
                "text": f"/start {code2}",
            },
        },
        fake_token,
        bot_username="MyAutoClipBot",
        transport=tr,
        now=2002.0,
    )
    assert replaced_res["action"] == "pair_rejected"

    # Cập nhật settings đồng thời khi /start <code> từ private chat chạy
    concurrent_errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def _bg_settings_saver() -> None:
        try:
            barrier.wait()
            for idx in range(10):
                settings.save({"automation": {"daily_discover_minute": idx % 60}})
        except BaseException as exc:  # noqa: BLE001
            concurrent_errors.append(exc)

    t = threading.Thread(target=_bg_settings_saver)
    t.start()
    barrier.wait()
    priv_res = telegram_bot.handle_update(
        {
            "update_id": 12,
            "message": {
                "message_id": 3,
                "date": 2005,
                "chat": {"id": 5828613954, "type": "private"},
                "text": f"/start {code3}",
            },
        },
        fake_token,
        bot_username="MyAutoClipBot",
        transport=tr,
        now=2005.0,
    )
    t.join()
    assert not concurrent_errors
    assert priv_res["action"] == "paired"
    assert settings.load()["automation"]["telegram_chat_ids"] == "5828613954"

    # Lần 2 dùng lại cùng code3 phải fail (single-use)
    reuse_res = telegram_bot.handle_update(
        {
            "update_id": 13,
            "message": {
                "message_id": 4,
                "date": 2010,
                "chat": {"id": 111222333, "type": "private"},
                "text": f"/start {code3}",
            },
        },
        fake_token,
        bot_username="MyAutoClipBot",
        transport=tr,
        now=2010.0,
    )
    assert reuse_res["action"] == "pair_rejected"
    assert settings.load()["automation"]["telegram_chat_ids"] == "5828613954"

    # Tin nhắn gửi đi luôn là plain text (không có parse_mode)
    assert all("parse_mode" not in m for m in sent_msgs)

    # send_test_message gửi thành công tới chat đã ghép đôi
    test_res = telegram_bot.send_test_message(transport=tr)
    assert test_res["ok"] is True
    assert test_res["sent_to"] == ["5828613954"]


def test_telegram_commands_allowlist_and_ssrf_source_blocking(int_db_env: Path, monkeypatch: pytest.MonkeyPatch):
    import socket

    import httpx
    from autoclip_vn.integrations import outbox, telegram_bot
    from autoclip_vn.studio import db
    from autoclip_vn.webhooks import ssrf

    monkeypatch.delenv("AUTOCLIP_WEBHOOK_BLOCK_PRIVATE", raising=False)

    # DNS giả, tất định: kết quả không phụ thuộc resolver của máy chạy test (DNS lọc/sinkhole trả 0.0.0.0 hoặc
    # IP private làm youtube.com bị chặn). Tên miền "nội bộ" phân giải ra IP private để kiểm chặn SSRF theo DNS.
    fake_dns = {"youtube.com": "142.250.0.1", "intranet.example": "10.0.0.5"}
    resolved: list[str] = []

    def fake_getaddrinfo(host, port, *args, **kwargs):
        resolved.append(host)
        if host not in fake_dns:
            raise socket.gaierror(socket.EAI_NONAME, f"test DNS: unexpected lookup of {host!r}")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (fake_dns[host], port or 443))]

    monkeypatch.setattr(ssrf.socket, "getaddrinfo", fake_getaddrinfo)
    fake_token = "987654321:ABCdefGHIjklMNOpqrsTUVwxyz12345"
    pub_secrets.save_integration_secret(
        "telegram",
        {"bot_token": fake_token, "bot_username": "MyBot"},
    )
    settings.save(
        {
            "automation": {
                "telegram_enabled": True,
                "telegram_chat_ids": "5828613954",
            }
        }
    )

    # Tạo tệp upload hợp lệ trên đĩa để chứng minh Telegram vẫn CHẶN cả file trong data/uploads
    uploads_dir = int_db_env / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    local_upload = uploads_dir / "secret_clip.mp4"
    local_upload.write_bytes(b"mp4")

    sent_msgs: list[dict] = []

    # 1. Chat chưa cấp phép gửi /clip -> bỏ qua im lặng (0 job, 0 reply)
    def unauthorized_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sendMessage"):
            sent_msgs.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})
        return httpx.Response(404)

    tr = httpx.MockTransport(unauthorized_handler)
    unauth_res = telegram_bot.handle_update(
        {
            "update_id": 1,
            "message": {
                "message_id": 1,
                "date": 5000,
                "chat": {"id": 999999, "type": "private"},
                "text": "/clip https://youtube.com/watch?v=x",
            },
        },
        fake_token,
        bot_username="MyBot",
        transport=tr,
        now=5000.0,
    )
    assert unauth_res["action"] == "ignored"
    assert db.list_jobs() == []
    assert sent_msgs == []

    # 2. Chat hợp lệ gửi nguồn nguy hiểm (/etc/passwd, localhost SSRF, tên miền phân giải ra IP private,
    #    data/uploads) -> bị chặn, 0 job
    bad_sources = ("/etc/passwd", "http://127.0.0.1:8765/foo", "https://intranet.example/v.mp4", str(local_upload))
    for bad_src in bad_sources:
        blocked_res = telegram_bot.handle_update(
            {
                "update_id": 2,
                "message": {
                    "message_id": 2,
                    "date": 5000,
                    "chat": {"id": 5828613954, "type": "private"},
                    "text": f"/clip {bad_src}",
                },
            },
            fake_token,
            bot_username="MyBot",
            transport=tr,
            now=5000.0,
        )
        assert blocked_res["action"] == "job_rejected"
    assert db.list_jobs() == []
    assert len(sent_msgs) == len(bad_sources)
    assert "intranet.example" in resolved  # bị chặn sau khi phân giải ra 10.0.0.5, không phải do lỗi khác
    assert "AUTOCLIP_WEBHOOK_BLOCK_PRIVATE" not in os.environ

    # 3. /notcao@MyBot tạo job notcao; /lyric ytsearch1:... tạo job lyricvideo
    sent_msgs.clear()
    ok_notcao = telegram_bot.handle_update(
        {
            "update_id": 3,
            "message": {
                "message_id": 3,
                "date": 5000,
                "chat": {"id": 5828613954, "type": "private"},
                "text": "/notcao@MyBot https://youtube.com/watch?v=abc",
            },
        },
        fake_token,
        bot_username="MyBot",
        transport=tr,
        now=5000.0,
    )
    assert ok_notcao["action"] == "job_created"
    assert ok_notcao["kind"] == "notcao"

    ok_lyric = telegram_bot.handle_update(
        {
            "update_id": 4,
            "message": {
                "message_id": 4,
                "date": 5000,
                "chat": {"id": 5828613954, "type": "private"},
                "text": "/lyric ytsearch1:son tung mtp",
            },
        },
        fake_token,
        bot_username="MyBot",
        transport=tr,
        now=5000.0,
    )
    assert ok_lyric["action"] == "job_created"
    assert ok_lyric["kind"] == "lyricvideo"

    jobs = db.list_jobs()
    assert len(jobs) == 2
    # Đánh dấu 1 job running để kiểm tra /status
    db.update(jobs[0]["id"], status="running")

    st_res = telegram_bot.handle_update(
        {
            "update_id": 5,
            "message": {
                "message_id": 5,
                "date": 5000,
                "chat": {"id": 5828613954, "type": "private"},
                "text": "/status@MyBot",
            },
        },
        fake_token,
        bot_username="MyBot",
        transport=tr,
        now=5000.0,
    )
    assert st_res["action"] == "status"
    assert st_res["running"] == 1
    assert st_res["queued"] == 1
    assert "1" in sent_msgs[-1]["text"]

    # /help & dán link trực tiếp (không có lệnh)
    help_res = telegram_bot.handle_update(
        {
            "update_id": 6,
            "message": {
                "message_id": 6,
                "date": 5000,
                "chat": {"id": 5828613954, "type": "private"},
                "text": "/help@MyBot",
            },
        },
        fake_token,
        bot_username="MyBot",
        transport=tr,
        now=5000.0,
    )
    assert help_res["action"] == "help"
    assert "/clip" in sent_msgs[-1]["text"]

    # 4. poll_once() lưu telegram_last_update_id cho từng update và bỏ qua lệnh tạo job quá 300s
    poll_requests: list[dict] = []
    now_ts = 10_000.0

    def poll_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/deleteWebhook"):
            return httpx.Response(200, json={"ok": True, "result": True})
        if req.url.path.endswith("/getUpdates"):
            poll_requests.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": [
                        {
                            "update_id": 101,
                            "message": {
                                "message_id": 10,
                                "date": int(now_ts - 301),  # stale -> skip job creation
                                "chat": {"id": 5828613954, "type": "private"},
                                "text": "/clip https://youtube.com/watch?v=stale1",
                            },
                        },
                        {
                            "update_id": 102,
                            "message": {
                                "message_id": 11,
                                "date": int(now_ts - 10),  # fresh -> create chorus job
                                "chat": {"id": 5828613954, "type": "private"},
                                "text": "https://youtube.com/watch?v=fresh1",
                            },
                        },
                    ],
                },
            )
        if req.url.path.endswith("/sendMessage"):
            sent_msgs.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 99}})
        return httpx.Response(404)

    poll_tr = httpx.MockTransport(poll_handler)
    assert telegram_bot.delete_webhook(fake_token, transport=poll_tr) is True
    next_offset = telegram_bot.poll_once(
        fake_token,
        offset=100,
        poll_timeout=1,
        http_timeout=5.0,
        bot_username="MyBot",
        transport=poll_tr,
        stale_after=300.0,
        now=now_ts,
    )
    assert next_offset == 103
    assert outbox.get_state("telegram_last_update_id") == "102"
    all_jobs = db.list_jobs()
    assert len(all_jobs) == 3  # chỉ thêm fresh1, không thêm stale1
    assert all_jobs[0]["kind"] == "chorus"
    assert all_jobs[0]["source"] == "https://youtube.com/watch?v=fresh1"

    # Outbox tích hợp thực với telegram_bot.send_text + format_event_message
    from autoclip_vn import webhooks as wh_mod

    sent_msgs.clear()
    with db.transaction() as c:
        wh_mod.enqueue_event("job.done", {"job_id": all_jobs[0]["id"], "kind": "chorus", "status": "done"}, conn=c, now=now_ts)
    assert outbox.dispatch_due_outbox(now=now_ts, tg_transport=poll_tr) == 1
    assert len(sent_msgs) == 1
    assert "parse_mode" not in sent_msgs[0]
    assert f"Job #{all_jobs[0]['id']}" in sent_msgs[0]["text"]

    # format_event_message plain text <= 3900 ký tự
    long_msg = telegram_bot.format_event_message(
        {
            "event": "job.failed",
            "data": {"job_id": 7, "kind": "chorus", "title": "T" * 5000, "error": f"bad {fake_token}"},
        }
    )
    assert len(long_msg) <= 3900
    assert fake_token not in long_msg

    # disconnect_bot xóa secret telegram và tắt telegram_enabled
    assert telegram_bot.disconnect_bot() is True
    assert pub_secrets.get_integration_secret("telegram") == {}
    assert settings.load()["automation"]["telegram_enabled"] is False


def test_scheduler_auto_publish_respects_copyright_and_due_now(
    int_db_env: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from autoclip_vn.integrations import outbox, scheduler
    from autoclip_vn.publish import service as pub_service, store as pub_store
    from autoclip_vn.studio import db

    out_dir = int_db_env.parent / "sched_pub_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42SCHED")

    jid = db.create("chorus", "https://youtube.com/watch?v=sched1", {}, out_dir=str(out_dir))
    db.update(jid, status="done", title="Bài test scheduler", out_dir=str(out_dir))

    now_ts = 1_750_000_000.0

    # 1. Bài lỗi (ví dụ job bị xoá video) đến hạn + đã duyệt để kiểm tra cô lập lỗi không làm chết vòng lặp
    bad_out = int_db_env.parent / "sched_bad_out"
    bad_out.mkdir(parents=True, exist_ok=True)
    (bad_out / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42BAD")
    jid_bad = db.create("chorus", "https://youtube.com/watch?v=schedbad", {}, out_dir=str(bad_out))
    db.update(jid_bad, status="done", title="Bài lỗi video", out_dir=str(bad_out))
    p_err = pub_service.create_post(jid_bad, platform="export", title="Due Error", scheduled_at=now_ts - 120)
    pub_service.approve_post(p_err["id"], copyright_ack=True)
    # Xoá video.mp4 sau khi tạo post để gây lỗi ValueError/PublishError khi đăng
    (bad_out / "video.mp4").unlink()

    # 2. Bài hợp lệ đến hạn (đã duyệt + copyright_ack=True)
    p_due_ok = pub_service.create_post(jid, platform="export", title="Due OK", scheduled_at=now_ts - 60)
    pub_service.approve_post(p_due_ok["id"], copyright_ack=True)

    # 3. Bài đến hạn nhưng THIẾU copyright_ack (ép status='scheduled' trực tiếp trong DB)
    p_no_ack = pub_service.create_post(jid, platform="export", title="Due No Ack", scheduled_at=now_ts - 30)
    with db.transaction() as c:
        c.execute("UPDATE posts SET status='scheduled', copyright_ack=0, approved_at=NULL WHERE id=?", (p_no_ack["id"],))

    # 4. Bài hẹn trong tương lai (đã duyệt)
    p_future = pub_service.create_post(jid, platform="export", title="Future OK", scheduled_at=now_ts + 3600)
    pub_service.approve_post(p_future["id"], copyright_ack=True)

    seen_calls: list[tuple[int, float | None]] = []
    orig_publish_post = pub_service.publish_post

    def spy_publish_post(pid: int, **kw):
        seen_calls.append((pid, kw.get("require_due_now")))
        return orig_publish_post(pid, **kw)

    monkeypatch.setattr(pub_service, "publish_post", spy_publish_post)

    res = scheduler.run_publish_due(now=now_ts)
    assert res["ok"] is True
    assert res["published"] == 1
    assert res["published_ids"] == [p_due_ok["id"]]
    assert any(e["post_id"] == p_err["id"] for e in res["errors"])

    # Bắt buộc truyền require_due_now=now_ts cho bài được thử đăng
    assert (p_due_ok["id"], now_ts) in seen_calls
    assert all(req_now == now_ts for _, req_now in seen_calls)
    assert p_no_ack["id"] not in [pid for pid, _ in seen_calls]
    assert p_future["id"] not in [pid for pid, _ in seen_calls]

    assert pub_store.get_post(p_due_ok["id"])["status"] == "published"  # type: ignore[index]
    assert pub_store.get_post(p_no_ack["id"])["status"] == "scheduled"  # type: ignore[index]
    assert pub_store.get_post(p_future["id"])["status"] == "scheduled"  # type: ignore[index]
    assert outbox.get_state("scheduler_last_publish_check") == str(now_ts)


def test_scheduler_daily_discover_once_per_local_day_and_exact_signature(
    int_db_env: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from datetime import datetime
    import httpx
    from autoclip_vn.discover import search as disc_search, service as disc_service
    from autoclip_vn.integrations import outbox, scheduler

    fake_token = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefgh"
    pub_secrets.save_integration_secret("telegram", {"bot_token": fake_token, "bot_username": "AutoClipBot"})
    settings.save(
        {
            "automation": {
                "telegram_enabled": True,
                "telegram_chat_ids": "5828613954",
                "daily_discover_enabled": True,
                "daily_discover_hour": 0,
                "daily_discover_minute": 0,
                "daily_discover_topic": "nhạc ballad",
            }
        }
    )

    sent_msgs: list[dict] = []

    def tg_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sendMessage"):
            sent_msgs.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})
        return httpx.Response(404)

    tg_tr = httpx.MockTransport(tg_handler)
    stop_ev = threading.Event()
    discover_calls: list[dict] = []
    next_status = {"value": "failed"}

    def fake_discover(**kwargs):
        discover_calls.append(kwargs)
        assert "limit" not in kwargs
        assert set(kwargs.keys()) == {"topic", "searcher", "sleep"}
        assert kwargs["topic"] == "nhạc ballad"
        assert isinstance(kwargs["searcher"], disc_search.YtDlpSearcher)
        assert kwargs["sleep"] == stop_ev.wait

        if next_status["value"] != "done":
            return {"id": 1, "status": "failed", "candidates": [], "warnings": [], "errors": []}

        cands = [
            {
                "id": i,
                "title": f"Pending Song {i}",
                "url": f"https://youtube.com/watch?v=p{i}",
                "score": 90 - i,
                "status": "pending",
            }
            for i in range(1, 11)
        ] + [
            {
                "id": 99,
                "title": "Rejected Song Should Not Appear",
                "url": "https://youtube.com/watch?v=rej99",
                "score": 10,
                "status": "rejected",
            }
        ]
        return {"id": 2, "status": "done", "candidates": cands, "warnings": [], "errors": []}

    monkeypatch.setattr(disc_service, "discover", fake_discover)

    # 1. status != "done" KHÔNG được đánh dấu hoàn thành ngày hôm nay
    res_fail = scheduler.run_daily_discover(stop_event=stop_ev, tg_transport=tg_tr)
    assert res_fail["status"] == "failed"
    assert outbox.get_state("daily_discover_last_date") == ""
    assert len(discover_calls) == 1
    assert len(sent_msgs) == 0

    # 2. Lần chạy thành công -> lưu daily_discover_last_date = today và gửi tối đa 8 candidate pending qua Telegram
    next_status["value"] = "done"
    res_ok = scheduler.run_daily_discover(stop_event=stop_ev, tg_transport=tg_tr)
    today_local = datetime.now().strftime("%Y-%m-%d")
    assert res_ok["status"] == "done"
    assert res_ok["pending_count"] == 10
    assert res_ok["notified_count"] == 8
    assert outbox.get_state("daily_discover_last_date") == today_local
    assert len(discover_calls) == 2
    assert len(sent_msgs) == 1
    msg_text = sent_msgs[0]["text"]
    assert "parse_mode" not in sent_msgs[0]
    assert len(msg_text) <= 3900
    assert "Pending Song 1" in msg_text
    assert "Pending Song 8" in msg_text
    assert "Pending Song 9" not in msg_text
    assert "Rejected Song Should Not Appear" not in msg_text

    # 3. Tick thứ 2 trong cùng ngày local -> bỏ qua discovery
    res_skip = scheduler.run_daily_discover(stop_event=stop_ev, tg_transport=tg_tr)
    assert res_skip["skipped"] is True
    assert res_skip["reason"] == "already_ran_today"
    assert len(discover_calls) == 2

    # 4. force=True (cho /scheduler/run-now) chạy ngay dù đã chạy trong ngày
    res_force = scheduler.run_daily_discover(force=True, stop_event=stop_ev, tg_transport=tg_tr)
    assert res_force["status"] == "done"
    assert len(discover_calls) == 3
    assert len(sent_msgs) == 2


def test_integration_manager_zero_idle_threads_and_clean_sync(
    int_db_env: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import time
    from autoclip_vn.integrations import outbox, scheduler, telegram_bot
    from autoclip_vn.integrations.manager import IntegrationManager

    managed_names = {"telegram-poller", "automation-outbox", "automation-scheduler"}

    def active_managed_threads() -> set[str]:
        return {t.name for t in threading.enumerate() if t.is_alive() and t.name in managed_names}

    mgr = IntegrationManager()
    mgr._outbox_interval = 5.0
    mgr._scheduler_interval = 5.0

    # 1. Trước khi start(): sync_with_settings() là hoàn toàn no-op kể cả khi mọi cờ đều True
    fake_token = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefgh"
    sid = "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"
    pub_secrets.save_integration_secret("telegram", {"bot_token": fake_token, "bot_username": "AutoClipBot"})
    settings.save(
        {
            "automation": {
                "telegram_enabled": True,
                "telegram_chat_ids": "5828613954",
                "google_sheets_enabled": True,
                "google_sheets_id": sid,
                "auto_publish_enabled": True,
                "daily_discover_enabled": True,
            }
        }
    )
    mgr.sync_with_settings()
    assert active_managed_threads() == set()

    # 2. Tắt tất cả cờ rồi start() -> 0 luồng nền được spawn, reset_stale_processing() được gọi
    settings.save(
        {
            "automation": {
                "telegram_enabled": False,
                "google_sheets_enabled": False,
                "auto_publish_enabled": False,
                "daily_discover_enabled": False,
            }
        }
    )
    stale_calls: list[int] = []
    orig_reset_stale = outbox.reset_stale_processing

    def spy_reset_stale() -> int:
        n = orig_reset_stale()
        stale_calls.append(n)
        return n

    monkeypatch.setattr(outbox, "reset_stale_processing", spy_reset_stale)

    mgr.start()
    try:
        assert len(stale_calls) == 1
        assert active_managed_threads() == set()

        # 3. Chỉ bật google_sheets_enabled -> chỉ chạy automation-outbox
        outbox_ticks = threading.Event()
        monkeypatch.setattr(outbox, "dispatch_due_outbox", lambda limit=5, **kw: (outbox_ticks.set(), 0)[1])
        settings.save({"automation": {"google_sheets_enabled": True, "google_sheets_id": sid}})
        mgr.sync_with_settings()
        assert outbox_ticks.wait(timeout=2.0)
        assert active_managed_threads() == {"automation-outbox"}

        # notify_outbox() đánh thức luồng ngay
        outbox_ticks.clear()
        mgr.notify_outbox()
        assert outbox_ticks.wait(timeout=1.0)

        # 4. Bật thêm auto_publish_enabled -> chạy thêm automation-scheduler
        sched_ticks = threading.Event()
        monkeypatch.setattr(scheduler, "run_tick", lambda stop_event=None: (sched_ticks.set(), {"ok": True})[1])
        settings.save({"automation": {"auto_publish_enabled": True}})
        mgr.sync_with_settings()
        assert sched_ticks.wait(timeout=2.0)
        assert active_managed_threads() == {"automation-outbox", "automation-scheduler"}

        # 5. Bật telegram_enabled -> chạy thêm telegram-poller (gọi deleteWebhook 1 lần, poll_once)
        del_calls: list[bool] = []
        poll_seen = threading.Event()

        def fake_del_wh(tok: str, *, drop_pending_updates: bool = False, **kw) -> bool:
            del_calls.append(drop_pending_updates)
            return True

        def fake_poll_once(tok: str, **kw) -> int:
            poll_seen.set()
            raise telegram_bot.TelegramApiError("Telegram API lỗi (409): Conflict: terminated by other getUpdates", permanent=False, status_code=409)

        monkeypatch.setattr(telegram_bot, "delete_webhook", fake_del_wh)
        monkeypatch.setattr(telegram_bot, "poll_once", fake_poll_once)

        settings.save({"automation": {"telegram_enabled": True}})
        mgr.sync_with_settings()
        assert poll_seen.wait(timeout=2.0)
        assert del_calls == [False]
        assert active_managed_threads() == managed_names

        # Đợi ngắn để last_error cập nhật 409 Conflict
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if "409" in mgr.status()["telegram"]["last_error"]:
                break
            time.sleep(0.02)
        assert "409" in mgr.status()["telegram"]["last_error"]

        # 6. Tắt telegram_enabled + auto_publish_enabled -> thu hồi đúng 2 luồng đó
        settings.save({"automation": {"telegram_enabled": False, "auto_publish_enabled": False}})
        mgr.sync_with_settings()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if active_managed_threads() == {"automation-outbox"}:
                break
            time.sleep(0.02)
        assert active_managed_threads() == {"automation-outbox"}
    finally:
        mgr.stop()

    assert active_managed_threads() == set()
    # Sau stop(), sync_with_settings() lại là no-op
    settings.save({"automation": {"auto_publish_enabled": True}})
    mgr.sync_with_settings()
    assert active_managed_threads() == set()


def test_scheduler_tick_interval_and_worker_integration_lifecycle(
    int_db_env: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from datetime import datetime
    from autoclip_vn import integrations
    from autoclip_vn.integrations import outbox, scheduler, telegram_bot
    from autoclip_vn.integrations.manager import IntegrationManager
    from autoclip_vn.studio import worker as worker_mod

    # 1. Re-exports từ autoclip_vn.integrations hoạt động đầy đủ
    assert integrations.integration_manager is not None
    assert callable(integrations.run_tick)
    assert callable(integrations.run_publish_due)
    assert callable(integrations.run_daily_discover)
    assert callable(integrations.scheduler_status)

    # 2. run_tick() tôn trọng auto_publish_interval_min và daily_discover_hour/minute
    settings.save(
        {
            "automation": {
                "auto_publish_enabled": True,
                "auto_publish_interval_min": 10,
                "daily_discover_enabled": True,
                "daily_discover_hour": 23,
                "daily_discover_minute": 59,
                "daily_discover_topic": "nhạc chill",
            }
        }
    )

    class _EarlyMorning:
        @classmethod
        def now(cls):
            return datetime(2026, 12, 6, 6, 30, 0)

    monkeypatch.setattr(scheduler, "datetime", _EarlyMorning)

    pub_calls: list[float] = []
    monkeypatch.setattr(
        scheduler,
        "_run_publish_due_impl",
        lambda *, now=None, limit=20: (pub_calls.append(float(now or 0.0)), {"ok": True, "published": 0})[1],
    )
    monkeypatch.setattr(scheduler.time, "time", lambda: 1_800_000_000.0)
    outbox.set_state("scheduler_last_publish_check", str(1_800_000_000.0 - 700.0))

    tick1 = scheduler.run_tick()
    assert len(pub_calls) == 1
    assert tick1["daily_discover"]["skipped"] is True
    assert tick1["daily_discover"]["reason"] == "before_schedule_time"

    # Tick ngay sau đó (< 10 phút) phải bỏ qua publish_due
    outbox.set_state("scheduler_last_publish_check", str(1_800_000_000.0))
    monkeypatch.setattr(scheduler.time, "time", lambda: 1_800_000_120.0)
    tick2 = scheduler.run_tick()
    assert tick2["publish_due"] is None
    assert len(pub_calls) == 1

    # 3. Kiểm tra generation_id chống poller cũ ghi đè + backoff 2s..30s
    mgr = IntegrationManager()
    wait_calls: list[float] = []
    orig_wait = threading.Event.wait

    def record_wait(ev_self: threading.Event, timeout: float | None = None) -> bool:
        if timeout is not None and timeout >= 2.0:
            wait_calls.append(float(timeout))
        return orig_wait(ev_self, 0.005 if (timeout is not None and timeout >= 2.0) else timeout)

    # Trực tiếp test _telegram_loop với stop sau 6 lần lỗi để kiểm tra backoff 2 -> 4 -> 8 -> 16 -> 30 -> 30
    tok1 = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefgh"
    mgr._started = True
    mgr._tg_gen = 1
    ev_stop = threading.Event()
    poll_count = {"n": 0}

    def err_poll(tok: str, **kw) -> int:
        poll_count["n"] += 1
        if poll_count["n"] >= 7:
            ev_stop.set()
        raise telegram_bot.TelegramApiError("timeout", permanent=False, status_code=0)

    monkeypatch.setattr(telegram_bot, "delete_webhook", lambda *a, **kw: True)
    monkeypatch.setattr(telegram_bot, "poll_once", err_poll)
    monkeypatch.setattr(threading.Event, "wait", record_wait)

    mgr._telegram_loop(1, ev_stop, tok1, "TestBot")
    assert wait_calls[:6] == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0]

    # Nếu generation bị nâng (superseded), poller cũ KHÔNG được ghi đè _tg_last_error
    mgr._tg_gen = 2
    ev_superseded = threading.Event()

    def superseded_poll(tok: str, **kw) -> int:
        mgr._tg_gen = 3
        mgr._tg_last_error = "new_gen_clean"
        raise telegram_bot.TelegramApiError("old_gen_error", permanent=False, status_code=500)

    monkeypatch.setattr(telegram_bot, "poll_once", superseded_poll)
    mgr._telegram_loop(2, ev_superseded, tok1, "TestBot")
    assert mgr._tg_last_error == "new_gen_clean"
    mgr._started = False

    # 4. Worker.start() gọi integration_manager.start() ngay sau _acquire_instance_lock(), Worker.stop() gọi stop()
    order: list[str] = []
    w = worker_mod.Worker()
    orig_lock = w._acquire_instance_lock

    def spy_lock():
        order.append("lock")
        return orig_lock()

    monkeypatch.setattr(w, "_acquire_instance_lock", spy_lock)
    monkeypatch.setattr(worker_mod.integration_manager, "start", lambda: order.append("int_start"))
    monkeypatch.setattr(worker_mod.integration_manager, "stop", lambda: order.append("int_stop"))
    monkeypatch.setattr(worker_mod.integration_manager, "notify_outbox", lambda: order.append("int_notify"))

    w.start()
    try:
        assert order[:2] == ["lock", "int_start"]
    finally:
        w.stop()
    assert "int_stop" in order


def test_integrations_package_all_exports_resolve_cleanly():
    from autoclip_vn import integrations

    resolved = [getattr(integrations, name) for name in integrations.__all__]
    assert len(resolved) == len(integrations.__all__)

    ns: dict[str, object] = {}
    exec("from autoclip_vn.integrations import *", ns)
    for name in integrations.__all__:
        assert name in ns


def test_integrations_api_auth_and_flows(int_env: Path, monkeypatch: pytest.MonkeyPatch):
    import httpx
    from fastapi.testclient import TestClient
    from autoclip_vn.integrations import google_defaults, google_oauth, scheduler
    from autoclip_vn.studio import app as appmod, db as studio_db

    monkeypatch.setattr(studio_db, "_conn", None)
    monkeypatch.setattr(google_defaults, "DEFAULT_GOOGLE_CLIENT_ID", "test-default-cid")
    monkeypatch.setattr(google_defaults, "DEFAULT_GOOGLE_CLIENT_SECRET", "")
    monkeypatch.delenv("AUTOCLIP_GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", raising=False)
    monkeypatch.setattr(appmod.worker, "start", lambda: None)
    monkeypatch.setattr(appmod.worker, "stop", lambda: None)
    appmod._fails.clear()

    with google_oauth._pkce_lock:
        google_oauth._pkce_states.clear()

    tok = "secret-studio-tok-123"
    settings.save({"access_token": tok})
    auth_hdr = {"Authorization": f"Bearer {tok}"}

    # Mock toàn bộ httpx.Client trong google_oauth, sheets_logger, telegram_bot
    bot_tok = "987654321:ABCdefGHIjklMNOpqrsTUVwxyz123456"
    refresh_tok = "1//oauth-refresh-secret-999888777"
    access_tok = "ya29.mock-access-token-secret-111"

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == google_oauth.GOOGLE_TOKEN_URL:
            return httpx.Response(
                200,
                json={
                    "access_token": access_tok,
                    "refresh_token": refresh_tok,
                    "scope": f"{google_oauth.SCOPE_YOUTUBE_UPLOAD} {google_oauth.SCOPE_USERINFO_EMAIL} {google_oauth.SCOPE_SHEETS}",
                    "token_type": "Bearer",
                },
            )
        if url == google_oauth.GOOGLE_USERINFO_URL:
            return httpx.Response(200, json={"email": "creator@example.com"})
        if url == google_oauth.GOOGLE_REVOKE_URL:
            return httpx.Response(200, json={})
        if url == "https://sheets.googleapis.com/v4/spreadsheets":
            return httpx.Response(
                200,
                json={
                    "spreadsheetId": "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
                    "spreadsheetUrl": "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit",
                    "sheets": [{"properties": {"sheetId": 0}}],
                },
            )
        if url.startswith("https://sheets.googleapis.com/v4/spreadsheets/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"):
            if ":append" in url:
                return httpx.Response(200, json={"updates": {"updatedRange": "AutoClipEvents!A2:J2"}})
            return httpx.Response(200, json={})
        if f"/bot{bot_tok}/getMe" in url:
            return httpx.Response(200, json={"ok": True, "result": {"id": 111222, "username": "AutoClipTestBot", "first_name": "AutoClip"}})
        if f"/bot{bot_tok}/sendMessage" in url:
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 42}})
        return httpx.Response(404, json={"error": f"unexpected url: {url}"})

    mock_transport = httpx.MockTransport(_mock_handler)
    orig_client = httpx.Client

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = mock_transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _patched_client)

    sync_calls: list[int] = []
    orig_sync = appmod.integration_manager.sync_with_settings

    def _spy_sync():
        sync_calls.append(1)
        return orig_sync()

    monkeypatch.setattr(appmod.integration_manager, "sync_with_settings", _spy_sync)

    client = TestClient(appmod.app, base_url="http://127.0.0.1:8765")

    # 1. Yêu cầu auth cho /api/integrations/status & /api/integrations/google/status
    assert client.get("/api/integrations/status").status_code == 401
    assert client.get("/api/integrations/google/status").status_code == 401

    st_r = client.get("/api/integrations/status", headers=auth_hdr)
    assert st_r.status_code == 200
    g_r = client.get("/api/integrations/google/status", headers=auth_hdr)
    assert g_r.status_code == 200
    assert g_r.json()["connected"] is False

    # Non-loopback host bị từ chối khi chưa đặt AUTOCLIP_PUBLIC_URL
    bad_host_r = client.post(
        "/api/integrations/google/start",
        headers={**auth_hdr, "Host": "evil.example"},
        json={"include_sheets": True},
    )
    assert bad_host_r.status_code == 400

    # 2. /api/integrations/google/callback nằm trong OPEN_PATHS nhưng từ chối state giả + chống XSS + có security headers
    bad_cb = client.get(
        "/api/integrations/google/callback",
        params={"state": "invalid", "error": "</script><img src=x onerror=alert(1)>"},
    )
    assert bad_cb.status_code == 400
    assert "</script><img" not in bad_cb.text
    assert bad_cb.headers.get("x-frame-options") == "DENY"
    assert "no-store" in (bad_cb.headers.get("cache-control") or "")
    assert "default-src 'none'" in (bad_cb.headers.get("content-security-policy") or "")

    # 3. End-to-end Google OAuth start -> callback (không cần auth) -> status + /api/publish/connectors
    start_r = client.post(
        "/api/integrations/google/start",
        headers=auth_hdr,
        json={"include_sheets": True},
    )
    assert start_r.status_code == 200
    start_data = start_r.json()
    assert "accounts.google.com" in start_data["auth_url"]
    state = start_data["state"]

    cb_r = client.get(
        "/api/integrations/google/callback",
        params={"code": "authcode-demo", "state": state},
    )
    assert cb_r.status_code == 200
    assert "autoclip-oauth-done" in cb_r.text
    assert cb_r.headers.get("x-frame-options") == "DENY"
    assert "no-store" in (cb_r.headers.get("cache-control") or "")

    # State chỉ dùng 1 lần
    reuse_r = client.get(
        "/api/integrations/google/callback",
        params={"code": "authcode-demo", "state": state},
    )
    assert reuse_r.status_code == 400

    gs = client.get("/api/integrations/google/status", headers=auth_hdr).json()
    assert gs["connected"] is True
    assert gs["email"] == "creator@example.com"
    assert gs["has_youtube"] is True
    assert gs["has_sheets"] is True

    conns = client.get("/api/publish/connectors", headers=auth_hdr).json()
    assert conns["youtube"]["configured"] is True
    assert conns["youtube"]["account_name"] == "creator@example.com"
    assert refresh_tok not in json.dumps(conns)
    assert access_tok not in json.dumps(conns)

    # 4. Sheets create & test
    sh_create = client.post("/api/integrations/google/sheets/create", headers=auth_hdr)
    assert sh_create.status_code == 200
    assert sh_create.json()["sheet_id"] == "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"
    assert settings.load()["automation"]["google_sheets_enabled"] is True

    sh_test = client.post("/api/integrations/google/sheets/test", headers=auth_hdr, json={})
    assert sh_test.status_code == 200
    assert sh_test.json()["ok"] is True

    # 5. Telegram connect -> pair -> test -> disconnect
    tg_conn = client.post(
        "/api/integrations/telegram/connect",
        headers=auth_hdr,
        json={"bot_token": bot_tok},
    )
    assert tg_conn.status_code == 200
    assert tg_conn.json()["bot_username"] == "AutoClipTestBot"

    tg_pair = client.post("/api/integrations/telegram/pair", headers=auth_hdr)
    assert tg_pair.status_code == 200
    pair_data = tg_pair.json()
    assert pair_data["deep_link"] == f"https://t.me/AutoClipTestBot?start={pair_data['code']}"

    # Test khi chưa có chat_id -> 422
    tg_test_empty = client.post("/api/integrations/telegram/test", headers=auth_hdr)
    assert tg_test_empty.status_code == 422

    # Lưu chat_id rồi test -> 200
    before_sync = len(sync_calls)
    put_ok = client.put(
        "/api/settings",
        headers=auth_hdr,
        json={"automation": {"telegram_chat_ids": "5828613954"}},
    )
    assert put_ok.status_code == 200
    assert len(sync_calls) > before_sync

    tg_test_ok = client.post("/api/integrations/telegram/test", headers=auth_hdr)
    assert tg_test_ok.status_code == 200
    assert tg_test_ok.json()["sent_to"] == ["5828613954"]

    # Unified status không bao giờ lộ bot_token / refresh_token / access_token / client_secret
    full_st = client.get("/api/integrations/status", headers=auth_hdr)
    assert full_st.status_code == 200
    dump = full_st.text
    for secret_val in (bot_tok, refresh_tok, access_tok, tok):
        assert secret_val not in dump

    # 6. PUT /api/settings validation: 422 khi automation.telegram_enabled không phải bool
    bad_put = client.put(
        "/api/settings",
        headers=auth_hdr,
        json={"automation": {"telegram_enabled": "yes"}},
    )
    assert bad_put.status_code == 422

    # 7. Scheduler run-now
    monkeypatch.setattr(scheduler, "run_publish_due", lambda: {"ok": True, "checked": 0, "published": 0})
    monkeypatch.setattr(
        scheduler,
        "run_daily_discover",
        lambda **kw: {"ok": True, "skipped": False, "status": "done", "pending_count": 2},
    )
    r_pub = client.post("/api/integrations/scheduler/run-now", headers=auth_hdr, json={"task": "publish_due"})
    assert r_pub.status_code == 200 and r_pub.json()["task"] == "publish_due"
    r_disc = client.post("/api/integrations/scheduler/run-now", headers=auth_hdr, json={"task": "daily_discover"})
    assert r_disc.status_code == 200 and r_disc.json()["pending_count"] == 2
    r_bad_task = client.post("/api/integrations/scheduler/run-now", headers=auth_hdr, json={"task": "bad_task"})
    assert r_bad_task.status_code == 422

    # 8. Disconnect Telegram & Google
    assert client.post("/api/integrations/telegram/disconnect", headers=auth_hdr).status_code == 200
    assert client.post("/api/integrations/google/disconnect", headers=auth_hdr).status_code == 200
    assert client.get("/api/integrations/google/status", headers=auth_hdr).json()["connected"] is False


def test_studio_html_integrations_card_invariants():
    import re

    root = Path(__file__).resolve().parents[1]
    html = (root / "autoclip_vn" / "studio" / "static" / "index.html").read_text(encoding="utf-8")

    # 1. #int_card tồn tại ngoài #settings_core_wrap và đứng ngay phía trên #wh_card
    pos_core = html.index('id="settings_core_wrap"')
    pos_rg = html.index('id="rg_card"')
    pos_int = html.index('id="int_card"')
    pos_wh = html.index('id="wh_card"')
    assert pos_core < pos_rg < pos_int < pos_wh

    # 2. Không có script/link external http(s)://
    assert not re.search(r"<(?:script|link)\b[^>]+(?:src|href)\s*=\s*['\"]https?://", html, re.I)

    # 3. Giữ nguyên đúng 2 thẻ <script>
    script_tags = re.findall(r"<script\b[^>]*>", html, re.I)
    assert len(script_tags) == 2

    # 4. postMessage kiểm tra origin khớp window.location.origin và xử lý autoclip-oauth-done
    assert "autoclip-oauth-done" in html
    assert "window.location.origin" in html

    # 5. Mảng SF KHÔNG được chứa automation
    m_sf = re.search(r"const SF\s*=\s*\[([^\n]+)\];", html)
    assert m_sf is not None
    assert "automation" not in m_sf.group(1)

    # 6. Có responsive CSS cho #int_card trong @media(max-width:640px)
    m_640 = re.search(r"@media\(max-width:640px\)\{(.*?)\n\}", html, re.S)
    assert m_640 is not None
    assert "#int_card" in m_640.group(1)

    # 7. #int_ap_run không dùng inline align-self:flex-end; CSS desktop đặt ngoài @media(max-width:640px)
    assert 'id="int_ap_run" style="align-self:flex-end"' not in html
    assert "#int_ap_run{align-self:flex-end}" in html.split("@media(max-width:640px)")[0]
    assert "#int_ap_run{align-self:stretch}" in m_640.group(1)

    # 8. #int_tg_pair ẩn link khi deep_link rỗng (không gán href='#') và copy fallback sang #int_tg_pair_code
    assert "r.deep_link||'#'" not in html
    assert "link.classList.add('hide')" in html
    assert "link.getAttribute('href')" in html


def test_bare_ya29_token_and_live_token_redaction(int_db_env: Path):
    import httpx
    from autoclip_vn import webhooks as wh_mod
    from autoclip_vn.integrations import outbox
    from autoclip_vn.publish.connectors import PublishError, YouTubeShortsConnector
    from autoclip_vn.publish.models import Post
    from autoclip_vn.studio import db

    bare_tok = "ya29.a0Mock.Secret.Token123"
    # sensitive_values bỏ qua chuỗi toàn dấu '*'
    assert pub_secrets.sensitive_values(
        {"access_token": "***", "client_secret": "  ****  ", "refresh_token": "1//real-secret-token-99"}
    ) == ("1//real-secret-token-99",)

    # Bare ya29.a0... bị che bởi secrets.redact và webhooks.redact_all (nhưng không đụng chữ thường có dấu '.')
    assert pub_secrets.redact(f"Error token={bare_tok} act.foo.bar sk.foo.bar") == "Error token=*** act.foo.bar sk.foo.bar"
    assert wh_security.redact_all(f"Error token={bare_tok} act.foo.bar sk.foo.bar") == "Error token=*** act.foo.bar sk.foo.bar"

    # YouTubeShortsConnector.publish: token vừa refresh (không nằm trong creds) phải bị che trong _http_err & HTTPError
    vid = int_db_env.parent / "live_tok.mp4"
    vid.write_bytes(b"mp4")
    post_yt = Post(id=77, job_id=1, platform="youtube", title="LiveTok", description="Desc")
    creds = {"client_id": "cid-live", "refresh_token": "1//refresh-live-123456"}

    def http_err_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": bare_tok})
        # Kể cả token ngắn không theo mẫu cũng phải bị che vì được truyền qua extra=(tok,)
        return httpx.Response(400, text=f"{'x' * 285}{bare_tok} tail")

    yt_http = YouTubeShortsConnector(transport=httpx.MockTransport(http_err_handler))
    with pytest.raises(PublishError) as http_exc:
        yt_http.publish(post_yt, vid, creds)
    assert bare_tok not in str(http_exc.value)
    assert "Secret.Token123" not in str(http_exc.value)
    assert "***" in str(http_exc.value)

    # Token không khớp _TOKEN_PAT nhưng là live tok vừa mint vẫn bị che trong _http_err và httpx.HTTPError
    custom_live_tok = "opaque-live-tok-987654"

    def custom_http_err_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": custom_live_tok})
        return httpx.Response(500, text=f"upstream failed with {custom_live_tok}")

    with pytest.raises(PublishError) as custom_exc:
        YouTubeShortsConnector(transport=httpx.MockTransport(custom_http_err_handler)).publish(post_yt, vid, creds)
    assert custom_live_tok not in str(custom_exc.value)

    def net_err_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": custom_live_tok})
        raise httpx.ReadTimeout(f"timeout bearing {custom_live_tok} and {bare_tok}", request=req)

    with pytest.raises(PublishError) as net_exc:
        YouTubeShortsConnector(transport=httpx.MockTransport(net_err_handler)).publish(post_yt, vid, creds)
    assert custom_live_tok not in str(net_exc.value)
    assert bare_tok not in str(net_exc.value)

    # outbox last_error che bare ya29.a0... và bot_token
    settings.save({"automation": {"telegram_enabled": True, "telegram_chat_ids": "5828613954"}})
    pub_secrets.save_integration_secret("telegram", {"bot_token": "123456:ABCdefGHIjklMNOpqrsTUVwxyz1234"})
    with db.transaction() as c:
        wh_mod.enqueue_event("job.failed", {"job_id": 99, "status": "failed"}, conn=c, now=100.0)
    claimed = outbox.claim_due_outbox(now=100.0)
    assert len(claimed) == 1

    def fail_sender(tok: str, cid: str, msg: str) -> None:
        raise RuntimeError(f"leaked {bare_tok} and {tok}")

    res_out = outbox.dispatch_outbox_item(claimed[0], now=100.0, tg_sender=fail_sender)
    assert bare_tok not in res_out["last_error"]
    assert "123456:ABCdef" not in res_out["last_error"]
    summary = outbox.outbox_summary()
    assert bare_tok not in summary["last_error"]
    assert "123456:ABCdef" not in summary["last_error"]


def test_google_oauth_reconnect_saved_custom_client_preserves_secret(
    int_env: Path, monkeypatch: pytest.MonkeyPatch
):
    from urllib.parse import parse_qs

    import httpx
    from autoclip_vn.integrations import google_oauth

    monkeypatch.delenv("AUTOCLIP_GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", raising=False)

    saved_cid = "saved-custom-cid-123"
    saved_csec = "GOCSPX-saved-custom-secret-456"
    pub_secrets.replace_secret(
        "youtube",
        {
            "client_id": saved_cid,
            "client_secret": saved_csec,
            "refresh_token": "1//old-refresh-token-123456",
            "use_custom_client": "1",
        },
    )

    captured_forms: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com" and req.url.path == "/token":
            captured_forms.append({k: v[0] for k, v in parse_qs(req.content.decode("utf-8")).items()})
            return httpx.Response(200, json={"access_token": "ya29.a0FreshToken123456"})
        if req.url.host == "www.googleapis.com" and req.url.path == "/oauth2/v2/userinfo":
            return httpx.Response(200, json={"email": "custom@example.com"})
        return httpx.Response(404)

    tr = httpx.MockTransport(handler)
    started = google_oauth.start_oauth(
        "http://127.0.0.1:8765/api/integrations/google/callback",
        custom_client_id=saved_cid,
        custom_client_secret=None,
    )
    code, _, _ = google_oauth.handle_callback("auth-code-custom", started["state"], None, transport=tr)
    assert code == 200
    assert captured_forms[0]["client_id"] == saved_cid
    assert captured_forms[0]["client_secret"] == saved_csec
    assert pub_secrets.get_integration_secret("youtube")["client_secret"] == saved_csec

    # Cũng kiểm tra trường hợp caller truyền "" (như Studio API endpoint khi ô secret để trống)
    started_empty = google_oauth.start_oauth(
        "http://127.0.0.1:8765/api/integrations/google/callback",
        custom_client_id=saved_cid,
        custom_client_secret="",
    )
    code2, _, _ = google_oauth.handle_callback("auth-code-custom-2", started_empty["state"], None, transport=tr)
    assert code2 == 200
    assert captured_forms[1]["client_secret"] == saved_csec

    # Đổi sang client_id khác không được lộ client_secret của client cũ
    started_other = google_oauth.start_oauth(
        "http://127.0.0.1:8765/api/integrations/google/callback",
        custom_client_id="other-custom-cid-999",
        custom_client_secret=None,
    )
    code3, _, _ = google_oauth.handle_callback("auth-code-other", started_other["state"], None, transport=tr)
    assert code3 == 400  # refresh_token không khớp client mới & không có secret cũ gửi đi
    assert "client_secret" not in captured_forms[2]


def test_telegram_switch_bot_resets_update_id_clears_pairing_and_skips_stale_uid(
    int_db_env: Path, monkeypatch: pytest.MonkeyPatch
):
    import sqlite3
    import httpx
    from autoclip_vn.integrations import outbox, telegram_bot

    tok_a = "111111111:ABCdefGHIjklMNOpqrsTUVwxyz12345"
    tok_b = "222222222:ZYXwvuTSRqpONMlkjIHGfedCBA54321"

    def bot_a_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/getMe"):
            return httpx.Response(200, json={"ok": True, "result": {"id": 1001, "username": "BotA"}})
        return httpx.Response(404)

    def bot_b_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/getMe"):
            return httpx.Response(200, json={"ok": True, "result": {"id": 2002, "username": "BotB"}})
        return httpx.Response(404)

    telegram_bot.connect_bot(tok_a, transport=httpx.MockTransport(bot_a_handler))
    assert outbox.get_state("telegram_last_bot_id") == "1001"

    outbox.set_state("telegram_last_update_id", "500")
    pair = telegram_bot.create_pairing_code(now=1000.0)

    # Kết nối lại cùng bot_id=1001 -> giữ nguyên telegram_last_update_id, nhưng xóa pairing code cũ
    telegram_bot.connect_bot(tok_a, transport=httpx.MockTransport(bot_a_handler))
    assert outbox.get_state("telegram_last_update_id") == "500"
    assert outbox.get_state("telegram_last_bot_id") == "1001"
    rej = telegram_bot.handle_update(
        {"update_id": 1, "message": {"message_id": 1, "date": 1001, "chat": {"id": 5828613954, "type": "private"}, "text": f"/start {pair['code']}"}},
        tok_a,
        bot_username="BotA",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})),
        now=1001.0,
    )
    assert rej["action"] == "pair_rejected"

    # Chuyển sang bot_id=2002 -> reset telegram_last_update_id về "" và cập nhật telegram_last_bot_id
    telegram_bot.connect_bot(tok_b, transport=httpx.MockTransport(bot_b_handler))
    assert outbox.get_state("telegram_last_bot_id") == "2002"
    assert outbox.get_state("telegram_last_update_id") == ""

    # poll_once bỏ qua cập nhật telegram_last_update_id nếu uid <= cur_saved
    outbox.set_state("telegram_last_update_id", "200")

    def stale_poll_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/getUpdates"):
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": [
                        {"update_id": 150, "message": {"message_id": 1, "date": 10, "chat": {"id": 999, "type": "private"}, "text": "hi"}},
                        {"update_id": 200, "message": {"message_id": 2, "date": 10, "chat": {"id": 999, "type": "private"}, "text": "hi"}},
                    ],
                },
            )
        return httpx.Response(404)

    telegram_bot.poll_once(tok_b, offset=150, transport=httpx.MockTransport(stale_poll_handler))
    assert outbox.get_state("telegram_last_update_id") == "200"

    # telegram_status(): chỉ nhận ASCII digits, bắt sqlite3.Error
    outbox.set_state("telegram_last_update_id", "²³")
    assert telegram_bot.telegram_status()["last_update_id"] == 0

    monkeypatch.setattr(outbox, "get_state", lambda k: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
    assert telegram_bot.telegram_status()["last_update_id"] == 0


def test_sheets_and_settings_edge_cases_and_408(int_env: Path):
    import httpx
    from autoclip_vn.integrations import sheets_logger, telegram_bot

    # create_events_spreadsheet() nhận JSON lỗi -> SheetsError(permanent=False, status_code=502)
    pub_secrets.replace_secret(
        "youtube",
        {"client_id": "cid-sh", "refresh_token": "1//sh-rtok-1234567890", "access_token": "ya29.a0SheetsTok123"},
    )

    def bad_json_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    with pytest.raises(sheets_logger.SheetsError) as bad_json_exc:
        sheets_logger.create_events_spreadsheet(transport=httpx.MockTransport(bad_json_handler))
    assert bad_json_exc.value.permanent is False
    assert bad_json_exc.value.status_code == 502

    # HTTP 408 là lỗi tạm thời (transient) ở cả sheets_logger và telegram_bot
    sid = "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"
    with pytest.raises(sheets_logger.SheetsError) as sh_408_exc:
        sheets_logger.append_event_row(
            sid,
            {"id": "d408", "event": "webhook.test", "timestamp": 1, "data": {}},
            transport=httpx.MockTransport(lambda req: httpx.Response(408, text="Request Timeout")),
        )
    assert sh_408_exc.value.permanent is False
    assert sh_408_exc.value.status_code == 408

    with pytest.raises(telegram_bot.TelegramApiError) as tg_408_exc:
        telegram_bot.connect_bot(
            "987654321:ABCdefGHIjklMNOpqrsTUVwxyz12345",
            transport=httpx.MockTransport(lambda req: httpx.Response(408, json={"ok": False, "error_code": 408, "description": "Timeout"})),
        )
    assert tg_408_exc.value.permanent is False
    assert tg_408_exc.value.status_code == 408

    # Trailing boundary (?=[/?#]|$) từ chối ID > 128 ký tự trong URL thay vì cắt xén 128 ký tự đầu
    too_long_id = "A" * 130
    with pytest.raises(ValueError):
        sheets_logger.extract_sheet_id(f"https://docs.google.com/spreadsheets/d/{too_long_id}/edit")

    # settings.save(): đổi google_sheets_url khi không gửi google_sheets_id phải cập nhật google_sheets_id mới
    id_a = "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms"
    id_b = "2CyiNWt1YSB6oGNeLwCeCAkhnVVrqumct85PhwF3vqnt"
    s1 = settings.save({"automation": {"google_sheets_url": f"https://docs.google.com/spreadsheets/d/{id_a}/edit"}})
    assert s1["automation"]["google_sheets_id"] == id_a

    s2 = settings.save({"automation": {"google_sheets_url": f"https://docs.google.com/spreadsheets/d/{id_b}/edit"}})
    assert s2["automation"]["google_sheets_id"] == id_b

    # Nếu google_sheets_url xóa rỗng mà không gửi google_sheets_id -> xóa cả google_sheets_id
    s3 = settings.save({"automation": {"google_sheets_url": ""}})
    assert s3["automation"]["google_sheets_id"] == ""






def test_hardening_windows_fchmod_ssrf_and_discover_cooldown(int_db_env: Path, monkeypatch: pytest.MonkeyPatch):
    int_env = int_db_env
    import os
    import time
    from autoclip_vn import settings
    from autoclip_vn.discover import service as discover_service
    from autoclip_vn.integrations import outbox, scheduler
    from autoclip_vn.publish import secrets as pub_secrets, service as pub_service
    from autoclip_vn.studio import db, jobs_service

    # 1. Windows không có os.fchmod -> _write_secrets vẫn chạy sạch không AttributeError
    monkeypatch.delattr(os, "fchmod", raising=False)
    pub_secrets.save_secret("youtube", {"client_id": "win-cid", "client_secret": "GOCSPX-winsecret99", "refresh_token": "1//win-rtok-1234567890"})
    assert pub_secrets.get_secret("youtube")["client_id"] == "win-cid"

    # 2. check_remote_source & source_b chặn loopback/LAN ngay cả khi AUTOCLIP_WEBHOOK_BLOCK_PRIVATE chưa bật
    monkeypatch.delenv("AUTOCLIP_WEBHOOK_BLOCK_PRIVATE", raising=False)
    with pytest.raises(ValueError):
        jobs_service.check_remote_source("http://127.0.0.1:8765/api/system")
    with pytest.raises(jobs_service.JobValidationError) as sb_exc:
        jobs_service.create_jobs_payload(
            "compare",
            ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
            {"source_b": "http://127.0.0.1:8765/secret.mp4"},
            restrict_remote_sources=True,
        )
    assert sb_exc.value.status_code == 422

    # 3. daily_discover thất bại kích hoạt cooldown 30 phút (không spam every 30s) trừ khi force=True
    settings.save(
        {
            "automation": {
                "daily_discover_enabled": True,
                "daily_discover_hour": 0,
                "daily_discover_minute": 0,
                "daily_discover_topic": "nhạc chill",
            }
        }
    )
    calls = {"n": 0}

    def failing_discover(**kwargs):
        calls["n"] += 1
        raise RuntimeError("yt rate limit 429")

    monkeypatch.setattr(discover_service, "discover", failing_discover)
    t1 = scheduler.run_tick()
    assert t1["daily_discover"]["ok"] is False and t1["daily_discover"]["status"] == "error"
    assert calls["n"] == 1

    # Nhịp run_tick thứ 2 ngay sau đó (< 30 phút) phải bị skip bởi retry_cooldown (không spam YouTube mỗi 30s)
    t2 = scheduler.run_tick()
    assert t2["daily_discover"]["skipped"] is True and t2["daily_discover"]["reason"] == "retry_cooldown"
    assert calls["n"] == 1

    # force=True bỏ qua cooldown
    r3 = scheduler.run_daily_discover(force=True, searcher=object())
    assert r3["ok"] is False and calls["n"] == 2

    # 4. PublishConflictError không ghi bẩn scheduler_last_publish_error
    jid = db.create("chorus", "https://www.youtube.com/watch?v=pubconflict", {}, out_dir=str(int_env / "out_pc"))
    (int_env / "out_pc").mkdir(parents=True, exist_ok=True)
    (int_env / "out_pc" / "video.mp4").write_bytes(b"mp4")
    db.update(jid, status="done")
    past = time.time() - 60
    p = pub_service.create_post(jid, platform="export", title="Conflict Post", scheduled_at=past)
    pub_service.approve_post(p["id"], copyright_ack=True)
    # Đẩy vào trạng thái publishing hoặc không thể claim -> PublishConflictError
    monkeypatch.setattr(pub_service, "publish_post", lambda *a, **kw: (_ for _ in ()).throw(pub_service.PublishConflictError("busy")))
    pub_res = scheduler.run_publish_due()
    assert p["id"] in pub_res["skipped_ids"]
    assert scheduler.scheduler_status()["last_publish_error"] == ""


def test_hardening_telegram_outbox_oauth_and_tiktok(int_db_env: Path, monkeypatch: pytest.MonkeyPatch):
    int_env = int_db_env
    import time
    from fastapi.testclient import TestClient
    import httpx
    from autoclip_vn import settings
    from autoclip_vn.integrations import google_oauth, outbox, telegram_bot
    from autoclip_vn.publish import connectors, models as pub_models, secrets as pub_secrets
    from autoclip_vn.studio import app as appmod, db

    # 1. poll_once(should_continue=lambda: False) KHÔNG ghi đè telegram_last_update_id
    outbox.set_state("telegram_last_update_id", "")
    bot_tok = "111222333:ABCdefGHIjklMNOpqrsTUVwxyz12345"

    def upd_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "result": [{"update_id": 999, "message": {"chat": {"id": 55, "type": "private"}, "text": "/help"}}]})

    telegram_bot.poll_once(bot_tok, transport=httpx.MockTransport(upd_handler), should_continue=lambda: False)
    assert outbox.get_state("telegram_last_update_id") == ""

    # 2. Mã ghép đôi KHÔNG bị đốt nếu settings.save ném ValueError (telegram_chat_ids quá 500 ký tự)
    pub_secrets.save_integration_secret("telegram", {"bot_token": bot_tok, "bot_username": "AutoClipTestBot"})
    pair = telegram_bot.create_pairing_code()
    monkeypatch.setattr(telegram_bot, "_add_paired_chat_id", lambda cid: (_ for _ in ()).throw(ValueError("Quá 500 ký tự")))
    res_fail = telegram_bot.handle_update(
        {
            "update_id": 1001,
            "message": {"chat": {"id": 55, "type": "private"}, "date": int(time.time()), "text": f"/start {pair['code']}"},
        },
        bot_tok,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})),
    )
    assert res_fail["action"] == "pair_error"
    assert telegram_bot._verify_and_consume_pairing_code(pair["code"], consume=False) is True

    # 3. dispatch_due_outbox không để kẹt 'processing' nếu dispatch_outbox_item văng lỗi bất ngờ; outbox_summary xóa last_error khi mới nhất thành công
    settings.save({"automation": {"telegram_enabled": True, "telegram_chat_ids": "55"}})
    with db.transaction() as c:
        outbox.enqueue_from_tx(c, "job.done", {"job_id": 1, "status": "done"}, time.time())
    with monkeypatch.context() as mp:
        mp.setattr(outbox, "dispatch_outbox_item", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom-token-111222333:ABCdefGHIjklMNOpqrsTUVwxyz12345")))
        outbox.dispatch_due_outbox(limit=5, now=time.time())
    assert outbox.outbox_summary()["processing"] == 0
    assert outbox.outbox_summary()["pending"] == 1
    assert "111222333:" not in outbox.outbox_summary()["last_error"]

    # Đưa bản ghi mới thành công -> outbox_summary()["last_error"] trở về rỗng
    with db.transaction() as c:
        outbox.enqueue_from_tx(c, "job.done", {"job_id": 2, "status": "done"}, time.time())
    # Clear item 1 trước hoặc dispatch item 2 thành công để id lớn nhất là done không lỗi
    outbox.dispatch_due_outbox(
        limit=10,
        now=time.time() + 100,
        tg_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True, "result": {"message_id": 9}})),
    )
    assert outbox.outbox_summary()["last_error"] == ""

    # 4. google_oauth: khác email từ chối tái sử dụng refresh_token cũ, Referrer-Policy: no-referrer, tắt google_sheets_enabled khi bỏ tick Sheets
    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_ID", "cid-multi-acct")
    monkeypatch.setenv("AUTOCLIP_GOOGLE_CLIENT_SECRET", "GOCSPX-multisecret99")
    pub_secrets.replace_secret(
        "youtube",
        {
            "client_id": "cid-multi-acct",
            "client_secret": "GOCSPX-multisecret99",
            "refresh_token": "1//old-acct-rtok-1234567890",
            "email": "old@gmail.com",
            "scopes": google_oauth.SCOPE_YOUTUBE_UPLOAD,
        },
    )
    settings.save({"automation": {"google_sheets_enabled": True}})

    st_diff = google_oauth.start_oauth("http://127.0.0.1:8765/api/integrations/google/callback", include_sheets=False)
    code_st_diff, _html_diff, hdr_diff = google_oauth.handle_callback(
        "code-1",
        st_diff["state"],
        None,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"access_token": "ya29.a0DiffAcctTok", "scope": google_oauth.SCOPE_YOUTUBE_UPLOAD})
            if "oauth2.googleapis.com/token" in str(req.url)
            else httpx.Response(200, json={"email": "new@gmail.com"})
        ),
    )
    assert code_st_diff == 400
    assert hdr_diff.get("Referrer-Policy") == "no-referrer"

    # Cùng email, user bỏ tick Sheets -> thành công và google_sheets_enabled tự tắt về False
    st_same = google_oauth.start_oauth("http://127.0.0.1:8765/api/integrations/google/callback", include_sheets=True)
    code_st_same, _html_same, _hdr_same = google_oauth.handle_callback(
        "code-2",
        st_same["state"],
        None,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"access_token": "ya29.a0SameAcctTok", "scope": google_oauth.SCOPE_YOUTUBE_UPLOAD})
            if "oauth2.googleapis.com/token" in str(req.url)
            else httpx.Response(200, json={"email": "old@gmail.com"})
        ),
    )
    assert code_st_same == 200
    assert settings.load()["automation"]["google_sheets_enabled"] is False

    # 5. TikTokConnector từ chối file rỗng 0 byte sạch sẽ trước khi tạo Content-Range
    empty_mp4 = int_env / "empty.mp4"
    empty_mp4.write_bytes(b"")
    post_obj = pub_models.Post(id=1, job_id=1, platform="tiktok", title="Empty", description="", hashtags=[])
    with pytest.raises(connectors.PublishError, match="rỗng"):
        connectors.TikTokConnector().publish(post_obj, empty_mp4, {"access_token": "act.valid-tok-123456"})


def test_audit_fixes_telegram_commands_idempotency_header_and_youtube_delete(int_db_env: Path, monkeypatch):
    import httpx
    from fastapi.testclient import TestClient
    from autoclip_vn.integrations import telegram_bot
    from autoclip_vn.studio import app as studio_app, db

    # 1. Telegram /queue, /discover, /publish
    settings.save({"automation": {"telegram_enabled": True, "telegram_chat_ids": "998877"}})
    jid = db.create("chorus", "https://youtube.com/watch?v=q1", {}, title="Demo Q")
    sent_msgs: list[str] = []

    def _tg_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sendMessage"):
            body = json.loads(req.content.decode("utf-8"))
            sent_msgs.append(body.get("text", ""))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})
        return httpx.Response(404)

    tr = httpx.MockTransport(_tg_handler)
    r_q = telegram_bot.handle_update(
        {"update_id": 1, "message": {"chat": {"id": 998877, "type": "private"}, "text": "/queue", "date": 9999999999}},
        "123456:abcdefghijklmnopqrstuvwxyzABC",
        transport=tr,
    )
    assert r_q["action"] == "queue" and r_q["count"] >= 1
    assert f"#{jid}" in sent_msgs[-1]

    from autoclip_vn.discover import service as discover_service
    monkeypatch.setattr(
        discover_service,
        "discover",
        lambda topic, searcher=None: {"id": 42, "candidates": [{"id": 1, "score": 95, "title": "Hit Moi"}]},
    )
    r_d = telegram_bot.handle_update(
        {"update_id": 2, "message": {"chat": {"id": 998877, "type": "private"}, "text": "/discover vpop", "date": 9999999999}},
        "123456:abcdefghijklmnopqrstuvwxyzABC",
        transport=tr,
    )
    assert r_d["action"] == "discover" and r_d["discovery_id"] == 42
    assert "Hit Moi" in sent_msgs[-1]

    r_p = telegram_bot.handle_update(
        {"update_id": 3, "message": {"chat": {"id": 998877, "type": "private"}, "text": "/publish 9999", "date": 9999999999}},
        "123456:abcdefghijklmnopqrstuvwxyzABC",
        transport=tr,
    )
    assert r_p["action"] == "publish_error"

    # 2. POST /api/webhooks/trigger accepts Idempotency-Key HTTP header
    settings.save({"automation": {"google_sheets_enabled": True}})
    with monkeypatch.context() as mp:
        mp.setattr(studio_app.worker, "start", lambda: None)
        mp.setattr(studio_app.worker, "stop", lambda: None)
        with TestClient(studio_app.app) as tc:
            r_del = tc.delete("/api/publish/connectors/youtube")
            assert r_del.status_code == 200
            assert settings.load()["automation"]["google_sheets_enabled"] is False

            r_wh = tc.post(
                "/api/webhooks/trigger",
                headers={"Idempotency-Key": "hdr-idem-001"},
                json={"action": "create_job", "payload": {"kind": "chorus", "source": "ytsearch1:son tung"}},
            )
            assert r_wh.status_code == 200
            r_wh2 = tc.post(
                "/api/webhooks/trigger",
                headers={"Idempotency-Key": "hdr-idem-001"},
                json={"action": "create_job", "payload": {"kind": "chorus", "source": "ytsearch1:son tung"}},
            )
            assert r_wh2.status_code == 200
            assert r_wh2.headers.get("X-Idempotent-Replay") == "true"


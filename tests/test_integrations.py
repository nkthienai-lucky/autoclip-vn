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

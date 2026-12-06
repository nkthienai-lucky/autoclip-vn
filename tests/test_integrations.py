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

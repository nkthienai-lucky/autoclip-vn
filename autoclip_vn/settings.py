"""Cài đặt chạy (JSON, sửa được trên giao diện): thiết bị, bộ mã hoá, LLM, nhận lời, thương hiệu."""

from __future__ import annotations

import copy
import json
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any

from .config import ROOT

_env_data = os.getenv("AUTOCLIP_DATA", "").strip()
DATA = Path(_env_data) if _env_data else (ROOT / "data")
SETTINGS_FILE = DATA / "settings.json"
_lock = threading.RLock()
_corrupt = False

DEFAULTS: dict[str, Any] = {
    "device": "auto",  # auto | cpu | cuda
    "encoder": "auto",  # auto | nvenc | x264
    "cpu_threads": 0,  # 0 = tất cả
    "max_jobs": 1,  # số job chạy song song (0 = tự động)
    "nvenc_sessions": 0,  # phiên NVENC đồng thời tối đa (0 = mặc định 3)
    "retention_gb": 0,  # dung lượng tối đa của kho artifact + kết quả (GB, 0 = không giới hạn) cho `autoclip-vn gc`
    "retention_days": 0,  # tuổi tối đa (ngày, 0 = không giới hạn)
    "pitch_scan": "vocals",  # vocals (chính xác) | mix (nhanh, hợp CPU: bỏ Demucs khi quét)
    "llm": {"base_url": "", "api_key": "", "model": ""},
    "stt": {"provider": "local", "local_model": "medium", "language": "vi", "base_url": "", "api_key": "", "model": "whisper-1"},
    "tts": {"provider": "off", "voice": "", "model": "", "base_url": "", "api_key": "", "piper_model": "",
            "fallback": "espeak"},
    "music": {"dir": "", "volume_db": -18},
    "brand": {"name": "TÊN KÊNH", "tagline": "ÂM NHẠC • SHOWBIZ • CONCERT"},
    "brand_kits": [],
    "active_brand_kit": "",
    "access_token": "",  # đặt khi mở ra mạng/server
    "webhook": {"inbound_secret": ""},  # khoá HMAC-SHA256 cho POST /api/webhooks/trigger
    "automation": {
        "google_sheets_enabled": False,
        "google_sheets_id": "",
        "google_sheets_url": "",
        "telegram_enabled": False,
        "telegram_chat_ids": "",
        "telegram_notify_events": "job.done,job.failed,post.published,post.failed",
        "auto_publish_enabled": False,
        "auto_publish_interval_min": 5,
        "daily_discover_enabled": False,
        "daily_discover_hour": 8,
        "daily_discover_minute": 0,
        "daily_discover_topic": "",
    },
}
SECRET_PATHS = ("llm.api_key", "stt.api_key", "tts.api_key", "access_token", "webhook.inbound_secret")
WHISPER = {"tiny", "base", "small", "medium", "large-v2", "large-v3"}
STT_LANGUAGES = {"auto", "vi", "en", "ja", "ko", "zh", "th", "id", "fr", "es", "de"}
_SHEET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,128}$")
_SHEET_URL_ID_RE = re.compile(r"/spreadsheets/d/([A-Za-z0-9_-]{10,128})(?=[/?#]|$)")
_CHAT_ID_RE = re.compile(r"^-?\d{1,20}$")

# (kiểu, ràng buộc) cho từng khoá
SPEC: dict[str, Any] = {
    "device": ("enum", {"auto", "cpu", "cuda"}),
    "encoder": ("enum", {"auto", "nvenc", "x264"}),
    "cpu_threads": ("int", (0, 256)),
    "max_jobs": ("int", (0, 8)),  # 0 = tự động theo nhân CPU/GPU
    "nvenc_sessions": ("int", (0, 16)),
    "retention_gb": ("int", (0, 100000)),
    "retention_days": ("int", (0, 3650)),
    "pitch_scan": ("enum", {"vocals", "mix"}),
    "llm": {"base_url": ("url", 300), "api_key": ("str", 512), "model": ("str", 200)},
    "stt": {"provider": ("enum", {"local", "api"}), "local_model": ("enum", WHISPER),
            "language": ("enum", STT_LANGUAGES), "base_url": ("url", 300),
            "api_key": ("str", 512), "model": ("str", 200)},
    "tts": {"provider": ("enum", {"off", "espeak", "piper", "api"}), "voice": ("str", 200), "model": ("str", 200),
            "base_url": ("url", 300), "api_key": ("str", 512), "piper_model": ("str", 200),
            "fallback": ("enum", {"none", "espeak"})},
    "music": {"dir": ("str", 1000), "volume_db": ("int", (-40, -6))},
    "brand": {"name": ("str", 80), "tagline": ("str", 120)},
    "brand_kits": ("brand_kits", 20),
    "active_brand_kit": ("str", 64),
    "access_token": ("str", 128),
    "webhook": {"inbound_secret": ("str", 128)},
    "automation": {
        "google_sheets_enabled": ("bool", None),
        "google_sheets_id": ("sheet_id", None),
        "google_sheets_url": ("sheets_url", 500),
        "telegram_enabled": ("bool", None),
        "telegram_chat_ids": ("chat_ids", 500),
        "telegram_notify_events": ("event_list", 500),
        "auto_publish_enabled": ("bool", None),
        "auto_publish_interval_min": ("int", (1, 60)),
        "daily_discover_enabled": ("bool", None),
        "daily_discover_hour": ("int", (0, 23)),
        "daily_discover_minute": ("int", (0, 59)),
        "daily_discover_topic": ("str", 200),
    },
}


def _check_value(spec: tuple, v: Any) -> Any:
    kind, arg = spec
    if kind == "enum":
        if not isinstance(v, str) or v not in arg:
            raise ValueError(f"giá trị phải thuộc {sorted(arg)}")
        return v
    if kind == "bool":
        if not isinstance(v, bool):
            raise ValueError("phải là boolean (true/false)")
        return v
    if kind == "int":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or not arg[0] <= v <= arg[1]:
            raise ValueError(f"phải là số nguyên trong {arg[0]}..{arg[1]}")
        return int(v)
    if kind in ("str", "url", "sheets_url"):
        if not isinstance(v, str) or len(v) > arg:
            raise ValueError(f"phải là chuỗi (tối đa {arg} ký tự)")
        v = v.strip() if kind in ("url", "sheets_url") else v
        if kind in ("url", "sheets_url") and v and not v.lower().startswith(("http://", "https://")):
            raise ValueError("URL phải bắt đầu bằng http:// hoặc https://")
        if kind == "url" and v:
            from .webhooks.ssrf import validate_webhook_url

            validate_webhook_url(v, max_length=arg, block_private=False)
        if kind == "sheets_url" and v:
            from urllib.parse import urlparse

            host = (urlparse(v).hostname or "").lower()
            if host not in {"docs.google.com", "sheets.google.com"}:
                raise ValueError("Google Sheet URL phải thuộc docs.google.com hoặc sheets.google.com")
        return v
    if kind == "sheet_id":
        if not isinstance(v, str):
            raise ValueError("phải là chuỗi")
        s = v.strip()
        if s and not _SHEET_ID_RE.fullmatch(s):
            raise ValueError("Google Sheet ID không hợp lệ (10..128 ký tự A-Za-z0-9_-)")
        return s
    if kind == "chat_ids":
        if not isinstance(v, str) or len(v) > arg:
            raise ValueError(f"phải là chuỗi (tối đa {arg} ký tự)")
        s = v.strip()
        if not s:
            return ""
        parts = [p.strip() for p in s.split(",")]
        if any(not p or not _CHAT_ID_RE.fullmatch(p) for p in parts):
            raise ValueError("danh sách Telegram chat_id phải là các số nguyên cách nhau bằng dấu phẩy")
        normalized = ",".join(dict.fromkeys(parts))
        if len(normalized) > arg:
            raise ValueError(f"phải là chuỗi (tối đa {arg} ký tự)")
        return normalized
    if kind == "brand_kits":
        if not isinstance(v, list) or len(v) > arg:
            raise ValueError(f"brand_kits phải là danh sách tối đa {arg} bộ")
        from .brand_kit import BrandKit

        out_kits = []
        seen_ids: set[str] = set()
        for item in v:
            bk = BrandKit.model_validate(item)
            if bk.id in seen_ids:
                raise ValueError(f"Trùng BrandKit id: {bk.id}")
            seen_ids.add(bk.id)
            out_kits.append(bk.model_dump())
        return out_kits
    if kind == "event_list":
        if not isinstance(v, str) or len(v) > arg:
            raise ValueError(f"phải là chuỗi (tối đa {arg} ký tự)")
        s = v.strip()
        if not s:
            return ""
        if s == "*":
            return "*"
        from .webhooks.store import WEBHOOK_EVENTS

        valid = frozenset(WEBHOOK_EVENTS)
        parts = [p.strip() for p in s.split(",")]
        if any(not p or p not in valid for p in parts):
            raise ValueError(f"sự kiện không hợp lệ (chấp nhận '*' hoặc {list(WEBHOOK_EVENTS)})")
        return ",".join(dict.fromkeys(parts))
    raise AssertionError(kind)


def _normalize(cfg: Any, spec: Any, defaults: Any, strict: bool, path: str = "") -> Any:
    """strict: sai thì ném ValueError (khi lưu). Không strict: giá trị sai quay về mặc định (khi đọc file)."""
    if isinstance(spec, dict):
        if cfg is None or not isinstance(cfg, dict):
            if strict:
                raise ValueError(f"{path or 'cài đặt'}: phải là đối tượng")
            cfg = {}
        out = {}
        for k, sub in spec.items():
            if k in cfg:
                out[k] = _normalize(cfg[k], sub, defaults[k], strict, f"{path}.{k}" if path else k)
            else:
                out[k] = copy.deepcopy(defaults[k])
        if strict:
            extra = set(cfg) - set(spec) - {"_clear"}
            if extra:
                raise ValueError(f"{path or 'cài đặt'}: khoá không hợp lệ {sorted(extra)}")
        if path == "automation" and out.get("google_sheets_url") and not out.get("google_sheets_id"):
            m = _SHEET_URL_ID_RE.search(out["google_sheets_url"])
            if m:
                out["google_sheets_id"] = m.group(1)
        return out
    try:
        val = _check_value(spec, cfg)
        if path == "webhook.inbound_secret" and val:
            val = val.strip()
            if len(val) < 16:
                raise ValueError("phải có ít nhất 16 ký tự (hoặc để trống)")
        return val
    except ValueError as e:
        if strict:
            raise ValueError(f"{path}: {e}") from e
        return copy.deepcopy(defaults)


def _read_file() -> dict | None:
    for p in (SETTINGS_FILE, SETTINGS_FILE.with_suffix(".bak")):
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                continue
    return None


def corrupt() -> bool:
    return _corrupt


def load() -> dict:
    global _corrupt
    with _lock:
        data = _read_file()
        _corrupt = data is None and (SETTINGS_FILE.exists() or SETTINGS_FILE.with_suffix(".bak").exists())
        cfg = _normalize(data or {}, SPEC, DEFAULTS, strict=False)
        if _corrupt:
            # Đóng cửa an toàn: file hỏng thì KHÔNG mở API; đặt mã ngẫu nhiên không ai biết cho tới khi sửa file.
            cfg["access_token"] = secrets.token_hex(16)
            return cfg
        # .env chỉ là mặc định cho LLM, và khoá chỉ dùng khi base_url đúng là base_url trong .env.
        env_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
        if not cfg["llm"]["base_url"] and env_url:
            cfg["llm"]["base_url"] = env_url
        if not cfg["llm"]["model"] and os.getenv("LLM_MODEL"):
            cfg["llm"]["model"] = os.getenv("LLM_MODEL", "")
        if not cfg["llm"]["api_key"] and os.getenv("LLM_API_KEY") and cfg["llm"]["base_url"] == env_url:
            cfg["llm"]["api_key"] = os.getenv("LLM_API_KEY", "")
        if not cfg["access_token"] and os.getenv("AUTOCLIP_TOKEN"):
            cfg["access_token"] = os.getenv("AUTOCLIP_TOKEN", "")
        if not cfg["webhook"]["inbound_secret"]:
            env_sec = os.getenv("AUTOCLIP_INBOUND_SECRET", "").strip()
            if len(env_sec) >= 16:
                cfg["webhook"]["inbound_secret"] = env_sec
        return cfg


def _get(d: dict, path: str) -> Any:
    for k in path.split("."):
        d = d[k]
    return d


def _set(d: dict, path: str, v: Any) -> None:
    ks = path.split(".")
    for k in ks[:-1]:
        d = d[k]
    d[ks[-1]] = v


def _deep_update(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if k == "_clear":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def save(patch: dict) -> dict:
    """Gộp patch vào file sau khi kiểm kiểu (ValueError nếu sai).

    - Khoá bí mật gửi lên rỗng/'***'/null: giữ giá trị cũ. Xoá hẳn bằng patch['_clear'] = ['access_token', ...].
    - Đổi base_url (LLM/STT) mà không gửi khoá mới thì khoá cũ bị xoá, để không gửi khoá sang máy chủ khác.
    """
    if not isinstance(patch, dict):
        raise ValueError("Cài đặt phải là một đối tượng JSON")
    with _lock:
        stored = _read_file()
        if stored is None and (SETTINGS_FILE.exists() or SETTINGS_FILE.with_suffix(".bak").exists()):
            raise ValueError("settings.json đang hỏng; hãy sửa hoặc xoá file rồi thử lại")
        cur = _normalize(stored or {}, SPEC, DEFAULTS, strict=False)
        clear = patch.get("_clear", [])
        if not isinstance(clear, list) or any(c not in SECRET_PATHS for c in clear):
            raise ValueError(f"_clear chỉ nhận {list(SECRET_PATHS)}")
        new = _deep_update(cur, patch)
        for path in SECRET_PATHS:
            try:
                sent = _get(patch, path)
            except (KeyError, TypeError):
                sent = None
            if sent in (None, "", "***"):
                try:
                    _set(new, path, _get(cur, path))
                except (KeyError, TypeError):
                    pass
        new = _normalize(new, SPEC, DEFAULTS, strict=True)
        auto_patch = patch.get("automation") if isinstance(patch.get("automation"), dict) else {}
        if (
            new["automation"]["google_sheets_url"] != cur["automation"]["google_sheets_url"]
            and "google_sheets_id" not in auto_patch
        ):
            m = _SHEET_URL_ID_RE.search(new["automation"]["google_sheets_url"])
            new["automation"]["google_sheets_id"] = m.group(1) if m else ""
        for sect in ("llm", "stt", "tts"):
            if new[sect]["base_url"].rstrip("/") != cur[sect]["base_url"].rstrip("/"):
                sent = (patch.get(sect) or {}).get("api_key") if isinstance(patch.get(sect), dict) else None
                if sent in (None, "", "***"):
                    new[sect]["api_key"] = ""
            new[sect]["base_url"] = new[sect]["base_url"].rstrip("/")
        for path in clear:
            _set(new, path, "")
        DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
        if SETTINGS_FILE.exists() and stored is not None:
            bak = SETTINGS_FILE.with_suffix(".bak")
            bak_fd = os.open(bak, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(bak_fd, "w", encoding="utf-8") as bf:
                bf.write(SETTINGS_FILE.read_text(encoding="utf-8"))
            try:
                os.chmod(bak, 0o600)
            except OSError:
                pass
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # tạo với quyền 600 ngay từ đầu
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(new, ensure_ascii=False, indent=2))
        tmp.replace(SETTINGS_FILE)
    return load()


def public(cfg: dict | None = None) -> dict:
    """Bản gửi ra giao diện: che khoá bí mật."""
    cfg = copy.deepcopy(cfg or load())
    for path in SECRET_PATHS:
        _set(cfg, path, "***" if _get(cfg, path) else "")
    return cfg

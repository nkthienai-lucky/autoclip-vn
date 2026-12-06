"""Lưu trữ thông tin xác thực kênh đăng riêng tại `data/secrets.json` (mode 0600, không bao giờ lộ ra ngoài)."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path

from .. import settings
from .models import CONNECTOR_PLATFORMS

_LOCK = threading.RLock()
SECRET_NAMESPACES: tuple[str, ...] = CONNECTOR_PLATFORMS + ("telegram",)
NON_SENSITIVE_KEYS: frozenset[str] = frozenset({
    "account_name",
    "email",
    "scopes",
    "bot_username",
    "use_custom_client",
})
ALLOWED_SECRET_KEYS = frozenset({
    "client_id",
    "client_secret",
    "refresh_token",
    "access_token",
    "open_id",
    "account_name",
    "email",
    "scopes",
    "use_custom_client",
})
_TELEGRAM_SECRET_KEYS = frozenset({"bot_token", "bot_username"})
NAMESPACE_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "youtube": ALLOWED_SECRET_KEYS,
    "tiktok": ALLOWED_SECRET_KEYS,
    "telegram": _TELEGRAM_SECRET_KEYS,
}
_TOKEN_PAT = re.compile(
    r"((?:bot)?\d{5,15}:[A-Za-z0-9_-]{20,64}|GOCSPX-[A-Za-z0-9_-]{10,}|1//[A-Za-z0-9_-]{20,}|Bearer\s+[A-Za-z0-9._\-]{6,}|ya29\.[A-Za-z0-9._\-]{6,}|(?:sk|ya29|act)[-_A-Za-z0-9]{6,})"
)


def sensitive_values(creds: dict[str, str]) -> tuple[str, ...]:
    """Trả về các giá trị bí mật (bỏ qua NON_SENSITIVE_KEYS, chuỗi ngắn < 4 và toàn dấu '*'), dài nhất trước."""
    vals: set[str] = set()
    for k, v in (creds or {}).items():
        if k in NON_SENSITIVE_KEYS or v is None:
            continue
        s = str(v)
        stripped = s.strip()
        if len(stripped) >= 4 and not all(ch == "*" for ch in stripped):
            vals.add(s)
    return tuple(sorted(vals, key=len, reverse=True))


def secrets_path() -> Path:
    return settings.DATA / "secrets.json"


def _ensure_mode(p: Path) -> None:
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def _read_all_namespaces() -> dict[str, dict[str, str]]:
    p = secrets_path()
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for ns in SECRET_NAMESPACES:
        vals = raw.get(ns)
        if isinstance(vals, dict):
            allowed = NAMESPACE_ALLOWED_KEYS[ns]
            cleaned = {k: str(v) for k, v in vals.items() if k in allowed and v}
            if cleaned:
                out[ns] = cleaned
    return out


def load_secrets() -> dict[str, dict[str, str]]:
    with _LOCK:
        all_ns = _read_all_namespaces()
    return {plat: vals for plat, vals in all_ns.items() if plat in CONNECTOR_PLATFORMS}


def _write_secrets(data: dict[str, dict[str, str]]) -> None:
    p = secrets_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=".secrets-", dir=p.parent)
    try:
        if hasattr(os, "fchmod"):
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        _ensure_mode(p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _validate_namespace(namespace: str, *, connector_only: bool = False) -> frozenset[str]:
    if connector_only:
        if namespace not in CONNECTOR_PLATFORMS:
            raise ValueError(f"Nền tảng phải thuộc {CONNECTOR_PLATFORMS}")
    elif namespace not in SECRET_NAMESPACES:
        raise ValueError(f"Namespace secret không hợp lệ: {namespace}")
    return NAMESPACE_ALLOWED_KEYS[namespace]


def _merge_namespace(patch: dict, allowed: frozenset[str], base: dict[str, str] | None = None) -> dict[str, str]:
    if not isinstance(patch, dict):
        raise ValueError("Dữ liệu secret phải là object JSON")
    bad = set(patch) - allowed
    if bad:
        raise ValueError(f"Trường secret không hợp lệ: {sorted(bad)}")
    cur = dict(base) if base is not None else {}
    for k, v in patch.items():
        if v is None:
            continue
        s = str(v).strip()
        if s:
            cur[k] = s
    return cur


def get_secret(platform: str) -> dict[str, str]:
    if platform not in CONNECTOR_PLATFORMS:
        raise ValueError(f"Nền tảng không dùng OAuth secret: {platform}")
    return dict(load_secrets().get(platform, {}))


def save_secret(platform: str, patch: dict) -> dict[str, dict]:
    allowed = _validate_namespace(platform, connector_only=True)
    with _LOCK:
        data = _read_all_namespaces()
        cur = _merge_namespace(patch, allowed, data.get(platform))
        if cur:
            data[platform] = cur
        else:
            data.pop(platform, None)
        _write_secrets(data)
        return connector_status()


def clear_secret(platform: str) -> bool:
    _validate_namespace(platform, connector_only=True)
    with _LOCK:
        data = _read_all_namespaces()
        existed = platform in data
        data.pop(platform, None)
        _write_secrets(data)
        return existed


def get_integration_secret(namespace: str) -> dict[str, str]:
    """Đọc nguyên bản secret của một namespace bất kỳ trong SECRET_NAMESPACES."""
    _validate_namespace(namespace)
    with _LOCK:
        return dict(_read_all_namespaces().get(namespace, {}))


def save_integration_secret(namespace: str, patch: dict) -> dict[str, str]:
    """Cập nhật từng phần secret của namespace mà vẫn giữ nguyên các namespace khác."""
    allowed = _validate_namespace(namespace)
    with _LOCK:
        data = _read_all_namespaces()
        cur = _merge_namespace(patch, allowed, data.get(namespace))
        if cur:
            data[namespace] = cur
        else:
            data.pop(namespace, None)
        _write_secrets(data)
        return dict(cur)


def replace_secret(namespace: str, values: dict[str, str]) -> dict:
    """Thay thế nguyên tử toàn bộ dict của một namespace mà không làm mất namespace khác."""
    allowed = _validate_namespace(namespace)
    new_ns = _merge_namespace(values, allowed, None)
    with _LOCK:
        data = _read_all_namespaces()
        if new_ns:
            data[namespace] = new_ns
        else:
            data.pop(namespace, None)
        _write_secrets(data)
        return dict(new_ns)


def clear_integration_secret(namespace: str) -> bool:
    """Xoá toàn bộ một namespace secret mà vẫn giữ nguyên các namespace khác."""
    _validate_namespace(namespace)
    with _LOCK:
        data = _read_all_namespaces()
        existed = namespace in data
        data.pop(namespace, None)
        _write_secrets(data)
        return existed


def connector_status() -> dict[str, dict]:
    data = load_secrets()
    out: dict[str, dict] = {}
    for plat in CONNECTOR_PLATFORMS:
        c = data.get(plat, {})
        has_access = bool(c.get("access_token"))
        has_refresh = bool(c.get("refresh_token") and c.get("client_id"))
        out[plat] = {
            "configured": has_access or has_refresh,
            "has_access_token": has_access,
            "has_refresh_token": has_refresh,
            "has_client_id": bool(c.get("client_id")),
            "account_name": c.get("account_name", ""),
        }
    return out


def redact(text: str, extra: Iterable[str] = ()) -> str:
    s = str(text or "")
    if not s:
        return ""
    vals: set[str] = set()
    with _LOCK:
        all_ns = _read_all_namespaces()
    for c in all_ns.values():
        vals.update(sensitive_values(c))
    for item in extra:
        if isinstance(item, str):
            stripped = item.strip()
            if len(stripped) >= 4 and not all(ch == "*" for ch in stripped):
                vals.add(item)
    pats = [re.escape(v) for v in sorted(vals, key=len, reverse=True)]
    pats.append(_TOKEN_PAT.pattern)
    return re.compile("|".join(pats)).sub("***", s)

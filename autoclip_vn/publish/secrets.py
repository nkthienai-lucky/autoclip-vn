"""Lưu trữ thông tin xác thực kênh đăng riêng tại `data/secrets.json` (mode 0600, không bao giờ lộ ra ngoài)."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from .. import settings
from .models import CONNECTOR_PLATFORMS

ALLOWED_SECRET_KEYS = frozenset({
    "client_id",
    "client_secret",
    "refresh_token",
    "access_token",
    "open_id",
    "account_name",
})
_TOKEN_PAT = re.compile(r"(Bearer\s+[A-Za-z0-9._\-]{6,}|(?:sk|ya29|act)[-_A-Za-z0-9]{6,})")


def secrets_path() -> Path:
    return settings.DATA / "secrets.json"


def _ensure_mode(p: Path) -> None:
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def load_secrets() -> dict[str, dict[str, str]]:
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
    for plat, vals in raw.items():
        if plat in CONNECTOR_PLATFORMS and isinstance(vals, dict):
            out[plat] = {k: str(v) for k, v in vals.items() if k in ALLOWED_SECRET_KEYS and v}
    return out


def _write_secrets(data: dict[str, dict[str, str]]) -> None:
    p = secrets_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=".secrets-", dir=p.parent)
    try:
        os.fchmod(fd, 0o600)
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


def get_secret(platform: str) -> dict[str, str]:
    if platform not in CONNECTOR_PLATFORMS:
        raise ValueError(f"Nền tảng không dùng OAuth secret: {platform}")
    return dict(load_secrets().get(platform, {}))


def save_secret(platform: str, patch: dict) -> dict[str, dict]:
    if platform not in CONNECTOR_PLATFORMS:
        raise ValueError(f"Nền tảng phải thuộc {CONNECTOR_PLATFORMS}")
    if not isinstance(patch, dict):
        raise ValueError("Dữ liệu secret phải là object JSON")
    bad = set(patch) - ALLOWED_SECRET_KEYS
    if bad:
        raise ValueError(f"Trường secret không hợp lệ: {sorted(bad)}")
    data = load_secrets()
    cur = dict(data.get(platform, {}))
    for k, v in patch.items():
        if v is None:
            continue
        s = str(v).strip()
        if s:
            cur[k] = s
    if cur:
        data[platform] = cur
    else:
        data.pop(platform, None)
    _write_secrets(data)
    return connector_status()


def clear_secret(platform: str) -> bool:
    if platform not in CONNECTOR_PLATFORMS:
        raise ValueError(f"Nền tảng phải thuộc {CONNECTOR_PLATFORMS}")
    data = load_secrets()
    existed = platform in data
    data.pop(platform, None)
    _write_secrets(data)
    return existed


def connector_status() -> dict[str, dict]:
    data = load_secrets()
    out: dict[str, dict] = {}
    for plat in CONNECTOR_PLATFORMS:
        c = data.get(plat, {})
        has_access = bool(c.get("access_token"))
        has_refresh = bool(c.get("refresh_token") and c.get("client_id") and c.get("client_secret"))
        out[plat] = {
            "configured": has_access or has_refresh,
            "has_access_token": has_access,
            "has_refresh_token": has_refresh,
            "has_client_id": bool(c.get("client_id")),
            "account_name": c.get("account_name", ""),
        }
    return out


def redact(text: str, extra: tuple[str, ...] = ()) -> str:
    s = str(text or "")
    vals = list(extra)
    for c in load_secrets().values():
        for k, v in c.items():
            if k != "account_name" and len(v) >= 4:
                vals.append(v)
    for v in vals:
        if v:
            s = s.replace(v, "***")
    return _TOKEN_PAT.sub("***", s)

"""Che secret tập trung (redact_all) và ký/xác thực HMAC-SHA256 kèm chống replay 600s."""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable

from .. import settings

REPLAY_TTL_SECONDS = 600.0
MAX_TIMESTAMP_DRIFT_SECONDS = 300.0
_MAX_REPLAY_CACHE = 8192

_TS_RE = re.compile(r"^\d{1,12}$")
_SIG_RE = re.compile(r"^sha256=[0-9a-f]{64}$")
_TOKEN_PAT = re.compile(
    r"((?:bot)?\d{5,15}:[A-Za-z0-9_-]{20,64}|GOCSPX-[A-Za-z0-9_-]{10,}|1//[A-Za-z0-9_-]{20,}|Bearer\s+[A-Za-z0-9._\-]{6,}|ya29\.[A-Za-z0-9._\-]{6,}|(?:sk|ya29|act)[-_A-Za-z0-9]{6,})"
)

_replay_lock = threading.Lock()
_replay_cache: OrderedDict[tuple[str, str], float] = OrderedDict()


def _is_valid_secret_candidate(val: object) -> str | None:
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    if len(stripped) < 4 or all(ch == "*" for ch in stripped):
        return None
    return val if len(val) >= 4 else None


def _collect_secrets(extra: Iterable[str] = ()) -> list[str]:
    from ..analysis import remote_gpu
    from ..publish import secrets as pub_secrets

    found: set[str] = set()

    def _add(val: object) -> None:
        cand = _is_valid_secret_candidate(val)
        if cand is not None:
            found.add(cand)

    for ns in pub_secrets.SECRET_NAMESPACES:
        try:
            sec_map = pub_secrets.get_integration_secret(ns)
        except Exception:
            sec_map = {}
        for val in pub_secrets.sensitive_values(sec_map):
            _add(val)

    try:
        cfg = settings.load()
    except Exception:
        cfg = {}
    if isinstance(cfg, dict):
        _add(cfg.get("access_token"))
        _add((cfg.get("webhook") or {}).get("inbound_secret"))
        for sect in ("llm", "stt", "tts"):
            _add((cfg.get(sect) or {}).get("api_key"))

    try:
        rg_state = remote_gpu.load_state()
    except Exception:
        rg_state = {}
    if isinstance(rg_state, dict):
        for prof in rg_state.get("profiles") or []:
            if isinstance(prof, dict):
                for key in ("token", "kaggle_key", "modal_token_secret"):
                    _add(prof.get(key))

    for item in extra:
        _add(item)

    # Thay chuỗi dài trước để tránh lộ phần đuôi khi một secret là tiền tố của secret khác.
    return sorted(found, key=len, reverse=True)


def redact_all(text: str, extra: Iterable[str] = ()) -> str:
    """Che toàn bộ secret (secrets.json, settings, remote_gpu.json, extra) trong chuỗi."""
    s = str(text or "")
    if not s:
        return ""
    pats = [re.escape(secret) for secret in _collect_secrets(extra) if secret]
    pats.append(_TOKEN_PAT.pattern)
    return re.compile("|".join(pats)).sub("***", s)


def truncate_redacted(text: str, extra: Iterable[str] = (), limit: int = 500) -> str:
    """Che secret trước rồi mới cắt độ dài tối đa (tránh hở nửa đầu secret ở biên)."""
    redacted = redact_all(text, extra=extra)
    if limit <= 0:
        return ""
    return redacted[:limit]


def sign_payload(secret: str, ts: int, body: bytes) -> str:
    """Tính chữ ký `sha256=<hex>` trên `<ts>.<raw_body>`."""
    msg = f"{int(ts)}.".encode("ascii") + bytes(body)
    digest = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def clear_replay_cache() -> None:
    """Xoá bộ nhớ đệm chống replay (dùng trong test)."""
    with _replay_lock:
        _replay_cache.clear()


def verify_inbound_hmac(
    secret: str,
    ts_hdr: str | None,
    sig_hdr: str | None,
    body: bytes,
    *,
    now: float | None = None,
) -> tuple[bool, str]:
    """Xác thực chữ ký inbound HMAC-SHA256 (±300s drift) và chặn replay cùng (ts, sig) trong 600s."""
    if not secret:
        return False, "Chưa cấu hình webhook.inbound_secret"

    ts_s = (ts_hdr or "").strip()
    sig_s = (sig_hdr or "").strip()
    if not _TS_RE.fullmatch(ts_s):
        return False, "Header X-AutoClip-Timestamp không hợp lệ"
    if not _SIG_RE.fullmatch(sig_s):
        return False, "Header X-AutoClip-Signature không hợp lệ"

    cur = time.time() if now is None else float(now)
    ts_val = int(ts_s)
    if abs(cur - ts_val) > MAX_TIMESTAMP_DRIFT_SECONDS:
        return False, "Timestamp ngoài cửa sổ cho phép ±300s"

    msg = ts_s.encode("ascii") + b"." + bytes(body)
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig_s, expected):
        return False, "Chữ ký HMAC không hợp lệ"

    cache_key = (ts_s, sig_s)
    with _replay_lock:
        if cache_key in _replay_cache:
            if _replay_cache[cache_key] > cur:
                return False, "Phát hiện replay chữ ký trong cửa sổ 600s"
            del _replay_cache[cache_key]

        if len(_replay_cache) >= _MAX_REPLAY_CACHE:
            expired = [k for k, exp in _replay_cache.items() if exp <= cur]
            for k in expired:
                del _replay_cache[k]
            while len(_replay_cache) >= _MAX_REPLAY_CACHE:
                _replay_cache.popitem(last=False)

        _replay_cache[cache_key] = cur + REPLAY_TTL_SECONDS

    return True, ""

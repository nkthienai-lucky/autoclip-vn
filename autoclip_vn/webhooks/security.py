"""Che secret tập trung (redact_all) và ký/xác thực HMAC-SHA256 kèm chống replay 600s."""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
import os
from pathlib import Path

from .. import settings

REPLAY_TTL_SECONDS = 600.0
MAX_TIMESTAMP_DRIFT_SECONDS = 300.0
_MAX_REPLAY_CACHE = 8192

_TS_RE = re.compile(r"^\d{1,12}$")
_SIG_RE = re.compile(r"^sha256=[0-9a-f]{64}$")
_TOKEN_PAT = re.compile(
    r"((?:bot)?\d{5,15}:[A-Za-z0-9_-]{20,64}"
    r"|GOCSPX-[A-Za-z0-9_-]{10,}"
    r"|1//[A-Za-z0-9_-]{20,}"
    r"|Bearer\s+[A-Za-z0-9._\-]{6,}"
    r"|ya29\.[A-Za-z0-9._\-]{6,}"
    r"|gsk_[A-Za-z0-9_\-]{12,}"
    r"|AIza[0-9A-Za-z_\-]{20,}"
    r"|ak-[A-Za-z0-9_\-]{12,}"
    r"|(?:sk|ya29|act)[-_A-Za-z0-9]{6,})"
)

_replay_lock = threading.Lock()
_replay_cache: OrderedDict[tuple[str, str], float] = OrderedDict()
_secret_cache_lock = threading.Lock()
_secret_cache_key: tuple[object, ...] | None = None
_secret_cache_values: tuple[str, ...] = ()
_secret_cache_re: re.Pattern[str] = _TOKEN_PAT


def _is_valid_secret_candidate(val: object) -> str | None:
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    if len(stripped) < 4 or all(ch == "*" for ch in stripped):
        return None
    return val if len(val) >= 4 else None


def _file_stamp(path: Path) -> tuple[str, int, int] | tuple[str, None]:
    try:
        st = path.stat()
        return (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(path), None)


def _secret_cache_fingerprint() -> tuple[object, ...]:
    from ..analysis import remote_gpu
    from ..publish import secrets as pub_secrets

    return (
        _file_stamp(settings.SETTINGS_FILE),
        _file_stamp(settings.SETTINGS_FILE.with_suffix(".bak")),
        _file_stamp(pub_secrets.secrets_path()),
        _file_stamp(settings.DATA / "integrations.json"),
        _file_stamp(remote_gpu.remote_gpu_path()),
        os.getenv("LLM_API_KEY", ""),
        os.getenv("LLM_BASE_URL", ""),
        os.getenv("AUTOCLIP_TOKEN", ""),
        os.getenv("AUTOCLIP_INBOUND_SECRET", ""),
    )


def _collect_base_secrets() -> tuple[str, ...]:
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

    # Thay chuỗi dài trước để tránh lộ phần đuôi khi một secret là tiền tố của secret khác.
    return tuple(sorted(found, key=len, reverse=True))


def _get_cached_secrets_and_regex() -> tuple[tuple[str, ...], re.Pattern[str]]:
    global _secret_cache_key, _secret_cache_values, _secret_cache_re
    fp = _secret_cache_fingerprint()
    with _secret_cache_lock:
        if _secret_cache_key == fp:
            return _secret_cache_values, _secret_cache_re
    # Thu thập ngoài lock để tránh giữ _secret_cache_lock khi I/O hoặc load settings.
    secrets_tuple = _collect_base_secrets()
    pats = [re.escape(secret) for secret in secrets_tuple if secret]
    pats.append(_TOKEN_PAT.pattern)
    compiled = re.compile("|".join(pats))
    with _secret_cache_lock:
        _secret_cache_key = fp
        _secret_cache_values = secrets_tuple
        _secret_cache_re = compiled
        return _secret_cache_values, _secret_cache_re


def _collect_secrets(extra: Iterable[str] = ()) -> list[str]:
    base_secrets, _ = _get_cached_secrets_and_regex()
    if not extra:
        return list(base_secrets)
    found = set(base_secrets)
    for item in extra:
        cand = _is_valid_secret_candidate(item)
        if cand is not None:
            found.add(cand)
    return sorted(found, key=len, reverse=True)


def redact_all(text: str, extra: Iterable[str] = ()) -> str:
    """Che toàn bộ secret (secrets.json, settings, remote_gpu.json, extra) trong chuỗi."""
    s = str(text or "")
    if not s:
        return ""
    base_secrets, base_re = _get_cached_secrets_and_regex()
    extra_valid: list[str] = []
    for item in extra:
        cand = _is_valid_secret_candidate(item)
        if cand is not None:
            extra_valid.append(cand)
    if not extra_valid:
        return base_re.sub("***", s)
    merged = sorted(set(base_secrets).union(extra_valid), key=len, reverse=True)
    pats = [re.escape(secret) for secret in merged if secret]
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

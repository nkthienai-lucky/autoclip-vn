"""Quản lý profile GPU từ xa (Kaggle / Modal / Colab / Server) và client gửi tác vụ AI nặng."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
from rich.console import Console

from .. import settings
from ..cachefs import atomic_replace, locked
from ..models import Word

console = Console()

ALLOWED_PROVIDERS = ("kaggle", "modal", "colab", "server")
_LOCK = threading.RLock()
_UNSET = object()
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

KAGGLE_ACCELERATORS: dict[str, dict[str, Any]] = {
    "gpu_t4x2": {
        "id": "gpu_t4x2",
        "label": "GPU Tesla T4 ×2 (2×16 GB · ~30h/tuần)",
        "quota_pool": "gpu",
        "weekly_limit_hours": 30,
        "enable_gpu": True,
        "enable_tpu": False,
        "machine_shape": "NvidiaTeslaT4",
        "note": "Hai GPU T4 (2×16 GB VRAM); tính quota 1:1 theo thời gian chạy (~30 giờ/tuần).",
    },
    "tpu_vm": {
        "id": "tpu_vm",
        "label": "TPU VM v5e-8 (Quota riêng ~20h/tuần)",
        "quota_pool": "tpu",
        "weekly_limit_hours": 20,
        "enable_gpu": False,
        "enable_tpu": True,
        "machine_shape": "TpuV5E8",
        "note": "Không tốn quota GPU; chạy ONNX đa luồng trên vCPU của TPU VM (~20 giờ/tuần).",
    },
}

_ACCEL_ALIASES = {
    "gpu_t4": "gpu_t4x2",
    "gpu_p100": "gpu_t4x2",
}

MODAL_ACCELERATORS: dict[str, dict[str, Any]] = {
    "modal_t4": {
        "id": "modal_t4",
        "label": "Modal T4 (16 GB · ~$0.54/h)",
        "modal_gpu": "T4",
        "hourly_usd": 0.54,
        "quota_pool": "modal",
        "monthly_credit_usd": 30.0,
        "note": "Rẻ nhất (~55h trong $30 free/tháng); tự scale về $0 khi rảnh, đủ nhanh cho MDX-NET + Whisper medium.",
    },
    "modal_l4": {
        "id": "modal_l4",
        "label": "Modal L4 (24 GB · ~$0.74/h)",
        "modal_gpu": "L4",
        "hourly_usd": 0.74,
        "quota_pool": "modal",
        "monthly_credit_usd": 30.0,
        "note": "Cân bằng giá & tốc độ (~40h trong $30 free/tháng); nhanh hơn T4 ~2× cho ONNX & Whisper.",
    },
    "modal_a10g": {
        "id": "modal_a10g",
        "label": "Modal A10G (24 GB · ~$0.99/h)",
        "modal_gpu": "A10G",
        "hourly_usd": 0.99,
        "quota_pool": "modal",
        "monthly_credit_usd": 30.0,
        "note": "Tốc độ cao (~30h trong $30 free/tháng); phù hợp Whisper large-v3 hoặc tách nhiều bài.",
    },
    "modal_l40s": {
        "id": "modal_l40s",
        "label": "Modal L40S (48 GB · ~$1.99/h)",
        "modal_gpu": "L40S",
        "hourly_usd": 1.99,
        "quota_pool": "modal",
        "monthly_credit_usd": 30.0,
        "note": "Hiệu năng cực cao (~15h trong $30 free/tháng); scale-to-zero tự động khi rảnh.",
    },
}

_MODAL_ACCEL_ALIASES = {
    "t4": "modal_t4",
    "l4": "modal_l4",
    "a10g": "modal_a10g",
    "a10": "modal_a10g",
    "l40s": "modal_l40s",
}


def _current_week() -> str:
    # Kaggle reset quota hàng tuần vào 00:00 Thứ Bảy UTC -> dịch +2 ngày theo chuẩn tuần ISO
    return (datetime.now(timezone.utc) + timedelta(days=2)).strftime("%G-W%V")


def _current_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _clean_modal_app_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", (name or "").strip()).strip("-").lower()
    return (cleaned or "autoclip-vn-gpu-worker")[:63].strip("-") or "autoclip-vn-gpu-worker"


def parse_modal_credentials(token_id: str | None, token_secret: str | None) -> tuple[str, str]:
    """Tách (token_id, token_secret); hỗ trợ dán thẳng JSON hoặc đoạn ~/.modal.toml."""
    tid = (token_id or "").strip()
    tsec = (token_secret or "").strip()
    for raw in (tid, tsec):
        if not raw:
            continue
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
            except Exception as exc:
                raise ValueError(f"Nội dung JSON Modal không hợp lệ: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError("JSON Modal phải là đối tượng khóa/giá trị.")
            if obj.get("token_id"):
                tid = str(obj["token_id"]).strip()
            if obj.get("token_secret"):
                tsec = str(obj["token_secret"]).strip()
            break
        if "token_id" in raw and "token_secret" in raw and "=" in raw:
            m_id = re.search(r'token_id\s*=\s*["\']([^"\']+)["\']', raw)
            m_sec = re.search(r'token_secret\s*=\s*["\']([^"\']+)["\']', raw)
            if m_id:
                tid = m_id.group(1).strip()
            if m_sec:
                tsec = m_sec.group(1).strip()
            break
    if tid.startswith("token_id") or tsec.startswith("token_secret"):
        raise ValueError("Cần dán giá trị ak-... / as-... (hoặc toàn bộ JSON / ~/.modal.toml).")
    return tid, tsec


def normalize_accelerator(acc: str | None, *, provider: str = "kaggle") -> str:
    prov = (provider or "kaggle").strip().lower()
    if prov == "modal":
        key = (acc or "modal_t4").strip().lower()
        key = _MODAL_ACCEL_ALIASES.get(key, key)
        if key not in MODAL_ACCELERATORS:
            raise ValueError(f"Modal GPU không hợp lệ: {key}. Chọn: {', '.join(MODAL_ACCELERATORS)}")
        return key
    key = (acc or "gpu_t4x2").strip().lower()
    key = _ACCEL_ALIASES.get(key, key)
    if key not in KAGGLE_ACCELERATORS:
        raise ValueError(f"Accelerator không hợp lệ: {key}. Chọn: {', '.join(KAGGLE_ACCELERATORS)}")
    return key


def normalize_idle_minutes(val: int | str | None, *, provider: str = "kaggle") -> int:
    prov = (provider or "kaggle").strip().lower()
    if prov == "modal":
        if val is None or val == "":
            return 5
        try:
            m = int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError("Thời gian scale-to-zero của Modal phải là số nguyên (phút).") from exc
        if m < 1 or m > 20:
            raise ValueError("Thời gian giữ ấm Modal (scaledown_window) phải từ 1 đến 20 phút.")
        return m
    if val is None or val == "":
        return 15
    try:
        m = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError("Thời gian tự ngắt phải là số nguyên (phút).") from exc
    if m == 0:
        return 0
    if m < 5 or m > 180:
        raise ValueError("Mốc tự ngắt phải là 0 (không tự ngắt) hoặc từ 5 đến 180 phút.")
    return m


def remote_gpu_path() -> Path:
    """Đường dẫn file cấu hình & token các profile GPU từ xa (mode 0600)."""
    return settings.DATA / "remote_gpu.json"


def _default_state() -> dict[str, Any]:
    return {"enabled": False, "active_id": "", "profiles": []}


def _load_raw() -> dict[str, Any]:
    p = remote_gpu_path()
    if not p.is_file():
        return _default_state()
    raw_txt = p.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_txt)
        if not isinstance(data, dict):
            raise ValueError("root JSON is not an object")
    except Exception as exc:
        bak = p.with_name(f"remote_gpu.corrupt.{int(time.time())}.json")
        try:
            shutil.copy2(p, bak)
        except OSError:
            pass
        console.print(f"[yellow]Cảnh báo: {p.name} bị hỏng ({exc}); đã sao lưu sang {bak.name}.[/]")
        return _default_state()
    profiles = data.get("profiles")
    return {
        "enabled": bool(data.get("enabled", False)),
        "active_id": str(data.get("active_id") or ""),
        "profiles": [dict(item) for item in profiles] if isinstance(profiles, list) else [],
    }


def _save_raw(data: dict[str, Any]) -> None:
    p = remote_gpu_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with locked(p):
        fd, tmp_name = tempfile.mkstemp(prefix=".remote_gpu.", suffix=".tmp", dir=str(p.parent))
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, p)
            try:
                os.chmod(p, 0o600)
            except OSError:
                pass
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def _url_origin(url: str) -> tuple[str, str, int | None]:
    parsed = urlparse((url or "").strip().rstrip("/"))
    return (parsed.scheme.lower(), (parsed.hostname or "").lower(), parsed.port)


def _normalize_url(url: str) -> str:
    raw = (url or "").strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError("URL Worker phải bắt đầu bằng http:// hoặc https:// và có tên miền hợp lệ.")
    if parsed.username or parsed.password:
        raise ValueError("URL Worker không được chứa thông tin đăng nhập (user:pass@).")
    if parsed.query or parsed.fragment:
        raise ValueError("URL Worker không được chứa query (?...) hoặc fragment (#...).")
    host = parsed.hostname.strip("[]")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_unspecified:
            raise ValueError("Không cho phép URL trỏ tới địa chỉ link-local/metadata nội bộ.")
    except ValueError as exc:
        if "link-local" in str(exc):
            raise
    return raw


def _ensure_week_bucket(prof: dict[str, Any]) -> None:
    wk = _current_week()
    if prof.get("usage_week") != wk:
        prof["usage_week"] = wk
        prof["gpu_seconds_week"] = 0.0
        prof["tpu_seconds_week"] = 0.0


def _ensure_month_bucket(prof: dict[str, Any]) -> bool:
    mo = _current_month()
    if prof.get("usage_month") != mo:
        prof["usage_month"] = mo
        prof["modal_active_seconds_month"] = 0.0
        prof["modal_cost_usd_month"] = 0.0
        return True
    return False


def _flush_usage_in_place(prof: dict[str, Any], *, stop_session: bool = False) -> bool:
    """Cộng dồn thời gian chạy phiên hiện tại vào quota tuần (tránh cộng giờ ảo cho Modal scale-to-zero)."""
    changed = _ensure_month_bucket(prof)
    wk = _current_week()
    if prof.get("usage_week") != wk:
        prof["usage_week"] = wk
        prof["gpu_seconds_week"] = 0.0
        prof["tpu_seconds_week"] = 0.0
        changed = True
    if str(prof.get("provider") or "").lower() == "modal":
        if stop_session and (prof.get("session_started_at") is not None or prof.get("session_last_sync") is not None):
            prof["session_started_at"] = None
            prof["session_last_sync"] = None
            prof["session_quota_pool"] = ""
            changed = True
        return changed
    now = int(time.time())
    last_sync = prof.get("session_last_sync")
    is_live = prof.get("launch_state") == "ready" and bool(prof.get("url"))
    idle_m = int(prof.get("idle_minutes") if prof.get("idle_minutes") is not None else 15)
    eff_now = now
    expired = False
    if is_live and idle_m > 0 and prof.get("last_checked"):
        cap_end = int(prof["last_checked"]) + idle_m * 60
        if now > cap_end:
            eff_now = cap_end
            if now > cap_end + 120:
                expired = True
    if is_live and last_sync:
        delta = max(0, eff_now - int(last_sync))
        if delta > 0:
            acc_id = normalize_accelerator(str(prof.get("accelerator") or "gpu_t4x2"))
            acc = KAGGLE_ACCELERATORS[acc_id]
            pool = str(prof.get("session_quota_pool") or acc["quota_pool"])
            field = "tpu_seconds_week" if pool == "tpu" else "gpu_seconds_week"
            prof[field] = float(prof.get(field) or 0.0) + float(delta)
            prof["session_last_sync"] = eff_now
            changed = True
    if stop_session or expired:
        if expired and prof.get("launch_state") == "ready":
            prof["launch_state"] = "stopped"
            prof["launch_message"] = f"Hết mốc rảnh {idle_m}p (Worker tự ngắt hoặc mất kết nối)."
            prof["last_ok"] = False
            prof["last_error"] = ""
            prof["last_idle_remaining_s"] = None
            changed = True
        if prof.get("session_started_at") is not None or prof.get("session_last_sync") is not None:
            prof["session_started_at"] = None
            prof["session_last_sync"] = None
            prof["session_quota_pool"] = ""
            changed = True
    return changed


def _redact_profile(prof: dict[str, Any]) -> dict[str, Any]:
    _ensure_week_bucket(prof)
    _ensure_month_bucket(prof)
    prov = str(prof.get("provider") or "kaggle").lower()
    if prov == "modal":
        raw_acc = str(prof.get("accelerator") or "modal_t4").lower()
        acc_id = _MODAL_ACCEL_ALIASES.get(raw_acc, raw_acc)
        if acc_id not in MODAL_ACCELERATORS:
            acc_id = "modal_t4"
        acc = MODAL_ACCELERATORS[acc_id]
        default_idle = 5
    elif prov == "kaggle":
        raw_acc = str(prof.get("accelerator") or "gpu_t4x2").lower()
        acc_id = _ACCEL_ALIASES.get(raw_acc, raw_acc)
        if acc_id not in KAGGLE_ACCELERATORS:
            acc_id = "gpu_t4x2"
        acc = KAGGLE_ACCELERATORS[acc_id]
        default_idle = 15
    else:
        acc_id = ""
        acc = {"label": "", "quota_pool": "", "weekly_limit_hours": 0}
        default_idle = 15
    now = int(time.time())
    started = prof.get("session_started_at")
    is_live = prof.get("launch_state") == "ready" and bool(started)
    elapsed_s = max(0, now - int(started)) if (is_live and prov != "modal") else int(prof.get("last_uptime_s") or 0)
    gpu_s = float(prof.get("gpu_seconds_week") or 0.0)
    tpu_s = float(prof.get("tpu_seconds_week") or 0.0)
    modal_active_s = float(prof.get("modal_active_seconds_month") or 0.0)
    tid = str(prof.get("modal_token_id") or "")
    return {
        "id": str(prof.get("id") or ""),
        "name": str(prof.get("name") or ""),
        "provider": prov,
        "url": str(prof.get("url") or ""),
        "note": str(prof.get("note") or ""),
        "has_token": bool(prof.get("token")),
        "kaggle_username": str(prof.get("kaggle_username") or ""),
        "has_kaggle_key": bool(prof.get("kaggle_key")),
        "kernel_slug": str(prof.get("kernel_slug") or "autoclip-vn-gpu-worker"),
        "modal_app_name": str(prof.get("modal_app_name") or "autoclip-vn-gpu-worker"),
        "has_modal_token": bool(tid and prof.get("modal_token_secret")),
        "modal_token_id_hint": f"{tid[:6]}…" if len(tid) >= 8 else "",
        "accelerator": acc_id,
        "accelerator_label": acc["label"],
        "quota_pool": acc["quota_pool"],
        "weekly_limit_hours": int(acc.get("weekly_limit_hours") or 0),
        "monthly_credit_usd": float(acc.get("monthly_credit_usd") or 0.0),
        "modal_hourly_usd": float(acc.get("hourly_usd") or 0.0),
        "idle_minutes": int(prof.get("idle_minutes") if prof.get("idle_minutes") is not None else default_idle),
        "launch_state": str(prof.get("launch_state") or ""),
        "launch_message": str(prof.get("launch_message") or ""),
        "last_ok": prof.get("last_ok"),
        "last_gpu": str(prof.get("last_gpu") or ""),
        "last_checked": prof.get("last_checked"),
        "last_error": str(prof.get("last_error") or ""),
        "usage_week": str(prof.get("usage_week") or _current_week()),
        "gpu_hours_week": round(gpu_s / 3600.0, 2),
        "tpu_hours_week": round(tpu_s / 3600.0, 2),
        "usage_month": str(prof.get("usage_month") or _current_month()),
        "modal_hours_month": round(modal_active_s / 3600.0, 3),
        "modal_cost_usd_month": round(float(prof.get("modal_cost_usd_month") or 0.0), 3),
        "session_started_at": started,
        "session_elapsed_s": elapsed_s,
        "last_uptime_s": prof.get("last_uptime_s"),
        "last_idle_remaining_s": prof.get("last_idle_remaining_s"),
        "last_requests_handled": int(prof.get("last_requests_handled") or 0),
    }


def _clean_slug(slug: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", (slug or "").strip()).strip("-").lower()
    return cleaned or "autoclip-vn-gpu-worker"


def parse_kaggle_json(username: str, api_key: str | None) -> tuple[str, str]:
    """Tách (username, key/KGAT_token); hỗ trợ dán trực tiếp nội dung file kaggle.json."""
    u = (username or "").strip()
    k = (api_key or "").strip()
    if k.startswith("{"):
        try:
            obj = json.loads(k)
        except Exception as exc:
            raise ValueError(f"Nội dung JSON Kaggle không hợp lệ: {exc}") from exc
        if not isinstance(obj, dict) or not obj.get("key"):
            raise ValueError("JSON Kaggle thiếu trường 'key'.")
        k = str(obj["key"]).strip()
        if obj.get("username") and not u:
            u = str(obj["username"]).strip()
    return u, k


def get_profile(profile_id: str) -> dict[str, Any] | None:
    """Lấy bản ghi profile nội bộ (gồm cả token & kaggle_key)."""
    with _LOCK:
        pid = (profile_id or "").strip()
        for prof in _load_raw().get("profiles", []):
            if str(prof.get("id")) == pid:
                return dict(prof)
    return None


def update_profile_runtime(
    profile_id: str,
    *,
    enable_and_activate: bool = False,
    flush_before_stop: bool = False,
    **fields: Any,
) -> dict[str, Any]:
    """Cập nhật an toàn các trường runtime; hỗ trợ gán explicit None để xoá trường cũ."""
    with _LOCK:
        data = _load_raw()
        prof = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if prof is None:
            raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")
        if flush_before_stop:
            _flush_usage_in_place(prof, stop_session=True)
        for key, val in fields.items():
            if val is not _UNSET:
                prof[key] = val
        if enable_and_activate:
            data["active_id"] = str(prof["id"])
            data["enabled"] = True
        _save_raw(data)
        return {
            "enabled": bool(data["enabled"]),
            "active_id": str(data["active_id"]),
            "profiles": [_redact_profile(p) for p in data["profiles"]],
        }


def load_state() -> dict[str, Any]:
    """Đọc toàn bộ trạng thái nội bộ (gồm cả token)."""
    with _LOCK:
        return _load_raw()


def public_state() -> dict[str, Any]:
    """Trạng thái an toàn để trả ra UI/API (đã ẩn token & kaggle_key) kèm danh mục accelerator."""
    with _LOCK:
        raw = _load_raw()
        changed = False
        for prof in raw["profiles"]:
            if _flush_usage_in_place(prof, stop_session=False):
                changed = True
        if changed:
            _save_raw(raw)
        return {
            "enabled": bool(raw["enabled"]),
            "active_id": str(raw["active_id"]),
            "profiles": [_redact_profile(p) for p in raw["profiles"]],
        }


def _note_remote_success(profile_id: str, elapsed_s: float = 0.0) -> None:
    """Cập nhật số request, mốc sống gần nhất & chi phí Modal / bộ đếm rảnh Kaggle sau khi Worker xử lý xong."""
    if not profile_id:
        return
    with _LOCK:
        data = _load_raw()
        target = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if target is None:
            return
        now = int(time.time())
        if str(target.get("provider") or "").lower() == "modal":
            _ensure_month_bucket(target)
            prev_checked = target.get("last_checked")
            warm_gap_s = 0.0
            if prev_checked:
                gap = max(0, now - int(prev_checked))
                idle_m_m = int(target.get("idle_minutes") if target.get("idle_minutes") is not None else 5)
                if gap <= idle_m_m * 60:
                    warm_gap_s = float(gap)
            billed_s = max(1.0, float(elapsed_s), warm_gap_s)
            acc_id = normalize_accelerator(str(target.get("accelerator") or "modal_t4"), provider="modal")
            hourly = float(MODAL_ACCELERATORS[acc_id]["hourly_usd"])
            target["modal_active_seconds_month"] = float(target.get("modal_active_seconds_month") or 0.0) + billed_s
            target["modal_cost_usd_month"] = float(target.get("modal_cost_usd_month") or 0.0) + (billed_s / 3600.0) * hourly
            target["last_checked"] = now
            target["last_ok"] = True
            target["last_error"] = ""
            target["last_requests_handled"] = int(target.get("last_requests_handled") or 0) + 1
            _save_raw(data)
            return
        _flush_usage_in_place(target, stop_session=False)
        target["last_checked"] = now
        target["last_ok"] = True
        target["last_error"] = ""
        target["last_requests_handled"] = int(target.get("last_requests_handled") or 0) + 1
        idle_m = int(target.get("idle_minutes") if target.get("idle_minutes") is not None else 15)
        target["last_idle_remaining_s"] = idle_m * 60 if idle_m > 0 else None
        _save_raw(data)


def _mark_remote_error(profile_id: str, err: str) -> None:
    """Đánh dấu lỗi kết nối để ngắt mạch (tránh thử lại liên tục vào Worker đã tắt)."""
    if not profile_id:
        return
    with _LOCK:
        data = _load_raw()
        target = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if target is None:
            return
        _flush_usage_in_place(target, stop_session=True)
        target["last_ok"] = False
        target["last_checked"] = int(time.time())
        target["last_error"] = err[:240]
        target["last_idle_remaining_s"] = None
        if target.get("launch_state") == "ready":
            target["launch_state"] = "error"
            target["launch_message"] = err[:240]
        _save_raw(data)


def reset_weekly_usage(profile_id: str) -> dict[str, Any]:
    """Đặt lại bộ đếm giờ / chi phí sử dụng ước tính về 0."""
    with _LOCK:
        data = _load_raw()
        prof = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if prof is None:
            raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")
        prof["usage_week"] = _current_week()
        prof["gpu_seconds_week"] = 0.0
        prof["tpu_seconds_week"] = 0.0
        prof["usage_month"] = _current_month()
        prof["modal_active_seconds_month"] = 0.0
        prof["modal_cost_usd_month"] = 0.0
        if prof.get("session_last_sync") is not None:
            prof["session_last_sync"] = int(time.time())
        _save_raw(data)
        return {
            "enabled": bool(data["enabled"]),
            "active_id": str(data["active_id"]),
            "profiles": [_redact_profile(p) for p in data["profiles"]],
        }


def set_config(*, enabled: bool | None = None, active_id: str | None = None) -> dict[str, Any]:
    """Bật/tắt chế độ Remote GPU hoặc chuyển đổi profile (đổi acc Kaggle/Colab/Server)."""
    with _LOCK:
        data = _load_raw()
        if active_id is not None:
            aid = str(active_id).strip()
            if aid and not any(str(p.get("id")) == aid for p in data["profiles"]):
                raise ValueError(f"Không tìm thấy profile GPU: {aid}")
            data["active_id"] = aid
        if enabled is not None:
            data["enabled"] = bool(enabled)
        _save_raw(data)
        return {
            "enabled": bool(data["enabled"]),
            "active_id": str(data["active_id"]),
            "profiles": [_redact_profile(p) for p in data["profiles"]],
        }


def upsert_profile(
    *,
    name: str,
    url: str = "",
    provider: str = "kaggle",
    token: str | None = None,
    note: str = "",
    profile_id: str | None = None,
    activate: bool = True,
    kaggle_username: str = "",
    kaggle_key: str | None = None,
    kernel_slug: str = "autoclip-vn-gpu-worker",
    modal_token_id: str | None = None,
    modal_token_secret: str | None = None,
    modal_app_name: str = "autoclip-vn-gpu-worker",
    accelerator: str = "gpu_t4x2",
    idle_minutes: int | str | None = 15,
) -> dict[str, Any]:
    """Thêm mới hoặc cập nhật một profile GPU (giữ token/API key & URL sống cũ nếu để trống khi sửa)."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Tên tài khoản / profile không được để trống.")
    clean_provider = (provider or "kaggle").strip().lower()
    if clean_provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"Provider phải là một trong: {', '.join(ALLOWED_PROVIDERS)}")
    clean_note = (note or "").strip()
    clean_kuser, clean_kkey = parse_kaggle_json(kaggle_username, kaggle_key)
    clean_slug = _clean_slug(kernel_slug)
    clean_mtid, clean_mtsec = parse_modal_credentials(modal_token_id, modal_token_secret)
    clean_mapp = _clean_modal_app_name(modal_app_name)
    clean_acc = normalize_accelerator(accelerator, provider=clean_provider)
    clean_idle = normalize_idle_minutes(idle_minutes, provider=clean_provider)
    clean_url = _normalize_url(url) if (url or "").strip() else ""
    pid = (profile_id or "").strip()
    if pid and not _SAFE_ID_RE.fullmatch(pid):
        raise ValueError("ID profile chỉ được chứa chữ cái, số, '-' hoặc '_'.")

    with _LOCK:
        data = _load_raw()
        profiles: list[dict[str, Any]] = data["profiles"]
        existing = next((p for p in profiles if str(p.get("id")) == pid), None) if pid else None

        has_kkey = bool(clean_kkey) or (existing is not None and bool(existing.get("kaggle_key")))
        has_kuser = bool(clean_kuser) or (existing is not None and bool(existing.get("kaggle_username")))
        has_mtid = bool(clean_mtid) or (existing is not None and bool(existing.get("modal_token_id")))
        has_mtsec = bool(clean_mtsec) or (existing is not None and bool(existing.get("modal_token_secret")))
        if (
            not clean_url
            and not (clean_provider == "kaggle" and has_kuser and has_kkey)
            and not (clean_provider == "modal" and has_mtid and has_mtsec)
        ):
            if clean_provider == "modal":
                raise ValueError("Cần nhập Link Worker HTTPS hoặc đầy đủ Modal Token ID + Token Secret.")
            raise ValueError("Cần nhập Link Worker HTTPS hoặc đầy đủ Kaggle Username + API Key/Token.")

        if existing is not None:
            existing["name"] = clean_name
            existing["provider"] = clean_provider
            if clean_url:
                existing["url"] = clean_url
            elif clean_provider in ("kaggle", "modal") and existing.get("launch_state") != "ready":
                existing["url"] = ""
            existing["note"] = clean_note
            existing["kernel_slug"] = clean_slug
            existing["modal_app_name"] = clean_mapp
            existing["accelerator"] = clean_acc
            existing["idle_minutes"] = clean_idle
            if clean_kuser:
                existing["kaggle_username"] = clean_kuser
            if clean_kkey:
                existing["kaggle_key"] = clean_kkey
            if clean_mtid:
                existing["modal_token_id"] = clean_mtid
            if clean_mtsec:
                existing["modal_token_secret"] = clean_mtsec
            if token is not None and token.strip():
                existing["token"] = token.strip()
            target_id = str(existing["id"])
        else:
            target_id = pid or f"gpu-{uuid.uuid4().hex[:8]}"
            profiles.append(
                {
                    "id": target_id,
                    "name": clean_name,
                    "provider": clean_provider,
                    "url": clean_url,
                    "token": (token or "").strip(),
                    "note": clean_note,
                    "kaggle_username": clean_kuser,
                    "kaggle_key": clean_kkey,
                    "kernel_slug": clean_slug,
                    "modal_token_id": clean_mtid,
                    "modal_token_secret": clean_mtsec,
                    "modal_app_name": clean_mapp,
                    "accelerator": clean_acc,
                    "idle_minutes": clean_idle,
                    "usage_week": _current_week(),
                    "gpu_seconds_week": 0.0,
                    "tpu_seconds_week": 0.0,
                    "usage_month": _current_month(),
                    "modal_active_seconds_month": 0.0,
                    "modal_cost_usd_month": 0.0,
                    "session_started_at": None,
                    "session_quota_pool": "",
                    "session_last_sync": None,
                    "launch_state": "",
                    "launch_message": "",
                    "last_ok": None,
                    "last_gpu": "",
                    "last_checked": None,
                    "last_error": "",
                }
            )

        if activate or not data["active_id"]:
            data["active_id"] = target_id
        _save_raw(data)
        return {
            "enabled": bool(data["enabled"]),
            "active_id": str(data["active_id"]),
            "profiles": [_redact_profile(p) for p in data["profiles"]],
        }


def delete_profile(profile_id: str) -> dict[str, Any]:
    """Xóa một profile GPU theo ID; nếu là profile đang chọn thì chuyển sang profile kế tiếp."""
    with _LOCK:
        pid = (profile_id or "").strip()
        data = _load_raw()
        before = len(data["profiles"])
        data["profiles"] = [p for p in data["profiles"] if str(p.get("id")) != pid]
        if len(data["profiles"]) == before:
            raise ValueError(f"Không tìm thấy profile GPU: {pid}")
        if data["active_id"] == pid:
            data["active_id"] = str(data["profiles"][0]["id"]) if data["profiles"] else ""
            if not data["active_id"]:
                data["enabled"] = False
        _save_raw(data)
        return {
            "enabled": bool(data["enabled"]),
            "active_id": str(data["active_id"]),
            "profiles": [_redact_profile(p) for p in data["profiles"]],
        }


def stop_profile_worker(profile_id: str, timeout: float = 10.0) -> dict[str, Any]:
    """Gửi lệnh POST /shutdown tới Worker đang chạy, cộng dồn usage và cập nhật trạng thái đã dừng."""
    prof = get_profile(profile_id)
    if prof is None:
        raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")
    url = str(prof.get("url") or "").strip().rstrip("/")
    msg = "Đã dừng Worker."
    if url:
        try:
            with _http_client(timeout=timeout) as client:
                client.post(f"{url}/shutdown", headers=_headers(prof))
            msg = "Đã gửi lệnh tắt Worker từ xa."
        except Exception:
            msg = "Đã dừng Worker (kết nối từ xa đã đóng trước đó)."
    with _LOCK:
        data = _load_raw()
        target = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if target is not None:
            _flush_usage_in_place(target, stop_session=True)
            target["launch_state"] = "stopped"
            target["launch_message"] = msg
            target["last_ok"] = False
            target["last_error"] = ""
            target["last_idle_remaining_s"] = None
            _save_raw(data)
        return {
            "enabled": bool(data["enabled"]),
            "active_id": str(data["active_id"]),
            "profiles": [_redact_profile(p) for p in data["profiles"]],
        }


def active_profile() -> dict[str, Any] | None:
    """Trả về profile đang bật để offload AI, hoặc None nếu tắt / đang chạy pytest / Worker nội bộ."""
    from .. import gpu_worker

    if gpu_worker.REMOTE_DISABLED_CTX.get() or os.environ.get("AUTOCLIP_DISABLE_REMOTE_GPU") == "1":
        return None
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("AUTOCLIP_ALLOW_REMOTE_IN_TEST") != "1":
        return None
    with _LOCK:
        data = _load_raw()
        if not data.get("enabled"):
            return None
        aid = str(data.get("active_id") or "")
        for prof in data.get("profiles", []):
            if str(prof.get("id")) == aid and prof.get("url"):
                if str(prof.get("launch_state") or "") in ("stopped", "error"):
                    return None
                return dict(prof)
    return None


def _http_client(timeout: float = 120.0) -> httpx.Client:
    t = httpx.Timeout(connect=10.0, write=60.0, read=timeout, pool=10.0)
    return httpx.Client(timeout=t, follow_redirects=False)


def _headers(prof: dict[str, Any]) -> dict[str, str]:
    tok = str(prof.get("token") or "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def test_profile(
    profile_id: str | None = None,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Kiểm tra kết nối /health tới GPU Worker và lưu trạng thái (chỉ dùng token đã lưu khi đúng origin)."""
    with _LOCK:
        data = _load_raw()
        prof = None
        if profile_id:
            prof = next((dict(p) for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
            if prof is None:
                return {"ok": False, "error": f"Không tìm thấy profile {profile_id}"}
        elif not url:
            aid = str(data.get("active_id") or "")
            prof = next((dict(p) for p in data["profiles"] if str(p.get("id")) == aid), None)

    try:
        target_url = _normalize_url(url) if url else str((prof or {}).get("url") or "").rstrip("/")
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not target_url:
        return {"ok": False, "error": "Chưa có URL Worker để kiểm tra."}

    same_origin = bool(
        prof is not None and prof.get("url") and _url_origin(target_url) == _url_origin(str(prof["url"]))
    )
    can_update_prof = prof is not None and prof.get("id") and (not url or same_origin)

    if token is not None and token.strip():
        tok = token.strip()
    elif can_update_prof and prof is not None:
        tok = str(prof.get("token") or "")
    else:
        tok = ""

    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    eff_timeout = 60.0 if (prof is not None and str(prof.get("provider") or "").lower() == "modal" and timeout == 15.0) else timeout
    t0 = time.monotonic()
    result: dict[str, Any]
    try:
        with _http_client(timeout=eff_timeout) as client:
            resp = client.get(f"{target_url}/health", headers=headers)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if resp.status_code == 401:
            result = {"ok": False, "latency_ms": latency_ms, "error": "Token không hợp lệ (HTTP 401)."}
        elif resp.status_code >= 400:
            result = {"ok": False, "latency_ms": latency_ms, "error": f"Worker trả lỗi HTTP {resp.status_code}."}
        else:
            info = resp.json() if resp.content else {}
            result = {
                "ok": bool(info.get("ok", True)),
                "latency_ms": latency_ms,
                "device": str(info.get("device") or "unknown"),
                "gpu": str(info.get("gpu") or ""),
                "accelerator": str(info.get("accelerator") or ""),
                "uptime_s": info.get("uptime_s"),
                "idle_s": info.get("idle_s"),
                "idle_limit_s": info.get("idle_limit_s"),
                "idle_remaining_s": info.get("idle_remaining_s"),
                "requests_handled": info.get("requests_handled"),
                "models": info.get("models") or {},
                "version": str(info.get("version") or ""),
            }
    except Exception as exc:
        result = {"ok": False, "error": f"Không kết nối được tới Worker: {exc}"}

    if can_update_prof and prof is not None:
        with _LOCK:
            data2 = _load_raw()
            target = next((p for p in data2["profiles"] if str(p.get("id")) == str(prof["id"])), None)
            if target is not None:
                _flush_usage_in_place(target, stop_session=not bool(result.get("ok")))
                target["last_ok"] = bool(result.get("ok"))
                target["last_checked"] = int(time.time())
                if result.get("gpu") or result.get("device"):
                    target["last_gpu"] = str(result.get("gpu") or result.get("device") or "")
                elif result.get("ok"):
                    target["last_gpu"] = ""
                target["last_error"] = "" if result.get("ok") else str(result.get("error") or "Lỗi kết nối")
                if result.get("ok"):
                    target["last_uptime_s"] = result.get("uptime_s")
                    target["last_idle_remaining_s"] = result.get("idle_remaining_s")
                    if result.get("requests_handled") is not None:
                        target["last_requests_handled"] = int(result["requests_handled"])
                    if target.get("launch_state") in ("", "stopped", "error"):
                        target["launch_state"] = "ready"
                    if target.get("session_started_at") is None and str(target.get("provider") or "").lower() != "modal":
                        now = int(time.time())
                        up = int(result.get("uptime_s") or 0)
                        acc_id = normalize_accelerator(str(target.get("accelerator") or "gpu_t4x2"))
                        acc_cfg = KAGGLE_ACCELERATORS[acc_id]
                        target["session_started_at"] = now - up
                        target["session_last_sync"] = now
                        target["session_quota_pool"] = acc_cfg["quota_pool"]
                else:
                    target["last_idle_remaining_s"] = None
                    if target.get("launch_state") == "ready":
                        target["launch_state"] = "error"
                        target["launch_message"] = str(result.get("error") or "Worker mất kết nối")
                _save_raw(data2)

    return result


def _encode_audio_slice(
    src: Path,
    tmp_dir: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    mono_16k: bool = False,
) -> tuple[Path, str, bool]:
    """Cắt đúng đoạn [start, start+duration] & nén FLAC lossless tại máy để giảm băng thông tunnel.
    Trả về (upload_path, mime_type, was_sliced).
    """
    src_p = Path(src)
    try:
        import soundfile as sf

        if mono_16k:
            info = sf.info(str(src_p))
            if info.samplerate == 16000 and info.channels == 1:
                a = max(0, int(round(start * 16000)))
                frames = int(round(duration * 16000)) if duration is not None else -1
                y, sr = sf.read(str(src_p), start=a, frames=frames, dtype="float32")
            else:
                import librosa

                y, sr = librosa.load(str(src_p), sr=16000, mono=True, offset=max(0.0, float(start)), duration=duration)
            if len(y) == 0:
                return src_p, "audio/wav", False
            out_flac = tmp_dir / "audio16k.flac"
            sf.write(str(out_flac), y, int(sr), format="FLAC")
            return out_flac, "audio/flac", True

        info = sf.info(str(src_p))
        a = max(0, int(round(start * info.samplerate)))
        frames = int(round(duration * info.samplerate)) if duration is not None else -1
        data, sr = sf.read(str(src_p), start=a, frames=frames, dtype="float32", always_2d=True)
        if len(data) == 0:
            return src_p, "audio/wav", False
        out_flac = tmp_dir / "slice.flac"
        sf.write(str(out_flac), data, int(sr), format="FLAC")
        return out_flac, "audio/flac", True
    except Exception:
        return src_p, "audio/wav", False


def _is_valid_audio_payload(payload: bytes) -> bool:
    if len(payload) < 44:
        return False
    if payload[:4] == b"fLaC":
        return True
    return payload[:4] == b"RIFF" and payload[8:12] == b"WAVE"


def separate_vocals_remote(
    mix: Path,
    out: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    timeout: float = 180.0,
) -> bool:
    """Cắt đoạn cần tách, nén FLAC gửi Remote GPU Worker và giải mã ra WAV tại `out`."""
    prof = active_profile()
    if prof is None:
        return False
    base = str(prof["url"]).rstrip("/")
    pid = str(prof.get("id") or "")
    try:
        import io
        import soundfile as sf

        with tempfile.TemporaryDirectory(prefix="ac_rem_sep_") as td:
            up_path, mime, sliced = _encode_audio_slice(Path(mix), Path(td), start=start, duration=duration, mono_16k=False)
            form: dict[str, str] = {"start": "0.0" if sliced else f"{float(start):.6f}", "out_format": "flac"}
            if not sliced and duration is not None:
                form["duration"] = f"{float(duration):.6f}"
            up_kb = max(1, up_path.stat().st_size // 1024)
            t0 = time.monotonic()
            with up_path.open("rb") as fh, _http_client(timeout=timeout) as client:
                resp = client.post(
                    f"{base}/separate-vocals",
                    headers=_headers(prof),
                    files={"audio": (up_path.name, fh, mime)},
                    data=form,
                )
        resp.raise_for_status()
        payload = resp.content
        if not _is_valid_audio_payload(payload):
            raise ValueError("Dữ liệu trả về từ Remote GPU không phải audio FLAC/WAV hợp lệ.")
        if payload[:4] == b"fLaC":
            data, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
            atomic_replace(out, lambda tmp: sf.write(str(tmp), data, int(sr), format="WAV"))
        else:
            atomic_replace(out, lambda tmp: tmp.write_bytes(payload))
        _note_remote_success(pid, time.monotonic() - t0)
        dl_kb = max(1, len(payload) // 1024)
        console.print(f"[green]Tách giọng hát qua Remote GPU[/] ({prof.get('name')} · ↑{up_kb}KB ↓{dl_kb}KB · {time.monotonic()-t0:.1f}s)")
        return True
    except Exception as exc:
        if isinstance(exc, httpx.TransportError) or (
            isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403, 404, 530)
        ):
            _mark_remote_error(pid, str(exc))
        console.print(f"[yellow]Remote GPU tách giọng lỗi ({exc}) -> chuyển về xử lý tại máy.[/]")
        return False


def compute_pitch_remote(
    vocals: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    timeout: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Nén đoạn vocals thành 16kHz mono FLAC gửi Remote Worker trích cao độ (f0)."""
    prof = active_profile()
    if prof is None:
        return None
    base = str(prof["url"]).rstrip("/")
    pid = str(prof.get("id") or "")
    try:
        with tempfile.TemporaryDirectory(prefix="ac_rem_pitch_") as td:
            up_path, mime, sliced = _encode_audio_slice(Path(vocals), Path(td), start=start, duration=duration, mono_16k=True)
            form: dict[str, str] = {"start": "0.0" if sliced else f"{float(start):.6f}", "raw": "1"}
            if not sliced and duration is not None:
                form["duration"] = f"{float(duration):.6f}"
            up_kb = max(1, up_path.stat().st_size // 1024)
            t0 = time.monotonic()
            with up_path.open("rb") as fh, _http_client(timeout=timeout) as client:
                resp = client.post(
                    f"{base}/pitch",
                    headers=_headers(prof),
                    files={"audio": (up_path.name, fh, mime)},
                    data=form,
                )
        resp.raise_for_status()
        body = resp.json()
        times = np.asarray(body["times"], dtype=np.float64)
        if sliced and float(start) != 0.0:
            times = times + float(start)
        f0 = np.asarray(body["f0"], dtype=np.float32)
        conf = np.asarray(body["confidence"], dtype=np.float32)
        if len(times) == 0 or len(times) != len(f0) or len(times) != len(conf):
            raise ValueError("Dữ liệu pitch từ Remote GPU không khớp kích thước.")
        _note_remote_success(pid, time.monotonic() - t0)
        console.print(f"[green]Phân tích cao độ qua Remote GPU[/] ({prof.get('name')} · ↑{up_kb}KB · {time.monotonic()-t0:.1f}s)")
        return times, f0, conf
    except Exception as exc:
        if isinstance(exc, httpx.TransportError) or (
            isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403, 404, 530)
        ):
            _mark_remote_error(pid, str(exc))
        console.print(f"[yellow]Remote GPU pitch lỗi ({exc}) -> chuyển về xử lý tại máy.[/]")
        return None


def transcribe_remote(
    wav: Path,
    *,
    model_size: str = "medium",
    timeout: float = 180.0,
) -> tuple[list[Word], str] | None:
    """Chuyển sang 16kHz mono FLAC và gửi lên Remote GPU Worker nhận lời Whisper."""
    prof = active_profile()
    if prof is None:
        return None
    base = str(prof["url"]).rstrip("/")
    pid = str(prof.get("id") or "")
    try:
        with tempfile.TemporaryDirectory(prefix="ac_rem_asr_") as td:
            up_path, mime, _ = _encode_audio_slice(Path(wav), Path(td), start=0.0, duration=None, mono_16k=True)
            up_kb = max(1, up_path.stat().st_size // 1024)
            t0 = time.monotonic()
            with up_path.open("rb") as fh, _http_client(timeout=timeout) as client:
                resp = client.post(
                    f"{base}/transcribe",
                    headers=_headers(prof),
                    files={"audio": (up_path.name, fh, mime)},
                    data={"model_size": str(model_size)},
                )
        resp.raise_for_status()
        body = resp.json()
        words = [
            Word(w=str(item["w"]), start=float(item["start"]), end=float(item["end"]))
            for item in body.get("words", [])
        ]
        device = str(body.get("device") or "cuda")
        _note_remote_success(pid, time.monotonic() - t0)
        console.print(f"[green]Nhận lời Whisper qua Remote GPU[/] ({prof.get('name')}, {device}, {len(words)} từ · ↑{up_kb}KB · {time.monotonic()-t0:.1f}s)")
        return words, device
    except Exception as exc:
        if isinstance(exc, httpx.TransportError) or (
            isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403, 404, 530)
        ):
            _mark_remote_error(pid, str(exc))
        console.print(f"[yellow]Remote GPU transcribe lỗi ({exc}) -> chuyển về xử lý tại máy.[/]")
        return None

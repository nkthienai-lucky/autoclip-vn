"""Quản lý profile GPU từ xa (Kaggle / Colab / Server) và client gửi tác vụ AI nặng."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
from rich.console import Console

from .. import settings
from ..cachefs import atomic_replace
from ..models import Word

console = Console()

ALLOWED_PROVIDERS = ("kaggle", "colab", "server")
_LOCK = threading.RLock()

KAGGLE_ACCELERATORS: dict[str, dict[str, Any]] = {
    "gpu_t4": {
        "id": "gpu_t4",
        "label": "GPU Tesla T4 (16 GB)",
        "quota_pool": "gpu",
        "weekly_limit_hours": 30,
        "enable_gpu": True,
        "enable_tpu": False,
        "machine_shape": "NvidiaTeslaT4",
        "note": "Ổn định nhất cho ONNX CUDA + Whisper; quota riêng ~30 giờ/tuần.",
    },
    "gpu_t4x2": {
        "id": "gpu_t4x2",
        "label": "GPU Tesla T4 ×2 (2×16 GB)",
        "quota_pool": "gpu",
        "weekly_limit_hours": 30,
        "enable_gpu": True,
        "enable_tpu": False,
        "machine_shape": "NvidiaTeslaT4",
        "note": "Hai GPU T4 (trừ quota GPU nhanh hơn ~2× nếu chạy phiên dài).",
    },
    "gpu_p100": {
        "id": "gpu_p100",
        "label": "GPU Tesla P100 (16 GB)",
        "quota_pool": "gpu",
        "weekly_limit_hours": 30,
        "enable_gpu": True,
        "enable_tpu": False,
        "machine_shape": "NvidiaTeslaP100",
        "note": "GPU đơn mạnh cho FP32; dùng chung quota GPU ~30 giờ/tuần.",
    },
    "tpu_vm": {
        "id": "tpu_vm",
        "label": "TPU VM (Quota riêng ~20 giờ/tuần)",
        "quota_pool": "tpu",
        "weekly_limit_hours": 20,
        "enable_gpu": False,
        "enable_tpu": True,
        "machine_shape": "TpuV5E8",
        "note": "Không tốn quota GPU; chạy ONNX đa luồng trên cụm vCPU của TPU VM.",
    },
}


def _current_week() -> str:
    return datetime.now(timezone.utc).strftime("%G-W%V")


def normalize_accelerator(acc: str | None) -> str:
    key = (acc or "gpu_t4").strip().lower()
    if key not in KAGGLE_ACCELERATORS:
        raise ValueError(f"Accelerator không hợp lệ: {key}. Chọn: {', '.join(KAGGLE_ACCELERATORS)}")
    return key


def normalize_idle_minutes(val: int | str | None) -> int:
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
    try:
        import json

        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _default_state()
        profiles = data.get("profiles")
        return {
            "enabled": bool(data.get("enabled", False)),
            "active_id": str(data.get("active_id") or ""),
            "profiles": [dict(item) for item in profiles] if isinstance(profiles, list) else [],
        }
    except Exception:
        return _default_state()


def _save_raw(data: dict[str, Any]) -> None:
    import json

    p = remote_gpu_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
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


def _normalize_url(url: str) -> str:
    raw = (url or "").strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL Worker phải bắt đầu bằng http:// hoặc https:// và có tên miền hợp lệ.")
    return raw


def _ensure_week_bucket(prof: dict[str, Any]) -> None:
    wk = _current_week()
    if prof.get("usage_week") != wk:
        prof["usage_week"] = wk
        prof["gpu_seconds_week"] = 0.0
        prof["tpu_seconds_week"] = 0.0


def _flush_usage_in_place(prof: dict[str, Any], *, stop_session: bool = False) -> bool:
    """Cộng dồn thời gian chạy phiên hiện tại vào quota tuần (trả True nếu có thay đổi)."""
    changed = False
    wk = _current_week()
    if prof.get("usage_week") != wk:
        prof["usage_week"] = wk
        prof["gpu_seconds_week"] = 0.0
        prof["tpu_seconds_week"] = 0.0
        changed = True
    now = int(time.time())
    last_sync = prof.get("session_last_sync")
    is_live = prof.get("launch_state") == "ready" and bool(prof.get("url"))
    if is_live and last_sync:
        delta = max(0, min(now - int(last_sync), 1800))
        if delta > 0:
            acc = KAGGLE_ACCELERATORS.get(str(prof.get("accelerator") or "gpu_t4"), KAGGLE_ACCELERATORS["gpu_t4"])
            pool = str(prof.get("session_quota_pool") or acc["quota_pool"])
            field = "tpu_seconds_week" if pool == "tpu" else "gpu_seconds_week"
            prof[field] = float(prof.get(field) or 0.0) + float(delta)
            prof["session_last_sync"] = now
            changed = True
    if stop_session and (prof.get("session_started_at") is not None or prof.get("session_last_sync") is not None):
        prof["session_started_at"] = None
        prof["session_last_sync"] = None
        prof["session_quota_pool"] = ""
        changed = True
    return changed


def _redact_profile(prof: dict[str, Any]) -> dict[str, Any]:
    _ensure_week_bucket(prof)
    acc_id = str(prof.get("accelerator") or "gpu_t4")
    acc = KAGGLE_ACCELERATORS.get(acc_id, KAGGLE_ACCELERATORS["gpu_t4"])
    now = int(time.time())
    started = prof.get("session_started_at")
    is_live = prof.get("launch_state") == "ready" and bool(started)
    elapsed_s = max(0, now - int(started)) if is_live else int(prof.get("last_uptime_s") or 0)
    gpu_s = float(prof.get("gpu_seconds_week") or 0.0)
    tpu_s = float(prof.get("tpu_seconds_week") or 0.0)
    return {
        "id": str(prof.get("id") or ""),
        "name": str(prof.get("name") or ""),
        "provider": str(prof.get("provider") or "kaggle"),
        "url": str(prof.get("url") or ""),
        "note": str(prof.get("note") or ""),
        "has_token": bool(prof.get("token")),
        "kaggle_username": str(prof.get("kaggle_username") or ""),
        "has_kaggle_key": bool(prof.get("kaggle_key")),
        "kernel_slug": str(prof.get("kernel_slug") or "autoclip-vn-gpu-worker"),
        "accelerator": acc_id,
        "accelerator_label": acc["label"],
        "quota_pool": acc["quota_pool"],
        "weekly_limit_hours": acc["weekly_limit_hours"],
        "idle_minutes": int(prof.get("idle_minutes") if prof.get("idle_minutes") is not None else 15),
        "launch_state": str(prof.get("launch_state") or ""),
        "launch_message": str(prof.get("launch_message") or ""),
        "last_ok": prof.get("last_ok"),
        "last_gpu": str(prof.get("last_gpu") or ""),
        "last_checked": prof.get("last_checked"),
        "last_error": str(prof.get("last_error") or ""),
        "usage_week": str(prof.get("usage_week") or _current_week()),
        "gpu_hours_week": round(gpu_s / 3600.0, 2),
        "tpu_hours_week": round(tpu_s / 3600.0, 2),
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
    **fields: Any,
) -> dict[str, Any]:
    """Cập nhật an toàn các trường runtime (url, token, launch_state, last_ok...) cho profile."""
    with _LOCK:
        data = _load_raw()
        prof = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if prof is None:
            raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")
        for key, val in fields.items():
            if val is not None:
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


def _note_remote_success(profile_id: str) -> None:
    """Cập nhật số request & đặt lại bộ đếm rảnh sau khi Worker xử lý xong tác vụ AI."""
    if not profile_id:
        return
    with _LOCK:
        data = _load_raw()
        target = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if target is None:
            return
        _flush_usage_in_place(target, stop_session=False)
        target["last_requests_handled"] = int(target.get("last_requests_handled") or 0) + 1
        idle_m = int(target.get("idle_minutes") if target.get("idle_minutes") is not None else 15)
        target["last_idle_remaining_s"] = idle_m * 60 if idle_m > 0 else None
        _save_raw(data)


def reset_weekly_usage(profile_id: str) -> dict[str, Any]:
    """Đặt lại bộ đếm giờ sử dụng GPU/TPU ước tính trong tuần về 0."""
    with _LOCK:
        data = _load_raw()
        prof = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if prof is None:
            raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")
        prof["usage_week"] = _current_week()
        prof["gpu_seconds_week"] = 0.0
        prof["tpu_seconds_week"] = 0.0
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
    accelerator: str = "gpu_t4",
    idle_minutes: int | str | None = 15,
) -> dict[str, Any]:
    """Thêm mới hoặc cập nhật một profile GPU (giữ token/API key cũ nếu để trống khi sửa)."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Tên tài khoản / profile không được để trống.")
    clean_provider = (provider or "kaggle").strip().lower()
    if clean_provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"Provider phải là một trong: {', '.join(ALLOWED_PROVIDERS)}")
    clean_note = (note or "").strip()
    clean_kuser, clean_kkey = parse_kaggle_json(kaggle_username, kaggle_key)
    clean_slug = _clean_slug(kernel_slug)
    clean_acc = normalize_accelerator(accelerator)
    clean_idle = normalize_idle_minutes(idle_minutes)
    clean_url = _normalize_url(url) if (url or "").strip() else ""

    with _LOCK:
        data = _load_raw()
        profiles: list[dict[str, Any]] = data["profiles"]
        pid = (profile_id or "").strip()
        existing = next((p for p in profiles if str(p.get("id")) == pid), None) if pid else None

        has_kkey = bool(clean_kkey) or (existing is not None and bool(existing.get("kaggle_key")))
        has_kuser = bool(clean_kuser) or (existing is not None and bool(existing.get("kaggle_username")))
        if not clean_url and not (clean_provider == "kaggle" and has_kuser and has_kkey):
            raise ValueError("Cần nhập Link Worker HTTPS hoặc đầy đủ Kaggle Username + API Key/Token.")

        if existing is not None:
            existing["name"] = clean_name
            existing["provider"] = clean_provider
            existing["url"] = clean_url
            existing["note"] = clean_note
            existing["kernel_slug"] = clean_slug
            existing["accelerator"] = clean_acc
            existing["idle_minutes"] = clean_idle
            if clean_kuser:
                existing["kaggle_username"] = clean_kuser
            if clean_kkey:
                existing["kaggle_key"] = clean_kkey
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
                    "accelerator": clean_acc,
                    "idle_minutes": clean_idle,
                    "usage_week": _current_week(),
                    "gpu_seconds_week": 0.0,
                    "tpu_seconds_week": 0.0,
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
        except Exception as exc:
            msg = f"Đã đánh dấu dừng Worker ({exc})."
    with _LOCK:
        data = _load_raw()
        target = next((p for p in data["profiles"] if str(p.get("id")) == str(profile_id)), None)
        if target is not None:
            _flush_usage_in_place(target, stop_session=True)
            target["launch_state"] = "stopped"
            target["launch_message"] = msg
            target["last_ok"] = False
            target["last_idle_remaining_s"] = None
            _save_raw(data)
        return {
            "enabled": bool(data["enabled"]),
            "active_id": str(data["active_id"]),
            "profiles": [_redact_profile(p) for p in data["profiles"]],
        }


def active_profile() -> dict[str, Any] | None:
    """Trả về profile đang bật để offload AI, hoặc None nếu tắt / đang chạy pytest mặc định."""
    if os.environ.get("AUTOCLIP_DISABLE_REMOTE_GPU") == "1":
        return None
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("AUTOCLIP_ALLOW_REMOTE_IN_TEST") != "1":
        return None
    data = _load_raw()
    if not data.get("enabled"):
        return None
    aid = str(data.get("active_id") or "")
    for prof in data.get("profiles", []):
        if str(prof.get("id")) == aid and prof.get("url"):
            return prof
    return None


def _http_client(timeout: float = 120.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, follow_redirects=True)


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
    """Kiểm tra kết nối /health tới GPU Worker và lưu trạng thái kiểm tra gần nhất."""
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

    tok = token.strip() if (token is not None and token.strip()) else str((prof or {}).get("token") or "")
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    t0 = time.monotonic()
    result: dict[str, Any]
    try:
        with _http_client(timeout=timeout) as client:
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

    if prof is not None and prof.get("id"):
        with _LOCK:
            data2 = _load_raw()
            target = next((p for p in data2["profiles"] if str(p.get("id")) == str(prof["id"])), None)
            if target is not None:
                _flush_usage_in_place(target, stop_session=not bool(result.get("ok")))
                target["last_ok"] = bool(result.get("ok"))
                target["last_checked"] = int(time.time())
                target["last_gpu"] = str(result.get("gpu") or result.get("device") or "")
                target["last_error"] = "" if result.get("ok") else str(result.get("error") or "Lỗi kết nối")
                if result.get("ok"):
                    target["last_uptime_s"] = result.get("uptime_s")
                    target["last_idle_remaining_s"] = result.get("idle_remaining_s")
                    if result.get("requests_handled") is not None:
                        target["last_requests_handled"] = int(result["requests_handled"])
                    if target.get("launch_state") in ("", "stopped", "error"):
                        target["launch_state"] = "ready"
                    if target.get("session_started_at") is None:
                        now = int(time.time())
                        up = int(result.get("uptime_s") or 0)
                        acc_cfg = KAGGLE_ACCELERATORS.get(str(target.get("accelerator") or "gpu_t4"), KAGGLE_ACCELERATORS["gpu_t4"])
                        target["session_started_at"] = now - up
                        target["session_last_sync"] = now
                        target["session_quota_pool"] = acc_cfg["quota_pool"]
                else:
                    target["last_idle_remaining_s"] = None
                    if target.get("launch_state") == "ready":
                        target["launch_state"] = "stopped"
                        target["launch_message"] = str(result.get("error") or "Worker đã tắt")
                _save_raw(data2)

    return result


def separate_vocals_remote(
    mix: Path,
    out: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    timeout: float = 180.0,
) -> bool:
    """Gửi audio lên Remote GPU Worker để tách giọng hát. Trả False nếu lỗi để fallback local."""
    prof = active_profile()
    if prof is None:
        return False
    base = str(prof["url"]).rstrip("/")
    form: dict[str, str] = {"start": f"{float(start):.6f}"}
    if duration is not None:
        form["duration"] = f"{float(duration):.6f}"
    try:
        with Path(mix).open("rb") as fh, _http_client(timeout=timeout) as client:
            resp = client.post(
                f"{base}/separate-vocals",
                headers=_headers(prof),
                files={"audio": (Path(mix).name, fh, "audio/wav")},
                data=form,
            )
        resp.raise_for_status()
        payload = resp.content
        if len(payload) < 44:
            raise ValueError("File WAV trả về từ Remote GPU bị rỗng.")
        atomic_replace(out, lambda tmp: tmp.write_bytes(payload))
        _note_remote_success(str(prof.get("id") or ""))
        console.print(f"[green]Tách giọng hát qua Remote GPU[/] ({prof.get('name')})")
        return True
    except Exception as exc:
        console.print(f"[yellow]Remote GPU tách giọng lỗi ({exc}) -> chuyển về xử lý tại máy.[/]")
        return False


def compute_pitch_remote(
    vocals: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    timeout: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Gửi vocals lên Remote GPU Worker để trích cao độ (f0). Trả None nếu lỗi để fallback local."""
    prof = active_profile()
    if prof is None:
        return None
    base = str(prof["url"]).rstrip("/")
    form: dict[str, str] = {"start": f"{float(start):.6f}"}
    if duration is not None:
        form["duration"] = f"{float(duration):.6f}"
    try:
        with Path(vocals).open("rb") as fh, _http_client(timeout=timeout) as client:
            resp = client.post(
                f"{base}/pitch",
                headers=_headers(prof),
                files={"audio": (Path(vocals).name, fh, "audio/wav")},
                data=form,
            )
        resp.raise_for_status()
        body = resp.json()
        times = np.asarray(body["times"], dtype=np.float64)
        f0 = np.asarray(body["f0"], dtype=np.float32)
        conf = np.asarray(body["confidence"], dtype=np.float32)
        if len(times) == 0 or len(times) != len(f0) or len(times) != len(conf):
            raise ValueError("Dữ liệu pitch từ Remote GPU không khớp kích thước.")
        _note_remote_success(str(prof.get("id") or ""))
        console.print(f"[green]Phân tích cao độ qua Remote GPU[/] ({prof.get('name')})")
        return times, f0, conf
    except Exception as exc:
        console.print(f"[yellow]Remote GPU pitch lỗi ({exc}) -> chuyển về xử lý tại máy.[/]")
        return None


def transcribe_remote(
    wav: Path,
    *,
    model_size: str = "medium",
    timeout: float = 180.0,
) -> tuple[list[Word], str] | None:
    """Gửi audio lên Remote GPU Worker để nhận lời Whisper. Trả None nếu lỗi để fallback local."""
    prof = active_profile()
    if prof is None:
        return None
    base = str(prof["url"]).rstrip("/")
    try:
        with Path(wav).open("rb") as fh, _http_client(timeout=timeout) as client:
            resp = client.post(
                f"{base}/transcribe",
                headers=_headers(prof),
                files={"audio": (Path(wav).name, fh, "audio/wav")},
                data={"model_size": str(model_size)},
            )
        resp.raise_for_status()
        body = resp.json()
        words = [
            Word(w=str(item["w"]), start=float(item["start"]), end=float(item["end"]))
            for item in body.get("words", [])
        ]
        device = str(body.get("device") or "cuda")
        _note_remote_success(str(prof.get("id") or ""))
        console.print(f"[green]Nhận lời Whisper qua Remote GPU[/] ({prof.get('name')}, {len(words)} từ)")
        return words, device
    except Exception as exc:
        console.print(f"[yellow]Remote GPU transcribe lỗi ({exc}) -> chuyển về xử lý tại máy.[/]")
        return None

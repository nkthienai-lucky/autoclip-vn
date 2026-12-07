"""Quản lý các gói mở rộng tuỳ chọn (Add-ons) ngay trong Studio và lúc cài đặt."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from .. import config
from ..analysis import faces, onnx_ai
from ..webhooks.security import redact_all

_ADDON_LOCK = threading.Lock()
_BUSY_ADDON: str = ""

ADDONS: dict[str, dict[str, Any]] = {
    "local-onnx": {
        "id": "local-onnx",
        "name": "Tách giọng & Đo nốt AI offline (ONNX CPU)",
        "description": "Chạy tách giọng UVR-MDX-NET và đo cao độ Swift-F0 ngay trên CPU (không cần mạng / Remote GPU).",
        "size_mb": 140,
        "packages": ["onnxruntime>=1.19", "swift-f0>=0.2"],
        "uninstall_packages": ["onnxruntime", "swift-f0"],
        "downloads_models": True,
        "check_mods": ("onnxruntime", "swift_f0"),
    },
    "local-whisper": {
        "id": "local-whisper",
        "name": "Nhận lời Whisper offline (faster-whisper)",
        "description": "Tự nhận lời bài hát trên máy khi video không có phụ đề YouTube. Không cần cài nếu dùng Groq Free STT API.",
        "size_mb": 240,
        "packages": ["faster-whisper>=1.1.0"],
        "uninstall_packages": ["faster-whisper", "ctranslate2", "av"],
        "downloads_models": False,
        "check_mods": ("faster_whisper",),
    },
    "modal": {
        "id": "modal",
        "name": "Modal Serverless GPU SDK",
        "description": "Deploy 1-click GPU T4/L4/A10G/L40S trên Modal (tự ngủ về $0 khi rảnh).",
        "size_mb": 25,
        "packages": ["modal>=1.0"],
        "uninstall_packages": ["modal"],
        "downloads_models": False,
        "check_mods": ("modal",),
    },
    "onnx-gpu": {
        "id": "onnx-gpu",
        "name": "Tăng tốc NVIDIA CUDA (ONNX GPU)",
        "description": "Dùng card NVIDIA CUDA cho tách giọng & đo nốt (không cần cài PyTorch 7.7 GB).",
        "size_mb": 1500,
        "packages": ["onnxruntime-gpu>=1.19,<1.24", "swift-f0>=0.2"],
        "uninstall_packages": ["onnxruntime-gpu"],
        "downloads_models": True,
        "check_mods": ("onnxruntime", "swift_f0"),
        "requires_gpu": True,
    },
}


def _find_uv() -> str | None:
    return shutil.which("uv") or next(
        (
            str(p)
            for p in (
                Path.home() / ".local" / "bin" / "uv",
                Path.home() / ".cargo" / "bin" / "uv",
            )
            if p.is_file()
        ),
        None,
    )


def _clear_externally_managed() -> None:
    for root_dir in {Path(sys.prefix), Path(sys.base_prefix)}:
        if not root_dir.is_dir():
            continue
        for marker in root_dir.rglob("EXTERNALLY-MANAGED"):
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                pass


def _ensure_pip(env: dict[str, str]) -> None:
    if _find_uv() is None and importlib.util.find_spec("pip") is None:
        subprocess.run(
            [sys.executable, "-m", "ensurepip", "--upgrade"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )


def _pip_cmd_install(packages: list[str], *, no_deps: bool = False) -> list[str]:
    uv_bin = _find_uv()
    extra = ["--no-deps"] if no_deps else []
    if uv_bin:
        return [uv_bin, "pip", "install", "--python", sys.executable, "--break-system-packages", *extra, *packages]
    return [sys.executable, "-m", "pip", "install", "--break-system-packages", *extra, *packages]


def _pip_cmd_uninstall(packages: list[str]) -> list[str]:
    uv_bin = _find_uv()
    if uv_bin:
        return [uv_bin, "pip", "uninstall", "--python", sys.executable, *packages]
    return [sys.executable, "-m", "pip", "uninstall", "-y", *packages]


def _is_installed(addon_id: str) -> tuple[bool, str]:
    spec = ADDONS[addon_id]
    mods = tuple(spec["check_mods"])
    missing = [m for m in mods if importlib.util.find_spec(m) is None]
    if missing:
        return False, f"Thiếu {', '.join(missing)}"

    if addon_id == "onnx-gpu":
        if not onnx_ai.onnx_has_cuda():
            return False, "Chưa kích hoạt CUDAExecutionProvider"
        st = onnx_ai.models_status()
        if not st["mdx_vocal"]["exists"]:
            return False, "Thiếu model MDX-Net ONNX"
        return True, "Sẵn sàng (CUDA)"

    if addon_id == "local-onnx":
        st = onnx_ai.models_status()
        if not st["mdx_vocal"]["exists"]:
            return False, "Đã có thư viện, chưa tải model MDX-Net (~64 MB)"
        return True, "Sẵn sàng (CPU ONNX + MDX-Net)"

    return True, "Đã cài đặt"


def list_addons() -> list[dict[str, Any]]:
    """Liệt kê tất cả add-on tuỳ chọn và trạng thái cài đặt thực tế."""
    out: list[dict[str, Any]] = []
    for aid, spec in ADDONS.items():
        installed, details = _is_installed(aid)
        out.append(
            {
                "id": aid,
                "name": spec["name"],
                "description": spec["description"],
                "size_mb": spec["size_mb"],
                "installed": installed,
                "details": details,
                "busy": _BUSY_ADDON == aid,
            }
        )
    return out


def install_addon(addon_id: str, *, timeout_s: float = 600.0) -> dict[str, Any]:
    """Cài thêm một add-on tuỳ chọn vào runtime hiện tại (kèm model ONNX nếu cần)."""
    global _BUSY_ADDON
    if addon_id not in ADDONS:
        raise ValueError(f"Gói mở rộng không hợp lệ: {addon_id}")
    if not _ADDON_LOCK.acquire(blocking=False):
        raise RuntimeError(f"Đang xử lý gói '{_BUSY_ADDON or 'khác'}', vui lòng đợi xong.")
    _BUSY_ADDON = addon_id
    spec = ADDONS[addon_id]
    try:
        _clear_externally_managed()
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        _ensure_pip(env)

        if addon_id == "onnx-gpu":
            # Gỡ bản CPU trước rồi cài onnxruntime-gpu sạch (tránh trùng file .so/.dll)
            subprocess.run(
                _pip_cmd_uninstall(["onnxruntime"]),
                env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            cmd = _pip_cmd_install([spec["packages"][0]], no_deps=False)
            p1 = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
            if p1.returncode != 0:
                tail = redact_all(((p1.stderr or "") + "\n" + (p1.stdout or "")).strip()[-600:])
                raise RuntimeError(f"Cài onnxruntime-gpu thất bại: {tail}")
            cmd2 = _pip_cmd_install([spec["packages"][1]])
            p2 = subprocess.run(cmd2, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
            if p2.returncode != 0:
                tail = redact_all(((p2.stderr or "") + "\n" + (p2.stdout or "")).strip()[-600:])
                raise RuntimeError(f"Cài swift-f0 thất bại: {tail}")
        else:
            proc = subprocess.run(
                _pip_cmd_install(list(spec["packages"])),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                tail = redact_all(((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-600:])
                raise RuntimeError(f"Cài gói '{addon_id}' thất bại: {tail or f'exit {proc.returncode}'}")

        if spec.get("downloads_models"):
            onnx_ai.ensure_mdx_vocal(download=True, force=False)
            yunet = config.MODELS_DIR / faces.YUNET_PATH.name
            if not yunet.is_file():
                onnx_ai.download_file([faces.YUNET_URL], yunet, min_bytes=100_000)

        importlib.invalidate_caches()
        if addon_id == "onnx-gpu":
            onnx_ai._CUDA_AVAILABLE_CACHE = None  # reset cache để nhận diện CUDA mới
        item = next(a for a in list_addons() if a["id"] == addon_id)
        return {"ok": True, "addon": item, "addons": list_addons(), "message": f"Đã cài xong: {spec['name']}"}
    finally:
        _BUSY_ADDON = ""
        _ADDON_LOCK.release()


def uninstall_addon(addon_id: str, *, timeout_s: float = 120.0) -> dict[str, Any]:
    """Gỡ một add-on tuỳ chọn khỏi runtime để giải phóng dung lượng."""
    global _BUSY_ADDON
    if addon_id not in ADDONS:
        raise ValueError(f"Gói mở rộng không hợp lệ: {addon_id}")
    if not _ADDON_LOCK.acquire(blocking=False):
        raise RuntimeError(f"Đang xử lý gói '{_BUSY_ADDON or 'khác'}', vui lòng đợi xong.")
    _BUSY_ADDON = addon_id
    spec = ADDONS[addon_id]
    try:
        _clear_externally_managed()
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        pkgs = list(spec.get("uninstall_packages") or [])
        if pkgs:
            _ensure_pip(env)
            proc = subprocess.run(
                _pip_cmd_uninstall(pkgs),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                tail = redact_all(((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-600:])
                raise RuntimeError(f"Gỡ gói '{addon_id}' thất bại: {tail or f'exit {proc.returncode}'}")
        if addon_id in ("local-onnx", "onnx-gpu"):
            mdx = config.MODELS_DIR / onnx_ai.MDX_VOCAL_FILE
            mdx.unlink(missing_ok=True)
        importlib.invalidate_caches()
        if addon_id == "onnx-gpu":
            onnx_ai._CUDA_AVAILABLE_CACHE = None
        item = next(a for a in list_addons() if a["id"] == addon_id)
        return {"ok": True, "addon": item, "addons": list_addons(), "message": f"Đã gỡ gói: {spec['name']}"}
    finally:
        _BUSY_ADDON = ""
        _ADDON_LOCK.release()


if __name__ == "__main__":
    if not os.environ.get("AUTOCLIP_HOME", "").strip() and (Path.cwd() / "assets").is_dir():
        os.environ["AUTOCLIP_HOME"] = str(Path.cwd().resolve())
    argv = sys.argv[1:]
    if not argv or argv[0] == "list":
        print(json.dumps(list_addons(), ensure_ascii=False, indent=2))
        raise SystemExit(0)
    if len(argv) >= 2 and argv[0] == "install":
        print(json.dumps(install_addon(argv[1]), ensure_ascii=False))
        raise SystemExit(0)
    if len(argv) >= 2 and argv[0] == "uninstall":
        print(json.dumps(uninstall_addon(argv[1]), ensure_ascii=False))
        raise SystemExit(0)
    raise SystemExit(2)

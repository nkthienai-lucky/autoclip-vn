"""Chẩn đoán môi trường chạy AutoClip-VN (runtime, FFmpeg/libass/NVENC, yt-dlp, add-ons, tích hợp, ổ đĩa)."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from . import config, settings

CheckStatus = Literal["ok", "warn", "fail"]

_ONE_GB = 1024**3
_FIVE_GB = 5 * 1024**3
_MAX_SAFE_PATH_LEN = 200


@dataclass
class CheckItem:
    """Một mục kiểm tra chẩn đoán hệ thống."""

    id: str
    name: str
    status: CheckStatus
    detail: str
    fix_hint: str = ""


def _check_runtime_python() -> CheckItem:
    major, minor, micro = sys.version_info[:3]
    ver = f"{major}.{minor}.{micro}"
    if (major, minor) in ((3, 11), (3, 12)):
        return CheckItem(
            id="runtime.python",
            name="Phiên bản Python",
            status="ok",
            detail=f"Python {ver} ({sys.executable})",
        )
    if (major, minor) >= (3, 10):
        return CheckItem(
            id="runtime.python",
            name="Phiên bản Python",
            status="warn",
            detail=f"Python {ver} (khuyến nghị Python 3.11 hoặc 3.12)",
            fix_hint="Nên dùng Python 3.11 hoặc 3.12 để tương thích tốt nhất với các gói AI/media.",
        )
    return CheckItem(
        id="runtime.python",
        name="Phiên bản Python",
        status="fail",
        detail=f"Python {ver} không được hỗ trợ",
        fix_hint="Cài đặt Python 3.11 hoặc 3.12 rồi tạo lại môi trường ảo.",
    )


def _check_runtime_paths() -> CheckItem:
    paths = {
        "AUTOCLIP_HOME": config.ROOT,
        "DATA": settings.DATA,
        "OUT": config.OUT_DIR,
        "WORK": config.WORK_DIR,
    }
    rendered = [f"{k}={v}" for k, v in paths.items()]
    too_long = [(k, str(v), len(str(v))) for k, v in paths.items() if len(str(v)) > _MAX_SAFE_PATH_LEN]
    if too_long:
        worst_k, _, worst_len = max(too_long, key=lambda item: item[2])
        win_note = " trên Windows" if os.name == "nt" else ""
        return CheckItem(
            id="runtime.paths",
            name="Đường dẫn thư mục",
            status="warn",
            detail=f"{'; '.join(rendered)} (nguy cơ vượt MAX_PATH{win_note}: {worst_k} dài {worst_len} ký tự > {_MAX_SAFE_PATH_LEN})",
            fix_hint="Đặt AUTOCLIP_HOME / AUTOCLIP_DATA / AUTOCLIP_OUT ở đường dẫn ngắn hơn (ví dụ C:\\autoclip) để tránh vượt MAX_PATH (260 ký tự).",
        )
    return CheckItem(
        id="runtime.paths",
        name="Đường dẫn thư mục",
        status="ok",
        detail="; ".join(rendered),
    )


def _check_media() -> list[CheckItem]:
    items: list[CheckItem] = []
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin and ffprobe_bin:
        items.append(
            CheckItem(
                id="media.ffmpeg",
                name="FFmpeg & FFprobe",
                status="ok",
                detail=f"ffmpeg={ffmpeg_bin}, ffprobe={ffprobe_bin}",
            )
        )
    else:
        missing = [name for name, found in (("ffmpeg", ffmpeg_bin), ("ffprobe", ffprobe_bin)) if not found]
        items.append(
            CheckItem(
                id="media.ffmpeg",
                name="FFmpeg & FFprobe",
                status="fail",
                detail=f"Thiếu lệnh: {', '.join(missing)}",
                fix_hint="Cài đặt FFmpeg (gồm cả ffmpeg và ffprobe) rồi thêm vào PATH hoặc đặt vào thư mục bin/.",
            )
        )

    if not ffmpeg_bin:
        items.append(
            CheckItem(
                id="media.libass",
                name="Bộ lọc phụ đề (libass)",
                status="fail",
                detail="Không thể kiểm tra filter subtitles/ass vì thiếu ffmpeg",
                fix_hint="Cài đặt bản FFmpeg có hỗ trợ libass (--enable-libass).",
            )
        )
        items.append(
            CheckItem(
                id="media.nvenc",
                name="Bộ mã hoá video (h264_nvenc)",
                status="fail",
                detail="Không thể kiểm tra encoder vì thiếu ffmpeg",
                fix_hint="Cài đặt FFmpeg.",
            )
        )
        return items

    # Kiểm tra filter subtitles / ass (libass)
    try:
        filt_proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        filter_names = {
            parts[1]
            for line in (filt_proc.stdout or "").splitlines()
            if len(parts := line.split()) >= 2
        }
        has_sub = "subtitles" in filter_names
        has_ass = "ass" in filter_names
        if has_sub and has_ass:
            items.append(
                CheckItem(
                    id="media.libass",
                    name="Bộ lọc phụ đề (libass)",
                    status="ok",
                    detail="FFmpeg có đủ filter subtitles và ass (libass sẵn sàng)",
                )
            )
        elif has_sub or has_ass:
            missing_f = "ass" if has_sub else "subtitles"
            items.append(
                CheckItem(
                    id="media.libass",
                    name="Bộ lọc phụ đề (libass)",
                    status="warn",
                    detail=f"FFmpeg thiếu filter {missing_f}",
                    fix_hint="Cài bản FFmpeg full build có --enable-libass (đủ cả subtitles và ass).",
                )
            )
        else:
            items.append(
                CheckItem(
                    id="media.libass",
                    name="Bộ lọc phụ đề (libass)",
                    status="fail",
                    detail="FFmpeg thiếu cả filter subtitles và ass (chưa bật libass)",
                    fix_hint="Cài bản FFmpeg có --enable-libass để đốt phụ đề.",
                )
            )
    except Exception as e:  # noqa: BLE001
        items.append(
            CheckItem(
                id="media.libass",
                name="Bộ lọc phụ đề (libass)",
                status="fail",
                detail=f"Lỗi khi chạy ffmpeg -filters: {e}",
                fix_hint="Kiểm tra lại file chạy ffmpeg.",
            )
        )

    # Kiểm tra encoder h264_nvenc
    try:
        want_enc = str((settings.load() or {}).get("encoder") or "auto")
    except Exception:  # noqa: BLE001
        want_enc = "auto"
    try:
        enc_proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        enc_out = enc_proc.stdout or ""
        if " h264_nvenc " in enc_out:
            probe_nv = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=black:s=256x256:d=0.1",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "h264_nvenc",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if probe_nv.returncode == 0:
                items.append(
                    CheckItem(
                        id="media.nvenc",
                        name="Bộ mã hoá video (h264_nvenc)",
                        status="ok",
                        detail="h264_nvenc sẵn sàng (NVIDIA GPU), có libx264 dự phòng",
                    )
                )
            else:
                items.append(
                    CheckItem(
                        id="media.nvenc",
                        name="Bộ mã hoá video (h264_nvenc)",
                        status="warn" if want_enc == "nvenc" else "ok",
                        detail="h264_nvenc có trong FFmpeg nhưng không khởi tạo được GPU (dùng libx264 CPU)",
                        fix_hint="Cập nhật driver NVIDIA hoặc đặt encoder='auto'/'x264' trong Settings." if want_enc == "nvenc" else "",
                    )
                )
        else:
            items.append(
                CheckItem(
                    id="media.nvenc",
                    name="Bộ mã hoá video (h264_nvenc)",
                    status="warn" if want_enc == "nvenc" else "ok",
                    detail="Không có h264_nvenc (sẽ dùng libx264 CPU)",
                    fix_hint="Đặt encoder='auto' hoặc 'x264' trong Settings." if want_enc == "nvenc" else "",
                )
            )
    except Exception as e:  # noqa: BLE001
        items.append(
            CheckItem(
                id="media.nvenc",
                name="Bộ mã hoá video (h264_nvenc)",
                status="warn",
                detail=f"Không kiểm tra được encoder h264_nvenc: {e}",
                fix_hint="Kiểm tra lại ffmpeg -encoders.",
            )
        )
    return items


def _check_ytdlp() -> CheckItem:
    try:
        yt_dlp = importlib.import_module("yt_dlp")
        ver = getattr(yt_dlp, "__version__", None)
        if not ver and hasattr(yt_dlp, "version"):
            ver = getattr(yt_dlp.version, "__version__", "unknown")
        return CheckItem(
            id="ytdlp.package",
            name="yt-dlp",
            status="ok",
            detail=f"yt-dlp {ver or 'unknown'}",
        )
    except Exception as e:  # noqa: BLE001
        return CheckItem(
            id="ytdlp.package",
            name="yt-dlp",
            status="fail",
            detail=f"Không import được yt_dlp ({e})",
            fix_hint="Cài đặt bằng lệnh: pip install -U yt-dlp",
        )


def _check_addons() -> CheckItem:
    try:
        from .analysis import onnx_ai
        from .studio import addons

        addon_list = addons.list_addons()
        model_st = onnx_ai.models_status()
        installed_ids = [a["id"] for a in addon_list if a.get("installed")]
        mdx_ok = bool((model_st.get("mdx_vocal") or {}).get("exists"))
        fcpe_ok = bool((model_st.get("fcpe_onnx") or {}).get("exists"))
        yunet_ok = bool((model_st.get("yunet") or {}).get("exists"))
        onnx_ok = bool(model_st.get("onnx"))
        detail = (
            f"Add-ons đã cài: {', '.join(installed_ids) if installed_ids else 'không có'}; "
            f"ONNX runtime={'có' if onnx_ok else 'chưa'}, "
            f"mdx_vocal={'có' if mdx_ok else 'thiếu'}, "
            f"fcpe_onnx={'có' if fcpe_ok else 'thiếu'}, "
            f"yunet={'có' if yunet_ok else 'thiếu'}"
        )
        if mdx_ok and onnx_ok:
            return CheckItem(id="addons.onnx", name="Add-ons & Model ONNX", status="ok", detail=detail)
        if onnx_ok and not mdx_ok:
            return CheckItem(
                id="addons.onnx",
                name="Add-ons & Model ONNX",
                status="warn",
                detail=detail,
                fix_hint="Cài model MDX-Net ONNX trong Studio -> Add-ons hoặc `autoclip-vn models download`.",
            )
        return CheckItem(
            id="addons.onnx",
            name="Add-ons & Model ONNX",
            status="warn",
            detail=detail,
            fix_hint="Cài add-on `local-onnx` (hoặc `onnx-gpu`) nếu muốn tách giọng & đo cao độ offline.",
        )
    except Exception as e:  # noqa: BLE001
        return CheckItem(
            id="addons.onnx",
            name="Add-ons & Model ONNX",
            status="warn",
            detail=f"Không kiểm tra được add-ons/ONNX: {e}",
            fix_hint="Kiểm tra lại trạng thái add-ons trong Studio.",
        )


def _check_integrations() -> CheckItem:
    try:
        cfg = settings.load()
        corrupt_cfg = settings.corrupt()
    except Exception as e:  # noqa: BLE001
        return CheckItem(
            id="integrations.config",
            name="Tích hợp (LLM / STT / YouTube / Telegram)",
            status="fail",
            detail=f"Không đọc được cài đặt: {e}",
            fix_hint="Kiểm tra file data/settings.json.",
        )

    llm = cfg.get("llm") or {}
    llm_has_key = bool(str(llm.get("api_key") or "").strip())
    llm_ready = bool(str(llm.get("base_url") or "").strip() and llm_has_key and str(llm.get("model") or "").strip())
    llm_model = str(llm.get("model") or "").strip() or "(trống)"

    stt = cfg.get("stt") or {}
    stt_provider = str(stt.get("provider") or "local")
    stt_model = str((stt.get("local_model") if stt_provider == "local" else stt.get("model")) or "")
    stt_lang = str(stt.get("language") or "vi")
    stt_has_key = bool(str(stt.get("api_key") or "").strip())

    try:
        from .publish import secrets as pub_secrets

        conn_st = pub_secrets.connector_status()
        yt_st = conn_st.get("youtube") or {}
        yt_ok = bool(yt_st.get("configured"))
        tg_sec = pub_secrets.get_integration_secret("telegram")
        tg_has_token = bool(str(tg_sec.get("bot_token") or "").strip())
    except Exception:  # noqa: BLE001
        yt_ok = False
        tg_has_token = False

    auto = cfg.get("automation") or {}
    tg_enabled = bool(auto.get("telegram_enabled"))
    tg_has_chats = bool(str(auto.get("telegram_chat_ids") or "").strip())

    # Tuyệt đối không đưa giá trị secret/token vào detail hoặc fix_hint
    parts = [
        f"LLM={'sẵn sàng' if llm_ready else 'chưa đủ cấu hình'} (has_key={llm_has_key}, model={llm_model})",
        f"STT={stt_provider}/{stt_model or '?'} lang={stt_lang}"
        + (f" (has_key={stt_has_key})" if stt_provider == "api" else ""),
        f"YouTube_OAuth={'đã cấu hình' if yt_ok else 'chưa cấu hình'}",
        f"Telegram={'bật' if tg_enabled else 'tắt'} (has_bot_token={tg_has_token}, has_chat_ids={tg_has_chats})",
    ]
    detail = "; ".join(parts)

    hints: list[str] = []
    if corrupt_cfg:
        hints.append("File settings.json đang hỏng, hãy sửa hoặc xoá để khôi phục cấu hình.")
    if not llm_ready:
        hints.append("Cấu hình LLM (base_url, api_key, model) trong Settings nếu muốn dùng AI viết hook & mở rộng từ khoá.")
    if stt_provider == "api" and not stt_has_key:
        hints.append("STT đang chọn provider='api' nhưng chưa có API key.")
    if tg_enabled and (not tg_has_token or not tg_has_chats):
        hints.append("Telegram đang bật nhưng thiếu bot_token hoặc telegram_chat_ids.")

    status: CheckStatus = "ok" if not hints else "warn"
    return CheckItem(
        id="integrations.config",
        name="Tích hợp (LLM / STT / YouTube / Telegram)",
        status=status,
        detail=detail,
        fix_hint=" ".join(hints),
    )


def _probe_writable(d: Path) -> str | None:
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".doctor_write_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return None
    except OSError as e:
        return str(e)


def _existing_anchor(p: Path) -> Path:
    cur = p
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def _check_storage() -> list[CheckItem]:
    dirs = (
        ("DATA", settings.DATA),
        ("OUT", config.OUT_DIR),
        ("WORK", config.WORK_DIR),
    )
    write_errs: list[str] = []
    for label, path in dirs:
        err = _probe_writable(path)
        if err:
            write_errs.append(f"{label} ({path}): {err}")

    items: list[CheckItem] = []
    if write_errs:
        items.append(
            CheckItem(
                id="storage.writable",
                name="Quyền ghi thư mục",
                status="fail",
                detail="; ".join(write_errs),
                fix_hint="Kiểm tra quyền ghi cho DATA/OUT/WORK hoặc đặt AUTOCLIP_DATA / AUTOCLIP_OUT / AUTOCLIP_WORK sang thư mục khác.",
            )
        )
    else:
        items.append(
            CheckItem(
                id="storage.writable",
                name="Quyền ghi thư mục",
                status="ok",
                detail=", ".join(f"{k}={v}" for k, v in dirs),
            )
        )

    free_entries: list[tuple[str, Path, int]] = []
    for label, path in dirs:
        try:
            anchor = _existing_anchor(path)
            usage = shutil.disk_usage(anchor)
            free_entries.append((label, path, int(usage.free)))
        except OSError:
            continue

    if not free_entries:
        items.append(
            CheckItem(
                id="storage.disk",
                name="Dung lượng trống ổ đĩa",
                status="warn",
                detail="Không đo được dung lượng trống ổ đĩa",
                fix_hint="Kiểm tra lại đường dẫn DATA/OUT/WORK.",
            )
        )
        return items

    min_label, min_path, min_free = min(free_entries, key=lambda x: x[2])
    min_gb = min_free / _ONE_GB
    detail = f"Trống tối thiểu {min_gb:.2f} GB tại {min_label} ({min_path})"
    if min_free < _ONE_GB:
        items.append(
            CheckItem(
                id="storage.disk",
                name="Dung lượng trống ổ đĩa",
                status="fail",
                detail=detail,
                fix_hint="Cần tối thiểu 1 GB trống (khuyến nghị >= 5 GB); hãy giải phóng ổ đĩa hoặc chạy `autoclip-vn gc`.",
            )
        )
    elif min_free < _FIVE_GB:
        items.append(
            CheckItem(
                id="storage.disk",
                name="Dung lượng trống ổ đĩa",
                status="warn",
                detail=detail,
                fix_hint="Dung lượng trống dưới 5 GB; cân nhắc dọn cache hoặc chạy `autoclip-vn gc`.",
            )
        )
    else:
        items.append(
            CheckItem(
                id="storage.disk",
                name="Dung lượng trống ổ đĩa",
                status="ok",
                detail=detail,
            )
        )
    return items


def run_doctor() -> dict[str, Any]:
    """Chạy toàn bộ các kiểm tra môi trường và trả về báo cáo JSON-serializable."""
    checks: list[CheckItem] = [
        _check_runtime_python(),
        _check_runtime_paths(),
        *_check_media(),
        _check_ytdlp(),
        _check_addons(),
        _check_integrations(),
        *_check_storage(),
    ]
    summary = {"ok": 0, "warn": 0, "fail": 0}
    for item in checks:
        summary[item.status] = summary.get(item.status, 0) + 1
    return {
        "ok": summary["fail"] == 0,
        "summary": summary,
        "checks": [asdict(c) for c in checks],
    }


def format_doctor_text(report: dict[str, Any]) -> str:
    """Định dạng báo cáo `run_doctor()` thành văn bản dễ đọc cho CLI/console."""
    summary = report.get("summary") or {}
    lines = [
        f"AutoClip-VN Doctor: {'OK' if report.get('ok') else 'FAIL'} "
        f"(ok={summary.get('ok', 0)}, warn={summary.get('warn', 0)}, fail={summary.get('fail', 0)})",
        "",
    ]
    tag_map = {"ok": "[OK]", "warn": "[WARN]", "fail": "[FAIL]"}
    for chk in report.get("checks") or []:
        tag = tag_map.get(str(chk.get("status")), "[?]")
        lines.append(f"{tag} {chk.get('name')} ({chk.get('id')}): {chk.get('detail')}")
        hint = str(chk.get("fix_hint") or "").strip()
        if hint:
            lines.append(f"      -> Gợi ý: {hint}")
    return "\n".join(lines)

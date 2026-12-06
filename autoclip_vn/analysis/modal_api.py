"""Deploy & điều khiển GPU Serverless trên Modal (T4 / L4 / A10G / L40S, scale-to-zero)."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import re
import shutil
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .. import config
from . import remote_gpu

DEFAULT_REPO_URL = "https://github.com/nkthienai-lucky/autoclip-vn.git"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_MODAL_URL_RE = re.compile(r"https://[a-zA-Z0-9._-]+\.modal\.run(?:/[^\s'\"<>)]*)?")

_SESSIONS_LOCK = threading.Lock()
_INSTALL_LOCK = threading.Lock()
_ACTIVE_DEPLOYS: dict[str, dict[str, Any]] = {}
_PROFILE_LOCKS: dict[str, threading.Lock] = {}


def is_modal_installed() -> bool:
    """True nếu gói `modal` đã được cài trong môi trường hiện tại."""
    importlib.invalidate_caches()
    return importlib.util.find_spec("modal") is not None or shutil.which("modal") is not None


def _modal_version() -> str:
    try:
        return importlib.metadata.version("modal")
    except Exception:
        return ""


def find_modal_cmd() -> list[str]:
    """Lệnh chạy Modal CLI (`python -m modal` ưu tiên trong cùng venv)."""
    importlib.invalidate_caches()
    if importlib.util.find_spec("modal") is not None:
        return [sys.executable, "-m", "modal"]
    cli = shutil.which("modal")
    if cli:
        return [cli]
    raise RuntimeError('Chưa cài gói Modal SDK. Chạy lệnh: uv pip install "modal>=1.0"')


def _get_profile_lock(profile_id: str) -> threading.Lock:
    with _SESSIONS_LOCK:
        lk = _PROFILE_LOCKS.get(profile_id)
        if lk is None:
            lk = threading.Lock()
            _PROFILE_LOCKS[profile_id] = lk
        return lk


def _cleanup_modal_session(profile_id: str) -> None:
    with _SESSIONS_LOCK:
        sess = _ACTIVE_DEPLOYS.pop(profile_id, None)
    if not sess:
        return
    cancel: threading.Event | None = sess.get("cancel")
    if cancel is not None:
        cancel.set()
    proc = sess.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _extract_modal_url(text: str) -> str:
    clean = _ANSI_RE.sub("", text or "")
    matches = _MODAL_URL_RE.findall(clean)
    for raw in reversed(matches):
        cand = raw.rstrip(".,;:)]}'\"")
        try:
            norm = remote_gpu._normalize_url(cand)
            if norm.startswith("https://"):
                return norm
        except ValueError:
            continue
    return ""


def _redact_secrets(text: str, secrets_list: list[str]) -> str:
    out = _ANSI_RE.sub("", text or "")
    for sec in secrets_list:
        s = (sec or "").strip()
        if len(s) >= 6:
            out = out.replace(s, "***")
    return out


def build_modal_app_script(
    *,
    app_name: str,
    gpu: str = "modal_t4",
    idle_minutes: int = 5,
    repo_url: str = DEFAULT_REPO_URL,
    local_source: bool = True,
) -> str:
    """Sinh script Modal v1.0+ (@modal.asgi_app) chạy gpu_worker trên GPU T4/L4/A10G/L40S."""
    clean_app = remote_gpu._clean_modal_app_name(app_name)
    acc_id = remote_gpu.normalize_accelerator(gpu, provider="modal")
    acc_cfg = remote_gpu.MODAL_ACCELERATORS[acc_id]
    gpu_type = str(acc_cfg["modal_gpu"])
    idle_m = remote_gpu.normalize_idle_minutes(idle_minutes, provider="modal")
    scaledown_s = int(idle_m) * 60
    clean_repo = (repo_url or "").strip()
    if not clean_repo.startswith("https://"):
        raise ValueError("repo_url phải bắt đầu bằng https://")

    if local_source:
        source_block = '    .add_local_python_source("autoclip_vn")'
    else:
        source_block = (
            f'    .run_commands("git clone --depth 1 {clean_repo} /opt/autoclip-vn && '
            'pip install --no-cache-dir --no-deps -e /opt/autoclip-vn")'
        )

    return f'''"""AutoClip VN — Modal Serverless GPU Worker ({gpu_type}, scale-to-zero {idle_m}p)."""

import glob
import os
import threading
import modal

APP_NAME = {clean_app!r}
GPU_TYPE = {gpu_type!r}
ACCEL_ID = {acc_id!r}
SCALEDOWN_S = {scaledown_s}

# Cài 2-pass để faster-whisper không ghi đè onnxruntime-gpu bằng bản CPU
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install(
        "onnxruntime-gpu[cuda,cudnn]>=1.19,<1.24",
        "fastapi>=0.165.0",
        "uvicorn[standard]>=0.55.0",
        "python-multipart>=0.0.34",
        "httpx>=0.27",
        "pydantic>=2.7",
        "typer>=0.12",
        "rich>=13.7",
        "python-dotenv>=1.0",
        "numpy>=1.26",
        "librosa>=0.10.2",
        "soundfile>=0.12",
        "ctranslate2<5,>=4.0",
        "huggingface-hub>=0.21",
        "tokenizers<1,>=0.13",
        "av>=11",
        "tqdm",
    )
    .pip_install("faster-whisper>=1.1.0", "swift-f0>=0.2", extra_options="--no-deps")
{source_block}
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("autoclip-vn-models", create_if_missing=True)
worker_secret = modal.Secret.from_dict(
    {{"AUTOCLIP_WORKER_TOKEN": os.environ.get("AUTOCLIP_DEPLOY_WORKER_TOKEN") or os.environ.get("AUTOCLIP_WORKER_TOKEN", "")}}
)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    scaledown_window=SCALEDOWN_S,
    min_containers=0,
    max_containers=2,
    timeout=600,
    volumes={{"/cache": vol}},
    secrets=[worker_secret],
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def worker_app():
    nvidia_libs = [p for p in glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/lib") if os.path.isdir(p)]
    if nvidia_libs:
        prev = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(nvidia_libs + ([prev] if prev else []))
    os.environ["AUTOCLIP_DISABLE_REMOTE_GPU"] = "1"
    os.environ["AUTOCLIP_WORKER_NO_EXIT"] = "1"
    os.environ["AUTOCLIP_CACHE_WHISPER_CUDA"] = "1"
    os.environ["AUTOCLIP_WORKER_ACCEL"] = ACCEL_ID
    os.environ["AUTOCLIP_MODELS_DIR"] = "/cache/models"
    os.environ["HF_HOME"] = "/cache/hf"
    os.environ["XDG_CACHE_HOME"] = "/cache"
    os.makedirs("/cache/models", exist_ok=True)
    os.makedirs("/cache/hf", exist_ok=True)

    from autoclip_vn import gpu_worker
    from autoclip_vn.analysis import lyrics, onnx_ai

    gpu_worker._idle_limit_s = float(SCALEDOWN_S)
    onnx_ai._preload_cuda_dlls()
    lyrics.preload_cuda_libs()

    def _prewarm() -> None:
        try:
            p = onnx_ai.ensure_mdx_vocal(download=True)
            if p:
                onnx_ai._session(p)
            vol.commit()
        except Exception:
            pass

    threading.Thread(target=_prewarm, daemon=True).start()
    return gpu_worker.worker_app
'''


def _modal_env(token_id: str, token_secret: str, worker_token: str = "") -> dict[str, str]:
    env = dict(os.environ)
    env["MODAL_TOKEN_ID"] = token_id
    env["MODAL_TOKEN_SECRET"] = token_secret
    env["PYTHONUNBUFFERED"] = "1"
    if worker_token:
        env["AUTOCLIP_DEPLOY_WORKER_TOKEN"] = worker_token
    return env


def launch_modal_profile(
    profile_id: str,
    *,
    timeout_s: float = 420.0,
) -> dict[str, Any]:
    """Deploy Modal Serverless GPU Worker qua `modal deploy` và tự bật profile ngay khi có URL."""
    prof = remote_gpu.get_profile(profile_id)
    if prof is None:
        raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")
    if str(prof.get("provider") or "").lower() != "modal":
        raise ValueError("Chỉ hỗ trợ deploy tự động Modal cho profile Modal.")

    mtid = str(prof.get("modal_token_id") or "").strip()
    mtsec = str(prof.get("modal_token_secret") or "").strip()
    if not mtid or not mtsec:
        raise ValueError("Profile Modal chưa có Modal Token ID hoặc Token Secret.")

    modal_cmd = find_modal_cmd()
    app_name = remote_gpu._clean_modal_app_name(str(prof.get("modal_app_name") or "autoclip-vn-gpu-worker"))
    acc_id = remote_gpu.normalize_accelerator(str(prof.get("accelerator") or "modal_t4"), provider="modal")
    acc_cfg = remote_gpu.MODAL_ACCELERATORS[acc_id]
    idle_minutes = remote_gpu.normalize_idle_minutes(prof.get("idle_minutes"), provider="modal")
    worker_token = str(prof.get("token") or "").strip() or secrets.token_urlsafe(24)

    with _get_profile_lock(profile_id):
        _cleanup_modal_session(profile_id)
        script_text = build_modal_app_script(
            app_name=app_name,
            gpu=acc_id,
            idle_minutes=idle_minutes,
            local_source=True,
        )
        td = Path(tempfile.mkdtemp(prefix="ac_modal_deploy_"))
        script_path = td / "modal_worker_deploy.py"
        script_path.write_text(script_text, encoding="utf-8")

        state_after = remote_gpu.update_profile_runtime(
            profile_id,
            flush_before_stop=True,
            launch_state="pushing",
            launch_message=f"Đang build image & deploy Modal {acc_cfg['modal_gpu']} (scale-to-zero {idle_minutes}p)…",
        )

        cancel_ev = threading.Event()
        env = _modal_env(mtid, mtsec, worker_token=worker_token)
        proc = subprocess.Popen(
            [*modal_cmd, "deploy", str(script_path)],
            cwd=str(config.ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with _SESSIONS_LOCK:
            _ACTIVE_DEPLOYS[profile_id] = {"proc": proc, "cancel": cancel_ev}

        def _watch_deploy() -> None:
            chunks: list[str] = []
            timed_out = threading.Event()

            def _kill_on_timeout() -> None:
                timed_out.set()
                try:
                    proc.terminate()
                    time.sleep(1.5)
                    if proc.poll() is None:
                        proc.kill()
                except Exception:
                    pass

            timer = threading.Timer(float(timeout_s), _kill_on_timeout)
            timer.daemon = True
            timer.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    chunks.append(line)
                    if cancel_ev.is_set() or timed_out.is_set():
                        break
                    if len(chunks) == 1:
                        remote_gpu.update_profile_runtime(
                            profile_id,
                            launch_state="running",
                            launch_message=f"Modal đang build container GPU {acc_cfg['modal_gpu']}…",
                        )
                if timed_out.is_set():
                    raise TimeoutError(f"Quá thời gian deploy Modal ({int(timeout_s)}s).")
                rc = proc.wait(timeout=15)
                if cancel_ev.is_set():
                    return
                full_out = "".join(chunks)
                safe_out = _redact_secrets(full_out, [mtid, mtsec, worker_token])
                w_url = _extract_modal_url(safe_out)
                if rc == 0 and w_url:
                    now = int(time.time())
                    remote_gpu.update_profile_runtime(
                        profile_id,
                        enable_and_activate=True,
                        url=w_url,
                        token=worker_token,
                        last_ok=True,
                        last_gpu=acc_cfg["label"],
                        last_checked=now,
                        last_error="",
                        last_idle_remaining_s=None,
                        last_uptime_s=0,
                        launch_state="ready",
                        launch_message=f"Đã deploy Modal {acc_cfg['modal_gpu']} (scale-to-zero {idle_minutes}p)",
                    )
                else:
                    tail = " | ".join(ln.strip() for ln in safe_out.splitlines()[-4:] if ln.strip())
                    err_msg = tail or f"Modal deploy thất bại (mã {rc})."
                    remote_gpu.update_profile_runtime(
                        profile_id,
                        launch_state="error",
                        launch_message=err_msg[:240],
                        last_error=err_msg[:240],
                    )
            except Exception as exc:
                if not cancel_ev.is_set():
                    msg = _redact_secrets(str(exc), [mtid, mtsec, worker_token])
                    remote_gpu.update_profile_runtime(
                        profile_id,
                        launch_state="error",
                        launch_message=msg[:240],
                        last_error=msg[:240],
                    )
            finally:
                timer.cancel()
                with _SESSIONS_LOCK:
                    _ACTIVE_DEPLOYS.pop(profile_id, None)
                shutil.rmtree(td, ignore_errors=True)

        threading.Thread(target=_watch_deploy, daemon=True).start()
        return state_after


def stop_modal_profile(profile_id: str) -> dict[str, Any]:
    """Huỷ tiến trình deploy (nếu có) và dừng ứng dụng Modal qua `modal app stop`."""
    _cleanup_modal_session(profile_id)
    prof = remote_gpu.get_profile(profile_id)
    if prof is None:
        raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")

    mtid = str(prof.get("modal_token_id") or "").strip()
    mtsec = str(prof.get("modal_token_secret") or "").strip()
    app_name = remote_gpu._clean_modal_app_name(str(prof.get("modal_app_name") or "autoclip-vn-gpu-worker"))

    msg = "Đã dừng ứng dụng Modal (0 chi phí)."
    if mtid and mtsec and is_modal_installed():
        try:
            modal_cmd = find_modal_cmd()
            proc = subprocess.run(
                [*modal_cmd, "app", "stop", "-y", app_name],
                env=_modal_env(mtid, mtsec),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if proc is not None and getattr(proc, "returncode", 0) != 0:
                raw = _redact_secrets((proc.stderr or "") + "\n" + (proc.stdout or ""), [mtid, mtsec])
                low = raw.lower()
                if "not found" not in low and "already stopped" not in low and "stopped" not in low:
                    tail = " | ".join(ln.strip() for ln in raw.splitlines()[-2:] if ln.strip())
                    if tail:
                        msg = f"Đã đánh dấu dừng Modal ({tail[:160]})."
        except subprocess.TimeoutExpired:
            msg = "Quá thời gian chờ `modal app stop`; đã đánh dấu dừng trên Studio."
        except Exception:
            pass

    return remote_gpu.update_profile_runtime(
        profile_id,
        flush_before_stop=True,
        launch_state="stopped",
        last_ok=False,
        last_error="",
        last_idle_remaining_s=None,
        launch_message=msg,
    )


def install_modal_sdk(timeout_s: float = 180.0) -> dict[str, Any]:
    """Cài gói `modal>=1.0` ngay vào môi trường Python đang chạy Studio."""
    with _INSTALL_LOCK:
        if is_modal_installed():
            ver = _modal_version()
            suffix = f" ({ver})" if ver else ""
            return {
                "ok": True,
                "already_installed": True,
                "modal_sdk_installed": True,
                "version": ver,
                "message": f"Modal SDK{suffix} đã cài sẵn.",
            }
        uv_bin = (
            shutil.which("uv")
            or next(
                (str(p) for p in (Path.home() / ".local" / "bin" / "uv", Path.home() / ".cargo" / "bin" / "uv") if p.is_file()),
                None,
            )
        )
        cmd = (
            [uv_bin, "pip", "install", "--python", sys.executable, "modal>=1.0"]
            if uv_bin
            else [sys.executable, "-m", "pip", "install", "modal>=1.0"]
        )
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Quá thời gian cài Modal SDK ({int(timeout_s)}s); thử chạy bằng CLI.") from exc
        if proc.returncode != 0:
            raw = _ANSI_RE.sub("", ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip())
            tail = " | ".join(ln.strip() for ln in raw.splitlines()[-4:] if ln.strip())
            raise RuntimeError(f"Cài Modal SDK thất bại: {tail or f'exit {proc.returncode}'}")
        importlib.invalidate_caches()
        if not is_modal_installed():
            raise RuntimeError("Đã chạy cài đặt nhưng chưa nạp được module `modal`; hãy khởi động lại Studio.")
        ver = _modal_version()
        suffix = f" ({ver})" if ver else ""
        return {
            "ok": True,
            "already_installed": False,
            "modal_sdk_installed": True,
            "version": ver,
            "message": f"Đã cài xong Modal SDK{suffix}!",
        }


def verify_modal_token(
    token_id: str | None = None,
    token_secret: str | None = None,
    *,
    profile_id: str | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Kiểm tra cặp Modal Token ID / Token Secret bằng `modal app list` (không bật GPU)."""
    clean_tid, clean_tsec = remote_gpu.parse_modal_credentials(token_id, token_secret)
    if profile_id and (not clean_tid or not clean_tsec):
        prof = remote_gpu.get_profile(profile_id)
        if prof is not None:
            if not clean_tid:
                clean_tid = str(prof.get("modal_token_id") or "").strip()
            if not clean_tsec:
                clean_tsec = str(prof.get("modal_token_secret") or "").strip()
    if not clean_tid or not clean_tsec:
        raise ValueError("Thiếu Modal Token ID (ak-...) hoặc Token Secret (as-...).")

    modal_cmd = find_modal_cmd()
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [*modal_cmd, "app", "list"],
            env=_modal_env(clean_tid, clean_tsec),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "error": f"Quá thời gian kiểm tra Modal Token ({int(timeout_s)}s).",
        }
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    if proc.returncode == 0:
        return {
            "ok": True,
            "latency_ms": ms,
            "message": "Token Modal hợp lệ! Bấm Lưu & Deploy Modal GPU để bật GPU.",
        }
    raw = _redact_secrets((proc.stderr or "") + "\n" + (proc.stdout or ""), [clean_tid, clean_tsec])
    tail = " | ".join(ln.strip() for ln in raw.splitlines()[-3:] if ln.strip())
    return {
        "ok": False,
        "latency_ms": ms,
        "error": tail[:220] or f"Modal trả lỗi (mã {proc.returncode}).",
    }

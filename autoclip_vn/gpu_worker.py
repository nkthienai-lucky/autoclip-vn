"""Remote GPU Worker FastAPI server (chạy trên Kaggle T4 / Colab / Server có GPU)."""

from __future__ import annotations

import contextlib
import contextvars
import hmac
import importlib.util
import os
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from . import __version__
from .analysis import lyrics, onnx_ai, vocals

worker_app = FastAPI(title="AutoClip VN GPU Worker", version=__version__)

_CLOUDFLARE_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_SAFE_SUFFIX_RE = re.compile(r"\.[a-zA-Z0-9]{1,8}")
_ALLOWED_WHISPER_MODELS = frozenset(
    {
        "tiny", "tiny.en", "base", "base.en", "small", "small.en",
        "medium", "medium.en", "large-v2", "large-v3", "turbo", "distil-large-v3",
    }
)
MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MB

REMOTE_DISABLED_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar("autoclip_remote_disabled", default=False)
_ACT_LOCK = threading.Lock()
_GPU_SEM = threading.Semaphore(1)
_started_at = time.monotonic()
_last_activity = _started_at
_idle_limit_s = 0.0
_requests_handled = 0
_active_requests = 0
_runtime_server: Any = None
_runtime_tunnel: Any = None
_nvidia_gpu_cache: str | None = None


def register_runtime(*, server: Any = None, tunnel_proc: Any = None) -> None:
    """Đăng ký Uvicorn Server + tunnel subprocess để dọn dẹp sạch khi /shutdown hoặc rảnh quá hạn."""
    global _runtime_server, _runtime_tunnel
    if server is not None:
        _runtime_server = server
    if tunnel_proc is not None:
        _runtime_tunnel = tunnel_proc


def _stop_tunnel_proc(proc: Any) -> None:
    if proc is None:
        return
    pid = getattr(proc, "pid", None)
    if os.name == "posix" and isinstance(pid, int) and pid > 0:
        try:
            pgid = os.getpgid(pid)
            if pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGTERM)
        except Exception:
            pass
    try:
        if proc.poll() is None:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=2.0)
        return
    except Exception:
        pass
    if os.name == "posix" and isinstance(pid, int) and pid > 0:
        try:
            pgid = os.getpgid(pid)
            if pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=1.0)
    except Exception:
        pass


def _trigger_graceful_shutdown(*, allow_kill: bool = True) -> None:
    if _runtime_server is not None:
        try:
            _runtime_server.should_exit = True
        except Exception:
            pass
    _stop_tunnel_proc(_runtime_tunnel)
    if _runtime_server is None and allow_kill:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except OSError:
            pass


def _touch_activity() -> None:
    global _last_activity, _requests_handled
    with _ACT_LOCK:
        _last_activity = time.monotonic()
        _requests_handled += 1


@contextlib.contextmanager
def _without_remote() -> Iterator[None]:
    """Đánh dấu luồng/tác vụ hiện tại không gọi ngược Remote GPU và đếm tác vụ đang chạy."""
    global _active_requests, _last_activity, _requests_handled
    tok = REMOTE_DISABLED_CTX.set(True)
    with _ACT_LOCK:
        _active_requests += 1
        _last_activity = time.monotonic()
    try:
        yield
    finally:
        REMOTE_DISABLED_CTX.reset(tok)
        with _ACT_LOCK:
            _active_requests = max(0, _active_requests - 1)
            _last_activity = time.monotonic()
            _requests_handled += 1


def _require_auth(authorization: str | None = Header(default=None)) -> None:
    expected = os.environ.get("AUTOCLIP_WORKER_TOKEN", "").strip()
    if not expected:
        if os.environ.get("AUTOCLIP_WORKER_ALLOW_NO_TOKEN") == "1":
            return
        raise HTTPException(status_code=401, detail="Worker chưa cấu hình AUTOCLIP_WORKER_TOKEN.")
    token = ""
    if authorization:
        parts = authorization.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
    if not token or not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Bearer token không hợp lệ.")


def _nvidia_smi_name() -> str:
    global _nvidia_gpu_cache
    if _nvidia_gpu_cache is not None:
        return _nvidia_gpu_cache
    smi = shutil.which("nvidia-smi")
    if not smi:
        _nvidia_gpu_cache = ""
        return ""
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=3,
        ).strip()
        names = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if not names:
            _nvidia_gpu_cache = ""
        elif len(names) > 1:
            _nvidia_gpu_cache = f"{len(names)}× {names[0]}"
        else:
            _nvidia_gpu_cache = names[0]
    except Exception:
        _nvidia_gpu_cache = ""
    return _nvidia_gpu_cache


def _detect_gpu_info() -> tuple[str, str]:
    accel_env = os.environ.get("AUTOCLIP_WORKER_ACCEL", "").strip()
    is_tpu = (
        accel_env == "tpu_vm"
        or bool(os.environ.get("TPU_NAME") or os.environ.get("COLAB_TPU_ADDR"))
        or Path("/dev/accel0").exists()
    )
    gpu_name = ""
    device = "cuda" if onnx_ai.onnx_has_cuda() else "cpu"
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
                cnt = torch.cuda.device_count()
                n0 = str(torch.cuda.get_device_name(0))
                gpu_name = f"{cnt}× {n0}" if cnt > 1 else n0
        except Exception:
            pass
    if not gpu_name and device == "cuda":
        gpu_name = _nvidia_smi_name() or "CUDA GPU (ONNX)"
    elif not gpu_name and is_tpu:
        device = "tpu-cpu"
        gpu_name = f"TPU VM ({os.cpu_count() or 1} vCPU)"
    elif not gpu_name:
        gpu_name = platform.processor() or platform.machine() or "CPU"
    return device, gpu_name


def _safe_suffix(name: str | None, default: str = ".wav") -> str:
    suf = Path(name or f"audio{default}").suffix.lower()
    return suf if _SAFE_SUFFIX_RE.fullmatch(suf) else default


async def _save_upload(upload: UploadFile, dst: Path) -> None:
    total = 0
    with dst.open("wb") as fh:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="File audio vượt quá giới hạn 512 MB.")
            fh.write(chunk)
    if total == 0:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File audio tải lên bị rỗng.")


@worker_app.get("/health")
def worker_health(_: None = Depends(_require_auth)) -> dict[str, Any]:
    now = time.monotonic()
    idle_s = max(0, int(now - _last_activity))
    limit_s = int(_idle_limit_s) if _idle_limit_s > 0 else 0
    rem_s = max(0, limit_s - idle_s) if limit_s > 0 else None
    device, gpu_name = _detect_gpu_info()
    return {
        "ok": True,
        "device": device,
        "gpu": gpu_name,
        "nvidia_gpu": _nvidia_smi_name(),
        "accelerator": os.environ.get("AUTOCLIP_WORKER_ACCEL", ""),
        "cpu_cores": os.cpu_count() or 1,
        "uptime_s": max(0, int(now - _started_at)),
        "idle_s": idle_s,
        "idle_limit_s": limit_s,
        "idle_remaining_s": rem_s,
        "requests_handled": _requests_handled,
        "models": onnx_ai.models_status(),
        "version": __version__,
    }


@worker_app.post("/shutdown")
def worker_shutdown(_: None = Depends(_require_auth)) -> dict[str, Any]:
    """Tắt Worker từ xa (dừng server + tunnel sạch sẽ để Kaggle nhả GPU/TPU ngay)."""
    if os.environ.get("AUTOCLIP_WORKER_NO_EXIT") == "1":
        _trigger_graceful_shutdown(allow_kill=False)
    else:
        threading.Timer(0.25, _trigger_graceful_shutdown).start()
    return {"ok": True, "stopping": True}


def start_idle_watchdog(minutes: float | None = None) -> threading.Thread | None:
    """Tự động dừng Worker + tunnel nếu rảnh quá số phút quy định (AUTOCLIP_WORKER_IDLE_MIN)."""
    global _idle_limit_s
    if minutes is None:
        raw = os.environ.get("AUTOCLIP_WORKER_IDLE_MIN", "").strip()
        if not raw:
            _idle_limit_s = 0.0
            return None
        try:
            minutes = float(raw)
        except ValueError:
            _idle_limit_s = 0.0
            return None
    if minutes <= 0:
        _idle_limit_s = 0.0
        return None
    limit_s = float(minutes) * 60.0
    _idle_limit_s = limit_s

    def _watch() -> None:
        while True:
            time.sleep(min(30.0, max(5.0, limit_s / 4.0)))
            with _ACT_LOCK:
                busy = _active_requests > 0
                idle_elapsed = time.monotonic() - _last_activity
            if not busy and idle_elapsed >= limit_s:
                _trigger_graceful_shutdown()
                return

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return t


@worker_app.post("/separate-vocals")
async def worker_separate_vocals(
    audio: UploadFile = File(...),
    start: float = Form(0.0),
    duration: float | None = Form(None),
    out_format: str = Form("wav"),
    _: None = Depends(_require_auth),
) -> FileResponse:
    fmt = (out_format or "wav").strip().lower()
    if fmt not in ("wav", "flac"):
        raise HTTPException(status_code=422, detail="out_format phải là 'wav' hoặc 'flac'.")
    suffix = _safe_suffix(audio.filename, ".wav")
    td_path = Path(tempfile.mkdtemp(prefix="ac_worker_vocals_"))
    try:
        work_dir = td_path / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        in_path = td_path / f"input{suffix}"
        await _save_upload(audio, in_path)
        eff_start = None if (duration is None and float(start) == 0.0) else float(start)

        def _run() -> Path:
            import soundfile as sf

            with _GPU_SEM, _without_remote():
                out_wav: Path | None = None
                try:
                    info = sf.info(str(in_path))
                except Exception:
                    info = None
                if (
                    info is not None
                    and info.samplerate == 44100
                    and info.channels >= 2
                    and onnx_ai.onnx_available()
                ):
                    mpath = onnx_ai.ensure_mdx_vocal(download=os.environ.get("AUTOCLIP_AUTO_DOWNLOAD_MODELS", "1") == "1")
                    if mpath is not None and mpath.is_file():
                        out_wav = work_dir / "vocals_direct.wav"
                        onnx_ai.separate_vocals_onnx(in_path, out_wav, start=eff_start, duration=duration, model_path=mpath)
                if out_wav is None:
                    out_wav = vocals.separate_vocals(in_path, work_dir, start=eff_start, duration=duration)
                if not out_wav.is_file() or out_wav.stat().st_size < 44:
                    raise HTTPException(status_code=500, detail="Worker không xuất được file vocals.")
                if fmt == "flac":
                    out_flac = work_dir / "vocals.flac"
                    data, sr = sf.read(str(out_wav), dtype="float32")
                    sf.write(str(out_flac), data, sr, format="FLAC")
                    return out_flac
                return out_wav

        final_path = await run_in_threadpool(_run)
        media_type = "audio/flac" if fmt == "flac" else "audio/wav"
        return FileResponse(
            final_path,
            media_type=media_type,
            filename=final_path.name,
            background=BackgroundTask(shutil.rmtree, td_path, ignore_errors=True),
        )
    except BaseException:
        shutil.rmtree(td_path, ignore_errors=True)
        raise


@worker_app.post("/pitch")
async def worker_pitch(
    audio: UploadFile = File(...),
    start: float = Form(0.0),
    duration: float | None = Form(None),
    raw: bool = Form(False),
    _: None = Depends(_require_auth),
) -> JSONResponse:
    suffix = _safe_suffix(audio.filename, ".wav")
    with tempfile.TemporaryDirectory(prefix="ac_worker_pitch_") as td:
        in_path = Path(td) / f"vocals{suffix}"
        await _save_upload(audio, in_path)

        def _run():
            with _GPU_SEM, _without_remote():
                return vocals.compute_pitch(in_path, start=float(start), duration=duration, gate=not raw)

        times, f0, conf = await run_in_threadpool(_run)
        return JSONResponse(
            {
                "times": times.tolist(),
                "f0": f0.tolist(),
                "confidence": conf.tolist(),
            }
        )


@worker_app.post("/transcribe")
async def worker_transcribe(
    audio: UploadFile = File(...),
    model_size: str = Form("medium"),
    _: None = Depends(_require_auth),
) -> JSONResponse:
    ms = (model_size or "medium").strip()
    if ms not in _ALLOWED_WHISPER_MODELS:
        raise HTTPException(status_code=422, detail=f"model_size không hợp lệ: {ms}")
    suffix = _safe_suffix(audio.filename, ".wav")
    with tempfile.TemporaryDirectory(prefix="ac_worker_asr_") as td:
        in_path = Path(td) / f"audio{suffix}"
        await _save_upload(audio, in_path)

        def _run():
            with _GPU_SEM, _without_remote():
                return lyrics.words_from_whisper_ex(in_path, model_size=ms, device="auto")

        words, dev = await run_in_threadpool(_run)
        return JSONResponse(
            {
                "device": dev,
                "words": [{"w": w.w, "start": float(w.start), "end": float(w.end)} for w in words],
            }
        )


def ensure_cloudflared() -> str:
    """Tìm binary `cloudflared`, tự tải vào ~/.local/bin nếu đang trên Linux."""
    found = shutil.which("cloudflared")
    if found:
        return found
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = "amd64" if machine in ("x86_64", "amd64") else ("arm64" if machine in ("aarch64", "arm64") else "")
    if system != "linux" or not arch:
        raise RuntimeError(
            "Chưa cài `cloudflared`. Hãy cài cloudflared hoặc dùng ngrok / IP trực tiếp rồi chạy --no-tunnel."
        )
    dest = Path.home() / ".local" / "bin" / "cloudflared"
    if dest.is_file():
        return str(dest)
    url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
    onnx_ai.download_file([url], dest, min_bytes=5_000_000)
    os.chmod(dest, 0o755)
    return str(dest)


def start_cloudflared_tunnel(port: int, timeout: float = 15.0) -> tuple[subprocess.Popen[str], str]:
    """Khởi động Cloudflare Quick Tunnel trỏ về 127.0.0.1:port và trả về (process, https_url)."""
    bin_path = ensure_cloudflared()
    proc = subprocess.Popen(
        [bin_path, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=(os.name == "posix"),
    )
    found_url: list[str] = []
    recent_lines: list[str] = []
    failed: list[str] = []
    done = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip()
            recent_lines.append(s)
            if len(recent_lines) > 30:
                recent_lines.pop(0)
            m = _CLOUDFLARE_URL_RE.search(line)
            if m and not found_url:
                found_url.append(m.group(0))
                done.set()
            elif not found_url and ("provisioning failed" in s.lower() or "status 429" in s):
                failed.append(s)
                done.set()

    threading.Thread(target=_reader, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not done.is_set() and time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.15)

    if not found_url:
        _stop_tunnel_proc(proc)
        tail = _ANSI_RE.sub("", "\n".join(recent_lines[-8:]))
        raise RuntimeError(f"Cloudflare Quick Tunnel thất bại ({failed[0] if failed else 'timeout'}).\n{tail}")
    return proc, found_url[0]


_LHR_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.life")


def start_localhost_run_tunnel(port: int, timeout: float = 20.0) -> tuple[subprocess.Popen[str], str]:
    """Khởi động HTTPS tunnel dự phòng qua `ssh nokey@localhost.run -- --output json`."""
    import json

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise RuntimeError("Thiếu `ssh` để mở tunnel dự phòng localhost.run.")
    null_hosts = "NUL" if os.name == "nt" else "/dev/null"
    cmd = [
        ssh_bin,
        "-T",
        "-o", "StrictHostKeyChecking=no",
        "-o", f"UserKnownHostsFile={null_hosts}",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=3",
        "-R", f"80:127.0.0.1:{port}",
        "nokey@localhost.run",
        "--",
        "--output", "json",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        start_new_session=(os.name == "posix"),
    )
    found_url: list[str] = []
    recent_lines: list[str] = []
    done = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                recent_lines.append(s)
                if len(recent_lines) > 25:
                    recent_lines.pop(0)
            if not found_url and s.startswith("{"):
                try:
                    ev = json.loads(s)
                    addr = str((ev.get("data") or {}).get("address") or "").strip()
                    if addr and not addr.startswith("admin."):
                        url = addr if addr.startswith("https://") else f"https://{addr}"
                        found_url.append(url)
                        done.set()
                        continue
                except Exception:
                    pass
            m = _LHR_URL_RE.search(line)
            if m and not found_url:
                found_url.append(m.group(0))
                done.set()

    threading.Thread(target=_reader, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not done.is_set() and time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.15)

    if not found_url:
        _stop_tunnel_proc(proc)
        tail = _ANSI_RE.sub("", "\n".join(recent_lines[-8:]))
        raise RuntimeError(f"Không lấy được link localhost.run sau {timeout:.0f}s.\n{tail}")
    return proc, found_url[0]


_PINGGY_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:pinggy-free\.link|pinggy\.link|free\.pinggy\.net)")


def start_pinggy_tunnel(port: int, timeout: float = 20.0) -> tuple[subprocess.Popen[Any], str]:
    """Khởi động HTTPS tunnel tốc độ cao qua SSH PTY tới Pinggy (`a.pinggy.io`)."""
    import select

    try:
        import pty
    except ImportError as exc:
        raise RuntimeError("Pinggy PTY chỉ hỗ trợ trên Linux/macOS.") from exc

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise RuntimeError("Thiếu `ssh` để mở tunnel Pinggy.")

    mfd, sfd = pty.openpty()
    cmd = [
        ssh_bin,
        "-p", "443",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "PubkeyAuthentication=no",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=3",
        "-o", "ConnectTimeout=10",
        "-R", f"0:127.0.0.1:{port}",
        "a.pinggy.io",
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=sfd,
            stdout=sfd,
            stderr=sfd,
            start_new_session=True,
            close_fds=True,
        )
    except Exception:
        for fd in (sfd, mfd):
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    os.close(sfd)

    found_url: list[str] = []
    buf_holder = [""]
    done = threading.Event()

    def _reader() -> None:
        sent_pw = False
        try:
            while True:
                r, _, _ = select.select([mfd], [], [], 0.25)
                if r:
                    try:
                        chunk = os.read(mfd, 4096).decode("utf-8", "ignore")
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf_holder[0] = (buf_holder[0] + chunk)[-8192:]
                    if not sent_pw and "password" in buf_holder[0].lower():
                        try:
                            os.write(mfd, b"\n")
                        except OSError:
                            pass
                        sent_pw = True
                    m = _PINGGY_URL_RE.search(buf_holder[0])
                    if m and not found_url:
                        found_url.append(m.group(0))
                        done.set()
                elif proc.poll() is not None:
                    break
        finally:
            try:
                os.close(mfd)
            except OSError:
                pass

    threading.Thread(target=_reader, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not done.is_set() and time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.15)

    if not found_url:
        _stop_tunnel_proc(proc)
        tail = _ANSI_RE.sub("", buf_holder[0][-300:]).strip()
        raise RuntimeError(f"Không lấy được link Pinggy sau {timeout:.0f}s.\n{tail}")
    return proc, found_url[0]


def _has_local_cloudflared() -> bool:
    return bool(shutil.which("cloudflared") or (Path.home() / ".local" / "bin" / "cloudflared").is_file())


def start_public_tunnel(port: int, timeout: float = 20.0) -> tuple[subprocess.Popen[Any], str]:
    """Mở HTTPS tunnel: ưu tiên Pinggy nhanh khi chưa cài sẵn cloudflared, fallback đầy đủ."""
    pref = os.environ.get("AUTOCLIP_TUNNEL_PROVIDER", "auto").strip().lower()
    if pref == "pinggy":
        return start_pinggy_tunnel(port, timeout=timeout)
    if pref in ("localhost.run", "lhr"):
        return start_localhost_run_tunnel(port, timeout=timeout)
    if pref == "cloudflared":
        return start_cloudflared_tunnel(port, timeout=timeout)

    if not _has_local_cloudflared() and shutil.which("ssh"):
        order = (
            ("pinggy", start_pinggy_tunnel, timeout),
            ("cloudflared", start_cloudflared_tunnel, min(12.0, timeout)),
            ("localhost.run", start_localhost_run_tunnel, timeout),
        )
    else:
        order = (
            ("cloudflared", start_cloudflared_tunnel, min(12.0, timeout)),
            ("pinggy", start_pinggy_tunnel, timeout),
            ("localhost.run", start_localhost_run_tunnel, timeout),
        )

    errs: list[str] = []
    for name, fn, tout in order:
        try:
            return fn(port, timeout=tout)
        except Exception as exc:
            errs.append(f"{name}: {exc}")
    raise RuntimeError("Không mở được tunnel công khai:\n" + "\n".join(errs))

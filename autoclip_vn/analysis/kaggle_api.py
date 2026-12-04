"""Điều khiển Kaggle GPU Worker 1-click trực tiếp qua Kaggle REST API (không cần mở trình duyệt)."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import httpx

from . import remote_gpu

KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
DEFAULT_REPO_URL = "https://github.com/nkthienai-lucky/autoclip-vn.git"

_SESSIONS_LOCK = threading.Lock()
_ACTIVE_SESSIONS: dict[str, dict[str, Any]] = {}
_PROFILE_LAUNCH_LOCKS: dict[str, threading.Lock] = {}


def _kaggle_client(timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, follow_redirects=False)


def parse_kaggle_credentials(username: str, api_key: str | None) -> tuple[str, str]:
    return remote_gpu.parse_kaggle_json(username, api_key)


def _auth_kwargs(username: str, api_key: str) -> dict[str, Any]:
    key = (api_key or "").strip()
    user = (username or "").strip()
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if key.startswith("KGAT_"):
        headers["Authorization"] = f"Bearer {key}"
        return {"headers": headers}
    return {"auth": (user, key), "headers": headers}


def build_worker_script(
    *,
    callback_url: str,
    callback_secret: str,
    worker_token: str,
    repo_url: str = DEFAULT_REPO_URL,
    idle_minutes: int = 15,
    accelerator: str = "gpu_t4x2",
) -> str:
    """Sinh script Python tối ưu khởi động nhanh trên Kaggle GPU (T4 ×2) hoặc TPU VM."""
    clean_repo = (repo_url or "").strip()
    if not clean_repo.startswith("https://"):
        raise ValueError("repo_url phải bắt đầu bằng https://")
    clean_acc = remote_gpu.normalize_accelerator(accelerator)
    acc_cfg = remote_gpu.KAGGLE_ACCELERATORS[clean_acc]
    is_gpu = bool(acc_cfg["enable_gpu"])
    runner_cfg = json.dumps(
        {
            "callback_url": callback_url,
            "callback_secret": callback_secret,
            "worker_token": worker_token,
            "repo_url": clean_repo,
            "idle_minutes": int(idle_minutes),
            "accelerator": clean_acc,
            "is_gpu": is_gpu,
        },
        ensure_ascii=True,
    )
    return f'''# AutoClip VN Remote Worker launcher (fast boot, auto-generated)
import glob
import json
import os
import shutil
import subprocess
import sys

CFG = json.loads({runner_cfg!r})
REPO_DIR = "/kaggle/working/autoclip-vn"

def run(cmd: str) -> None:
    print(f"+ {{cmd}}", flush=True)
    subprocess.run(["bash", "-lc", cmd], check=True)

subprocess.run(["bash", "-lc", "nvidia-smi || true"])
miss = []
if not shutil.which("ffmpeg"):
    miss.append("ffmpeg")
if not shutil.which("ssh"):
    miss.append("openssh-client")
if miss:
    run("apt-get -qq update && apt-get -qq install -y " + " ".join(miss) + " >/dev/null || true")

if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", CFG["repo_url"], REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)

os.chdir(REPO_DIR)
mode_tag = "gpu" if CFG["is_gpu"] else "tpu"
marker = f".venv/.worker_ready_v3_{{mode_tag}}"

if not os.path.isfile(marker):
    os.environ.setdefault("UV_LINK_MODE", "copy")
    run('export PATH="$HOME/.local/bin:$PATH"; command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh')
    py_ok = sys.version_info[:2] in ((3, 11), (3, 12))
    py_spec = f'"{{sys.executable}}"' if py_ok else "3.12"
    run(f'export PATH="$HOME/.local/bin:$PATH"; [ -x .venv/bin/python ] || uv venv --python {{py_spec}} .venv')
    worker_pkgs = (
        '"fastapi>=0.165.0" "uvicorn[standard]>=0.55.0" "python-multipart>=0.0.34" '
        '"httpx>=0.27" "pydantic>=2.7" "typer>=0.12" "rich>=13.7" "python-dotenv>=1.0" '
        '"numpy>=1.26" "librosa>=0.10.2" "soundfile>=0.12" '
        '"ctranslate2<5,>=4.0" "huggingface-hub>=0.21" "tokenizers<1,>=0.13" "av>=11" "tqdm"'
    )
    ort_pkg = '"onnxruntime-gpu[cuda,cudnn]>=1.19,<1.24"' if CFG["is_gpu"] else '"onnxruntime>=1.19"'
    run(f'export PATH="$HOME/.local/bin:$PATH"; UV_LINK_MODE=copy uv pip install --python .venv/bin/python {{ort_pkg}} {{worker_pkgs}}')
    run('export PATH="$HOME/.local/bin:$PATH"; UV_LINK_MODE=copy uv pip install --python .venv/bin/python --no-deps "faster-whisper>=1.1.0" "swift-f0>=0.2" -e .')
    subprocess.run(
        [".venv/bin/python", "-c", "from autoclip_vn.analysis import onnx_ai; p = onnx_ai.ensure_mdx_vocal(download=True); print('MDX_READY:', p)"],
        check=True,
    )
    open(marker, "w").write("ok\\n")

nvidia_libs = [p for p in glob.glob(f"{{REPO_DIR}}/.venv/lib/python*/site-packages/nvidia/*/lib") if os.path.isdir(p)]
extra_libs = nvidia_libs + [p for p in ("/usr/local/cuda/lib64", "/usr/local/nvidia/lib64") if os.path.isdir(p)]

launch_worker = """
import json, os, sys, threading, time, urllib.request
import uvicorn
from autoclip_vn import gpu_worker

cfg = json.loads(sys.stdin.read())
os.environ["AUTOCLIP_WORKER_TOKEN"] = cfg["worker_token"]
os.environ["AUTOCLIP_DISABLE_REMOTE_GPU"] = "1"
os.environ["AUTOCLIP_WORKER_IDLE_MIN"] = str(cfg["idle_minutes"])
os.environ["AUTOCLIP_WORKER_ACCEL"] = str(cfg["accelerator"])
os.environ["AUTOCLIP_CACHE_WHISPER_CUDA"] = "1"
if not cfg.get("is_gpu"):
    n_cpu = str(min(16, max(4, os.cpu_count() or 8)))
    os.environ.setdefault("AUTOCLIP_CPU_THREADS", n_cpu)
    os.environ.setdefault("OMP_NUM_THREADS", n_cpu)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", n_cpu)
gpu_worker.start_idle_watchdog()

t_proc, public_url = gpu_worker.start_public_tunnel(8765)
dev, gpu_name = gpu_worker._detect_gpu_info()

server = uvicorn.Server(uvicorn.Config(gpu_worker.worker_app, host="0.0.0.0", port=8765, log_level="info"))
gpu_worker.register_runtime(server=server, tunnel_proc=t_proc)
th = threading.Thread(target=server.run, daemon=True)
th.start()

def _prewarm_models() -> None:
    try:
        from autoclip_vn.analysis import onnx_ai
        p = onnx_ai.ensure_mdx_vocal(download=True)
        if p:
            onnx_ai._session(p)
    except Exception:
        pass

threading.Thread(target=_prewarm_models, daemon=True).start()

healthy = False
for _ in range(60):
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8765/health",
            headers={{"Authorization": f"Bearer {{cfg['worker_token']}}"}},
        )
        with urllib.request.urlopen(req, timeout=2) as r:
            if r.status == 200:
                healthy = True
                break
    except Exception:
        time.sleep(0.5)

if not healthy:
    gpu_worker._stop_tunnel_proc(t_proc)
    raise SystemExit("Worker /health did not return 200 within 30s")

payload = json.dumps({{
    "secret": cfg["callback_secret"],
    "url": public_url,
    "device": dev,
    "gpu": gpu_name,
    "accelerator": cfg["accelerator"],
}}).encode("utf-8")

for attempt in range(5):
    try:
        cb = urllib.request.Request(
            cfg["callback_url"],
            data=payload,
            headers={{"Content-Type": "application/json"}},
            method="POST",
        )
        with urllib.request.urlopen(cb, timeout=10) as resp:
            print("Callback OK:", resp.status, flush=True)
            break
    except Exception as exc:
        print(f"Callback retry {{attempt + 1}}: {{exc}}", flush=True)
        time.sleep(2)

print("WORKER_URL=" + public_url, flush=True)
try:
    while th.is_alive():
        th.join(timeout=1.0)
finally:
    gpu_worker._stop_tunnel_proc(t_proc)
"""

run_env = dict(os.environ)
if extra_libs:
    prev_ld = run_env.get("LD_LIBRARY_PATH", "")
    run_env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([prev_ld] if prev_ld else []))

res = subprocess.run(
    [f"{{REPO_DIR}}/.venv/bin/python", "-u", "-c", launch_worker],
    input=json.dumps(CFG),
    text=True,
    env=run_env,
)
if res.returncode not in (0, -15, 143):
    raise SystemExit(res.returncode)
'''


def _extract_kaggle_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        msg = data.get("message") or data.get("error") or data.get("detail")
        if msg:
            return f"Kaggle API HTTP {resp.status_code}: {msg}"
    except Exception:
        pass
    return f"Kaggle API HTTP {resp.status_code}: {(resp.text or '').strip()[:240]}"


def push_worker_kernel(
    username: str,
    api_key: str,
    slug: str,
    script_text: str,
    *,
    title: str = "AutoClip VN GPU Worker",
    accelerator: str = "gpu_t4x2",
) -> dict[str, Any]:
    """Đẩy kernel script bật GPU (T4 ×2) hoặc TPU VM lên Kaggle qua REST API v1."""
    clean_user, clean_key = parse_kaggle_credentials(username, api_key)
    if not clean_user or not clean_key:
        raise ValueError("Thiếu Kaggle Username hoặc API Key/Token.")
    clean_acc = remote_gpu.normalize_accelerator(accelerator)
    acc_cfg = remote_gpu.KAGGLE_ACCELERATORS[clean_acc]
    full_slug = slug if "/" in slug else f"{clean_user}/{slug}"
    payload: dict[str, Any] = {
        "slug": full_slug,
        "newTitle": title,
        "text": script_text,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": bool(acc_cfg["enable_gpu"]),
        "enableTpu": bool(acc_cfg["enable_tpu"]),
        "machineShape": acc_cfg["machine_shape"],
        "enableInternet": True,
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": [],
    }
    kw = _auth_kwargs(clean_user, clean_key)
    with _kaggle_client(timeout=30.0) as client:
        resp = client.post(f"{KAGGLE_API_BASE}/kernels/push", json=payload, **kw)
        if resp.status_code == 400 and "machineShape" in payload:
            fallback_payload = {k: v for k, v in payload.items() if k != "machineShape"}
            resp = client.post(f"{KAGGLE_API_BASE}/kernels/push", json=fallback_payload, **kw)
    if resp.status_code >= 400:
        raise RuntimeError(_extract_kaggle_error(resp))
    data = resp.json() if resp.content else {}
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"Kaggle từ chối push kernel: {data.get('error')}")
    return dict(data) if isinstance(data, dict) else {"ok": True}


def get_kernel_status(username: str, api_key: str, slug: str) -> dict[str, Any]:
    """Kiểm tra trạng thái thực thi của Kaggle kernel qua REST API v1."""
    clean_user, clean_key = parse_kaggle_credentials(username, api_key)
    kernel_slug = slug.split("/", 1)[-1] if "/" in slug else slug
    kw = _auth_kwargs(clean_user, clean_key)
    with _kaggle_client(timeout=20.0) as client:
        resp = client.get(
            f"{KAGGLE_API_BASE}/kernels/status",
            params={"userName": clean_user, "kernelSlug": kernel_slug},
            **kw,
        )
    if resp.status_code >= 400:
        raise RuntimeError(_extract_kaggle_error(resp))
    return dict(resp.json() if resp.content else {})


def get_kernel_error_tail(username: str, api_key: str, slug: str) -> str:
    """Lấy dòng lỗi cuối từ /kernels/output khi kernel Kaggle dừng vì lỗi."""
    clean_user, clean_key = parse_kaggle_credentials(username, api_key)
    kernel_slug = slug.split("/", 1)[-1] if "/" in slug else slug
    kw = _auth_kwargs(clean_user, clean_key)
    try:
        with _kaggle_client(timeout=15.0) as client:
            resp = client.get(
                f"{KAGGLE_API_BASE}/kernels/output",
                params={"userName": clean_user, "kernelSlug": kernel_slug},
                **kw,
            )
        if resp.status_code >= 400 or not resp.content:
            return ""
        data = resp.json()
        entries = json.loads(data.get("log") or "[]")
        lines = [str(it.get("data") or "").strip() for it in entries if str(it.get("stream_name") or "") == "stderr"]
        err_lines = [ln for ln in lines if ln and not ln.startswith("[NbConvertApp]") and "SyntaxWarning" not in ln]
        return " | ".join(err_lines[-3:])[:260]
    except Exception:
        return ""


def _start_callback_server(
    profile_id: str,
    expected_secret: str,
    on_ready: Callable[[dict[str, Any]], None],
) -> tuple[ThreadingHTTPServer, int, threading.Event]:
    done = threading.Event()
    done_lock = threading.Lock()
    expected_path = f"/cb/{profile_id}"

    class _Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != expected_path:
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > 65536:
                self.send_response(400)
                self.end_headers()
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self.send_response(400)
                self.end_headers()
                return
            if not isinstance(body, dict):
                self.send_response(400)
                self.end_headers()
                return
            got_secret = str(body.get("secret") or "")
            if not hmac.compare_digest(got_secret.encode("utf-8"), expected_secret.encode("utf-8")):
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b'{"ok":false,"error":"forbidden"}')
                return
            with done_lock:
                if not done.is_set():
                    try:
                        on_ready(body)
                    except Exception:
                        self.send_response(422)
                        self.end_headers()
                        return
                    done.set()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port, done


def _get_profile_lock(profile_id: str) -> threading.Lock:
    with _SESSIONS_LOCK:
        lk = _PROFILE_LAUNCH_LOCKS.get(profile_id)
        if lk is None:
            lk = threading.Lock()
            _PROFILE_LAUNCH_LOCKS[profile_id] = lk
        return lk


def _cleanup_session(profile_id: str) -> None:
    from .. import gpu_worker

    with _SESSIONS_LOCK:
        sess = _ACTIVE_SESSIONS.pop(profile_id, None)
    if not sess:
        return
    cancel: threading.Event | None = sess.get("cancel")
    if cancel is not None:
        cancel.set()
    t_proc = sess.get("tunnel_proc")
    if t_proc is not None:
        try:
            gpu_worker._stop_tunnel_proc(t_proc)
        except Exception:
            pass
    srv = sess.get("server")
    if srv is not None:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass


def launch_kaggle_profile(
    profile_id: str,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Đẩy Worker kernel lên Kaggle, tự nhận link tunnel & tự bật profile ngay khi Kaggle sẵn sàng."""
    from .. import gpu_worker

    prof = remote_gpu.get_profile(profile_id)
    if prof is None:
        raise ValueError(f"Không tìm thấy profile GPU: {profile_id}")
    if str(prof.get("provider") or "kaggle") != "kaggle":
        raise ValueError("Chỉ hỗ trợ khởi động tự động cho profile Kaggle.")

    kuser = str(prof.get("kaggle_username") or "").strip()
    kkey = str(prof.get("kaggle_key") or "").strip()
    slug = str(prof.get("kernel_slug") or "autoclip-vn-gpu-worker").strip()
    accelerator = remote_gpu.normalize_accelerator(str(prof.get("accelerator") or "gpu_t4x2"))
    idle_minutes = remote_gpu.normalize_idle_minutes(prof.get("idle_minutes"))
    acc_cfg = remote_gpu.KAGGLE_ACCELERATORS[accelerator]
    if not kuser or not kkey:
        raise ValueError("Profile Kaggle chưa có Username hoặc API Key/Token.")

    with _get_profile_lock(profile_id):
        _cleanup_session(profile_id)
        remote_gpu.update_profile_runtime(
            profile_id,
            flush_before_stop=True,
            launch_state="pushing",
            launch_message=f"Đang mở tunnel nội bộ và gửi kernel ({acc_cfg['label']}) lên Kaggle…",
        )

        callback_secret = secrets.token_urlsafe(24)
        worker_token = secrets.token_urlsafe(24)
        cancel_ev = threading.Event()
        srv = None
        t_proc = None

        def _on_ready(payload: dict[str, Any]) -> None:
            if cancel_ev.is_set():
                raise RuntimeError("Session cancelled")
            w_url = remote_gpu._normalize_url(str(payload.get("url") or "").strip())
            if not w_url.startswith("https://"):
                raise ValueError("Invalid worker callback URL")
            gpu_name = str(payload.get("gpu") or payload.get("device") or acc_cfg["label"])
            now = int(time.time())
            remote_gpu.update_profile_runtime(
                profile_id,
                enable_and_activate=True,
                url=w_url,
                token=worker_token,
                last_ok=True,
                last_gpu=gpu_name,
                last_checked=now,
                last_error="",
                session_started_at=now,
                session_last_sync=now,
                session_quota_pool=acc_cfg["quota_pool"],
                last_idle_remaining_s=(idle_minutes * 60 if idle_minutes > 0 else None),
                last_uptime_s=0,
                last_requests_handled=0,
                launch_state="ready",
                launch_message=f"Đã kết nối {gpu_name}",
            )

        try:
            srv, port, done_ev = _start_callback_server(profile_id, callback_secret, _on_ready)
            t_proc, cb_public_url = gpu_worker.start_public_tunnel(port)
            cb_url = f"{cb_public_url.rstrip('/')}/cb/{profile_id}"
            script_text = build_worker_script(
                callback_url=cb_url,
                callback_secret=callback_secret,
                worker_token=worker_token,
                repo_url=repo_url,
                idle_minutes=idle_minutes,
                accelerator=accelerator,
            )
            push_res = push_worker_kernel(kuser, kkey, slug, script_text, accelerator=accelerator)
        except Exception as exc:
            cancel_ev.set()
            if t_proc is not None:
                try:
                    gpu_worker._stop_tunnel_proc(t_proc)
                except Exception:
                    pass
            if srv is not None:
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception:
                    pass
            remote_gpu.update_profile_runtime(
                profile_id,
                launch_state="error",
                launch_message=str(exc),
            )
            raise

        with _SESSIONS_LOCK:
            _ACTIVE_SESSIONS[profile_id] = {
                "server": srv,
                "tunnel_proc": t_proc,
                "cancel": cancel_ev,
            }

        ref_msg = str(push_res.get("ref") or f"{kuser}/{slug}")
        state_after = remote_gpu.update_profile_runtime(
            profile_id,
            launch_state="queued",
            launch_message=f"Đã đẩy {ref_msg}, đang chờ Kaggle cấp GPU & cài đặt (1–3 phút)…",
        )

        def _watch() -> None:
            deadline = time.monotonic() + timeout_s
            last_status = ""
            try:
                while not cancel_ev.is_set() and not done_ev.is_set() and time.monotonic() < deadline:
                    done_ev.wait(timeout=5.0)
                    if done_ev.is_set() or cancel_ev.is_set():
                        break
                    try:
                        st = get_kernel_status(kuser, kkey, slug)
                        kstatus = str(st.get("status") or "").lower()
                        if done_ev.is_set() or cancel_ev.is_set():
                            break
                        if kstatus and kstatus != last_status:
                            last_status = kstatus
                            if kstatus == "running":
                                remote_gpu.update_profile_runtime(
                                    profile_id,
                                    launch_state="running",
                                    launch_message="Kaggle đang cài thư viện & mở GPU Worker…",
                                )
                            elif kstatus == "complete":
                                done_ev.wait(timeout=3.0)
                                if done_ev.is_set() or cancel_ev.is_set():
                                    break
                                remote_gpu.update_profile_runtime(
                                    profile_id,
                                    launch_state="error",
                                    launch_message="Kernel đã kết thúc trên Kaggle trước khi Worker kết nối.",
                                )
                                return
                            elif kstatus in ("error", "cancelled", "cancel_acknowledged"):
                                fail = str(st.get("failureMessage") or "").strip()
                                if not fail and kstatus == "error":
                                    fail = get_kernel_error_tail(kuser, kkey, slug)
                                fail = fail or str(st.get("status") or "Kernel gặp lỗi trên Kaggle")
                                if done_ev.is_set() or cancel_ev.is_set():
                                    break
                                remote_gpu.update_profile_runtime(
                                    profile_id,
                                    launch_state="error",
                                    launch_message=fail,
                                )
                                return
                    except Exception:
                        pass
                if not done_ev.is_set() and not cancel_ev.is_set():
                    remote_gpu.update_profile_runtime(
                        profile_id,
                        launch_state="error",
                        launch_message=f"Quá thời gian chờ ({int(timeout_s)}s) Kaggle trả kết nối Worker.",
                    )
            finally:
                _cleanup_session(profile_id)

        threading.Thread(target=_watch, daemon=True).start()
        return state_after


def stop_kaggle_profile(profile_id: str) -> dict[str, Any]:
    """Dừng phiên launcher đang chờ và gửi lệnh tắt GPU Worker đang chạy trên Kaggle."""
    _cleanup_session(profile_id)
    return remote_gpu.stop_profile_worker(profile_id)

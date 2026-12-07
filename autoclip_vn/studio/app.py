"""API + giao diện web (FastAPI). Chạy: autoclip-vn serve"""

from __future__ import annotations

import hashlib
import asyncio
import hmac
import ipaddress
import json
import math
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import uuid
from urllib.parse import urlparse
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, ValidationError

from .. import ai_usage, aspects, brand_kit, doctor, editing, notcao_edit, pipeline, proxy, render_chunks
from .. import settings, webhooks
from ..cachefs import LockBusy, plan_lock
from ..config import ROOT
from ..editing import EditError, plan_to_doc
from ..models import CAPTION_STYLES, EditPlan
from . import db, drafts, jobs_service
from .jobs_service import (
    JobValidationError,
    check_remote_source as _check_remote_source,
    create_jobs_payload as _service_create_jobs_payload,
)
from ..concepts import registry
from .validate import (check_renderable, clean_edits, clean_export, clean_notcao_edits,
                       clean_notcao_state, clean_ratios, clean_state)
from .worker import Worker, auto_max_jobs, max_jobs
from ..discover import service as discover_service, store as discover_store
from ..discover.rank import Filters, MAX_DUR, MAX_DUR_LONG, MIN_DUR, PER_QUERY, VALID_CONTENT_TYPES
from ..discover.search import Searcher, YtDlpSearcher
from ..publish import (
    PublishError,
    approve_post,
    build_export_pack,
    clear_secret,
    connector_status,
    create_post,
    delete_post,
    get_post,
    list_posts,
    publish_post,
    save_secret,
    stats_summary,
)
from ..publish.service import PublishConflictError, update_post_fields
from ..integrations import (
    GoogleAuthError,
    SheetsError,
    TelegramApiError,
    google_oauth,
    integration_manager,
    scheduler,
    sheets_logger,
    telegram_bot,
)

STATIC = Path(__file__).parent / "static"
worker = Worker()
_shutting_down = threading.Event()
LIBRARY_KINDS = ["chorus", "single", "notcao"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    _shutting_down.clear()
    worker.start()
    try:
        yield
    finally:
        _shutting_down.set()
        worker.stop()


app = FastAPI(title="autoclip-vn studio", lifespan=lifespan)


OPEN_PATHS = ("/", "/api/login", "/api/auth", "/api/health", "/api/integrations/google/callback", "/favicon.ico")
_fails: dict[str, list[float]] = {}
_fails_lock = threading.Lock()


def _digest(token: str) -> str:
    """Cookie chỉ chứa băm ASCII của mã (token có dấu tiếng Việt vẫn đặt cookie được, và cookie không lộ mã)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _cookie_name(request: Request) -> str:
    return f"ac_{request.url.port or (443 if request.url.scheme == 'https' else 80)}"  # cô lập theo cổng


def _authorized(request: Request, token: str) -> bool:
    ck = request.cookies.get(_cookie_name(request), "")
    bearer = request.headers.get("authorization", "").removeprefix("Bearer ")
    return (hmac.compare_digest(ck.encode(), _digest(token).encode())
            or hmac.compare_digest(bearer.encode("utf-8"), token.encode("utf-8")))


def _parse_host_header(raw_host: str) -> tuple[str, str] | None:
    """Kiểm tra và tách (hostname, netloc) từ Host header; trả None nếu giả mạo hoặc sai cú pháp."""
    if not isinstance(raw_host, str):
        return None
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F or c in ("@", "/", "\\", "?", "#") for c in raw_host):
        return None
    if not raw_host:
        return "", ""
    try:
        parsed = urlparse("//" + raw_host)
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError:
        return None
    if not hostname or parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path or parsed.params or parsed.query or parsed.fragment:
        return None
    return hostname.lower(), raw_host.lower()


def _parse_allow_hosts(raw: str) -> set[str]:
    """Đọc AUTOCLIP_ALLOW_HOSTS: tách theo dấu phẩy, chữ thường, loại bỏ '*' và ':port'."""
    out: set[str] = set()
    for part in raw.split(","):
        item = part.strip().lower().replace("*", "")
        if not item:
            continue
        bare = item.strip("[]")
        try:
            ipaddress.ip_address(bare)
            out.add(bare)
            continue
        except ValueError:
            pass
        try:
            p = urlparse("//" + item)
            h = (p.hostname or "").strip().lower()
        except ValueError:
            h = ""
        if h:
            out.add(h)
    return out


@app.middleware("http")
async def guard(request: Request, call_next):
    raw_host = request.headers.get("host", "")
    parsed_host = _parse_host_header(raw_host)
    if parsed_host is None:
        return JSONResponse({"detail": "Host không hợp lệ"}, status_code=400)
    host, host_netloc = parsed_host

    bind = os.getenv("AUTOCLIP_BIND", "").strip()
    is_loopback_bind = bind in ("127.0.0.1", "localhost", "::1")
    raw_allow = os.getenv("AUTOCLIP_ALLOW_HOSTS", "")
    # Chống DNS rebinding: kích hoạt allowlist khi bind loopback HOẶC AUTOCLIP_ALLOW_HOSTS khác rỗng.
    if is_loopback_bind or raw_allow.strip():
        allowed = _parse_allow_hosts(raw_allow)
        if is_loopback_bind:
            allowed |= {"localhost", "127.0.0.1", "::1"}
        if not host or host not in allowed:
            return JSONResponse({"detail": "Host không hợp lệ"}, status_code=403)

    # Chống CSRF: yêu cầu thay đổi dữ liệu phải cùng origin (không phân biệt hoa/thường).
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin is not None:
            try:
                origin_netloc = urlparse(origin).netloc.lower()
            except ValueError:
                origin_netloc = ""
            if not origin_netloc or origin_netloc != host_netloc:
                return JSONResponse({"detail": "Origin không hợp lệ"}, status_code=403)

    path = request.url.path
    # Không gọi request.body()/stream() trong guard(): chuyển thẳng vào route để giới hạn stream 256 KiB & auth 4 trạng thái.
    if request.method == "POST" and path == "/api/webhooks/trigger":
        return await call_next(request)

    cfg = settings.load()
    token = cfg["access_token"]
    if token and path not in OPEN_PATHS and not path.startswith("/static/") and not _authorized(request, token):
        return JSONResponse({"detail": "Cần đăng nhập"}, status_code=401)
    return await call_next(request)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


class Login(BaseModel):
    token: str


@app.post("/api/login")
def login(body: Login, request: Request):
    token = settings.load()["access_token"]
    ip = request.client.host if request.client else "?"
    now = time.time()
    with _fails_lock:
        recent = [t for t in _fails.get(ip, []) if now - t < 60]
        _fails[ip] = recent
        if len(recent) >= 5:
            raise HTTPException(429, "Thử sai quá nhiều lần, đợi 1 phút")
    if token and not hmac.compare_digest(_digest(body.token).encode(), _digest(token).encode()):
        with _fails_lock:
            _fails[ip].append(now)
        raise HTTPException(401, "Sai mã truy cập")
    r = JSONResponse({"ok": True})
    r.set_cookie(_cookie_name(request), _digest(body.token), httponly=True, samesite="strict",
                 secure=request.url.scheme == "https", max_age=30 * 86400)
    return r


@app.get("/api/auth")
def auth_state(request: Request):
    token = settings.load()["access_token"]
    return {"required": bool(token), "settings_corrupt": settings.corrupt()}


@app.get("/api/health")
def health():
    return {"ok": True}


# ---------- Cài đặt / hệ thống ----------
@app.get("/api/settings")
def get_settings():
    return settings.public()


@app.put("/api/settings")
def put_settings(patch: dict):
    try:
        saved = settings.public(settings.save(patch))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    integration_manager.sync_with_settings()
    return saved


@app.get("/api/doctor")
def api_doctor():
    return doctor.run_doctor()


@app.get("/api/usage/ai")
def api_ai_usage(days: int = 30):
    return ai_usage.summarize_usage(days=days)


class BrandKitsIn(BaseModel):
    brand_kits: list[dict]
    active_brand_kit: str = ""


@app.get("/api/brand-kits")
def api_brand_kits_get():
    cfg = settings.load()
    return {
        "active_brand_kit": cfg.get("active_brand_kit", ""),
        "brand_kits": cfg.get("brand_kits", []),
        "defaults": brand_kit.default_brand_kits(),
        "styles": list(CAPTION_STYLES),
    }


@app.put("/api/brand-kits")
def api_brand_kits_put(body: BrandKitsIn):
    try:
        saved = settings.save({
            "brand_kits": body.brand_kits,
            "active_brand_kit": body.active_brand_kit,
        })
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {
        "ok": True,
        "active_brand_kit": saved.get("active_brand_kit", ""),
        "brand_kits": saved.get("brand_kits", []),
    }


@app.delete("/api/brand-kits/{kit_id}")
def api_brand_kits_delete(kit_id: str):
    cfg = settings.load()
    kits = list(cfg.get("brand_kits") or [])
    remaining = [k for k in kits if not (isinstance(k, dict) and k.get("id") == kit_id)]
    if len(remaining) == len(kits):
        raise HTTPException(404, f"Không tìm thấy Brand Kit: {kit_id}")
    active = cfg.get("active_brand_kit", "")
    if active == kit_id:
        active = ""
    saved = settings.save({"brand_kits": remaining, "active_brand_kit": active})
    return {
        "ok": True,
        "active_brand_kit": saved.get("active_brand_kit", ""),
        "brand_kits": saved.get("brand_kits", []),
    }


@app.post("/api/settings/test-llm")
def test_llm():
    c = settings.load()["llm"]
    if not (c["base_url"] and c["api_key"] and c["model"]):
        raise HTTPException(400, "Chưa điền đủ base URL / API key / model")
    extra_secrets = (str(c.get("api_key") or ""),)
    t0 = time.time()
    try:
        r = httpx.post(f"{str(c['base_url']).rstrip('/')}/chat/completions", timeout=60,
                       headers={"Authorization": f"Bearer {c['api_key']}"},
                       json={"model": c["model"], "max_tokens": 16,
                             "messages": [{"role": "user", "content": "Trả lời đúng một từ: ok"}]})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, webhooks.redact_all(f"Gọi LLM lỗi: {e}", extra=extra_secrets)) from e
    return {"ok": True, "reply": webhooks.redact_all(text.strip()[:80], extra=extra_secrets),
            "seconds": round(time.time() - t0, 2)}


@app.post("/api/settings/test-stt")
def test_stt():
    import io
    import wave

    c = settings.load()["stt"]
    if c.get("provider") != "api":
        return {
            "ok": True,
            "provider": "local",
            "model": c.get("local_model") or "medium",
            "seconds": 0.0,
            "message": "Đang dùng faster-whisper (máy / Remote GPU).",
        }
    if not (c.get("base_url") and c.get("api_key") and c["model"]):
        raise HTTPException(400, "Chưa điền đủ Địa chỉ API / API Key / Model STT")
    extra_secrets = (str(c.get("api_key") or ""),)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 6400)
    form_data = {"model": c["model"]}
    lang = str(c.get("language") or "").strip()
    if lang and lang.lower() != "auto":
        form_data["language"] = lang
    t0 = time.time()
    try:
        r = httpx.post(
            f"{str(c['base_url']).rstrip('/')}/audio/transcriptions",
            timeout=30.0,
            follow_redirects=False,
            headers={"Authorization": f"Bearer {c['api_key']}"},
            files={"file": ("ping.wav", buf.getvalue(), "audio/wav")},
            data=form_data,
        )
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, webhooks.redact_all(f"Gọi STT API lỗi: {e}", extra=extra_secrets)) from e
    return {"ok": True, "provider": "api", "model": c["model"], "seconds": round(time.time() - t0, 2)}


@app.post("/api/tts/test")
def test_tts():
    import tempfile
    from .. import tts

    cfg = settings.load()["tts"]
    with tempfile.TemporaryDirectory(prefix=".tts-test-") as td:
        res = tts.synthesize("Xin chào", "vi", Path(td), cfg)
    if res.wav is None:
        return {"ok": False, "provider": res.provider, "seconds": 0.0,
                "error": "; ".join(res.warnings) or "Lồng tiếng thất bại"}
    return {"ok": True, "provider": res.provider, "seconds": res.seconds}


@app.get("/api/music")
def list_music():
    from .. import musiclib

    mdir = str((settings.load().get("music") or {}).get("dir") or "").strip()
    if not mdir:
        return {"dir": "", "tracks": [], "rejected": []}
    res = musiclib.scan(mdir)
    return {
        "dir": mdir,
        "tracks": [
            {"file": t.path.name, "title": t.title, "artist": t.artist, "license": t.license,
             "source_url": t.source_url, "attribution": t.attribution, "duration": t.duration}
            for t in res.tracks
        ],
        "rejected": [{"file": f, "reason": r} for f, r in res.rejected],
    }


@app.get("/api/addons")
def api_list_addons():
    from . import addons

    return {"addons": addons.list_addons()}


@app.post("/api/addons/{addon_id}/install")
async def api_install_addon(addon_id: str):
    from . import addons

    if addon_id not in addons.ADDONS:
        raise HTTPException(404, f"Không tìm thấy gói mở rộng: {addon_id}")
    try:
        res = await asyncio.to_thread(addons.install_addon, addon_id)
    except RuntimeError as exc:
        code = 409 if "Đang xử lý gói" in str(exc) else 500
        raise HTTPException(code, str(exc)) from exc
    return res


@app.post("/api/addons/{addon_id}/uninstall")
async def api_uninstall_addon(addon_id: str):
    from . import addons

    if addon_id not in addons.ADDONS:
        raise HTTPException(404, f"Không tìm thấy gói mở rộng: {addon_id}")
    try:
        res = await asyncio.to_thread(addons.uninstall_addon, addon_id)
    except RuntimeError as exc:
        code = 409 if "Đang xử lý gói" in str(exc) else 500
        raise HTTPException(code, str(exc)) from exc
    return res


@app.get("/api/system")
def system():
    import importlib.util as iu
    import subprocess

    from ..analysis import onnx_ai
    from ..config import torch_device
    from ..media import has_encoder

    st = onnx_ai.models_status()
    info = {
        "cpu_cores": __import__("os").cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "nvenc": has_encoder("h264_nvenc") if shutil.which("ffmpeg") else False,
        "device_active": torch_device(),
        "cuda": False,
        "gpu": "",
        "torch": "",
        "demucs": iu.find_spec("demucs") is not None,
        "crepe": iu.find_spec("torchcrepe") is not None,
        "onnx": st["onnx"],
        "onnx_gpu": st["onnx_gpu"],
        "mdx_onnx": st["mdx_vocal"]["exists"],
        "fcpe_onnx": st["fcpe_onnx"]["exists"],
        "swift_f0": st["swift_f0"],
    }
    try:
        import torch

        info.update(
            torch=torch.__version__,
            cuda=torch.cuda.is_available(),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        )
    except ImportError:
        pass
    if not info["cuda"] and info["onnx_gpu"]:
        info["cuda"] = True
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=2,
                ).strip()
                if out:
                    info["gpu"] = out.splitlines()[0].strip()
            except Exception:  # noqa: BLE001
                pass
    disk_free_gb = 0.0
    from .. import config as _cfg

    for candidate in (_out_root(), _cfg.WORK_DIR, settings.DATA, ROOT):
        if Path(candidate).exists():
            try:
                disk_free_gb = round(shutil.disk_usage(candidate).free / 1e9, 1)
                break
            except OSError:
                continue
    info["disk_free_gb"] = disk_free_gb
    return info


# ---------- Remote GPU Profiles (Kaggle / Colab / Server) ----------
_ALLOWED_NOTEBOOKS = {"kaggle_gpu_worker.ipynb", "kaggle_studio.ipynb", "modal_gpu_worker.py"}


class RemoteGpuConfigIn(BaseModel):
    enabled: bool | None = None
    active_id: str | None = None


class RemoteGpuProfileIn(BaseModel):
    id: str = ""
    name: str
    provider: str = "kaggle"
    url: str = ""
    token: str | None = None
    note: str = ""
    activate: bool = True
    kaggle_username: str = ""
    kaggle_key: str | None = None
    kernel_slug: str = "autoclip-vn-gpu-worker"
    modal_token_id: str | None = None
    modal_token_secret: str | None = None
    modal_app_name: str = "autoclip-vn-gpu-worker"
    accelerator: str = "gpu_t4x2"
    idle_minutes: int = 15


class RemoteGpuTestIn(BaseModel):
    id: str | None = None
    url: str | None = None
    token: str | None = None


@app.get("/api/remote-gpu")
def get_remote_gpu():
    from ..analysis import modal_api, remote_gpu

    st = remote_gpu.public_state()
    st["accelerators"] = list(remote_gpu.KAGGLE_ACCELERATORS.values())
    st["modal_accelerators"] = list(remote_gpu.MODAL_ACCELERATORS.values())
    st["modal_sdk_installed"] = modal_api.is_modal_installed()
    return st


@app.put("/api/remote-gpu/config")
def update_remote_gpu_config(body: RemoteGpuConfigIn):
    from ..analysis import remote_gpu

    try:
        return remote_gpu.set_config(enabled=body.enabled, active_id=body.active_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/remote-gpu/profiles")
def upsert_remote_gpu_profile(body: RemoteGpuProfileIn):
    from ..analysis import remote_gpu

    try:
        return remote_gpu.upsert_profile(
            name=body.name,
            url=body.url,
            provider=body.provider,
            token=body.token,
            note=body.note,
            profile_id=body.id or None,
            activate=body.activate,
            kaggle_username=body.kaggle_username,
            kaggle_key=body.kaggle_key,
            kernel_slug=body.kernel_slug,
            modal_token_id=body.modal_token_id,
            modal_token_secret=body.modal_token_secret,
            modal_app_name=body.modal_app_name,
            accelerator=body.accelerator,
            idle_minutes=body.idle_minutes,
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.delete("/api/remote-gpu/profiles/{pid}")
def delete_remote_gpu_profile(pid: str):
    from ..analysis import remote_gpu

    try:
        return remote_gpu.delete_profile(pid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/api/remote-gpu/test")
def test_remote_gpu_profile(body: RemoteGpuTestIn):
    from ..analysis import remote_gpu

    return remote_gpu.test_profile(body.id, url=body.url, token=body.token)


@app.post("/api/remote-gpu/kaggle/start/{pid}")
def start_kaggle_gpu_worker(pid: str):
    from ..analysis import kaggle_api

    try:
        return kaggle_api.launch_kaggle_profile(pid)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@app.post("/api/remote-gpu/kaggle/stop/{pid}")
def stop_kaggle_gpu_worker(pid: str):
    from ..analysis import kaggle_api

    try:
        return kaggle_api.stop_kaggle_profile(pid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(502, str(e)) from e


class ModalVerifyIn(BaseModel):
    id: str | None = None
    modal_token_id: str | None = None
    modal_token_secret: str | None = None


@app.post("/api/remote-gpu/modal/install-sdk")
def install_modal_sdk():
    from ..analysis import modal_api

    try:
        return modal_api.install_modal_sdk()
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@app.post("/api/remote-gpu/modal/verify-token")
def verify_modal_token(body: ModalVerifyIn):
    from ..analysis import modal_api

    try:
        return modal_api.verify_modal_token(
            body.modal_token_id,
            body.modal_token_secret,
            profile_id=body.id,
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@app.post("/api/remote-gpu/modal/start/{pid}")
def start_modal_gpu_worker(pid: str):
    from ..analysis import modal_api

    try:
        return modal_api.launch_modal_profile(pid)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@app.post("/api/remote-gpu/modal/stop/{pid}")
def stop_modal_gpu_worker(pid: str):
    from ..analysis import modal_api

    try:
        return modal_api.stop_modal_profile(pid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@app.post("/api/remote-gpu/usage/reset/{pid}")
def reset_remote_gpu_usage(pid: str):
    from ..analysis import remote_gpu

    try:
        return remote_gpu.reset_weekly_usage(pid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/api/notebooks/{name}")
def download_notebook(name: str):
    if name not in _ALLOWED_NOTEBOOKS:
        raise HTTPException(404, "Không tìm thấy notebook.")
    nb_path = ROOT / "notebooks" / name
    if not nb_path.is_file():
        raise HTTPException(404, "File notebook chưa sẵn sàng.")
    return FileResponse(nb_path, media_type="application/x-ipynb+json", filename=name)


# ---------- Job ----------
class JobIn(BaseModel):
    kind: str
    sources: list[str]
    options: dict = {}


@app.get("/api/concepts")
def concepts():
    return [registry.to_public(c) for c in registry.all_concepts()]


def _create_jobs_payload(
    kind: str,
    sources_raw: list[str],
    options: dict | None = None,
    *,
    restrict_remote_sources: bool = False,
) -> dict:
    try:
        return _service_create_jobs_payload(
            kind,
            sources_raw,
            options,
            restrict_remote_sources=restrict_remote_sources,
            source_validator=_check_remote_source if restrict_remote_sources else None,
        )
    except JobValidationError as e:
        raise HTTPException(e.status_code, str(e)) from e


@app.post("/api/jobs")
def create_jobs(body: JobIn):
    return _create_jobs_payload(body.kind, body.sources, body.options, restrict_remote_sources=False)


def _public(j: dict) -> dict:
    j = dict(j)
    j["elapsed"] = round((j["finished"] or time.time()) - j["started"], 1) if j.get("started") else 0
    if j.get("result") and j["status"] == "done":
        j["result"] = {
            k: v
            for k, v in j["result"].items()
            if k
            in (
                "timings",
                "qa",
                "peak",
                "hook",
                "layout",
                "file",
                "ratio",
                "files",
                "exports",
                "ready",
                "highest",
                "warnings",
                "window",
                "children",
                "candidates_count",
                "review_required",
                "fallback_source",
            )
        }
    return j


@app.get("/api/jobs")
def list_jobs(status: str = "", limit: int = 100):
    clamped = max(1, min(500, limit))
    return [_public(j) for j in db.list_jobs(status.split(",") if status else None, limit=clamped)]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: int):
    j = db.get(job_id)
    if not j:
        raise HTTPException(404, "Không có job")
    return _public(j)


class CandidateRenderIn(BaseModel):
    candidate_ids: list[int] | None = None
    overrides: dict[str, Any] | None = None


@app.get("/api/jobs/{job_id}/candidates")
def get_job_candidates(job_id: int):
    parent = db.get(job_id)
    if parent is None:
        raise HTTPException(404, "Không có job")
    result = parent.get("result")
    fallback_source = result.get("fallback_source", "") if isinstance(result, dict) else ""
    return {
        "parent_job_id": job_id,
        "candidates": db.list_clip_candidates_with_status(job_id),
        "fallback_source": str(fallback_source or ""),
    }


@app.post("/api/jobs/{job_id}/candidates/render")
def render_job_candidates(job_id: int, body: CandidateRenderIn):
    try:
        return jobs_service.render_clip_candidates(job_id, body.candidate_ids, body.overrides)
    except jobs_service.CandidateNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except jobs_service.CandidateConflictError as e:
        raise HTTPException(409, str(e)) from e
    except jobs_service.CandidateValidationError as e:
        raise HTTPException(422, str(e)) from e


_MAX_LOG_TAIL_BYTES = 512 * 1024
_LOG_CHUNK_BYTES = 32 * 1024


def _tail_log_lines(p: Path, tail: int, *, max_bytes: int = _MAX_LOG_TAIL_BYTES) -> list[str]:
    """Đọc tối đa `tail` dòng cuối bằng seek ngược từ cuối file (giới hạn `max_bytes`)."""
    if not p.is_file():
        return []
    with open(p, "rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        if pos <= 0:
            return []
        budget = min(pos, max_bytes)
        chunks: list[bytes] = []
        newlines = 0
        while pos > 0 and budget > 0:
            step = min(_LOG_CHUNK_BYTES, pos, budget)
            pos -= step
            budget -= step
            f.seek(pos, os.SEEK_SET)
            buf = f.read(step)
            chunks.append(buf)
            newlines += buf.count(b"\n")
            if newlines > tail:
                break
    raw = b"".join(reversed(chunks))
    if pos > 0:
        nl = raw.find(b"\n")
        if nl != -1:
            raw = raw[nl + 1:]
    return raw.decode("utf-8", errors="replace").splitlines()[-tail:]


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: int, tail: int = 200):
    tail = min(2000, max(1, tail))
    p = db.log_path(job_id)
    return PlainTextResponse("\n".join(_tail_log_lines(p, tail)))


@app.get("/api/jobs/{job_id}/caption")
def job_caption(job_id: int):
    d = _project_dir(job_id)
    p = d / "caption.txt"
    if not p.is_file():
        raise HTTPException(404, "Không có caption.txt")
    return PlainTextResponse(p.read_text(encoding="utf-8", errors="replace"))


@app.get("/api/jobs/{job_id}/runs")
def job_runs(job_id: int):
    if not db.get(job_id):
        raise HTTPException(404, "Không có job")
    return db.list_runs(job_id)


# ---------- Sự kiện thời gian thực (SSE) ----------
SSE_POLL = 0.5
SSE_KEEPALIVE = 15.0
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}
_TERMINAL = ("done", "failed", "canceled")


def _snapshot(job_id: int | None) -> dict[int, dict]:
    jobs = [db.get(job_id)] if job_id is not None else db.list_job_snapshots(limit=200)
    out: dict[int, dict] = {}
    for j in jobs:
        if not j:
            continue
        jid = int(j["id"] if "id" in j else j["job"])
        out[jid] = {
            "job": jid,
            "kind": j["kind"],
            "status": j["status"],
            "stage": j["stage"],
            "progress": j["progress"],
        }
    return out


async def event_stream(request, job_id: int | None = None, poll: float = SSE_POLL, keepalive: float = SSE_KEEPALIVE):
    """Đọc DB mỗi `poll` giây trong luồng phụ; chỉ phát khi có thay đổi; `: keepalive` mỗi `keepalive` giây."""
    last = await asyncio.to_thread(_snapshot, job_id)
    yield ": connected\n\n"
    quiet = time.monotonic()
    while not (_shutting_down.is_set() or worker._stop.is_set() or await request.is_disconnected()):
        await asyncio.sleep(poll)
        if _shutting_down.is_set() or worker._stop.is_set() or await request.is_disconnected():
            return
        cur = await asyncio.to_thread(_snapshot, job_id)
        fired = False
        for jid, ev in cur.items():
            if last.get(jid) != ev:
                fired = True
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if job_id is not None and ev["status"] in _TERMINAL:
                    return
        last = cur
        now = time.monotonic()
        if fired:
            quiet = now
        elif now - quiet >= keepalive:
            quiet = now
            yield ": keepalive\n\n"


@app.get("/api/events")
async def events(request: Request):
    return StreamingResponse(event_stream(request), media_type="text/event-stream", headers=SSE_HEADERS)


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: int, request: Request):
    if not await asyncio.to_thread(db.get, job_id):
        raise HTTPException(404, "Không có job")
    return StreamingResponse(event_stream(request, job_id), media_type="text/event-stream", headers=SSE_HEADERS)


_lease_clients: dict[str, object] = {}


@app.get("/api/resources")
def resources():
    """Ngân sách/mức dùng/lease hiện tại. Không bao giờ lỗi khi thiếu NVML (gpu_mb=0, nvml=false)."""
    from ..sched import LeaseClient

    path = settings.DATA / "studio.db"
    db.conn()  # đảm bảo bảng tồn tại
    lc = _lease_clients.get(str(path))
    if lc is None:
        lc = _lease_clients[str(path)] = LeaseClient(path)
    try:
        u = lc.usage()  # type: ignore[attr-defined]
        b = lc._budget()  # type: ignore[attr-defined]
        budget = {k: getattr(b, k) for k in ("gpu_mb", "cpu_threads", "ram_mb", "net", "nvenc", "gpu_total_mb",
                                              "ram_total_mb")}
        nvml = b.gpu_total_mb > 0
        return {"budget": {**budget, "nvml": nvml}, "usage": u["held"], "leases": u["leases"],
                "waiting": u["waiting"], "max_jobs": max_jobs(), "auto_max_jobs": auto_max_jobs()}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Không đọc được tài nguyên: {type(e).__name__}") from e


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: int):
    return {"canceled": worker.cancel(job_id)}


@app.post("/api/jobs/{job_id}/retry")
def retry(job_id: int):
    j = db.get(job_id)
    if not j:
        raise HTTPException(404)
    return {"id": db.create(j["kind"], j["source"], j["options"], out_dir=j["out_dir"], parent=j["parent"])}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: int, files: bool = False):
    j = db.get(job_id)
    if not j:
        raise HTTPException(404)
    if j["status"] == "running":
        raise HTTPException(409, "Job đang chạy, hãy huỷ trước")
    if j["out_dir"] and db.out_dir_busy(j["out_dir"], exclude=job_id):
        raise HTTPException(409, "Đang có job khác chạy trên dự án này")
    if files and j["out_dir"] and j["kind"] in LIBRARY_KINDS:
        d = Path(j["out_dir"]).resolve()
        if _out_root() in d.parents:
            shutil.rmtree(d, ignore_errors=True)
            drafts.purge(str(d))
    db.log_path(job_id).unlink(missing_ok=True)
    db.delete(job_id)
    return {"ok": True}


# ---------- Thư viện / chỉnh sửa ----------
def _out_root() -> Path:
    env_out = os.getenv("AUTOCLIP_OUT", "").strip()
    return Path(env_out).resolve() if env_out else (ROOT / "out").resolve()


def _in_out(d: Path) -> bool:
    return _out_root() in d.resolve().parents


@app.get("/api/library")
def library():
    seen, out = set(), []
    for j in db.list_jobs(["done"], LIBRARY_KINDS, limit=500):
        d = Path(j["out_dir"]) if j["out_dir"] else None
        if d is None or j["out_dir"] in seen or not _in_out(d) or not (d / "video.mp4").exists():
            continue
        seen.add(j["out_dir"])
        cap = (d / "caption.txt").read_text(encoding="utf-8", errors="replace").strip() if (d / "caption.txt").exists() else ""
        try:
            qa = json.loads((d / "qa.json").read_text(encoding="utf-8")) if (d / "qa.json").exists() else None
        except ValueError:
            qa = None
        ver = int((d / "video.mp4").stat().st_mtime)
        srts = sorted(p.name for p in d.glob("subs.*.srt"))
        res_meta = j.get("result") or {}
        out.append({"id": j["id"], "kind": j["kind"], "title": j["title"], "source": j["source"], "caption": cap,
                    "created": j["finished"], "version": ver, "editable": (d / "plan.json").exists(),
                    "notcao": _is_notcao(d),
                    "exports": sorted(p.name for p in d.glob("video_*.mp4")), "qa": qa,
                    "subtitle_tracks": srts, "music": res_meta.get("music"),
                    "disclosure": res_meta.get("disclosure")})
    return out


class TranslateIn(BaseModel):
    langs: str = ""
    burn: str = ""


@app.post("/api/jobs/{job_id}/translate")
def translate_job(job_id: int, body: TranslateIn):
    from .. import config, pipeline, render_chunks, subtrans

    d = _project_dir(job_id)
    plan_p = d / "plan.json"
    if not plan_p.is_file():
        raise HTTPException(409, "Dự án không có plan.json để dịch phụ đề")
    try:
        langs = subtrans.parse_langs(body.langs)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    burn = body.burn.strip().lower()
    if burn and burn not in set(langs) | {"vi"}:
        # Cho phép burn ngôn ngữ đã có sẵn trong plan.tracks
        existing = EditPlan.model_validate_json(plan_p.read_text(encoding="utf-8")).tracks
        if burn not in existing:
            raise HTTPException(422, f"Ngôn ngữ burn '{burn}' chưa nằm trong danh sách dịch")

    with pipeline.output_lock(d):
        plan = EditPlan.model_validate_json(plan_p.read_text(encoding="utf-8"))
        try:
            store, _ = render_chunks.store_for(plan)
        except Exception:  # noqa: BLE001
            store = None
        warnings: list[str] = []
        if langs:
            res_map = subtrans.translate_plan(plan, langs, "vi", config.llm_config(), cache=store)
            for lang, tr in res_map.items():
                warnings.extend(tr.warnings)
                if tr.lines is not None:
                    plan.tracks[lang] = tr.lines
        plan.burn_lang = "" if burn in ("", "vi") else burn
        with pipeline.plan_lock(d):
            from ..cachefs import atomic_replace

            data = plan.model_dump_json(indent=2).encode("utf-8")
            atomic_replace(plan_p, lambda tmp: tmp.write_bytes(data))
        tracks = subtrans.write_sidecars(plan, d)

    if burn:
        try:
            pipeline.rerender(d, {})
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Render lại với ngôn ngữ '{burn}' lỗi: {e}")
    return {"subtitle_tracks": tracks, "burn_lang": plan.burn_lang, "warnings": warnings}


def _project_dir(job_id: int) -> Path:
    j = db.get(job_id)
    if not j or not j["out_dir"]:
        raise HTTPException(404, "Không có dự án")
    d = Path(j["out_dir"]).resolve()
    if _out_root() not in d.parents:
        raise HTTPException(403)
    return d


@app.get("/api/projects/{job_id}/plan")
@app.get("/api/jobs/{job_id}/plan")
def get_plan(job_id: int):
    d = _project_dir(job_id)
    if not (d / "plan.json").exists():
        raise HTTPException(409, "Dự án này chưa hỗ trợ chỉnh tay (chỉ chạy lại)")
    try:
        plan = EditPlan.model_validate_json((d / "plan.json").read_text(encoding="utf-8", errors="replace"))
    except ValueError as e:
        raise HTTPException(409, "plan.json hỏng, không đọc được") from e
    return {
        "doc": editing.plan_to_doc(plan),
        "style": plan.style,
        "brand_kit_id": getattr(plan, "brand_kit_id", "") or "",
        "brand_kit_fp": plan.brand_kit_fp,
        "layout": plan.layout, "duration": plan.duration, "caption": plan.caption, "hashtags": plan.hashtags,
        "hook": plan.hook_card.model_dump() if plan.hook_card else None, "brand": plan.brand.model_dump(),
        "segments": [{"id": s.id, "title": s.title, "subtitle": s.subtitle, "start": s.window.start,
                      "end": s.window.end,
                      # xem nhanh trên proxy: vị trí crop (bám mặt) theo thời gian nguồn
                      "clips": [{"src_in": c.src_in, "src_out": c.src_out, "crop": c.crop.model_dump()}
                                for c in s.clips]} for s in plan.segments],
        "lines": [{"index": i, **l.model_dump()} for i, l in enumerate(plan.lines)],
        "lyrics_source": plan.lyrics_source,
    }


# ---------- Đo nốt cao ----------
def _is_notcao(d: Path) -> bool:
    return notcao_edit.path_of(d).is_file() and not (d / "plan.json").is_file()


def _need_notcao(job_id: int, d: Path) -> None:
    """Dự án Đo nốt cao tạo trước D3 (không có artifact): thông báo rõ thay vì lỗi thiếu plan."""
    j = db.get(job_id)
    if j and j["kind"] == "notcao" and not notcao_edit.path_of(d).is_file():
        raise HTTPException(409, notcao_edit.OLD_PROJECT)


def _load_notcao(d: Path) -> notcao_edit.NotcaoEdit:
    """Artifact đọc được và nguồn còn đó; không thì 409."""
    try:
        data = notcao_edit.load(d)
        notcao_edit.check_source(data)
    except EditError as e:
        raise HTTPException(409, str(e)) from e
    return data


def _check_notcao_edits(d: Path, edits: dict) -> None:
    """Thử áp chỉnh sửa trước khi xếp job, để lỗi cửa sổ/nốt trả về ngay (job kiểm lại lần nữa)."""
    data = _load_notcao(d)
    try:
        notcao_edit.apply_notcao_edits(data, edits)
    except EditError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/projects/{job_id}/notcao")
def get_notcao(job_id: int):
    d = _project_dir(job_id)
    _need_notcao(job_id, d)
    if not notcao_edit.path_of(d).is_file():
        raise HTTPException(409, "Dự án này không phải Đo nốt cao")
    try:
        return notcao_edit.public(notcao_edit.load(d))
    except EditError as e:
        raise HTTPException(409, str(e)) from e


@app.post("/api/projects/{job_id}/render")
def rerender(job_id: int, edits: dict):
    d = _project_dir(job_id)
    notcao = _is_notcao(d)
    if not notcao and not (d / "plan.json").exists():
        _need_notcao(job_id, d)
        raise HTTPException(409, "Không có plan.json")
    try:
        edits = dict(edits)
        extra = clean_ratios(edits.pop("aspects", []), "aspects", allow_empty=True)
        options = {"edits": (clean_notcao_edits if notcao else clean_edits)(edits)}
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if notcao:
        _check_notcao_edits(d, options["edits"])
    if extra:
        options["aspects"] = extra
    jid = db.create("rerender", f"project:{job_id}", options, out_dir=str(d), parent=job_id, title=d.name)
    return {"id": jid}


# ---------- Bản nháp, hoàn tác/làm lại ----------
MAX_LABEL = 120


def _fields(body: dict, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
    if missing := [k for k in required if k not in body]:
        raise HTTPException(422, f"Thiếu trường: {missing}")
    if extra := sorted(set(body) - set(required) - set(optional)):
        raise HTTPException(422, f"Trường không hợp lệ: {extra}")
    if "expect_rev" in body:
        rev = body["expect_rev"]
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise HTTPException(422, "expect_rev phải là số nguyên không âm")
    return body


def _checked_state(project: Path, state) -> dict:
    try:
        return (clean_notcao_state if _is_notcao(project) else clean_state)(state)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _view(job_id: int, project: Path) -> drafts.DraftView:
    """Trạng thái nháp hiện tại; lần đầu khởi tạo từ plan.json (Đo nốt cao: notcao_edit.json), file đó đổi từ ngoài
    thì đẩy thành snapshot mới."""
    notcao = _is_notcao(project)
    if not notcao and not (project / "plan.json").exists():
        _need_notcao(job_id, project)
    p = notcao_edit.path_of(project) if notcao else project / "plan.json"

    def read() -> drafts.DraftView:
        raw = p.read_bytes() if p.exists() else None

        def base() -> dict:
            if raw is None:
                raise HTTPException(409, "Dự án này chưa hỗ trợ chỉnh tay (không có plan.json)")
            if notcao:
                try:
                    return notcao_edit.notcao_to_doc(notcao_edit.parse(raw))
                except EditError as e:
                    raise HTTPException(409, str(e)) from e
            try:
                return plan_to_doc(EditPlan.model_validate_json(raw))
            except ValueError as e:
                raise HTTPException(409, "plan.json hỏng, không đọc được") from e

        return drafts.get_view(str(project), base, None if raw is None else drafts.plan_fp(raw))

    try:
        if not project.is_dir():
            return read()
        with plan_lock(project, shared=True):
            return read()
    except LockBusy as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _conflict(e: drafts.Conflict) -> JSONResponse:
    return JSONResponse({"detail": str(e), "current": asdict(e.current)}, status_code=409)


def _apply(op):
    """Chạy thao tác bản nháp, đổi lỗi thư viện thành mã HTTP."""
    try:
        return op()
    except drafts.Conflict as e:
        return _conflict(e)
    except drafts.NothingToDo as e:
        raise HTTPException(400, str(e)) from e
    except KeyError as e:
        raise HTTPException(404, "Không có bản nháp tên này") from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/projects/{job_id}/draft")
def get_draft(job_id: int):
    d = _project_dir(job_id)
    return {**asdict(_view(job_id, d)), "named": drafts.list_named(str(d))}


@app.put("/api/projects/{job_id}/draft")
def put_draft(job_id: int, body: dict):
    d = _project_dir(job_id)
    _fields(body, ("state", "expect_rev"), ("label",))
    label = body.get("label", "")
    if not isinstance(label, str) or len(label) > MAX_LABEL or (label and not label.isprintable()):
        raise HTTPException(422, f"label phải là chuỗi một dòng, tối đa {MAX_LABEL} ký tự")
    state = _checked_state(d, body["state"])
    _view(job_id, d)  # snapshot 0 = plan hiện tại, để hoàn tác được về bản gốc
    return _apply(lambda: asdict(drafts.push(str(d), state, body["expect_rev"], label)))


def _step(job_id: int, body: dict, move):
    d = _project_dir(job_id)
    _fields(body, ("expect_rev",))
    _view(job_id, d)
    return _apply(lambda: asdict(move(str(d), body["expect_rev"])))


@app.post("/api/projects/{job_id}/draft/undo")
def undo_draft(job_id: int, body: dict):
    return _step(job_id, body, drafts.undo)


@app.post("/api/projects/{job_id}/draft/redo")
def redo_draft(job_id: int, body: dict):
    return _step(job_id, body, drafts.redo)


@app.post("/api/projects/{job_id}/draft/render")
def render_draft(job_id: int, body: dict):
    d = _project_dir(job_id)
    _fields(body, ("expect_rev",))
    notcao = _is_notcao(d)
    if not notcao and not (d / "plan.json").exists():
        _need_notcao(job_id, d)
        raise HTTPException(409, "Không có plan.json")
    view = _view(job_id, d)
    if view.rev != body["expect_rev"]:
        return _conflict(drafts.Conflict(view))
    state = _checked_state(d, view.state)
    if notcao:
        _check_notcao_edits(d, {k: v for k, v in state.items() if k != "kind"})
    else:
        try:
            check_renderable(state)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
    jid = db.create("rerender", f"project:{job_id}", {"edits": state, "draft_rev": view.rev}, out_dir=str(d),
                    parent=job_id, title=d.name)
    return {"id": jid}


@app.get("/api/projects/{job_id}/drafts")
def list_drafts(job_id: int):
    return drafts.list_named(str(_project_dir(job_id)))


@app.post("/api/projects/{job_id}/drafts")
def save_draft(job_id: int, body: dict):
    d = _project_dir(job_id)
    _fields(body, ("name", "state"))
    state = _checked_state(d, body["state"])
    return _apply(lambda: (drafts.save_named(str(d), body["name"], state), {"ok": True})[1])


@app.delete("/api/projects/{job_id}/drafts")
def delete_draft(job_id: int, name: str):
    d = _project_dir(job_id)
    return _apply(lambda: (drafts.delete_named(str(d), name), {"ok": True})[1])


@app.post("/api/projects/{job_id}/drafts/{name}/load")
def load_draft(job_id: int, name: str, body: dict):
    d = _project_dir(job_id)
    _fields(body, ("expect_rev",))
    _view(job_id, d)
    return _apply(lambda: asdict(drafts.load_named(str(d), name, body["expect_rev"])))


# ---------- Xuất tỉ lệ khác, proxy xem thử ----------
PLAN_KINDS = ("chorus", "single")  # concept luôn có plan.json: thiếu là mất artifact, không dựng bản nền mờ thay


def _project_source(d: Path):
    """(plan, Store, vân tay) của dự án có plan.json; thiếu/hỏng plan hoặc nguồn đã dọn -> 409."""
    p = d / "plan.json"
    if not p.is_file():
        raise HTTPException(409, "Dự án này không có plan.json")
    try:
        plan = EditPlan.model_validate_json(p.read_bytes())
    except ValueError as e:
        raise HTTPException(409, "plan.json hỏng, hãy tạo lại video từ nguồn") from e
    try:
        store, fp = render_chunks.store_for(plan)
    except EditError as e:
        raise HTTPException(409, str(e)) from e
    return plan, store, fp


def _proxy_source(d: Path) -> tuple[Path, object, str]:
    """(nguồn, Store, vân tay) để dựng/phục vụ proxy: dự án Đo nốt cao lấy từ artifact, còn lại từ plan.json."""
    if _is_notcao(d):
        return proxy.notcao_source(_load_notcao(d))
    plan, store, fp = _project_source(d)
    return Path(plan.source_path), store, fp


@app.get("/api/aspects")
def aspect_table():
    return aspects.to_public()


@app.get("/api/projects/{job_id}/aspects")
def project_aspects(job_id: int):
    return pipeline.aspect_status(_project_dir(job_id))


@app.post("/api/projects/{job_id}/export")
def export(job_id: int, body: dict):
    d = _project_dir(job_id)
    try:
        ratios = clean_export(body)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if (d / "plan.json").is_file():
        _project_source(d)
    elif _is_notcao(d):
        _load_notcao(d)
    elif db.get(job_id)["kind"] in PLAN_KINDS:
        raise HTTPException(409, "Thiếu plan.json, hãy tạo lại video từ nguồn")
    elif not (d / "video.mp4").is_file():
        raise HTTPException(409, "Không còn video.mp4, hãy tạo lại video từ nguồn")
    jid = db.create("export", f"project:{job_id}", {"ratios": ratios}, out_dir=str(d), parent=job_id, title=d.name)
    return {"id": jid}


@app.post("/api/projects/{job_id}/proxy")
def make_proxy(job_id: int):
    d = _project_dir(job_id)
    source, store, fp = _proxy_source(d)
    if proxy.find(source, store, fp) is not None:
        return {"ready": True}
    try:
        proxy.check_source(source)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    with db._lock:  # hai yêu cầu cùng lúc chỉ xếp một job
        jid = db.pending_job("proxy", str(d)) or db.create("proxy", f"project:{job_id}", {}, out_dir=str(d),
                                                           parent=job_id, title=d.name)
    return {"id": jid}


_RANGE = re.compile(r"bytes=([0-9]{0,18})-([0-9]{0,18})")


def _range_ok(header: str, size: int) -> bool:
    """Chỉ nhận đúng MỘT khoảng `bytes=a-b`, `a-` hoặc `-n` có phần giao với file."""
    m = _RANGE.fullmatch(header.strip())
    if not m:
        return False
    start, end = m.groups()
    if start:
        return int(start) < size and (not end or int(end) >= int(start))
    return bool(end) and int(end) > 0 and size > 0


@app.get("/api/projects/{job_id}/proxy.mp4")
def proxy_file(job_id: int, request: Request):
    """Đường dẫn suy ra từ plan.json/notcao_edit.json của dự án; client không truyền được đường dẫn."""
    source, store, fp = _proxy_source(_project_dir(job_id))
    missing = HTTPException(404, "Chưa có proxy xem thử, hãy dựng trước")
    found = proxy.find(source, store, fp)
    if found is None:
        raise missing
    real = found.resolve()
    if store.root.resolve() not in real.parents:
        raise missing
    try:
        st = real.stat()
    except OSError as e:
        raise missing from e
    rng = request.headers.get("range")
    if rng is not None and not _range_ok(rng, st.st_size):
        return Response(status_code=416, headers={"Content-Range": f"bytes */{st.st_size}"})
    return FileResponse(real, media_type="video/mp4", stat_result=st, headers={"Cache-Control": "no-cache"})


@app.get("/files/{job_id}/{name}")
def files(job_id: int, name: str):
    d = _project_dir(job_id)
    if not re.fullmatch(r"[\w.\-]+", name):
        raise HTTPException(400)
    p = (d / name).resolve()
    if d not in p.parents or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "no-cache"})


MAX_UPLOAD = int(os.getenv("AUTOCLIP_MAX_UPLOAD_MB", "4096")) * 1024 * 1024
ALLOWED_SUB_EXT = {".srt", ".vtt"}
MAX_SUB_UPLOAD = 5 * 1024 * 1024


async def _save_uploaded_subtitle(file: UploadFile, upload_dir: Path, name: str, ext: str) -> dict:
    import pysubs2

    dest = upload_dir / f"{uuid.uuid4().hex[:8]}_{Path(name).stem[:60]}{ext}"
    chunks: list[bytes] = []
    size = 0
    while chunk := await file.read(1 << 20):
        size += len(chunk)
        if size > MAX_SUB_UPLOAD:
            raise HTTPException(413, "File phụ đề quá lớn")
        chunks.append(chunk)
    raw_bytes = b"".join(chunks)
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise HTTPException(422, "File phụ đề phải mã hoá UTF-8 hợp lệ") from e
    fmt = "vtt" if ext == ".vtt" else "srt"
    try:
        subs = pysubs2.SSAFile.from_string(text, format_=fmt)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"File phụ đề {ext} không hợp lệ: không thể phân tích cú pháp") from e
    if not subs.events or not any(ev.text.strip() for ev in subs.events):
        raise HTTPException(422, "File phụ đề không chứa câu thoại/dòng nội dung nào hợp lệ")
    try:
        dest.write_bytes(raw_bytes)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return {"path": str(dest), "kind": "sub"}


@app.post("/api/upload-subtitle")
async def upload_subtitle(file: UploadFile = File(...)):
    d = settings.DATA / "uploads"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = re.sub(r"[^\w.\-]+", "_", file.filename or "")
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_SUB_EXT:
        raise HTTPException(415, f"Chỉ hỗ trợ file phụ đề .srt / .vtt ({ext or 'không đuôi'})")
    return await _save_uploaded_subtitle(file, d, name, ext)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    from ..ingest import ALLOWED_EXT

    d = settings.DATA / "uploads"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = re.sub(r"[^\w.\-]+", "_", file.filename or "video.mp4")
    ext = Path(name).suffix.lower()
    if ext in ALLOWED_SUB_EXT:
        return await _save_uploaded_subtitle(file, d, name, ext)
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Định dạng không hỗ trợ ({ext or 'không đuôi'})")
    dest = d / f"{uuid.uuid4().hex[:8]}_{Path(name).stem[:60]}{ext}"
    size = 0
    try:
        with open(dest, "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "File quá lớn")
                f.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return {"path": str(dest), "kind": "media"}


# ---------- Tìm nguồn (D5) ----------
_ALLOWED_YT_HOSTS = frozenset({
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
})


def _searcher() -> Searcher:
    return YtDlpSearcher()


def _check_discover_url(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        raise HTTPException(422, "URL không được trống")
    if any(c.isspace() or ord(c) < 32 for c in s):
        raise HTTPException(422, "URL chứa ký tự không hợp lệ")
    p = urlparse(s)
    if p.scheme.lower() != "https" or not p.hostname:
        raise HTTPException(422, "Chỉ hỗ trợ liên kết https:// trên YouTube")
    host = p.hostname.lower()
    if host in ("localhost", "localhost.localdomain"):
        raise HTTPException(422, "Không cho phép địa chỉ nội bộ")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise HTTPException(422, "Không cho phép địa chỉ IP nội bộ")
    except ValueError:
        pass
    if host not in _ALLOWED_YT_HOSTS:
        raise HTTPException(422, "Chỉ hỗ trợ liên kết YouTube (youtube.com, youtu.be)")
    return s


def _clean_discover_filters(raw: dict | None, content_type: str | None = None) -> Filters:
    d = dict(raw or {})
    raw_ct = content_type if content_type is not None else d.get("content_type")
    if raw_ct is None or raw_ct == "":
        ct = "music"
    else:
        if not isinstance(raw_ct, str) or raw_ct.strip() not in VALID_CONTENT_TYPES:
            raise HTTPException(422, f"content_type phải thuộc {VALID_CONTENT_TYPES}")
        ct = raw_ct.strip()
    has_max_dur = "max_dur" in d and d["max_dur"] is not None
    default_max = MAX_DUR if ct == "music" else MAX_DUR_LONG
    try:
        min_dur = float(d.get("min_dur", MIN_DUR))
        max_dur = float(d["max_dur"]) if has_max_dur else float(default_max)
        min_views = int(d.get("min_views", 0))
        min_like = float(d.get("min_like_ratio", 0.0))
    except (TypeError, ValueError) as e:
        raise HTTPException(422, f"Bộ lọc không hợp lệ: {e}") from e
    if not (0 <= min_dur <= max_dur <= 14400):
        raise HTTPException(422, "Thời lượng lọc phải trong khoảng 0..14400s và min_dur <= max_dur")
    if min_views < 0 or not (0.0 <= min_like <= 1.0):
        raise HTTPException(422, "min_views >= 0 và min_like_ratio trong 0..1")
    lang = str(d.get("lang") or "").strip()[:16]
    if lang and not re.fullmatch(r"[A-Za-z0-9_-]{2,16}", lang):
        raise HTTPException(422, "Mã ngôn ngữ không hợp lệ")
    return Filters(
        min_dur=min_dur,
        max_dur=max_dur,
        need_subs=bool(d.get("need_subs", False)),
        min_views=min_views,
        min_like_ratio=min_like,
        lang=lang,
        content_type=ct,  # type: ignore[arg-type]
    )


class DiscoverIn(BaseModel):
    topic: str | None = None
    url: str | None = None
    filters: dict | None = None
    content_type: str | None = None
    per_query: int = PER_QUERY
    max_items: int = 50


class DiscoverApproveIn(BaseModel):
    candidate_ids: list[int]
    kind: str = "chorus"
    options: dict = {}
    copyright_confirmed: bool | None = None


class DiscoverRejectIn(BaseModel):
    candidate_ids: list[int]


def _run_discover_payload(body: DiscoverIn) -> dict:
    has_topic = bool(body.topic and body.topic.strip())
    has_url = bool(body.url and body.url.strip())
    if has_topic == has_url:
        raise HTTPException(422, "Cần đúng một trong topic hoặc url")
    url = _check_discover_url(body.url) if has_url else None
    topic = body.topic.strip()[:200] if has_topic and body.topic else None
    flt = _clean_discover_filters(body.filters, content_type=body.content_type)
    if not (1 <= body.per_query <= 30) or not (1 <= body.max_items <= 200):
        raise HTTPException(422, "per_query trong 1..30 và max_items trong 1..200")
    try:
        return discover_service.discover(
            topic=topic,
            url=url,
            searcher=_searcher(),
            filters=flt,
            per_query=body.per_query,
            max_items=body.max_items,
            content_type=flt.content_type,
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/discover")
def api_discover(body: DiscoverIn):
    return _run_discover_payload(body)


@app.get("/api/discover")
def api_discover_list(limit: int = 30):
    return discover_store.list_discoveries(max(1, min(100, int(limit))))


@app.get("/api/discover/{did}")
def api_discover_get(did: int):
    row = discover_store.get_discovery(did)
    if row is None:
        raise HTTPException(404, "Không tìm thấy lần tìm nguồn")
    return row


@app.delete("/api/discover/{did}")
def api_discover_delete(did: int):
    if not discover_store.delete_discovery(did):
        raise HTTPException(404, "Không tìm thấy lần tìm nguồn")
    return {"ok": True}


@app.post("/api/discover/{did}/approve")
def api_discover_approve(did: int, body: DiscoverApproveIn):
    if body.copyright_confirmed is False:
        raise HTTPException(422, "Cần xác nhận bản quyền trước khi duyệt")
    if discover_store.get_discovery(did) is None:
        raise HTTPException(404, "Không tìm thấy lần tìm nguồn")
    try:
        return discover_service.approve(did, body.candidate_ids, body.kind, body.options)
    except KeyError as e:
        raise HTTPException(422, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/discover/{did}/reject")
def api_discover_reject(did: int, body: DiscoverRejectIn):
    if not body.candidate_ids:
        raise HTTPException(422, "Chưa chọn ứng viên để từ chối")
    if discover_store.get_discovery(did) is None:
        raise HTTPException(404, "Không tìm thấy lần tìm nguồn")
    return {"rejected": discover_service.reject(did, body.candidate_ids)}


# ---------- Hàng đợi đăng & gói xuất (D6) ----------
class PostCreateIn(BaseModel):
    job_id: int
    platform: str = "export"
    title: str = ""
    description: str = ""
    hashtags: list[str] | str | None = None
    scheduled_at: str | float | int | None = None
    category_id: str | None = None
    privacy_status: str | None = None


class PostPatchIn(BaseModel):
    title: str | None = None
    description: str | None = None
    hashtags: list[str] | str | None = None
    scheduled_at: str | float | int | None = None
    category_id: str | None = None
    privacy_status: str | None = None


class PostApproveIn(BaseModel):
    copyright_ack: bool = False


class ConnectorSecretIn(BaseModel):
    client_id: str | None = None
    client_secret: str | None = None
    refresh_token: str | None = None
    access_token: str | None = None
    open_id: str | None = None
    account_name: str | None = None


@app.get("/api/posts")
def api_posts_list(status: str = "", platform: str = "", limit: int = 100, due: bool = False):
    try:
        return list_posts(status=status, platform=platform, limit=limit, due=due)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _post_value_http_error(exc: ValueError, *, missing_is_404: bool = True) -> HTTPException:
    if isinstance(exc, PublishConflictError):
        return HTTPException(409, str(exc))
    msg = str(exc)
    if missing_is_404 and "Không tìm thấy" in msg:
        return HTTPException(404, msg)
    return HTTPException(422, msg)


@app.post("/api/posts")
def api_posts_create(body: PostCreateIn):
    kwargs: dict = {}
    if body.category_id is not None:
        kwargs["category_id"] = body.category_id
    if body.privacy_status is not None:
        kwargs["privacy_status"] = body.privacy_status
    try:
        return create_post(
            body.job_id,
            body.platform,
            title=body.title,
            description=body.description,
            hashtags=body.hashtags,
            scheduled_at=body.scheduled_at,
            **kwargs,
        )
    except ValueError as e:
        raise _post_value_http_error(e, missing_is_404=False) from e


@app.get("/api/posts/{pid}")
def api_posts_get(pid: int):
    p = get_post(pid)
    if p is None:
        raise HTTPException(404, "Không tìm thấy bài đăng")
    return p


@app.patch("/api/posts/{pid}")
def api_posts_patch(pid: int, body: PostPatchIn):
    fields = body.model_dump(exclude_unset=True)
    try:
        return update_post_fields(pid, **fields)
    except ValueError as e:
        raise _post_value_http_error(e) from e


@app.delete("/api/posts/{pid}")
def api_posts_delete(pid: int):
    try:
        deleted = delete_post(pid)
    except ValueError as e:
        raise _post_value_http_error(e) from e
    if not deleted:
        raise HTTPException(404, "Không tìm thấy bài đăng")
    return {"ok": True}


@app.post("/api/posts/{pid}/approve")
def api_posts_approve(pid: int, body: PostApproveIn):
    try:
        return approve_post(pid, copyright_ack=body.copyright_ack)
    except ValueError as e:
        raise _post_value_http_error(e) from e


@app.post("/api/posts/{pid}/export-pack")
def api_posts_export_pack(pid: int):
    try:
        pack = build_export_pack(pid)
    except ValueError as e:
        raise _post_value_http_error(e) from e
    return {"post_id": pid, "file": pack.name, "download_url": f"/api/posts/{pid}/export-pack"}


@app.get("/api/posts/{pid}/export-pack")
def api_posts_export_pack_download(pid: int):
    p = get_post(pid)
    if p is None:
        raise HTTPException(404, "Không tìm thấy bài đăng")
    exp = Path(p["export_path"]) if p.get("export_path") else None
    j = db.get(p["job_id"])
    proj = Path(j["out_dir"]).resolve() if j and j.get("out_dir") else None
    if not exp or not proj:
        raise HTTPException(404, "Chưa đóng gói export pack cho bài đăng này")
    real = exp.resolve()
    if proj not in real.parents or not real.is_file():
        raise HTTPException(404, "File export pack không tồn tại")
    return FileResponse(real, media_type="application/zip", filename=real.name, headers={"Cache-Control": "no-cache"})


def _publish_post_http(post_id: int) -> dict:
    """Đăng bài và ánh xạ lỗi publish sang mã HTTP 404/409/422/502 dùng chung cho REST và webhook."""
    try:
        return publish_post(post_id)
    except PublishConflictError as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        msg = str(e)
        raise HTTPException(404 if "Không tìm thấy" in msg else 422, msg) from e
    except PublishError as e:
        raise HTTPException(502, str(e)) from e


@app.post("/api/posts/{pid}/publish")
def api_posts_publish(pid: int):
    return _publish_post_http(pid)


@app.get("/api/publish/connectors")
def api_publish_connectors():
    return connector_status()


@app.put("/api/publish/connectors/{platform}")
def api_publish_connector_save(platform: str, body: ConnectorSecretIn):
    try:
        return save_secret(platform, body.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.delete("/api/publish/connectors/{platform}")
def api_publish_connector_delete(platform: str):
    try:
        existed = clear_secret(platform)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if platform == "youtube":
        google_oauth.clear_token_cache()
        try:
            settings.save({"automation": {"google_sheets_enabled": False}})
            integration_manager.sync_with_settings()
        except Exception:  # noqa: BLE001
            pass
    return {"cleared": existed}


@app.get("/api/stats/summary")
def api_stats_summary():
    return stats_summary()


# ---------- Integrations (1-Click Google OAuth, Sheets, Telegram Bot, Scheduler) ----------
class GoogleStartIn(BaseModel):
    include_sheets: bool = True
    client_id: str | None = None
    client_secret: str | None = None


class SheetsTestIn(BaseModel):
    sheet_url_or_id: str | None = None
    sheet_id: str | None = None
    sheet_url: str | None = None


class TelegramConnectIn(BaseModel):
    bot_token: str


class SchedulerRunIn(BaseModel):
    task: Literal["publish_due", "daily_discover"]


def _integration_http_error(exc: Exception, *, default_status: int = 502, extra: tuple[str, ...] = ()) -> HTTPException:
    """Ánh xạ lỗi tích hợp sang HTTPException an toàn (che toàn bộ bí mật)."""
    raw_code = getattr(exc, "status_code", 0)
    if isinstance(exc, ValueError):
        status = 422
    elif isinstance(raw_code, int) and raw_code in (400, 401, 403, 404, 409, 422, 429):
        status = raw_code
    else:
        status = default_status
    return HTTPException(status, webhooks.redact_all(str(exc), extra=extra))


@app.get("/api/integrations/status")
def api_integrations_status():
    return {"google": google_oauth.google_status(), **integration_manager.status()}


@app.get("/api/integrations/google/status")
def api_integrations_google_status():
    return google_oauth.google_status()


@app.post("/api/integrations/google/start")
def api_integrations_google_start(request: Request, body: GoogleStartIn = Body(default_factory=GoogleStartIn)):
    try:
        redirect_uri = google_oauth.build_redirect_uri(request)
    except ValueError as e:
        raise HTTPException(400, webhooks.redact_all(str(e))) from e

    cid = (body.client_id or "").strip() or None
    csec = (body.client_secret or "").strip() if cid else None
    extra = tuple(x for x in (csec or "",) if x)
    try:
        res = google_oauth.start_oauth(
            redirect_uri,
            include_sheets=body.include_sheets,
            custom_client_id=cid,
            custom_client_secret=csec,
        )
    except (ValueError, GoogleAuthError) as e:
        raise _integration_http_error(e, default_status=422, extra=extra) from e
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500, extra=extra) from e
    return {**res, "redirect_uri": redirect_uri}


@app.get("/api/integrations/google/callback")
def api_integrations_google_callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    status_code, html_body, headers = google_oauth.handle_callback(code=code, state=state, error=error)
    if status_code == 200:
        integration_manager.sync_with_settings()
    return HTMLResponse(content=html_body, status_code=status_code, headers=headers)


@app.post("/api/integrations/google/disconnect")
def api_integrations_google_disconnect():
    try:
        existed = google_oauth.disconnect_google()
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500) from e
    integration_manager.sync_with_settings()
    return {"ok": True, "cleared": bool(existed), "google": google_oauth.google_status()}


@app.post("/api/integrations/google/sheets/create")
def api_integrations_google_sheets_create():
    try:
        res = sheets_logger.create_events_spreadsheet()
    except (SheetsError, ValueError) as e:
        raise _integration_http_error(e, default_status=502) from e
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500) from e
    integration_manager.sync_with_settings()
    return {**res, "ok": True}


@app.post("/api/integrations/google/sheets/test")
def api_integrations_google_sheets_test(body: SheetsTestIn = Body(default_factory=SheetsTestIn)):
    target = body.sheet_url_or_id or body.sheet_id or body.sheet_url
    try:
        return sheets_logger.test_sheets_connection(sheet_url_or_id=target)
    except (SheetsError, ValueError) as e:
        raise _integration_http_error(e, default_status=502) from e
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500) from e


@app.post("/api/integrations/telegram/connect")
def api_integrations_telegram_connect(body: TelegramConnectIn):
    extra = (body.bot_token,) if body.bot_token else ()
    try:
        res = telegram_bot.connect_bot(body.bot_token)
    except (ValueError, TelegramApiError) as e:
        raise _integration_http_error(e, default_status=502, extra=extra) from e
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500, extra=extra) from e
    integration_manager.sync_with_settings()
    return res


@app.post("/api/integrations/telegram/pair")
def api_integrations_telegram_pair():
    try:
        return telegram_bot.create_pairing_code()
    except TelegramApiError as e:
        raise _integration_http_error(e, default_status=400) from e
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500) from e


@app.post("/api/integrations/telegram/test")
def api_integrations_telegram_test():
    try:
        return telegram_bot.send_test_message()
    except TelegramApiError as e:
        raise _integration_http_error(e, default_status=502) from e
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500) from e


@app.post("/api/integrations/telegram/disconnect")
def api_integrations_telegram_disconnect():
    try:
        existed = telegram_bot.disconnect_bot()
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500) from e
    integration_manager.sync_with_settings()
    return {"ok": True, "cleared": bool(existed), "telegram": integration_manager.status()["telegram"]}


@app.post("/api/integrations/scheduler/run-now")
def api_integrations_scheduler_run_now(body: SchedulerRunIn):
    try:
        if body.task == "publish_due":
            res = scheduler.run_publish_due()
        else:
            res = scheduler.run_daily_discover(force=True, stop_event=_shutting_down)
    except Exception as e:  # noqa: BLE001
        raise _integration_http_error(e, default_status=500) from e
    return {"task": body.task, **res}


# ---------- Webhooks & Inbound Automation ----------
_MAX_WEBHOOK_TRIGGER_BYTES = 262_144
_TRIGGER_ACTIONS = frozenset({
    "create_job",
    "discover",
    "approve_discover",
    "publish_post",
    "publish_due_posts",
})


class WebhookCreateIn(BaseModel):
    name: str = ""
    url: str
    events: list[str]
    enabled: bool = True
    secret: str | None = ""


class WebhookPatchIn(BaseModel):
    name: str | None = None
    url: str | None = None
    events: list[str] | None = None
    enabled: bool | None = None
    secret: str | None = None
    rotate_secret: bool = False


@app.get("/api/webhooks")
def api_webhooks_list():
    return webhooks.list_webhooks()


@app.post("/api/webhooks")
def api_webhooks_create(body: WebhookCreateIn):
    try:
        created = webhooks.create_webhook(
            name=body.name,
            url=body.url,
            events=body.events,
            enabled=body.enabled,
            secret=body.secret or "",
        )
    except (webhooks.SSRFError, ValueError) as e:
        raise HTTPException(422, str(e)) from e
    return JSONResponse(created, headers={"Cache-Control": "no-store"})


@app.get("/api/webhooks/deliveries")
def api_webhooks_deliveries(webhook_id: int | None = None, limit: int = 20):
    return webhooks.list_deliveries(webhook_id=webhook_id, limit=limit)


@app.post("/api/webhooks/deliveries/{did}/retry")
def api_webhooks_delivery_retry(did: int):
    try:
        return webhooks.retry_delivery(did)
    except webhooks.WebhookNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except webhooks.WebhookConflictError as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.patch("/api/webhooks/{wid}")
def api_webhooks_patch(wid: int, body: WebhookPatchIn):
    clean_secret = None if body.secret in (None, "", "***") else body.secret
    try:
        updated = webhooks.update_webhook(
            wid,
            name=body.name,
            url=body.url,
            events=body.events,
            enabled=body.enabled,
            secret=clean_secret,
            rotate_secret=body.rotate_secret,
        )
    except (webhooks.SSRFError, ValueError) as e:
        raise HTTPException(422, str(e)) from e
    if updated is None:
        raise HTTPException(404, "Không tìm thấy webhook")
    if body.rotate_secret or clean_secret is not None:
        return JSONResponse(updated, headers={"Cache-Control": "no-store"})
    return updated


@app.delete("/api/webhooks/{wid}")
def api_webhooks_delete(wid: int):
    if not webhooks.delete_webhook(wid):
        raise HTTPException(404, "Không tìm thấy webhook")
    return {"ok": True}


@app.post("/api/webhooks/{wid}/test")
def api_webhooks_test(wid: int):
    """Chạy đồng bộ trên threadpool của FastAPI để không chặn event loop khi gửi HTTP."""
    try:
        return webhooks.test_webhook_now(wid)
    except webhooks.WebhookNotFoundError as e:
        raise HTTPException(404, str(e)) from e


async def _read_capped_body(request: Request, limit: int = _MAX_WEBHOOK_TRIGGER_BYTES) -> bytes | None:
    cl_raw = request.headers.get("content-length")
    if cl_raw is not None:
        try:
            if int(cl_raw) > limit:
                return None
        except ValueError:
            pass
    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > limit:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _authenticate_trigger(request: Request, cfg: dict, raw_body: bytes) -> tuple[str | None, str]:
    access_token = str(cfg.get("access_token") or "")
    inbound_secret = str((cfg.get("webhook") or {}).get("inbound_secret") or "")
    ts_hdr = request.headers.get("x-autoclip-timestamp")
    sig_hdr = request.headers.get("x-autoclip-signature")
    if sig_hdr is not None or ts_hdr is not None:
        if not inbound_secret:
            return None, "Chưa cấu hình webhook.inbound_secret"
        ok, err = webhooks.verify_inbound_hmac(inbound_secret, ts_hdr, sig_hdr, raw_body)
        if not ok:
            return None, err
        return "path_b", ""
    if access_token:
        if _authorized(request, access_token):
            return "path_a", ""
        return None, "Cần đăng nhập hoặc chữ ký HMAC hợp lệ"
    if inbound_secret:
        return None, "Yêu cầu chữ ký HMAC X-AutoClip-Signature"
    return "open", ""


def _require_int_field(payload: dict, key: str) -> int:
    val = payload.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise HTTPException(422, f"{key} phải là số nguyên")
    return val


def _trigger_create_job(payload: dict) -> dict:
    kind = payload.get("kind")
    if not isinstance(kind, str) or not kind.strip():
        raise HTTPException(422, "kind phải là chuỗi hợp lệ")
    if "sources" in payload:
        sources_raw = payload["sources"]
    elif isinstance(payload.get("source"), str):
        sources_raw = [payload["source"]]
    else:
        raise HTTPException(422, "Thiếu sources")
    if not isinstance(sources_raw, list) or any(not isinstance(x, str) for x in sources_raw):
        raise HTTPException(422, "sources phải là danh sách chuỗi")
    options = payload.get("options")
    if options is not None and not isinstance(options, dict):
        raise HTTPException(422, "options phải là đối tượng JSON")
    res = _create_jobs_payload(kind, sources_raw, options or {}, restrict_remote_sources=True)
    return {"ok": True, "action": "create_job", **res}


def _trigger_discover(payload: dict) -> dict:
    try:
        body = DiscoverIn(**payload)
    except (ValidationError, TypeError, ValueError) as e:
        raise HTTPException(422, str(e)) from e
    return {"ok": True, "action": "discover", **_run_discover_payload(body)}


def _trigger_approve_discover(payload: dict) -> dict:
    if payload.get("copyright_confirmed") is not True:
        raise HTTPException(422, "Bắt buộc copyright_confirmed=true khi duyệt qua webhook")
    did = _require_int_field(payload, "discovery_id" if "discovery_id" in payload else "did")
    cids_raw = payload.get("candidate_ids")
    if (
        not isinstance(cids_raw, list)
        or not cids_raw
        or any(isinstance(x, bool) or not isinstance(x, int) for x in cids_raw)
    ):
        raise HTTPException(422, "candidate_ids phải là danh sách số nguyên không rỗng")
    kind = payload.get("kind", "chorus")
    if not isinstance(kind, str) or not kind.strip():
        raise HTTPException(422, "kind phải là chuỗi hợp lệ")
    options = payload.get("options")
    if options is not None and not isinstance(options, dict):
        raise HTTPException(422, "options phải là đối tượng JSON")
    if discover_store.get_discovery(did) is None:
        raise HTTPException(404, "Không tìm thấy lần tìm nguồn")
    try:
        res = discover_service.approve(did, cids_raw, kind, options or {})
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e)) from e
    return {"ok": True, "action": "approve_discover", **res}


def _trigger_publish_post(payload: dict) -> dict:
    post_id = _require_int_field(payload, "post_id")
    post = _publish_post_http(post_id)
    return {"ok": True, "action": "publish_post", **post}


def _trigger_publish_due_posts(payload: dict) -> dict:
    raw_lim = payload.get("limit", 5)
    if isinstance(raw_lim, bool) or not isinstance(raw_lim, int):
        raise HTTPException(422, "limit phải là số nguyên trong 1..20")
    limit = max(1, min(20, raw_lim))
    platform = payload.get("platform", "")
    if not isinstance(platform, str):
        raise HTTPException(422, "platform phải là chuỗi")
    now_ts = time.time()
    try:
        due_posts = list_posts(status="scheduled", platform=platform, limit=limit, due=True, now=now_ts)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e

    published_ids: list[int] = []
    skipped_ids: list[int] = []
    failed: list[dict] = []
    for post in due_posts:
        pid = int(post["id"])
        try:
            publish_post(pid, require_due_now=now_ts)
            published_ids.append(pid)
        except PublishConflictError:
            skipped_ids.append(pid)
        except ValueError as exc:
            msg = str(exc)
            if "Không tìm thấy bài đăng" in msg or "chưa được duyệt" in msg or "đã bị huỷ" in msg:
                skipped_ids.append(pid)
            else:
                failed.append({"post_id": pid, "error": webhooks.redact_all(msg)})
        except PublishError as exc:
            failed.append({"post_id": pid, "error": webhooks.redact_all(str(exc))})
    return {
        "ok": True,
        "checked": len(due_posts),
        "published_ids": published_ids,
        "skipped_ids": skipped_ids,
        "failed": failed,
    }


_TRIGGER_HANDLERS = {
    "create_job": _trigger_create_job,
    "discover": _trigger_discover,
    "approve_discover": _trigger_approve_discover,
    "publish_post": _trigger_publish_post,
    "publish_due_posts": _trigger_publish_due_posts,
}


def _execute_trigger_action(action: str, payload: dict) -> dict:
    handler = _TRIGGER_HANDLERS.get(action)
    if handler is None:
        raise HTTPException(422, f"action không hợp lệ: {action}")
    return handler(payload)


@app.post("/api/webhooks/trigger")
async def api_webhooks_trigger(request: Request):
    cfg = settings.load()
    if settings.corrupt():
        return JSONResponse(
            {"detail": "settings.json đang hỏng; từ chối kích hoạt webhook"},
            status_code=503,
        )

    ip = request.client.host if request.client else "?"
    rate_key = f"wh:{ip}"
    now = time.time()
    with _fails_lock:
        recent = [t for t in _fails.get(rate_key, []) if now - t < 60]
        _fails[rate_key] = recent
        if len(recent) >= 5:
            raise HTTPException(429, "Thử sai xác thực quá nhiều lần, đợi 1 phút")

    raw_body = await _read_capped_body(request, _MAX_WEBHOOK_TRIGGER_BYTES)
    if raw_body is None:
        raise HTTPException(413, "Payload vượt quá giới hạn 256 KiB")

    auth_mode, err_detail = _authenticate_trigger(request, cfg, raw_body)
    if auth_mode is None:
        with _fails_lock:
            _fails.setdefault(rate_key, []).append(time.time())
        raise HTTPException(401, err_detail or "Xác thực webhook thất bại")

    try:
        body_obj = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise HTTPException(422, f"JSON không hợp lệ: {e}") from e
    if not isinstance(body_obj, dict):
        raise HTTPException(422, "Body phải là đối tượng JSON")

    action = body_obj.get("action")
    if not isinstance(action, str) or action not in _TRIGGER_ACTIONS:
        raise HTTPException(422, f"action phải thuộc {sorted(_TRIGGER_ACTIONS)}")
    payload = body_obj.get("payload")
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise HTTPException(422, "payload phải là đối tượng JSON")

    raw_key = body_obj.get("idempotency_key")
    if raw_key is None:
        hdr_key = (request.headers.get("idempotency-key") or "").strip()
        if hdr_key:
            raw_key = hdr_key
    idem_key: str | None = None
    if auth_mode == "path_b" or raw_key is not None:
        if not isinstance(raw_key, str) or not raw_key.strip() or len(raw_key) > 128:
            msg = (
                "idempotency_key (1..128 ký tự) là bắt buộc khi xác thực HMAC"
                if auth_mode == "path_b"
                else "idempotency_key phải là chuỗi 1..128 ký tự"
            )
            raise HTTPException(422, msg)
        idem_key = raw_key

    if idem_key is not None:
        canonical = json.dumps(
            {"action": action, "payload": payload},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        req_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        idem_state, idem_code, idem_resp = await asyncio.to_thread(
            webhooks.idem_begin, idem_key, action, req_hash
        )
        if idem_state == "conflict":
            return JSONResponse(
                {"detail": "Xung đột idempotency_key: action hoặc payload khác lần đầu"},
                status_code=409,
            )
        if idem_state == "in_progress":
            return JSONResponse(
                {"detail": "Yêu cầu trùng khoá đang được xử lý"},
                status_code=409,
                headers={"Retry-After": "5"},
            )
        if idem_state == "completed":
            return Response(
                content=idem_resp,
                status_code=idem_code,
                media_type="application/json",
                headers={"X-Idempotent-Replay": "true"},
            )

    try:
        result = await asyncio.to_thread(_execute_trigger_action, action, payload)
        resp_json = json.dumps(result, ensure_ascii=False)
    except BaseException:
        if idem_key is not None:
            await asyncio.to_thread(webhooks.idem_abort, idem_key)
        raise

    if idem_key is not None:
        await asyncio.to_thread(webhooks.idem_complete, idem_key, 200, resp_json)
    return Response(content=resp_json, status_code=200, media_type="application/json")

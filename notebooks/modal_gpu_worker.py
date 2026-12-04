"""AutoClip VN — Modal Serverless GPU Worker (chạy độc lập bằng `modal deploy`).

Hướng dẫn nhanh:
1. Cài Modal CLI:          pip install "modal>=1.0"
2. Đăng nhập Modal:         modal token new
3. Đặt token bảo mật & deploy:
   AUTOCLIP_WORKER_TOKEN="mat-khau-rieng" modal deploy modal_gpu_worker.py
   (Tuỳ chọn GPU: MODAL_GPU=T4|L4|A10G|L40S, mặc định T4; MODAL_IDLE_MIN=5)
4. Dán URL `https://...modal.run` + Bearer Token vào Studio → Cài đặt → Tăng tốc GPU từ xa.
   (Hoặc dán trực tiếp Token ID + Token Secret vào Studio để bấm Deploy 1-click!)
"""

from __future__ import annotations

import glob
import os
import threading
import modal

APP_NAME = os.environ.get("MODAL_APP_NAME", "autoclip-vn-gpu-worker").strip() or "autoclip-vn-gpu-worker"
GPU_TYPE = os.environ.get("MODAL_GPU", "T4").strip().upper() or "T4"
REPO_URL = os.environ.get("AUTOCLIP_REPO_URL", "https://github.com/nkthienai-lucky/autoclip-vn.git").strip()
IDLE_MINUTES = max(1, min(20, int(os.environ.get("MODAL_IDLE_MIN", "5") or "5")))
SCALEDOWN_S = IDLE_MINUTES * 60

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
    .run_commands(f"git clone --depth 1 {REPO_URL} /opt/autoclip-vn && pip install --no-cache-dir --no-deps -e /opt/autoclip-vn")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("autoclip-vn-models", create_if_missing=True)
worker_secret = modal.Secret.from_dict(
    {"AUTOCLIP_WORKER_TOKEN": os.environ.get("AUTOCLIP_WORKER_TOKEN", "")}
)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    scaledown_window=SCALEDOWN_S,
    min_containers=0,
    max_containers=2,
    timeout=600,
    volumes={"/cache": vol},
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
    os.environ["AUTOCLIP_WORKER_ACCEL"] = f"modal_{GPU_TYPE.lower()}"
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

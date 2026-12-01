"""Bộ đo chuẩn: thời gian từng giai đoạn, đồng thời nhiều job, VRAM/thời gian từng mô hình."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .config import ROOT

BENCH_DIR = ROOT / "docs" / "superpowers" / "bench"
MIN_FREE_VRAM_MB = 2048
OOM_RE = re.compile(r"out of memory|OutOfMemoryError", re.I)
MODEL_NAMES = ("demucs", "crepe_tiny", "crepe_full", "whisper_medium", "yunet")


# ---------- GPU ----------
def _free_vram_mb() -> int | None:
    """VRAM trống (MB) qua pynvml, rồi nvidia-smi; None nếu không đọc được."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return int(pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).free // 2**20)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.split()
            return int(out[0])
        except Exception:  # noqa: BLE001
            return None
    return None


def _used_vram_mb() -> int | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return int(pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used // 2**20)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


def gpu_status() -> dict:
    free = _free_vram_mb()
    if free is None:
        return {"gpu_busy": None, "free_vram_mb": None}
    return {"gpu_busy": free < MIN_FREE_VRAM_MB, "free_vram_mb": free}


# ---------- stages ----------
def _default_runner(kind: str, source: str) -> dict:
    if kind == "notcao":
        from .highnote import HNOptions, make_highnote

        return make_highnote(source, HNOptions())
    from .pipeline import Options, make

    return make(source, Options(**({"segments": 1} if kind == "single" else {})))


def run_stage_bench(kind: str, source: str, repeats: int = 3,
                    runner: Callable[[str, str], dict] | None = None) -> dict:
    """Chạy job `repeats` lần, gộp result["timings"] theo tên giai đoạn."""
    runner = runner or _default_runner
    stages: dict[str, list[float]] = {}
    total: list[float] = []
    for _ in range(repeats):
        timings = runner(kind, source)["timings"]
        for name, sec in timings.items():
            stages.setdefault(name, []).append(float(sec))
        total.append(float(sum(timings.values())))
    return {"kind": kind, "source": source, "repeats": repeats, "stages": stages, "total": total, **gpu_status()}


# ---------- concurrency ----------
def run_concurrency_bench(kind: str, sources: list[str], max_jobs: int,
                          runner_cmd: list[str] | None = None) -> dict:
    """Chạy các job qua tiến trình runner thật (DB tạm), tối đa max_jobs song song."""
    runner_cmd = runner_cmd or [sys.executable, "-m", "autoclip_vn.studio.runner"]
    data = tempfile.mkdtemp(prefix="autoclip-bench-")
    env = {**os.environ, "AUTOCLIP_DATA": data}
    code = ("import sys,json;from autoclip_vn.studio import db;"
            "print(db.create(sys.argv[1], sys.argv[2], {}))")
    ids = [int(subprocess.run([sys.executable, "-c", code, kind, s], env=env, cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip().splitlines()[-1]) for s in sources]

    def one(jid: int) -> tuple[float, bool]:
        t = time.perf_counter()
        p = subprocess.run([*runner_cmd, str(jid)], env=env, cwd=ROOT, capture_output=True, text=True,
                           errors="replace")
        return time.perf_counter() - t, bool(OOM_RE.search((p.stdout or "") + (p.stderr or "")))

    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=max(1, max_jobs)) as ex:
            res = list(ex.map(one, ids))
    finally:
        shutil.rmtree(data, ignore_errors=True)
    return {"kind": kind, "max_jobs": max_jobs, "wall": time.perf_counter() - t0,
            "per_job": [r[0] for r in res], "oom": sum(1 for r in res if r[1]), **gpu_status()}


# ---------- models ----------
def _measure(load: Callable[[], object], run: Callable[[object], None]) -> dict:
    import torch

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base = _used_vram_mb()
    t = time.perf_counter()
    m = load()
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    run(m)
    run_s = time.perf_counter() - t
    peak = None
    if cuda:
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**20
    after = _used_vram_mb()
    if after is not None and base is not None:
        peak = max(peak or 0.0, float(after - base))
    return {"load_s": round(load_s, 3), "peak_vram_mb": None if peak is None else round(peak, 1),
            "run_s": round(run_s, 3)}


def measure_models() -> dict:
    """Đo từng mô hình trên 10 giây âm thanh tổng hợp / 1 khung hình. Lỗi từng mô hình -> {"error": ...}."""
    import numpy as np

    sr = 16000
    audio = (np.random.RandomState(0).randn(sr * 10) * 0.1).astype("float32")

    def demucs():
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        wav = torch.from_numpy(np.stack([audio, audio]))[None]
        return _measure(lambda: get_model("htdemucs").to(dev).eval(),
                        lambda m: apply_model(m, wav.to(dev), device=dev, progress=False))

    def crepe(model):
        def f():
            import torch
            import torchcrepe

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            x = torch.from_numpy(audio)[None]
            return _measure(lambda: None, lambda _m: torchcrepe.predict(x, sr, 160, 50.0, 1100.0, model,
                                                                         batch_size=512, device=dev))
        return f

    def whisper():
        from faster_whisper import WhisperModel

        return _measure(lambda: WhisperModel("medium", device="auto"),
                        lambda m: list(m.transcribe(audio, language="vi")[0]))

    def yunet():
        import cv2

        path = next(iter(Path(ROOT).glob("**/*yunet*.onnx")), None)
        if path is None:
            raise FileNotFoundError("không thấy file yunet*.onnx")
        img = np.zeros((360, 640, 3), np.uint8)

        def det(m):
            m.setInputSize((640, 360))
            m.detect(img)
        return _measure(lambda: cv2.FaceDetectorYN.create(str(path), "", (640, 360)), det)

    jobs = {"demucs": demucs, "crepe_tiny": crepe("tiny"), "crepe_full": crepe("full"),
            "whisper_medium": whisper, "yunet": yunet}
    out: dict = {}
    for name in MODEL_NAMES:
        try:
            out[name] = jobs[name]()
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def write_result(name: str, data: dict) -> Path:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    p = BENCH_DIR / f"{name}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p

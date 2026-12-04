"""Runtime AI thuần ONNX Runtime (không cần PyTorch): tách giọng UVR-MDX-NET và đo cao độ FCPE/SwiftF0."""

from __future__ import annotations

import importlib.util
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import config, settings, threads
from ..cachefs import atomic_replace

MDX_VOCAL_FILE = "UVR-MDX-NET-Voc_FT.onnx"
MDX_VOCAL_URLS = [
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx",
    "https://huggingface.co/Politrees/UVR_resources/resolve/main/MDXNet_models/UVR-MDX-NET-Voc_FT.onnx",
]
FCPE_ONNX_FILE = "fcpe.onnx"

# Siêu tham số chuẩn của UVR-MDX-NET-Voc_FT.onnx
MDX_SR = 44100
MDX_N_FFT = 7680
MDX_HOP = 1024
MDX_DIM_F = 3072
MDX_DIM_T = 256
MDX_N_BINS = MDX_N_FFT // 2 + 1  # 3841
MDX_COMPENSATE = 1.021
MDX_CHUNK_SIZE = MDX_HOP * (MDX_DIM_T - 1)  # 261120
MDX_TRIM = MDX_N_FFT // 2  # 3840
MDX_GEN_SIZE = MDX_CHUNK_SIZE - 2 * MDX_TRIM  # 253440

# Siêu tham số Mel & decoder của CFNaiveMelPE (FCPE)
FCPE_SR = 16000
FCPE_N_FFT = 1024
FCPE_HOP = 160
FCPE_N_MELS = 128
FCPE_OUT_DIMS = 360
FCPE_THRESHOLD = 0.006

_SESS_LOCK = threading.Lock()
_SESSIONS: dict[tuple[str, tuple[str, ...]], object] = {}
_CUDA_CHECK_LOCK = threading.Lock()
_CUDA_AVAILABLE_CACHE: bool | None = None
_CUDA_DLLS_PRELOADED = False


def _preload_cuda_dlls() -> None:
    """Nạp trước thư viện CUDA 12 / cuDNN trong site-packages/nvidia/*/lib (khi chạy không kèm PyTorch)."""
    global _CUDA_DLLS_PRELOADED
    if _CUDA_DLLS_PRELOADED:
        return
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass

    if os.name == "posix":
        import ctypes
        import glob
        import sysconfig

        platlib = Path(sysconfig.get_path("platlib") or "")
        nv_root = platlib / "nvidia"
        if nv_root.is_dir():
            rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
            for pattern in (
                "cuda_runtime/lib/libcudart.so*",
                "cublas/lib/libcublasLt.so*",
                "cublas/lib/libcublas.so*",
                "curand/lib/libcurand.so*",
                "cufft/lib/libcufft.so*",
                "cudnn/lib/libcudnn_ops.so*",
                "cudnn/lib/libcudnn_cnn.so*",
                "cudnn/lib/libcudnn_adv.so*",
                "cudnn/lib/libcudnn*.so*",
            ):
                for so in sorted(glob.glob(str(nv_root / pattern))):
                    try:
                        ctypes.CDLL(so, mode=rtld_global)
                    except OSError:
                        pass
    _CUDA_DLLS_PRELOADED = True


def onnx_available() -> bool:
    """True nếu đã cài onnxruntime hoặc onnxruntime-gpu."""
    return importlib.util.find_spec("onnxruntime") is not None


def onnx_has_cuda() -> bool:
    """True nếu onnxruntime có CUDAExecutionProvider khả dụng."""
    global _CUDA_AVAILABLE_CACHE
    if not onnx_available():
        return False
    with _CUDA_CHECK_LOCK:
        if _CUDA_AVAILABLE_CACHE is not None:
            return _CUDA_AVAILABLE_CACHE
        ok = False
        try:
            _preload_cuda_dlls()
            import onnxruntime as ort

            ok = "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:  # noqa: BLE001
            ok = False
        _CUDA_AVAILABLE_CACHE = ok
        return ok


def onnx_providers() -> list[str]:
    """Danh sách ONNX execution providers theo `_force_cpu` và cài đặt `device`."""
    if config._force_cpu.get():
        return ["CPUExecutionProvider"]
    want = str(settings.load().get("device") or "auto").lower()
    if want == "cpu":
        return ["CPUExecutionProvider"]
    if onnx_has_cuda():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _session(model_path: Path):
    import onnxruntime as ort

    providers = tuple(onnx_providers())
    if "CUDAExecutionProvider" in providers:
        _preload_cuda_dlls()
    key = (str(model_path), providers)
    with _SESS_LOCK:
        sess = _SESSIONS.get(key)
        if sess is not None:
            return sess
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        n_threads = threads.configured()
        if n_threads > 0:
            opts.intra_op_num_threads = n_threads
        try:
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=list(providers))
            if "CUDAExecutionProvider" in providers and "CUDAExecutionProvider" not in sess.get_providers():
                # Tiếp tục bình thường với provider khả dụng (vd CPUExecutionProvider)
                pass
        except Exception:  # noqa: BLE001
            if "CPUExecutionProvider" not in providers or len(providers) == 1:
                raise
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        _SESSIONS[key] = sess
        return sess


def mdx_vocal_path() -> Path:
    return config.MODELS_DIR / MDX_VOCAL_FILE


def fcpe_onnx_path() -> Path:
    return config.MODELS_DIR / FCPE_ONNX_FILE


def download_file(urls: list[str], dest: Path, min_bytes: int = 100_000) -> Path:
    """Tải nhị phân theo stream tới `.part`, kiểm tra dung lượng rồi rename nguyên tử."""
    import httpx

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for url in urls:
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
                resp.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
            size = part.stat().st_size if part.exists() else 0
            if size < min_bytes:
                raise RuntimeError(f"File tải về quá nhỏ ({size} bytes < {min_bytes}): {url}")
            os.replace(part, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last_err = e
            part.unlink(missing_ok=True)
    raise RuntimeError(f"Không tải được {dest.name}: {last_err}") from last_err


def ensure_mdx_vocal(download: bool = False, force: bool = False) -> Path | None:
    """Trả đường dẫn `UVR-MDX-NET-Voc_FT.onnx` nếu có; chỉ tải khi `download=True`."""
    dest = mdx_vocal_path()
    if dest.is_file() and not force:
        return dest
    if not download or os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    override = os.environ.get("AUTOCLIP_MDX_VOCAL_URL", "").strip()
    urls = ([override] if override else []) + list(MDX_VOCAL_URLS)
    return download_file(urls, dest, min_bytes=10_000_000)


def ensure_fcpe_onnx(download: bool = False, force: bool = False) -> Path | None:
    """Trả đường dẫn `fcpe.onnx` nếu đã export/tải; tải từ `AUTOCLIP_FCPE_ONNX_URL` nếu có."""
    dest = fcpe_onnx_path()
    if dest.is_file() and not force:
        return dest
    if not download or os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    url = os.environ.get("AUTOCLIP_FCPE_ONNX_URL", "").strip()
    if not url:
        return None
    return download_file([url], dest, min_bytes=5_000_000)


def models_status() -> dict:
    """Tình trạng thư viện & model ONNX phục vụ `/api/system` và CLI `models status`."""
    from . import faces

    mdx = mdx_vocal_path()
    fcpe = fcpe_onnx_path()
    yunet = config.MODELS_DIR / faces.YUNET_PATH.name

    def _entry(p: Path) -> dict:
        ok = p.is_file()
        return {
            "exists": ok,
            "path": str(p),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 1) if ok else 0.0,
        }

    return {
        "onnx": onnx_available(),
        "onnx_gpu": onnx_has_cuda(),
        "swift_f0": importlib.util.find_spec("swift_f0") is not None,
        "mdx_vocal": _entry(mdx),
        "fcpe_onnx": _entry(fcpe),
        "yunet": _entry(yunet),
    }


@lru_cache(maxsize=1)
def _mdx_hann() -> np.ndarray:
    from scipy.signal.windows import hann

    return hann(MDX_N_FFT, sym=False).astype(np.float32)


def separate_vocals_onnx(
    mix: Path,
    out_wav: Path,
    start: float | None = None,
    duration: float | None = None,
    model_path: Path | None = None,
) -> Path:
    """Tách giọng stereo 44.1kHz bằng `UVR-MDX-NET-Voc_FT.onnx` (0% PyTorch)."""
    import librosa
    import soundfile as sf

    mpath = Path(model_path) if model_path is not None else mdx_vocal_path()
    if not mpath.is_file():
        raise FileNotFoundError(f"Thiếu model ONNX tách giọng: {mpath}")

    info = sf.info(str(mix))
    src_sr = int(info.samplerate)
    a = int(round((start or 0.0) * src_sr))
    n = int(round(duration * src_sr)) if duration is not None else -1
    wav, sr = sf.read(str(mix), dtype="float32", always_2d=True, start=a, frames=n)
    if wav.shape[1] == 1:
        wav = np.repeat(wav, 2, axis=1)
    elif wav.shape[1] > 2:
        wav = wav[:, :2]

    if sr != MDX_SR and wav.shape[0] > 0:
        left = librosa.resample(wav[:, 0], orig_sr=sr, target_sr=MDX_SR)
        right = librosa.resample(wav[:, 1], orig_sr=sr, target_sr=MDX_SR)
        wav = np.stack([left, right], axis=1).astype(np.float32)

    orig_samples = int(wav.shape[0])
    out_wav = Path(out_wav)
    if orig_samples == 0:
        atomic_replace(out_wav, lambda tmp: sf.write(str(tmp), np.zeros((0, 2), dtype="float32"), MDX_SR))
        return out_wav

    sess = _session(mpath)
    input_name = sess.get_inputs()[0].name
    win = _mdx_hann()

    audio = wav.T  # (2, orig_samples)
    rem = orig_samples % MDX_GEN_SIZE
    pad_tail = (MDX_GEN_SIZE - rem) if rem else MDX_GEN_SIZE
    padded = np.pad(audio, ((0, 0), (MDX_TRIM, pad_tail + MDX_TRIM)), mode="constant")
    padded_len = padded.shape[1]

    freq_pad = np.zeros((1, 4, MDX_N_BINS - MDX_DIM_F, MDX_DIM_T), dtype=np.float32)
    pieces: list[np.ndarray] = []

    for pos in range(0, padded_len - MDX_CHUNK_SIZE + 1, MDX_GEN_SIZE):
        chunk = padded[:, pos:pos + MDX_CHUNK_SIZE]
        sl = librosa.stft(chunk[0], n_fft=MDX_N_FFT, hop_length=MDX_HOP, win_length=MDX_N_FFT, window=win, center=True, pad_mode="reflect")
        sr_c = librosa.stft(chunk[1], n_fft=MDX_N_FFT, hop_length=MDX_HOP, win_length=MDX_N_FFT, window=win, center=True, pad_mode="reflect")

        inp = np.stack(
            [
                sl.real[:MDX_DIM_F, :MDX_DIM_T],
                sl.imag[:MDX_DIM_F, :MDX_DIM_T],
                sr_c.real[:MDX_DIM_F, :MDX_DIM_T],
                sr_c.imag[:MDX_DIM_F, :MDX_DIM_T],
            ],
            axis=0,
        )[None, ...].astype(np.float32)

        pred = sess.run(None, {input_name: inp})[0].astype(np.float32)
        if pred.shape[2] < MDX_N_BINS:
            pred = np.concatenate([pred, freq_pad], axis=2)

        vl = pred[0, 0] + 1j * pred[0, 1]
        vr = pred[0, 2] + 1j * pred[0, 3]
        wl = librosa.istft(vl, hop_length=MDX_HOP, n_fft=MDX_N_FFT, win_length=MDX_N_FFT, window=win, center=True, length=MDX_CHUNK_SIZE)
        wr = librosa.istft(vr, hop_length=MDX_HOP, n_fft=MDX_N_FFT, win_length=MDX_N_FFT, window=win, center=True, length=MDX_CHUNK_SIZE)
        pieces.append(np.stack([wl[MDX_TRIM:MDX_TRIM + MDX_GEN_SIZE], wr[MDX_TRIM:MDX_TRIM + MDX_GEN_SIZE]], axis=0))

    voc = np.concatenate(pieces, axis=1)[:, :orig_samples]
    voc = np.clip(voc * MDX_COMPENSATE, -1.0, 1.0).T.astype(np.float32)
    atomic_replace(out_wav, lambda tmp: sf.write(str(tmp), voc, MDX_SR))
    return out_wav


@lru_cache(maxsize=1)
def _fcpe_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import librosa
    from scipy.signal.windows import hann

    mel_basis = librosa.filters.mel(sr=FCPE_SR, n_fft=FCPE_N_FFT, n_mels=FCPE_N_MELS, fmin=0, fmax=8000).astype(np.float32)
    hann_win = hann(FCPE_N_FFT, sym=False).astype(np.float32)
    cent_table = np.linspace(
        1200.0 * np.log2(32.7 / 10.0),
        1200.0 * np.log2(1975.5 / 10.0),
        FCPE_OUT_DIMS,
        dtype=np.float64,
    )
    return mel_basis, hann_win, cent_table


def predict_fcpe_onnx(
    y: np.ndarray,
    sr: int,
    n_frames: int,
    model_path: Path | None = None,
    *,
    fmin_hz: float = 75.0,
    fmax_hz: float = 1100.0,
    hop_s: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Đo cao độ FCPE qua `fcpe.onnx` (0% PyTorch), đầu ra khớp `torchfcpe` local_argmax."""
    import librosa

    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    mpath = Path(model_path) if model_path is not None else fcpe_onnx_path()
    if not mpath.is_file():
        raise FileNotFoundError(f"Thiếu model ONNX FCPE: {mpath}")

    wav = np.asarray(y, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if int(sr) != FCPE_SR:
        wav = librosa.resample(wav, orig_sr=int(sr), target_sr=FCPE_SR).astype(np.float32)

    sess = _session(mpath)
    input_name = sess.get_inputs()[0].name
    mel_basis, hann_win, cent_table = _fcpe_tables()

    hop = FCPE_HOP
    chunk_samples = 6000 * hop  # 60s mỗi khối
    offsets = np.arange(-4, 5, dtype=np.int64)
    parts: list[np.ndarray] = []

    for a in range(0, len(wav), chunk_samples):
        seg = wav[a:a + chunk_samples]
        if len(seg) < hop * 4:
            continue
        peak_amp = float(np.max(np.abs(seg)))
        if peak_amp > 0.98:
            seg = seg * (0.98 / peak_amp)

        pad_left = (FCPE_N_FFT - hop) // 2  # 432
        pad_right = max((FCPE_N_FFT - hop + 1) // 2, FCPE_N_FFT - len(seg) - pad_left)
        mode = "reflect" if pad_right < len(seg) else "constant"
        y_pad = np.pad(seg, (pad_left, pad_right), mode=mode)

        spec = librosa.stft(y_pad, n_fft=FCPE_N_FFT, hop_length=hop, win_length=FCPE_N_FFT, window=hann_win, center=False)
        mag = np.sqrt(spec.real * spec.real + spec.imag * spec.imag + 1e-9).astype(np.float32)
        mel = np.log(np.clip(mel_basis @ mag, 1e-5, None)).T  # (T, 128)

        n_m = len(seg) // hop + 1
        if mel.shape[0] < n_m:
            mel = np.concatenate([mel, np.repeat(mel[-1:, :], n_m - mel.shape[0], axis=0)], axis=0)
        else:
            mel = mel[:n_m]

        latent = sess.run(None, {input_name: mel[None, :, :].astype(np.float32)})[0]
        lat = np.asarray(latent[0], dtype=np.float64)  # (n_m, 360)
        max_idx = np.argmax(lat, axis=-1)
        confident = lat[np.arange(n_m), max_idx]

        idxs = np.clip(max_idx[:, None] + offsets[None, :], 0, FCPE_OUT_DIMS - 1)
        y_l = np.take_along_axis(lat, idxs, axis=-1)
        ci_l = cent_table[idxs]
        cents = np.sum(ci_l * y_l, axis=-1) / np.maximum(np.sum(y_l, axis=-1), 1e-12)
        f0_seg = np.where(confident > FCPE_THRESHOLD, 10.0 * (2.0 ** (cents / 1200.0)), 0.0)

        target_len = max(1, int(round(len(seg) / hop)))
        if len(f0_seg) != target_len:
            pick = np.clip((np.arange(target_len, dtype=np.int64) * len(f0_seg)) // target_len, 0, len(f0_seg) - 1)
            f0_seg = f0_seg[pick]
        parts.append(f0_seg.astype(np.float64))

    f0 = np.concatenate(parts) if parts else np.zeros(n_frames, dtype=np.float64)
    if len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)))
    f0 = f0[:n_frames]
    conf = np.where((f0 >= fmin_hz) & (f0 <= fmax_hz), 0.92, 0.0)
    f0 = np.where(conf > 0, f0, 0.0)
    return f0, conf

"""Tách giọng hát (Demucs htdemucs) và đo cao độ (torchcrepe, dự phòng librosa.pyin).

Kết quả cache trong thư mục làm việc (ghi nguyên tử): mix44k.wav, vocals*.wav, pitch_*.npz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rich.console import Console

from ..cachefs import atomic_replace, build_once
from ..config import torch_device
from ..media import extract_wav

console = Console()
HOP_S = 0.01  # 10ms


def mix_wav(video: Path, work: Path) -> Path:
    from ..media import run

    def build(tmp: Path) -> None:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "2", "-ar", "44100", str(tmp)])

    return build_once(work / "mix44k.wav", build)


def vocals_backend() -> str:
    """'demucs' khi chạy CUDA có demucs, còn trên CPU/thiếu gói dùng 'fastdsp' đa luồng."""
    if torch_device() != "cuda":
        return "fastdsp"
    try:
        import demucs.apply  # noqa: F401
        import torch  # noqa: F401

        return "demucs"
    except ImportError:
        return "fastdsp"


def pitch_backend() -> str:
    """'crepe' khi chạy CUDA có torchcrepe, còn trên CPU/thiếu gói dùng 'pyin'."""
    if torch_device() != "cuda":
        return "pyin"
    try:
        import torch  # noqa: F401
        import torchcrepe  # noqa: F401

        return "crepe"
    except ImportError:
        return "pyin"


def _window_name(start: float | None, duration: float | None, backend: str = "demucs") -> str:
    base = "vocals.wav" if start is None else f"vocals_{start:.2f}_{duration:.2f}.wav"
    return base if backend == "demucs" else f"{backend}_{base}"


def separate_vocals(video: Path, work: Path, start: float | None = None, duration: float | None = None) -> Path:
    """Tách giọng cả bài, hoặc chỉ một đoạn (start/duration) để tiết kiệm CPU."""
    backend = vocals_backend()
    out = work / _window_name(start, duration, backend=backend)
    if out.exists():
        return out
    mix = mix_wav(video, work)

    def build(tmp: Path) -> None:
        import soundfile as sf

        info = sf.info(str(mix))
        a = int((start or 0) * info.samplerate)
        n = int(duration * info.samplerate) if duration else -1
        if backend == "fastdsp":
            import librosa

            from .fastdsp import harmonic

            console.print("[cyan]Tách giọng hát[/] (CPU HPSS đa luồng)…")
            y, sr = librosa.load(str(mix), sr=22050, mono=True, offset=start or 0.0, duration=duration)
            h = harmonic(y)
            sf.write(str(tmp), h, sr)
            return
        try:
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
        except ImportError:
            import librosa

            console.print("[yellow]Chưa cài demucs -> dùng HPSS (kém chính xác)[/]")
            y, sr = librosa.load(str(mix), sr=22050, mono=True, offset=start or 0.0, duration=duration)
            from .fastdsp import harmonic

            h = harmonic(y)  # trùng bit với librosa.effects.hpss(y)[0] nhưng đa luồng, chỉ istft phần harmonic
            sf.write(str(tmp), h, sr)
            return
        dev = torch_device()
        console.print(f"[cyan]Tách giọng hát[/] (htdemucs, {dev})…")
        model = get_model("htdemucs")
        model.eval()
        wav, sr = sf.read(str(mix), dtype="float32", always_2d=True, start=a, frames=n)
        x = torch.from_numpy(wav.T).unsqueeze(0)
        ref = x.mean(1)
        x = (x - ref.mean()) / (ref.std() + 1e-8)
        import random

        random.seed(0)  # demucs chọn dịch (shift) ngẫu nhiên: cố định để tách giọng lặp lại được
        np.random.seed(0)
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        with torch.no_grad():
            stems = apply_model(model, x.to(dev), device=dev, split=True, overlap=0.15, progress=False)[0]
        stems = stems * ref.std() + ref.mean()
        voc = stems[model.sources.index("vocals")].cpu().numpy().T
        sf.write(str(tmp), voc, sr)

    return build_once(out, build)


def _pitch_cache_name(tag_prefix: str, model: str, start: float, duration: float | None,
                      backend: str | None = None) -> str:
    b = pitch_backend() if backend is None else backend
    b_tag = "" if b == "crepe" else f"_{b}"
    tag = f"{tag_prefix}{model}{b_tag}" + (f"_{start:.2f}_{duration:.2f}" if duration else "")
    return f"pitch_{tag}.npz"


def _load_pitch(cache: Path):
    try:
        d = np.load(cache)
        return d["t"], d["f0"], d["conf"]
    except Exception:  # noqa: BLE001  file cụt/hỏng -> tính lại
        cache.unlink(missing_ok=True)
        return None


def track_pitch(vocals: Path, work: Path, model: str = "tiny", start: float = 0.0,
                duration: float | None = None, tag_prefix: str = "") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả (times tuyệt đối, f0_hz với 0 = không có giọng, độ tin cậy 0..1) bước 10ms.

    model "tiny" nhanh (~1s/phút) để quét cả bài; "full" chính xác hơn (~5s/phút) cho đoạn được chọn.
    Khoá cache gồm model, điểm bắt đầu và độ dài (2 chữ số thập phân) để đổi cửa sổ không dùng nhầm cache.
    """
    cache = work / _pitch_cache_name(tag_prefix, model, start, duration)
    if cache.exists() and (got := _load_pitch(cache)) is not None:
        return got
    t, f0, conf = compute_pitch(vocals, model, start, duration)
    atomic_replace(cache, lambda tmp: np.savez_compressed(tmp, t=t, f0=f0, conf=conf))
    return t, f0, conf


def compute_pitch(vocals: Path, model: str = "tiny", start: float = 0.0,
                  duration: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đo cao độ không cache (engine tự lưu vào Store)."""
    import librosa

    y, sr = librosa.load(str(vocals), sr=16000, mono=True, offset=start, duration=duration)
    hop = int(sr * HOP_S)
    backend = pitch_backend()
    if backend == "crepe":
        try:
            import torch
            import torchcrepe

            dev = torch_device()
            console.print(f"[cyan]Đo cao độ[/] (torchcrepe {model}, {dev})…")
            audio = torch.from_numpy(y).unsqueeze(0).to(dev)
            f0, per = torchcrepe.predict(audio, sr, hop, fmin=65.0, fmax=1400.0, model=model,
                                         batch_size=2048, device=dev, return_periodicity=True,
                                         decoder=torchcrepe.decode.weighted_argmax)
            per = torchcrepe.filter.median(per, 3)
            f0 = torchcrepe.filter.mean(f0, 3)
            f0, conf = f0[0].cpu().numpy(), per[0].cpu().numpy()
        except ImportError:
            backend = "pyin"
    if backend != "crepe":
        console.print("[cyan]Đo cao độ[/] (CPU pyin đa tiến trình)…")
        from .fastdsp import pyin

        f0, _, conf = pyin(y, sr, 65.0, 1400.0, 1024, hop)  # chia đoạn song song; khác bản tuần tự < 0.1% khung
        f0 = np.nan_to_num(f0)
    # Bỏ khung giọng quá nhỏ (tiếng nhạc lọt sang stem giọng).
    n = len(f0)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    rms = np.pad(rms, (0, max(0, n - len(rms))))[:n]
    loud = rms > max(1e-4, np.percentile(rms, 30) * 0.8)
    conf = np.asarray(conf, dtype=float)[:n]
    f0 = np.where((conf > 0.5) & loud, f0[:n], 0.0)
    t = start + np.arange(len(f0)) * HOP_S
    return t, f0, conf

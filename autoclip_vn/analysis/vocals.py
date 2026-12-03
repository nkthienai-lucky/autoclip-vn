"""Tách giọng hát (Demucs htdemucs) và đo cao độ (torchfcpe SOTA -> swift_f0 -> torchcrepe Viterbi -> pyin).

Kết quả cache trong thư mục làm việc (ghi nguyên tử): mix44k.wav, vocals*.wav, pitch_*.npz.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from rich.console import Console

from ..cachefs import atomic_replace, build_once
from ..config import torch_device
from ..media import extract_wav

console = Console()
HOP_S = 0.01  # 10ms
FMIN_HZ = 75.0
FMAX_HZ = 1100.0
_FCPE_LOCK = threading.Lock()
_FCPE_MODELS: dict[str, object] = {}


def mix_wav(video: Path, work: Path) -> Path:
    from ..media import run

    def build(tmp: Path) -> None:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "2", "-ar", "44100", str(tmp)])

    return build_once(work / "mix44k.wav", build)


def _window_name(start: float | None, duration: float | None) -> str:
    return "vocals.wav" if start is None else f"vocals_{start:.2f}_{duration:.2f}.wav"


def separate_vocals(video: Path, work: Path, start: float | None = None, duration: float | None = None) -> Path:
    """Tách giọng cả bài, hoặc chỉ một đoạn (start/duration) để tiết kiệm CPU."""
    out = work / _window_name(start, duration)
    if out.exists():
        return out
    mix = mix_wav(video, work)

    def build(tmp: Path) -> None:
        import soundfile as sf

        info = sf.info(str(mix))
        a = int((start or 0) * info.samplerate)
        n = int(duration * info.samplerate) if duration else -1
        try:
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
        except ImportError:
            import librosa

            console.print("[yellow]Chưa cài demucs -> dùng HPSS (kém chính xác)[/]")
            y, sr = librosa.load(str(mix), sr=22050, mono=True, offset=start or 0.0, duration=duration)
            from .fastdsp import harmonic

            h = harmonic(y)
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

        random.seed(0)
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


def _pitch_cache_name(tag_prefix: str, model: str, start: float, duration: float | None) -> str:
    tag = f"{tag_prefix}{model}" + (f"_{start:.2f}_{duration:.2f}" if duration else "")
    return f"pitch_{tag}.npz"


def _load_pitch(cache: Path):
    try:
        d = np.load(cache)
        return d["t"], d["f0"], d["conf"]
    except Exception:  # noqa: BLE001
        cache.unlink(missing_ok=True)
        return None


def track_pitch(vocals: Path, work: Path, model: str = "tiny", start: float = 0.0,
                duration: float | None = None, tag_prefix: str = "") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả (times tuyệt đối, f0_hz với 0 = không có giọng, độ tin cậy 0..1) bước 10ms."""
    cache = work / _pitch_cache_name(tag_prefix, model, start, duration)
    if cache.exists() and (got := _load_pitch(cache)) is not None:
        return got
    t, f0, conf = compute_pitch(vocals, model, start, duration)
    atomic_replace(cache, lambda tmp: np.savez_compressed(tmp, t=t, f0=f0, conf=conf))
    return t, f0, conf


def _fcpe_model(dev: str):
    import torchfcpe

    with _FCPE_LOCK:
        m = _FCPE_MODELS.get(dev)
        if m is None:
            m = torchfcpe.spawn_bundled_infer_model(device=dev)
            _FCPE_MODELS[dev] = m
        return m


def _predict_fcpe(y: np.ndarray, sr: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    import torch

    dev = torch_device()
    console.print(f"[cyan]Đo cao độ[/] (torchfcpe, {dev})…")
    m = _fcpe_model(dev)
    hop = int(sr * HOP_S)
    chunk_frames = 6000  # 60s mỗi khối để kiểm soát VRAM trên video dài
    chunk_samples = chunk_frames * hop
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for a in range(0, len(y), chunk_samples):
            seg = y[a:a + chunk_samples]
            if len(seg) < hop * 4:
                continue
            peak_amp = float(np.max(np.abs(seg)))
            if peak_amp > 0.98:
                seg = seg * (0.98 / peak_amp)
            target_len = max(1, int(round(len(seg) / hop)))
            wav_t = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(-1).to(dev)
            f0_t = m.infer(wav_t, sr=sr, decoder_mode="local_argmax", threshold=0.006,
                           f0_min=FMIN_HZ, f0_max=FMAX_HZ, interp_uv=False,
                           output_interp_target_length=target_len)
            parts.append(f0_t[0, :, 0].detach().cpu().numpy().astype(np.float64))
    f0 = np.concatenate(parts) if parts else np.zeros(n_frames, dtype=np.float64)
    if len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)))
    f0 = f0[:n_frames]
    conf = np.where((f0 >= FMIN_HZ) & (f0 <= FMAX_HZ), 0.92, 0.0)
    f0 = np.where(conf > 0, f0, 0.0)
    return f0, conf


def _predict_swift_f0(y: np.ndarray, sr: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    import swift_f0

    console.print("[cyan]Đo cao độ[/] (swift-f0, cpu)…")
    res = swift_f0.SwiftF0().detect(y, sr, fmin=FMIN_HZ, fmax=FMAX_HZ)
    t_out = np.arange(n_frames, dtype=np.float64) * HOP_S
    ts = np.asarray(res.timestamps, dtype=np.float64)
    conf_raw = np.asarray(res.confidence, dtype=np.float64)
    hz = np.where(conf_raw >= 0.5, res.pitch_hz, 0.0)
    if len(ts) < 2:
        return np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=np.float64)
    idx = np.clip(np.round((t_out - ts[0]) / max(1e-6, ts[1] - ts[0])).astype(int), 0, len(ts) - 1)
    f0 = hz[idx]
    conf = conf_raw[idx]
    return f0, conf


def _suppress_octave_spikes(f0: np.ndarray, max_run: int = 8, jump_st: float = 10.0) -> np.ndarray:
    """Triệt tiêu các chấm nhảy nhầm quãng 8 ngắn <= max_run khung lệch >= jump_st bán cung so với lân cận."""
    out = f0.copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i] <= 0:
            i += 1
            continue
        j = i + 1
        while j < n and out[j] > 0:
            j += 1
        # Nếu đoạn rất ngắn nằm gần khung hữu thanh trước/sau mà lệch >= 10 bán cung -> nhiễu quãng 8.
        if j - i <= max_run:
            m_mid = 69.0 + 12.0 * np.log2(np.median(out[i:j]) / 440.0)
            prev_vals = out[max(0, i - 15):i]
            prev_vals = prev_vals[prev_vals > 0]
            next_vals = out[j:min(n, j + 15)]
            next_vals = next_vals[next_vals > 0]
            neighbors = np.concatenate([prev_vals, next_vals])
            if len(neighbors) >= 3:
                m_nbr = 69.0 + 12.0 * np.log2(np.median(neighbors) / 440.0)
                if abs(m_mid - m_nbr) >= jump_st:
                    out[i:j] = 0.0
        i = j
    return out


def compute_pitch(vocals: Path, model: str = "tiny", start: float = 0.0,
                  duration: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đo cao độ không cache: ưu tiên torchfcpe -> swift_f0 -> torchcrepe Viterbi -> pyin."""
    import librosa

    y, sr = librosa.load(str(vocals), sr=16000, mono=True, offset=start, duration=duration)
    hop = int(sr * HOP_S)
    n_target = max(1, len(y) // hop) if len(y) else 0
    if n_target == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    f0 = conf = None
    for backend in ("torchfcpe", "swift_f0", "torchcrepe"):
        try:
            if backend == "torchfcpe":
                f0, conf = _predict_fcpe(y, sr, n_target)
                break
            if backend == "swift_f0":
                f0, conf = _predict_swift_f0(y, sr, n_target)
                break
            import torch
            import torchcrepe

            dev = torch_device()
            console.print(f"[cyan]Đo cao độ[/] (torchcrepe viterbi {model}, {dev})…")
            audio = torch.from_numpy(y).unsqueeze(0).to(dev)
            f0_t, per_t = torchcrepe.predict(audio, sr, hop, fmin=FMIN_HZ, fmax=FMAX_HZ, model=model,
                                             batch_size=2048, device=dev, return_periodicity=True,
                                             decoder=torchcrepe.decode.viterbi)
            per_t = torchcrepe.filter.median(per_t, 3)
            conf_arr = per_t[0].cpu().numpy().astype(np.float64)
            f0_arr = f0_t[0].cpu().numpy().astype(np.float64)
            # Cắt ngưỡng hữu thanh TRƯỚC khi lọc để không trộn tần số rác vào giọng hát.
            f0, conf = np.where(conf_arr > 0.62, f0_arr, 0.0), conf_arr
            break
        except ImportError:
            continue

    if f0 is None:
        console.print("[cyan]Đo cao độ[/] (librosa.pyin)…")
        from .fastdsp import pyin

        f0_raw, _, conf = pyin(y, sr, FMIN_HZ, FMAX_HZ, 1024, hop)
        f0 = np.nan_to_num(f0_raw)

    n = len(f0)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    rms = np.pad(rms, (0, max(0, n - len(rms))))[:n]
    # Ngưỡng năng lượng bám đỉnh hát (-17 dB dưới mức hát lớn nhất) giúp loại tiếng nhạc lọt & đuôi vang.
    rms_floor = max(5e-4, float(np.percentile(rms, 90)) * 0.14) if len(rms) else 5e-4
    conf = np.asarray(conf, dtype=np.float64)[:n]
    f0 = np.where((conf > 0.5) & (rms >= rms_floor) & (f0 >= FMIN_HZ) & (f0 <= FMAX_HZ), f0[:n], 0.0)
    f0 = _suppress_octave_spikes(f0)
    t = start + np.arange(len(f0)) * HOP_S
    return t, f0, conf

"""Tách giọng hát (UVR-MDX-NET ONNX -> Demucs htdemucs -> HPSS) và đo cao độ (FCPE ONNX -> torchfcpe -> swift_f0 -> torchcrepe -> pyin).

Kết quả cache trong thư mục làm việc (ghi nguyên tử): mix44k.wav, vocals*.wav, pitch_*.npz.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
from rich.console import Console

from . import onnx_ai, remote_gpu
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
    if start is None:
        return "vocals.wav"
    dur_tag = "end" if duration is None else f"{duration:.2f}"
    return f"vocals_{start:.2f}_{dur_tag}.wav"


def separate_vocals(video: Path, work: Path, start: float | None = None, duration: float | None = None) -> Path:
    """Tách giọng cả bài, hoặc chỉ một đoạn (start/duration) để tiết kiệm CPU."""
    out = work / _window_name(start, duration)
    if out.exists():
        return out
    mix = mix_wav(video, work)

    def build(tmp: Path) -> None:
        import soundfile as sf

        if remote_gpu.separate_vocals_remote(mix, tmp, start=start or 0.0, duration=duration):
            return

        backend = os.environ.get("AUTOCLIP_VOCAL_BACKEND", "auto").lower()
        if backend != "demucs" and onnx_ai.onnx_available():
            want_dl = backend == "onnx" or os.environ.get("AUTOCLIP_AUTO_DOWNLOAD_MODELS") == "1"
            mpath = onnx_ai.ensure_mdx_vocal(download=want_dl)
            if mpath is not None and mpath.is_file():
                prov = "cuda" if "CUDAExecutionProvider" in onnx_ai.onnx_providers() else "cpu"
                console.print(f"[cyan]Tách giọng hát[/] (UVR-MDX-NET ONNX, {prov})…")
                onnx_ai.separate_vocals_onnx(mix, tmp, start=start, duration=duration, model_path=mpath)
                return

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
        overlap = 0.25 if dev == "cuda" else 0.15
        with torch.no_grad():
            stems = apply_model(model, x.to(dev), device=dev, split=True, overlap=overlap, progress=False)[0]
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


_SWIFT_LOCK = threading.Lock()
_SWIFT_DETECTOR: object | None = None


def _get_swift_detector():
    global _SWIFT_DETECTOR
    with _SWIFT_LOCK:
        if _SWIFT_DETECTOR is None:
            import swift_f0

            _SWIFT_DETECTOR = swift_f0.SwiftF0(threads=min(6, os.cpu_count() or 4), spin=False)
        return _SWIFT_DETECTOR


def _predict_swift_f0(y: np.ndarray, sr: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    console.print("[cyan]Đo cao độ[/] (swift-f0, cpu)…")
    res = _get_swift_detector().detect(y, sr, fmin=FMIN_HZ, fmax=FMAX_HZ)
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
    """Triệt tiêu các đốm nhảy nhầm quãng 8 (cả đứng riêng lẻ lẫn chớp nháy ngay giữa câu hát)."""
    out = f0.copy()
    n = len(out)
    midi = np.where(out > 0, 69.0 + 12.0 * np.log2(np.maximum(out, 1e-6) / 440.0), np.nan)
    i = 0
    while i < n:
        if np.isnan(midi[i]):
            i += 1
            continue
        j = i + 1
        while j < n and not np.isnan(midi[j]) and abs(float(midi[j] - midi[j - 1])) < jump_st:
            j += 1
        if j - i <= max_run:
            m_mid = float(np.median(midi[i:j]))
            prev_vals = midi[max(0, i - 15):i]
            prev_vals = prev_vals[~np.isnan(prev_vals)]
            next_vals = midi[j:min(n, j + 15)]
            next_vals = next_vals[~np.isnan(next_vals)]
            neighbors = np.concatenate([prev_vals, next_vals])
            if len(neighbors) >= 3:
                m_nbr = float(np.median(neighbors))
                if abs(m_mid - m_nbr) >= jump_st:
                    out[i:j] = 0.0
        i = j
    return out


def _drop_short_islands(f0: np.ndarray, min_frames: int = 8) -> np.ndarray:
    """Xoá các đốm cao độ rời rạc quá ngắn (< min_frames = 80ms) do nhạc cụ lọt hoặc nhiễu bật tắt."""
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
        if j - i < min_frames:
            out[i:j] = 0.0
        i = j
    return out


def _resolve_harmonic_consensus(f0_primary: np.ndarray, f0_ref: np.ndarray | None,
                                high_unconfirmed_hz: float = 830.0) -> np.ndarray:
    """Đối chiếu chéo giữa tracker chính (torchfcpe) và tham chiếu (swift-f0) để triệt tiêu nhảy hài âm quãng 5 / quãng 8.

    - Nếu primary vọt cao hơn reference >= 4.5 nửa cung (bắt nhầm hài bậc 2/3 khi belt mạnh như E5->B5, G5->C6),
      hạ về fundamental của reference.
    - Nếu primary > high_unconfirmed_hz (~G#5, 830Hz) mà reference không xác nhận (<= 0), coi là hài âm ảo -> 0.
    """
    if f0_ref is None or len(f0_ref) == 0:
        return f0_primary.copy()
    n = min(len(f0_primary), len(f0_ref))
    out = np.asarray(f0_primary[:n], dtype=np.float64).copy()
    ref = np.asarray(f0_ref[:n], dtype=np.float64)

    both = (out > 0) & (ref > 0)
    if np.any(both):
        m_p = 69.0 + 12.0 * np.log2(out[both] / 440.0)
        m_r = 69.0 + 12.0 * np.log2(ref[both] / 440.0)
        fixed = np.where((m_p - m_r) >= 4.5, ref[both], out[both])
        out[both] = fixed

    unconfirmed_high = (out > high_unconfirmed_hz) & (ref <= 0)
    out[unconfirmed_high] = 0.0
    if len(f0_primary) > n:
        tail = np.asarray(f0_primary[n:], dtype=np.float64).copy()
        tail[tail > high_unconfirmed_hz] = 0.0
        out = np.concatenate([out, tail])
    return out


def _gate_singing(f0: np.ndarray, conf: np.ndarray, y_voc: np.ndarray, y_mix: np.ndarray | None,
                  sr: int, hop: int) -> np.ndarray:
    """Chỉ giữ các khung thật sự là giọng hát: đủ to so với đỉnh bài, ít phẳng phổ (không phải tạp âm),
    chiếm ưu thế rõ trước nhạc gốc `mix` (loại nhạc cụ solo lọt qua Demucs), không nhảy quãng/vụn <80ms."""
    import librosa

    n = len(f0)
    if n == 0:
        return f0.copy()
    rms_v = librosa.feature.rms(y=y_voc, frame_length=1024, hop_length=hop)[0]
    rms_v = np.pad(rms_v, (0, max(0, n - len(rms_v))))[:n]
    rms_s = np.convolve(rms_v, np.ones(7, dtype=np.float64) / 7.0, mode="same")
    rms_floor = max(1e-3, float(np.percentile(rms_s, 95)) * 0.28)

    flat = librosa.feature.spectral_flatness(y=y_voc, n_fft=1024, hop_length=hop)[0]
    flat = np.pad(flat, (0, max(0, n - len(flat))), constant_values=1.0)[:n]

    conf_arr = np.asarray(conf, dtype=np.float64)[:n]
    mask = (conf_arr > 0.5) & (rms_s >= rms_floor) & (flat < 0.20) & (f0 >= FMIN_HZ) & (f0 <= FMAX_HZ)

    if y_mix is not None and len(y_mix) > 0:
        rms_m = librosa.feature.rms(y=y_mix, frame_length=1024, hop_length=hop)[0]
        rms_m = np.pad(rms_m, (0, max(0, n - len(rms_m))))[:n]
        k15 = np.ones(15, dtype=np.float64) / 15.0
        vm = np.convolve(rms_v, k15, mode="same") / np.maximum(np.convolve(rms_m, k15, mode="same"), 1e-6)
        mask &= (vm >= 0.42)

    cleaned = np.where(mask, f0[:n], 0.0)
    cleaned = _suppress_octave_spikes(cleaned)
    return _drop_short_islands(cleaned, min_frames=8)


def compute_pitch(vocals: Path, model: str = "tiny", start: float = 0.0,
                  duration: float | None = None, *, mix: Path | None = None, gate: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đo cao độ không cache: ưu tiên torchfcpe -> swift_f0 -> torchcrepe Viterbi -> pyin."""
    import librosa

    vocals = Path(vocals)
    y, sr = librosa.load(str(vocals), sr=16000, mono=True, offset=start, duration=duration)
    hop = int(sr * HOP_S)
    n_target = max(1, len(y) // hop) if len(y) else 0
    if n_target == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    y_mix = None
    if gate:
        if mix is None and vocals.name.startswith("vocals"):
            cand = vocals.parent / "mix44k.wav"
            if cand.is_file():
                mix = cand
        if mix is not None and Path(mix).is_file() and Path(mix).resolve() != vocals.resolve():
            y_mix, _ = librosa.load(str(mix), sr=16000, mono=True, offset=start, duration=duration)

    remote_res = remote_gpu.compute_pitch_remote(vocals, start=start, duration=duration)
    if remote_res is not None:
        t_rem, f0_rem, conf_rem = remote_res
        if gate and len(f0_rem) > 0:
            f0_rem = _gate_singing(np.asarray(f0_rem, dtype=np.float64), np.asarray(conf_rem, dtype=np.float64), y, y_mix, sr, hop)
            t_rem = start + np.arange(len(f0_rem)) * HOP_S
        return t_rem, f0_rem, conf_rem[:len(f0_rem)]

    f0 = conf = None
    f0_sw_ref = None
    for backend in ("fcpe_onnx", "torchfcpe", "swift_f0", "torchcrepe"):
        try:
            if backend == "fcpe_onnx":
                if not onnx_ai.onnx_available():
                    continue
                fcpe_path = onnx_ai.ensure_fcpe_onnx(download=os.environ.get("AUTOCLIP_AUTO_DOWNLOAD_MODELS") == "1")
                if fcpe_path is None or not fcpe_path.is_file():
                    continue
                prov = "cuda" if "CUDAExecutionProvider" in onnx_ai.onnx_providers() else "cpu"
                console.print(f"[cyan]Đo cao độ[/] (FCPE ONNX, {prov})…")
                f0, conf = onnx_ai.predict_fcpe_onnx(y, sr, n_target, model_path=fcpe_path)
                try:
                    f0_sw_ref, _ = _predict_swift_f0(y, sr, n_target)
                except ImportError:
                    f0_sw_ref = None
                break
            if backend == "torchfcpe":
                f0, conf = _predict_fcpe(y, sr, n_target)
                try:
                    f0_sw_ref, _ = _predict_swift_f0(y, sr, n_target)
                except ImportError:
                    f0_sw_ref = None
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

    conf = np.asarray(conf, dtype=np.float64)[:len(f0)]
    if f0_sw_ref is not None:
        f0 = _resolve_harmonic_consensus(f0, f0_sw_ref)
    if gate:
        f0 = _gate_singing(f0, conf, y, y_mix, sr, hop)
    t = start + np.arange(len(f0)) * HOP_S
    return t, f0, conf

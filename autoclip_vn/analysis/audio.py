"""Phân tích nhạc: beat, downbeat, năng lượng, độ lặp lại (gợi ý điệp khúc).

MVP dùng librosa (CPU). Có thể thay bằng beat_this / SongFormer ở giai đoạn sau
mà không đổi schema AudioAnalysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models import AudioAnalysis

GRID_STEP = 0.5
HOP = 512


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.percentile(x, 2), np.percentile(x, 98)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def to_grid(times: np.ndarray, values: np.ndarray, duration: float, step: float = GRID_STEP) -> np.ndarray:
    grid = np.arange(0.0, duration, step)
    if len(times) == 0:
        return np.zeros_like(grid)
    return np.interp(grid, times, values)


def pick_downbeats(beat_times: np.ndarray, beat_strength: np.ndarray, meter: int = 4) -> np.ndarray:
    """Chọn pha (0..meter-1) có lực onset trung bình lớn nhất làm phách mạnh."""
    if len(beat_times) < meter:
        return beat_times.copy()
    scores = [float(np.mean(beat_strength[p::meter])) for p in range(meter)]
    phase = int(np.argmax(scores))
    return beat_times[phase::meter]


def repetition_curve(features: np.ndarray, min_lag: int = 8) -> np.ndarray:
    """Điểm lặp lại cho từng cột (beat) dựa trên ma trận tự tương đồng.

    Điệp khúc lặp nhiều lần nên các beat thuộc điệp khúc có tổng tương đồng cao
    với các vị trí xa (bỏ qua vùng gần đường chéo `min_lag` beat).
    """
    n = features.shape[1]
    if n < 2 * min_lag:
        return np.zeros(n)
    f = features / (np.linalg.norm(features, axis=0, keepdims=True) + 1e-9)
    sim = f.T @ f
    idx = np.arange(n)
    sim[np.abs(idx[:, None] - idx[None, :]) < min_lag] = 0.0
    # Chỉ giữ tương đồng mạnh để tránh mọi đoạn đều "giống nhau một chút".
    thr = np.percentile(sim[sim > 0], 85) if np.any(sim > 0) else 0.0
    rep = np.where(sim >= thr, sim, 0.0).sum(axis=1)
    # Làm mượt theo 4 beat.
    k = np.ones(4) / 4
    rep = np.convolve(rep, k, mode="same")
    return _normalize(rep)


def _fast_load_wav(wav_path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    import librosa

    if wav_path.suffix.lower() == ".wav":
        try:
            import soundfile as sf

            y, sr = sf.read(str(wav_path), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr == target_sr:
                return np.ascontiguousarray(y, dtype=np.float32), sr
        except Exception:  # noqa: BLE001
            pass
    return librosa.load(str(wav_path), sr=target_sr, mono=True)


def analyze_audio(wav_path: Path, sr: int = 22050) -> AudioAnalysis:
    import librosa

    y, sr = _fast_load_wav(wav_path, sr)
    duration = len(y) / sr

    S_pow = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)) ** 2
    mel = librosa.feature.melspectrogram(S=S_pow, sr=sr, hop_length=HOP)
    S_db = librosa.power_to_db(mel, ref=np.max)

    onset_env = librosa.onset.onset_strength(S=S_db, sr=sr, hop_length=HOP)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)
    strength = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)] if len(beat_frames) else np.array([])
    downbeats = pick_downbeats(beat_times, strength)

    rms = librosa.feature.rms(S=np.sqrt(S_pow))[0]
    rms_t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP)
    energy = _normalize(to_grid(rms_t, rms, duration))

    if len(beat_frames) >= 16:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
        mfcc = librosa.feature.mfcc(S=S_db, sr=sr, n_mfcc=13)
        feats = np.vstack([chroma, _normalize(mfcc) * 0.5])
        sync = librosa.util.sync(feats, beat_frames, aggregate=np.median)
        stacked = librosa.feature.stack_memory(sync, n_steps=4, mode="edge")
        rep_beats = repetition_curve(stacked)
        # sync có len(beat_frames)+1 cột: [0, b0), [b0, b1), ...
        col_t = np.concatenate([[0.0], beat_times])
        col_t = col_t[: len(rep_beats)]
        repetition = to_grid(col_t, rep_beats[: len(col_t)], duration)
    else:
        repetition = np.zeros_like(energy)

    return AudioAnalysis(
        tempo=tempo,
        beats=[round(float(t), 3) for t in beat_times],
        downbeats=[round(float(t), 3) for t in downbeats],
        grid_step=GRID_STEP,
        energy=[round(float(v), 4) for v in energy],
        repetition=[round(float(v), 4) for v in repetition],
    )

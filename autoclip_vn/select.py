"""Chọn cửa sổ hay nhất (điệp khúc / cao trào) — hàm thuần, dễ test."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .models import AudioAnalysis, Window, Word

WEIGHTS = {"repetition": 0.35, "hook_rep": 0.2, "energy": 0.25, "hook_energy": 0.1, "position": 0.1}


def _mean(curve: np.ndarray, step: float, a: float, b: float) -> float:
    i, j = int(a / step), max(int(a / step) + 1, int(b / step))
    seg = curve[i:j]
    return float(seg.mean()) if len(seg) else 0.0


def _snap(target: float, points: np.ndarray, tol: float) -> float:
    if len(points) == 0:
        return target
    k = int(np.argmin(np.abs(points - target)))
    return float(points[k]) if abs(points[k] - target) <= tol else target


def _norm_tok(s: str) -> str:
    return re.sub(r"[^\w]", "", s.lower(), flags=re.U)


def lyric_repetition(words: list[Word], duration: float, step: float, n: int = 3) -> np.ndarray:
    """Đoạn lời nào lặp lại nhiều lần trong bài (thường là điệp khúc) có điểm cao."""
    grid = np.zeros(int(np.ceil(duration / step)) + 1)
    toks = [_norm_tok(w.w) for w in words]
    keep = [i for i, t in enumerate(toks) if t]
    if len(keep) < n * 2:
        return grid[:-1]
    grams = [tuple(toks[keep[k + j]] for j in range(n)) for k in range(len(keep) - n + 1)]
    counts = Counter(grams)
    for k, g in enumerate(grams):
        c = counts[g]
        if c < 2:
            continue
        a = words[keep[k]].start
        b = words[keep[k + n - 1]].end
        grid[int(a / step): int(b / step) + 1] += c - 1
    win = max(1, int(4.0 / step))
    grid = np.convolve(grid, np.ones(win) / win, mode="same")
    hi = grid.max()
    return (grid / hi if hi > 0 else grid)[:-1]


def combine_repetition(audio_rep: np.ndarray, lyric_rep: np.ndarray | None, lyric_weight: float = 0.75) -> np.ndarray:
    if lyric_rep is None or len(lyric_rep) == 0 or lyric_rep.max() <= 0:
        return audio_rep
    m = min(len(audio_rep), len(lyric_rep))
    out = audio_rep.copy()
    out[:m] = (1 - lyric_weight) * audio_rep[:m] + lyric_weight * lyric_rep[:m]
    return out


def select_window(audio: AudioAnalysis, total: float, target: float = 30.0,
                  min_len: float = 15.0, forced_start: float | None = None,
                  lyric_rep: list[float] | None = None) -> Window:
    target = min(target, total)
    step = audio.grid_step
    energy = np.asarray(audio.energy)
    rep = combine_repetition(np.asarray(audio.repetition), np.asarray(lyric_rep) if lyric_rep else None)
    downbeats = np.asarray(audio.downbeats) if audio.downbeats else np.asarray(audio.beats)
    beats = np.asarray(audio.beats)

    if forced_start is not None:
        start = _snap(forced_start, beats, 0.5)
        end = min(total, start + target)
        return Window(start=round(start, 3), end=round(end, 3), score=0.0, features={"forced": 1.0})

    starts = downbeats if len(downbeats) else np.arange(0.0, max(total - target, 0.0) + 1e-6, 1.0)
    best: Window | None = None
    for s in starts:
        e = _snap(s + target, downbeats, 2.0)
        e = min(e, total)
        if e - s < min_len or s + min_len > total:
            continue
        f_rep = _mean(rep, step, s, e)
        f_energy = _mean(energy, step, s, e)
        f_hook = _mean(energy, step, s, min(e, s + 3.0))  # 3 giây đầu phải "vào" ngay
        f_hook_rep = _mean(rep, step, s, min(e, s + 6.0))  # mở thẳng vào đoạn lặp (điệp khúc)
        rel = s / total
        f_pos = 0.0 if rel < 0.08 or rel > 0.9 else 1.0  # tránh intro / outro
        feats = {"repetition": f_rep, "hook_rep": f_hook_rep, "energy": f_energy, "hook_energy": f_hook,
                 "position": f_pos}
        score = sum(WEIGHTS[k] * v for k, v in feats.items())
        if best is None or score > best.score:
            best = Window(start=round(float(s), 3), end=round(float(e), 3), score=round(score, 4),
                          features={k: round(v, 4) for k, v in feats.items()})
    if best is None:
        return Window(start=0.0, end=round(target, 3), score=0.0, features={})
    return best


def select_windows(audio: AudioAnalysis, total: float, target_each: float, k: int = 2,
                   min_gap: float = 8.0, lyric_rep: list[float] | None = None) -> list[Window]:
    """Chọn k đoạn không chồng lấn (ví dụ điệp khúc 1 + điệp khúc cuối), trả theo thứ tự thời gian."""
    chosen: list[Window] = []
    blocked: list[tuple[float, float]] = []
    a = audio.model_copy(deep=True)
    for _ in range(k):
        energy = list(a.energy)
        rep = list(a.repetition)
        lrep = list(lyric_rep) if lyric_rep else None
        # Chặn vùng đã chọn bằng cách đặt điểm âm.
        for s, e in blocked:
            i, j = max(0, int((s - min_gap) / a.grid_step)), int((e + min_gap) / a.grid_step) + 1
            for arr in (energy, rep) + ((lrep,) if lrep else ()):
                for q in range(i, min(j, len(arr))):
                    arr[q] = -5.0
        a2 = a.model_copy(update={"energy": energy, "repetition": rep})
        w = select_window(a2, total, target=target_each, min_len=min(12.0, target_each), lyric_rep=lrep)
        if w.score <= 0 or any(not (w.end + min_gap <= s or w.start >= e + min_gap) for s, e in blocked):
            break
        chosen.append(w)
        blocked.append((w.start, w.end))
    return sorted(chosen, key=lambda w: w.start)

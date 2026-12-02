"""Bản nhanh, kết quả giống hệt, của vài phép DSP librosa chạy đơn luồng: HPSS lấy phần harmonic.

`librosa.effects.hpss` lọc trung vị hai lần trên phổ (theo thời gian, theo tần số) bằng MỘT luồng, rồi istft cả hai
thành phần dù chỉ cần harmonic. Ở đây hai bộ lọc chia theo hàng/cột (độc lập nhau, không cần vùng đệm) cho nhiều luồng
(scipy nhả GIL), và chỉ istft phần harmonic. Số học y hệt nên kết quả trùng bit với librosa.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np


def _workers(workers: int | None) -> int:
    if workers is None or workers <= 0:
        from ..threads import effective

        workers = effective() or (os.cpu_count() or 1)
    return max(1, int(workers))


def _chunked_median(S: np.ndarray, size: tuple[int, int], axis: int, workers: int) -> np.ndarray:
    """median_filter(S, size, mode='reflect') song song theo `axis` KHÔNG bị lọc (lọc dọc trục kia nên không cần đệm)."""
    from scipy.ndimage import median_filter

    out = np.empty_like(S)
    n = S.shape[axis]
    parts = min(workers * 2, max(1, n))
    edges = np.linspace(0, n, parts + 1).astype(int)

    def job(a: int, b: int) -> None:
        sl = (slice(a, b), slice(None)) if axis == 0 else (slice(None), slice(a, b))
        median_filter(S[sl], size=size, mode="reflect", output=out[sl])

    if workers == 1 or parts == 1:
        job(0, n)
        return out
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda ab: job(*ab), zip(edges[:-1], edges[1:])))
    return out


def harmonic(y: np.ndarray, kernel_size: int = 31, power: float = 2.0, workers: int | None = None) -> np.ndarray:
    """Tương đương `librosa.effects.hpss(y)[0]` (margin=1) nhưng đa luồng và chỉ dựng phần harmonic."""
    import librosa
    from librosa import util

    w = _workers(workers)
    S = librosa.stft(y)
    mag = np.abs(S)
    harm = _chunked_median(mag, (1, kernel_size), axis=0, workers=w)  # lọc theo thời gian: chia theo hàng tần số
    perc = _chunked_median(mag, (kernel_size, 1), axis=1, workers=w)  # lọc theo tần số: chia theo cột thời gian
    mask = util.softmask(harm, perc, power=power, split_zeros=True)
    return librosa.istft(S * mask, dtype=y.dtype, length=y.shape[-1])


def _pyin_chunk(args):
    """Chạy trong tiến trình con (spawn): pyin một đoạn rồi trả phần thuộc về đoạn này."""
    import librosa

    seg, sr, fmin, fmax, frame_length, hop, start, count = args
    f, v, p = librosa.pyin(seg, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length, hop_length=hop)
    return f[start:start + count], v[start:start + count], p[start:start + count]


def pyin(y: np.ndarray, sr: int, fmin: float, fmax: float, frame_length: int, hop_length: int,
         workers: int | None = None, chunk_s: float = 20.0, overlap_s: float = 2.0):
    """`librosa.pyin` chia đoạn có phần chồng, chạy song song theo TIẾN TRÌNH (spawn: engine chạy bước trong thread
    nên không fork; `pyin` của librosa giữ GIL nên thread không nhanh hơn). Trả (f0, voiced_flag, voiced_prob).

    Viterbi của pYIN chạy tuần tự trên toàn bài; chia thành các đoạn có `overlap_s` giây đệm hai đầu (bỏ đi sau khi
    giải mã) thì đường đi hội tụ về đúng đường toàn bài ở phần giữa. Ranh giới trùng bội số hop nên khung xếp thẳng
    hàng với bản tuần tự.
    """
    import librosa

    w = _workers(workers)
    hop = int(hop_length)
    n_frames = 1 + len(y) // hop  # center=True
    own = max(1, int(round(chunk_s * sr / hop)))
    ov = max(1, int(round(overlap_s * sr / hop)))
    if w == 1 or n_frames <= own * 2:
        return librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length, hop_length=hop)
    parts = max(2, int(np.ceil(n_frames / own)))  # chia đều: không có đoạn cuối quá ngắn
    edges = np.linspace(0, n_frames, parts + 1).astype(int)
    jobs = []
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = max(0, a - ov), min(n_frames, b + ov)
        seg = y[lo * hop:] if hi == n_frames else y[lo * hop: hi * hop]
        jobs.append((seg, sr, fmin, fmax, frame_length, hop, a - lo, b - a))
    import multiprocessing as mp

    with ProcessPoolExecutor(min(w, parts), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(_pyin_chunk, jobs))
    return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
            np.concatenate([r[2] for r in res]))

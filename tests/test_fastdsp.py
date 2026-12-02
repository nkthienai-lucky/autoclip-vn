import numpy as np
import pytest

from autoclip_vn.analysis import fastdsp


def _signal(sr=22050, seconds=6):
    t = np.arange(sr * seconds) / sr
    rng = np.random.default_rng(0)
    y = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)
    y[::5000] += 0.8  # xung đột ngột (thành phần percussive)
    return (y + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


@pytest.mark.parametrize("workers", [1, 4])
def test_fast_harmonic_matches_librosa(workers):
    import librosa

    y = _signal()
    ref, _ = librosa.effects.hpss(y)
    got = fastdsp.harmonic(y, workers=workers)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert np.abs(got - ref).max() < 1e-5


def test_chunked_pyin_matches_serial():
    """pyin chia đoạn (tiến trình spawn) trùng bản tuần tự trừ vài khung sát biên đoạn."""
    import librosa

    sr, hop = 16000, 160
    t = np.arange(sr * 30) / sr
    f = 200 + 150 * np.sin(2 * np.pi * t / 7.0)  # giọng trượt 50..350 Hz
    y = (0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr)).astype(np.float32)
    y[sr * 12: sr * 14] = 0  # một quãng lặng nằm cạnh biên đoạn
    f0, v, p = librosa.pyin(y, fmin=65.0, fmax=1400.0, sr=sr, frame_length=1024, hop_length=hop)
    g0, gv, gp = fastdsp.pyin(y, sr, 65.0, 1400.0, 1024, hop, workers=2, chunk_s=8.0, overlap_s=2.0)
    assert g0.shape == f0.shape and gv.shape == v.shape and gp.shape == p.shape
    np.testing.assert_allclose(gp, p, atol=1e-9)  # xác suất giọng theo khung không phụ thuộc Viterbi
    a, b = np.nan_to_num(f0), np.nan_to_num(g0)
    assert np.mean(np.abs(a - b) > 1e-6) < 0.01
    assert (v != gv).mean() < 0.01

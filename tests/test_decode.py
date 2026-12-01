from pathlib import Path

import cv2
import numpy as np
import pytest

from autoclip_vn.analysis import decode
from autoclip_vn.analysis.shots import detect_shots

FPS = 25
COLORS = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40), (40, 200, 200)]


def _scene(c, i):
    f = np.full((180, 320, 3), c, np.uint8)
    cv2.rectangle(f, (20 + 10 * i, 30), (120 + 10 * i, 130), (255 - c[0], 255 - c[1], 255 - c[2]), -1)
    return f


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    """20 s: 3 cắt cứng (4, 8, 14 s) + 1 dissolve (17-18 s)."""
    path = tmp_path_factory.mktemp("v") / "s.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 180))
    scenes = [_scene(c, i) for i, c in enumerate(COLORS)]
    for n in range(20 * FPS):
        t = n / FPS
        if t < 4:
            f = scenes[0]
        elif t < 8:
            f = scenes[1]
        elif t < 14:
            f = scenes[2]
        elif t < 17:
            f = scenes[3]
        elif t < 18:  # dissolve 1 s sang cảnh cuối
            f = cv2.addWeighted(scenes[3], 1 - (t - 17), scenes[4], t - 17, 0)
        else:
            f = scenes[4]
        vw.write(f)
    vw.release()
    return path


def test_scan_matches_legacy_shots_within_one_frame(clip):
    legacy = detect_shots(clip, 0.0, 20.0)
    res = decode.scan_window(clip, 0.0, 20.0, None)
    assert len(res.shots) == len(legacy) >= 4
    tol = 1.0 / FPS + 1e-6
    for (a, b), (c, d) in zip(res.shots, legacy):
        assert abs(a - c) <= tol and abs(b - d) <= tol


def test_scan_samples_cover_window_at_step(clip):
    res = decode.scan_window(clip, 2.0, 12.0, None, sample_step=0.5)
    ts = [t for t, _ in res.samples]
    assert ts[0] == pytest.approx(2.05) and ts[-1] > 11.0
    gaps = np.diff(ts)
    assert np.allclose(gaps, 0.5, atol=1e-6)


def test_scan_single_decode_pass(clip, monkeypatch):
    opened = []
    real = cv2.VideoCapture

    def counting(*a, **k):
        opened.append(a)
        return real(*a, **k)

    monkeypatch.setattr(cv2, "VideoCapture", counting)
    decode.scan_window(clip, 0.0, 20.0, None)
    assert len(opened) == 1

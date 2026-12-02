from pathlib import Path

import cv2
import numpy as np
import pytest

from autoclip_vn.analysis import decode
from autoclip_vn.analysis.faces import YUNET_PATH, ensure_model
from autoclip_vn.analysis.shots import detect_shots
from autoclip_vn.models import Window
from autoclip_vn.pipeline import plan_clips

try:
    ensure_model()
except Exception:  # offline và chưa có model YuNet
    pytest.skip("YuNet model unavailable offline", allow_module_level=True)

FPS = 25
DEFAULT_SINGLE_PASS = False  # đổi cùng quyết định mặc định trong pipeline.plan_clips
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
    assert ts[0] >= 2.05 and ts[0] - 2.05 <= 1.0 / FPS + 1e-6 and ts[-1] > 11.0
    # thời gian là của khung THỰC (bội của 1/FPS), không phải mốc danh nghĩa
    assert all(abs(t * FPS - round(t * FPS)) < 1e-3 for t in ts)
    gaps = np.diff(ts)
    assert np.all(np.abs(gaps - 0.5) <= 1.0 / FPS + 1e-6)


def test_plan_clips_single_pass_same_shots_as_legacy(clip):
    w = Window(start=0.0, end=20.0, score=1)
    old, _ = plan_clips(clip, w, None, 0.0, "c", single_pass=False)
    new, dbg = plan_clips(clip, w, None, 0.0, "c", single_pass=True)
    assert [(c.src_in, c.src_out) for c in old] == [(c.src_in, c.src_out) for c in new]
    assert [c.crop.mode for c in old] == [c.crop.mode for c in new]
    assert all(d["samples"] >= 2 for d in dbg)


def test_plan_clips_default_path():
    import inspect

    assert inspect.signature(plan_clips).parameters["single_pass"].default is DEFAULT_SINGLE_PASS


def test_scan_single_decode_pass(clip, monkeypatch):
    opened = []
    real = cv2.VideoCapture

    def counting(*a, **k):
        opened.append(a)
        return real(*a, **k)

    monkeypatch.setattr(cv2, "VideoCapture", counting)
    decode.scan_window(clip, 0.0, 20.0, None)
    assert len(opened) == 1


def test_face_sampler_forward_read_matches_seek(clip):
    """FaceSampler._read_at (đi tiếp bằng grab) trả đúng khung như cap.set(POS_MSEC)+read, kể cả lặp mốc và lùi."""
    from autoclip_vn.analysis.faces import FaceSampler

    sam = FaceSampler(clip)
    ref = cv2.VideoCapture(str(clip))
    try:
        for t in (1.0, 1.04, 1.04, 2.5, 3.9, 9.3, 5.0, 5.2, 19.9):  # tiến sát, trùng, xa (seek), lùi (seek), tiến sát
            ok, a = sam._read_at(t)
            ref.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok2, b = ref.read()
            assert ok and ok2 and np.array_equal(a, b), t
    finally:
        sam.close()
        ref.release()

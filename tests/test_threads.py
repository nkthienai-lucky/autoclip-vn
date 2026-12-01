import sys
import types

import pytest

from autoclip_vn import config, threads


def test_ffmpeg_thread_args():
    assert threads.ffmpeg_thread_args(2) == ["-threads", "2", "-filter_threads", "2", "-filter_complex_threads", "2"]
    assert threads.ffmpeg_thread_args(0) == []
    assert threads.whisper_cpu_threads(3) == 3 and threads.whisper_cpu_threads(-1) == 0


def test_configured(monkeypatch):
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    assert threads.configured() == 0
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "4")
    assert threads.configured() == 4
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "abc")
    assert threads.configured() == 0


def test_apply_caps_real_cv2(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(k, "9")
    old = cv2.getNumThreads()
    try:
        threads.apply_thread_caps(3)
        assert cv2.getNumThreads() == 3
    finally:
        cv2.setNumThreads(old)


def test_apply_caps_noop_and_missing_libs(monkeypatch):
    calls = []
    fake = types.SimpleNamespace(setNumThreads=lambda n: calls.append(n))
    monkeypatch.setitem(sys.modules, "cv2", fake)
    threads.apply_thread_caps(0)
    threads.apply_thread_caps(-2)
    assert calls == []
    monkeypatch.setitem(sys.modules, "cv2", None)  # ImportError
    monkeypatch.setitem(sys.modules, "torch", None)
    threads.apply_thread_caps(2)


def test_x264_threads_only_when_set(monkeypatch):
    from autoclip_vn import settings

    base = dict(settings.load())
    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 0})
    assert "-threads" not in config.x264_args()
    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 5})
    a = config.x264_args()
    assert a[a.index("-threads") + 1] == "5"


def test_nvenc_has_no_threads(monkeypatch):
    from autoclip_vn import media, settings

    base = dict(settings.load())
    monkeypatch.setattr(settings, "load", lambda: {**base, "encoder": "auto", "cpu_threads": 5})
    monkeypatch.setattr(config, "torch_device", lambda: "cuda")
    monkeypatch.setattr(media, "has_encoder", lambda n: True)
    args = config.video_encoder_args()
    assert "h264_nvenc" in args and "-threads" not in args


def test_export_command_global_threads(monkeypatch):
    from autoclip_vn.studio import runner

    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "2")
    cmd = runner.export_command("in.mp4", "FC", ["-c:v", "h264_nvenc"], "o.mp4")
    assert cmd[:4] == ["ffmpeg", "-y", "-v", "error"]
    assert cmd.index("-threads") < cmd.index("-i")
    assert cmd.index("-threads") == 4
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    assert "-threads" not in runner.export_command("in.mp4", "FC", [], "o.mp4")


def test_render_thread_args_placement(monkeypatch):
    from autoclip_vn import render

    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "3")
    assert render._thread_args() == threads.ffmpeg_thread_args(3)
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    assert render._thread_args() == []


def test_whisper_cpu_kwargs(monkeypatch):
    from autoclip_vn.analysis import lyrics

    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "4")
    assert lyrics._cpu_kwargs("cpu") == {"cpu_threads": 4}
    assert lyrics._cpu_kwargs("cuda") == {}
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    assert lyrics._cpu_kwargs("cpu") == {}


def test_facesampler_applies_caps(monkeypatch):
    from autoclip_vn.analysis import faces

    got = []
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "2")
    monkeypatch.setattr(faces, "_apply_caps", lambda: got.append(1))
    fake = types.SimpleNamespace(VideoCapture=lambda p: types.SimpleNamespace(get=lambda k: 640),
                                 CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4,
                                 FaceDetectorYN=types.SimpleNamespace(create=lambda *a: object()))
    monkeypatch.setitem(sys.modules, "cv2", fake)
    monkeypatch.setattr(faces, "ensure_model", lambda: "m")
    faces.FaceSampler("v.mp4")
    assert got == [1]

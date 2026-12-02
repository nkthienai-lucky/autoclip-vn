import os
import sys
import types

import pytest

from autoclip_vn import config, threads


def test_whisper_cpu_threads():
    assert not hasattr(threads, "ffmpeg_thread_args")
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
    assert cmd[:4] == ["ffmpeg", "-y", "-v", "error"]
    assert cmd[4:8] == ["-filter_threads", "2", "-filter_complex_threads", "2"]
    assert cmd.index("-threads") == cmd.index("-i") - 2 and cmd[cmd.index("-i") - 1] == "2"
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    assert "-threads" not in runner.export_command("in.mp4", "FC", [], "o.mp4")


def test_render_thread_args_placement(monkeypatch):
    from autoclip_vn import render

    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "3")
    assert render._thread_args() == threads.ffmpeg_global_args(3)
    assert render._in_threads() == ["-threads", "3"]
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


def _inputs_ok(cmd, n="3"):
    idx = [i for i, a in enumerate(cmd) if a == "-i"]
    assert idx
    return all(cmd[i - 2:i] == ["-threads", n] for i in idx)


def test_highnote_every_input_has_threads(monkeypatch):
    from types import SimpleNamespace as NS

    from autoclip_vn import highnote

    clips = [NS(src_in=1.0, duration=2.0), NS(src_in=5.0, duration=3.0)]
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "3")
    cmd = highnote._input_args(clips, "v.mp4", "p.mp4", "o.png", 0.0, 9.0)
    assert cmd.count("-i") == 5 and _inputs_ok(cmd)
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    cmd0 = highnote._input_args(clips, "v.mp4", "p.mp4", "o.png", 0.0, 9.0)
    assert "-threads" not in cmd0 and cmd0 == [a for a in cmd if a not in ("-threads", "3")]


def test_render_build_command_inputs(monkeypatch, tmp_path):
    from autoclip_vn import render
    from autoclip_vn.models import Clip, Crop, EditPlan

    from autoclip_vn.models import Segment, Window

    crop = Crop(mode="center")
    seg = Segment(id="s", window=Window(start=0, end=4, score=1), title="t", start=0, clips=[
        Clip(id="a", src_in=1.0, src_out=3.0, start=0, crop=crop),
        Clip(id="b", src_in=5.0, src_out=7.0, start=2, crop=crop)])
    plan = EditPlan(source_path="s.mp4", segments=[seg])
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "3")
    cmd = render.build_command(plan, 1920, 1080, None, tmp_path / "o.mp4", encoder="libx264")
    assert _inputs_ok(cmd) and "-filter_threads" in cmd
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    cmd0 = render.build_command(plan, 1920, 1080, None, tmp_path / "o.mp4", encoder="libx264")
    assert "-threads" not in cmd0 and "-filter_threads" not in cmd0


def test_x264_env_fallback_and_settings_wins(monkeypatch):
    from autoclip_vn import settings

    base = dict(settings.load())
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "4")
    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 0})
    a = config.x264_args()
    assert a[a.index("-threads") + 1] == "4"
    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 6})
    a = config.x264_args()
    assert a[a.index("-threads") + 1] == "6"


def test_render_panel_encode_gets_threads(monkeypatch, tmp_path):
    from autoclip_vn import pitch_panel

    seen = {}

    class P:
        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd
            seen["frames"] = 0

            def write(b):
                seen["frames"] += 1

            self.stdin = types.SimpleNamespace(write=write, close=lambda: None)

        def wait(self):
            return 0

    monkeypatch.setattr(pitch_panel.subprocess, "Popen", P)
    monkeypatch.setattr(pitch_panel, "PitchPanel", lambda d: types.SimpleNamespace(
        frame=lambda t: types.SimpleNamespace(tobytes=lambda: b"")))
    d = types.SimpleNamespace(duration=0.2)
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "3")
    pitch_panel.render_panel(d, tmp_path / "o.mp4")
    assert seen["frames"] == 6  # số khung vẫn theo duration*fps, không bị lẫn với số luồng
    c = seen["cmd"]
    assert c[c.index("-threads") + 1] == "3" and c.index("-threads") > c.index("-i")
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    pitch_panel.render_panel(d, tmp_path / "o.mp4")
    assert "-threads" not in seen["cmd"]


def test_graph_binds_stage_cpu_cap_to_effective(tmp_path, monkeypatch):
    from autoclip_vn import graph as G
    from autoclip_vn import pitch_panel, render, settings
    from autoclip_vn.analysis import lyrics
    from autoclip_vn.graph import Ctx, Graph, Stage
    from autoclip_vn.res import Budget, Res
    from autoclip_vn.sched import LeaseClient
    from autoclip_vn.trace import Tracer

    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    base = dict(settings.load())
    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 0})
    monkeypatch.setattr(G.db, "record_run", lambda *a: 1)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)

    lc = LeaseClient(tmp_path / "l.db", lambda: Budget(gpu_mb=0, cpu_threads=8, ram_mb=100000, net=4, nvenc=3, gpu_total_mb=0))
    seen = {}

    def stage_cpu(c):
        seen["a_eff"] = threads.effective()
        seen["a_cfg"] = threads.configured()
        seen["render_g"] = render._thread_args()
        seen["render_i"] = render._in_threads()
        seen["whisper"] = lyrics._cpu_kwargs("cpu")
        seen["x264"] = config.x264_args()
        seen["panel_w"] = pitch_panel.panel_workers(960)

    def stage_fb(c):
        seen["fb_eff"] = threads.effective()

    g = Graph([
        Stage("a", stage_cpu, res=Res(cpu_threads=3)),
        Stage("fb", stage_fb, res=Res(gpu_mb=1000), cpu_fallback=stage_fb, cpu_res=Res(cpu_threads=2)),
    ])
    g.run(Ctx(), lc, Tracer())

    assert threads.effective() == 0
    assert seen["a_eff"] == 3 and seen["a_cfg"] == 0
    assert seen["render_g"] == threads.ffmpeg_global_args(3)
    assert seen["render_i"] == ["-threads", "3"]
    assert seen["whisper"] == {"cpu_threads": 3}
    assert seen["x264"][seen["x264"].index("-threads") + 1] == "3"
    assert seen["panel_w"] == 3
    assert seen["fb_eff"] == 2

    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "5")
    with threads.bind_stage_cap(3):
        assert threads.effective() == 5


def test_render_res_widens_x264_lease_on_cpu_and_splits_for_parallel(monkeypatch):
    from autoclip_vn import config, engine

    monkeypatch.setattr(engine.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(config, "torch_device", lambda: "cpu")
    assert engine.render_res()(None).cpu_threads == 8 and engine.render_res()(None).nvenc == 1
    assert engine.render_res(parallel=3)(None).cpu_threads == 5  # 3 x 5 = 15 = ngân sách luồng, không vượt nhân
    monkeypatch.setattr(engine.os, "cpu_count", lambda: 4)
    assert engine.render_res(parallel=3)(None).cpu_threads == 3  # máy nhỏ: kẹp theo nhân-1
    monkeypatch.setattr(config, "torch_device", lambda: "cuda")
    monkeypatch.setattr(engine.os, "cpu_count", lambda: 16)
    assert engine.render_res()(None).cpu_threads == 4  # GPU: NVENC, giữ như trước

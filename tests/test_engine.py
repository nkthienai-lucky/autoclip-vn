import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from autoclip_vn import engine, settings
from autoclip_vn import graph as G
from autoclip_vn.sched import CancelledError, LeaseClient
from autoclip_vn.store import Store
from autoclip_vn.studio import db
from autoclip_vn.studio.runner import STAGES
from tests.engine_stubs import budget, count, install

ROOT = Path(__file__).resolve().parents[1]

OLD_KEYS = {
    "chorus": {"out_dir", "video", "qa", "layout", "timings", "segments", "lyrics_source"},
    "notcao": {"video", "qa", "timings", "peak", "hook"},
}


class Env:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.mp = tmp_path, monkeypatch
        self.cdir = tmp_path / "counts"
        self.runs: list[tuple] = []
        self.events: list = []

    def run(self, kind, **opts):
        self.events.clear()
        self.runs.clear()
        return engine.run_job(kind, "fake.mp4", {"work_dir": str(self.tmp / "work"), "out_dir": str(self.tmp / "out"),
                                                  **opts}, job_id=7, sink=self.events.append)

    def cached(self) -> dict[str, bool]:
        return {r[1]: r[3] for r in self.runs}


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    e = Env(tmp_path, monkeypatch)
    monkeypatch.setattr(G.db, "record_run", lambda *a: e.runs.append(a) or 1)
    install(monkeypatch, e.cdir)
    return e


def test_rerun_with_new_caption_recomputes_only_text_and_render(env):
    env.run("chorus")
    first = env.cached()
    assert not any(first[k] for k in ("audio_analysis", "shots_faces", "lyrics", "copy_llm", "render", "qa"))
    assert (count(env.cdir, "audio_analysis"), count(env.cdir, "shots_faces"), count(env.cdir, "lyrics")) == (1, 2, 2)

    res = env.run("chorus", card_dark="MỚI:")
    c = env.cached()
    assert c["ingest"] and c["audio_analysis"] and c["shots_faces"] and c["lyrics"]
    assert not any(c[k] for k in ("copy_llm", "subtitles_gfx", "render", "qa"))
    assert (count(env.cdir, "audio_analysis"), count(env.cdir, "shots_faces"), count(env.cdir, "lyrics")) == (1, 2, 2)
    assert count(env.cdir, "copy") == 2 and count(env.cdir, "render") == 2
    assert json.loads((Path(res["out_dir"]) / "plan.json").read_text())["hook_card"]["dark"] == "MỚI:"
    names = {e.name for e in env.events if e.status == "cached"}
    assert {"2_phan_tich_nhac", "3_bo_vien_den", "4_lap_chi_muc_loi"} <= names


def test_changed_window_recomputes_only_that_window(env):
    env.run("chorus")
    env.mp.setattr("autoclip_vn.concepts.chorus.select_windows",
                   lambda *a, **k: [Window(start=30.0, end=55.0, score=1.0), Window(start=150.0, end=175.0, score=1.0)])
    env.run("chorus")
    assert count(env.cdir, "shots_faces") == 3 and count(env.cdir, "lyrics") == 3
    assert not env.cached()["shots_faces"] and not env.cached()["lyrics"]


from autoclip_vn.models import Window  # noqa: E402


def test_two_jobs_same_source_analyse_once(env):
    errs = []

    def go():
        try:
            env.mp.setattr(G.db, "record_run", lambda *a: 1)
            engine.run_job("analyze", "fake.mp4", {"work_dir": str(env.tmp / "work"), "out_dir": str(env.tmp / "out")})
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ths = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in ths]
    [t.join(30) for t in ths]
    assert not errs
    assert count(env.cdir, "audio_analysis") == 1


CHILD = textwrap.dedent("""
    import json, sys
    from pathlib import Path
    import pytest
    from tests.engine_stubs import install, budget
    from autoclip_vn import engine
    from autoclip_vn.sched import LeaseClient

    cdir, kind, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    mp = pytest.MonkeyPatch()
    install(mp, cdir, vocals_hang=(mode == "hang"), delay=0.3)
    engine.LeaseClient = lambda p: LeaseClient(p, budget())
    res = engine.run_job(kind, "fake.mp4", {"work_dir": str(cdir / "work"), "out_dir": str(cdir / "out")})
    print("OK", json.dumps(sorted(res)))
""")


def child(tmp_path, kind, mode="run"):
    env = {**os.environ, "AUTOCLIP_DATA": str(tmp_path / "data"), "PYTHONPATH": str(ROOT)}
    return subprocess.Popen([sys.executable, "-c", CHILD, str(tmp_path / "counts"), kind, mode], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_two_processes_same_source_analyse_once(tmp_path):
    ps = [child(tmp_path, "analyze") for _ in range(2)]
    outs = [p.communicate(timeout=120) for p in ps]
    assert [p.returncode for p in ps] == [0, 0], outs
    assert count(tmp_path / "counts", "audio_analysis") == 1


def test_kill_mid_stage_then_rerun_succeeds(env, tmp_path):
    p = child(tmp_path, "notcao", "hang")
    marker = env.cdir / "in_vocals"
    deadline = time.time() + 60
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.1)
    assert marker.exists(), p.poll()
    p.send_signal(signal.SIGKILL)
    p.wait(10)

    lc = LeaseClient(tmp_path / "data" / "studio.db", budget())
    assert lc.usage()["leases"], "tiến trình chết phải để lại lease"
    entry = Store(tmp_path / "work" / ".store")
    assert entry.find("fp_vid", "vocals", 1, {"model": "htdemucs"}, "vocals.wav") is None
    assert lc.reap() >= 1
    assert lc.usage()["leases"] == []

    res = env.run("notcao")
    assert OLD_KEYS["notcao"] <= set(res)
    got = entry.find("fp_vid", "vocals", 1, {"model": "htdemucs"}, "vocals.wav")
    assert got is not None and got.read_bytes() == b"vocals"
    assert not list(got.parent.glob(".tmp-*"))
    assert lc.usage()["leases"] == []


def test_result_keys_compatible(env):
    assert set(env.run("chorus")) == OLD_KEYS["chorus"]
    assert set(env.run("single")) == OLD_KEYS["chorus"]
    assert set(env.run("notcao")) == OLD_KEYS["notcao"]
    assert set(env.run("analyze")) == {"title", "tempo", "duration"}


@pytest.mark.parametrize("kind", ["chorus", "single", "notcao", "analyze"])
def test_emitted_stage_names_match_runner_table(env, kind):
    env.run(kind)
    emitted = {e.name for e in env.events}
    assert emitted == set(STAGES[kind])


def test_panel_rerendered_only_when_llm_renames_song(env):
    env.run("notcao")
    assert count(env.cdir, "panel") == 1
    install(env.mp, env.cdir, llm_song="Tên Khác")
    env.run("notcao", )
    assert count(env.cdir, "panel") == 3  # lần 2: vẽ sớm + vẽ lại sau khi LLM đổi tên


def test_notcao_second_run_uses_cache(env):
    # Ghim thiết bị = CPU để kết quả như nhau trên mọi máy: khi đó bước đo lại trong đoạn cũng dùng CREPE tiny
    # (notcao._refine_model), nên lần chạy đầu gọi pitch_tiny đúng 2 lần (quét cả bài + đo lại trong đoạn).
    env.mp.setattr("autoclip_vn.concepts.notcao.torch_device", lambda: "cpu")
    env.run("notcao")
    assert count(env.cdir, "vocals") == 1 and count(env.cdir, "pitch_tiny") == 2
    env.run("notcao")
    c = env.cached()
    assert c["vocals"] and c["pitch_scan"] and c["audio_analysis"] and c["shots_faces"] and c["lyrics"]
    assert count(env.cdir, "vocals") == 1 and count(env.cdir, "pitch_tiny") == 2
    assert count(env.cdir, "lyrics") == 1 and count(env.cdir, "shots_faces") == 1


def test_gpu_busy_runs_cpu_variant_with_cpu_device(env, monkeypatch):
    from autoclip_vn import config
    from autoclip_vn.concepts import notcao

    seen = []
    real = notcao.separate_vocals

    def spy(*a, **k):
        seen.append(config._force_cpu.get() and config.torch_device())
        return real(*a, **k)

    monkeypatch.setattr(notcao, "separate_vocals", spy)
    monkeypatch.setattr(notcao, "torch_device", lambda: "cuda")  # res: xin GPU
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget(gpu_mb=0, gpu_total_mb=0)))
    env.run("notcao")  # không có VRAM: mọi bước GPU phải rơi về bản CPU và vẫn xong
    assert seen == ["cpu"]


def test_cancel_before_start_raises(env):
    ev = threading.Event()
    ev.set()
    with pytest.raises(CancelledError):
        engine.run_job("chorus", "fake.mp4", {"work_dir": str(env.tmp / "work"), "out_dir": str(env.tmp / "out")},
                       cancel=ev)


RUNNER_CHILD = textwrap.dedent("""
    import sys
    from pathlib import Path
    import pytest
    from tests.engine_stubs import install, budget
    from autoclip_vn import engine
    from autoclip_vn.sched import LeaseClient
    from autoclip_vn.studio import db, runner

    cdir = Path(sys.argv[1])
    mp = pytest.MonkeyPatch()
    install(mp, cdir, vocals_hang=True)
    engine.LeaseClient = lambda p: LeaseClient(p, budget())
    runner.TERM_GRACE_S = 1.0
    jid = db.create("notcao", "fake.mp4", {"work_dir": str(cdir / "work"), "out_dir": str(cdir / "out")})
    sys.exit(runner.main(jid))
""")


def test_runner_sigterm_sets_cancel_waits_grace_then_exits(tmp_path):
    envv = {**os.environ, "AUTOCLIP_DATA": str(tmp_path / "data"), "PYTHONPATH": str(ROOT)}
    p = subprocess.Popen([sys.executable, "-c", RUNNER_CHILD, str(tmp_path / "counts")], cwd=ROOT, env=envv,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    marker = tmp_path / "counts" / "in_vocals"
    deadline = time.time() + 60
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.1)
    assert marker.exists(), p.poll()
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    p.wait(20)
    assert p.returncode == 128 + signal.SIGTERM and time.time() - t0 < 10
    lc = LeaseClient(tmp_path / "data" / "studio.db", budget())
    lc.reap()
    assert lc.usage()["leases"] == []


# ---------- fix round 1 ----------
def _gpu_device(monkeypatch):
    from autoclip_vn import config

    monkeypatch.setattr(config, "torch_device", lambda: "cpu" if config._force_cpu.get() else "cuda")


def test_engine_default_is_legacy_sampler_single_pass_opt_in(env):
    env.run("chorus")
    assert count(env.cdir, "legacy_pass") == 2 and count(env.cdir, "single_pass") == 0
    env.run("chorus", single_pass=True)  # khoá cache khác -> tính lại bằng bộ một lượt
    assert count(env.cdir, "single_pass") == 2 and not env.cached()["shots_faces"]
    env.run("chorus", single_pass=True)
    assert env.cached()["shots_faces"] and count(env.cdir, "single_pass") == 2


def test_cpu_fallback_empty_lyrics_not_cached_and_gpu_result_stored_separately(env, monkeypatch):
    _gpu_device(monkeypatch)
    install(monkeypatch, env.cdir, whisper_empty_on_cpu=True)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget(gpu_mb=0, gpu_total_mb=0)))
    env.run("chorus")  # không VRAM: Whisper chạy bản CPU, rỗng -> không lưu
    assert count(env.cdir, "lyrics") == 2
    env.run("chorus")
    assert count(env.cdir, "lyrics") == 4 and not env.cached()["lyrics"]
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    res = env.run("chorus")  # có GPU: tính lại, lưu dưới khoá thiết bị cuda
    assert count(env.cdir, "lyrics") == 6 and res["lyrics_source"] == "whisper"
    env.run("chorus")
    assert count(env.cdir, "lyrics") == 6 and env.cached()["lyrics"]
    # kết quả GPU không bị đè bởi lần CPU sau đó
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget(gpu_mb=0, gpu_total_mb=0)))
    env.run("chorus")
    assert count(env.cdir, "lyrics") == 6


def _notcao_ctx(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from autoclip_vn.graph import Ctx
    from autoclip_vn.highnote import HNOptions

    src = SimpleNamespace(subtitle_path=None, duration=200.0)
    ts = np.arange(0, 200.0, 0.01)
    return Ctx(opts=HNOptions(), store=Store(tmp_path / "st"), source_fp="fp_x", work=tmp_path,
               results={"audio_analysis": SimpleNamespace(source=src), "pitch_scan": (ts, np.full_like(ts, 440.0))})


def test_pick_window_res_cheap_when_full_refine_cached_and_cpu_variant_reuses_it(tmp_path, monkeypatch):
    import numpy as np

    from autoclip_vn import config
    from autoclip_vn.concepts import notcao

    _gpu_device(monkeypatch)
    monkeypatch.setattr(notcao, "torch_device", config.torch_device)
    ctx = _notcao_ctx(tmp_path)
    win = notcao._choose(ctx)["win"]
    assert notcao.pick_window_res(ctx).gpu_mb == 900  # chưa có cache: xin GPU
    with config.force_cpu():
        assert notcao._refine_model(ctx, win, False) == "tiny"  # CPU, không có full: tiny
    start, dur, prefix, tag = notcao._refine_args(win, False)
    inputs = {"model": "full", "start": engine.f3(start), "duration": engine.f3(dur), "src": tag}
    ctx.store.get_or_build("fp_x", "pitch", notcao.PITCH_VERSION, inputs,
                           lambda t: np.savez_compressed(t, t=[0.0], f0=[0.0], conf=[0.0]),
                           filename="pitch.npz")
    r = notcao.pick_window_res(ctx)
    assert r.gpu_mb == 0  # đã có full: không cần GPU
    with config.force_cpu():
        assert notcao._refine_model(ctx, win, False) == "full"  # bản CPU dùng lại full đã có


def test_legacy_wav_integrity(tmp_path):
    from autoclip_vn.graph import Ctx

    ctx = Ctx(store=Store(tmp_path / "st"), source_fp="fp_x", work=tmp_path)
    (tmp_path / "vocals.wav").write_bytes(b"RIFF-truncated")
    assert engine.legacy_file(ctx, "vocals.wav") is None
    import numpy as np
    import soundfile as sf

    sf.write(str(tmp_path / "vocals.wav"), np.zeros(1600, dtype="float32"), 16000)
    assert engine.legacy_file(ctx, "vocals.wav") is not None


def test_run_job_honours_installed_tracer_without_sink(env):
    from autoclip_vn import trace

    t = trace.Tracer()
    with trace.installed(t):
        engine.run_job("analyze", "fake.mp4", {"work_dir": str(env.tmp / "work"), "out_dir": str(env.tmp / "out")})
    assert "1_nap_nguon" in t.timings and "2_phan_tich_nhac" in t.timings


def test_real_ingest_cached_flag_reflects_actual_copy(tmp_path):
    from autoclip_vn.ingest import ingest

    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=1:s=64x64:r=10", str(clip)], check=True)
    r1, r2 = {}, {}
    ingest(str(clip), tmp_path / "w", r1)
    ingest(str(clip), tmp_path / "w", r2)
    assert r1.get("fetched") is True and not r2.get("fetched")


def test_lyrics_res_covers_window_demucs_in_fast_scan(tmp_path, monkeypatch):
    """Quét nhanh + không phụ đề + chưa cache: bước lời tự tách giọng đoạn bằng Demucs nên lease phải >= 2500MB."""
    import numpy as np

    from autoclip_vn import config
    from autoclip_vn.concepts import notcao

    _gpu_device(monkeypatch)
    monkeypatch.setattr(notcao, "torch_device", config.torch_device)
    monkeypatch.setattr(notcao, "_fast_scan", lambda: True)
    ctx = _notcao_ctx(tmp_path)
    ctx.results["pick_window"] = {"win": Window(start=30.0, end=62.0, score=1.0)}
    ctx.results["audio_analysis"].source.subtitle_path = None
    assert notcao.lyrics_res(ctx).gpu_mb == 2500  # max(whisper 2200, demucs 2500)
    ctx.store.get_or_build("fp_x", "vocals_win", 1, {"model": "htdemucs", "start": "30.000", "duration": "32.000"},
                           lambda t: t.write_bytes(b"v"), filename="vocals.wav")
    assert notcao.lyrics_res(ctx).gpu_mb == 2200  # đã có giọng đoạn: chỉ Whisper
    monkeypatch.setattr(notcao, "_fast_scan", lambda: False)
    assert notcao.lyrics_res(ctx).gpu_mb == 2200

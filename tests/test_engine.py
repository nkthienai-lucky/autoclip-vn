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
    env.run("notcao")
    assert count(env.cdir, "vocals") == 1 and count(env.cdir, "pitch_tiny") == 1
    env.run("notcao")
    c = env.cached()
    assert c["vocals"] and c["pitch_scan"] and c["audio_analysis"] and c["shots_faces"] and c["lyrics"]
    assert count(env.cdir, "vocals") == 1 and count(env.cdir, "pitch_tiny") == 1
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

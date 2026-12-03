"""Concept compare (hai giọng): không cần GPU/mạng (stub trong engine_stubs)."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autoclip_vn import engine, settings
from autoclip_vn import graph as G
from autoclip_vn.analysis.notes import NoteEvent
from autoclip_vn.concepts import compare, registry
from autoclip_vn.pitch_panel import PanelData
from autoclip_vn.sched import LeaseClient
from autoclip_vn.studio import db
from autoclip_vn.studio.runner import STAGES
from tests.engine_stubs import budget, count, install


class Env:
    def __init__(self, tmp_path, mp):
        self.tmp, self.mp, self.cdir = tmp_path, mp, tmp_path / "counts"
        self.events, self.runs = [], []

    def run(self, kind="compare", source="a.mp4", **opts):
        self.events.clear()
        self.runs.clear()
        return engine.run_job(kind, source, {"work_dir": str(self.tmp / "work"), "out_dir": str(self.tmp / "out"),
                                             **opts}, job_id=7, sink=self.events.append)

    def cached(self):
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


# ---------- tuỳ chọn / nguồn ----------
def test_registered_with_second_source():
    c = registry.get("compare")
    assert c.needs_second_source and list(c.stages) == STAGES["compare"]
    assert "source_b" in [o.name for o in c.options]


def test_opts_same_source_rejected():
    o = compare.make_opts({"source_b": "x.mp4", "duration": 20})
    assert o.source_b == "x.mp4" and o.duration == 20
    with pytest.raises(ValueError, match="hai nguồn phải khác nhau"):
        compare.check_sources(o, "x.mp4")
    compare.check_sources(o, "y.mp4")
    with pytest.raises(ValueError, match="nguồn thứ hai"):
        compare.check_sources(compare.make_opts({}), "y.mp4")


def test_run_job_rejects_missing_or_equal_source_b(env):
    with pytest.raises(ValueError, match="nguồn thứ hai"):
        env.run()
    with pytest.raises(ValueError, match="hai nguồn phải khác nhau"):
        env.run(source_b="a.mp4")


# ---------- thuật toán căn ----------
def test_align_offset_recovers_shift_and_flags_unrelated():
    rng = np.random.default_rng(0)
    a = (rng.random(1200) > 0.5).astype(float)
    a = np.convolve(a, np.ones(15) / 15, mode="same")
    b = np.concatenate([np.zeros(50), a])[:1200]  # B chậm hơn A 5.0s
    off, corr = compare.align_offset(a, b)
    assert off == pytest.approx(5.0, abs=0.11) and corr > 0.6
    c = np.convolve((rng.random(1200) > 0.5).astype(float), np.ones(15) / 15, mode="same")
    assert compare.align_offset(a, c)[1] < compare.CORR_MIN
    assert compare.align_offset(np.ones(100), np.ones(100)) == (0.0, 0.0)


def test_fit_window_contains_peak_and_exact_length():
    from autoclip_vn.models import Window

    pk = NoteEvent(100.0, 103.0, 70.0)
    s, e = compare.fit_window(Window(start=0, end=200, score=1), pk, 200.0, 30.0)
    assert e - s == pytest.approx(30.0) and s <= pk.start and pk.end <= e
    s, e = compare.fit_window(Window(start=0, end=10, score=1), NoteEvent(1, 2, 60), 20.0, 30.0)
    assert (s, e) == (0.0, 20.0)  # bài ngắn hơn đoạn yêu cầu


# ---------- panel thật (ffmpeg, không GPU) ----------
def _pd(duration, shift):
    t = np.arange(0, duration, 0.01)
    m = 62 + 6 * np.sin(t * 2 + shift)
    ev = [NoteEvent(0.5, 1.2, 62.0 + shift), NoteEvent(1.4, 2.0, 68.0 + shift)]
    return PanelData(times=t, midi=m, events=ev, peak=ev[1], y_lo=54.0, y_hi=74.0, song="Chiều mưa", artist="",
                     duration=duration)


def test_render_compare_makes_1080_wide_video_of_duration(tmp_path):
    from autoclip_vn.compare_panel import render_compare

    out = render_compare(_pd(2.0, 0.0), _pd(2.0, 1.0), tmp_path / "p.mp4", ("Người A", "Người B"))
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height:format=duration", "-of", "csv=p=0", str(out)],
                        capture_output=True, text=True, check=True).stdout.split()
    w, h = pr[0].split(",")[:2]
    assert (int(w), int(h)) == (1080, 1920)
    assert float(pr[1]) == pytest.approx(2.0, abs=0.15)


def test_compare_battle_bar_renders_four_distinct_acts():
    import numpy as np
    from autoclip_vn.compare_panel import CompareBattleBar

    bar = CompareBattleBar(
        _pd(3.0, 0.0), _pd(3.0, 2.0), ("Ca sĩ A", "Ca sĩ B"),
        round_d=3.0, trans_s=0.6, verdict_s=2.0, same_song=False, total_d=8.6,
    )
    acts = [np.asarray(bar.frame(t)) for t in (1.5, 3.3, 5.1, 7.6)]
    assert all(img.shape == (440, 1080, 3) for img in acts)
    # Mỗi hồi (Lượt A, VS, Lượt B, Bảng điểm) cho hình ảnh khác hẳn nhau.
    for idx in range(len(acts) - 1):
        assert np.mean(np.abs(acts[idx].astype(np.int16) - acts[idx + 1].astype(np.int16))) > 3.0


# ---------- đồ thị với stub ----------
def test_compare_runs_with_stubs_and_result_shape(env):
    res = env.run(source_b="b.mp4", duration=30)
    assert {"video", "highest", "window", "warnings", "qa", "offset", "corr"} <= set(res)
    assert set(res["highest"]) == {"a", "b"} and res["window"][1] - res["window"][0] == pytest.approx(30.0)
    assert {e.name for e in env.events} == set(STAGES["compare"])
    assert count(env.cdir, "ingest") == 2 and count(env.cdir, "vocals") == 2


def test_compare_second_run_cached_per_source_and_shared(env):
    env.run(source_b="b.mp4")
    env.run(source_b="b.mp4")
    c = env.cached()
    assert all(c[f"{k}_{s}"] for k in ("ingest", "audio", "vocals", "pitch") for s in "ab")
    assert count(env.cdir, "vocals") == 2 and count(env.cdir, "pitch_tiny") == 2
    # concept khác trên cùng nguồn A dùng lại cache tách giọng/đo cao độ
    env.run("notcao", source="a.mp4")
    assert count(env.cdir, "vocals") == 2 and env.cached()["vocals"] and env.cached()["pitch_scan"]


def test_compare_length_mismatch_warns_but_renders(env, monkeypatch):
    from autoclip_vn import ingest as ingest_mod

    real = ingest_mod.ingest

    def short_b(source, root, report=None):
        info, work = real(source, root, report)
        return (info.model_copy(update={"duration": 60.0}) if "short" in source else info), work

    monkeypatch.setattr(ingest_mod, "ingest", short_b)
    res = env.run(source_b="short.mp4")
    assert Path(res["video"]).exists()
    assert any("chênh lệch" in w for w in res["warnings"])


# ---------- API / CLI ----------
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    from autoclip_vn.studio import app as appmod

    appmod._fails.clear()
    return TestClient(appmod.app)


def test_api_validates_source_b(client, tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(b"x")
    b.write_bytes(b"y")
    post = lambda **o: client.post("/api/jobs", json={"kind": "compare", "sources": [str(a)], "options": o})  # noqa: E731
    assert post().status_code == 422  # thiếu source_b
    assert post(source_b=str(a)).status_code == 422  # trùng nguồn
    assert post(source_b="not a source").status_code == 422  # không phải link/file hợp lệ
    assert post(source_b=str(tmp_path / "c.txt")).status_code == 422
    r = post(source_b=str(b))
    assert r.status_code == 200
    assert db.get(r.json()["ids"][0])["options"]["source_b"] == str(b.resolve())
    ok = client.post("/api/jobs", json={"kind": "compare", "sources": [str(a)],
                                        "options": {"source_b": "ytsearch1:bản cover"}})
    assert ok.status_code == 200


def test_cli_run_passes_validated_source_b(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from autoclip_vn.cli import app

    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(b"x")
    b.write_bytes(b"y")
    seen = {}
    monkeypatch.setattr(engine, "run_job", lambda kind, source, opts, **k: seen.update(kind=kind, opts=opts) or {})
    r = CliRunner().invoke(app, ["run", "compare", str(a), "--source-b", str(a)])
    assert r.exit_code != 0 and not seen
    r = CliRunner().invoke(app, ["run", "compare", str(a)])
    assert r.exit_code != 0 and not seen
    r = CliRunner().invoke(app, ["run", "compare", str(a), "--source-b", str(b), "-o", "duration=20"])
    assert r.exit_code == 0, r.output
    assert seen["opts"]["source_b"] == str(b.resolve()) and seen["opts"]["duration"] == 20.0
    assert compare.make_opts(seen["opts"]).source_b == str(b.resolve())  # engine._opts giữ source_b


def test_compare_job_records_both_fps_and_gc_protects_b(env, tmp_path):
    from autoclip_vn import gc

    jid = db.create("compare", "a.mp4", {})
    engine.run_job("compare", "a.mp4", {"work_dir": str(env.tmp / "work"), "out_dir": str(env.tmp / "out"),
                                         "source_b": "b.mp4"}, job_id=jid)
    fps = set(db.get(jid)["fp"].split(","))
    assert fps == {"fp_vid_a_mp4", "fp_vid_b_mp4"}
    db.update(jid, status="running")
    act = gc.active_from_conn(db.conn())
    assert fps <= act.busy and act.unknown == ""
    single = db.create("notcao", "a.mp4", {})
    engine.run_job("notcao", "a.mp4", {"work_dir": str(env.tmp / "work"), "out_dir": str(env.tmp / "out")},
                   job_id=single)
    assert "," not in db.get(single)["fp"]  # job một nguồn giữ một vân tay

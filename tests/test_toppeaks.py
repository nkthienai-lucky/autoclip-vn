"""Concept toppeaks (top cao trào đếm ngược): không cần GPU/mạng (stub trong engine_stubs)."""

from pathlib import Path

import numpy as np
import pytest

from autoclip_vn import countdown, engine, settings
from autoclip_vn import graph as G
from autoclip_vn.analysis.notes import NoteEvent, midi_to_hz
from autoclip_vn.concepts import notcao, registry, toppeaks
from autoclip_vn.sched import LeaseClient
from autoclip_vn.studio import db
from autoclip_vn.studio.runner import STAGES
from tests.engine_stubs import budget, count, install


def ev(start, midi, hold=1.0):
    return NoteEvent(start, start + hold, midi)


# ---------- rank_peaks ----------
def test_rank_peaks_orders_by_pitch_then_hold():
    events = [ev(10, 65), ev(40, 70, 0.6), ev(70, 70, 1.5), ev(100, 72), ev(130, 60)]
    got = toppeaks.rank_peaks(events, 3, 12.0)
    assert [(e.start, e.midi) for e in got] == [(100, 72), (70, 70), (40, 70)]


def test_rank_peaks_dedupes_close_peaks_keeps_higher():
    events = [ev(50, 74), ev(53, 73), ev(60, 72), ev(120, 70)]
    got = toppeaks.rank_peaks(events, 3, 12.0)
    assert [e.start for e in got] == [50, 120]  # 53 và 60 cách 50 dưới 12s
    assert all(abs(a.start - b.start) >= 12.0 for i, a in enumerate(got) for b in got[i + 1:])


def test_rank_peaks_fewer_than_count_and_empty():
    assert len(toppeaks.rank_peaks([ev(5, 70), ev(100, 66)], 5, 12.0)) == 2
    assert toppeaks.rank_peaks([], 3, 12.0) == []
    short = [ev(5, 70, 0.2), ev(50, 69, 0.3)]  # toàn nốt ngắn: vẫn dùng được
    assert len(toppeaks.rank_peaks(short, 3, 12.0)) == 2


def test_opts_range_validation():
    assert toppeaks.Opts().count == 3
    assert toppeaks.make_opts({"count": 5, "clip_seconds": 10}).clip_seconds == 10
    for bad in ({"count": 9}, {"count": 2}, {"count": 3.5}, {"clip_seconds": 3}, {"clip_seconds": 99}):
        with pytest.raises(ValueError):
            toppeaks.Opts(**bad)
    with pytest.raises(ValueError):
        registry.validate_options("toppeaks", {"count": 9})
    with pytest.raises(ValueError, match="Tuỳ chọn không hợp lệ"):
        registry.validate_options("toppeaks", {"duration": 30})


def test_peak_window_contains_peak_and_length():
    w = toppeaks.peak_window(NoteEvent(100.0, 101.5, 72), 200.0, 8.0)
    assert w.duration == pytest.approx(8.0) and w.start <= 100.0 and w.end >= 101.5
    w = toppeaks.peak_window(NoteEvent(1.0, 2.0, 72), 200.0, 8.0)
    assert w.start == 0.0 and w.duration == pytest.approx(8.0)
    w = toppeaks.peak_window(NoteEvent(197.0, 199.0, 72), 200.0, 8.0)
    assert w.end == 200.0 and w.duration == pytest.approx(8.0)


# ---------- thẻ đếm ngược ----------
def test_countdown_card_and_badge_sizes():
    c = countdown.card(3, 3, "La4", 540, 960)
    assert c.size == (540, 960) and c.getbbox() is not None
    assert countdown.card(1, 3, "La4", 540, 960).tobytes() != c.tobytes()
    b = countdown.badge(2, 3, "Do5", 540, 960)
    assert b.mode == "RGBA" and b.size == (540, 960) and b.getchannel("A").getbbox() is not None
    with pytest.raises(ValueError):
        countdown.card(4, 3, "La4")


# ---------- đồ thị với stub ----------
class Env:
    def __init__(self, tmp_path, mp):
        self.tmp, self.mp, self.cdir = tmp_path, mp, tmp_path / "counts"
        self.events, self.runs = [], []

    def run(self, **opts):
        self.events.clear()
        self.runs.clear()
        return engine.run_job("toppeaks", "a.mp4", {"work_dir": str(self.tmp / "work"), "out_dir": str(self.tmp / "out"),
                                                    **opts}, job_id=7, sink=self.events.append)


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


def _melody(mp, notes):
    def fake_pitch(vocals, model="tiny", start=0.0, duration=None):
        n = int((duration or 200.0) * 100)
        t = start + np.arange(n) * 0.01
        f0 = np.zeros(n)
        for s, m in notes:
            f0[int(s * 100):int((s + 1.0) * 100)] = midi_to_hz(m)
        return t, f0, np.ones(n)

    mp.setattr(notcao, "compute_pitch", fake_pitch)


def test_registered_stages_match_build_graph():
    c = registry.get("toppeaks")
    assert list(c.stages) == STAGES["toppeaks"] and not c.needs_second_source
    assert [o.name for o in c.options][:3] == ["count", "clip_seconds", "min_gap"]


def test_toppeaks_full_run_orders_countdown_and_emits_all_stages(env):
    _melody(env.mp, [(20, 66), (50, 74), (53, 73), (90, 70), (130, 72), (170, 68)])
    res = env.run(count=3)
    assert [p["note"] for p in res["peaks"]][0].startswith("D")  # midi 74
    assert [p["rank"] for p in res["peaks"]] == [1, 2, 3]
    assert [p["start"] for p in res["peaks"]] == [50.0, 130.0, 90.0]  # 53 bị loại (gần 50)
    assert res["warnings"] == [] and Path(res["video"]).exists() and res["qa"]["ok"]
    assert {e.name for e in env.events} == set(STAGES["toppeaks"])
    assert count(env.cdir, "shots_faces") == 3 and count(env.cdir, "concat") == 1
    out = Path(res["video"]).parent
    assert all((out / f"seg_{i}.mp4").exists() for i in (1, 2, 3))
    assert (out / "concat.txt").read_text().count("seg_") == 3
    order = [Path(line.split("'")[1]).name for line in (out / "concat.txt").read_text().splitlines()]
    assert order == ["seg_3.mp4", "seg_2.mp4", "seg_1.mp4"]  # #3 -> #1


def test_toppeaks_fewer_peaks_than_count_warns_not_crash(env):
    res = env.run(count=5)  # stub: một nốt dài duy nhất
    assert len(res["peaks"]) == 1 and Path(res["video"]).exists()
    assert any("1/5" in w for w in res["warnings"])


def test_toppeaks_no_notes_raises_clear_error(env):
    def silent(vocals, model="tiny", start=0.0, duration=None):
        n = int((duration or 200.0) * 100)
        return start + np.arange(n) * 0.01, np.zeros(n), np.zeros(n)

    env.mp.setattr(notcao, "compute_pitch", silent)
    with pytest.raises(RuntimeError, match="nốt"):
        env.run()


def test_toppeaks_rejects_bad_count_before_work(env):
    with pytest.raises(ValueError):
        env.run(count=9)
    assert count(env.cdir, "ingest") == 0


def test_toppeaks_shares_cache_with_notcao_and_records_fp(env):
    from autoclip_vn import gc

    jid = db.create("toppeaks", "a.mp4", {})
    engine.run_job("toppeaks", "a.mp4", {"work_dir": str(env.tmp / "work"), "out_dir": str(env.tmp / "out")}, job_id=jid)
    first = count(env.cdir, "vocals"), count(env.cdir, "pitch_tiny")
    env.run()
    assert (count(env.cdir, "vocals"), count(env.cdir, "pitch_tiny")) == first
    assert db.get(jid)["fp"] == "fp_vid_a_mp4"
    db.update(jid, status="running")
    assert "fp_vid_a_mp4" in gc.active_from_conn(db.conn()).busy


# ---------- vòng sửa 1 ----------
def test_rank_peaks_effective_gap_is_at_least_clip_seconds():
    events = [ev(50, 74), ev(58, 73), ev(80, 72)]
    assert [e.start for e in toppeaks.rank_peaks(events, 3, 4.0, 10.0)] == [50, 80]  # 58 chồng đoạn 10s của 50
    assert [e.start for e in toppeaks.rank_peaks(events, 3, 4.0)] == [50, 58, 80]  # không truyền clip_seconds: như cũ


def _run_concat(env, probes):
    cmds = []
    env.mp.setattr(toppeaks, "_ffmpeg", lambda cmd: cmds.append(cmd) or Path(cmd[-1]).write_bytes(b"v"))
    it = iter(probes)
    env.mp.setattr(toppeaks, "_probe", lambda p: next(it))
    _melody(env.mp, [(20, 66), (50, 74), (90, 70)])
    res = env.run(count=3)
    return cmds[0], res


def test_concat_copies_video_when_segments_match(env):
    same = {"video": {"codec_name": "h264", "profile": "High"}, "audio": {"codec_name": "aac"}}
    cmd, res = _run_concat(env, [same] * 3)
    assert cmd[cmd.index("-c:v") + 1] == "copy"
    assert cmd[cmd.index("-t") + 1] == f"{3 * (toppeaks.CARD_S + 8.0):.3f}"


def test_concat_reencodes_when_segments_differ(env):
    a = {"video": {"codec_name": "h264", "profile": "High"}, "audio": {"codec_name": "aac"}}
    b = {"video": {"codec_name": "h264", "profile": "Main"}, "audio": {"codec_name": "aac"}}
    cmd, res = _run_concat(env, [a, b, a])
    assert "copy" not in cmd[cmd.index("-c:v"):cmd.index("-af")] and "libx264" in cmd
    assert "-t" in cmd and Path(res["video"]).exists()


def test_concat_list_escapes_single_quote(env):
    env.mp.setattr(toppeaks, "_ffmpeg", lambda cmd: Path(cmd[-1]).write_bytes(b"v"))
    assert toppeaks._q_concat(Path("/a/it's/x.mp4")) == "/a/it'\\''s/x.mp4"


def test_concat_probe_failure_falls_back_to_reencode(env):
    from autoclip_vn.media import FFmpegError

    def boom(p):
        raise FFmpegError("ffprobe failed")

    def garbage(p):
        return json_loads("not json")

    from json import loads as json_loads

    for bad in (boom, garbage):
        cmds = []
        env.mp.setattr(toppeaks, "_ffmpeg", lambda cmd: cmds.append(cmd) or Path(cmd[-1]).write_bytes(b"v"))
        env.mp.setattr(toppeaks, "_probe", bad)
        _melody(env.mp, [(20, 66), (50, 74), (90, 70)])
        env.run(count=3)
        assert "libx264" in cmds[0] and "copy" not in cmds[0][cmds[0].index("-c:v"):cmds[0].index("-af")]


def test_warning_reports_effective_gap(env):
    res = env.run(count=5, min_gap=5, clip_seconds=10)
    assert any("≥ 10s" in w for w in res["warnings"])

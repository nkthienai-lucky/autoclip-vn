"""Chỉnh tay Đo nốt cao: artifact notcao_edit.json, áp chỉnh sửa, dựng lại, bố cục theo tỉ lệ, API/CLI.

Dùng `tests/engine_stubs` (không GPU/mạng); riêng đường cao độ được thay bằng giai điệu có vài nốt rõ ràng.
"""

from __future__ import annotations

import contextvars
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autoclip_vn import aspects, engine, media, notcao_edit as NE, settings
from autoclip_vn import graph as G
from autoclip_vn.analysis.notes import hz_to_midi, median_smooth, midi_to_hz, sustained_notes
from autoclip_vn.concepts import notcao
from autoclip_vn.editing import EditError
from autoclip_vn.models import Clip, Crop
from autoclip_vn.sched import LeaseClient
from autoclip_vn.studio import db, runner
from autoclip_vn.studio.validate import clean_notcao_edits
from tests.engine_stubs import bump, budget, count, install

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")
OLD_MSG = "dự án này tạo trước D3"
# (bắt đầu, kết thúc, midi) trong nguồn 200 s; nốt đỉnh A4 (69) tại 50–52 s -> cửa sổ concept 28–60 s.
NOTES = [(5.0, 6.0, 57), (30.0, 31.0, 60), (45.0, 46.5, 64), (50.0, 52.0, 69), (55.0, 56.0, 62), (70.0, 71.0, 59)]


def melody(vocals, model="tiny", start=0.0, duration=None):
    n = int(round((duration or 200.0) * 100))
    t = start + np.arange(n) * 0.01
    f0 = np.zeros(n)
    for a, b, m in NOTES:
        f0[(t >= a - 1e-9) & (t < b - 1e-9)] = midi_to_hz(m)
    return t, f0, np.ones(n)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN", "AUTOCLIP_BIND"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    monkeypatch.setattr(G.db, "record_run", lambda *a: 1)
    cdir = tmp_path / "counts"
    install(monkeypatch, cdir)

    def pitch(*a, **k):
        bump(cdir, "pitch")
        return melody(*a, **k)

    monkeypatch.setattr(notcao, "compute_pitch", pitch)
    monkeypatch.setattr(notcao, "_fast_scan", lambda: False)
    monkeypatch.setattr(media, "video_info",
                        lambda p: {"width": 1920, "height": 1080, "duration": 200.0, "fps": 30, "has_audio": True})
    return tmp_path


def run_concept(tmp: Path) -> Path:
    res = engine.run_job("notcao", "fake.mp4", {"work_dir": str(tmp / "work"), "out_dir": str(tmp / "out")})
    return Path(res["video"]).parent


@pytest.fixture()
def project(env):
    d = run_concept(env).resolve()
    jid = db.create("notcao", "fake.mp4", {}, out_dir=str(d))
    db.update(jid, status="done")
    return jid, d


@pytest.fixture()
def client(env, monkeypatch):
    from autoclip_vn.studio import app as appmod

    monkeypatch.setattr(appmod, "ROOT", env)
    appmod._fails.clear()
    return TestClient(appmod.app)


def events_of(d: Path) -> list[dict]:
    return [e.model_dump(include={"start", "end", "midi"}) for e in NE.load(d).events]


def with_note(d: Path, i: int, **change) -> list[dict]:
    ev = events_of(d)
    ev[i] = {**ev[i], **change}
    return ev


def snapshot(d: Path) -> dict[str, bytes]:
    return {n: (d / n).read_bytes() for n in ("video.mp4", "notcao_edit.json", "caption.txt", "subs.ass")}


# ---------- artifact ----------
def test_notcao_run_writes_edit_artifact(env):
    d = run_concept(env)
    a = NE.load(d)
    assert a.version == 1 and a.source.fp == "fp_vid" and Path(a.source.path).is_absolute()
    assert (a.source.width, a.source.height, a.source.content_box) == (1920, 1080, (0, 0, 1920, 1080))
    assert (a.window.start, a.window.end) == (28.0, 60.0)
    ts, f0, _ = melody(None, "tiny", 28.0, 32.0)
    expected = [e for e in sustained_notes(ts, median_smooth(hz_to_midi(f0), 5)) if 28.0 <= e.start and e.end <= 60.0]
    assert [(e.start, e.end, e.midi) for e in a.events] == [
        (round(e.start, 3), round(e.end, 3), round(e.midi, 2)) for e in expected]
    ctx = engine.mini_ctx(a.source.path, env / "work")
    ctx.opts = notcao.make_opts({})
    ctx.results = {"audio_analysis": type("I", (), {"source": type("S", (), {"subtitle_path": None, "duration": 200.0})()})(),
                   "pitch_scan": melody(None)[:2]}
    pk = notcao._choose(ctx)["pk"]
    got = NE.peak(a)
    assert got.start == pytest.approx(pk.start, abs=0.02) and got.midi == pytest.approx(pk.midi, abs=0.01)
    assert "peak" not in json.loads((d / "notcao_edit.json").read_text(encoding="utf-8"))
    assert a.series.dt == 0.02 and len(a.series.midi) == pytest.approx(10000, abs=2)
    assert a.series.midi[0] is None and a.series.midi[int(51 / 0.02)] == 69.0
    assert a.copy.hook and "A4" in a.copy.hook and a.brand
    assert a.y_range is None
    # artifact đi vòng qua đúng bộ kiểm tra của bản nháp
    from autoclip_vn.studio.validate import clean_notcao_state

    clean_notcao_state(NE.notcao_to_doc(a))


def test_artifact_peak_survives_higher_note_ignored_by_concept():
    from autoclip_vn.analysis.notes import NoteEvent
    from autoclip_vn.models import Window

    pk = NoteEvent(20.0, 21.0, 69.0)
    blip = NoteEvent(12.0, 12.4, 74.0)  # concept bỏ qua (đoạn dẫn / nốt chớp)
    out = NE.artifact_events([blip, pk, NoteEvent(25.0, 26.0, 60.0)], pk, Window(start=10, end=40, score=1))
    assert [e.midi for e in out] == [69.0, 60.0]


def test_merge_series_prefers_refined():
    scan_t = np.arange(0, 10, 0.01)
    scan = np.full_like(scan_t, 60.0)
    ref_t = np.arange(4, 6, 0.01)
    ref = np.full_like(ref_t, 72.004)
    ref[(ref_t >= 5.0) & (ref_t < 5.5)] = np.nan
    s = NE.merge_series(scan_t, scan, ref_t, ref)
    assert s["t0"] == 0.0 and s["dt"] == 0.02 and len(s["midi"]) == 500
    at = lambda t: s["midi"][int(round(t / 0.02))]  # noqa: E731
    assert (at(3.9), at(4.5), at(7.0)) == (60.0, 72.0, 60.0)
    assert at(5.2) is None  # bản đo lại thắng cả khi nó nói "không có giọng"
    json.dumps(s, allow_nan=False)


# ---------- kiểm tra + áp chỉnh sửa ----------
BAD_EVENTS = {
    "midi_low": [{"start": 30, "end": 31, "midi": 20}],
    "midi_high": [{"start": 30, "end": 31, "midi": 120}],
    "short": [{"start": 30, "end": 30.19, "midi": 60}],
    "too_many": [{"start": 30 + i * 0.01, "end": 31 + i * 0.01, "midi": 60} for i in range(201)],
    "nan": [{"start": 30, "end": 31, "midi": float("nan")}],
}


@pytest.mark.parametrize("name", list(BAD_EVENTS))
def test_notcao_events_validation(project, client, name):
    jid, d = project
    body = json.dumps({"events": BAD_EVENTS[name]}).encode()  # cho phép NaN trong thân yêu cầu
    r = client.post(f"/api/projects/{jid}/render", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text
    assert db.list_jobs(["queued"]) == []
    with pytest.raises(ValueError):
        clean_notcao_edits({"events": BAD_EVENTS[name]})


@pytest.mark.parametrize("raw", [
    {"window": {"start": 30, "end": 39}}, {"window": {"start": 30, "end": 121}}, {"window": {"start": 30}},
    {"y_range": {"lo": 60, "hi": 71}}, {"y_range": {"lo": 20, "hi": 69}}, {"peak": {"midi": 70}},
    {"lines": [], "cues": []}, {"hook": "x" * 301}, {"hook": "a\x00"}, {"hashtags": "#a"},
])
def test_notcao_other_fields_validation(raw):
    with pytest.raises(ValueError):
        clean_notcao_edits(raw)


def test_notcao_overlapping_events_merge_or_trim(project):
    _, d = project
    a = NE.load(d)
    ev = [{"start": 30, "end": 33, "midi": 60.1}, {"start": 32, "end": 34, "midi": 59.9},
          {"start": 40, "end": 44, "midi": 62}, {"start": 43, "end": 45, "midi": 65},
          {"start": 50, "end": 52, "midi": 69}]
    new, warns = NE.apply_notcao_edits(a, clean_notcao_edits({"events": ev}))
    assert [(e.start, e.end, e.midi) for e in new.events] == [
        (30, 34, 60.1), (40, 43, 62), (43, 45, 65), (50, 52, 69)]
    assert len([w for w in warns if "chồng" in w]) == 2


def test_notcao_peak_change_warns_hook(project):
    _, d = project
    a = NE.load(d)
    new, warns = NE.apply_notcao_edits(a, clean_notcao_edits({"events": with_note(d, 1, midi=72)}))
    assert NE.peak(new).midi == 72 and NE.peak(new).start == pytest.approx(45.0, abs=0.02)
    assert any("hook còn nhắc nốt cũ A4" in w for w in warns), warns
    fixed = {"events": with_note(d, 1, midi=72), "hook": "Chạm C5 rồi", "callout": "C5!", "caption": "C5"}
    _, warns = NE.apply_notcao_edits(a, clean_notcao_edits(fixed))
    assert not any("nhắc nốt cũ" in w for w in warns), warns


def test_notcao_peak_tie_prefers_longer_hold(project):
    _, d = project
    a = NE.load(d)
    ev = [{"start": 30, "end": 34, "midi": 68.8}, {"start": 50, "end": 51, "midi": 69.2}]
    new, _ = NE.apply_notcao_edits(a, {"events": ev})
    assert NE.peak(new).start == 30


def test_notcao_window_outside_series_422(project, client):
    jid, d = project
    r = client.post(f"/api/projects/{jid}/render", json={"window": {"start": 185, "end": 215}})
    assert r.status_code == 422 and "cửa sổ vượt vùng đã đo — hãy chạy lại concept" in r.json()["detail"], r.text
    with pytest.raises(EditError, match="vượt vùng đã đo"):  # ngoài độ dài nguồn
        NE.apply_notcao_edits(NE.load(d), {"window": {"start": 100, "end": 130}}, src_dur=120.0)
    assert db.list_jobs(["queued"]) == []


def test_notcao_events_outside_window_dropped_with_warning(project):
    _, d = project
    a = NE.load(d)
    new, warns = NE.apply_notcao_edits(a, clean_notcao_edits({"window": {"start": 40, "end": 55.5}}))
    assert [(round(e.start), e.midi) for e in new.events] == [(45, 64), (50, 69), (55, 62)]
    assert new.events[-1].end == 55.5  # nốt vắt mép được cắt
    assert any("ngoài cửa sổ" in w for w in warns)
    with pytest.raises(EditError, match="Không còn nốt"):
        NE.apply_notcao_edits(a, {"window": {"start": 100, "end": 130}})


def test_notcao_lines_follow_window(project):
    _, d = project
    a = NE.load(d)
    a.lines = NE.load(d).lines[:0]
    a, _ = NE.apply_notcao_edits(a, {"lines": [{"text": "một", "start": 1, "end": 3},
                                               {"text": "hai", "start": 10, "end": 12}]})
    new, _ = NE.apply_notcao_edits(a, {"window": {"start": 36, "end": 60}})
    assert [(l.text, l.start, l.end) for l in new.lines] == [("hai", 2.0, 4.0)]


def test_to_panel_data_follows_edited_note(project):
    _, d = project
    a = NE.load(d)
    base = NE.to_panel_data(a)
    assert base.duration == 32.0 and base.peak.midi == 69 and base.peak.start == pytest.approx(22.0, abs=0.02)
    new, _ = NE.apply_notcao_edits(a, {"events": with_note(d, 2, midi=81)})
    p = NE.to_panel_data(new)
    i = int(np.searchsorted(p.times, 23.0))
    assert base.midi[i] == 69 and p.midi[i] == 81 and p.y_hi >= 83


def _curve(a) -> np.ndarray:
    return NE.to_panel_data(a).midi


def _same(x: np.ndarray, y: np.ndarray) -> bool:
    return np.array_equal(x, y, equal_nan=True)


def test_redraw_without_note_edits_keeps_measured_curve(project):
    _, d = project
    a = NE.load(d)
    # nốt đỉnh lệch số đo (concept giữ đỉnh từ lượt quét): không được "sửa" đường đo khi người dùng không đụng nốt
    a.events[2] = a.events[2].model_copy(update={"midi": 71.5})
    ts, midi = NE._series_arrays(a)
    raw = midi[(ts >= 28.0 - 1e-9) & (ts < 60.0 - 1e-9)]
    assert _same(_curve(a), raw)
    for edits in ({"hook": "x"}, {"events": [e.model_dump(include={"start", "end", "midi"}) for e in a.events]},
                  NE.notcao_to_doc(a) | {"caption": "y"}):
        new, _ = NE.apply_notcao_edits(a, {k: v for k, v in edits.items() if k != "kind"})
        assert _same(_curve(new), raw)


def test_retime_only_and_added_notes_leave_curve(project):
    _, d = project
    a = NE.load(d)
    ev = with_note(d, 1, start=44.0, end=49.0)  # kéo dài trùm khoảng lặng
    ev.append({"start": 33.0, "end": 34.0, "midi": 66})  # thêm nốt trên khoảng lặng
    new, _ = NE.apply_notcao_edits(a, {"events": ev})
    assert _same(_curve(new), _curve(a)) and all(e.shift == 0 for e in new.events)


def test_pitch_edit_shift_persists_and_undo_restores(project):
    _, d = project
    a = NE.load(d)
    edited, _ = NE.apply_notcao_edits(a, {"events": with_note(d, 1, midi=76)})
    c = _curve(edited)
    at = lambda arr, t: arr[int(round((t - 28.0) / 0.02))]  # noqa: E731
    assert at(c, 45.5) == 76 and at(c, 51.0) == 69
    again, _ = NE.apply_notcao_edits(edited, {"hook": "x"})
    assert _same(_curve(again), c)
    doc = [{"start": e.start, "end": e.end, "midi": e.midi} for e in edited.events]
    doc[1] = {**doc[1], "start": 44.0, "end": 52.0 - 2.5}  # đổi thời gian: mẫu xa cao độ cũ không bị kéo theo
    longer, _ = NE.apply_notcao_edits(edited, {"events": doc})
    assert at(_curve(longer), 45.5) == 76 and np.isnan(at(_curve(longer), 44.5))
    back, _ = NE.apply_notcao_edits(edited, {"events": events_of(d)})
    assert _same(_curve(back), _curve(a))
    assert "shift" not in NE.notcao_to_doc(edited)["events"][1] and "shift" not in NE.public(edited)["events"][1]


@pytest.mark.parametrize("field", ["brand", "song", "artist"])
@pytest.mark.parametrize("bad", ["a\nb", "a\rb", "a\tb", "a\u2028b", "a\x1bb"])
def test_notcao_single_line_fields_reject_control_chars(project, client, field, bad):
    jid, _ = project
    r = client.post(f"/api/projects/{jid}/render", json={field: bad})
    assert r.status_code == 422 and "xuống dòng" in r.json()["detail"], r.text


def test_artifact_strips_control_chars_from_names(env, monkeypatch):
    real = notcao._copy
    monkeypatch.setattr(notcao, "_copy", lambda *a: {**real(*a), "song": "Bài\nHát", "artist": "Ca\tSĩ"})
    d = run_concept(env)
    assert (NE.load(d).copy.song, NE.load(d).copy.artist) == ("Bài Hát", "Ca Sĩ")


def test_full_document_window_change_shifts_or_clips_lines(project, client):
    jid, d = project
    a, _ = NE.apply_notcao_edits(NE.load(d), {"lines": [{"text": "một", "start": 1, "end": 3},
                                                        {"text": "hai", "start": 10, "end": 12},
                                                        {"text": "ba", "start": 28, "end": 31}]})
    doc = NE.notcao_to_doc(a)
    del doc["kind"]
    new, warns = NE.apply_notcao_edits(a, {**doc, "window": {"start": 36, "end": 56}})  # lời chưa dời
    assert [(l.text, l.start, l.end) for l in new.lines] == [("hai", 2.0, 4.0)]
    assert any("câu lời" in w for w in warns)
    edited = [{"text": "mới", "start": 1, "end": 3}, {"text": "tràn", "start": 18, "end": 25},
              {"text": "ngoài", "start": 28, "end": 31}]
    new, warns = NE.apply_notcao_edits(a, {**doc, "window": {"start": 36, "end": 56}, "lines": edited})
    assert [(l.text, l.start, l.end) for l in new.lines] == [("mới", 1.0, 3.0), ("tràn", 18.0, 20.0)]
    assert len([w for w in warns if "Lời #" in w or "lời #" in w]) >= 2
    NE.save(d, a)
    state = {**NE.notcao_to_doc(a), "window": {"start": 36, "end": 56}}
    v = client.get(f"/api/projects/{jid}/draft").json()
    r = client.put(f"/api/projects/{jid}/draft", json={"state": state, "expect_rev": v["rev"]})
    assert r.status_code == 200, r.text
    r = client.post(f"/api/projects/{jid}/draft/render", json={"expect_rev": r.json()["rev"]})
    assert r.status_code == 200, r.text


def test_notcao_y_range_without_notes_422(project, client):
    jid, d = project
    r = client.post(f"/api/projects/{jid}/render", json={"y_range": {"lo": 20, "hi": 40}})
    assert r.status_code == 422 and "không chứa nốt nào" in r.json()["detail"], r.text
    NE.apply_notcao_edits(NE.load(d), {"y_range": {"lo": 60, "hi": 80}})


def test_notcao_proxy(project, client, monkeypatch):
    from autoclip_vn import proxy

    jid, d = project
    monkeypatch.setattr(proxy, "build_proxy", lambda src, out, *a, **k: Path(out).write_bytes(b"proxy") or Path(out))
    assert client.get(f"/api/projects/{jid}/proxy.mp4").status_code == 404
    r = client.post(f"/api/projects/{jid}/proxy")
    assert r.status_code == 200 and "id" in r.json(), r.text
    assert contextvars.copy_context().run(runner.main, r.json()["id"]) == 0
    assert client.post(f"/api/projects/{jid}/proxy").json() == {"ready": True}
    assert client.get(f"/api/projects/{jid}/proxy.mp4").content == b"proxy"
    Path(NE.load(d).source.path).unlink()
    for r in (client.post(f"/api/projects/{jid}/proxy"), client.get(f"/api/projects/{jid}/proxy.mp4")):
        assert r.status_code == 409 and "Nguồn đã bị dọn" in r.json()["detail"], r.text
    (d / "notcao_edit.json").unlink()  # không còn plan lẫn artifact
    r = client.post(f"/api/projects/{jid}/proxy")
    assert r.status_code == 409 and "không có plan.json" in r.json()["detail"]


# ---------- dựng lại ----------
def test_rerender_notcao_reuses_panel_on_hook_change(env, project):
    _, d = project
    c = env / "counts"
    original = events_of(d)
    panels, shots = count(c, "panel"), count(c, "shots_faces")
    res = NE.rerender_notcao(d, clean_notcao_edits({"hook": "Hook mới A4", "caption": "mới", "hashtags": ["x"]}))
    assert count(c, "panel") == panels and count(c, "shots_faces") == shots
    assert NE.load(d).copy.hook == "Hook mới A4"
    assert (d / "caption.txt").read_text(encoding="utf-8") == "mới #x\n"
    assert "Hook mới" in (d / "subs.ass").read_text(encoding="utf-8")
    assert res["peak"] == "A4" and res["video"] == str(d / "video.mp4")
    NE.rerender_notcao(d, clean_notcao_edits({"events": with_note(d, 0, midi=61)}))
    assert count(c, "panel") == panels + 1
    NE.rerender_notcao(d, clean_notcao_edits({"events": original}))  # hoàn tác
    assert count(c, "panel") == panels + 1
    assert not [p for p in d.iterdir() if p.name.startswith(".nc-")]


def test_rerender_window_change_replans_shots(env, project):
    _, d = project
    c = env / "counts"
    shots = count(c, "shots_faces")
    res = NE.rerender_notcao(d, clean_notcao_edits({"window": {"start": 32, "end": 60}}))
    assert count(c, "shots_faces") == shots + 1 and res["window"] == {"start": 32.0, "end": 60.0}


@pytest.mark.parametrize("fail", ["encode", "qa", "panel"])
def test_rerender_failure_keeps_old_files(env, project, monkeypatch, fail):
    import autoclip_vn.config as config

    _, d = project
    shutil.copy(d / "video.mp4", d / "video_1x1.mp4")
    before = snapshot(d)

    def boom(*a, **k):
        raise RuntimeError("hỏng")

    target = {"encode": (config, "run_with_encoder_fallback"), "qa": (notcao.qa, "check"),
              "panel": (notcao, "render_panel")}[fail]
    monkeypatch.setattr(*target, boom)
    with pytest.raises(RuntimeError, match="hỏng"):
        NE.rerender_notcao(d, {"hook": "khác", "events": with_note(d, 0, midi=61)})
    assert snapshot(d) == before and (d / "video_1x1.mp4").exists()
    assert not [p for p in d.iterdir() if p.name.startswith(".nc-")]


def test_rerender_missing_source_is_clear(project):
    _, d = project
    Path(NE.load(d).source.path).unlink()
    with pytest.raises(EditError, match="Nguồn đã bị dọn"):
        NE.rerender_notcao(d, {"hook": "x"})


def test_rerender_takes_output_lock(project, monkeypatch):
    from autoclip_vn import pipeline
    from autoclip_vn.cachefs import LockBusy

    _, d = project
    monkeypatch.setattr(pipeline, "LOCK_WAIT_S", 0.1)
    with pipeline.output_lock(d):
        with pytest.raises(LockBusy):
            NE.rerender_notcao(d, {"hook": "x"})


# ---------- bố cục theo tỉ lệ ----------
def _clips():
    return [Clip(id="c1", src_in=28.0, src_out=60.0, start=0.0, crop=Crop(mode="face", cx=0.5))]


@pytest.mark.parametrize("ratio", aspects.RATIOS)
def test_notcao_aspect_compose_geometry(tmp_path, monkeypatch, ratio):
    import autoclip_vn.config as config

    seen: list[list[str]] = []
    monkeypatch.setattr(config, "run_with_encoder_fallback", lambda build, out: seen.append(build([], out)))
    a = aspects.get(ratio)
    g = a.notcao
    job = notcao.Composition(video=tmp_path / "s.mp4", src_w=1920, src_h=1080, content_box=None, clips=_clips(),
                             panel=tmp_path / "p.mp4", overlay=tmp_path / "o.png", ass=tmp_path / "s.ass",
                             win_start=28.0, duration=32.0, out=tmp_path / "v.mp4")
    notcao.compose(job, a)
    fc = seen[0][seen[0].index("-filter_complex") + 1]
    assert f"scale={g.video.w}:{g.video.h}:flags=lanczos" in fc
    m = re.search(r"\[1:v\]setpts=PTS-STARTPTS(?:,scale=(\d+):(\d+):flags=lanczos,setsar=1)?,format=yuv420p\[pn\]", fc)
    assert m, fc
    pw, ph = (int(m[1]), int(m[2])) if m[1] else (1080, 820)
    assert (pw, ph) == (g.panel.w, g.panel.h)
    assert abs(pw - 1080 * g.panel_scale) < 1 and abs(ph - 820 * g.panel_scale) < 1
    if ratio in ("9:16", "4:5"):
        assert "[top][pn]vstack" in fc and g.video.h + g.panel.h == a.h
    else:
        assert f"s={a.w}x{a.h}" in fc and f"overlay={g.panel.x}:{g.panel.y}" in fc


def test_notcao_ass_and_overlay_fit_each_aspect(tmp_path):
    import pysubs2
    from PIL import Image

    from autoclip_vn import highnote
    from autoclip_vn.models import LyricLine

    long = "một câu hook rất dài " * 14 + r"{\an9}\N"
    for ratio in aspects.RATIOS:
        a = aspects.get(ratio)
        out = highnote.build_ass(long, "A4", "LÊN NỐT A4 " * 5, 5.0, [LyricLine(text="x" * 300, start=5, end=8)],
                                 tmp_path / "a.ass", aspect=a)
        subs = pysubs2.load(str(out))
        assert (subs.info["PlayResX"], subs.info["PlayResY"]) == (str(a.w), str(a.h))
        text = out.read_text(encoding="utf-8")
        assert r"{\an9}" not in text and "x" * 300 not in text
        assert all(e.text.count(r"\N") <= 2 for e in subs)
        highnote.top_overlay("Kênh", tmp_path / "o.png", aspect=a)
        with Image.open(tmp_path / "o.png") as im:
            assert im.size == (a.w, a.h)


def test_notcao_default_ass_is_9x16(tmp_path):
    from autoclip_vn import highnote

    p = highnote.build_ass("Hook A4", "A4", "LÊN NỐT A4!", 5.0, [], tmp_path / "a.ass")
    text = p.read_text(encoding="utf-8")
    assert "PlayResY: 1920" in text and r"\pos(540,640)" in text and "m 0 0 l 1080 0 1080 1100 0 1100" in text
    assert "Hook,Be Vietnam Pro ExtraBold,74," in text and ",70,70,170," in text and ",80,80,860," in text


@needs_ffmpeg
def test_notcao_compose_real_ffmpeg(tmp_path, monkeypatch):
    from autoclip_vn import highnote

    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    src, panel = tmp_path / "s.mp4", tmp_path / "p.mp4"
    media.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x6080a0:s=640x360:r=30:d=2", "-f",
               "lavfi", "-i", "sine=f=440:d=2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", str(src)])
    media.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0xc83232:s=1080x820:r=30:d=1.5",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(panel)])
    clips = [Clip(id="c1", src_in=0.0, src_out=1.5, start=0.0, crop=Crop(mode="center"))]
    for ratio in aspects.RATIOS:
        a = aspects.get(ratio)
        ov = highnote.top_overlay("Kênh", tmp_path / "o.png", aspect=a)
        ass = highnote.build_ass("Hook A4", "A4", "A4!", 0.5, [], tmp_path / "a.ass", aspect=a)
        out = tmp_path / f"v_{a.w}x{a.h}.mp4"
        notcao.compose(notcao.Composition(video=src, src_w=640, src_h=360, content_box=None, clips=clips, panel=panel,
                                          overlay=ov, ass=ass, win_start=0.0, duration=1.5, out=out), a)
        info = media.video_info(out)
        assert (info["width"], info["height"]) == (a.w, a.h) and info["duration"] == pytest.approx(1.5, abs=0.1)
        raw = __import__("subprocess").run(
            ["ffmpeg", "-v", "error", "-ss", "1.2", "-i", str(out), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
             "rgb24", "-"], capture_output=True, check=True).stdout
        f = np.frombuffer(raw, np.uint8).reshape(a.h, a.w, 3).astype(int)
        g = a.notcao.panel
        assert np.abs(f[g.y + g.h // 2, g.x + g.w // 2] - (200, 50, 50)).max() < 16, ratio


# ---------- xuất, job, API, bản nháp, CLI ----------
def test_notcao_export_uses_aspect_layout(project, client):
    jid, d = project
    r = client.post(f"/api/projects/{jid}/export", json={"ratios": ["4:5", "16:9"]})
    assert r.status_code == 200, r.text
    res = runner.run_export(d, ["4:5", "16:9"])
    assert "layout" not in res and [f["file"] for f in res["files"]] == ["video_4x5.mp4", "video_16x9.mp4"]
    rows = {x["ratio"]: x for x in client.get(f"/api/projects/{jid}/aspects").json()}
    assert rows["4:5"]["exists"] and not rows["4:5"]["stale"]
    NE.rerender_notcao(d, {"hook": "khác"})
    assert not (d / "video_4x5.mp4").exists()
    NE.rerender_notcao(d, {"hook": "nữa"}, ratios=("9:16", "1:1"))
    rows = {x["ratio"]: x for x in client.get(f"/api/projects/{jid}/aspects").json()}
    assert rows["1:1"]["exists"] and not rows["1:1"]["stale"]
    Path(NE.load(d).source.path).unlink()
    r = client.post(f"/api/projects/{jid}/export", json={"ratios": ["1:1"]})
    assert r.status_code == 409 and "Nguồn đã bị dọn" in r.json()["detail"]


def test_notcao_api_get_render_and_job(project, client):
    jid, d = project
    body = client.get(f"/api/projects/{jid}/notcao").json()
    assert "series" not in body and body["series_preview"]["dt"] == 0.2
    assert len(body["series_preview"]["midi"]) == pytest.approx(1000, abs=1)
    assert body["series_preview"]["midi"][255] == 69.0 and body["series_preview"]["midi"][0] is None
    assert body["peak"]["name"] == "A4" and body["window"] == {"start": 28.0, "end": 60.0}
    assert "path" not in body["source"]
    r = client.post(f"/api/projects/{jid}/render", json={"hook": "Từ API A4", "aspects": ["1:1"]})
    assert r.status_code == 200, r.text
    new = r.json()["id"]
    assert contextvars.copy_context().run(runner.main, new) == 0
    assert NE.load(d).copy.hook == "Từ API A4" and (d / "video_1x1.mp4").exists()


def test_notcao_drafts_undo_and_render(project, client):
    jid, d = project
    v = client.get(f"/api/projects/{jid}/draft").json()
    assert v["rev"] == 0 and v["state"]["kind"] == "notcao"
    state = {**v["state"], "hook": "Nháp A4"}
    r = client.put(f"/api/projects/{jid}/draft", json={"state": state, "expect_rev": 0})
    assert r.status_code == 200, r.text
    assert client.put(f"/api/projects/{jid}/draft", json={"state": state, "expect_rev": 0}).status_code == 409
    bad = {k: x for k, x in state.items() if k != "kind"}
    assert client.put(f"/api/projects/{jid}/draft", json={"state": bad, "expect_rev": 1}).status_code == 422
    r = client.post(f"/api/projects/{jid}/draft/render", json={"expect_rev": 1})
    assert r.status_code == 200, r.text
    assert contextvars.copy_context().run(runner.main, r.json()["id"]) == 0
    assert NE.load(d).copy.hook == "Nháp A4"
    after = client.get(f"/api/projects/{jid}/draft").json()
    assert after["rev"] == 1  # render từ nháp không bị coi là thay đổi ngoài
    undone = client.post(f"/api/projects/{jid}/draft/undo", json={"expect_rev": 1}).json()
    assert undone["state"]["hook"] == v["state"]["hook"]
    NE.rerender_notcao(d, {"caption": "đổi từ CLI"})  # đổi ngoài bản nháp
    ext = client.get(f"/api/projects/{jid}/draft").json()
    assert ext["state"]["caption"] == "đổi từ CLI" and ext["rev"] == undone["rev"] + 1


def test_notcao_long_concept_window_can_be_restored(project):
    _, d = project
    a = NE.load(d)
    a.window.start, a.window.end = 20.0, 130.0
    a.origin = a.window.model_copy()
    moved, _ = NE.apply_notcao_edits(a, {"window": {"start": 28, "end": 60}})
    back, _ = NE.apply_notcao_edits(moved, {"window": {"start": 20, "end": 130}})
    assert back.window.end == 130
    with pytest.raises(EditError, match="10 đến 90"):
        NE.apply_notcao_edits(moved, {"window": {"start": 20, "end": 125}})


def test_notcao_old_project_409(env, client):
    d = (env / "out" / "notcao_cu").resolve()
    d.mkdir(parents=True)
    (d / "video.mp4").write_bytes(b"v")
    jid = db.create("notcao", "fake.mp4", {}, out_dir=str(d))
    db.update(jid, status="done")
    for r in (client.get(f"/api/projects/{jid}/notcao"),
              client.post(f"/api/projects/{jid}/render", json={"hook": "x"}),
              client.get(f"/api/projects/{jid}/draft"),
              client.post(f"/api/projects/{jid}/draft/render", json={"expect_rev": 0})):
        assert r.status_code == 409 and OLD_MSG in r.json()["detail"], r.text
    with pytest.raises(EditError, match=OLD_MSG):
        NE.rerender_notcao(d, {"hook": "x"})
    assert db.list_jobs(["queued"]) == []
    (d / "notcao_edit.json").write_text("{", encoding="utf-8")
    r = client.get(f"/api/projects/{jid}/notcao")
    assert r.status_code == 409 and "hỏng" in r.json()["detail"]


def test_notcao_cli_edit(project, tmp_path):
    from typer.testing import CliRunner

    from autoclip_vn.cli import app

    _, d = project
    cli = CliRunner()
    r = cli.invoke(app, ["edit", str(d), "--print-doc"])
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    assert doc["kind"] == "notcao"
    f = tmp_path / "e.json"
    f.write_text(json.dumps({**doc, "hook": "CLI A4"}), encoding="utf-8")
    r = cli.invoke(app, ["edit", str(d), "--edits", str(f), "--aspect", "4:5"])
    assert r.exit_code == 0, r.output
    assert NE.load(d).copy.hook == "CLI A4" and (d / "video_4x5.mp4").exists()
    f.write_text('{"events": []}', encoding="utf-8")
    assert cli.invoke(app, ["edit", str(d), "--edits", str(f)]).exit_code == 2

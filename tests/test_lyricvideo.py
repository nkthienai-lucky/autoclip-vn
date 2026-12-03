"""Concept lyricvideo (lyric video nền đập theo beat + karaoke): không cần GPU/mạng (stub trong engine_stubs)."""

import re
from pathlib import Path

import numpy as np
import pysubs2
import pytest

from autoclip_vn import beatbg, engine, media, settings
from autoclip_vn import graph as G
from autoclip_vn.analysis import lyrics as lyrics_mod
from autoclip_vn.concepts import lyricvideo, registry
from autoclip_vn.models import Window, Word
from autoclip_vn.sched import LeaseClient
from autoclip_vn.studio import db
from autoclip_vn.studio.runner import STAGES
from tests.engine_stubs import QA, budget, install


# ---------- beatbg ----------
def test_render_background_size_and_duration(tmp_path):
    out = beatbg.render_background(np.array([0.2, 0.7, 1.2, 1.7, 2.2]), 2.0, ("#102040", "#ff6090"),
                                   tmp_path / "bg.mp4", fps=10)
    info = media.video_info(out)
    assert (info["width"], info["height"]) == (1080, 1920)
    assert info["duration"] == pytest.approx(2.0, abs=0.15)
    assert not list(tmp_path.glob(".*part*"))


def test_render_background_empty_beats_still_renders(tmp_path):
    out = beatbg.render_background(np.array([]), 1.0, beatbg.pick_palette("auto", "x"), tmp_path / "b.mp4", fps=10)
    assert media.video_info(out)["duration"] == pytest.approx(1.0, abs=0.15)
    with pytest.raises(ValueError):
        beatbg.render_background([], 0, ("#000000", "#ffffff"), tmp_path / "z.mp4")


def test_plan_beats_steady_fallback_and_filter():
    b, steady = beatbg.plan_beats([], 10.0)
    assert steady and len(b) == 20 and b[1] == pytest.approx(0.5)
    b, steady = beatbg.plan_beats([1.0, 2.0, 3.0], 10.0)  # < MIN_BEATS
    assert steady
    b, steady = beatbg.plan_beats([5.0, 1.0, 2.0, 3.0, 99.0, -1.0, float("nan")], 10.0)
    assert not steady and list(b) == [1.0, 2.0, 3.0, 5.0]
    assert beatbg.plan_beats(None, 5.0)[1]


def test_pulse_envelope_peaks_on_beats():
    env = beatbg.pulse_envelope(np.array([1.0, 2.0]), 90, 30)
    assert env[30] == pytest.approx(1.0) and env[0] == pytest.approx(0.0, abs=1e-6)
    assert env[31] < env[30] and env[59] < 0.01 and env[60] == pytest.approx(1.0)


def test_palettes():
    assert beatbg.pick_palette("tim") == beatbg.PRESETS["tim"]
    assert beatbg.pick_palette("auto", "Song") == beatbg.pick_palette("auto", "Song")
    assert beatbg.pick_palette("khong-co", "Song") in beatbg.PRESETS.values()


# ---------- karaoke ASS ----------
def _parse_word_times(ass: Path) -> list[tuple[str, float]]:
    out = []
    for ev in pysubs2.load(str(ass), encoding="utf-8"):
        if ev.style != "Karaoke":
            continue
        cum = 0
        for m in re.finditer(r"\{\\(kf?)(\d+)\}([^{]*)", ev.text):
            if m.group(3).strip():
                out.append((m.group(3).strip(), ev.start / 1000 + cum / 100))
            cum += int(m.group(2))
    return out


def test_karaoke_word_timing_matches_source(tmp_path):
    rng = np.random.default_rng(3)
    t, words = 0.37, []
    for i in range(40):
        t += float(rng.uniform(0.05, 0.9)) if i % 7 else 2.6  # có khoảng lặng dài để ngắt câu
        d = float(rng.uniform(0.12, 0.6))
        words.append(Word(w=f"tu{i}", start=round(t, 3), end=round(t + d, 3)))
        t += d
    ass = lyricvideo.build_karaoke_ass(words, "Bài hát", "Ca sĩ", t + 2, tmp_path / "k.ass")
    got = _parse_word_times(ass)
    assert [w for w, _ in got] == [w.w for w in words]
    for (_, gs), src in zip(got, words):
        assert abs(gs - src.start) <= 0.05, (src, gs)


def test_karaoke_escapes_braces_and_has_title(tmp_path):
    ass = lyricvideo.build_karaoke_ass([Word(w="a{b}", start=1.0, end=1.5)], "Tên {x}", "", 5.0, tmp_path / "k.ass")
    evs = list(pysubs2.load(str(ass), encoding="utf-8"))
    assert any(e.style == "Title" and "TÊN (X)" in e.text for e in evs)
    assert "a(b)" in next(e.text for e in evs if e.style == "Karaoke")


def test_karaoke_empty_words_only_title(tmp_path):
    ass = lyricvideo.build_karaoke_ass([], "Bài", "Ca sĩ", 5.0, tmp_path / "k.ass")
    assert [e.style for e in pysubs2.load(str(ass), encoding="utf-8")] == ["Title"]


# ---------- đăng ký / tuỳ chọn ----------
def test_registered_stages_match_and_options():
    c = registry.get("lyricvideo")
    assert list(c.stages) == STAGES["lyricvideo"] and not c.needs_second_source
    assert [o.name for o in c.options][:5] == ["duration", "start", "palette", "lyrics", "whisper_model"]
    with pytest.raises(ValueError, match="Tuỳ chọn không hợp lệ"):
        registry.validate_options("lyricvideo", {"count": 3})
    with pytest.raises(ValueError):
        registry.validate_options("lyricvideo", {"palette": "nâu"})


def test_opts_validation():
    assert lyricvideo.make_opts({"duration": 30, "palette": "tim"}).palette == "tim"
    for bad in ({"duration": 5}, {"duration": 500}, {"palette": "x"}, {"start": -1}):
        with pytest.raises(ValueError):
            lyricvideo.Opts(**bad)


# ---------- đồ thị với stub ----------
class Env:
    def __init__(self, tmp_path, mp):
        self.tmp, self.mp, self.cdir = tmp_path, mp, tmp_path / "counts"
        self.events, self.bg_calls = [], []

    def run(self, **opts):
        self.events.clear()
        return engine.run_job("lyricvideo", "a.mp4", {"work_dir": str(self.tmp / "work"),
                                                      "out_dir": str(self.tmp / "out"), **opts}, job_id=5,
                              sink=self.events.append)


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    e = Env(tmp_path, monkeypatch)
    monkeypatch.setattr(G.db, "record_run", lambda *a: 1)
    install(monkeypatch, e.cdir)

    def fake_bg(beats, duration, palette, out, fps=30, lowres=False):
        e.bg_calls.append((list(beats), duration, palette))
        Path(out).write_bytes(b"bg")
        return Path(out)

    monkeypatch.setattr(lyricvideo.beatbg, "render_background", fake_bg)
    monkeypatch.setattr(lyricvideo, "select_window", lambda *a, **k: Window(start=30.0, end=75.0, score=1.0))
    monkeypatch.setattr(lyricvideo, "extract_cover", lambda *a, **k: None)
    monkeypatch.setattr(lyricvideo.qa, "check", lambda *a, **k: dict(QA))
    return e


def _with_beats(mp, beats):
    real = engine._compute_index

    def idx(info, work):
        i = real(info, work)
        i.audio.beats = list(beats)
        return i

    mp.setattr(engine, "_compute_index", idx)


def test_full_run_karaoke_matches_whisper_words_and_beats_relative(env):
    _with_beats(env.mp, [30.0 + 0.5 * i for i in range(90)] + [10.0, 200.0])
    res = env.run()
    assert Path(res["video"]).exists() and res["qa"]["ok"] and res["warnings"] == []
    assert {e.name for e in env.events} == set(STAGES["lyricvideo"])
    beats, dur, _pal = env.bg_calls[0]
    assert dur == pytest.approx(45.0) and beats[0] == 0.0 and max(beats) < 45.0 and len(beats) == 90
    got = _parse_word_times(Path(res["out_dir"]) / "subs.ass")
    assert [w for w, _ in got] == [f"w{i}" for i in range(8)]
    for (_, gs), i in zip(got, range(8)):
        assert abs(gs - i * 0.5) <= 0.05
    assert res["lyrics_source"] == "whisper" and len(res["segments"]) == 1


def test_no_lyrics_still_renders_with_warning(env):
    env.mp.setattr(lyrics_mod, "transcribe_words_ex", lambda wav, m=None: ([], "cpu"))
    _with_beats(env.mp, [30.0 + 0.5 * i for i in range(90)])
    res = env.run()
    assert Path(res["video"]).exists() and res["lyrics_source"] == "none"
    assert any("không có lời" in w for w in res["warnings"])
    assert _parse_word_times(Path(res["out_dir"]) / "subs.ass") == []
    assert "ARTIST - SONG" in (Path(res["out_dir"]) / "subs.ass").read_text(encoding="utf-8")


def test_whisper_crash_degrades_to_no_lyrics(env):
    def boom(wav, m=None):
        raise RuntimeError("model hỏng")

    env.mp.setattr(lyrics_mod, "transcribe_words_ex", boom)
    res = env.run()
    assert Path(res["video"]).exists() and any("không có lời" in w for w in res["warnings"])


def test_empty_beats_warns_steady_pulse(env):
    res = env.run()  # stub: beats=[]
    assert any("ít nhịp" in w for w in res["warnings"])
    assert env.bg_calls[0][0] == [] and Path(res["video"]).exists()


def test_lyrics_disabled_no_whisper_no_warning(env):
    _with_beats(env.mp, [30.0 + 0.5 * i for i in range(90)])
    res = env.run(lyrics=False)
    assert res["warnings"] == [] and res["lyrics_source"] == "none"


def test_background_cached_between_runs(env):
    _with_beats(env.mp, [30.0 + 0.5 * i for i in range(90)])
    env.run()
    env.run()
    assert len(env.bg_calls) == 1


def test_rejects_bad_options_before_work(env):
    with pytest.raises(ValueError):
        env.run(duration=3)
    assert not (env.cdir / "ingest").exists()


def test_render_stage_real_ffmpeg_1080x1920_with_source_audio(tmp_path):
    import subprocess

    from autoclip_vn.graph import Ctx
    from autoclip_vn.models import AudioAnalysis, MediaIndex, SourceInfo

    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:d=6:r=10",
                    "-f", "lavfi", "-i", "sine=f=440:d=6", "-shortest", "-pix_fmt", "yuv420p", str(src)], check=True)
    info = SourceInfo(id="x", title="Bài", uploader="Ca sĩ", video_path=str(src), duration=6.0, width=320, height=180,
                      fps=10.0)
    idx = MediaIndex(source=info, audio=AudioAnalysis(tempo=120, beats=[], downbeats=[], grid_step=0.5, energy=[], repetition=[]))
    win = Window(start=1.0, end=4.0, score=1.0)
    bg = beatbg.render_background([0.0, 0.5, 1.0, 1.5, 2.0], 3.0, ("#102040", "#ff6090"), tmp_path / "bg.mp4", fps=10)
    ass = lyricvideo.build_karaoke_ass([Word(w="xin", start=0.5, end=0.9), Word(w="chào", start=1.0, end=1.5)],
                                       "Bài", "Ca sĩ", 3.0, tmp_path / "k.ass")
    ctx = Ctx(opts=lyricvideo.Opts(out_dir=tmp_path), results={
        "audio_analysis": idx, "pick_window": win, "subtitles": {"ass": ass, "out_dir": tmp_path},
        "background": {"path": bg}})
    out = lyricvideo.render_stage(ctx)["video"]
    vi = media.video_info(out)
    assert (vi["width"], vi["height"]) == (1080, 1920) and vi["has_audio"]
    assert vi["duration"] == pytest.approx(3.0, abs=0.3)


# ---------- vòng sửa 1 ----------
def test_ass_subtitle_colour_is_bgr_gold(tmp_path):
    ass = lyricvideo.build_karaoke_ass([], "Bài", "Ca sĩ", 5.0, tmp_path / "k.ass")
    text = ass.read_text(encoding="utf-8")
    assert r"\c&H4CA8E8&" in text and "E8A84C" not in text.replace("&H4CA8E8&", "")  # R=E8 G=A8 B=4C -> BGR 4CA8E8


def test_karaoke_lines_never_overlap_even_with_tiny_gap(tmp_path):
    words = [Word(w=w, start=s, end=s + 0.3) for w, s in
             [("a1", 1.0), ("a2", 1.4), ("a3", 1.8), ("a4.", 2.2), ("b1", 2.6), ("b2", 3.0), ("b3", 3.4), ("b4", 3.8)]]
    ass = lyricvideo.build_karaoke_ass(words, "T", "", 8.0, tmp_path / "k.ass")  # câu a kết thúc 2.5, b bắt đầu 2.6 (hở 0.1s)
    evs = sorted((e for e in pysubs2.load(str(ass), encoding="utf-8") if e.style == "Karaoke"), key=lambda e: e.start)
    assert len(evs) == 2
    assert evs[0].end <= evs[1].start
    for e, ws in zip(evs, (words[:4], words[4:])):
        assert e.start / 1000 <= ws[0].start and e.end / 1000 >= ws[-1].end
    got = _parse_word_times(ass)
    assert all(abs(g - w.start) <= 0.05 for (_, g), w in zip(got, words))


def test_render_requires_audio_stream(env, monkeypatch):
    monkeypatch.setattr(lyricvideo, "_has_audio", lambda p: False)
    with pytest.raises(RuntimeError, match="không có luồng âm thanh"):
        env.run()


# ---------- tối ưu CPU: tương đương bản tham chiếu ----------
def test_fast_painter_matches_reference_frames():
    """_Painter (planar gbrp, vector hoá) phải trùng bản tham chiếu theo từng điểm ảnh (sai số làm tròn <= 1/255)."""
    pal = beatbg.PRESETS["tim"]
    env = beatbg.pulse_envelope(np.array([0.1, 0.5, 0.9]), 40, 30)
    fast = list(beatbg._frames(env, pal, 30))
    ref = list(beatbg._frames_ref(env, pal, 30))
    assert len(fast) == len(ref) == 40
    for a, b in zip(fast, ref):
        g, bl, r = np.frombuffer(a, np.uint8).reshape(3, beatbg.LOW_H, beatbg.LOW_W).astype(int)
        rgb = np.stack([r, g, bl], -1)
        assert np.abs(rgb - np.frombuffer(b, np.uint8).reshape(beatbg.LOW_H, beatbg.LOW_W, 3)).max() <= 1


def test_lowres_background_is_small_444_and_upscales_in_render(tmp_path):
    out = beatbg.render_background(np.array([0.2, 0.7, 1.2]), 1.5, ("#102040", "#ff6090"), tmp_path / "bg.mp4",
                                   fps=10, lowres=True)
    info = media.video_info(out)
    assert (info["width"], info["height"]) == (beatbg.LOW_W, beatbg.LOW_H)
    assert info["duration"] == pytest.approx(1.5, abs=0.15)

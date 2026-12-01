import json
import unicodedata

import numpy as np
import pytest

from autoclip_vn.analysis.audio import pick_downbeats, repetition_curve
from autoclip_vn.analysis.faces import decide_crop
from autoclip_vn.analysis.lyrics import _is_hallucination, words_from_json3
from autoclip_vn.analysis.shots import merge_short
from autoclip_vn.llm import _extract_json, fallback_copy, parse_title
from autoclip_vn.lyrics_text import group_lines
from autoclip_vn.models import (AudioAnalysis, Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment,
                                Window, Word)
from autoclip_vn.qa import parse_qa_log
from autoclip_vn.render import Graphics, build_command, crop_box
from autoclip_vn.select import select_window, select_windows
from autoclip_vn.subtitles import build_ass, words_to_lines


def _audio(total=200.0, chorus=(90.0, 120.0)):
    step = 0.5
    n = int(total / step)
    t = np.arange(n) * step
    energy = np.where((t >= chorus[0]) & (t < chorus[1]), 0.9, 0.3)
    rep = np.where((t >= chorus[0]) & (t < chorus[1]), 1.0, 0.1)
    beats = list(np.arange(0.0, total, 0.5))
    return AudioAnalysis(tempo=120, beats=beats, downbeats=beats[::4], grid_step=step,
                         energy=list(energy), repetition=list(rep))


def test_select_window_finds_chorus():
    w = select_window(_audio(), 200.0, target=30.0)
    assert 88.0 <= w.start <= 92.0
    assert abs(w.duration - 30.0) <= 2.0


def test_select_window_forced_start_and_short_source():
    w = select_window(_audio(), 200.0, target=30.0, forced_start=50.2)
    assert w.start == pytest.approx(50.0) and w.end == pytest.approx(80.0)
    w2 = select_window(_audio(total=20.0, chorus=(5, 15)), 20.0, target=30.0)
    assert w2.end <= 20.0


def test_pick_downbeats_phase():
    beats = np.arange(16) * 0.5
    strength = np.array([1, 1, 5, 1] * 4, dtype=float)
    assert list(pick_downbeats(beats, strength)) == list(beats[2::4])


def test_repetition_curve_highlights_repeated_section():
    rng = np.random.default_rng(0)
    a, b, c = rng.random((12, 16)), rng.random((12, 16)), rng.random((12, 16))
    feats = np.hstack([a, b, c, b, rng.random((12, 16))])  # b lặp 2 lần
    rep = repetition_curve(feats, min_lag=8)
    assert rep[16:32].mean() > rep[0:16].mean()
    assert rep[48:64].mean() > rep[64:80].mean()


def test_crop_box_landscape_and_clamp():
    assert crop_box(1920, 1080, 0.5) == (608, 1080, 656, 0)
    w, h, x, y = crop_box(1920, 1080, 0.99)
    assert x + w <= 1920
    w, h, x, y = crop_box(1920, 1080, 0.0)
    assert x == 0


def test_decide_crop_modes():
    assert decide_crop([None] * 10, 16 / 9).mode == "blur"
    c = decide_crop([(0.7, 0.05)] * 6 + [None] * 4, 16 / 9)
    assert c.mode == "face" and c.cx == pytest.approx(0.7)
    assert decide_crop([None] * 3, 9 / 16).mode == "center"


def test_merge_short_shots():
    assert merge_short([(0, 2), (2, 2.3), (2.3, 5)]) == [(0, 2.3), (2.3, 5)]
    assert merge_short([(0, 0.2), (0.2, 3)]) == [(0, 3)]


def test_json3_auto_and_manual(tmp_path):
    data = {"events": [
        {"tStartMs": 10000, "dDurationMs": 2000, "segs": [{"utf8": "Anh"}, {"utf8": " yêu", "tOffsetMs": 500},
                                                          {"utf8": " em", "tOffsetMs": 1000}]},
        {"tStartMs": 13000, "dDurationMs": 2000, "segs": [{"utf8": "[Âm nhạc]"}]},
        {"tStartMs": 15000, "dDurationMs": 2000, "segs": [{"utf8": "Ngày mai trời sáng"}]},
    ]}
    p = tmp_path / "s.json3"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    words = words_from_json3(p, 9.0, 20.0)
    assert [w.w for w in words] == ["Anh", "yêu", "em", "Ngày", "mai", "trời", "sáng"]
    assert words[0].start == pytest.approx(1.0) and words[1].start == pytest.approx(1.5)
    assert words[3].start == pytest.approx(6.0)


def test_hallucination_filter():
    assert _is_hallucination("Hãy subscribe cho kênh Ghiền Mì Gõ")
    assert _is_hallucination("la la la la la la la la")
    assert not _is_hallucination("Em ơi đừng khóc nữa")


def test_group_lines():
    ws = [Word(w=x, start=i * 0.3, end=i * 0.3 + 0.25) for i, x in enumerate("một hai ba bốn năm sáu".split())]
    lines = group_lines(ws, max_words=4)
    assert [len(l) for l in lines] == [4, 2]


def _plan(src="/tmp/x.mp4", layout="fill"):
    w1 = Window(start=10.0, end=16.0, score=1.0)
    w2 = Window(start=40.0, end=44.0, score=1.0)
    s1 = Segment(id="s1", window=w1, title="Hãy trao cho anh", subtitle="Sơn Tùng M-TP - ĐIỆP KHÚC", start=0.0,
                 clips=[Clip(id="a", src_in=10.0, src_out=12.5, start=0.0, crop=Crop(mode="face", cx=0.4)),
                        Clip(id="b", src_in=12.5, src_out=16.0, start=2.5, crop=Crop(mode="blur"))])
    s2 = Segment(id="s2", window=w2, title="Hãy trao cho anh", subtitle="OUTRO", start=6.0,
                 clips=[Clip(id="c", src_in=40.0, src_out=44.0, start=6.0, crop=Crop(mode="center"))])
    nfd = unicodedata.normalize("NFD", "Ngày ấy vẫn nhớ")
    return EditPlan(source_path=src, layout=layout, segments=[s1, s2],
                    hook_card=HookCard(dark="Nghe lại vẫn cuốn:", highlight="đoạn này peak", end=3.0),
                    brand=Brand(name="Kênh Test", collection=7),
                    lines=[LyricLine(text=nfd, start=1.0, end=4.0), LyricLine(text="Câu hai", start=4.0, end=7.0)])


def test_plan_validation_rejects_gaps():
    w = Window(start=0, end=5, score=0)
    with pytest.raises(ValueError):
        EditPlan(source_path="x", segments=[Segment(id="s", window=w, title="t", start=0, clips=[
            Clip(id="a", src_in=0, src_out=2, start=0, crop=Crop(mode="center")),
            Clip(id="b", src_in=2, src_out=5, start=2.5, crop=Crop(mode="center"))])])


def test_ass_titles_and_lyrics():
    plan = _plan()
    subs = build_ass(plan)
    assert all(unicodedata.is_normalized("NFC", e.text) for e in subs)
    titles = [e for e in subs if e.style == "Title"]
    lyrics = [e for e in subs if e.style == "Lyric"]
    assert len(titles) == 2 and "HÃY TRAO CHO ANH" in titles[0].text
    assert titles[0].start == 3000  # sau khi thẻ hook tắt
    assert "Sơn Tùng M-TP - ĐIỆP KHÚC" in titles[0].text
    assert lyrics[0].start == 3000 and "\\pos(540,835)" in lyrics[0].text
    stack = build_ass(_plan(layout="stack"))
    assert any("\\pos(540,905)" in e.text for e in stack if e.style == "Lyric")


def test_words_to_lines():
    ws = [Word(w=x, start=i * 0.4, end=i * 0.4 + 0.3) for i, x in enumerate("Anh yêu em Ngày mai trời sáng".split())]
    lines = words_to_lines(ws)
    assert [l.text for l in lines] == ["Anh yêu em", "Ngày mai trời sáng"]
    assert lines[0].end == pytest.approx(lines[1].start)


def test_build_command_fill_and_stack(tmp_path):
    g = Graphics(frame_png=tmp_path / "f.png", card_png=tmp_path / "c.png", card_h=400, mask_png=tmp_path / "m.png")
    cmd = build_command(_plan(), 1920, 1080, tmp_path / "s.ass", tmp_path / "o.mp4", g, encoder="libx264")
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert cmd.count("-i") == 3 + 2 + 2  # 3 clip + 2 audio + frame + card (không mask ở fill)
    assert "concat=n=3:v=1:a=0" in fc and "crop=608:1080" in fc and "concat=n=2:v=0:a=1" in fc
    assert "fade=t=out:st=2.650" in fc and "y=1100" in fc and "ass='" in fc
    cmd2 = build_command(_plan(layout="stack"), 1920, 1080, None, tmp_path / "o.mp4", g, encoder="libx264")
    fc2 = cmd2[cmd2.index("-filter_complex") + 1]
    assert "concat=n=3:v=2:a=0[fc][bc]" in fc2 and "alphamerge" in fc2 and "boxblur" in fc2


def test_extract_json_parse_title_and_fallback():
    assert _extract_json('```json\n{"hooks":["a"],"best":0}\n```')["hooks"] == ["a"]
    assert parse_title("SƠN TÙNG M-TP | HÃY TRAO CHO ANH ft. Snoop Dogg | Official MV") == ("HÃY TRAO CHO ANH", "SƠN TÙNG M-TP")
    fb = fallback_copy("SƠN TÙNG M-TP | HÃY TRAO CHO ANH ft. Snoop Dogg | Official MV", "", ["ĐIỆP KHÚC", "OUTRO"])
    assert len(fb.segments) == 2 and fb.segments[1].subtitle == "SƠN TÙNG M-TP - OUTRO"
    assert "#sontungmtp" in fb.hashtags


def test_select_windows_two_choruses():
    step = 0.5
    t = np.arange(400) * step
    inside = ((t >= 40) & (t < 60)) | ((t >= 140) & (t < 160))
    beats = list(np.arange(0.0, 200, 0.5))
    a = AudioAnalysis(tempo=120, beats=beats, downbeats=beats[::4], grid_step=step,
                      energy=list(np.where(inside, 0.9, 0.3)), repetition=list(np.where(inside, 1.0, 0.1)))
    ws = select_windows(a, 200.0, target_each=20.0, k=2)
    assert len(ws) == 2 and 38 <= ws[0].start <= 42 and 138 <= ws[1].start <= 142


def test_parse_qa_log():
    log = ("[blackdetect] black_start:0 black_end:0.6 black_duration:0.6\n"
           "silence_start: 12.5\n  Integrated loudness:\n    I:         -14.2 LUFS\n"
           "  True peak:\n    Peak:       -1.6 dBFS\n")
    r = parse_qa_log(log)
    assert r["black_segments"] == [(0.0, 0.6)] and r["silence_starts"] == [12.5]
    assert r["integrated_lufs"] == -14.2 and r["true_peak_dbfs"] == -1.6


def test_lyric_repetition_marks_repeated_lines():
    from autoclip_vn.select import combine_repetition, lyric_repetition

    def line(text, t0):
        return [Word(w=x, start=t0 + i * 0.4, end=t0 + i * 0.4 + 0.35) for i, x in enumerate(text.split())]

    words = (line("Mưa rơi trên phố vắng", 5) + line("Hãy trao cho anh", 40) + line("Hãy trao cho anh", 44)
             + line("Gió bay qua đồi xa", 70) + line("Hãy trao cho anh", 100))
    rep = lyric_repetition(words, 120.0, 0.5)
    assert rep[int(41 / 0.5)] > 0.5 and rep[int(6 / 0.5)] == 0 and rep[int(71 / 0.5)] == 0
    mixed = combine_repetition(np.zeros_like(rep), rep)
    assert mixed.max() == pytest.approx(0.75)
    assert combine_repetition(np.ones(4), None).tolist() == [1, 1, 1, 1]


def test_group_lines_breaks_on_new_sentence():
    ws = [Word(w=x, start=i * 0.3, end=i * 0.3 + 0.25) for i, x in enumerate("dâng tràn Lấp kín".split())]
    assert [[w.w for w in l] for l in group_lines(ws)] == [["dâng", "tràn"], ["Lấp", "kín"]]


def test_to_content_x_and_letterbox_filter(tmp_path):
    from autoclip_vn.pipeline import to_content_x

    box = (240, 0, 1440, 1080)  # pillarbox
    assert to_content_x([(0.5, 0.1), (0.05, 0.1), None], box, 1920) == [(0.5, 0.1), None, None]
    plan = _plan()
    plan.content_box = (0, 152, 1920, 776)
    fc = build_command(plan, 1920, 1080, None, tmp_path / "o.mp4", encoder="libx264")
    fc = fc[fc.index("-filter_complex") + 1]
    assert "crop=1920:776:0:152" in fc and "crop=436:776:" in fc


def test_lines_merge_fragments_and_strip_annotations(tmp_path):
    from autoclip_vn.analysis.lyrics import strip_annotations

    toks = [("[âm", 0, 1), ("nhạc]", 1, 2), ("Thương", 2, 3), (">>", 3, 4), ("em", 4, 5)]
    assert [t for t, _, _ in strip_annotations(toks)] == ["Thương", "em"]
    text = "Một mai em lỡ vấp ngã trên đời thay đổi. Nhìn về anh người chẳng khiến em lẻ loi"
    ws = [Word(w=x, start=i * 0.4, end=i * 0.4 + 0.3) for i, x in enumerate(text.split())]
    lines = [l.text for l in words_to_lines(ws)]
    assert lines == ["Một mai em lỡ vấp ngã trên đời thay đổi", "Nhìn về anh người chẳng khiến em lẻ loi"]
    data = {"events": [{"tStartMs": 0, "dDurationMs": 3000, "segs": [{"utf8": "[âm nhạc] Thương em bờ vai"}]}]}
    p = tmp_path / "a.json3"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert [w.w for w in words_from_json3(p, 0, 10)] == ["Thương", "em", "bờ", "vai"]


def test_snap_to_lyrics():
    from autoclip_vn.pipeline import snap_to_lyrics

    g = [[Word(w="a", start=s, end=s + 3.5)] for s in (10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 34.0)]
    w = snap_to_lyrics(Window(start=11.2, end=31.2, score=1), g, 100.0)
    assert w.start == pytest.approx(9.75)  # 10.0 - 0.25
    assert w.end == pytest.approx(30.1)  # câu kết thúc 29.5 + 0.6
    assert snap_to_lyrics(Window(start=5, end=25, score=1), [], 100.0).start == 5


def test_plan_crop_track_multi_and_blur():
    from autoclip_vn.analysis.faces import plan_crop

    # Một người đi từ trái sang phải -> nhiều keyframe.
    moving = [(t * 0.33, [(0.2 + 0.05 * t, 0.02, 0.06)]) for t in range(12)]
    c = plan_crop(moving, 16 / 9, 0.32)
    assert c.mode == "face" and len(c.keys) >= 3 and c.keys[0][1] < c.keys[-1][1]
    # Hai người ở hai đầu khung -> multi.
    duo = [(t * 0.33, [(0.2, 0.02, 0.06), (0.8, 0.018, 0.06)]) for t in range(6)]
    m = plan_crop(duo, 16 / 9, 0.32)
    assert m.mode == "multi" and m.cx == pytest.approx(0.5, abs=0.02)
    assert plan_crop([(0.0, []), (0.3, [])], 16 / 9, 0.32).mode == "blur"
    still = plan_crop([(t * 0.3, [(0.6, 0.03, 0.07)]) for t in range(6)], 16 / 9, 0.32)
    assert still.mode == "face" and still.keys == [] and still.cx == pytest.approx(0.6)


def test_x_expr_keyframes():
    from autoclip_vn.render import x_expr

    assert x_expr([], 1920, 1080, 1080, 1920, 600) == "600"
    e = x_expr([(0.0, 0.3), (2.0, 0.7)], 1920, 1080, 1080, 1920, 0)
    assert e.startswith("if(lt(t\\,2.000)\\,272\\,if(lt(t\\,2.600)") and e.endswith("1040))")


def test_hook_repeat_detector():
    from autoclip_vn.llm import repeats

    assert repeats("Mỹ Tâm càng hát càng đau ở câu này:", "Mỹ Tâm càng hát câu đừng nói yêu em")
    assert not repeats("Bảo sao là bài nhiều view thứ 2 VPOP:", "intro lẫn outro đều peak thế này")

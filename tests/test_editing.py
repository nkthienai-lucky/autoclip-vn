"""Mô hình chỉnh sửa thuần (autoclip_vn.editing): không cần ffmpeg/GPU/mạng.

Quy ước `op` trong tests/data/edit_vectors.json (JS timeline-core dùng lại): `type` ∈
trim{id,edge:in|out,to} (giây nguồn), split{id,at} (giây nguồn; nửa sau là đoạn mới), remove{id},
add{start,end} (thêm cuối), move{id,index}, cueMove{i,start} (giữ độ dài), cueResize{i,edge:in|out,to}.
`i` đếm theo `plan.cues` ban đầu; id đoạn là s1, s2, …; cue tính theo giây trên timeline đầu ra.
"""

import json
import math
from pathlib import Path

import pytest

from autoclip_vn import editing
from autoclip_vn.editing import EditError, apply_edits, normalize_cues, plan_to_doc
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window, Word
from autoclip_vn.studio.validate import clean_edits

VECTORS = json.loads((Path(__file__).parent / "data" / "edit_vectors.json").read_text(encoding="utf-8"))


def make_plan(windows=((10.0, 20.0), (40.0, 52.0)), cues=((1, 3, "một"), (12, 15, "hai")), **kw) -> EditPlan:
    segs, t = [], 0.0
    for j, (a, b) in enumerate(windows):
        segs.append(Segment(id=f"s{j+1}", window=Window(start=a, end=b, score=1.0), title=f"T{j+1}", subtitle="",
                            start=t, clips=[Clip(id=f"s{j+1}c1", src_in=a, src_out=b, start=t, crop=Crop(mode="center"))]))
        t += b - a
    base = dict(source_path="/khong/co/src.mp4", segments=segs, hook_card=HookCard(dark="a:", highlight="b"),
                brand=Brand(), lines=[LyricLine(text=x, start=s, end=e) for s, e, x in cues], lyrics_source="youtube")
    return EditPlan(**{**base, **kw})


class Fakes:
    def __init__(self, words=()):
        self.replans, self.regens, self.words = [], [], list(words)

    def replan(self, w, offset, prefix):
        self.replans.append((w.start, w.end, offset, prefix))
        return [Clip(id=f"{prefix}1", src_in=w.start, src_out=w.end, start=offset, crop=Crop(mode="center"))]

    def regen(self, w):
        self.regens.append(w.start)
        return list(self.words)


def run(plan, edits, src_dur=100.0, fakes=None):
    f = fakes or Fakes()
    return apply_edits(plan, edits, src_dur=src_dur, replan=f.replan, regen_words=f.regen), f


def seg(i, a, b, **kw):
    return {"id": i, "start": a, "end": b, **kw}


def spans(plan):
    return [[s.window.start, s.window.end] for s in plan.segments]


def cue_list(plan):
    return [[l.start, l.end, l.text] for l in plan.lines]


# ---- vector dùng chung --------------------------------------------------------------------------
def apply_op(doc, op):
    segs, cues, t = doc["timeline"], doc["cues"], op["type"]
    at = {s["id"]: i for i, s in enumerate(segs)}
    if t == "trim":
        segs[at[op["id"]]]["start" if op["edge"] == "in" else "end"] = op["to"]
    elif t == "split":
        i = at[op["id"]]
        tail = {**segs[i], "id": "new:split", "start": op["at"]}
        segs[i]["end"] = op["at"]
        segs.insert(i + 1, tail)
    elif t == "remove":
        del segs[at[op["id"]]]
    elif t == "add":
        segs.append(seg("new:add", op["start"], op["end"]))
    elif t == "move":
        segs.insert(op["index"], segs.pop(at[op["id"]]))
    elif t == "cueMove":
        c = cues[op["i"]]
        c["start"], c["end"] = op["start"], op["start"] + c["end"] - c["start"]
    elif t == "cueResize":
        cues[op["i"]]["start" if op["edge"] == "in" else "end"] = op["to"]
    else:
        raise AssertionError(t)
    if not t.startswith("cue"):
        del doc["cues"]  # lời khi đổi đoạn do server dời/nhận lại
    return doc


@pytest.mark.parametrize("v", VECTORS, ids=[v["name"] for v in VECTORS])
def test_edit_vectors(v):
    plan = make_plan(v["plan"]["segments"], v["plan"].get("cues", ()), hook_card=None)

    def go():
        doc = apply_op(plan_to_doc(plan), v["op"])
        return run(plan, clean_edits(doc), src_dur=v["plan"]["duration_src"])[0]

    exp = v["expect"]
    if not exp["ok"]:
        with pytest.raises(ValueError, match=exp["error"]):
            go()
        return
    res = go()
    if "segments" in exp:
        assert spans(res.plan) == exp["segments"]
    if "cues" in exp:
        got = cue_list(res.plan)
        assert [c[2] for c in got] == [c[2] for c in exp["cues"]]
        assert [x for c in got for x in c[:2]] == pytest.approx([x for c in exp["cues"] for x in c[:2]])


# ---- timeline ------------------------------------------------------------------------------------
LEN, SRC, TIME = "độ dài phải từ 3 đến 120 giây", "ngoài độ dài nguồn", "thời gian không hợp lệ"
CNT, TOT = "từ 1 đến 8 đoạn", "Tổng độ dài vượt 300 giây"


@pytest.mark.parametrize("timeline,msg", [
    ([seg("s1", 20, 10)], LEN), ([seg("s1", 20, 20)], LEN), ([seg("s1", -1, 10)], SRC),
    ([seg("s1", math.nan, 10)], TIME), ([seg("s1", 10, math.inf)], TIME), ([seg("s1", "10", 20)], TIME),
    ([seg("s1", 10, 12.9)], LEN), ([seg("s1", 10, 130.1)], LEN), ([], CNT),
    ([seg(f"new:{i}", i * 10, i * 10 + 5) for i in range(9)], CNT),
    ([seg("new:a", 0, 120), seg("new:b", 120, 240), seg("new:c", 240, 301)], TOT),
    ([seg("s1", 10, 400.06)], SRC),
    ([seg("s1", 10, 20), seg("s1", 30, 40)], "bị lặp"),
    ([seg("khongco", 10, 20)], "không tồn tại"),
    ([{"id": "new:a"}], TIME),
])
def test_timeline_rejects_degenerate_segments(timeline, msg):
    f = Fakes()
    with pytest.raises(EditError, match=msg):
        run(make_plan(), {"timeline": timeline}, src_dur=400.0, fakes=f)
    assert f.replans == []  # kiểm hết trước khi tính toán nặng


def test_end_just_past_source_is_clamped():
    res, _ = run(make_plan(), {"timeline": [seg("s1", 90, 100.04)]})
    assert spans(res.plan) == [[90, 100.0]]
    with pytest.raises(EditError, match=SRC):
        run(make_plan(), {"timeline": [seg("s1", 90, 100.06)]})


def test_timeline_reorder_add_remove():
    plan = make_plan()
    before = plan.model_dump()
    res, f = run(plan, {"timeline": [seg("s2", 40, 52), seg("new:x", 60, 70, title="Mới"), seg("s1", 10, 20)]},
                 fakes=Fakes([Word(w="Xin", start=1, end=2), Word(w="chào", start=2, end=3)]))
    p = res.plan
    assert [s.id for s in p.segments] == ["s2", "new:x", "s1"] and [s.start for s in p.segments] == [0, 12, 22]
    EditPlan.model_validate(p.model_dump())
    assert f.replans == [(60.0, 70.0, 12.0, "new:xc")] and f.regens == [60.0]
    assert res.changed == ["new:x"] and p.segments[1].title == "Mới" and p.segments[0].title == "T2"
    assert [c.start for c in p.clips] == [0, 12, 22]
    # lời đoạn giữ nguyên dời theo vị trí mới; đoạn mới nhận lời từ regen_words
    assert [(l.text, l.start) for l in p.lines] == [("hai", 2), ("Xin chào", 13), ("một", 23)]
    assert plan.model_dump() == before  # thuần: không sửa plan đầu vào

    res2, f2 = run(p, {"timeline": [seg("s1", 10, 20)]})
    assert [s.id for s in res2.plan.segments] == ["s1"] and f2.replans == [] and res2.changed == []
    assert cue_list(res2.plan) == [[1, 3, "một"]] and res2.plan.hook_card.end == 4.0


def test_removed_original_segment_can_be_restored_from_history():
    """Bản nháp/undo sống qua các lần render: đoạn gốc đã bị xoá khỏi plan vẫn dựng lại được."""
    plan = make_plan()
    full = plan_to_doc(plan)
    cut, _ = run(plan, {"timeline": full["timeline"][:1]})
    back, f = run(cut.plan, clean_edits(full))
    assert spans(back.plan) == spans(plan) and cue_list(back.plan) == cue_list(plan)
    assert back.changed == ["s2"] and len(f.replans) == 1 and f.regens == [] and any("s2" in w for w in back.warnings)


def test_overlapping_source_windows_warn():
    res, _ = run(make_plan(), {"timeline": [seg("s1", 10, 20), seg("new:y", 15, 25)]})
    assert len(res.warnings) == 1 and "nguồn" in res.warnings[0] and len(res.plan.segments) == 2
    res, _ = run(make_plan(), {"timeline": [seg("s1", 10, 15), seg("new:y", 15, 20)]})
    assert res.warnings == []


# ---- cue -----------------------------------------------------------------------------------------
def cue(s, e, text="a"):
    return {"start": s, "end": e, "text": text}


def test_cues_overlap_trimmed_and_degenerate_rejected():
    lines, warns = normalize_cues([cue(3, 6, "B"), cue(1, 4, "A")], 20.0)
    assert [(l.text, l.start, l.end) for l in lines] == [("A", 1, 3), ("B", 3, 6)] and len(warns) == 1
    for bad, msg in (([cue(5, 5)], "kết thúc phải sau bắt đầu"), ([cue(5, 4)], "kết thúc phải sau bắt đầu"),
                     ([cue(1, 4), cue(1.2, 6)], "ngắn hơn 0.3 giây"), ([cue(1, 1.2)], "ngắn hơn 0.3 giây"),
                     ([cue(19.9, 25)], "ngắn hơn 0.3 giây"), ([cue(20, 25)], "ngoài độ dài video"),
                     ([cue(math.nan, 3)], "thời gian không hợp lệ"), ([cue(-1, 3)], "thời gian không hợp lệ"),
                     ([cue(i, i + 0.5) for i in range(501)], "Tối đa 500")):
        with pytest.raises(EditError, match=msg):
            normalize_cues(bad, 20.0)
    lines, warns = normalize_cues([cue(18, 25)], 20.0)
    assert lines[0].end == 20.0 and len(warns) == 1
    assert len(normalize_cues([cue(3, 3.3)], 20.0)[0]) == 1  # đúng 0.3 s (sai số dấu phẩy động) vẫn nhận
    lines, warns = normalize_cues([cue(1, 4), cue(2, 3, "  ")], 20.0)  # cue rỗng bị bỏ, không cắt cue khác
    assert [(l.start, l.end) for l in lines] == [(1, 4)] and len(warns) == 1


def test_cues_replace_lines_on_new_timeline_without_regen():
    res, f = run(make_plan(), {"timeline": [seg("s1", 10, 26)], "cues": [cue(1, 4, "A"), cue(3, 30, "B")]})
    assert cue_list(res.plan) == [[1, 3, "A"], [3, 16, "B"]] and f.regens == [] and len(res.warnings) == 2
    assert res.plan.lyrics_source == "youtube"


def test_cue_text_cap_and_nul():
    assert clean_edits({"cues": [cue(1, 2, "x" * 300)]})["cues"][0]["text"] == "x" * 300
    for bad in (cue(1, 2, "x" * 301), cue(1, 2, "a\x00b"), cue(1, 301), cue(-1, 2), cue(float("nan"), 2),
                cue(5, 5), {"start": 1, "end": 2}, {**cue(1, 2), "la": 1}, "chuỗi"):
        with pytest.raises(ValueError):
            clean_edits({"cues": [bad]})
    for bad in ({"cues": None}, {"cues": [cue(i * 0.5, i * 0.5 + 0.4) for i in range(501)]}):
        with pytest.raises(ValueError):
            clean_edits(bad)


@pytest.mark.parametrize("bad", [
    None, [], [seg(f"new:{i}", 0, 5) for i in range(9)], ["x"], [{"id": "s1", "start": 1}], [seg(5, 1, 9)],
    [seg("new:", 1, 9)], [seg("new:" + "a" * 17, 1, 9)], [seg("a b", 1, 9)], [seg("s1\n", 1, 9)],
    [seg("s1", True, 9)], [seg("s1", 1, math.inf)], [seg("s1", 1, 9, title="x" * 201)], [seg("s1", 1, 9, clips=[])],
])
def test_clean_edits_rejects_bad_timeline(bad):
    with pytest.raises(ValueError):
        clean_edits({"timeline": bad})


def test_exclusive_keys():
    for bad in ({"timeline": [seg("s1", 1, 9)], "segments": []}, {"cues": [], "lines": []}):
        with pytest.raises(ValueError, match="không dùng cùng lúc"):
            clean_edits(bad)
        with pytest.raises(EditError, match="không dùng cùng lúc"):
            run(make_plan(), bad)
    out = clean_edits({"timeline": [seg("new:Ab_1", 1, 9)], "cues": []})
    assert clean_edits(out) == out


# ---- trạng thái đầy đủ ----------------------------------------------------------------------------
@pytest.mark.parametrize("hook_end", [3.25, 5.5, 8.0])
def test_doc_roundtrip(hook_end):
    plan = make_plan(brand=Brand(name="K", collection=3), caption="c", hashtags=["#a"])
    plan.hook_card.end = hook_end  # độ dài thẻ hook tuỳ chọn được giữ qua render lại
    notes = []
    doc = plan_to_doc(plan, warnings=notes)
    assert notes == []
    assert set(doc) == {"timeline", "cues", "hook", "brand", "layout", "caption", "hashtags"}
    res, f = run(plan, clean_edits(json.loads(json.dumps(doc))))
    assert res.plan == plan and f.replans == [] and f.regens == [] and res.changed == [] and res.warnings == []


def test_doc_of_degraded_plan_is_still_accepted():
    """plan cũ có lời chồng/vượt độ dài/quá dài: doc vẫn qua được clean_edits + apply_edits."""
    plan = make_plan(cues=((1, 5, "x" * 400), (4, 6, "b"), (6, 6.1, "ngắn"), (21, 30, "cuối"), (40, 41, "ngoài")),
                     hook_card=None, caption="c" * 3000, hashtags=["#" + "h" * 80] * 50)
    plan.segments[0].title = "t\x00" * 300
    notes = []
    res, f = run(plan, clean_edits(plan_to_doc(plan, warnings=notes)))
    text = "\n".join(notes)
    for word in ("Lời #1", "chồng", "ngắn hơn", "Bỏ lời #5", "caption", "hashtags", "hashtag #1", "Đoạn s1: tiêu đề"):
        assert word in text, word
    assert [(l.start, l.end) for l in res.plan.lines] == [(1, 4), (4, 6), (21, 22)] and f.replans == []


# ---- tương thích payload cũ -----------------------------------------------------------------------
def test_legacy_edits_payload_still_works():
    res, f = run(make_plan(), clean_edits({"lines": [{"index": 0, "text": "ĐÃ SỬA"}],
                                           "segments": [{"id": "s2", "start": 40.0, "end": 48.0}]}))
    assert [l.text for l in res.plan.lines] == ["ĐÃ SỬA"] and f.regens == [40.0] and res.plan.duration == 18.0
    assert res.plan.lyrics_source == "youtube" and res.changed == ["s2"] and f.replans == [(40.0, 48.0, 10.0, "s2c")]

    res, _ = run(make_plan(), clean_edits({"segments": [{"id": "s1", "start": 10.0, "end": 16.0}]}))
    assert res.plan.segments[1].start == 6.0 and res.plan.duration == 18.0
    hai = next(l for l in res.plan.lines if l.text == "hai")
    assert (hai.start, hai.end) == (8.0, 11.0)

    for bad in ({"start": -5, "end": 20}, {"start": 10, "end": 9999}, {"start": 10, "end": 11}):
        with pytest.raises(ValueError):
            run(make_plan(), {"segments": [{"id": "s1", **bad}]})

    res, f = run(make_plan(), {"hook": {"dark": "x:"}, "hashtags": [" a ", "#b", ""], "layout": "stack",
                               "brand": {"name": "N"}, "caption": "mới", "segments": [{"id": "lạ", "title": "?"}]})
    p = res.plan
    assert p.hook_card.dark == "x:" and p.hook_card.end == pytest.approx(5.5) and p.hashtags == ["#a", "#b"]  # mặc định giữ nguyên
    assert (p.layout, p.brand.name, p.caption) == ("stack", "N", "mới") and f.replans == [] and res.changed == []
    assert cue_list(p) == cue_list(make_plan()) and [s.title for s in p.segments] == ["T1", "T2"]


def test_constants():
    assert (editing.MIN_SEG_S, editing.MAX_SEG_S, editing.MAX_SEGS, editing.MAX_TOTAL_S) == (3.0, 120.0, 8, 300.0)
    assert (editing.MIN_CUE_S, editing.MAX_CUES, editing.MAX_CUE_CHARS) == (0.3, 500, 300)


# ---- fix round 1 ----------------------------------------------------------------------------------
@pytest.mark.parametrize("timeline,expected", [
    # "vắt" (9–12.5) thuộc s2 (bắt đầu ở 10), "đuôi" (8–11) thuộc s1 (dài 10 s)
    ([seg("s2", 40, 52), seg("s1", 10, 20)], [[0, 2.5, "vắt"], [20, 22, "đuôi"]]),
    ([seg("s2", 40, 52)], [[0, 2.5, "vắt"]]),
    ([seg("s1", 10, 20)], [[8, 10, "đuôi"]]),
])
def test_straddling_lines_are_clamped_not_lost(timeline, expected):
    plan = make_plan(cues=((8, 11, "đuôi"), (9, 12.5, "vắt")))
    res, _ = run(plan, {"timeline": timeline})
    assert cue_list(res.plan) == expected


def test_carried_line_warnings_are_reported():
    plan = make_plan(cues=((1, 4, "A"), (3, 6, "B"), (12, 15, "C")))
    res, _ = run(plan, {"timeline": [seg("s2", 40, 52), seg("s1", 10, 20)]})
    assert cue_list(res.plan) == [[2, 5, "C"], [13, 15, "A"], [15, 18, "B"]]
    assert any("chồng" in w for w in res.warnings)


def test_regenerated_lines_stay_inside_their_segment():
    res, _ = run(make_plan(), {"timeline": [seg("new:a", 60, 70), seg("s2", 40, 52)]},
                 fakes=Fakes([Word(w="Cuối", start=9, end=10)]))  # hold 0.9 s vượt cuối đoạn
    assert cue_list(res.plan)[0] == [9, 10, "Cuối"]


def test_length_checked_after_clamping_to_source():
    with pytest.raises(EditError, match=LEN):
        run(make_plan(), {"timeline": [seg("s1", 97.01, 100.04)]})  # 3.03 s trước khi kẹp, 2.99 s sau
    res, _ = run(make_plan(), {"timeline": [seg("s1", 97, 100.04)]})
    assert spans(res.plan) == [[97, 100]]


@pytest.mark.parametrize("edits", [
    {"timeline": [seg("s1", 10 ** 400, 20)]}, {"timeline": [seg("s1", 1, 10 ** 400)]},
    {"timeline": [seg("s1", -10 ** 400, 20)]}, {"cues": [cue(1, 10 ** 400)]},
    {"segments": [seg("s1", 1, 10 ** 400)]}, {"lines": [{"index": 10 ** 400, "text": "a"}]},
    {"brand": {"collection": 10 ** 400}},
])
def test_huge_ints_are_value_errors(edits):
    with pytest.raises(ValueError):
        clean_edits(edits)


def test_huge_ints_in_pure_model_and_options():
    from autoclip_vn.concepts import registry

    for bad in ({"timeline": [seg("s1", 1, 10 ** 400)]}, {"segments": [seg("s1", 10 ** 400, 20)]}):
        with pytest.raises(EditError, match=TIME):
            run(make_plan(), bad)
    with pytest.raises(EditError, match=TIME):
        normalize_cues([cue(1, 10 ** 400)], 20.0)
    with pytest.raises(ValueError):
        registry.validate_options("chorus", {"duration": 10 ** 400})


SEPARATORS = ["\r", "\n", "\r\n", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029", "\x01", "\t",
              "\x7f", "\x9f"]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_ass_control_characters_cannot_inject_lines(tmp_path, sep):
    import pysubs2

    from autoclip_vn.subtitles import write_ass

    evil = f"a{sep}Dialogue: 0,0:00:00.00,0:00:09.00,Lyric,,0,0,0,,CHEN"
    plan = make_plan(cues=((1, 3, evil),), hook_card=None)
    plan.segments[0].title = plan.segments[0].subtitle = evil
    path = write_ass(plan, tmp_path / "s.ass")
    raw = path.read_bytes().decode("utf-8")
    assert len([l for l in raw.splitlines() if l.startswith("Dialogue:")]) == 3  # 2 tiêu đề + 1 lời
    assert len(pysubs2.load(str(path)).events) == 3
    for ch in sep.replace("\n", ""):
        assert ch not in raw


def test_highnote_ass_neutralises_injection(tmp_path):
    from autoclip_vn.highnote import build_ass

    out = build_ass("hook\rDialogue: 0,x {\\an8}", "A4", "A4\r{x}", 5.0, [], tmp_path / "a.ass")
    text = out.read_bytes().decode("utf-8")
    assert "\rDialogue" not in text and "{\\an8}" not in text

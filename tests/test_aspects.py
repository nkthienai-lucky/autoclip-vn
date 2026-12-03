"""Bố cục 4 tỉ lệ (D3 Task 2)."""

import json
import re
import shutil
import subprocess
import unicodedata

import pysubs2
import pytest
from PIL import Image, ImageChops, ImageFont

from autoclip_vn import aspects, qa, render, subtitles
from autoclip_vn.config import FONTS_DIR
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
from autoclip_vn.overlay import frame_overlay, hook_card, stack_mask
from tests import golden_9x16 as golden

SERIF = FONTS_DIR / "DejaVuSerif.ttf"
SERIF_BOLD = FONTS_DIR / "DejaVuSerif-Bold.ttf"
CASES = [(r, lay) for r in ("9:16", "4:5", "1:1", "16:9") for lay in ("fill", "stack")]
LONG = ("rất dài " * 40)[:300]


def make_plan(layout="fill", *, text="Ngày ấy vẫn nhớ", title="Bài test", sub="Ca sĩ - INTRO", hook=True, src="x.mp4"):
    s1 = Segment(id="s1", window=Window(start=0.0, end=6.0, score=1), title=title, subtitle=sub, start=0.0,
                 clips=[Clip(id="a", src_in=0.0, src_out=3.0, start=0.0,
                             crop=Crop(mode="face", cx=0.3, keys=[(0.0, 0.3), (1.0, 0.7)])),
                        Clip(id="b", src_in=3.0, src_out=6.0, start=3.0, crop=Crop(mode="center"))])
    return EditPlan(source_path=src, layout=layout, segments=[s1],
                    hook_card=HookCard(dark="Nghe lại vẫn cuốn:", highlight="đoạn này", end=2.0) if hook else None,
                    brand=Brand(name="Kênh Test", collection=3), lines=[LyricLine(text=text, start=2.2, end=5.5)])


def test_ratios_complete_and_get_errors():
    assert aspects.RATIOS == ("9:16", "4:5", "1:1", "16:9") and tuple(aspects.ASPECTS) == aspects.RATIOS
    expected = {  # w, h, layouts, title_y, lyric_y, card (y, w, x), frame
        "9:16": (1080, 1920, ("fill", "stack"), {"fill": 1250, "stack": 1300}, {"fill": 835, "stack": 905},
                 (1300, 744, "center"), "full"),
        "4:5": (1080, 1350, ("fill", "stack"), {"fill": 880, "stack": 914}, {"fill": 587, "stack": 636},
                (914, 744, "center"), "compact"),
        "1:1": (1080, 1080, ("fill",), {"fill": 700}, {"fill": 930}, (560, 860, "center"), "compact"),
        "16:9": (1920, 1080, ("fill",), {"fill": 900}, {"fill": 1000}, (540, 900, "left"), "compact"),
    }
    for r, exp in expected.items():
        a = aspects.get(r)
        assert (a.ratio, a.w, a.h, a.layouts, a.title_y, a.lyric_y, (a.card_y, a.card_w, a.card_x),
                a.frame_style) == (r, *exp)
        assert aspects.for_size(a.w, a.h) is a
    assert aspects.get("9:16").video_h == 1020 and aspects.get("4:5").video_h == 716
    assert aspects.get("16:9").title_align == "left" and aspects.get("16:9").margin_x == 96
    assert aspects.get("1:1").title_align == "center"
    assert aspects.for_size(720, 1280).ratio == "9:16"
    for bad in ("2:3", "", None, "9x16"):
        with pytest.raises(ValueError, match="tỉ lệ phải thuộc"):
            aspects.get(bad)
    public = json.loads(json.dumps(aspects.to_public()))
    assert [p["ratio"] for p in public] == list(aspects.RATIOS)
    p = public[3]
    assert (p["w"], p["card_x"], p["margin_x"], p["layouts"]) == (1920, "left", 96, ["fill"])
    assert p["notcao"]["panel"] == {"x": 1080, "y": 221, "w": 840, "h": 638}


def test_notcao_rects_tile_frame():
    exp = {"9:16": ((0, 0, 1080, 1100), (0, 1100, 1080, 820), 1.0),
           "4:5": ((0, 0, 1080, 530), (0, 530, 1080, 820), 1.0),
           "1:1": ((0, 0, 1080, 424), (108, 424, 864, 656), 0.8),
           "16:9": ((0, 0, 1080, 1080), (1080, 221, 840, 638), 0.7778)}
    for r, (video, panel, scale) in exp.items():
        a = aspects.get(r)
        g = a.notcao
        v, p = g.video, g.panel
        assert (v, p, g.panel_scale) == (aspects.Rect(*video), aspects.Rect(*panel), scale)
        assert g.bg == (11, 11, 22)
        for rc in (v, p):
            assert rc.x >= 0 and rc.y >= 0 and rc.x + rc.w <= a.w and rc.y + rc.h <= a.h
            assert rc.w % 2 == 0 and rc.h % 2 == 0
        assert v.x + v.w <= p.x or p.x + p.w <= v.x or v.y + v.h <= p.y or p.y + p.h <= v.y
        assert abs(p.w - 1080 * g.panel_scale) <= 1 and abs(p.h - 820 * g.panel_scale) <= 1


def test_layout_resolution_and_plan_for():
    for r in ("9:16", "4:5"):
        assert aspects.resolve_layout(aspects.get(r), "stack") == "stack"
    for r in ("1:1", "16:9"):
        assert aspects.resolve_layout(aspects.get(r), "stack") == "fill"
        assert aspects.resolve_layout(aspects.get(r), "fill") == "fill"
    plan = make_plan("stack")
    before = plan.model_dump()
    out = aspects.plan_for(plan, "16:9")
    assert (out.width, out.height, out.layout) == (1920, 1080, "fill")
    assert aspects.plan_for(plan, "4:5").layout == "stack"
    out.lines[0].text = "đổi"
    assert plan.model_dump() == before  # bản sao sâu
    with pytest.raises(ValueError, match="tỉ lệ"):
        aspects.plan_for(plan, "3:2")


# ---------- golden 9:16 ----------
def test_9x16_unchanged_golden(tmp_path):
    for lay in ("fill", "stack"):
        assert golden.ass_bytes(lay, tmp_path) == (golden.DATA / f"golden_9x16_{lay}.ass").read_bytes()
    commands = json.loads((golden.DATA / "golden_9x16_command.json").read_text(encoding="utf-8"))
    for lay in ("fill", "stack"):
        assert golden.command(lay) == commands[lay]
    assert golden.graphics_hashes(tmp_path) == json.loads((golden.DATA / "golden_9x16_graphics.json").read_text())
    snap = golden.pixel_hash(golden.DATA / "golden_9x16_frame.png")
    assert golden.pixel_hash(frame_overlay(golden.BRAND, tmp_path / "f.png")) == snap
    a = aspects.get("9:16")
    assert golden.pixel_hash(frame_overlay(golden.BRAND, tmp_path / "f2.png", a)) == snap
    for lay in ("fill", "stack"):
        p = golden.plan(lay)
        assert subtitles.build_ass(p, a).to_string("ass") == subtitles.build_ass(p).to_string("ass")
    h = json.loads((golden.DATA / "golden_9x16_graphics.json").read_text())
    card, card_h = hook_card(golden.CARD, golden.BRAND, tmp_path / "c.png", aspect=a)
    assert (golden.pixel_hash(card), card_h) == (h["card"], h["card_h"])
    assert golden.pixel_hash(stack_mask(tmp_path / "m.png", aspect=a)) == h["mask"]
    assert (render.STACK_H, render.CARD_CENTER_Y) == (1020, 1300)
    assert subtitles.LAYOUT_Y == {"fill": {"lyric": 835, "title": 1250}, "stack": {"lyric": 905, "title": 1300}}


def test_9x16_wrap_unchanged_golden(tmp_path):
    """Chữ sát một dòng / hai-ba dòng vừa khung: không chèn \\N, không đổi cỡ (snapshot từ mã cũ 3eb003f)."""
    for lay in ("fill", "stack"):
        assert golden.wrap_ass_bytes(lay, tmp_path) == (golden.DATA / f"golden_9x16_wrap_{lay}.ass").read_bytes()


def test_9x16_intervenes_only_on_overflow():
    plan = make_plan(text="x" * 120, title=("tựa đề dài " * 30)[:200], sub="ngắn")
    title, lyric = (e.text for e in subtitles.build_ass(plan))
    assert r"\N" in lyric.split("}", 1)[1]  # từ rộng hơn khung
    assert r"\fs" in title.split("}", 1)[0] or title.split(r"\N{")[0].count(r"\N") == 2  # quá 3 dòng
    nbsp = "mộtcụmtừ\u00a0" * 8  # libass không ngắt ở khoảng trắng cứng: phải tự ngắt
    assert r"\N" in subtitles.build_ass(make_plan(text=nbsp))[-1].text


def _balanced(out, fs, path):
    widths = [_libass_width(path, fs, 0, line) for line in out.split(r"\N")]
    return min(widths) >= 0.6 * max(widths)


@pytest.mark.parametrize("title", [t for t, _ in golden.WRAP_TITLES])
def test_inserted_breaks_are_balanced(title):
    text = title.upper()
    full = ImageFont.truetype(str(SERIF_BOLD), 58).getlength(text)
    fs, out = subtitles.fit_text(text, SERIF_BOLD, int(full * 0.95), 58)  # thừa một chút: không để từ mồ côi
    assert fs == 58 and out.count(r"\N") == 1 and _balanced(out, fs, SERIF_BOLD), out
    assert out.replace(r"\N", " ") == text


@pytest.mark.parametrize("ratio", ["4:5", "1:1", "16:9"])
def test_other_aspects_breaks_are_balanced(ratio):
    subs = subtitles.build_ass(aspects.plan_for(golden.wrap_plan("fill"), ratio))
    for ev in subs.events:
        for part in ev.text.split(r"\N{"):
            body = part.split("}", 1)[1]
            if body.count(r"\N") == 1:
                path = SERIF_BOLD if ev.style == "Title" else SERIF
                assert _balanced(body, 40, path), body


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")
@pytest.mark.parametrize("ratio", ["4:5", "1:1", "16:9"])
def test_libass_never_reflows_inserted_lines(tmp_path, ratio):
    """libass thật: bật hay tắt tự ngắt (WrapStyle 0/2) phải cho cùng khung hình."""
    a = aspects.get(ratio)
    kerned = "AVATAR TO WAVE YOLO AVA TAT " * 7
    plans = [golden.wrap_plan("fill"), make_plan(text=LONG, title=kerned[:200], sub=("i l " * 50), hook=False),
             make_plan(text=kerned, title=("tựa đề dài " * 30)[:200], sub=kerned[:200], hook=False)]
    for n, plan in enumerate(plans):
        subs = subtitles.build_ass(aspects.plan_for(plan, ratio))
        for ev in subs.events:  # dàn mọi sự kiện thành từng khung riêng, bỏ fade
            ev.text = ev.text.replace(r"\fad(250,0)", "").replace(r"\fad(120,120)", "")
        for i, ev in enumerate(subs.events):
            ev.start, ev.end = i * 1000, (i + 1) * 1000
        shots = []
        for wrap in ("0", "2"):
            subs.info["WrapStyle"] = wrap
            path = tmp_path / f"{n}_{wrap}.ass"
            subs.save(str(path))
            res = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={a.w}x{a.h}:r=1:d={len(subs.events)}",
                 "-vf", f"ass={render._q(path)}:fontsdir={render._q(FONTS_DIR)}", "-f", "framemd5", "-"],
                check=True, capture_output=True, text=True)
            shots.append([ln for ln in res.stdout.splitlines() if not ln.startswith("#")])
        assert len(shots[0]) == len(subs.events)
        assert shots[0] == shots[1], [subs.events[i].text for i, (x, y) in enumerate(zip(*shots)) if x != y]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")
def test_qa_check_size(tmp_path):
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1080x1080:r=10:d=1", "-f", "lavfi",
                    "-i", "sine=d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(v)],
                   check=True)
    assert not any("Kích thước" in i for i in qa.check(v, 1.0, size=(1080, 1080))["issues"])
    assert "Kích thước 1080x1080 khác 1080x1920" in qa.check(v, 1.0)["issues"]


# ---------- ASS ----------
_TAG = re.compile(r"\{[^}]*\}")


def _libass_width(path, size, spacing, text):
    """Bề rộng libass vẽ: cỡ chữ = cao cả dòng (ascent+descent), không kerning, cộng giãn chữ mỗi ký tự."""
    f = ImageFont.truetype(str(path), 1000)
    kw = {"features": ["-kern"]} if f.layout_engine == ImageFont.Layout.RAQM else {}
    asc, desc = f.getmetrics()
    return f.getlength(text, **kw) * size / (asc + desc) + spacing * len(text)


def _blocks(subs: pysubs2.SSAFile, a):
    """(sự kiện, trái, phải, trên, dưới) của khối chữ; mô phỏng libass tự ngắt đoạn rộng hơn vùng lề."""
    out = []
    for ev in subs.events:
        style = subs.styles[ev.style]
        path = SERIF_BOLD if style.bold else SERIF
        x, y = (int(v) for v in re.search(r"\\pos\((\d+),(\d+)\)", ev.text).groups())
        an = re.search(r"\\an(\d)", ev.text)
        an = int(an.group(1)) if an else int(style.alignment)
        avail = a.w - style.marginl - style.marginr
        size, height, width = style.fontsize, 0.0, 0.0
        for line in ev.text.split(r"\N"):
            for m in re.finditer(r"\\fs(\d+)", line):
                size = int(m.group(1))
            rows = [""]
            for word in _TAG.sub("", line).split(" "):
                trial = f"{rows[-1]} {word}" if rows[-1] else word
                if rows[-1] and _libass_width(path, size, style.spacing, trial) > avail:
                    rows.append(word)
                else:
                    rows[-1] = trial
            if a.ratio != "9:16":  # ngoài 9:16 mọi ngắt dòng do ta chèn: libass không được ngắt thêm
                assert len(rows) == 1, (ev.style, rows)
            width = max([width] + [_libass_width(path, size, style.spacing, r) for r in rows])
            height += size * len(rows)
        assert width <= avail + 0.5, (ev.style, width, avail)  # không từ nào tràn lề
        left = x if an in (1, 4, 7) else x - width / 2
        top = y if an in (7, 8, 9) else y - height / 2
        assert height <= 6 * style.fontsize + 0.5 if ev.style == "Title" else height <= 3 * style.fontsize + 0.5
        out.append((ev, left, left + width, top, top + height))
    return out


@pytest.mark.parametrize("ratio,layout", CASES)
@pytest.mark.parametrize("long", ["", "words", "narrow"])
def test_ass_positions_inside_frame(ratio, layout, long):
    a = aspects.get(ratio)
    kw = {"": {}, "words": dict(text=LONG, title=("tựa đề dài " * 30)[:200], sub=("phụ đề dài " * 30)[:200]),
          "narrow": dict(text="i l " * 75, title="i l " * 50, sub="i l " * 50)}[long]
    plan = aspects.plan_for(make_plan(layout, **kw), ratio)
    subs = subtitles.build_ass(plan)
    assert (subs.info["PlayResX"], subs.info["PlayResY"]) == (str(a.w), str(a.h))
    lay = aspects.resolve_layout(a, layout)
    ty, ly = a.title_y[lay], a.lyric_y[lay]
    if ratio in ("9:16", "4:5"):
        assert ly < ty
    assert abs(ty - ly) >= a.sub_fs
    for style in subs.styles.values():
        assert 0 <= style.marginl < a.w / 2 and 0 <= style.marginr < a.w / 2
    blocks = _blocks(subs, a)
    assert {b[0].style for b in blocks} == {"Title", "Lyric"}
    for ev, left, right, top, bottom in blocks:
        x, y = (int(v) for v in re.search(r"\\pos\((\d+),(\d+)\)", ev.text).groups())
        assert 0 <= x <= a.w and 0 <= y <= a.h
        assert ev.text.count(r"\N") <= (5 if ev.style == "Title" else 2)
        assert left >= 0 and right <= a.w and top >= 0 and bottom <= a.h, (ev.style, left, right, top, bottom)
        if ev.style == "Lyric":
            assert bottom <= a.h - aspects.BOTTOM_MARGIN, (bottom, a.h)  # lời không chạm mép dưới
    title = next(b for b in blocks if b[0].style == "Title")
    lyric = next(b for b in blocks if b[0].style == "Lyric")
    assert title[4] <= lyric[3] or lyric[4] <= title[3], (title[3:], lyric[3:])  # không chồng chữ
    t_text = title[0].text
    if a.title_align == "left":
        assert rf"\an7\pos({a.margin_x},{ty})" in t_text
    else:
        assert rf"\an8\pos({a.w // 2},{ty})" in t_text
    assert rf"\pos({a.w // 2}," in lyric[0].text


# ---------- fit_text ----------
def _widths(fs, s):
    f = ImageFont.truetype(str(SERIF), fs)
    return [f.getlength(line) for line in s.split(r"\N")]


def test_fit_text_short_is_untouched():
    assert subtitles.fit_text("Ngày ấy  vẫn nhớ", SERIF, 920, 39) == (39, "Ngày ấy  vẫn nhớ")
    assert subtitles.fit_text("", SERIF, 920, 39) == (39, "")
    assert subtitles.fit_text("   ", SERIF, 920, 39) == (39, "")


def test_fit_text_wraps_at_base_size_then_shrinks():
    two = "Một mai em lỡ vấp ngã trên đời thay đổi, nhìn về anh người chẳng khiến em"
    fs, out = subtitles.fit_text(two, SERIF, 920, 39)
    assert fs == 39 and out.count(r"\N") == 1 and out.replace(r"\N", " ") == two
    fs, out = subtitles.fit_text(LONG, SERIF, 920, 60)
    assert 26 <= fs < 60


@pytest.mark.parametrize("max_w", [920, 500, 200])
@pytest.mark.parametrize("text", [LONG, "a" * 300, "Đ" * 300, "một " + "x" * 200 + " hai",
                                  unicodedata.normalize("NFD", "ngữ " * 75), "a\nb\r\tc " * 40])
def test_fit_text_bounds(text, max_w):
    fs, out = subtitles.fit_text(text, SERIF, max_w, 39)
    lines = out.split(r"\N")
    assert 26 <= fs <= 39 and 1 <= len(lines) <= 3 and all(lines)
    assert max(_widths(fs, out)) <= max_w
    assert not re.search(r"[\r\n\t]", out)


def test_fit_text_long_word_is_cut_with_ellipsis():
    fs, out = subtitles.fit_text("a" * 300, SERIF, 920, 39)
    assert fs == 26 and out.count(r"\N") == 2 and out.endswith("…")
    fs, out = subtitles.fit_text("a" * 300, SERIF, 920, 39, max_lines=1)
    assert r"\N" not in out and out.endswith("…") and _widths(fs, out)[0] <= 920
    fs, out = subtitles.fit_text("a" * 60, SERIF, 920, 39)  # đủ chỗ: cắt cứng, không mất chữ
    assert out.replace(r"\N", "").count("a") == 60 and "…" not in out


def test_fit_text_keeps_combining_marks_and_degenerate_width():
    word = "e\u0323\u0302" * 100
    _, out = subtitles.fit_text(word, SERIF, 300, 39)
    for line in out.split(r"\N"):
        assert line == "…" or not unicodedata.combining(line[0])
    fs, out = subtitles.fit_text("chữ", SERIF, 1, 39)  # khung quá hẹp: không treo, không ném lỗi
    assert fs == 26 and len(out.split(r"\N")) <= 3


def test_ass_injection_neutralised(tmp_path):
    evil = r"{\an9}{\pos(0,0)}\N\N\N\N\h" + "\r\nDialogue: x"
    for ratio in aspects.RATIOS:
        plan = aspects.plan_for(make_plan(text=evil * 4, title=evil, sub=evil), ratio)
        subs = pysubs2.load(str(subtitles.write_ass(plan, tmp_path / "s.ass")))
        assert len(subs.events) == 2
        for ev in subs.events:
            own = _TAG.sub("", ev.text)  # bỏ thẻ của ta; phần còn lại là chữ người dùng + ngắt dòng của ta
            assert "{" not in own and "}" not in own
            assert not re.search(r"\\[^N\u200b]", own)  # mọi "\" của người dùng đều bị tách khỏi ký tự sau
            assert len(re.findall(r"\{\\", ev.text)) <= 3
            assert r"{\an9}" not in ev.text and r"{\pos(0,0)}" not in ev.text
            assert own.count(r"\N") <= 5


def test_hook_card_never_overflows(tmp_path):
    card = HookCard(dark=("vế đầu dài " * 40)[:300], highlight="y" * 300)
    for ratio in aspects.RATIOS:
        a = aspects.get(ratio)
        path, h = hook_card(card, Brand(), tmp_path / "c.png", aspect=a)
        with Image.open(path) as im:
            assert im.size == (a.card_w, h)
        assert h <= 2 * min(a.card_y, a.h - a.card_y)
        plan = aspects.plan_for(make_plan(), ratio)
        cmd = render.build_command(plan, 1280, 720, None, tmp_path / "o.mp4",
                                   render.Graphics(card_png=path, card_h=h), encoder="libx264")
        fc = cmd[cmd.index("-filter_complex") + 1]
        x, y = re.search(r"overlay=x=([^:]+):y=(\d+):eof", fc).groups()
        assert x == (str(a.margin_x) if a.card_x == "left" else "(W-w)/2")
        assert 0 <= int(y) <= a.h - h


@pytest.mark.parametrize("ratio", aspects.RATIOS)
def test_build_command_geometry(ratio, tmp_path):
    a = aspects.get(ratio)
    g = render.Graphics(mask_png=tmp_path / "m.png")
    for plan in (aspects.plan_for(make_plan("stack"), ratio),
                 make_plan("stack").model_copy(update={"width": a.w, "height": a.h})):  # stack chưa quy đổi
        cmd = render.build_command(plan, 1280, 720, None, tmp_path / "o.mp4", g, encoder="libx264")
        fc = cmd[cmd.index("-filter_complex") + 1]
        if "stack" in a.layouts:
            assert f"scale={a.w}:{a.video_h}:flags=lanczos" in fc and f"scale={a.w}:{a.video_h}[mk]" in fc
        else:
            assert "alphamerge" not in fc and "boxblur" not in fc and str(tmp_path / "m.png") not in cmd
            assert f"scale={a.w}:{a.h}:flags=lanczos" in fc


def test_stack_mask_follows_aspect(tmp_path):
    with Image.open(stack_mask(tmp_path / "m.png", aspect=aspects.get("4:5"))) as im:
        assert im.size == (1080, 716) and im.getpixel((5, 500)) == 255 and im.getpixel((5, 715)) < 30
        assert im.getpixel((5, 560)) < 255


@pytest.mark.parametrize("ratio", ["4:5", "1:1", "16:9"])
def test_compact_frame_does_not_cover_content(tmp_path, ratio):
    a = aspects.get(ratio)
    brand = Brand(name="Tên kênh rất dài " * 7, tagline="khẩu hiệu rất dài " * 6, collection=9999)
    with Image.open(frame_overlay(brand, tmp_path / "f.png", a)) as im:
        assert im.size == (a.w, a.h) and im.mode == "RGBA"
        alpha = im.getchannel("A")
        mid = alpha.crop((a.w // 5, a.h // 5, a.w * 4 // 5, a.h * 4 // 5))
        assert mid.histogram()[0] >= 0.95 * mid.width * mid.height
        assert alpha.crop((0, a.h // 5, a.w, a.h)).getbbox() is None  # không viền phải, không hoạ tiết đáy
        assert alpha.getpixel((a.w // 2, 0)) > 0  # dải tối mép trên
        # logo góc trên trái + COLLECTION góc trên phải: điểm màu vàng đục
        gold = ImageChops.multiply(im.getchannel("R").point(lambda v: 255 if v > 150 else 0),
                                   alpha.point(lambda v: 255 if v > 180 else 0))
        assert gold.crop((0, 0, 110, 140)).getbbox() and gold.crop((a.w - 160, 0, a.w, 140)).getbbox()
        assert gold.crop((a.w // 2, 0, a.w - 200, a.h // 5)).getbbox() is None  # chữ dài không tràn giữa


# ---------- render thật ----------
@pytest.fixture(scope="module")
def src(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("cần ffmpeg")
    p = tmp_path_factory.mktemp("asp") / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=6",
                    "-f", "lavfi", "-i", "sine=f=440:d=6:sample_rate=48000", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(p)], check=True)
    return p


@pytest.mark.parametrize("ratio,layout", [("9:16", "stack"), ("4:5", "stack"), ("1:1", "stack"), ("16:9", "fill")])
def test_render_each_aspect_dimensions(src, tmp_path, ratio, layout):
    a = aspects.get(ratio)
    plan = aspects.plan_for(make_plan(layout, src=str(src), text=LONG), ratio)
    card_png, card_h = hook_card(plan.hook_card, plan.brand, tmp_path / "card.png", aspect=a)
    gfx = render.Graphics(frame_png=frame_overlay(plan.brand, tmp_path / "frame.png", a), card_png=card_png,
                          card_h=card_h, mask_png=stack_mask(tmp_path / "mask.png", aspect=a))
    ass = subtitles.write_ass(plan, tmp_path / "s.ass")
    out = render.render(plan, 1280, 720, ass, tmp_path / "o.mp4", gfx)
    rep = qa.check(out, plan.duration, size=(a.w, a.h))
    assert (rep["width"], rep["height"]) == (a.w, a.h) and not any("Kích thước" in i for i in rep["issues"])
    assert abs(rep["duration"] - plan.duration) < 0.3 and rep["has_audio"] and not rep["black_segments"]
    shot = tmp_path / "shot.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-vf", "select=eq(n\\,120)", "-frames:v", "1",
                    str(shot)], check=True)
    with Image.open(shot) as im:
        assert im.size == (a.w, a.h) and max(hi for _, hi in im.convert("RGB").getextrema()) > 150

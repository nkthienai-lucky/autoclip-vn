"""Kiểm thử kiểm toán v0.4.0 cho Media, Subtitles, BrandKit, Reframe, Cache & Packaging."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import cv2
import numpy as np
import pysubs2
import pytest

import autoclip_vn
from autoclip_vn import aspects, audiomix, editing, engine, media, pipeline, render, settings, subtitles
from autoclip_vn import render_chunks as RC
from autoclip_vn.analysis import decode, shots
from autoclip_vn.brand_kit import BrandKit, brand_kit_fp, font_family_ass, hex_to_ass_bgr
from autoclip_vn.config import FONTS_DIR
from autoclip_vn.graph import Ctx
from autoclip_vn.models import (
    CAPTION_STYLES,
    Brand,
    Clip,
    Crop,
    EditPlan,
    HookCard,
    LyricLine,
    Segment,
    Window,
    Word,
)
from autoclip_vn.overlay import frame_overlay
from autoclip_vn.store import Store

ROOT = Path(__file__).resolve().parents[1]


def _make_plan(
    style: str = "classic",
    *,
    layout: str = "fill",
    crop: Crop | None = None,
    with_words: bool = True,
    with_hook: bool = True,
    brand_kit_fp_val: str = "",
    brand_kit_id: str = "",
    src: str = "/tmp/src.mp4",
    dur: float = 12.0,
) -> EditPlan:
    seg = Segment(
        id="s1",
        window=Window(start=10.0, end=10.0 + dur, score=1.0),
        title="Tiêu Đề Bài Hát Rất Dài Để Kiểm Tra Chồng Lấn",
        subtitle="Ca Sĩ - ĐIỆP KHÚC",
        start=0.0,
        clips=[Clip(id="s1c1", src_in=10.0, src_out=10.0 + dur, start=0.0, crop=crop or Crop(mode="center"))],
    )
    words = (
        [
            Word(w="Một", start=1.5, end=2.5),
            Word(w="mai", start=2.5, end=3.5),
            Word(w="em", start=3.5, end=4.5),
            Word(w="lỡ", start=4.5, end=5.5),
            Word(w="vấp", start=5.5, end=6.5),
            Word(w="ngã", start=6.5, end=7.5),
        ]
        if with_words
        else []
    )
    return EditPlan(
        source_path=src,
        layout=layout,
        style=style,
        brand_kit_id=brand_kit_id,
        brand_kit_fp=brand_kit_fp_val,
        segments=[seg],
        hook_card=HookCard(dark="Nghe lại vẫn cuốn:", highlight="đoạn này peak quá", end=3.5) if with_hook else None,
        brand=Brand(name="Kênh Viral", collection=7),
        lines=[LyricLine(text="Một mai em lỡ vấp ngã", start=1.5, end=7.5)],
        words=words,
        downbeats=[4.0, 6.5, 9.0],
    )


def test_edit_plan_new_fields_and_editing_brand_kit_id(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")

    plan = _make_plan("classic")
    assert plan.brand_kit_id == ""
    assert plan.brand_kit is None
    assert plan.multi_layout == "stack"

    doc = editing.plan_to_doc(plan)
    assert set(doc) == {"timeline", "cues", "hook", "brand", "layout", "caption", "hashtags"}

    # Chọn brand_kit_id mặc định khi style đang classic -> tự áp kit.caption_style và nhúng brand_kit
    res = editing.apply_edits(
        plan,
        {"brand_kit_id": "hormozi-pink"},
        src_dur=100.0,
        replan=lambda w, o, p: [],
        regen_words=lambda w: [],
    )
    assert res.plan.brand_kit_id == "hormozi-pink"
    assert isinstance(res.plan.brand_kit, BrandKit)
    assert res.plan.brand_kit_fp == brand_kit_fp(res.plan.brand_kit)
    assert res.plan.style == "hormozi"

    # Nếu edits truyền tường minh style thì giữ style đó
    res_style = editing.apply_edits(
        plan,
        {"brand_kit_id": "hormozi-pink", "style": "modern"},
        src_dur=100.0,
        replan=lambda w, o, p: [],
        regen_words=lambda w: [],
    )
    assert res_style.plan.style == "modern"

    # Xoá brand_kit_id về "" -> brand_kit=None, brand_kit_fp="none"
    cleared = editing.apply_edits(
        res.plan,
        {"brand_kit_id": ""},
        src_dur=100.0,
        replan=lambda w, o, p: [],
        regen_words=lambda w: [],
    )
    assert cleared.plan.brand_kit is None
    assert cleared.plan.brand_kit_id == ""
    assert cleared.plan.brand_kit_fp == "none"

    # brand_kit_id không tồn tại -> EditError
    with pytest.raises(editing.EditError, match="Không tìm thấy Brand Kit"):
        editing.apply_edits(
            plan,
            {"brand_kit_id": "khong-ton-tai"},
            src_dur=100.0,
            replan=lambda w, o, p: [],
            regen_words=lambda w: [],
        )


def test_brand_kit_font_family_ass_and_classic_override(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")

    assert hex_to_ass_bgr("#F59E0B") == "&H000B9EF5&"
    assert font_family_ass("Be Vietnam Pro Bold") == "Be Vietnam Pro"
    assert font_family_ass("DejaVu Sans") == "Be Vietnam Pro"
    kit_bold = BrandKit(id="bold-kit", name="Bold", font_family="Be Vietnam Pro Bold",
                        primary_color="#F0F4F8", accent_color="#10B981", outline_color="#111827",
                        font_scale=1.2, y_offset_pct=-8)
    assert kit_bold.font_family_ass() == "Be Vietnam Pro"
    settings.save({"brand_kits": [kit_bold.model_dump()], "active_brand_kit": "bold-kit"})

    # 1) brand_kit_fp="none" không rơi về active_brand_kit
    p_none = _make_plan("hormozi", brand_kit_fp_val="none")
    subs_none = subtitles.build_ass(p_none)
    assert subs_none.styles["Lyric"].primarycolor == pysubs2.Color(255, 255, 255, 0)

    # 2) brand_kit_fp khác rỗng nhưng không khớp -> không âm thầm fallback sang active_brand_kit
    p_unknown = _make_plan("hormozi", brand_kit_fp_val="deadbeef00000000")
    subs_unknown = subtitles.build_ass(p_unknown)
    assert subs_unknown.styles["Lyric"].primarycolor == pysubs2.Color(255, 255, 255, 0)

    # 3) classic không kit/fp -> bỏ qua active_brand_kit để giữ golden 100%
    p_classic = _make_plan("classic")
    subs_classic = subtitles.build_ass(p_classic)
    assert subs_classic.styles["Title"].primarycolor == subtitles.GOLD
    assert subs_classic.styles["Lyric"].primarycolor == subtitles.WHITE

    # 4) classic có brand_kit -> áp màu, scale, y_offset
    subs_ckit = subtitles.build_ass(p_classic, brand_kit=kit_bold)
    assert subs_ckit.styles["Title"].primarycolor == pysubs2.Color(0x10, 0xB9, 0x81, 0)
    assert subs_ckit.styles["Lyric"].primarycolor == pysubs2.Color(0xF0, 0xF4, 0xF8, 0)
    assert subs_ckit.styles["Lyric"].fontsize == round(39 * 1.2)
    y_base = int(re.search(r"\\pos\(\d+,(\d+)\)", next(e for e in subs_classic.events if e.style == "Lyric").text).group(1))
    y_kit = int(re.search(r"\\pos\(\d+,(\d+)\)", next(e for e in subs_ckit.events if e.style == "Lyric").text).group(1))
    assert y_kit < y_base

    # 5) preset dùng "Be Vietnam Pro Bold" được chuẩn hoá thành "Be Vietnam Pro" trong ASS
    subs_pre = subtitles.build_ass(_make_plan("hormozi"), brand_kit=kit_bold)
    assert subs_pre.styles["Lyric"].fontname == "Be Vietnam Pro"


def test_box_highlight_alpha_and_font_metrics():
    subs = subtitles.build_ass(_make_plan("box_highlight"))
    evs = [e for e in subs.events if e.style == "Lyric"]
    assert evs
    assert any(r"\3c&H000B9EF5&\3a&H00&" in e.text for e in evs)
    assert all(r"\3a&H20&" in e.text for e in evs)

    # _preset_font với bold=True trên DejaVu Serif phải trả DejaVuSerif-Bold.ttf
    fc = subtitles.font_for(None)
    kit_serif = BrandKit(id="serif", name="Serif", font_family="DejaVu Serif")
    name, path = subtitles._preset_font("DejaVu Serif", fc, "", kit_serif, bold=True)
    assert name == "DejaVu Serif"
    assert path.name == "DejaVuSerif-Bold.ttf"

    # _build_modern_ass dùng (ascent + descent) / 1000 giống karaoke_neon
    long_words = [Word(w=f"Từ{i}", start=1.0 + i * 0.2, end=1.18 + i * 0.2) for i in range(12)]
    p_mod = _make_plan("modern")
    p_mod.words = long_words
    p_mod.lines = [LyricLine(text=" ".join(w.w for w in long_words), start=1.0, end=4.0)]
    subs_mod = subtitles.build_ass(p_mod)
    ev_mod = next(e for e in subs_mod.events if e.style == "Lyric")
    assert r"\N" in ev_mod.text


@pytest.mark.parametrize("ratio", aspects.RATIOS)
@pytest.mark.parametrize("style", [s for s in CAPTION_STYLES if s != "classic"])
@pytest.mark.parametrize("with_hook", [True, False])
def test_non_classic_anti_overlap_all_aspects(ratio, style, with_hook):
    a = aspects.get(ratio)
    plan = aspects.plan_for(_make_plan(style, with_hook=with_hook), ratio)
    subs = subtitles.build_ass(plan, a)
    t_fs = subs.styles["Title"].fontsize
    l_fs = subs.styles["Lyric"].fontsize
    min_gap = max(int(2.2 * l_fs + t_fs), 120)

    t_ev = next(e for e in subs.events if e.style == "Title")
    l_ev = next(e for e in subs.events if e.style == "Lyric")
    ty = int(re.search(r"\\pos\(\d+,(\d+)\)", t_ev.text).group(1))
    ly = int(re.search(r"\\pos\(\d+,(\d+)\)", l_ev.text).group(1))
    assert abs(ty - ly) >= min_gap, (ratio, style, with_hook, ty, ly, min_gap)

    if r"\an8" in t_ev.text and with_hook:
        assert ty >= round(a.h * 0.27), (ratio, style, ty)


def test_split_screen_lyric_at_seam_and_4x5_fallback():
    split_crop = Crop(mode="split", cx=0.25, cx2=0.75)

    # Split-screen trên 9:16 đặt lyric_y đúng đường chia giữa round(1920 * 0.52) = 998
    for style in ("modern", "hormozi", "box_highlight", "classic"):
        plan = _make_plan(style, crop=split_crop)
        subs = subtitles.build_ass(plan)
        l_ev = next(e for e in subs.events if e.style == "Lyric")
        ly = int(re.search(r"\\pos\(\d+,(\d+)\)", l_ev.text).group(1))
        assert ly == round(1920 * 0.52)

    # render._format_clip_filter chỉ bật split (vstack) khi H / W >= 1.5; 4:5 (1.25) phải fallback nhánh thường
    p45 = aspects.plan_for(_make_plan("hormozi", crop=split_crop), "4:5")
    cmd_45 = render.build_command(p45, 1920, 1080, None, Path("/tmp/o45.mp4"),
                                  aspect=aspects.get("4:5"), with_audio=False, venc=["-c:v", "libx264"])
    fc_45 = cmd_45[cmd_45.index("-filter_complex") + 1]
    assert "vstack" not in fc_45

    p916 = _make_plan("hormozi", crop=split_crop)
    cmd_916 = render.build_command(p916, 1920, 1080, None, Path("/tmp/o916.mp4"),
                                   aspect=aspects.get("9:16"), with_audio=False, venc=["-c:v", "libx264"])
    fc_916 = cmd_916[cmd_916.index("-filter_complex") + 1]
    assert "vstack=inputs=2" in fc_916


def test_cut_span_shifts_t_tags_and_consumes_karaoke_and_write_srt(tmp_path):
    # modern có \t(0,120,...)\t(120,230,...) và {\kf...}
    p_mod = _make_plan("modern", with_hook=False)
    subs_cut = subtitles.build_ass(p_mod, span=(3.0, 9.0))
    ev = next(e for e in subs_cut.events if e.style == "Lyric")
    # Đã cắt qua 1500ms đầu -> \t(0,120,...) đã hoàn tất, không lặp lại pop ở đầu chunk
    assert r"\t(0,120," not in ev.text
    # off_cs = 150cs: 1.5..2.5s (100cs) thành \kf0, 2.5..3.5s (100cs) còn \kf50
    assert r"{\kf0}Một {\kf50}mai" in ev.text

    # Trường hợp cắt giữa animation \t(0,120,...) sau 60ms (2 khung ở 30fps -> ~67ms)
    subs_mid = subtitles.build_ass(p_mod, span=(1.567, 5.0))
    ev_mid = next(e for e in subs_mid.events if e.style == "Lyric")
    assert r"\t(0,120," not in ev_mid.text
    assert re.search(r"\\t\(0,\d+,\\fscx103\\fscy103\)", ev_mid.text)

    # write_srt lọc \n\n / ký tự điều khiển trong lời
    srt_path = subtitles.write_srt(
        [LyricLine(text="Dòng một\n\nDòng hai\r\n", start=0.0, end=2.0), LyricLine(text="\n\n", start=2.0, end=3.0)],
        tmp_path / "out.srt",
    )
    txt = srt_path.read_text(encoding="utf-8")
    assert "Dòng một  Dòng hai" in txt
    assert txt.count("-->") == 1


def test_render_stack_eq_and_build_span_optimizations(tmp_path):
    # build_command layout="stack": non-classic có eq, classic giữ nguyên không eq
    p_mod_stack = _make_plan("modern", layout="stack")
    cmd_mod = render.build_command(p_mod_stack, 1920, 1080, None, tmp_path / "m.mp4",
                                   with_audio=False, venc=["-c:v", "libx264"])
    fc_mod = cmd_mod[cmd_mod.index("-filter_complex") + 1]
    assert "eq=contrast=1.05:saturation=1.12" in fc_mod

    p_cls_stack = _make_plan("classic", layout="stack")
    cmd_cls = render.build_command(p_cls_stack, 1920, 1080, None, tmp_path / "c.mp4",
                                   with_audio=False, venc=["-c:v", "libx264"])
    fc_cls = cmd_cls[cmd_cls.index("-filter_complex") + 1]
    assert "eq=contrast=1.05:saturation=1.12" not in fc_cls

    # _build_span: threads_cap ép lên bản sao venc, trim trước crop khi tĩnh, frame.png dùng eof_action=repeat
    venc_orig = ["-c:v", "libx264", "-threads", "8", "-crf", "20"]
    gfx = render.Graphics(frame_png=tmp_path / "frame.png")
    cmd_span = render.build_command(
        _make_plan("modern", with_hook=False), 1920, 1080, None, tmp_path / "s.ts",
        gfx=gfx, aspect=aspects.get("9:16"), span=(1.0, 4.0), with_audio=False,
        venc=venc_orig, threads_cap=2,
    )
    assert venc_orig == ["-c:v", "libx264", "-threads", "8", "-crf", "20"]  # không sửa bản gốc
    t_idxs = [i for i, tok in enumerate(cmd_span) if tok == "-threads"]
    assert cmd_span[t_idxs[-1] + 1] == "2"

    # frame.png nạp 1 khung, không -loop 1
    f_pos = cmd_span.index(str(gfx.frame_png))
    assert "-loop" not in cmd_span[max(0, f_pos - 6):f_pos]
    fc_span = cmd_span[cmd_span.index("-filter_complex") + 1]
    assert "overlay=0:0:eof_action=repeat[vf]" in fc_span
    assert "shortest=1" not in fc_span
    assert fc_span.index("trim=start_frame=") < fc_span.index("crop=")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")
def test_build_span_single_frame_overlay_real_ffmpeg(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=3",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )
    frame_png = frame_overlay(Brand(name="Test"), tmp_path / "frame.png", aspect=aspects.get("9:16"), style="modern")
    out_ts = tmp_path / "chunk.ts"
    plan = _make_plan("modern", with_hook=False, src=str(src), dur=2.0)
    plan.segments[0].window = Window(start=0.0, end=2.0, score=1.0)
    plan.segments[0].clips[0] = Clip(id="c1", src_in=0.0, src_out=2.0, start=0.0, crop=Crop(mode="center"))
    cmd = render.build_command(
        plan, 640, 360, None, out_ts, gfx=render.Graphics(frame_png=frame_png),
        aspect=aspects.get("9:16"), span=(0.0, 2.0), with_audio=False,
        venc=["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28"], threads_cap=2,
    )
    subprocess.run(cmd, check=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "json", str(out_ts)],
        capture_output=True, text=True, check=True,
    )
    assert int(json.loads(probe.stdout)["streams"][0]["nb_read_packets"]) == 60


def test_render_chunks_code_files_single_env_fp_and_single_aac_encode(tmp_path, monkeypatch):
    names = {p.name for p in RC.CODE_FILES}
    assert {"brand_kit.py", "overlay.py"} <= names

    env_calls = 0
    orig_env = RC.env_fingerprint

    def spy_env():
        nonlocal env_calls
        env_calls += 1
        return orig_env()

    monkeypatch.setattr(RC, "env_fingerprint", spy_env)
    monkeypatch.setattr(RC, "video_encoder_args", lambda: ["-c:v", "libx264", "-preset", "veryfast"])
    monkeypatch.setattr(RC, "_packets", lambda p: RC.frame_at(10.0, 30) if "chunk" in p.name else None)

    media_cmds: list[list[str]] = []
    norm_calls = 0

    def fake_run(cmd, *, capture=True):
        media_cmds.append(list(cmd))
        if cmd[0] == "ffprobe":
            out = {"streams": [{"codec_type": "video", "codec_name": "h264", "profile": "High", "width": 1080,
                                "height": 1920, "pix_fmt": "yuv420p", "r_frame_rate": "30/1"}]}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")
        if "-frames:v" in cmd and "-f" in cmd and "mpegts" in cmd:
            n = int(cmd[cmd.index("-frames:v") + 1])
            Path(cmd[-1]).write_bytes(b"v" * 200)
            monkeypatch.setattr(RC, "_packets", lambda p, n=n: n)
        elif "-vn" in cmd and "pcm_s16le" in cmd:
            # Ghi > 100 bytes để kích hoạt nhánh normalize_wav + encode AAC 1 lần
            Path(cmd[-1]).write_bytes(b"RIFF" + b"\x00" * 200)
        else:
            Path(cmd[-1]).write_bytes(b"aac" * 50)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def fake_norm_wav(wav_in: Path, wav_out: Path, **kw):
        nonlocal norm_calls
        norm_calls += 1
        wav_out.write_bytes(wav_in.read_bytes())
        return (-14.0, -1.5, 2)

    monkeypatch.setattr(media, "run", fake_run)
    monkeypatch.setattr(audiomix, "normalize_wav", fake_norm_wav)

    plan = _make_plan("classic", with_hook=False, dur=20.0)
    store = Store(tmp_path / "store")
    RC.render_incremental(plan, 1920, 1080, tmp_path / "out.mp4", store=store,
                          source_fp="fp_env", gfx_dir=tmp_path / "gfx")
    assert env_calls == 1
    assert norm_calls == 1
    aac_cmds = [c for c in media_cmds if "-c:a" in c and "aac" in c]
    assert len(aac_cmds) == 1
    pcm_cmds = [c for c in media_cmds if "-c:a" in c and "pcm_s16le" in c]
    assert len(pcm_cmds) == 1


def test_shots_decode_reuse_small_and_engine_pipeline_cache(tmp_path, monkeypatch):
    # 1) shots.detect_shots & decode.scan_window truyền khung small (<=256px rộng) vào frame_hist
    vid = tmp_path / "hd.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for i in range(20):
        vw.write(np.full((360, 640, 3), (i * 10 % 255, 50, 100), np.uint8))
    vw.release()

    seen_shots_shapes: list[tuple[int, int]] = []
    orig_fh = shots.frame_hist

    def spy_fh_shots(frame):
        seen_shots_shapes.append(frame.shape[:2])
        return orig_fh(frame)

    monkeypatch.setattr(shots, "frame_hist", spy_fh_shots)
    shots.detect_shots(vid, 0.0, 2.0)
    assert seen_shots_shapes and all(w < 640 for _, w in seen_shots_shapes)

    seen_dec_shapes: list[tuple[int, int]] = []

    def spy_fh_dec(frame):
        seen_dec_shapes.append(frame.shape[:2])
        return orig_fh(frame)

    monkeypatch.setattr(decode, "frame_hist", spy_fh_dec)
    decode.scan_window(vid, 0.0, 2.0)
    assert seen_dec_shapes and all(w < 640 for _, w in seen_dec_shapes)

    # 2) engine.plan_clips_cached bỏ offset khỏi cache key & cộng +offset sau khi đọc cache
    store = Store(tmp_path / "store")
    ctx = Ctx(store=store, source_fp="fp_vid", work=tmp_path)
    plan_calls = 0

    def fake_plan_clips(video, window, box=None, offset=0.0, prefix="c", single_pass=False,
                        multi_layout="stack", aspect_ratio="9:16"):
        nonlocal plan_calls
        plan_calls += 1
        return [Clip(id=f"{prefix}1", src_in=window.start, src_out=window.end, start=offset,
                     crop=Crop(mode="center"))], [{"shot": [window.start, window.end]}]

    monkeypatch.setattr(pipeline, "plan_clips", fake_plan_clips)
    win = Window(start=5.0, end=15.0, score=1.0)
    c1, _, hit1 = engine.plan_clips_cached(ctx, vid, win, None, offset=0.0, prefix="s1c")
    c2, _, hit2 = engine.plan_clips_cached(ctx, vid, win, None, offset=25.0, prefix="s1c")
    assert plan_calls == 1
    assert hit1 is False and hit2 is True
    assert c1[0].start == 0.0
    assert c2[0].start == 25.0

    # 3) pipeline.plan_clips tính crop_frac theo aspect_ratio & _replan_cached giữ multi_layout
    seen_fracs: list[float] = []
    seen_multis: list[str] = []
    monkeypatch.undo()
    monkeypatch.setattr(pipeline, "detect_shots", lambda v, s, e: [(s, e)])

    class FakeSampler:
        def __init__(self, v):
            self.w, self.h = 1920, 1080

        def sample_all(self, a, b, box):
            return [(0.5, [])]

        def close(self):
            pass

    def fake_plan_crop(samples, aspect, crop_frac, multi_layout="stack"):
        seen_fracs.append(crop_frac)
        seen_multis.append(multi_layout)
        return Crop(mode="multi" if multi_layout == "stack" else "split", cx=0.25, cx2=0.75)

    monkeypatch.setattr(pipeline, "FaceSampler", FakeSampler)
    monkeypatch.setattr(pipeline, "plan_crop", fake_plan_crop)
    pipeline.plan_clips(vid, win, None, aspect_ratio="4:5")
    pipeline.plan_clips(vid, win, None, aspect_ratio="1:1")
    assert seen_fracs[0] == pytest.approx(1080 * (1080 / 1350) / 1920)
    assert seen_fracs[1] == pytest.approx(1080 / 1920)

    pipeline._replan_cached(store, "fp_ml", vid, win, None, "s1c", multi_layout="split", aspect_ratio="9:16")
    assert seen_multis[-1] == "split"


def test_packaging_v04_sync(tmp_path):
    assert autoclip_vn.__version__ == "0.4.0"
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.4.0"

    lock_txt = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "autoclip-vn"\nversion = "0.4.0"' in lock_txt

    iss_txt = (ROOT / "scripts" / "installer" / "autoclip.iss").read_text(encoding="utf-8")
    assert '#define AppVersion "0.4.0"' in iss_txt

    # build_portable dry-run macos-arm64 ghi 0.4.0 vào Info.plist
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_portable.py"),
         "--target", "macos-arm64", "--out-dir", str(tmp_path), "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    assert "Portable bundle OK" in proc.stdout
    plist = (tmp_path / "AutoClip-VN-macos-arm64" / "AutoClip-VN.app" / "Contents" / "Info.plist").read_text("utf-8")
    assert "<string>0.4.0</string>" in plist

    wf = (ROOT / ".github" / "workflows" / "release-portable.yml").read_text(encoding="utf-8")
    assert '/DAppVersion="$VER"' in wf
    for needle in (
        "BeVietnamPro-Bold.ttf",
        "BeVietnamPro-ExtraBold.ttf",
        "DejaVuSerif.ttf",
        "DejaVuSerif-Bold.ttf",
        "/api/doctor",
        "/api/brand-kits",
        "/api/usage/ai",
        "/api/concepts",
        "autoclip_vn.mcp_server",
    ):
        assert needle in wf

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "v0.4.0" in readme
    assert "work/.store" in readme
    assert "Crop tĩnh theo từng shot" not in readme

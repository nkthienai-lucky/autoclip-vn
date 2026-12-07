"""Kiểm thử 8 preset caption viral, tích hợp BrandKit, chống ASS injection và overlay style != 'classic'."""

from __future__ import annotations

import hashlib
import re

import pysubs2
import pytest
from PIL import Image

from autoclip_vn import aspects, settings, subtitles
from autoclip_vn.brand_kit import BrandKit, brand_kit_fp, hex_to_ass_bgr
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
from autoclip_vn.overlay import frame_overlay, hook_card

_TAG = re.compile(r"\{[^}]*\}")


def _make_plan(
    style: str = "classic",
    *,
    with_words: bool = True,
    downbeats: list[float] | None = None,
    lines: list[LyricLine] | None = None,
    title: str = "Hãy trao cho anh",
    subtitle: str = "Sơn Tùng M-TP - ĐIỆP KHÚC",
    brand_kit_fp_val: str = "",
) -> EditPlan:
    s1 = Segment(
        id="s1",
        window=Window(start=0.0, end=8.0, score=1.0),
        title=title,
        subtitle=subtitle,
        start=0.0,
        clips=[Clip(id="c1", src_in=0.0, src_out=8.0, start=0.0, crop=Crop(mode="center"))],
    )
    default_lines = [
        LyricLine(text="Một mai em lỡ vấp ngã trên đời", start=1.5, end=4.5),
        LyricLine(text="Nhìn về anh người chẳng khiến em lẻ loi", start=4.6, end=7.6),
    ]
    words = (
        [
            Word(w="Một", start=1.5, end=1.8),
            Word(w="mai", start=1.8, end=2.1),
            Word(w="em", start=2.1, end=2.4),
            Word(w="lỡ", start=2.4, end=2.8),
            Word(w="vấp", start=2.8, end=3.2),
            Word(w="ngã", start=3.2, end=3.6),
            Word(w="trên", start=3.6, end=4.0),
            Word(w="đời", start=4.0, end=4.4),
            Word(w="Nhìn", start=4.6, end=5.0),
            Word(w="về", start=5.0, end=5.3),
            Word(w="anh", start=5.3, end=5.7),
            Word(w="người", start=5.7, end=6.1),
            Word(w="chẳng", start=6.1, end=6.5),
            Word(w="khiến", start=6.5, end=6.9),
            Word(w="em", start=6.9, end=7.2),
            Word(w="lẻ", start=7.2, end=7.4),
            Word(w="loi", start=7.4, end=7.6),
        ]
        if with_words
        else []
    )
    return EditPlan(
        source_path="/tmp/src.mp4",
        style=style,
        brand_kit_fp=brand_kit_fp_val,
        segments=[s1],
        hook_card=HookCard(dark="Nghe lại vẫn cuốn:", highlight="đoạn này", end=1.2),
        brand=Brand(name="Kênh Viral", collection=7),
        lines=lines if lines is not None else default_lines,
        words=words,
        downbeats=downbeats if downbeats is not None else [2.5, 5.0, 7.0],
    )


def _img_hash(path) -> str:
    with Image.open(path) as im:
        return hashlib.sha256(f"{im.mode}{im.size}".encode() + im.tobytes()).hexdigest()


def test_all_8_presets_exist_and_generate_valid_ass(tmp_path):
    assert len(CAPTION_STYLES) == 8
    for style in CAPTION_STYLES:
        for with_words in (True, False):
            plan = _make_plan(style=style, with_words=with_words)
            out = tmp_path / f"{style}_{with_words}.ass"
            subtitles.write_ass(plan, out)
            subs = pysubs2.load(str(out), encoding="utf-8")
            lyric_evs = [e for e in subs.events if e.style == "Lyric"]
            assert lyric_evs, f"style={style} with_words={with_words} không có sự kiện Lyric"
            # Không bao giờ dùng DejaVu Sans cho preset tiếng Việt (không có trong assets/fonts/)
            raw = out.read_text(encoding="utf-8")
            assert "DejaVu Sans" not in raw, f"style={style} phát sinh DejaVu Sans"


def test_preset_specific_visual_rules():
    # 1. hormozi: cụm 1-3 từ, IN HOA, cỡ lớn +20%, vàng #FACC15, pop \fscx112\fscy112, outline=4.5, shadow=0
    hormozi = subtitles.build_ass(_make_plan("hormozi"))
    h_style = hormozi.styles["Lyric"]
    assert h_style.fontsize == round(39 * 1.20)
    assert h_style.outline == pytest.approx(4.5)
    assert h_style.shadow == pytest.approx(0.0)
    h_evs = [e for e in hormozi.events if e.style == "Lyric"]
    assert all(r"\fscx112\fscy112" in e.text for e in h_evs)
    assert any(hex_to_ass_bgr("#FACC15") in e.text for e in h_evs)
    for e in h_evs:
        plain = _TAG.sub("", e.text)
        assert plain == plain.upper()
        assert 1 <= len(plain.split()) <= 3

    # 2. box_highlight: Bold, BorderStyle=3, hộp nền màu theo từ đang phát
    box = subtitles.build_ass(_make_plan("box_highlight"))
    b_style = box.styles["Lyric"]
    assert b_style.bold is True and b_style.borderstyle == 3
    b_evs = [e for e in box.events if e.style == "Lyric"]
    assert any(r"\3c" + hex_to_ass_bgr("#F59E0B") in e.text for e in b_evs)

    # 3. podcast_clean: tối đa 2 dòng, BorderStyle=4 + BackColour=&H99..., không Flash downbeat
    pod = subtitles.build_ass(_make_plan("podcast_clean"))
    p_style = pod.styles["Lyric"]
    assert p_style.borderstyle == 4
    assert p_style.backcolor.a == 0x99
    assert not [e for e in pod.events if e.style == "Flash"]
    for e in pod.events:
        if e.style == "Lyric":
            assert e.text.count(r"\N") <= 1

    # 4. mrbeast_pop: IN HOA, viền dày, pop \t(0,90,\fscx114\fscy114)\t(90,180,\fscx100\fscy100), nhấn màu từ khóa
    beast = subtitles.build_ass(_make_plan("mrbeast_pop"))
    m_style = beast.styles["Lyric"]
    assert m_style.bold is True and m_style.outline >= 5.0
    m_evs = [e for e in beast.events if e.style == "Lyric"]
    assert all(r"\t(0,90,\fscx114\fscy114)\t(90,180,\fscx100\fscy100)" in e.text for e in m_evs)
    assert any(hex_to_ass_bgr("#FACC15") in e.text for e in m_evs)

    # 5. minimal_cinema: nhỏ hơn ~15%, sát mép dưới, \fad(150,150), không Flash
    cinema = subtitles.build_ass(_make_plan("minimal_cinema"))
    c_style = cinema.styles["Lyric"]
    assert c_style.fontsize == round(39 * 0.85)
    assert c_style.fontname == "DejaVu Serif"
    assert not [e for e in cinema.events if e.style == "Flash"]
    c_evs = [e for e in cinema.events if e.style == "Lyric"]
    assert all(r"\fad(150,150)" in e.text for e in c_evs)
    y_match = re.search(r"\\pos\(\d+,(\d+)\)", c_evs[0].text)
    assert y_match and int(y_match.group(1)) >= int(1920 * 0.88)

    # 6. karaoke_neon: \kf, \blur2, Flash theo downbeat
    neon = subtitles.build_ass(_make_plan("karaoke_neon", with_words=False))
    n_evs = [e for e in neon.events if e.style == "Lyric"]
    assert all(r"\kf" in e.text and r"\blur2" in e.text for e in n_evs)
    assert [e for e in neon.events if e.style == "Flash"]


def test_brand_kit_hex_to_ass_font_scale_and_y_offset():
    assert hex_to_ass_bgr("#FACC15") == "&H0015CCFA&"
    assert hex_to_ass_bgr("#080C16", alpha=0x99) == "&H99160C08&"

    kit = BrandKit(
        id="custom-viral",
        name="Custom Pink",
        caption_style="hormozi",
        primary_color="#F0F4F8",
        accent_color="#EC4899",
        outline_color="#111827",
        font_family="DejaVu Sans",  # Tiếng Việt phải map sang Be Vietnam Pro
        font_scale=1.25,
        y_offset_pct=-10,
    )
    base = subtitles.build_ass(_make_plan("hormozi"))
    styled = subtitles.build_ass(_make_plan("hormozi"), brand_kit=kit)

    assert styled.styles["Lyric"].fontname == "Be Vietnam Pro"
    assert styled.styles["Lyric"].fontsize > base.styles["Lyric"].fontsize
    assert styled.styles["Lyric"].fontsize == round(39 * 1.20 * 1.25)
    assert styled.styles["Lyric"].primarycolor == pysubs2.Color(0xF0, 0xF4, 0xF8, 0)
    assert styled.styles["Lyric"].outlinecolor == pysubs2.Color(0x11, 0x18, 0x27, 0)

    ev_base = next(e for e in base.events if e.style == "Lyric")
    ev_styled = next(e for e in styled.events if e.style == "Lyric")
    assert hex_to_ass_bgr("#EC4899") in ev_styled.text
    y_base = int(re.search(r"\\pos\(\d+,(\d+)\)", ev_base.text).group(1))
    y_styled = int(re.search(r"\\pos\(\d+,(\d+)\)", ev_styled.text).group(1))
    assert y_styled < y_base
    assert abs((y_base - y_styled) - round(1920 * 0.10)) <= 1

    # Modern style cũng nhận BrandKit khi truyền vào, nhưng mặc định không truyền thì giữ nguyên
    mod_default = subtitles.build_ass(_make_plan("modern"))
    mod_kit = subtitles.build_ass(_make_plan("modern"), brand_kit=kit)
    assert mod_default.styles["Lyric"].primarycolor == subtitles.GOLD
    assert mod_kit.styles["Lyric"].primarycolor == pysubs2.Color(0xEC, 0x48, 0x99, 0)
    assert mod_kit.styles["Lyric"].fontname == "Be Vietnam Pro"


def test_brand_kit_resolves_from_settings_fp(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    kit = BrandKit(
        id="saved-kit",
        name="Saved Kit",
        caption_style="karaoke_neon",
        primary_color="#FAFAFA",
        accent_color="#10B981",
        outline_color="#064E3B",
        font_family="Be Vietnam Pro",
        font_scale=0.9,
        y_offset_pct=5,
    )
    settings.save({"brand_kits": [kit.model_dump()], "active_brand_kit": "saved-kit"})
    plan = _make_plan("karaoke_neon", brand_kit_fp_val=brand_kit_fp(kit))
    subs = subtitles.build_ass(plan)
    assert subs.styles["Lyric"].primarycolor == pysubs2.Color(0x10, 0xB9, 0x81, 0)
    assert subs.styles["Lyric"].secondarycolor == pysubs2.Color(0xFA, 0xFA, 0xFA, 0)


@pytest.mark.parametrize("style", CAPTION_STYLES)
def test_ass_injection_neutralised_all_presets(style, tmp_path):
    evil = r"{\an9}{\pos(0,0)}\N\N\N\N\h" + "\r\nDialogue: 0,0:00:00.00,0:00:09.00,Default,,0,0,0,,PWNED"
    plan = _make_plan(
        style=style,
        with_words=False,
        title=evil,
        subtitle=evil,
        lines=[LyricLine(text=evil, start=1.5, end=5.0)],
    )
    out = subtitles.write_ass(plan, tmp_path / f"evil_{style}.ass")
    subs = pysubs2.load(str(out), encoding="utf-8")
    for ev in subs.events:
        assert "PWNED" not in ev.text or ev.style in ("Title", "Lyric")
        own = _TAG.sub("", ev.text)
        assert "{" not in own and "}" not in own
        assert not re.search(r"\\[^N\u200b]", own)
        assert r"{\an9}" not in ev.text and r"{\pos(0,0)}" not in ev.text
    assert all(ev.style in ("Title", "Lyric", "Flash") for ev in subs.events)


@pytest.mark.parametrize("ratio", aspects.RATIOS)
def test_presets_across_all_aspects_and_span(ratio):
    a = aspects.get(ratio)
    for style in ("hormozi", "box_highlight", "podcast_clean", "mrbeast_pop", "minimal_cinema", "karaoke_neon"):
        plan = aspects.plan_for(_make_plan(style=style), ratio)
        subs = subtitles.build_ass(plan, a, span=(1.0, 5.0))
        assert (subs.info["PlayResX"], subs.info["PlayResY"]) == (str(a.w), str(a.h))
        assert all(0 <= ev.start < ev.end <= 4100 for ev in subs.events)


def test_overlay_uses_modern_for_all_non_classic_styles(tmp_path):
    brand = Brand(name="Kênh Viral", tagline="SHORTS • REELS", collection=3)
    card = HookCard(dark="Vế đầu:", highlight="vế sau", end=3.0)
    a = aspects.get("9:16")

    classic_frame = _img_hash(frame_overlay(brand, tmp_path / "f_classic.png", a, style="classic"))
    modern_frame = _img_hash(frame_overlay(brand, tmp_path / "f_modern.png", a, style="modern"))
    assert classic_frame != modern_frame

    classic_card_p, classic_h = hook_card(card, brand, tmp_path / "c_classic.png", aspect=a, style="classic")
    modern_card_p, modern_h = hook_card(card, brand, tmp_path / "c_modern.png", aspect=a, style="modern")
    classic_card = _img_hash(classic_card_p)
    modern_card = _img_hash(modern_card_p)
    assert classic_card != modern_card or classic_h != modern_h

    for style in CAPTION_STYLES:
        if style == "classic":
            continue
        fh = _img_hash(frame_overlay(brand, tmp_path / f"f_{style}.png", a, style=style))
        cp, ch = hook_card(card, brand, tmp_path / f"c_{style}.png", aspect=a, style=style)
        assert fh == modern_frame
        assert (_img_hash(cp), ch) == (modern_card, modern_h)

"""Render thật trên video tổng hợp (không cần mạng)."""

import shutil
import subprocess

import pytest

from autoclip_vn import qa
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
from autoclip_vn.overlay import frame_overlay, hook_card, stack_mask
from autoclip_vn.render import Graphics, render
from autoclip_vn.subtitles import write_ass

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    p = tmp_path_factory.mktemp("src") / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=20",
         "-f", "lavfi", "-i", "sine=f=440:d=20:sample_rate=48000", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(p)],
        check=True,
    )
    return p


@pytest.mark.parametrize("layout", ["fill", "stack"])
def test_render_two_segments(src, tmp_path, layout):
    s1 = Segment(id="s1", window=Window(start=2.0, end=6.0, score=1), title="Bài test", subtitle="Ca sĩ - INTRO",
                 start=0.0, clips=[Clip(id="a", src_in=2.0, src_out=4.0, start=0.0, crop=Crop(mode="face", cx=0.3, keys=[(0.0, 0.3), (1.0, 0.7)])),
                                   Clip(id="b", src_in=4.0, src_out=6.0, start=2.0, crop=Crop(mode="blur"))])
    s2 = Segment(id="s2", window=Window(start=12.0, end=15.0, score=1), title="Bài test", subtitle="OUTRO",
                 start=4.0, clips=[Clip(id="c", src_in=12.0, src_out=15.0, start=4.0, crop=Crop(mode="center"))])
    card = HookCard(dark="Nghe lại vẫn cuốn:", highlight="đoạn này vào là nổi da gà ẫ ỗ ự", end=2.5)
    brand = Brand(name="Kênh Test", collection=12)
    plan = EditPlan(source_path=str(src), layout=layout, segments=[s1, s2], hook_card=card, brand=brand,
                    lines=[LyricLine(text="Ngày ấy vẫn nhớ", start=2.6, end=5.0)])
    ass = write_ass(plan, tmp_path / "s.ass")
    cp, ch = hook_card(card, brand, tmp_path / "card.png")
    gfx = Graphics(frame_png=frame_overlay(brand, tmp_path / "frame.png"), card_png=cp, card_h=ch,
                   mask_png=stack_mask(tmp_path / "mask.png"))
    out = render(plan, 1280, 720, ass, tmp_path / "o.mp4", gfx)
    rep = qa.check(out, plan.duration)
    assert (rep["width"], rep["height"]) == (1080, 1920)
    assert abs(rep["duration"] - 7.0) < 0.3
    assert rep["has_audio"]

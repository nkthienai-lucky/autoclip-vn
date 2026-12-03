"""Dựng đầu ra 9:16 dùng cho test golden. Snapshot trong tests/data/golden_9x16_* được ghi bằng mã TRƯỚC D3 Task 2:

    uv run python -m tests.golden_9x16    (chỉ chạy lại khi cố ý đổi bố cục 9:16)
"""

import hashlib
import json
import unicodedata
from pathlib import Path

from PIL import Image

from autoclip_vn import render, subtitles, threads
from autoclip_vn.config import FONTS_DIR
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
from autoclip_vn.overlay import frame_overlay, hook_card, stack_mask

DATA = Path(__file__).parent / "data"
BRAND = Brand(name="Kênh Test", tagline="ÂM NHẠC • SHOWBIZ • CONCERT", collection=12)
CARD = HookCard(dark="Nghe lại vẫn cuốn:", highlight="đoạn này vào là nổi da gà", end=3.0)


def plan(layout: str) -> EditPlan:
    s1 = Segment(id="s1", window=Window(start=10.0, end=16.0, score=1.0), title="Hãy trao cho anh",
                 subtitle="Sơn Tùng M-TP - ĐIỆP KHÚC", start=0.0,
                 clips=[Clip(id="a", src_in=10.0, src_out=12.5, start=0.0,
                             crop=Crop(mode="face", cx=0.4, keys=[(0.0, 0.4), (1.0, 0.7)])),
                        Clip(id="b", src_in=12.5, src_out=16.0, start=2.5, crop=Crop(mode="blur"))])
    s2 = Segment(id="s2", window=Window(start=40.0, end=44.0, score=1.0), title="Hãy trao cho anh", subtitle="OUTRO",
                 start=6.0, clips=[Clip(id="c", src_in=40.0, src_out=44.0, start=6.0, crop=Crop(mode="center"))])
    return EditPlan(source_path="/golden/src.mp4", layout=layout, segments=[s1, s2], hook_card=CARD, brand=BRAND,
                    lines=[LyricLine(text=unicodedata.normalize("NFD", "Ngày ấy vẫn nhớ {mãi}"), start=1.0, end=4.0),
                           LyricLine(text="Một mai em lỡ vấp ngã trên đời", start=4.0, end=7.0)])


def ass_bytes(layout: str, tmp: Path) -> bytes:
    return subtitles.write_ass(plan(layout), tmp / f"{layout}.ass").read_bytes()


def command(layout: str) -> list[str]:
    g = render.Graphics(frame_png=Path("/golden/f.png"), card_png=Path("/golden/c.png"), card_h=400,
                        mask_png=Path("/golden/m.png"))
    old = threads.effective
    threads.effective = lambda: 3
    try:
        cmd = render.build_command(plan(layout), 1920, 1080, Path("/golden/s.ass"), Path("/golden/o.mp4"), g,
                                   encoder="libx264")
    finally:
        threads.effective = old
    return [a.replace(str(FONTS_DIR), "<FONTS>") for a in cmd]


def pixel_hash(path: Path) -> str:
    with Image.open(path) as im:
        return hashlib.sha256(f"{im.mode}{im.size}".encode() + im.tobytes()).hexdigest()


def graphics_hashes(tmp: Path) -> dict:
    card, card_h = hook_card(CARD, BRAND, tmp / "card.png")
    return {"card": pixel_hash(card), "card_h": card_h, "mask": pixel_hash(stack_mask(tmp / "mask.png"))}


if __name__ == "__main__":
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    for lay in ("fill", "stack"):
        (DATA / f"golden_9x16_{lay}.ass").write_bytes(ass_bytes(lay, tmp))
    (DATA / "golden_9x16_command.json").write_text(
        json.dumps({lay: command(lay) for lay in ("fill", "stack")}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (DATA / "golden_9x16_graphics.json").write_text(json.dumps(graphics_hashes(tmp), indent=1) + "\n")
    frame_overlay(BRAND, DATA / "golden_9x16_frame.png")

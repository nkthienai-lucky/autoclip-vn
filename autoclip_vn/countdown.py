"""Thẻ đếm ngược cho concept "Top cao trào": thẻ toàn khung "#3" trước mỗi đoạn và huy hiệu nhỏ trên đoạn."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .analysis.lyrics import nfc
from .config import FONTS_DIR

BG = (11, 11, 22)
TEXT = (245, 245, 250)
MUTED = (150, 155, 185)
HOT = (255, 178, 61)
PINK = (255, 61, 127)
COOL = (61, 214, 255)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), size)


def _center(d: ImageDraw.ImageDraw, w: int, y: int, s: str, font, fill) -> int:
    box = d.textbbox((0, 0), s, font=font)
    d.text(((w - (box[2] - box[0])) / 2 - box[0], y - box[1]), s, font=font, fill=fill)
    return box[3] - box[1]


def card(rank: int, total: int, note: str, w: int = 1080, h: int = 1920) -> Image.Image:
    """Thẻ số đếm ngược "#rank": #1 là đoạn cao nhất (nóng nhất); thẻ cuối (#1) dùng màu nóng."""
    if not 1 <= rank <= total:
        raise ValueError(f"rank phải trong 1..{total}")
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    heat = HOT if rank == 1 else PINK if rank == 2 else COOL
    k = h / 1920
    _center(d, w, int(560 * k), nfc(f"TOP {total} NỐT CAO"), _font("BeVietnamPro-Bold.ttf", int(54 * k)), MUTED)
    big = _font("BeVietnamPro-ExtraBold.ttf", int(420 * k))
    hh = _center(d, w, int(720 * k), f"#{rank}", big, heat)
    _center(d, w, int(720 * k) + hh + int(90 * k), nfc(note), _font("BeVietnamPro-ExtraBold.ttf", int(120 * k)), TEXT)
    bw = int(w * 0.22)
    y = int(1240 * k)
    d.rounded_rectangle(((w - bw) // 2, y, (w + bw) // 2, y + max(4, int(10 * k))), radius=5, fill=heat)
    return img


def badge(rank: int, total: int, note: str, w: int = 1080, h: int = 1920) -> Image.Image:
    """Lớp phủ trong suốt (w×h): thẻ nhỏ "#rank · nốt" ở góc trên trái, hiện suốt đoạn."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    k = h / 1920
    f = _font("BeVietnamPro-ExtraBold.ttf", int(64 * k))
    s = nfc(f"#{rank}  {note}")
    box = d.textbbox((0, 0), s, font=f)
    pad = int(26 * k)
    x0, y0 = int(48 * k), int(150 * k)
    d.rounded_rectangle((x0, y0, x0 + box[2] - box[0] + 2 * pad, y0 + box[3] - box[1] + 2 * pad), radius=int(26 * k),
                        fill=(11, 11, 22, 235))
    d.text((x0 + pad - box[0], y0 + pad - box[1]), s, font=f, fill=HOT if rank == 1 else TEXT)
    return img

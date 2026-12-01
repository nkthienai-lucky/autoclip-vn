"""Vẽ các lớp đồ hoạ tĩnh bằng Pillow (1080x1920):

- frame_overlay: khung thương hiệu (viền vàng mảnh, logo + tên kênh, "COLLECTION #n", hoạ tiết chấm/sao),
  tối dần ở mép trên/dưới.
- hook_card: thẻ giấy kem viền hoa văn, chữ IN HOA hai màu (vế đầu nâu đậm, vế sau vàng cam).
- stack_mask: mặt nạ alpha để video nửa trên mờ dần vào nền phía dưới.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .analysis.lyrics import nfc
from .config import FONTS_DIR
from .models import Brand, HookCard

W, H = 1080, 1920
GOLD = (214, 172, 98)
GOLD_TXT = (226, 184, 110)
INK = (52, 32, 18)
ACCENT = (196, 128, 40)
RED = (140, 26, 26)

SERIF_BOLD = FONTS_DIR / "DejaVuSerif-Bold.ttf"
SERIF = FONTS_DIR / "DejaVuSerif.ttf"
SANS_XBOLD = FONTS_DIR / "BeVietnamPro-ExtraBold.ttf"
SANS_BOLD = FONTS_DIR / "BeVietnamPro-Bold.ttf"


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def _star(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill) -> None:
    """Sao 4 cánh nhọn."""
    pts = []
    for i in range(8):
        ang = math.pi / 4 * i - math.pi / 2
        rr = r if i % 2 == 0 else r * 0.22
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill=fill)


def _icon(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, color, width: int = 2) -> None:
    """Icon nhà hát chung chung: mái tam giác, hàng cột, bậc thềm."""
    roof_h = int(h * 0.28)
    d.polygon([(x, y + roof_h), (x + w // 2, y), (x + w, y + roof_h)], outline=color, width=width)
    d.line([(x, y + roof_h + 4), (x + w, y + roof_h + 4)], fill=color, width=width)
    cols = 5
    for i in range(cols):
        cx = x + int(w * (0.1 + 0.8 * i / (cols - 1)))
        d.line([(cx, y + roof_h + 8), (cx, y + h - 10)], fill=color, width=width)
    d.line([(x - 3, y + h - 6), (x + w + 3, y + h - 6)], fill=color, width=width)
    d.line([(x - 7, y + h), (x + w + 7, y + h)], fill=color, width=width)


def _text_w(font: ImageFont.FreeTypeFont, s: str, spacing: float = 0.0) -> float:
    return font.getlength(s) + spacing * max(0, len(s) - 1)


def _draw_spaced(d: ImageDraw.ImageDraw, xy, s: str, font, fill, spacing: float) -> None:
    x, y = xy
    for ch in s:
        d.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + spacing


def _condensed_text(s: str, font: ImageFont.FreeTypeFont, fill, squeeze: float = 0.78) -> Image.Image:
    """Chữ serif "condensed" bằng cách nén ngang."""
    bbox = font.getbbox(s)
    tw, th = bbox[2] + 6, bbox[3] + 10
    img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((0, 0), s, font=font, fill=fill)
    return img.resize((max(1, int(tw * squeeze)), th), Image.LANCZOS)


def frame_overlay(brand: Brand, out: Path) -> Path:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # Tối dần ở mép trên và dưới để chữ vàng nổi.
    shade = Image.new("L", (1, H), 0)
    for y in range(H):
        if y < 300:
            a = int(150 * (1 - y / 300) ** 1.6)
        elif y > 1640:
            a = int(130 * ((y - 1640) / 280) ** 1.6)
        else:
            a = 0
        shade.putpixel((0, y), a)
    black = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    black.putalpha(shade.resize((W, H)))
    img = Image.alpha_composite(img, black)

    d = ImageDraw.Draw(img)
    g = (*GOLD, 210)
    g_soft = (*GOLD, 130)

    # Viền mảnh.
    d.line([(44, 47), (560, 47)], fill=g_soft, width=2)
    d.arc([(14, 47), (74, 107)], start=180, end=270, fill=g_soft, width=2)
    d.line([(14, 77), (14, 1862)], fill=(*GOLD, 90), width=2)
    d.line([(1055, 64), (1055, 1828)], fill=g_soft, width=2)
    d.arc([(1025, 34), (1085, 94)], start=270, end=360, fill=g_soft, width=2)
    d.line([(60, 1896), (1020, 1896)], fill=(*GOLD, 90), width=2)

    # Hoạ tiết góc phải trên.
    for i in range(11):
        x = 868 + i * 15
        d.line([(x, 61), (x + 7, 49)], fill=g, width=3)
    d.line([(640, 68), (1030, 68)], fill=g, width=2)
    d.ellipse([(633, 63), (643, 73)], fill=g)
    for i in range(10):
        x = 840 + i * 14
        d.ellipse([(x - 2.5, 101), (x + 2.5, 106)], fill=g)
    _star(d, 1013, 103, 17, g)

    # COLLECTION #n
    if brand.collection is not None:
        f_small = _font(SANS_BOLD, 16)
        label = "COLLECTION"
        lw = _text_w(f_small, label, 3.2)
        _draw_spaced(d, (940 - lw / 2, 129), label, f_small, (*GOLD_TXT, 235), 3.2)
        f_num = _font(SERIF, 38)
        num = f"# {brand.collection}"
        d.text((952 - f_num.getlength(num) / 2, 148), num, font=f_num, fill=(*GOLD_TXT, 250))

    # Logo + tên kênh.
    _icon(d, 66, 86, 84, 84, (*GOLD, 240), width=3)
    name = _condensed_text(nfc(brand.name.upper()), _font(SERIF, 50), (*GOLD_TXT, 250), squeeze=0.74)
    if name.width > 420:  # tên dài: thu cho vừa vùng logo
        name = name.resize((420, int(name.height * 420 / name.width)), Image.LANCZOS)
    img.alpha_composite(name, (168, 100))
    if brand.tagline:
        f_tag = _font(SANS_BOLD, 17)
        _draw_spaced(d, (170, 155), nfc(brand.tagline.upper()), f_tag, (*GOLD_TXT, 225), 1.4)

    # Hoạ tiết đáy.
    d.line([(340, 1837), (442, 1837)], fill=g, width=2)
    d.ellipse([(335, 1832), (345, 1842)], fill=g)
    d.line([(636, 1837), (738, 1837)], fill=g, width=2)
    d.ellipse([(733, 1832), (743, 1842)], fill=g)
    _star(d, 1053, 1840, 19, g)
    for y in (1652, 1668, 1684):
        d.ellipse([(1050, y - 3), (1056, y + 3)], fill=g_soft)

    img.save(out)
    return out


def _wrap(words: list[tuple[str, int]], font, max_w: float) -> list[list[tuple[str, int]]]:
    """words: (từ, màu_idx). Ngắt dòng theo độ rộng."""
    lines: list[list[tuple[str, int]]] = []
    cur: list[tuple[str, int]] = []
    for w in words:
        trial = " ".join(x for x, _ in cur + [w])
        if cur and font.getlength(trial) > max_w:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def _wrap_tracked(words, font, max_w: float, track: float):
    space = font.getlength(" ") + track
    lines, cur, cur_w = [], [], 0.0
    for w in words:
        ww = _text_w(font, w[0], track)
        if cur and cur_w + space + ww > max_w:
            lines.append(cur)
            cur, cur_w = [w], ww
        else:
            cur_w = ww if not cur else cur_w + space + ww
            cur.append(w)
    if cur:
        lines.append(cur)
    # Tránh dòng cuối chỉ còn 1 chữ: kéo bớt một chữ từ dòng trên xuống.
    if len(lines) >= 2 and len(lines[-1]) == 1 and len(lines[-2]) >= 3:
        lines[-1].insert(0, lines[-2].pop())
    return lines


def _flourish(d: ImageDraw.ImageDraw, cx: int, cy: int, color, flip: bool = False) -> None:
    """Hoạ tiết giữa cạnh trên/dưới của thẻ."""
    s = -1 if flip else 1
    d.ellipse([(cx - 30, cy - 14), (cx + 30, cy + 14)], fill=(244, 232, 206, 255), outline=color, width=2)
    d.ellipse([(cx - 9, cy - 9), (cx + 9, cy + 9)], outline=color, width=2)
    for side in (-1, 1):
        d.arc([(cx + side * 12 - 12, cy - 10 * s - 6), (cx + side * 12 + 12, cy - 10 * s + 18)],
              start=200 if s > 0 else 20, end=340 if s > 0 else 160, fill=color, width=2)
        d.line([(cx + side * 30, cy), (cx + side * 56, cy)], fill=color, width=2)


def hook_card(card: HookCard, brand: Brand, out: Path, width: int = 744) -> tuple[Path, int]:
    """Trả (đường dẫn PNG, chiều cao). Chiều cao tự co giãn theo số dòng chữ."""
    font = _font(SANS_XBOLD, 39)
    track = -1.6  # chữ khít như mẫu
    pad_x, line_h = 30, 48
    toks = [(t, 0) for t in nfc(card.dark.upper()).split()] + [(t, 1) for t in nfc(card.highlight.upper()).split()]
    lines = _wrap_tracked(toks, font, width - 2 * pad_x, track)
    top_text = 140
    height = top_text + line_h * len(lines) + 70

    img = Image.new("RGBA", (width, height + 40), (0, 0, 0, 0))
    oy = 20  # chừa chỗ cho hoạ tiết nhô lên

    # Nền giấy: gradient + nhiễu nhẹ.
    paper = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    pd = ImageDraw.Draw(paper)
    for y in range(height):
        t = y / height
        c = (int(246 - 10 * t), int(236 - 14 * t), int(214 - 22 * t), 255)
        pd.line([(0, y), (width, y)], fill=c)
    rnd = random.Random(7)
    for _ in range(width * height // 60):
        x, y = rnd.randrange(width), rnd.randrange(height)
        v = rnd.randint(-14, 8)
        r, g, b, a = paper.getpixel((x, y))
        paper.putpixel((x, y), (max(0, r + v), max(0, g + v), max(0, b + v), a))
    paper = paper.filter(ImageFilter.GaussianBlur(0.6))
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rounded_rectangle([(0, 0), (width - 1, height - 1)], radius=26, fill=255)
    img.paste(paper, (0, oy), mask)

    d = ImageDraw.Draw(img)
    border = (176, 122, 60, 255)
    d.rounded_rectangle([(2, oy + 2), (width - 3, oy + height - 3)], radius=26, outline=border, width=3)
    d.rounded_rectangle([(12, oy + 12), (width - 13, oy + height - 13)], radius=18, outline=(176, 122, 60, 190),
                        width=1)
    for cx, cy in ((24, oy + 24), (width - 24, oy + 24), (24, oy + height - 24), (width - 24, oy + height - 24)):
        d.ellipse([(cx - 4, cy - 4), (cx + 4, cy + 4)], outline=border, width=2)
    _flourish(d, width // 2, oy + 4, border)
    _flourish(d, width // 2, oy + height - 4, border, flip=True)

    # Header: icon + tên kênh | ●
    _icon(d, 70, oy + 64, 50, 46, (176, 122, 60, 255), width=2)
    f_head = _font(SERIF, 26)
    head = nfc(brand.name.upper())
    d.text((140, oy + 72), head, font=f_head, fill=INK)
    hx = 140 + f_head.getlength(head) + 10
    d.text((hx, oy + 70), "|", font=f_head, fill=INK)
    d.ellipse([(hx + 22, oy + 80), (hx + 40, oy + 98)], fill=RED)
    d.line([(136, oy + 112), (hx + 4, oy + 112)], fill=(120, 84, 50, 200), width=1)

    # Nội dung 2 màu, căn giữa.
    colors = (INK, ACCENT)
    y = oy + top_text
    space = font.getlength(" ") + track
    for line in lines:
        text_w = sum(_text_w(font, w, track) for w, _ in line) + space * (len(line) - 1)
        x = (width - text_w) / 2
        for w, ci in line:
            _draw_spaced(d, (x, y), w, font, colors[ci], track)
            x += _text_w(font, w, track) + space
        y += line_h

    img.save(out)
    return out, img.height


def stack_mask(out: Path, h: int = 1020, solid: int = 730) -> Path:
    m = Image.new("L", (W, h), 0)
    d = ImageDraw.Draw(m)
    for y in range(h):
        if y <= solid:
            v = 255
        else:
            t = (y - solid) / (h - solid)
            v = int(255 * (1 - t) ** 1.4)
        d.line([(0, y), (W, y)], fill=v)
    m.save(out)
    return out

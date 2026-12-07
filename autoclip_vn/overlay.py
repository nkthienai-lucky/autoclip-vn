"""Vẽ các lớp đồ hoạ tĩnh bằng Pillow (mặc định 1080x1920; tỉ lệ khác theo aspects.py):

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

from . import aspects
from .analysis.lyrics import nfc
from .config import FONTS_DIR
from .models import Brand, HookCard
from .subtitles import _clusters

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


def _clip_text(s: str, width, max_w: float) -> str:
    """Cắt đuôi (thêm "…") cho đến khi width(chuỗi) <= max_w."""
    if width(s) <= max_w:
        return s
    parts = _clusters(s)
    while parts and width("".join(parts).rstrip() + "…") > max_w:
        parts.pop()
    return "".join(parts).rstrip() + "…"


def _compact_frame(brand: Brand, out: Path, a: aspects.Aspect) -> Path:
    """Khung gọn cho khung thấp: chỉ dải tối mép trên, logo + kênh góc trái, COLLECTION góc phải."""
    band = 180  # < 20% chiều cao nhỏ nhất: không che nội dung
    shade = Image.new("L", (1, a.h), 0)
    for y in range(band):
        shade.putpixel((0, y), int(170 * (1 - y / band) ** 1.4))
    img = Image.new("RGBA", (a.w, a.h), (0, 0, 0, 255))
    img.putalpha(shade.resize((a.w, a.h), Image.NEAREST))
    d = ImageDraw.Draw(img)

    _icon(d, 36, 34, 52, 52, (*GOLD, 240), width=2)
    name_w = 360
    f_name = _font(SERIF, 34)
    squeeze = 0.74
    name = _clip_text(nfc(brand.name.upper()), lambda s: f_name.getlength(s) * squeeze, name_w - 6)
    if name:
        img.alpha_composite(_condensed_text(name, f_name, (*GOLD_TXT, 250), squeeze=squeeze), (108, 34))
    if brand.tagline:
        f_tag, spacing = _font(SANS_BOLD, 14), 1.1
        tag = _clip_text(nfc(brand.tagline.upper()), lambda s: _text_w(f_tag, s, spacing), name_w)
        _draw_spaced(d, (110, 76), tag, f_tag, (*GOLD_TXT, 225), spacing)

    if brand.collection is not None:
        right = a.w - 36
        f_small = _font(SANS_BOLD, 13)
        label = "COLLECTION"
        lw = _text_w(f_small, label, 2.6)
        _draw_spaced(d, (right - lw, 36), label, f_small, (*GOLD_TXT, 235), 2.6)
        f_num = _font(SERIF, 30)
        num = f"# {brand.collection}"
        d.text((right - f_num.getlength(num), 56), num, font=f_num, fill=(*GOLD_TXT, 250))

    img.save(out)
    return out


def _modern_frame(brand: Brand, out: Path, a: aspects.Aspect) -> Path:
    """Khung hiện đại tối giản: vignette nhẹ trên/dưới cho chữ nổi bật, bỏ hoàn toàn khung viền cổ điển."""
    w, h = a.w, a.h
    top_h, bot_h = round(h * 0.14), round(h * 0.24)
    shade = Image.new("L", (1, h), 0)
    for y in range(h):
        if y < top_h:
            val = int(125 * (1 - y / max(1, top_h)) ** 1.5)
        elif y >= h - bot_h:
            val = int(165 * ((y - (h - bot_h)) / max(1, bot_h)) ** 1.5)
        else:
            val = 0
        shade.putpixel((0, y), val)
    img = Image.new("RGBA", (w, h), (8, 9, 18, 255))
    img.putalpha(shade.resize((w, h), Image.NEAREST))

    bname = nfc(brand.name.strip().upper())
    if bname and bname != "TÊN KÊNH":
        d = ImageDraw.Draw(img, "RGBA")
        f = _font(SANS_XBOLD, 22 if w >= 900 else 18)
        while len(bname) > 4 and f.getlength(bname) > w * 0.45:
            bname = bname[:-1]
        tw = f.getlength(bname)
        x0, y0 = max(28, int(a.margin_x * 0.6)), 34
        d.rounded_rectangle([(x0, y0), (x0 + tw + 48, y0 + 42)], radius=21,
                            fill=(12, 14, 28, 185), outline=(255, 255, 255, 65), width=2)
        d.ellipse([(x0 + 14, y0 + 14), (x0 + 28, y0 + 28)], fill=(255, 61, 127, 255))
        d.text((x0 + 36, y0 + 7), bname, font=f, fill=(245, 247, 252, 245))
    img.save(out)
    return out


def frame_overlay(brand: Brand, out: Path, aspect: aspects.Aspect | None = None, *, style: str = "classic") -> Path:
    if style != "classic":
        return _modern_frame(brand, out, aspect or aspects.ASPECTS["9:16"])
    if aspect is not None and aspect.frame_style == "compact":
        return _compact_frame(brand, out, aspect)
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


def _split_long(word: str, font, max_w: float, track: float) -> list[str]:
    """Cắt cứng từ rộng hơn thẻ thành nhiều mảnh."""
    if _text_w(font, word, track) <= max_w:
        return [word]
    out, cur = [], ""
    for part in _clusters(word):
        if cur and _text_w(font, cur + part, track) > max_w:
            out.append(cur)
            cur = ""
        cur += part
    return out + [cur]


def _card_text(card: HookCard, width: int, pad_x: int, max_h: int):
    """(font, track, line_h, dòng): cỡ chuẩn 39; chữ quá dài thì thu nhỏ, cuối cùng mới cắt bớt dòng."""
    top_text, bottom, min_fs = 140, 70, 18
    words = [(t, 0) for t in nfc(card.dark.upper()).split()] + [(t, 1) for t in nfc(card.highlight.upper()).split()]
    for fs in range(39, min_fs - 1, -1):
        k = fs / 39
        font, track, line_h = _font(SANS_XBOLD, fs), -1.6 * k, round(48 * k)  # chữ khít như mẫu
        toks = [(p, c) for w, c in words for p in _split_long(w, font, width - 2 * pad_x, track)]
        lines = _wrap_tracked(toks, font, width - 2 * pad_x, track)
        if top_text + line_h * len(lines) + bottom + 40 <= max_h:
            return font, track, line_h, lines
    keep = max(1, (max_h - 40 - top_text - bottom) // line_h)
    lines = lines[:keep]
    last, color = lines[-1].pop()
    while lines[-1] and sum(_text_w(font, w, track) + font.getlength(" ") for w, _ in lines[-1]) \
            + _text_w(font, last + "…", track) > width - 2 * pad_x:
        last, color = lines[-1].pop()
    last = _clip_text(last + "…", lambda s: _text_w(font, s, track), width - 2 * pad_x)
    lines[-1].append((last, color))
    return font, track, line_h, lines


def _modern_hook_card(card: HookCard, out: Path, a: aspects.Aspect) -> tuple[Path, int]:
    """Thẻ hook kính mờ tối hiện đại đặt gọn vùng trên (tối đa 2-3 dòng), không che mặt ca sĩ."""
    w = min(a.w - 84, 940)
    pad_x, pad_y = 32, 22
    words = [(t, 0) for t in nfc(card.dark.upper()).split()] + [(t, 1) for t in nfc(card.highlight.upper()).split()]
    chosen = None
    for fs in range(34, 19, -1):
        font = _font(SANS_XBOLD, fs)
        line_h = round(fs * 1.28)
        toks = [(p, c) for wd, c in words for p in _split_long(wd, font, w - 2 * pad_x, 0.0)]
        lines = _wrap_tracked(toks, font, w - 2 * pad_x, 0.0)
        if len(lines) <= 3:
            chosen = (font, line_h, lines)
            break
    if chosen is None:
        font = _font(SANS_XBOLD, 20)
        line_h = 26
        toks = [(p, c) for wd, c in words for p in _split_long(wd, font, w - 2 * pad_x, 0.0)]
        lines = _wrap_tracked(toks, font, w - 2 * pad_x, 0.0)[:3]
    else:
        font, line_h, lines = chosen

    h = pad_y * 2 + line_h * len(lines)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([(2, 2), (w - 3, h - 3)], radius=24,
                        fill=(12, 14, 28, 220), outline=(255, 178, 61, 195), width=2)
    cols = ((245, 247, 252, 255), (255, 194, 76, 255))
    y = pad_y
    sp = font.getlength(" ")
    for line in lines:
        tw = sum(font.getlength(txt) for txt, _ in line) + sp * max(0, len(line) - 1)
        x = (w - tw) / 2
        for txt, ci in line:
            d.text((x, y), txt, font=font, fill=cols[ci])
            x += font.getlength(txt) + sp
        y += line_h
    img.save(out)
    return out, h


def hook_card(card: HookCard, brand: Brand, out: Path, width: int = 744, *,
              aspect: aspects.Aspect | None = None, style: str = "classic") -> tuple[Path, int]:
    """Trả (đường dẫn PNG, chiều cao). Chiều cao tự co giãn theo số dòng chữ, không vượt khung của tỉ lệ.

    Có `aspect` thì bề rộng lấy theo `aspect.card_w`; vị trí đặt thẻ do `render.build_command` quyết định.
    """
    a = aspect or aspects.ASPECTS["9:16"]
    if style != "classic":
        return _modern_hook_card(card, out, a)
    if aspect is not None:
        width = aspect.card_w
    header = 150 if a.frame_style == "compact" else 0  # chừa logo kênh
    max_h = 2 * min(a.card_y - header, a.h - a.card_y)
    pad_x, top_text = 30, 140
    font, track, line_h, lines = _card_text(card, width, pad_x, max_h)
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


def stack_mask(out: Path, h: int = 1020, solid: int = 730, *, aspect: aspects.Aspect | None = None) -> Path:
    """Có `aspect`: kích thước lấy theo nó, vùng đặc giữ đúng tỉ lệ như bản 9:16 (bỏ qua h/solid)."""
    w = W
    if aspect is not None:
        w, h = aspect.w, aspect.video_h
        solid = round(730 * h / 1020)
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for y in range(h):
        if y <= solid:
            v = 255
        else:
            t = (y - solid) / (h - solid)
            v = int(255 * (1 - t) ** 1.4)
        d.line([(0, y), (w, y)], fill=v)
    m.save(out)
    return out

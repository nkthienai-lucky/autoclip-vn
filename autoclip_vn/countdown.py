"""Thẻ đếm ngược ngắn và badge góc trên cho Top 3 đỉnh cao giọng hát."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis.lyrics import nfc
from .config import FONTS_DIR

BG = (11, 11, 22)
TEXT = (245, 247, 252)
MUTED = (170, 176, 200)
HOT = (255, 178, 61)
PINK = (255, 61, 127)
COOL = (61, 214, 255)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), size)


def _accent(rank: int) -> tuple[int, int, int]:
    return HOT if rank == 1 else (PINK if rank == 2 else COOL)


def _spotlight(w: int, h: int, accent: tuple[int, int, int]) -> Image.Image:
    """Nền tối có ánh hào quang tâm điểm giúp thẻ đếm ngược có chiều sâu sân khấu."""
    yy, xx = np.mgrid[0:h:4, 0:w:4].astype(np.float32)
    dx = (xx * 4.0 - w * 0.5) / max(w * 0.45, 1.0)
    dy = (yy * 4.0 - h * 0.44) / max(h * 0.30, 1.0)
    glow = np.exp(-(dx * dx + dy * dy) * 1.45)
    base = np.zeros((yy.shape[0], yy.shape[1], 3), dtype=np.float32)
    for c in range(3):
        base[:, :, c] = BG[c] + glow * accent[c] * 0.24
    vy = 1.0 - 0.35 * np.abs(yy * 4.0 / max(h, 1) - 0.5) * 2.0
    base *= np.clip(vy[:, :, None], 0.65, 1.0)
    small = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    return small.resize((w, h), Image.Resampling.BILINEAR)


def card(rank: int, total: int, note: str, w: int = 1080, h: int = 1920) -> Image.Image:
    """Thẻ số đếm ngược "#rank": #1 là đoạn cao nhất (nóng nhất) với hiệu ứng spotlight."""
    if not 1 <= rank <= total:
        raise ValueError(f"rank phải trong 1..{total}")
    acc = _accent(rank)
    img = _spotlight(w, h, acc).convert("RGBA")
    dr = ImageDraw.Draw(img, "RGBA")
    s = min(w / 1080, h / 1920)
    cx, cy = w // 2, int(h * 0.46)

    for mul, alpha, width in ((1.0, 44, 4), (0.76, 90, 3)):
        r = int(235 * s * mul)
        dr.ellipse([(cx - r, cy - int(65 * s) - r), (cx + r, cy - int(65 * s) + r)],
                   outline=(*acc, alpha), width=max(2, int(width * s)))

    kicker = nfc("ĐỈNH CAO SỐ 1" if rank == 1 else f"TOP {total} NỐT CAO")
    f_kicker = _font("BeVietnamPro-Bold.ttf", max(18, int(32 * s)))
    kw = f_kicker.getlength(kicker)
    pad_x = int(28 * s)
    ky = cy - int(295 * s)
    dr.rounded_rectangle([(cx - kw / 2 - pad_x, ky), (cx + kw / 2 + pad_x, ky + int(56 * s))],
                         radius=int(28 * s), fill=(22, 24, 44, 210), outline=(*acc, 195), width=max(2, int(2 * s)))
    dr.text((cx - kw / 2, ky + int(10 * s)), kicker, font=f_kicker, fill=acc)

    f_rank = _font("BeVietnamPro-ExtraBold.ttf", max(72, int(220 * s)))
    f_note = _font("BeVietnamPro-Bold.ttf", max(28, int(62 * s)))
    txt = f"#{rank}"
    rw = f_rank.getlength(txt)
    ry = cy - int(190 * s)
    dr.text((cx - rw / 2 + int(4 * s), ry + int(6 * s)), txt, font=f_rank, fill=(0, 0, 0, 145))
    dr.text((cx - rw / 2, ry), txt, font=f_rank, fill=acc)

    bar_w = int(140 * s)
    by = cy + int(78 * s)
    dr.rounded_rectangle([(cx - bar_w // 2, by), (cx + bar_w // 2, by + max(4, int(6 * s)))],
                         radius=3, fill=(*acc, 225))

    label = nfc(note.strip() or f"Đỉnh #{rank}")
    nw = f_note.getlength(label)
    pill_w = max(nw + int(68 * s), int(270 * s))
    ny = cy + int(112 * s)
    dr.rounded_rectangle([(cx - pill_w / 2, ny), (cx + pill_w / 2, ny + int(98 * s))],
                         radius=int(24 * s), fill=(18, 20, 38, 228), outline=(255, 255, 255, 60),
                         width=max(2, int(2 * s)))
    dr.text((cx - nw / 2, ny + int(16 * s)), label, font=f_note, fill=TEXT)

    sub = nfc(f"Hạng {rank}/{total}")
    f_sub = _font("BeVietnamPro-Bold.ttf", max(16, int(28 * s)))
    dr.text((cx - f_sub.getlength(sub) / 2, ny + int(124 * s)), sub, font=f_sub, fill=MUTED)
    return img.convert("RGB")


def badge(rank: int, total: int, note: str, w: int = 1080, h: int = 1920) -> Image.Image:
    """Huy hiệu góc trên dạng kính mờ phủ trong suốt cho từng đoạn."""
    if not 1 <= rank <= total:
        raise ValueError(f"rank phải trong 1..{total}")
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img, "RGBA")
    s = min(w / 1080, h / 1920)
    acc = _accent(rank)

    top_h = int(185 * s)
    for y in range(0, top_h, 4):
        alpha = int(130 * (1.0 - y / max(top_h, 1)) ** 1.4)
        dr.rectangle([(0, y), (w, y + 4)], fill=(8, 9, 18, alpha))

    f_rank = _font("BeVietnamPro-ExtraBold.ttf", max(20, int(36 * s)))
    f_note = _font("BeVietnamPro-Bold.ttf", max(18, int(30 * s)))
    tag = f"TOP #{rank}/{total}"
    note_txt = nfc(note.strip())
    tw_rank = f_rank.getlength(tag)
    tw_note = f_note.getlength(note_txt) if note_txt else 0.0
    gap = int(20 * s) if note_txt else 0
    pad_x = int(28 * s)
    pw = int(tw_rank + gap + tw_note + pad_x * 2)
    ph = int(72 * s)
    x0 = int(42 * s)
    y0 = int(74 * s)
    dr.rounded_rectangle([(x0, y0), (x0 + pw, y0 + ph)], radius=ph // 2,
                         fill=(14, 16, 30, 224), outline=(*acc, 215), width=max(2, int(2.5 * s)))
    dot_r = max(5, int(7 * s))
    dot_x = x0 + int(20 * s)
    dot_y = y0 + ph // 2
    dr.ellipse([(dot_x - dot_r, dot_y - dot_r), (dot_x + dot_r, dot_y + dot_r)], fill=(*acc, 255))
    tx = dot_x + dot_r + int(12 * s)
    dr.text((tx, y0 + int(14 * s)), tag, font=f_rank, fill=acc)
    if note_txt:
        dr.text((tx + tw_rank + gap, y0 + int(17 * s)), note_txt, font=f_note, fill=TEXT)
    return img

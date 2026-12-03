"""Tạo file ASS theo phong cách kênh âm nhạc:

- Tiêu đề từng phần: tên bài IN HOA serif vàng + dòng nghệ sĩ serif trắng (lower-third).
- Lời bài hát: serif trắng nhỏ, cả câu một dòng, không karaoke.
"""

from __future__ import annotations

import re
from pathlib import Path

import pysubs2

from .analysis.lyrics import nfc
from .models import EditPlan, LyricLine, Word

GOLD = pysubs2.Color(232, 168, 76)
WHITE = pysubs2.Color(255, 255, 255)
SHADOW = pysubs2.Color(0, 0, 0, 90)

# Vị trí theo bố cục (y tính trên khung 1920).
LAYOUT_Y = {
    "fill": {"lyric": 835, "title": 1250},
    "stack": {"lyric": 905, "title": 1300},
}


# Mọi ký tự điều khiển (C0, DEL, C1) và dấu ngắt dòng Unicode: để lọt là chèn được dòng Dialogue mới vào ASS.
_CONTROL = re.compile(r"\r\n|[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _esc(s: str) -> str:
    return _CONTROL.sub(" ", nfc(s)).replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def sentence_groups(words: list[Word], max_words: int = 9, max_chars: int = 38,
                    max_gap: float = 1.2, min_words: int = 3) -> list[list[Word]]:
    """Gom từ thành câu hát: ngắt sau dấu câu, trước chữ hoa đầu câu, ở khoảng lặng hoặc khi quá dài.
    Mảnh quá ngắn (vd 'Đổi.' do phụ đề tự động ngắt giữa câu) được gộp vào câu trước."""
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            prev = cur[-1]
            gap = w.start - prev.end
            chars = sum(len(x.w) + 1 for x in cur) + len(w.w)
            ends = prev.w[-1:] in ".?!…"
            soft = prev.w[-1:] in ",;:" and len(cur) >= 4
            upper = w.w[:1].isupper() and len(cur) >= min_words
            if ends or soft or upper or gap > max_gap or len(cur) >= max_words or chars > max_chars:
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    merged: list[list[Word]] = []
    for g in groups:
        if merged and len(g) < min_words and g[0].start - merged[-1][-1].end < max_gap \
                and len(merged[-1]) + len(g) <= max_words + 2:
            merged[-1] = merged[-1] + g
        else:
            merged.append(g)
    return merged


def _display(text: str) -> str:
    text = text.strip().rstrip(".,;:")
    return text[:1].upper() + text[1:]


def words_to_lines(words: list[Word], hold: float = 0.9) -> list[LyricLine]:
    """Mỗi câu hát hiện đến khi câu sau bắt đầu (tối đa `hold` giây sau từ cuối)."""
    groups = sentence_groups(words)
    lines: list[LyricLine] = []
    for i, g in enumerate(groups):
        start = g[0].start
        end = g[-1].end + hold
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0].start)
        text = _display(" ".join(w.w for w in g))
        # Bỏ mảnh câu bị cắt ở đầu đoạn (chỉ lóe lên < 0.7s).
        if text and end - start >= 0.7:
            lines.append(LyricLine(text=text, start=round(start, 3), end=round(max(end, start + 0.4), 3)))
    return lines


def build_ass(plan: EditPlan) -> pysubs2.SSAFile:
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(plan.width)
    subs.info["PlayResY"] = str(plan.height)
    subs.info["WrapStyle"] = "0"
    subs.info["ScaledBorderAndShadow"] = "yes"

    subs.styles["Title"] = pysubs2.SSAStyle(
        fontname="DejaVu Serif", fontsize=58, bold=True, primarycolor=GOLD, outlinecolor=SHADOW,
        backcolor=SHADOW, outline=0.6, shadow=2.5, alignment=pysubs2.Alignment.TOP_CENTER,
        marginl=70, marginr=70, spacing=0.5,
    )
    subs.styles["Lyric"] = pysubs2.SSAStyle(
        fontname="DejaVu Serif", fontsize=39, bold=False, primarycolor=WHITE, outlinecolor=SHADOW,
        backcolor=pysubs2.Color(0, 0, 0, 60), outline=0.8, shadow=2, alignment=pysubs2.Alignment.MIDDLE_CENTER,
        marginl=80, marginr=80,
    )
    ys = LAYOUT_Y[plan.layout]
    hook_end = plan.hook_card.end if plan.hook_card else 0.0

    for seg in plan.segments:
        start = max(seg.start, hook_end)
        if seg.end - start < 0.5:
            continue
        title = _esc(seg.title.upper())
        text = rf"{{\an8\pos(540,{ys['title']})\fad(250,0)}}{title}"
        if seg.subtitle:
            text += rf"\N{{\c&HFFFFFF&\fs52}}{_esc(seg.subtitle)}"
        subs.append(pysubs2.SSAEvent(start=int(start * 1000), end=int(seg.end * 1000), style="Title", text=text))

    for ln in plan.lines:
        s = max(ln.start, hook_end)
        if ln.end - s < 0.3:
            continue
        subs.append(pysubs2.SSAEvent(start=int(s * 1000), end=int(ln.end * 1000), style="Lyric",
                                     text=rf"{{\pos(540,{ys['lyric']})\fad(120,120)}}{_esc(ln.text)}"))
    return subs


def write_ass(plan: EditPlan, path: Path) -> Path:
    build_ass(plan).save(str(path), encoding="utf-8")
    return path

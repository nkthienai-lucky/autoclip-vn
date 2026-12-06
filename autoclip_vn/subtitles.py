"""Tạo file ASS theo phong cách kênh âm nhạc:

- Tiêu đề từng phần: tên bài IN HOA serif vàng + dòng nghệ sĩ serif trắng (lower-third).
- Lời bài hát: serif trắng nhỏ, cả câu một dòng, không karaoke.
"""

from __future__ import annotations

import functools
import math
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pysubs2
from PIL import ImageFont

from . import aspects
from .analysis.lyrics import nfc
from .config import FONTS_DIR
from .models import EditPlan, LyricLine, Word

GOLD = pysubs2.Color(232, 168, 76)
WHITE = pysubs2.Color(255, 255, 255)
SHADOW = pysubs2.Color(0, 0, 0, 90)

# Vị trí 9:16 theo bố cục (y tính trên khung 1920); số liệu gốc ở aspects.py.
_PORTRAIT = aspects.ASPECTS["9:16"]
LAYOUT_Y = {k: {"lyric": _PORTRAIT.lyric_y[k], "title": _PORTRAIT.title_y[k]} for k in _PORTRAIT.layouts}

_TITLE_FONT = FONTS_DIR / "DejaVuSerif-Bold.ttf"
_LYRIC_FONT = FONTS_DIR / "DejaVuSerif.ttf"
_TITLE_SPACING = 0.5

_LANG_FONT: dict[str, tuple[str, bool]] = {
    "ja": ("Noto Sans CJK JP", False),
    "ko": ("Noto Sans CJK KR", False),
    "zh": ("Noto Sans CJK SC", False),
    "ar": ("Noto Naskh Arabic", True),
    "he": ("Noto Sans Hebrew", True),
    "th": ("Noto Sans Thai", False),
}


@dataclass(frozen=True)
class FontChoice:
    name: str
    available: bool
    rtl: bool


@functools.lru_cache(maxsize=1)
def _fc_families() -> frozenset[str]:
    if not shutil.which("fc-list"):
        return frozenset()
    try:
        proc = subprocess.run(
            ["fc-list", ":", "family"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
        if proc.returncode != 0:
            return frozenset()
        fams: set[str] = set()
        for line in proc.stdout.splitlines():
            for item in line.split(","):
                name = item.strip()
                if name:
                    fams.add(name)
        return frozenset(fams)
    except Exception:  # noqa: BLE001
        return frozenset()


def font_for(lang: str | None) -> FontChoice:
    """Chọn font phù hợp cho mã ngôn ngữ; thiếu font hệ thống thì trả `available=False` + fallback DejaVu Sans."""
    code = (lang or "").strip().lower()
    if code not in _LANG_FONT:
        return FontChoice(name="DejaVu Serif", available=True, rtl=False)
    want, rtl = _LANG_FONT[code]
    fams = _fc_families()
    if want in fams or any(want.lower() in f.lower() for f in fams):
        return FontChoice(name=want, available=True, rtl=rtl)
    return FontChoice(name="DejaVu Sans", available=False, rtl=rtl)


# Mọi ký tự điều khiển (C0, DEL, C1) và dấu ngắt dòng Unicode: để lọt là chèn được dòng Dialogue mới vào ASS.
_CONTROL = re.compile(r"\r\n|[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _esc(s: str) -> str:
    # Chèn khoảng trắng rộng 0 sau "\" để libass không đọc thành lệnh (\N, \n, \h) — ASS không có cách thoát "\".
    return _CONTROL.sub(" ", nfc(s)).replace("\\", "\\\u200b").replace("{", "(").replace("}", ")")


@functools.lru_cache(maxsize=128)
def _font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def _clusters(word: str) -> list[str]:
    """Tách ký tự nhưng giữ dấu tổ hợp (và khoảng trắng rộng 0 sau "\") dính với ký tự đứng trước."""
    out: list[str] = []
    for ch in word:
        if out and (unicodedata.category(ch).startswith("M") or ch in "\u200b\u200d"):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _length(font: ImageFont.FreeTypeFont, s: str, spacing: float = 0.0) -> float:
    """Bề rộng như libass vẽ: không kerning (ASS mặc định tắt) + giãn chữ mỗi ký tự."""
    kw = {"features": ["-kern"]} if font.layout_engine == ImageFont.Layout.RAQM else {}
    return font.getlength(s, **kw) + spacing * len(s)


def _wrap(words: list[str], font: ImageFont.FreeTypeFont, max_w: float, spacing: float = 0.0) -> list[str]:
    """Ngắt dòng tham lam theo từ; từ dài hơn cả dòng bị cắt cứng theo ký tự."""
    lines: list[str] = []
    cur = ""
    for word in words:
        trial = f"{cur} {word}" if cur else word
        if _length(font, trial, spacing) <= max_w:
            cur = trial
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if _length(font, word, spacing) <= max_w:
            cur = word
            continue
        for part in _clusters(word):
            if cur and _length(font, cur + part, spacing) > max_w:
                lines.append(cur)
                cur = ""
            cur += part
    if cur:
        lines.append(cur)
    return lines


def _balance(words: list[str], font: ImageFont.FreeTypeFont, max_w: float, spacing: float, n: int) -> list[str]:
    """Cân các dòng: bề rộng hẹp nhất mà vẫn gói được trong n dòng (không để từ mồ côi). Mọi từ phải vừa max_w."""
    lo, hi = max(_length(font, w, spacing) for w in words), float(max_w)
    while hi - lo > 1:
        mid = (lo + hi) / 2
        if len(_wrap(words, font, mid, spacing)) <= n:
            hi = mid
        else:
            lo = mid
    return _wrap(words, font, hi, spacing)


def fit_text(text: str, font_path: Path, max_w: int, base_fs: int, *, max_lines: int = 3,
             min_fs: int = 26, spacing: float = 0.0) -> tuple[int, str]:
    """(cỡ chữ, chuỗi đã ngắt dòng bằng \\N) vừa `max_w` x `max_lines` (đo bằng Pillow).

    Thu cỡ chữ trước (đến `min_fs`) để cả câu vừa mà không cắt từ nào, các dòng được cân đều; không được thì
    cắt cứng từ quá dài, và nếu vẫn thừa dòng thì bỏ phần cuối, thêm "…". Chữ đã vừa một dòng được giữ nguyên.
    `spacing`: giãn thêm mỗi ký tự, cùng đơn vị với `max_w`.
    Chữ người dùng phải qua `_esc` trước, để \\N trong kết quả chỉ là ngắt dòng do hàm này chèn.
    """
    text = _CONTROL.sub(" ", nfc(text))
    words = text.split()
    if not words:
        return base_fs, ""
    if _length(_font(font_path, base_fs), text, spacing) <= max_w:
        return base_fs, text
    min_fs = min(min_fs, base_fs)
    for fs in range(base_fs, min_fs - 1, -1):
        font = _font(font_path, fs)
        if all(_length(font, w, spacing) <= max_w for w in words):
            lines = _wrap(words, font, max_w, spacing)
            if len(lines) <= max_lines:
                return fs, r"\N".join(_balance(words, font, max_w, spacing, len(lines)))
    font = _font(font_path, min_fs)
    lines = _wrap(words, font, max_w, spacing)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = _clusters(lines[-1])
        while last and _length(font, "".join(last).rstrip() + "…", spacing) > max_w:
            last.pop()
        lines[-1] = "".join(last).rstrip() + "…"
    return min_fs, r"\N".join(lines)


def _native_lines(text: str, font: ImageFont.FreeTypeFont, max_w: float, spacing: float) -> int | None:
    """Số dòng libass tự ngắt (chỉ ngắt ở dấu cách thường); None nếu có từ rộng hơn cả dòng."""
    words = [w for w in text.split(" ") if w]
    if any(_length(font, w, spacing) > max_w for w in words):
        return None
    return max(1, len(_wrap(words, font, max_w, spacing)))  # mọi từ đều vừa nên không cắt cứng


def _place(text: str, font_path: Path, width: int, base_fs: int, max_lines: int, *, spacing: float = 0.0,
           native: bool = False) -> tuple[int, str, int]:
    """(cỡ, chữ, số dòng) cho vùng rộng `width` px khung hình.

    libass coi cỡ chữ là cao cả dòng nên chữ nhỏ hơn Pillow: đổi px sang đơn vị Pillow theo (ascent+descent).
    `native` (9:16): libass tự ngắt vừa số dòng cho phép thì giữ nguyên chữ — chỉ can thiệp khi thật sự tràn.
    """
    ascent, descent = _font(font_path, 1000).getmetrics()
    scale = (ascent + descent) / 1000
    max_w, gap = int(width * scale), spacing * scale
    if native:
        n = _native_lines(text, _font(font_path, base_fs), max_w, gap)
        if n is not None and n <= max_lines:
            return base_fs, text, n
    fs, out = fit_text(text, font_path, max_w, base_fs, max_lines=max_lines, spacing=gap)
    return fs, out, out.count(r"\N") + 1


def _fit_lines(space: float, fs: int) -> int:
    return max(1, min(3, int(space // fs)))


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


_FAD = re.compile(r"\\fad\((\d+),(\d+)\)")


def _frame_ms(k: float, fps: int) -> int:
    """Mốc (ms, bội 10 vì ASS lưu centi-giây) nằm GIỮA khung k-1 và k: libass làm tròn kiểu nào cũng ra cùng khung."""
    return int(round((k - 0.5) / fps * 100)) * 10


def _alpha_at(x: float, fi: float, fo: float, dur: float) -> int:
    """Độ trong suốt (0 = rõ) của \\fad(fi,fo) tại x ms tính từ đầu sự kiện dài dur ms."""
    if fi > 0 and x < fi:
        return round(255 * (1 - max(0.0, x) / fi))
    if fo > 0 and x > dur - fo:
        return round(255 * min(1.0, (x - (dur - fo)) / fo))
    return 0


def _cut_fade(text: str, off: float, dur: float) -> str:
    """Sự kiện bị cắt đầu `off` ms (hoặc cắt đuôi): thay \\fad bằng \\fade với mốc tính lại theo đầu mới, để
    độ mờ ở mỗi khung giống hệt sự kiện gốc (không nháy ở mối nối). Mốc luôn ≥ 0."""
    def repl(m: re.Match) -> str:
        fi, fo = float(m.group(1)), float(m.group(2))
        a0 = _alpha_at(off, fi, fo, dur)
        t2 = max(0.0, fi - off) if off < fi else 0.0
        if fo == 0:
            if off == 0:
                return m.group(0)
            if off >= fi:
                return ""
            return rf"\fade({a0},0,0,0,0,{round(t2)},{round(t2)})"
        t3, t4 = dur - fo - off, dur - off
        if t3 < 0:  # đã vào đoạn mờ dần
            return rf"\fade({a0},{a0},255,0,0,0,{max(0, round(t4))})"
        return rf"\fade({a0},0,255,0,{round(t2)},{round(t3)},{round(t4)})"
    return _FAD.sub(repl, text)


def _cut_span(subs: pysubs2.SSAFile, span: tuple[float, float], fps: int) -> None:
    """Giữ sự kiện giao [t0, t1), dời về gốc t0. Mốc đặt giữa hai khung nên mỗi khung của khối hiện đúng các sự kiện
    như khung tương ứng của bản dựng một lượt."""
    k0, k1 = math.floor(span[0] * fps + 0.5 + 1e-6), math.floor(span[1] * fps + 0.5 + 1e-6)
    kept = []
    for ev in subs.events:
        first = math.ceil(ev.start / 1000 * fps - 1e-6)  # khung đầu có thời điểm >= start
        last = math.ceil(ev.end / 1000 * fps - 1e-6)  # khung đầu có thời điểm >= end (không hiện)
        a, b = max(first, k0), min(last, k1)
        if b <= a:
            continue
        if a > first or b < last:  # mốc mờ tính theo sự kiện đã đặt giữa khung [first, last) như bản một khối
            ev.text = _cut_fade(ev.text, (a - first) * 1000 / fps, (last - first) * 1000 / fps)
        ev.start = max(0, _frame_ms(a - k0, fps))
        ev.end = _frame_ms(b - k0, fps)
        kept.append(ev)
    subs.events = kept


def build_ass(plan: EditPlan, aspect: aspects.Aspect | str | None = None,
              span: tuple[float, float] | None = None, lang: str | None = None,
              warnings: list[str] | None = None) -> pysubs2.SSAFile:
    """ASS cho cả video; có `span=(t0, t1)` thì chỉ các sự kiện giao khoảng đó, thời gian dời về gốc t0
    (dùng cho từng khối khi render lũy tiến). `lang`: dùng track dịch `plan.tracks[lang]` nếu có."""
    if isinstance(aspect, str):
        lang = aspect
        aspect = None
    subs = _build_ass(plan, aspect, lang=lang, warnings=warnings)
    if span is not None:
        _cut_span(subs, span, plan.fps)
    return subs


def _karaoke_wrapped(words: list[Word], base: float, font: ImageFont.FreeTypeFont, max_w: int) -> str:
    """Tạo chuỗi ASS \\kf theo từng từ và tự ngắt dòng khi dài quá max_w."""
    lines_idx: list[list[int]] = []
    cur_idx: list[int] = []
    cur_txt = ""
    for i, w in enumerate(words):
        trial = f"{cur_txt} {w.w}".strip()
        if cur_idx and _length(font, trial) > max_w:
            lines_idx.append(cur_idx)
            cur_idx, cur_txt = [i], w.w
        else:
            cur_idx.append(i)
            cur_txt = trial
    if cur_idx:
        lines_idx.append(cur_idx)
    if len(lines_idx) > 2:
        lines_idx = [lines_idx[0], [i for row in lines_idx[1:] for i in row]]
    cur = 0
    out_lines: list[str] = []
    for row in lines_idx:
        parts: list[str] = []
        for j, wi in enumerate(row):
            w = words[wi]
            s = max(cur, round((w.start - base) * 100))
            e = max(s + 1, round((w.end - base) * 100))
            if s > cur:
                parts.append(rf"{{\k{s - cur}}}")
            parts.append(rf"{{\kf{e - s}}}{_esc(w.w)}" + (" " if j + 1 < len(row) else ""))
            cur = e
        out_lines.append("".join(parts))
    return r"\N".join(out_lines)


def _build_modern_ass(plan: EditPlan, a: aspects.Aspect, lyric_list: list[LyricLine], fc: FontChoice,
                      use_lang: str) -> pysubs2.SSAFile:
    """ASS phong cách hiện đại: tiêu đề tự ẩn sau 3.6s + lời sans-serif nổi từng từ (karaoke sweep) + chớp phách."""
    sans_xbold = FONTS_DIR / "BeVietnamPro-ExtraBold.ttf"
    font_name = fc.name if (use_lang and fc.name != "DejaVu Serif") else "Be Vietnam Pro ExtraBold"
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": str(plan.width), "PlayResY": str(plan.height),
                      "WrapStyle": "0", "ScaledBorderAndShadow": "yes"})
    dark = pysubs2.Color(10, 11, 20, 70)
    k_scale = min(plan.width / 1080, plan.height / 1920)
    t_fs = max(28, round(46 * max(0.72, k_scale)))
    l_fs = max(32, round(a.lyric_fs * 1.15))

    subs.styles["Title"] = pysubs2.SSAStyle(
        fontname=font_name, fontsize=t_fs, bold=True, primarycolor=WHITE, outlinecolor=dark, backcolor=dark,
        outline=3.5, shadow=2, alignment=pysubs2.Alignment.BOTTOM_CENTER, marginl=64, marginr=64,
    )
    subs.styles["Lyric"] = pysubs2.SSAStyle(
        fontname=font_name, fontsize=l_fs, bold=True, primarycolor=GOLD, secondarycolor=WHITE,
        outlinecolor=dark, backcolor=dark, outline=4.2, shadow=2, alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=68, marginr=68,
    )
    subs.styles["Flash"] = pysubs2.SSAStyle(
        fontname=font_name, fontsize=20, primarycolor=WHITE, outline=0, shadow=0,
        alignment=pysubs2.Alignment.TOP_LEFT,
    )

    hook_end = plan.hook_card.end if plan.hook_card else 0.0
    title_y = round(plan.height * 0.90)
    lyric_y = round(plan.height * (0.83 if plan.height > plan.width else 0.91))
    lyric_w = plan.width - 136
    title_w = plan.width - 140
    native = a.ratio == "9:16"
    ly_font = _font(sans_xbold, l_fs)

    # Tiêu đề bài hát hiện tinh tế 3.6 giây đầu mỗi đoạn rồi tự ẩn nhường khung hình cho ca sĩ.
    for seg in plan.segments:
        start = max(seg.start, hook_end * 0.25 if len(plan.segments) == 1 and seg.start == 0 else seg.start)
        end = min(seg.end, start + 3.6)
        if end - start < 0.8:
            continue
        fs, title, _ = _place(_esc(seg.title.upper()), sans_xbold, title_w, t_fs, 2, native=native)
        sz = "" if fs == t_fs else rf"\fs{fs}"
        txt = rf"{{\an2\pos({plan.width // 2},{title_y})\fad(220,450){sz}}}{title}"
        if seg.subtitle:
            sub_fs = max(20, round(t_fs * 0.62))
            _, sub, _ = _place(_esc(seg.subtitle), sans_xbold, title_w, sub_fs, 1, native=native)
            txt += rf"\N{{\c&H4CA8E8&\fs{sub_fs}}}{sub}"
        subs.append(pysubs2.SSAEvent(start=int(start * 1000), end=int(end * 1000), style="Title", text=txt))

    # Lời bài hát pop từng từ (nếu khớp từ có timestamp và không phải bản dịch khác ngôn ngữ).
    for ln in lyric_list:
        s = ln.start
        if ln.end - s < 0.3:
            continue
        w_slice = ([w for w in plan.words if s - 0.04 <= w.start < ln.end - 0.04]
                   if (not use_lang and plan.words) else [])
        anim = r"\fad(80,80)\fscx93\fscy93\t(0,120,\fscx103\fscy103)\t(120,230,\fscx100\fscy100)"
        if len(w_slice) >= 2:
            body = _karaoke_wrapped(w_slice, s, ly_font, lyric_w)
            subs.append(pysubs2.SSAEvent(
                start=int(s * 1000), end=int(ln.end * 1000), style="Lyric",
                text=rf"{{\an2\pos({plan.width // 2},{lyric_y}){anim}}}{body}",
            ))
        else:
            fs, line, _ = _place(_esc(ln.text), sans_xbold, lyric_w, l_fs, 2, native=native)
            sz = "" if fs == l_fs else rf"\fs{fs}"
            subs.append(pysubs2.SSAEvent(
                start=int(s * 1000), end=int(ln.end * 1000), style="Lyric",
                text=rf"{{\an2\pos({plan.width // 2},{lyric_y}){anim}{sz}\c&HFFFFFF&}}{line}",
            ))

    # Nháy ánh sáng siêu nhẹ theo downbeat (chỉ từ giây thứ 2 trở đi, cách nhau >= 2.2s).
    last_db = -9.0
    for db_t in plan.downbeats:
        if db_t < max(2.0, hook_end) or db_t > plan.duration - 0.8 or db_t - last_db < 2.2:
            continue
        last_db = db_t
        pulse = (rf"{{\an7\pos(0,0)\p1\bord0\shad0\1c&HFFFFFF&\alpha&HE0&\t(0,220,\alpha&HFF&)}}"
                 f"m 0 0 l {plan.width} 0 {plan.width} {plan.height} 0 {plan.height}")
        subs.append(pysubs2.SSAEvent(start=int(db_t * 1000), end=int((db_t + 0.24) * 1000), style="Flash", text=pulse))
    return subs


def _build_ass(plan: EditPlan, aspect: aspects.Aspect | None = None, *, lang: str | None = None,
               warnings: list[str] | None = None) -> pysubs2.SSAFile:
    a = aspect or aspects.for_size(plan.width, plan.height)
    use_lang = (lang or "").strip().lower()
    fc = font_for(use_lang or None)
    if use_lang and not fc.available and warnings is not None:
        warnings.append(f"Thiếu font hệ thống cho '{use_lang}', dùng tạm {fc.name}")
    if use_lang and use_lang in plan.tracks:
        lyric_list = plan.tracks[use_lang]
    else:
        if use_lang and warnings is not None:
            warnings.append(f"Không có track phụ đề '{use_lang}', dùng ngôn ngữ gốc")
        lyric_list = plan.lines
    if plan.style == "modern":
        return _build_modern_ass(plan, a, lyric_list, fc, use_lang)
    layout = aspects.resolve_layout(a, plan.layout)
    title_y, lyric_y = a.title_y[layout], a.lyric_y[layout]
    lyric_margin = a.margin_x + 10
    cx = plan.width // 2
    lyric_below = lyric_y > title_y
    if lyric_below:  # lời dưới tiêu đề: neo mép trên để dòng thêm mọc xuống, không đè tiêu đề
        top = lyric_y - a.lyric_fs // 2
        lyric_pos = rf"\an8\pos({cx},{top})"
        lyric_lines = _fit_lines(plan.height - aspects.BOTTOM_MARGIN - top, a.lyric_fs)
        title_space = top - title_y
    else:
        lyric_pos = rf"\pos({cx},{lyric_y})"
        lyric_lines = 3
        title_space = plan.height - 40 - title_y
    title_pos = rf"\an7\pos({a.margin_x},{title_y})" if a.title_align == "left" else rf"\an8\pos({cx},{title_y})"
    native = a.ratio == "9:16"
    title_w = plan.width - 2 * a.margin_x
    lyric_w = plan.width - 2 * lyric_margin

    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(plan.width)
    subs.info["PlayResY"] = str(plan.height)
    subs.info["WrapStyle"] = "0"
    subs.info["ScaledBorderAndShadow"] = "yes"

    subs.styles["Title"] = pysubs2.SSAStyle(
        fontname="DejaVu Serif", fontsize=a.title_fs, bold=True, primarycolor=GOLD, outlinecolor=SHADOW,
        backcolor=SHADOW, outline=0.6, shadow=2.5,
        alignment=pysubs2.Alignment.TOP_LEFT if a.title_align == "left" else pysubs2.Alignment.TOP_CENTER,
        marginl=a.margin_x, marginr=a.margin_x, spacing=_TITLE_SPACING,
    )
    subs.styles["Lyric"] = pysubs2.SSAStyle(
        fontname=fc.name, fontsize=a.lyric_fs, bold=False, primarycolor=WHITE, outlinecolor=SHADOW,
        backcolor=pysubs2.Color(0, 0, 0, 60), outline=0.8, shadow=2, alignment=pysubs2.Alignment.MIDDLE_CENTER,
        marginl=lyric_margin, marginr=lyric_margin,
    )
    hook_end = plan.hook_card.end if plan.hook_card else 0.0

    for seg in plan.segments:
        start = max(seg.start, hook_end)
        if seg.end - start < 0.5:
            continue
        fs, title, n = _place(_esc(seg.title.upper()), _TITLE_FONT, title_w, a.title_fs,
                              _fit_lines(title_space - (a.sub_fs if seg.subtitle else 0), a.title_fs),
                              spacing=_TITLE_SPACING, native=native)
        size = "" if fs == a.title_fs else rf"\fs{fs}"
        text = rf"{{{title_pos}\fad(250,0){size}}}{title}"
        if seg.subtitle:
            sub_fs, subtitle, _ = _place(_esc(seg.subtitle), _TITLE_FONT, title_w, a.sub_fs,
                                         _fit_lines(title_space - n * fs, a.sub_fs),
                                         spacing=_TITLE_SPACING, native=native)
            text += rf"\N{{\c&HFFFFFF&\fs{sub_fs}}}{subtitle}"
        subs.append(pysubs2.SSAEvent(start=int(start * 1000), end=int(seg.end * 1000), style="Title", text=text))

    rtl_tag = r"\an5" if fc.rtl and not lyric_below else ""
    for ln in lyric_list:
        s = max(ln.start, hook_end)
        if ln.end - s < 0.3:
            continue
        fs, line, _ = _place(_esc(ln.text), _LYRIC_FONT, lyric_w, a.lyric_fs, lyric_lines, native=native)
        size = "" if fs == a.lyric_fs else rf"\fs{fs}"
        subs.append(pysubs2.SSAEvent(start=int(s * 1000), end=int(ln.end * 1000), style="Lyric",
                                     text=rf"{{{lyric_pos}{rtl_tag}\fad(120,120){size}}}{line}"))
    return subs


def write_ass(plan: EditPlan, path: Path, aspect: aspects.Aspect | None = None,
              *, lang: str | None = None, warnings: list[str] | None = None) -> Path:
    build_ass(plan, aspect, lang=lang, warnings=warnings).save(str(path), encoding="utf-8")
    return path


def _srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(lines: list[LyricLine], path: Path) -> Path:
    """Xuất file phụ đề .srt chuẩn (UTF-8, mốc HH:MM:SS,mmm)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"{i}\n{_srt_ts(ln.start)} --> {_srt_ts(ln.end)}\n{nfc(ln.text).strip()}"
        for i, ln in enumerate(lines, 1)
        if ln.text.strip()
    ]
    path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return path

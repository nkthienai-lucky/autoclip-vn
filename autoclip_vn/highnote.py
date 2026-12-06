"""Concept "ĐO NỐT CAO": video (nửa trên, crop bám ca sĩ) + panel đồ thị cao độ trực tiếp (nửa dưới).

Các hàm thuần (chọn đoạn, hook, lớp phủ, phụ đề) nằm ở đây; đồ thị bước nằm ở concepts/notcao.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pysubs2
from PIL import Image, ImageDraw
from rich.console import Console

from . import aspects
from .concepts._audio_opts import AudioFields, TransFields
from .analysis.lyrics import nfc
from .analysis.notes import NoteEvent
from .config import FONTS_DIR, default_dir, llm_config
from .llm import _extract_json, parse_title
from .models import Window
from .pitch_panel import PH, PINK, PW
from .render import _in_threads
from .subtitles import _esc, _place

console = Console()
TOP_H = 1920 - PH  # 1100
_PORTRAIT = aspects.ASPECTS["9:16"]
_HOOK_FONT = FONTS_DIR / "BeVietnamPro-ExtraBold.ttf"
_LINE_FONT = FONTS_DIR / "BeVietnamPro-Bold.ttf"


@dataclass
class HNOptions(TransFields, AudioFields):
    duration: float = 32.0
    pre_roll: float = 22.0
    brand: str = "TÊN KÊNH"
    work_dir: Path = field(default_factory=lambda: default_dir("AUTOCLIP_WORK", "work"))
    out_dir: Path = field(default_factory=lambda: default_dir("AUTOCLIP_OUT", "out"))


def _input_args(clips, video, panel, ov, win_start: float, D: float) -> list[str]:
    """Các input của lệnh ghép; `-threads` theo từng input chỉ khi đã cấu hình."""
    t = _in_threads()
    out: list[str] = []
    for c in clips:
        out += ["-ss", f"{c.src_in:.3f}", "-t", f"{c.duration + 0.2:.3f}", *t, "-i", str(video)]
    out += [*t, "-i", str(panel), "-loop", "1", "-framerate", "30", "-t", f"{D:.3f}", *t, "-i", str(ov),
            "-ss", f"{win_start:.3f}", "-t", f"{D + 0.2:.3f}", *t, "-i", str(video)]
    return out


def pick_window(peak: NoteEvent, total: float, duration: float, pre_roll: float,
                line_starts: list[float], events: list[NoteEvent] | None = None) -> Window:
    """Đoạn dẫn tới nốt cao nhất: bắt đầu ~pre_roll giây trước (căn đầu câu hát), kết thúc >= 4s sau khi nhả nốt."""
    start = max(0.0, peak.start - pre_roll)
    cands = [s for s in line_starts if start - 4 <= s <= start + 3 and s < peak.start - 6]
    if cands:
        start = max(0.0, min(cands, key=lambda s: abs(s - start)) - 0.25)
    end = min(total, max(peak.end + 4.0, start + duration))
    if events:
        last_voc = max((e.end for e in events if e.start <= peak.end + 10.0), default=peak.end)
        if last_voc < start + duration - 4.0:
            end = min(total, max(peak.end + 4.0, last_voc + 1.5))
            start = max(0.0, end - duration)
            if peak.start < start + 6.0:
                start = max(0.0, peak.start - 6.0)
                end = min(total, max(peak.end + 4.0, start + duration))
    return Window(start=round(start, 3), end=round(end, 3), score=1.0, features={"peak": peak.midi})


def _copy(title: str, uploader: str, facts: dict) -> dict:
    song, artist = parse_title(title, uploader)
    fb = {
        "song": song, "artist": artist,
        "hook": f"{artist or song} lên nốt {facts['peak']} ở câu này",
        "callout": f"LÊN NỐT {facts['peak']}!",
        "caption": f"{artist} giữ nốt {facts['peak']} {facts['peak_hold']}s, đỉnh thật sự",
        "hashtags": ["#notcao", "#vocal", "#vpop"], "source": "fallback",
    }
    cfg = llm_config()
    if not cfg.enabled:
        return fb
    prompt = f"""Kênh TikTok "Đo nốt cao": đo cao độ giọng hát thật bằng máy rồi khoe nốt cao nhất.
Tiêu đề video gốc: {title}
Số đo thật (KHÔNG được đổi số): nốt cao nhất {facts['peak']} giữ {facts['peak_hold']}s, tại câu hát
"{facts['peak_line']}", quãng giọng trong đoạn {facts['low']}–{facts['peak']} ({facts['octaves']} quãng tám).
Trả JSON: {{"song": "...", "artist": "...", "hook": "...", "callout": "...", "caption": "...", "hashtags": ["#..."]}}
- hook: câu hiện 4 giây đầu, <= 48 ký tự, gây tò mò, PHẢI chứa đúng tên nốt {facts['peak']}.
  Ví dụ: "Đức Phúc lên tới {facts['peak']} mà vẫn nhẹ tênh?", "Câu này chạm {facts['peak']}, nghe kỹ nhé"
- callout: chữ to bật lên đúng lúc chạm nốt, <= 18 ký tự, IN HOA, chứa {facts['peak']}.
- caption: 1 câu cho bài đăng <= 90 ký tự, nhắc số đo thật.
- hashtags: 4-5 hashtag không dấu (nghệ sĩ, bài, #notcao, #vocal).
Không bịa giải thưởng hay số liệu khác. Chỉ trả JSON."""
    try:
        r = httpx.post(f"{cfg.base_url}/chat/completions", timeout=90, headers={"Authorization": f"Bearer {cfg.api_key}"},
                       json={"model": cfg.model, "temperature": 0.8, "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        out = _extract_json(r.json()["choices"][0]["message"]["content"])
        if facts["peak"] not in out.get("hook", ""):
            out["hook"] = fb["hook"]
        if facts["peak"] not in out.get("callout", ""):
            out["callout"] = fb["callout"]
        return {**fb, **out, "source": "llm"}
    except Exception as e:  # noqa: BLE001
        fb["source"] = f"fallback ({type(e).__name__})"
        return fb


def top_overlay(brand: str, out: Path, aspect: aspects.Aspect | None = None) -> Path:
    """Lớp phủ phần video: dải tối trên cùng cho chữ hook, nhãn kênh, chuyển tối dần ở mép dưới vùng video."""
    from .overlay import _font, SANS_XBOLD

    asp = aspect or _PORTRAIT
    v, k = asp.notcao.video, asp.notcao.text_scale
    z = lambda x: int(round(x * k))  # noqa: E731
    top, bottom = round(420 * v.h / TOP_H), round(260 * v.h / TOP_H)
    img = Image.new("RGBA", (asp.w, asp.h), (0, 0, 0, 0))
    a = Image.new("L", (1, v.h), 0)
    for y in range(v.h):
        if y < top:
            val = int(175 * (1 - y / top) ** 1.5)
        elif y >= v.h - bottom:
            val = int(255 * ((y - (v.h - bottom)) / bottom) ** 1.45)
        else:
            val = 0
        a.putpixel((0, y), val)
    shade = Image.new("RGBA", (v.w, v.h), (11, 11, 22, 255))
    shade.putalpha(a.resize((v.w, v.h)))
    img.alpha_composite(shade, (v.x, v.y))
    bname = (brand or "").strip()
    if bname and bname.upper() != "TÊN KÊNH":
        d = ImageDraw.Draw(img)
        f = _font(SANS_XBOLD, z(26))
        name = nfc(bname.upper())
        while name and f.getlength(name) > v.w - z(146):
            name = name[:-1]
        w = f.getlength(name)
        x0, y0 = v.x + z(40), v.y + z(48)
        d.rounded_rectangle([(x0, y0), (x0 + w + z(66), y0 + z(50))], radius=z(25), fill=(11, 11, 22, 200),
                            outline=PINK + (255,), width=2)
        d.ellipse([(x0 + z(18), y0 + z(16)), (x0 + z(36), y0 + z(34))], fill=PINK + (255,))
        d.text((x0 + z(48), y0 + z(6)), name, font=f, fill=(245, 245, 250, 255))
    img.save(out)
    return out


def build_ass(hook: str, peak_name: str, callout: str, peak_t: float, lines, out: Path,
              aspect: aspects.Aspect | None = None) -> Path:
    """ASS của Đo nốt cao: hook, chớp sáng + callout ở nốt đỉnh, lời. Vị trí tính theo vùng video của tỉ lệ;
    chữ chỉ bị thu/ngắt khi thật sự tràn."""
    asp = aspect or _PORTRAIT
    v, k = asp.notcao.video, asp.notcao.text_scale
    z = lambda x: int(round(x * k))  # noqa: E731
    left, right, below = v.x, asp.w - v.x - v.w, asp.h - v.y - v.h
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": str(asp.w), "PlayResY": str(asp.h), "WrapStyle": "0",
                      "ScaledBorderAndShadow": "yes"})
    dark = pysubs2.Color(11, 11, 22, 60)
    subs.styles["Hook"] = pysubs2.SSAStyle(fontname="Be Vietnam Pro ExtraBold", fontsize=z(74), primarycolor=pysubs2.Color(255, 255, 255),
                                           outlinecolor=dark, backcolor=dark, outline=z(4), shadow=0,
                                           alignment=pysubs2.Alignment.TOP_CENTER, marginl=left + z(70),
                                           marginr=right + z(70), marginv=v.y + z(170))
    subs.styles["Lyric"] = pysubs2.SSAStyle(fontname="Be Vietnam Pro", bold=True, fontsize=z(46), primarycolor=pysubs2.Color(255, 255, 255),
                                            outlinecolor=dark, backcolor=dark, outline=z(3), shadow=0,
                                            alignment=pysubs2.Alignment.BOTTOM_CENTER, marginl=left + z(80),
                                            marginr=right + z(80), marginv=below + z(40))
    subs.styles["Callout"] = pysubs2.SSAStyle(fontname="Be Vietnam Pro ExtraBold", fontsize=z(118), primarycolor=pysubs2.Color(255, 178, 61),
                                              outlinecolor=dark, backcolor=dark, outline=z(6), shadow=0,
                                              alignment=pysubs2.Alignment.MIDDLE_CENTER)

    def fitted(text: str, font: Path, width: int, size: int, max_lines: int) -> tuple[str, str]:
        fs, body, _ = _place(_esc(text), font, width, size, max_lines, native=True)
        return ("" if fs == size else rf"\fs{fs}"), body

    pink = "&H007F3DFF&"
    size, hook_txt = fitted(hook, _HOOK_FONT, v.w - 2 * z(70), z(74), 3)
    hook_txt = hook_txt.replace(peak_name, rf"{{\c{pink}}}{peak_name}{{\c&HFFFFFF&}}")
    subs.append(pysubs2.SSAEvent(start=0, end=4200, style="Hook",
                                 text=rf"{{\fad(150,250)\fscx90\fscy90\t(0,200,\fscx100\fscy100){size}}}" + hook_txt))
    flash = (rf"{{\an7\pos({v.x},{v.y})\p1\bord0\shad0\1c&HFFFFFF&\alpha&H60&\t(0,260,\alpha&HFF&)}}"
             f"m 0 0 l {v.w} 0 {v.w} {v.h} 0 {v.h}")
    subs.append(pysubs2.SSAEvent(start=int(peak_t * 1000), end=int((peak_t + 0.3) * 1000), style="Callout", text=flash))
    size, call_txt = fitted(callout, _HOOK_FONT, v.w - 20, z(118), 2)
    cx, cy = v.x + v.w // 2, v.y + round(v.h * 640 / TOP_H)
    subs.append(pysubs2.SSAEvent(start=int(peak_t * 1000), end=int((peak_t + 1.6) * 1000), style="Callout",
                                 text=rf"{{\pos({cx},{cy})\fad(60,300)\fscx60\fscy60\t(0,160,\fscx112\fscy112)\t(160,320,\fscx100\fscy100){size}}}"
                                 + call_txt))
    for ln in lines:
        s = max(ln.start, 4.2)
        if ln.end - s >= 0.5:
            size, body = fitted(ln.text, _LINE_FONT, v.w - 2 * z(80), z(46), 2)
            subs.append(pysubs2.SSAEvent(start=int(s * 1000), end=int(ln.end * 1000), style="Lyric",
                                         text=rf"{{\fad(100,100){size}}}" + body))
    subs.save(str(out), encoding="utf-8")
    return out


def make_highnote(source: str, opts: HNOptions) -> dict:
    """Concept ĐO NỐT CAO; mỏng: chạy đồ thị của engine (cùng đường chạy với server/CLI)."""
    import dataclasses

    from . import engine

    return engine.run_job("notcao", source, dataclasses.asdict(opts))

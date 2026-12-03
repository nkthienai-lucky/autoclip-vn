"""Concept "ĐO NỐT CAO": video (nửa trên, crop bám ca sĩ) + panel đồ thị cao độ trực tiếp (nửa dưới).

Các hàm thuần (chọn đoạn, hook, lớp phủ, phụ đề) nằm ở đây; đồ thị bước nằm ở concepts/notcao.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx
import pysubs2
from PIL import Image, ImageDraw
from rich.console import Console

from .analysis.lyrics import nfc
from .analysis.notes import NoteEvent
from .config import llm_config
from .llm import _extract_json, parse_title
from .models import Window
from .pitch_panel import PH, PINK, PW
from .render import _in_threads
from .subtitles import _esc

console = Console()
TOP_H = 1920 - PH  # 1100


@dataclass
class HNOptions:
    duration: float = 32.0
    pre_roll: float = 22.0
    brand: str = "TÊN KÊNH"
    work_dir: Path = Path("work")
    out_dir: Path = Path("out")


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
                line_starts: list[float]) -> Window:
    """Đoạn dẫn tới nốt cao nhất: bắt đầu ~pre_roll giây trước (căn đầu câu hát), kết thúc >= 4s sau khi nhả nốt."""
    start = max(0.0, peak.start - pre_roll)
    cands = [s for s in line_starts if start - 4 <= s <= start + 3 and s < peak.start - 6]
    if cands:
        start = max(0.0, min(cands, key=lambda s: abs(s - start)) - 0.25)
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


def top_overlay(brand: str, out: Path) -> Path:
    """Lớp phủ phần video: dải tối trên cùng cho chữ hook, nhãn kênh, chuyển tối dần xuống panel."""
    from .overlay import _font, SANS_XBOLD

    img = Image.new("RGBA", (PW, 1920), (0, 0, 0, 0))
    a = Image.new("L", (1, 1920), 0)
    for y in range(1920):
        if y < 420:
            v = int(170 * (1 - y / 420) ** 1.5)
        elif TOP_H - 260 <= y < TOP_H:
            v = int(235 * ((y - (TOP_H - 260)) / 260) ** 1.7)
        else:
            v = 0
        a.putpixel((0, y), v)
    shade = Image.new("RGBA", (PW, 1920), (11, 11, 22, 255))
    shade.putalpha(a.resize((PW, 1920)))
    img = Image.alpha_composite(img, shade)
    d = ImageDraw.Draw(img)
    f = _font(SANS_XBOLD, 26)
    name = nfc(brand.upper())
    w = f.getlength(name)
    d.rounded_rectangle([(40, 48), (40 + w + 66, 98)], radius=25, fill=(11, 11, 22, 200), outline=PINK + (255,), width=2)
    d.ellipse([(58, 64), (76, 82)], fill=PINK + (255,))
    d.text((88, 54), name, font=f, fill=(245, 245, 250, 255))
    img.save(out)
    return out


def build_ass(hook: str, peak_name: str, callout: str, peak_t: float, lines, out: Path) -> Path:
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": "1080", "PlayResY": "1920", "WrapStyle": "0", "ScaledBorderAndShadow": "yes"})
    dark = pysubs2.Color(11, 11, 22, 60)
    subs.styles["Hook"] = pysubs2.SSAStyle(fontname="Be Vietnam Pro ExtraBold", fontsize=74, primarycolor=pysubs2.Color(255, 255, 255),
                                           outlinecolor=dark, backcolor=dark, outline=4, shadow=0,
                                           alignment=pysubs2.Alignment.TOP_CENTER, marginl=70, marginr=70, marginv=170)
    subs.styles["Lyric"] = pysubs2.SSAStyle(fontname="Be Vietnam Pro", bold=True, fontsize=46, primarycolor=pysubs2.Color(255, 255, 255),
                                            outlinecolor=dark, backcolor=dark, outline=3, shadow=0,
                                            alignment=pysubs2.Alignment.BOTTOM_CENTER, marginl=80, marginr=80, marginv=1920 - TOP_H + 40)
    subs.styles["Callout"] = pysubs2.SSAStyle(fontname="Be Vietnam Pro ExtraBold", fontsize=118, primarycolor=pysubs2.Color(255, 178, 61),
                                              outlinecolor=dark, backcolor=dark, outline=6, shadow=0,
                                              alignment=pysubs2.Alignment.MIDDLE_CENTER)
    pink = "&H007F3DFF&"
    hook_txt = _esc(nfc(hook)).replace(peak_name, rf"{{\c{pink}}}{peak_name}{{\c&HFFFFFF&}}")
    subs.append(pysubs2.SSAEvent(start=0, end=4200, style="Hook",
                                 text=r"{\fad(150,250)\fscx90\fscy90\t(0,200,\fscx100\fscy100)}" + hook_txt))
    flash = r"{\an7\pos(0,0)\p1\bord0\shad0\1c&HFFFFFF&\alpha&H60&\t(0,260,\alpha&HFF&)}" + f"m 0 0 l 1080 0 1080 {TOP_H} 0 {TOP_H}"
    subs.append(pysubs2.SSAEvent(start=int(peak_t * 1000), end=int((peak_t + 0.3) * 1000), style="Callout", text=flash))
    subs.append(pysubs2.SSAEvent(start=int(peak_t * 1000), end=int((peak_t + 1.6) * 1000), style="Callout",
                                 text=r"{\pos(540,640)\fad(60,300)\fscx60\fscy60\t(0,160,\fscx112\fscy112)\t(160,320,\fscx100\fscy100)}"
                                 + _esc(nfc(callout))))
    for ln in lines:
        s = max(ln.start, 4.2)
        if ln.end - s >= 0.5:
            subs.append(pysubs2.SSAEvent(start=int(s * 1000), end=int(ln.end * 1000), style="Lyric",
                                         text=r"{\fad(100,100)}" + _esc(nfc(ln.text))))
    subs.save(str(out), encoding="utf-8")
    return out


def make_highnote(source: str, opts: HNOptions) -> dict:
    """Concept ĐO NỐT CAO; mỏng: chạy đồ thị của engine (cùng đường chạy với server/CLI)."""
    import dataclasses

    from . import engine

    return engine.run_job("notcao", source, dataclasses.asdict(opts))

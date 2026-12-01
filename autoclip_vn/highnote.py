"""Concept "ĐO NỐT CAO": video (nửa trên, crop bám ca sĩ) + panel đồ thị cao độ trực tiếp (nửa dưới).

Luồng: nạp nguồn -> tách giọng -> đo cao độ -> tìm nốt cao nhất được giữ -> chọn đoạn dẫn tới nốt đó
-> cắt cảnh/crop -> LLM viết hook từ SỐ ĐO THẬT -> render panel -> ghép -> QA.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pysubs2
from PIL import Image, ImageDraw
from rich.console import Console

from . import qa, trace
from .analysis.lyrics import nfc, words_from_json3
from .analysis.notes import NoteEvent, grid_range, hz_to_midi, median_smooth, sustained_notes, voice_stats
from .analysis.vocals import separate_vocals, track_pitch
from .config import FONTS_DIR, llm_config, video_encoder_args
from .llm import _extract_json, parse_title
from .media import has_encoder, run
from .models import Window
from .pipeline import build_index, plan_clips, slug
from .pitch_panel import HOT, PINK, PH, PW, PanelData, render_panel
from .render import _in_threads, _q, _thread_args, crop_box, extract_cover, x_expr
from .subtitles import sentence_groups, words_to_lines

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
    hook_txt = nfc(hook).replace(peak_name, rf"{{\c{pink}}}{peak_name}{{\c&HFFFFFF&}}")
    subs.append(pysubs2.SSAEvent(start=0, end=4200, style="Hook",
                                 text=r"{\fad(150,250)\fscx90\fscy90\t(0,200,\fscx100\fscy100)}" + hook_txt))
    flash = r"{\an7\pos(0,0)\p1\bord0\shad0\1c&HFFFFFF&\alpha&H60&\t(0,260,\alpha&HFF&)}" + f"m 0 0 l 1080 0 1080 {TOP_H} 0 {TOP_H}"
    subs.append(pysubs2.SSAEvent(start=int(peak_t * 1000), end=int((peak_t + 0.3) * 1000), style="Callout", text=flash))
    subs.append(pysubs2.SSAEvent(start=int(peak_t * 1000), end=int((peak_t + 1.6) * 1000), style="Callout",
                                 text=r"{\pos(540,640)\fad(60,300)\fscx60\fscy60\t(0,160,\fscx112\fscy112)\t(160,320,\fscx100\fscy100)}"
                                 + nfc(callout)))
    for ln in lines:
        s = max(ln.start, 4.2)
        if ln.end - s >= 0.5:
            subs.append(pysubs2.SSAEvent(start=int(s * 1000), end=int(ln.end * 1000), style="Lyric",
                                         text=r"{\fad(100,100)}" + nfc(ln.text)))
    subs.save(str(out), encoding="utf-8")
    return out


def make_highnote(source: str, opts: HNOptions) -> dict:
    with trace.run():
        return _make_highnote(source, opts)


def _make_highnote(source: str, opts: HNOptions) -> dict:
    tr = trace.current()
    idx, work = build_index(source, opts.work_dir)
    src = idx.source
    video = Path(src.video_path)
    console.print(f"[green]Nguồn:[/] {src.title} ({src.duration:.0f}s)")

    from . import settings

    with tr.stage("5_tach_giong"):
        fast_scan = settings.load()["pitch_scan"] == "mix"  # CPU: quét trên bản trộn, chỉ tách giọng đoạn đã chọn
        if fast_scan:
            from .analysis.vocals import mix_wav

            vocals = mix_wav(video, work)
            console.print("[cyan]Chế độ quét nhanh[/]: quét trên bản trộn, tách giọng sau.")
        else:
            vocals = separate_vocals(video, work)
    with tr.stage("6_do_cao_do"):
        ts, f0, _ = track_pitch(vocals, work, model="tiny", tag_prefix="mix_" if fast_scan else "")
    with tr.stage("7_chon_doan"):
        midi = median_smooth(hz_to_midi(f0), 5)
        events = sustained_notes(ts, midi)
        stats = voice_stats(events)
        if stats.peak is None:
            raise RuntimeError("Không tìm thấy nốt được giữ nào — nguồn có giọng hát không?")
        # Cần đoạn dẫn: chỉ xét nốt bắt đầu sau >= 15s (hoặc 60% pre_roll) để clip có cao trào.
        lead = max(15.0, opts.pre_roll * 0.75)
        late = voice_stats([e for e in events if e.start >= lead])
        pk = late.peak or stats.peak
        console.print(f"[green]Nốt cao nhất:[/] {pk.name} tại {pk.start:.1f}s, giữ {pk.hold:.2f}s")

        groups = sentence_groups(words_from_json3(Path(src.subtitle_path), 0, src.duration)) if src.subtitle_path else []
        win = pick_window(pk, src.duration, opts.duration, opts.pre_roll, [g[0].start for g in groups])
        console.print(f"[green]Đoạn:[/] {win.start:.2f}s → {win.end:.2f}s")

    with tr.stage("7b_do_lai_chinh_xac"):
        # Đo lại chính xác (model full) trong đoạn đã chọn, tìm lại đỉnh trong đoạn.
        from .config import torch_device

        fine_model = "full" if torch_device() == "cuda" else "tiny"  # CPU: CREPE full chậm ~7x
        if fast_scan:
            vocals = separate_vocals(video, work, win.start, win.duration)
            ts, f0, _ = track_pitch(vocals, work, model=fine_model, start=0.0, duration=None, tag_prefix=f"w{win.start:.2f}_{win.duration:.2f}_")
            ts = ts + win.start
        else:
            ts, f0, _ = track_pitch(vocals, work, model=fine_model, start=win.start, duration=win.duration)
        midi = median_smooth(hz_to_midi(f0), 5)
        events = sustained_notes(ts, midi)
        fine = voice_stats([e for e in events if e.start >= win.start + 4])
        if fine.peak is not None and abs(fine.peak.midi - pk.midi) <= 1.5:
            pk = fine.peak
    with tr.stage("8_cat_canh_tim_mat"):
        console.print(f"[green]Đỉnh (đo lại):[/] {pk.name} tại {pk.start:.1f}s, giữ {pk.hold:.2f}s")

        clips, shot_dbg = plan_clips(video, win, src.content_box)

    with tr.stage("9_llm"):
        # Dữ liệu panel theo timeline đầu ra.
        a, b = np.searchsorted(ts, [win.start, win.end])
        pt, pm = ts[a:b] - win.start, midi[a:b]
        ev = [NoteEvent(e.start - win.start, e.end - win.start, e.midi) for e in events
              if win.start <= e.start and e.end <= win.end]
        pk_out = NoteEvent(pk.start - win.start, pk.end - win.start, pk.midi)
        seg_stats = voice_stats(ev) if ev else stats
        lo = min(seg_stats.low or pk.midi - 12, float(np.nanpercentile(pm, 3)) if np.any(~np.isnan(pm)) else pk.midi - 12)
        y_lo, y_hi = grid_range(lo, pk.midi, pad=2.5)

        words = words_from_json3(Path(src.subtitle_path), win.start, win.end) if src.subtitle_path else []
        lyric_src = "youtube" if words else "none"
        if not words:
            # Không có phụ đề: nhận lời trên giọng đã tách (sạch hơn bản trộn).
            from .analysis.lyrics import transcribe_words
            from .media import extract_wav

            wv = work / f"voc_{win.start:.2f}_{win.end:.2f}.wav"
            if not wv.exists():
                extract_wav(vocals, wv, sr=16000, start=0.0 if fast_scan else win.start, duration=win.duration)
            console.print("[cyan]Nhận lời (faster-whisper trên giọng đã tách)…[/]")
            try:
                words = transcribe_words(wv)
                lyric_src = "whisper" if words else "none"
            except Exception as e:  # noqa: BLE001
                console.print(f"[yellow]Bỏ qua lời:[/] {e}")
        lines = words_to_lines(words)
        console.print(f"[green]Lời:[/] {len(lines)} câu ({lyric_src})")
        peak_line = next((l.text for l in lines if l.start <= pk_out.start + 0.3 <= l.end + 0.5), "")
        from .analysis.notes import note_name

        facts = {"peak": pk.name, "peak_hold": f"{pk.hold:.1f}", "peak_line": peak_line,
                 "low": note_name(seg_stats.low) if seg_stats.low else "?",
                 "octaves": f"{(pk.midi - (seg_stats.low or pk.midi)) / 12:.1f}"}
        copy = _copy(src.title, src.uploader, facts)
        console.print(f"[green]Hook:[/] {copy['hook']}  | callout: {copy['callout']}  [dim]({copy['source']})[/]")

    with tr.stage("10_ve_panel"):
        out_dir = opts.out_dir / f"notcao_{slug(src.title)}"
        out_dir.mkdir(parents=True, exist_ok=True)
        D = win.duration
        panel = render_panel(PanelData(times=pt, midi=pm, events=ev, peak=pk_out, y_lo=y_lo, y_hi=y_hi,
                                       song=copy["song"], artist=copy["artist"], duration=D), out_dir / "panel.mp4")
    with tr.stage("11_render"):
        ov = top_overlay(opts.brand, out_dir / "top.png")
        ass = build_ass(copy["hook"], pk.name, copy["callout"], pk_out.start, lines, out_dir / "subs.ass")

        # Ghép: các clip crop 1080x1100 -> nối -> chồng panel phía dưới -> lớp phủ -> chữ.
        box = src.content_box or (0, 0, src.width, src.height)
        bx, by, bw, bh = box
        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", *_thread_args()]
        cmd += _input_args(clips, video, panel, ov, win.start, D)
        n = len(clips)
        parts = []
        for i, c in enumerate(clips):
            cx = c.crop.cx if c.crop.mode in ("face", "multi") else 0.5
            cw, ch, x, y = crop_box(bw, bh, cx, PW, TOP_H)
            xe = x_expr(c.crop.keys if c.crop.mode == "face" else [], bw, bh, PW, TOP_H, x)
            pre = f",crop={bw}:{bh}:{bx}:{by}" if (bw, bh) != (src.width, src.height) else ""
            parts.append(f"[{i}:v]setpts=PTS-STARTPTS,fps=30,trim=duration={c.duration:.3f},setpts=PTS-STARTPTS{pre},"
                         f"crop={cw}:{ch}:{xe}:{y},scale={PW}:{TOP_H}:flags=lanczos,setsar=1,format=yuv420p[v{i}]")
        parts.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[top]")
        parts.append(f"[{n}:v]setpts=PTS-STARTPTS,format=yuv420p[pn]")
        parts.append("[top][pn]vstack=inputs=2:shortest=1[st]")
        parts.append(f"[st][{n + 1}:v]overlay=0:0:shortest=1[so]")
        parts.append(f"[so]ass={_q(ass)}:fontsdir={_q(FONTS_DIR)}[vout]")
        parts.append(f"[{n + 2}:a]asetpts=PTS-STARTPTS,atrim=duration={D:.3f},afade=t=in:d=0.15,"
                     f"afade=t=out:st={D - 0.8:.3f}:d=0.8,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]")
        cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]"]
        out = out_dir / "video.mp4"
        from .config import run_with_encoder_fallback

        def full_cmd(enc, tmp_out):
            return cmd + enc + ["-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "192k", "-t", f"{D:.3f}",
                                "-movflags", "+faststart", str(tmp_out)]

        run_with_encoder_fallback(full_cmd, out)
    with tr.stage("12_qa_bia"):
        extract_cover(out, min(D - 0.5, pk_out.start + 0.4), out_dir / "cover.jpg")
        report = qa.check(out, D)
    (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "caption.txt").write_text(f"{copy['caption']} {' '.join(copy['hashtags'])}\n", encoding="utf-8")
    (out_dir / "debug.json").write_text(json.dumps({
        "window": win.model_dump(), "peak": {"name": pk.name, "start": pk.start, "hold": pk.hold},
        "facts": facts, "copy": copy, "shots": shot_dbg, "timings": dict(tr.timings),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"video": str(out), "qa": report, "timings": dict(tr.timings), "peak": pk.name, "hook": copy["hook"]}

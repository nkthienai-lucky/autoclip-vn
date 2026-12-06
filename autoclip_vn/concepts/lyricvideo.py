"""Concept LYRIC VIDEO: nền động đập theo beat + lời chạy karaoke theo từng từ, âm thanh gốc của bài.

DAG: ingest -> audio_analysis -> pick_window (điệp khúc) -> [lyrics ∥ background] -> subtitles (ASS karaoke)
     -> render (âm gốc, loudnorm) -> qa.
Không có lời (không phụ đề, Whisper rỗng/lỗi) vẫn ra video: nền động + tiêu đề, kèm cảnh báo "không có lời".
Ít beat: nền đập đều (cảnh báo). Lời/nền dùng chung cache theo nguồn với concept khác.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pysubs2
from rich.console import Console

from .. import audiomix, beatbg, engine, qa, trace, tts
from ..analysis.lyrics import words_from_json3
from ..config import FONTS_DIR, default_dir
from ..graph import Ctx, Graph, Stage
from ..models import Window, Word
from ..pipeline import slug, snap_to_lyrics
from ..render import _q, _thread_args, extract_cover
from ..res import Res
from ..select import select_window
from ..subtitles import _esc, sentence_groups
from . import _audio_opts, chorus

console = Console()
OUT_W, OUT_H = 1080, 1920
BG_VERSION = 2  # 2: nền 270x480 yuv444p, phóng lên trong bước render
DURATION_RANGE = (10.0, 120.0)
PALETTES = ("auto", *sorted(beatbg.PRESETS))
LEAD_S, TAIL_S = 0.3, 0.7  # hiện câu trước từ đầu / giữ sau từ cuối
GOLD, WHITE = pysubs2.Color(232, 168, 76), pysubs2.Color(255, 255, 255)
NO_LYRICS = "không có lời — dựng nền động + tiêu đề"


@dataclass
class Opts(_audio_opts.AudioFields):
    duration: float = 45.0
    palette: str = "auto"
    start: float | None = None
    lyrics: bool = True
    whisper_model: str | None = None
    work_dir: Path = field(default_factory=lambda: default_dir("AUTOCLIP_WORK", "work"))
    out_dir: Path = field(default_factory=lambda: default_dir("AUTOCLIP_OUT", "out"))

    def __post_init__(self) -> None:
        d = self.duration
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not DURATION_RANGE[0] <= d <= DURATION_RANGE[1]:
            raise ValueError(f"duration: phải là số trong {DURATION_RANGE[0]}..{DURATION_RANGE[1]}")
        if self.palette not in PALETTES:
            raise ValueError(f"palette: phải thuộc {list(PALETTES)}")
        if self.start is not None and (isinstance(self.start, bool) or not isinstance(self.start, (int, float))
                                       or self.start < 0):
            raise ValueError("start: phải là số >= 0")


def make_opts(raw: dict) -> Opts:
    return engine._opts(Opts, raw)


# ---------- ASS karaoke ----------
def karaoke_text(group: list[Word], base: float) -> str:
    """Chuỗi ASS cho một câu: \\kf theo từng từ, khoảng lặng bằng \\k rỗng. Mốc tính từ `base` (giây) nên
    sai số mỗi từ <= 0.005 s (làm tròn centisecond theo mốc tuyệt đối, không cộng dồn)."""
    cur, parts = 0, []
    for i, w in enumerate(group):
        s = max(cur, round((w.start - base) * 100))
        e = max(s + 1, round((w.end - base) * 100))
        if s > cur:
            parts.append(rf"{{\k{s - cur}}}")
        parts.append(rf"{{\kf{e - s}}}{_esc(w.w)}" + (" " if i + 1 < len(group) else ""))
        cur = e
    return "".join(parts)


def build_karaoke_ass(words: list[Word], title: str, subtitle: str, duration: float, out: Path) -> Path:
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": str(OUT_W), "PlayResY": str(OUT_H), "WrapStyle": "0", "ScaledBorderAndShadow": "yes"})
    dark = pysubs2.Color(11, 11, 22, 60)
    dim = pysubs2.Color(232, 236, 248, 120)
    subs.styles["Title"] = pysubs2.SSAStyle(
        fontname="Be Vietnam Pro ExtraBold", fontsize=56, primarycolor=WHITE, outlinecolor=dark, backcolor=dark,
        outline=4, shadow=0, alignment=pysubs2.Alignment.TOP_CENTER, marginl=70, marginr=70, marginv=125)
    subs.styles["Karaoke"] = pysubs2.SSAStyle(
        fontname="Be Vietnam Pro", bold=True, fontsize=64, primarycolor=GOLD, secondarycolor=WHITE,
        outlinecolor=dark, backcolor=dark, outline=4, shadow=0, alignment=pysubs2.Alignment.MIDDLE_CENTER,
        marginl=80, marginr=80)
    subs.styles["PrevLine"] = pysubs2.SSAStyle(
        fontname="Be Vietnam Pro", bold=False, fontsize=42, primarycolor=dim, outlinecolor=dark, backcolor=dark,
        outline=2, shadow=0, alignment=pysubs2.Alignment.MIDDLE_CENTER, marginl=90, marginr=90)
    subs.styles["NextLine"] = pysubs2.SSAStyle(
        fontname="Be Vietnam Pro", bold=False, fontsize=42, primarycolor=dim, outlinecolor=dark, backcolor=dark,
        outline=2, shadow=0, alignment=pysubs2.Alignment.MIDDLE_CENTER, marginl=90, marginr=90)
    total_ms = int(round(duration * 1000))
    head = _esc(title.upper())
    if subtitle:
        head += rf"\N{{\fs38\c&H4CA8E8&}}{_esc(subtitle)}"
    subs.append(pysubs2.SSAEvent(start=0, end=total_ms, style="Title", text=r"{\fad(300,300)}" + head))
    groups = sentence_groups(words)
    prev_end = 0
    for i, g in enumerate(groups):
        last_ms = int(round(g[-1].end * 1000))
        s = max(prev_end, int(round((g[0].start - LEAD_S) * 1000)), 0)  # lead co lại theo khoảng trống, không đè câu trước
        end = last_ms + int(TAIL_S * 1000)
        if i + 1 < len(groups):
            end = min(end, int(round((groups[i + 1][0].start - LEAD_S) * 1000)))
        end = min(max(end, last_ms, s + 10), total_ms + 1000)
        prev_end = end
        if i > 0:
            prev_txt = " ".join(_esc(w.w) for w in groups[i - 1])
            subs.append(pysubs2.SSAEvent(start=s, end=end, style="PrevLine",
                                         text=r"{\pos(540,1105)\blur2.0\fad(90,90)}" + prev_txt))
        subs.append(pysubs2.SSAEvent(
            start=s, end=end, style="Karaoke",
            text=r"{\pos(540,1245)\fad(100,100)\fscx94\fscy94\t(0,150,\fscx103\fscy103)\t(150,280,\fscx100\fscy100)}"
                 + karaoke_text(g, s / 1000)
        ))
        if i + 1 < len(groups):
            next_txt = " ".join(_esc(w.w) for w in groups[i + 1])
            subs.append(pysubs2.SSAEvent(start=s, end=end, style="NextLine",
                                         text=r"{\pos(540,1385)\blur2.0\fad(90,90)}" + next_txt))
    subs.save(str(out), encoding="utf-8")
    return out


# ---------- các bước ----------
def pick_window_stage(ctx: Ctx) -> Window:
    o: Opts = ctx.opts
    idx = ctx.results["audio_analysis"]
    src = idx.source
    with trace.current().stage("5_chon_doan"):
        win = select_window(idx.audio, src.duration, target=o.duration, forced_start=o.start,
                            lyric_rep=idx.lyric_repetition or None)
        if o.lyrics and src.subtitle_path and o.start is None:
            groups = sentence_groups(words_from_json3(Path(src.subtitle_path), 0.0, src.duration))
            win = snap_to_lyrics(win, groups, src.duration)
        console.print(f"[green]Đoạn:[/] {win.start:.2f}s → {win.end:.2f}s")
    return win


def lyrics_stage(ctx: Ctx) -> dict:
    o: Opts = ctx.opts
    src = ctx.results["audio_analysis"].source
    win = ctx.results["pick_window"]
    with trace.current().stage("6_loi_bai_hat"):
        words, source, hit = chorus._words_for(ctx, src, win, o)
        console.print(f"[green]Lời:[/] {len(words)} từ (nguồn: {source})")
    if hit:
        engine.mark_cached(ctx, "lyrics")
    return {"words": words, "source": source}


def lyrics_res(ctx: Ctx) -> Res:
    o: Opts = ctx.opts
    src = ctx.results["audio_analysis"].source
    return engine.lyrics_res(ctx, [ctx.results["pick_window"]], o.whisper_model, o.lyrics, src.subtitle_path,
                             "mix", chorus._subs_fp(src))


def _beats_in(idx, win: Window) -> list[float]:
    return [round(b - win.start, 3) for b in idx.audio.beats if win.start <= b < win.end]


def background_stage(ctx: Ctx) -> dict:
    o: Opts = ctx.opts
    idx = ctx.results["audio_analysis"]
    src, win = idx.source, ctx.results["pick_window"]
    D = win.duration
    palette = beatbg.pick_palette(o.palette, src.title)
    beats = _beats_in(idx, win)
    used, steady = beatbg.plan_beats(beats, D)
    warnings = [f"ít nhịp ({len(beats)} beat trong đoạn): nền đập đều {beatbg.STEADY_BPM:g} BPM"] if steady else []
    inputs = {"start": engine.f3(win.start), "end": engine.f3(win.end), "palette": list(palette),
              "beats": hashlib.sha1(json.dumps(beats).encode()).hexdigest()[:16], "w": OUT_W, "h": OUT_H}

    def build(tmp: Path) -> bool:
        beatbg.render_background(beats, D, palette, tmp, lowres=True)
        return True

    with trace.current().stage("7_nen_dong"):
        p, hit = engine.cached_build(ctx, "lyric_bg", BG_VERSION, inputs, "bg.mp4", build)
    if hit:
        engine.mark_cached(ctx, "background")
    return {"path": p, "warnings": warnings, "beats": len(used)}


def _out_dir(ctx: Ctx) -> Path:
    src, win = ctx.results["audio_analysis"].source, ctx.results["pick_window"]
    d = Path(ctx.opts.out_dir) / f"lyricvideo_{slug(src.title)[:40]}_{(src.fp or 'x')[:6]}_{int(win.start)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def subtitles_stage(ctx: Ctx) -> dict:
    src, win = ctx.results["audio_analysis"].source, ctx.results["pick_window"]
    words = ctx.results["lyrics"]["words"]
    out_dir = _out_dir(ctx)
    with trace.current().stage("8_do_hoa_sub"):
        ass = build_karaoke_ass(words, src.title, src.uploader, win.duration, out_dir / "subs.ass")
    return {"ass": ass, "out_dir": out_dir}


def _has_audio(path: Path) -> bool | None:
    from ..media import video_info

    try:
        return bool(video_info(path)["has_audio"])
    except Exception:  # noqa: BLE001  không đọc được: để ffmpeg báo lỗi thật
        return None


def _require_audio(path: Path) -> None:
    if _has_audio(path) is False:
        raise RuntimeError("Nguồn không có luồng âm thanh — không thể dựng lyric video")


def _card_masks(out_dir: Path, x: int = 80, y: int = 380, w: int = 920, h: int = 518, r: int = 34) -> tuple[Path, Path]:
    """Tạo mặt nạ bo góc mềm + bóng đổ kính mờ cho khung MV kiểu Apple Music."""
    from PIL import Image, ImageDraw, ImageFilter

    mask_p = out_dir / "mv_mask.png"
    shadow_p = out_dir / "mv_shadow.png"
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([(0, 0), (w - 1, h - 1)], radius=r, fill=255)
    m.save(mask_p)

    sh = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(sh)
    d.rounded_rectangle([(x - 6, y + 10), (x + w + 6, y + h + 22)], radius=r + 6, fill=(0, 0, 0, 165))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=18))
    # Viền kính mảnh quanh khung MV bo góc.
    ImageDraw.Draw(sh).rounded_rectangle([(x - 2, y - 2), (x + w + 2, y + h + 2)], radius=r + 2,
                                         outline=(255, 255, 255, 78), width=2)
    sh.save(shadow_p)
    return mask_p, shadow_p


def _has_video(path: Path) -> bool:
    from ..media import video_info

    try:
        info = video_info(path)
        return int(info.get("width") or 0) > 0 and int(info.get("height") or 0) > 0
    except Exception:  # noqa: BLE001
        return False


def render_stage(ctx: Ctx) -> dict:
    from ..config import run_with_encoder_fallback

    src, win = ctx.results["audio_analysis"].source, ctx.results["pick_window"]
    g, bg = ctx.results["subtitles"], ctx.results["background"]
    D = win.duration
    out = g["out_dir"] / "video.mp4"
    src_path = Path(src.video_path)
    _require_audio(src_path)
    has_vid = (src.width > 0 and src.height > 0) or _has_video(src_path)
    with trace.current().stage("9_render"):
        wave_fc = (
            "[1:a]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS,"
            "asplit=2[wa][oa];"
            "[wa]showwaves=s=920x96:mode=cline:rate=30:colors=0x3dd6ff|0xe8a84c:scale=sqrt,format=rgba[wv];"
        )
        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", *_thread_args(), "-i", str(bg["path"]),
               "-ss", f"{win.start:.3f}", "-t", f"{D + 0.2:.3f}", "-i", str(src_path)]
        if has_vid:
            mask_p, shadow_p = _card_masks(g["out_dir"])
            cmd += ["-loop", "1", "-framerate", "30", "-t", f"{D:.3f}", "-i", str(mask_p),
                    "-loop", "1", "-framerate", "30", "-t", f"{D:.3f}", "-i", str(shadow_p)]
            video_fc = (
                f"[0:v]setpts=PTS-STARTPTS,scale={OUT_W}:{OUT_H}:flags=bicubic,format=rgba[beat];"
                "[1:v]setpts=PTS-STARTPTS,fps=30,split=2[mvraw][bgraw];"
                f"[bgraw]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
                f"gblur=sigma=20,eq=brightness=-0.28:saturation=1.30,scale={OUT_W}:{OUT_H},format=rgba[mvbg];"
                "[mvbg][beat]blend=all_mode=screen:all_opacity=0.34[amb];"
                "[amb][3:v]overlay=0:0:shortest=1[ambs];"
                "[mvraw]scale=920:518:force_original_aspect_ratio=increase,crop=920:518,setsar=1,format=rgba[mvs];"
                "[2:v]format=gray[mvm];"
                "[mvs][mvm]alphamerge[mv];"
                "[ambs][mv]overlay=80:380:shortest=1[b2];"
                "[b2][wv]overlay=80:920:shortest=1,"
            )
        else:
            video_fc = (
                f"[0:v]setpts=PTS-STARTPTS,scale={OUT_W}:{OUT_H}:flags=bicubic,format=rgba[beat];"
                "[beat][wv]overlay=80:840:shortest=1,"
            )
        fc = (
            wave_fc + video_fc
            + f"format=yuv420p,ass={_q(g['ass'])}:fontsdir={_q(FONTS_DIR)},format=yuv420p[vout];"
            f"[oa]atrim=duration={D:.3f},"
            f"afade=t=in:d=0.15,afade=t=out:st={max(0.0, D - 0.8):.3f}:d=0.8,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]"
        )
        cmd += ["-filter_complex", fc, "-map", "[vout]", "-map", "[aout]"]

        def full_cmd(enc, tmp_out):
            return cmd + enc + ["-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "192k", "-t", f"{D:.3f}",
                                "-movflags", "+faststart", str(tmp_out)]

        run_with_encoder_fallback(full_cmd, out)
    return {"video": out}


def voiceover_stage(ctx: Ctx) -> dict:
    return _audio_opts.run_voiceover(ctx, max_s=12.0, out_dir=_out_dir(ctx))


def audio_final_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    video = ctx.results["render"]["video"]
    return _audio_opts.run_audio_final(ctx, video, seed=src.fp or src.title)


def qa_stage(ctx: Ctx) -> dict:
    win = ctx.results["pick_window"]
    af = ctx.results["audio_final"]
    out = af["video"]
    out_dir = ctx.results["subtitles"]["out_dir"]
    tr = trace.current()
    with tr.stage("10_qa_bia"):
        extract_cover(out, min(win.duration - 0.5, 3.0), out_dir / "cover.jpg")
        report = qa.check(out, win.duration)
    (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if af.get("disclosure"):
        tts.append_disclosure(out_dir / "caption.txt")
    (out_dir / "debug.json").write_text(json.dumps({
        "window": win.model_dump(), "lyrics_source": ctx.results["lyrics"]["source"],
        "warnings": _warnings(ctx), "timings": dict(tr.timings)}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"report": report}


def _warnings(ctx: Ctx) -> list[str]:
    o: Opts = ctx.opts
    w = list(ctx.results["background"]["warnings"])
    if o.lyrics and not ctx.results["lyrics"]["words"]:
        w.insert(0, NO_LYRICS)
    return w


def build_graph(opts: Opts) -> Graph:
    c4 = engine.cpu(4)
    return Graph([
        *engine.index_graph(),
        Stage("pick_window", pick_window_stage, deps=("audio_analysis",)),
        Stage("lyrics", lyrics_stage, deps=("pick_window",), res=lyrics_res,
              cpu_fallback=engine.cpu_variant(lyrics_stage), cpu_res=c4),
        Stage("background", background_stage, deps=("pick_window",), res=engine.cpu(2)),
        Stage("subtitles", subtitles_stage, deps=("pick_window", "lyrics")),
        Stage("voiceover", voiceover_stage, deps=("pick_window",), res=Res(net=1)),
        Stage("render", render_stage, deps=("subtitles", "background"), res=engine.render_res()),
        Stage("audio_final", audio_final_stage, deps=("render", "voiceover"), res=engine.cpu(2)),
        Stage("qa", qa_stage, deps=("audio_final",)),
    ])


def result(ctx: Ctx, tracer) -> dict:
    win = ctx.results["pick_window"]
    res = {"out_dir": str(ctx.results["subtitles"]["out_dir"]), "video": str(ctx.results["audio_final"]["video"]),
           "qa": ctx.results["qa"]["report"], "timings": dict(tracer.timings),
           "segments": [win.model_dump()], "lyrics_source": ctx.results["lyrics"]["source"],
           "palette": list(beatbg.pick_palette(ctx.opts.palette, ctx.results["audio_analysis"].source.title)),
           "warnings": _warnings(ctx)}
    return _audio_opts.apply_audio_result(res, ctx)


def job_title(res: dict) -> str:
    return Path(res["out_dir"]).name

"""Concept TOP CAO TRÀO: N đoạn có nốt cao nhất của bài, ghép đếm ngược #N ... #1.

DAG: ingest -> [audio_analysis ∥ vocals -> pitch_scan] -> rank_peaks -> clip_i (cắt cảnh + tìm mặt, N song song)
     -> seg_i (thẻ đếm ngược + đoạn + huy hiệu) -> concat (copy hình, loudnorm tiếng) -> qa.
Dùng chung bước tách giọng/đo cao độ (cache theo nguồn) với notcao/compare. Ít đỉnh hơn `count`: ra ít đoạn hơn
và ghi cảnh báo trong result["warnings"]; không có nốt nào thì báo lỗi rõ.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pysubs2
from rich.console import Console

from .. import audiomix, countdown, engine, qa, trace, tts
from ..analysis.lyrics import nfc, words_from_json3
from ..analysis.notes import NoteEvent, sustained_notes, vocal_register
from ..config import FONTS_DIR, default_dir
from ..graph import Ctx, Graph, Stage
from ..models import Window
from ..pipeline import slug
from ..render import _in_threads, _q, _thread_args, crop_box, extract_cover, x_expr
from ..res import Res
from ..subtitles import _esc, words_to_lines
from . import _audio_opts, notcao

console = Console()
CARD_S = 0.75  # thẻ đếm ngược nhanh gọn, vào cao trào ngay
TAIL_S = 2.0  # giữ sau khi nhả nốt
MIN_HOLD = 0.45  # chỉ xét nốt giữ đủ lâu (như voice_stats)
OUT_W, OUT_H = 1080, 1920
COUNT_RANGE = (3, 5)
CLIP_RANGE = (4.0, 15.0)
GAP_RANGE = (4.0, 60.0)


@dataclass
class Opts(_audio_opts.AudioFields):
    count: int = 3
    clip_seconds: float = 8.0
    min_gap: float = 12.0
    work_dir: Path = field(default_factory=lambda: default_dir("AUTOCLIP_WORK", "work"))
    out_dir: Path = field(default_factory=lambda: default_dir("AUTOCLIP_OUT", "out"))

    def __post_init__(self) -> None:
        for name, rng, integer in (("count", COUNT_RANGE, True), ("clip_seconds", CLIP_RANGE, False),
                                   ("min_gap", GAP_RANGE, False)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not rng[0] <= v <= rng[1] \
                    or (integer and int(v) != v):
                raise ValueError(f"{name}: phải là {'số nguyên ' if integer else 'số '}trong {rng[0]}..{rng[1]}")
        self.count = int(self.count)


def make_opts(raw: dict) -> Opts:
    return engine._opts(Opts, raw)


# ---------- xếp hạng đỉnh ----------
def rank_peaks(events: list[NoteEvent], count: int, min_gap: float, clip_seconds: float = 0.0) -> list[NoteEvent]:
    """Tối đa `count` nốt, xếp giảm dần theo cao độ (làm tròn bán cung) rồi độ giữ; bỏ nốt có thời điểm bắt đầu
    cách một nốt đã chọn < max(`min_gap`, `clip_seconds`) giây. Ít ứng viên hơn `count` thì trả đủ những gì có."""
    min_gap = max(min_gap, clip_seconds)  # đoạn dài clip_seconds: gần hơn thì hai đoạn chồng nhau
    strong = [e for e in events if e.hold >= MIN_HOLD] or list(events)
    order = sorted(strong, key=lambda e: (-round(e.midi), -e.hold, e.start))
    out: list[NoteEvent] = []
    for e in order:
        if len(out) >= count:
            break
        if all(abs(e.start - o.start) >= min_gap for o in out):
            out.append(e)
    return out


def peak_window(peak: NoteEvent, total: float, clip_seconds: float) -> Window:
    """Đoạn dài `clip_seconds` (hoặc hết bài) kết thúc ~TAIL_S sau khi nhả nốt và luôn chứa nốt."""
    d = min(clip_seconds, total)
    end = min(total, peak.end + TAIL_S)
    start = max(0.0, end - d)
    end = min(total, start + d)
    start = max(0.0, min(start, peak.start - 0.5))  # nốt dài hơn đoạn: ưu tiên phần đầu nốt
    end = min(total, start + d)
    return Window(start=round(start, 3), end=round(end, 3), score=1.0, features={"peak": peak.midi})


# ---------- các bước ----------
def _out_dir(ctx: Ctx) -> Path:
    src = ctx.results["audio_analysis"].source
    d = Path(ctx.opts.out_dir) / f"toppeaks_{slug(src.title)[:40]}_{(src.fp or 'x')[:6]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def pitch_stage(ctx: Ctx):
    """Cao độ cả bài (làm mượt), dùng lại giọng đã tách của bước vocals."""
    info, _ = ctx.results["ingest"]
    return notcao.pitch_for(ctx, info)


def rank_stage(ctx: Ctx) -> dict:
    o: Opts = ctx.opts
    src = ctx.results["audio_analysis"].source
    ts, midi = ctx.results["pitch_scan"]
    warnings: list[str] = []
    with trace.current().stage("7_xep_hang_dinh"):
        events = sustained_notes(ts, midi)
        if not events:
            raise RuntimeError("Không tìm thấy nốt được giữ nào — nguồn có giọng hát không?")
        peaks = rank_peaks(events, o.count, o.min_gap, o.clip_seconds)
        if len(peaks) < o.count:
            warnings.append(f"chỉ tìm được {len(peaks)}/{o.count} đỉnh cách nhau ≥ {max(o.min_gap, o.clip_seconds):g}s")
        wins = [peak_window(p, src.duration, o.clip_seconds) for p in peaks]
        console.print("[green]Đỉnh:[/] " + ", ".join(f"#{i + 1} {p.name}@{p.start:.1f}s" for i, p in enumerate(peaks)))
    return {"peaks": peaks, "wins": wins, "warnings": warnings}


def _clip_stage(i: int):
    """Cắt cảnh + tìm mặt cho đỉnh hạng i (1 = cao nhất); không có đỉnh hạng i thì bỏ qua."""
    def run(ctx: Ctx) -> dict | None:
        rk = ctx.results["rank_peaks"]
        if i > len(rk["peaks"]):
            return None
        src = ctx.results["audio_analysis"].source
        with trace.current().stage("8_cat_canh_tim_mat"):
            clips, dbg, hit = engine.plan_clips_cached(ctx, Path(src.video_path), rk["wins"][i - 1], src.content_box,
                                                       prefix=f"p{i}_")
        if hit:
            engine.mark_cached(ctx, f"clip_{i}")
        return {"clips": clips, "debug": dbg}

    run.__name__ = f"clip_{i}"
    return run


def _seg_ass(src, i: int, peak: NoteEvent, win: Window, out: Path) -> Path:
    """Chớp sáng + bật tên nốt lúc chạm đỉnh + lời bài hát đồng bộ trong đoạn."""
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": str(OUT_W), "PlayResY": str(OUT_H), "WrapStyle": "0", "ScaledBorderAndShadow": "yes"})
    dark = pysubs2.Color(11, 11, 22, 60)
    subs.styles["Peak"] = pysubs2.SSAStyle(
        fontname="Be Vietnam Pro ExtraBold", fontsize=92, primarycolor=pysubs2.Color(76, 194, 242),
        outlinecolor=dark, backcolor=dark, outline=5, shadow=0, alignment=pysubs2.Alignment.MIDDLE_CENTER)
    subs.styles["Reg"] = pysubs2.SSAStyle(
        fontname="Be Vietnam Pro Bold", fontsize=34, primarycolor=pysubs2.Color(255, 255, 255),
        outlinecolor=dark, backcolor=dark, outline=3, shadow=0, alignment=pysubs2.Alignment.MIDDLE_CENTER)
    subs.styles["Lyric"] = pysubs2.SSAStyle(
        fontname="Be Vietnam Pro Bold", fontsize=46, primarycolor=pysubs2.Color(255, 255, 255),
        outlinecolor=dark, backcolor=dark, outline=3, shadow=0, alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=72, marginr=72, marginv=150)

    pk_rel = max(0.20, min(win.duration - 0.8, peak.start - win.start))
    # Chớp sáng cực nhẹ khi chạm đỉnh + bật huy hiệu hạng/nốt/âm khu.
    flash = (rf"{{\an7\pos(0,0)\p1\bord0\shad0\1c&HFFFFFF&\alpha&H90&\t(0,220,\alpha&HFF&)}}"
             f"m 0 0 l {OUT_W} 0 {OUT_W} {OUT_H} 0 {OUT_H}")
    subs.append(pysubs2.SSAEvent(start=int(pk_rel * 1000), end=int((pk_rel + 0.25) * 1000), style="Peak", text=flash))
    reg_lbl, _ = vocal_register(peak.midi)
    e_pop = min(win.duration, pk_rel + 1.9)
    subs.append(pysubs2.SSAEvent(
        start=int(pk_rel * 1000), end=int(e_pop * 1000), style="Peak",
        text=rf"{{\pos(540,1260)\fad(80,240)\fscx68\fscy68\t(0,150,\fscx108\fscy108)\t(150,280,\fscx100\fscy100)}}"
             + f"#{i} · {_esc(peak.name)}"
    ))
    subs.append(pysubs2.SSAEvent(
        start=int(pk_rel * 1000), end=int(e_pop * 1000), style="Reg",
        text=r"{\pos(540,1348)\fad(100,240)}" + _esc(f"{reg_lbl} · {peak.hold:.1f}s")
    ))
    if src.subtitle_path:
        words = words_from_json3(Path(src.subtitle_path), win.start, win.end)
        for ln in words_to_lines(words):
            if ln.end - ln.start >= 0.45:
                subs.append(pysubs2.SSAEvent(start=int(ln.start * 1000), end=int(ln.end * 1000), style="Lyric",
                                             text=r"{\fad(80,80)}" + _esc(nfc(ln.text))))
    subs.save(str(out), encoding="utf-8")
    return out


def _seg_cmd(ctx: Ctx, i: int, rank_total: int, clips, win: Window, card_png: Path, badge_png: Path,
             ass_path: Path) -> list[str]:
    src = ctx.results["audio_analysis"].source
    video = str(src.video_path)
    D = win.duration
    t = _in_threads()
    bx, by, bw, bh = src.content_box or (0, 0, src.width, src.height)
    pre = f",crop={bw}:{bh}:{bx}:{by}" if (bw, bh) != (src.width, src.height) else ""
    sfx = (f"aevalsrc=0.30*sin(2*PI*(115*exp(-4.5*t)+46)*t)*exp(-2.8*t)"
           f"+0.12*sin(2*PI*(320+460*t)*t)*min(1\\,t/0.2)*exp(-1.5*t):s=48000:d={CARD_S:.3f}")
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", *_thread_args(),
           "-loop", "1", "-framerate", "30", "-t", f"{CARD_S:.3f}", *t, "-i", str(card_png),
           "-loop", "1", "-framerate", "30", "-t", f"{D:.3f}", *t, "-i", str(badge_png)]
    parts: list[str] = []

    if notcao._is_contiguous(clips, win.start, D):
        cmd += ["-ss", f"{clips[0].src_in:.3f}", "-t", f"{D + 0.2:.3f}", *t, "-i", video,
                "-ss", f"{win.start:.3f}", "-t", f"{D + 0.2:.3f}", *t, "-i", video,
                "-f", "lavfi", "-t", f"{CARD_S:.3f}", "-i", sfx]
        keys = notcao._smooth_track(clips)
        cw, ch, x, y = crop_box(bw, bh, keys[0][1], OUT_W, OUT_H)
        xe = x_expr(keys, bw, bh, OUT_W, OUT_H, x, ease=0.80)
        parts.append(f"[2:v]setpts=PTS-STARTPTS,fps=30,trim=duration={D:.3f},setpts=PTS-STARTPTS{pre},"
                     f"crop={cw}:{ch}:{xe}:{y},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1,format=yuv420p[body]")
        a_in, card_a_in = 3, 4
    else:
        for c in clips:
            cmd += ["-ss", f"{c.src_in:.3f}", "-t", f"{c.duration + 0.2:.3f}", *t, "-i", video]
        cmd += ["-ss", f"{win.start:.3f}", "-t", f"{D + 0.2:.3f}", *t, "-i", video,
                "-f", "lavfi", "-t", f"{CARD_S:.3f}", "-i", sfx]
        n = len(clips)
        for k, c in enumerate(clips):
            cx = c.crop.cx if c.crop.mode in ("face", "multi") else 0.5
            cw, ch, x, y = crop_box(bw, bh, cx, OUT_W, OUT_H)
            xe = x_expr(c.crop.keys if c.crop.mode == "face" else [], bw, bh, OUT_W, OUT_H, x)
            parts.append(f"[{k + 2}:v]setpts=PTS-STARTPTS,fps=30,trim=duration={c.duration:.3f},setpts=PTS-STARTPTS{pre},"
                         f"crop={cw}:{ch}:{xe}:{y},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1,format=yuv420p[v{k}]")
        parts.append("".join(f"[v{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0[body]")
        a_in, card_a_in = n + 2, n + 3

    parts.append(f"[1:v]format=rgba,setpts=PTS-STARTPTS[bd];"
                 f"[body][bd]overlay=0:0:shortest=1,ass={_q(ass_path)}:fontsdir={_q(FONTS_DIR)},format=yuv420p[clipv]")
    parts.append(f"[0:v]setpts=PTS-STARTPTS,scale={OUT_W}:{OUT_H},setsar=1,format=yuv420p[cardv]")
    fmt = "aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS"
    parts.append(f"[{a_in}:a]{fmt},atrim=duration={D:.3f},afade=t=in:d=0.1,afade=t=out:st={max(0.0, D - 0.4):.3f}:d=0.4[clipa]")
    parts.append(f"[{card_a_in}:a]{fmt},afade=t=in:d=0.03,afade=t=out:st={max(0.0, CARD_S - 0.10):.3f}:d=0.10[carda]")
    parts.append("[cardv][carda][clipv][clipa]concat=n=2:v=1:a=1[vout][aout]")
    return cmd + ["-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]"]


def _seg_stage(i: int):
    """Dựng đoạn hạng i: thẻ đếm ngược + SFX + đoạn có huy hiệu & popup nốt đỉnh."""
    def run(ctx: Ctx) -> dict | None:
        from ..config import run_with_encoder_fallback

        rk = ctx.results["rank_peaks"]
        if i > len(rk["peaks"]):
            return None
        peak, win = rk["peaks"][i - 1], rk["wins"][i - 1]
        total = len(rk["peaks"])
        clips = ctx.results[f"clip_{i}"]["clips"]
        src = ctx.results["audio_analysis"].source
        out_dir = _out_dir(ctx)
        with trace.current().stage("9_dung_doan"):
            card_png, badge_png = out_dir / f"card_{i}.png", out_dir / f"badge_{i}.png"
            countdown.card(i, total, peak.name, OUT_W, OUT_H).save(card_png)
            countdown.badge(i, total, peak.name, OUT_W, OUT_H).save(badge_png)
            ass_path = _seg_ass(src, i, peak, win, out_dir / f"seg_{i}.ass")
            cmd = _seg_cmd(ctx, i, total, clips, win, card_png, badge_png, ass_path)
            out = out_dir / f"seg_{i}.mp4"
            D = CARD_S + win.duration

            def full_cmd(enc, tmp_out):
                return cmd + enc + ["-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                                    "-t", f"{D:.3f}", str(tmp_out)]

            run_with_encoder_fallback(full_cmd, out)
        return {"path": out, "duration": D}

    run.__name__ = f"seg_{i}"
    return run


def _ffmpeg(cmd: list[str]) -> None:
    from ..media import run

    run(cmd)


def _probe(path: Path) -> dict:
    """Thông số mã hoá của một đoạn (hình + tiếng) để biết ghép copy có an toàn không."""
    from ..media import run

    info = json.loads(run(["ffprobe", "-v", "error", "-show_entries",
                           "stream=codec_type,codec_name,profile,pix_fmt,width,height,r_frame_rate,sample_rate,channels",
                           "-of", "json", str(path)]).stdout)
    return {s["codec_type"]: {k: v for k, v in s.items() if k != "codec_type"} for s in info.get("streams", [])}


def _q_concat(p: Path) -> str:
    return p.resolve().as_posix().replace("'", "'\\''")


def concat_stage(ctx: Ctx) -> dict:
    rk = ctx.results["rank_peaks"]
    n = len(rk["peaks"])
    segs = [ctx.results[f"seg_{i}"] for i in range(n, 0, -1)]  # #N ... #1
    out_dir = _out_dir(ctx)
    lst = out_dir / "concat.txt"
    lst.write_text("".join(f"file '{_q_concat(Path(s['path']))}'\n" for s in segs), encoding="utf-8")
    out = out_dir / "video.mp4"
    tmp = out.with_name(".video.part.mp4")
    total = round(sum(s["duration"] for s in segs), 3)
    with trace.current().stage("10_ghep_dem_nguoc"):
        try:
            try:
                probes = [_probe(Path(s["path"])) for s in segs]
                same = all(p == probes[0] for p in probes) and bool(probes[0].get("video"))
            except Exception:  # noqa: BLE001  ffprobe/JSON/thiếu luồng: không chắc ghép copy an toàn -> mã hoá lại
                same = False
            if not same:
                console.print("[yellow]Các đoạn khác thông số mã hoá: ghép bằng mã hoá lại x264[/]")
            from ..config import x264_args

            vcodec = ["-c:v", "copy"] if same else [*x264_args(), "-pix_fmt", "yuv420p", "-r", "30"]
            _ffmpeg(["ffmpeg", "-y", "-v", "error", *_thread_args(), "-f", "concat", "-safe", "0", "-i", str(lst),
                     *vcodec, "-t", f"{total:.3f}", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000", "-c:a", "aac",
                     "-b:a", "192k", "-movflags", "+faststart", str(tmp)])
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
    return {"video": out, "duration": total}


def voiceover_stage(ctx: Ctx) -> dict:
    return _audio_opts.run_voiceover(ctx, max_s=12.0, out_dir=_out_dir(ctx))


def audio_final_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    video = ctx.results["concat"]["video"]
    return _audio_opts.run_audio_final(ctx, video, seed=src.fp or src.title)


def qa_stage(ctx: Ctx) -> dict:
    cc, rk = ctx.results["concat"], ctx.results["rank_peaks"]
    af = ctx.results["audio_final"]
    out, out_dir = af["video"], _out_dir(ctx)
    tr = trace.current()
    with tr.stage("11_qa_bia"):
        last = sum(ctx.results[f"seg_{i}"]["duration"] for i in range(len(rk["peaks"]), 1, -1))
        extract_cover(out, min(cc["duration"] - 0.5, last + CARD_S + 1.0), out_dir / "cover.jpg")
        report = qa.check(out, cc["duration"])
    (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if af.get("disclosure"):
        tts.append_disclosure(out_dir / "caption.txt")
    (out_dir / "debug.json").write_text(json.dumps({
        "peaks": [{"rank": i + 1, "note": p.name, "start": round(p.start, 2), "hold": round(p.hold, 2)}
                  for i, p in enumerate(rk["peaks"])],
        "windows": [[w.start, w.end] for w in rk["wins"]], "warnings": rk["warnings"],
        "timings": dict(tr.timings)}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"report": report}


def build_graph(opts: Opts) -> Graph:
    c4 = engine.cpu(4)
    n = opts.count
    stages = [
        *engine.index_graph(),
        Stage("vocals", notcao.vocals_stage, deps=("ingest",), res=notcao.vocals_res,
              cpu_fallback=engine.cpu_variant(notcao.vocals_stage), cpu_res=c4),
        Stage("pitch_scan", pitch_stage, deps=("vocals",), res=notcao.pitch_scan_res,
              cpu_fallback=engine.cpu_variant(pitch_stage), cpu_res=c4),
        Stage("rank_peaks", rank_stage, deps=("audio_analysis", "pitch_scan")),
        Stage("voiceover", voiceover_stage, deps=("rank_peaks",), res=Res(net=1)),
    ]
    for i in range(1, n + 1):
        stages += [Stage(f"clip_{i}", _clip_stage(i), deps=("rank_peaks",), res=c4),
                   Stage(f"seg_{i}", _seg_stage(i), deps=(f"clip_{i}",), res=engine.render_res(parallel=min(n, 3)))]
    stages += [Stage("concat", concat_stage, deps=tuple(f"seg_{i}" for i in range(1, n + 1)), res=c4),
               Stage("audio_final", audio_final_stage, deps=("concat", "voiceover"), res=engine.cpu(2)),
               Stage("qa", qa_stage, deps=("audio_final",))]
    return Graph(stages)


def result(ctx: Ctx, tracer) -> dict:
    rk = ctx.results["rank_peaks"]
    res = {"video": str(ctx.results["audio_final"]["video"]), "qa": ctx.results["qa"]["report"],
           "timings": dict(tracer.timings),
           "peaks": [{"rank": i + 1, "note": p.name, "start": round(p.start, 2)} for i, p in enumerate(rk["peaks"])],
           "warnings": list(rk["warnings"])}
    return _audio_opts.apply_audio_result(res, ctx)


def job_title(res: dict) -> str:
    return Path(res["video"]).parent.name

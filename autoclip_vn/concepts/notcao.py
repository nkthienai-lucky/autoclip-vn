"""Concept ĐO NỐT CAO: video (nửa trên, crop bám ca sĩ) + panel đồ thị cao độ trực tiếp (nửa dưới).

DAG: ingest -> [audio_analysis ∥ vocals -> pitch_scan] -> pick_window -> [shots_faces ∥ lyrics ∥ panel]
     -> copy_llm -> subtitles_gfx -> render -> qa.
Tên giai đoạn của Tracer giữ nguyên như trước (5_tach_giong, 6_do_cao_do, 7_chon_doan, 7b_do_lai_chinh_xac, …).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.markup import escape

from .. import aspects, audiomix, editing, engine, notcao_edit, qa, settings, subtitles, trace, tts
from ..analysis.lyrics import words_from_json3
from ..analysis.notes import NoteEvent, grid_range, hz_to_midi, median_smooth, note_name, sustained_notes, voice_stats
from ..analysis.vocals import _pitch_cache_name, compute_pitch, mix_wav, separate_vocals
from ..config import FONTS_DIR, torch_device
from ..graph import Ctx, Graph, Stage
from ..highnote import (HNOptions, TOP_H, _copy, _in_threads, _input_args, build_ass, pick_window, top_overlay)
from ..llm import parse_title
from ..media import extract_wav
from ..pipeline import slug
from ..pitch_panel import PH, PW, PanelData, render_panel
from ..render import _q, _thread_args, crop_box, extract_cover, x_expr
from ..res import Res
from ..subtitles import _CONTROL, sentence_groups, words_to_lines
from . import _audio_opts

console = Console()
VOCALS_VERSION = 1
PITCH_VERSION = 5
_REAL_COMPUTE_PITCH = compute_pitch


def make_opts(raw: dict) -> HNOptions:
    return engine._opts(HNOptions, raw)


def _fast_scan() -> bool:
    return settings.load()["pitch_scan"] == "mix"  # CPU: quét trên bản trộn, chỉ tách giọng đoạn đã chọn


def _out_dir(ctx: Ctx) -> Path:
    src = ctx.results["audio_analysis"].source
    d = Path(ctx.opts.out_dir) / f"notcao_{slug(src.title)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------- cache ----------
def _link_into(src: Path, tmp: Path) -> None:
    engine.link_or_copy(src, tmp)


def _vocals(ctx: Ctx, video: Path, work: Path) -> tuple[Path, bool]:
    """Giọng đã tách (qua Store) hoặc bản trộn khi quét nhanh. Trả (đường dẫn, đã có sẵn trong cache)."""
    if _fast_scan():
        console.print("[cyan]Chế độ quét nhanh[/]: quét trên bản trộn, tách giọng sau.")
        return mix_wav(video, work), False

    def build(tmp: Path) -> bool:
        leg = engine.legacy_file(ctx, "vocals.wav")
        if leg is not None:
            _link_into(leg, tmp)
            return False
        _link_into(separate_vocals(video, work), tmp)  # ghi work/vocals.wav (cache cũ) rồi hardlink vào kho
        return True

    return engine.cached_build(ctx, "vocals", VOCALS_VERSION, {"model": "htdemucs"}, "vocals.wav", build)


def vocals_stage(ctx: Ctx) -> Path:
    info, work = ctx.results["ingest"]
    with trace.current().stage("5_tach_giong"):
        p, hit = _vocals(ctx, Path(info.video_path), work)
    if hit:
        engine.mark_cached(ctx, "vocals")
    return p


def vocals_res(ctx: Ctx) -> Res:
    if _fast_scan() or engine.have(ctx, "vocals", VOCALS_VERSION, {"model": "htdemucs"}, "vocals.wav", "vocals.wav"):
        return engine.cpu(1)
    return Res(gpu_mb=2500) if torch_device() == "cuda" else engine.cpu(8)  # HPSS đa luồng (fastdsp.harmonic)


def _pitch(ctx: Ctx, vocals, model: str, start: float, duration: float | None, tag_prefix: str,
           src_tag: str) -> tuple[np.ndarray, np.ndarray, bool]:
    inputs = {"model": model, "start": engine.f3(start), "duration": engine.f3(duration), "src": src_tag}

    def build(tmp: Path) -> bool:
        voc_p = vocals() if callable(vocals) else vocals
        mix_arg = None
        if src_tag != "mix" and compute_pitch is _REAL_COMPUTE_PITCH:
            mix_p = ctx.work / "mix44k.wav" if ctx.work else Path(voc_p).parent / "mix44k.wav"
            if not mix_p.is_file() and ctx.results.get("ingest") and ctx.work:
                mix_p = mix_wav(Path(ctx.results["ingest"][0].video_path), ctx.work)
            if mix_p.is_file():
                mix_arg = mix_p
        if mix_arg is not None and compute_pitch is _REAL_COMPUTE_PITCH:
            t, f0, conf = compute_pitch(voc_p, model, start, duration, mix=mix_arg)
        else:
            t, f0, conf = compute_pitch(voc_p, model, start, duration)
        np.savez_compressed(tmp, t=t, f0=f0, conf=conf)
        return True

    p, hit = engine.cached_build(ctx, "pitch", PITCH_VERSION, inputs, "pitch.npz", build)
    with np.load(p) as d:
        return d["t"], d["f0"], hit


def _pitch_have(ctx: Ctx, model: str, start: float, duration: float | None, tag_prefix: str, src_tag: str) -> bool:
    inputs = {"model": model, "start": engine.f3(start), "duration": engine.f3(duration), "src": src_tag}
    return engine.have(ctx, "pitch", PITCH_VERSION, inputs, "pitch.npz")


def _scan(ctx: Ctx, vocals) -> tuple[np.ndarray, np.ndarray, bool]:
    fast = _fast_scan()
    return _pitch(ctx, vocals, "tiny", 0.0, None, "mix_" if fast else "", "mix" if fast else "vocals")


def pitch_scan_stage(ctx: Ctx):
    vocals = ctx.results["vocals"]
    with trace.current().stage("6_do_cao_do"):
        ts, f0, hit = _scan(ctx, vocals)
    if hit:
        engine.mark_cached(ctx, "pitch_scan")
    return ts, f0


def pitch_for(ctx: Ctx, source) -> tuple[np.ndarray, np.ndarray]:
    """(times, midi đã làm mượt) của cả bài cho `source` (SourceInfo đã nạp trong ctx). Dùng lại giọng đã tách
    trong ctx.results["vocals"] nếu có, nếu không tự tách; cùng khoá cache như concept notcao."""
    vocals = ctx.results.get("vocals")
    if vocals is None:
        with trace.current().stage("5_tach_giong"):
            vocals, hit = _vocals(ctx, Path(source.video_path), ctx.work)
        if hit:
            engine.mark_cached(ctx, "vocals")
    with trace.current().stage("6_do_cao_do"):
        ts, f0, hit = _scan(ctx, vocals)
    if hit:
        engine.mark_cached(ctx, "pitch_scan")
    return ts, median_smooth(hz_to_midi(f0), 5)


def pitch_scan_res(ctx: Ctx) -> Res:
    fast = _fast_scan()
    if _pitch_have(ctx, "tiny", 0.0, None, "mix_" if fast else "", "mix" if fast else "vocals"):
        return engine.cpu(1)
    return Res(gpu_mb=900) if torch_device() == "cuda" else engine.cpu(4)


# ---------- chọn đoạn + đo lại ----------
def _choose(ctx: Ctx) -> dict:
    """Bước 7_chon_doan: từ cao độ quét cả bài chọn nốt đỉnh và đoạn dẫn tới nó (thuần, rẻ)."""
    opts: HNOptions = ctx.opts
    src = ctx.results["audio_analysis"].source
    ts, f0 = ctx.results["pitch_scan"]
    midi = median_smooth(hz_to_midi(f0), 5)
    events = sustained_notes(ts, midi)
    stats = voice_stats(events)
    if stats.peak is None:
        raise RuntimeError("Không tìm thấy nốt được giữ nào — nguồn có giọng hát không?")
    # Cần đoạn dẫn: chỉ xét nốt bắt đầu sau >= 15s (hoặc 60% pre_roll) để clip có cao trào.
    lead = max(15.0, opts.pre_roll * 0.75)
    late = voice_stats([e for e in events if e.start >= lead])
    pk = late.peak or stats.peak
    groups = sentence_groups(words_from_json3(Path(src.subtitle_path), 0, src.duration)) if src.subtitle_path else []
    win = pick_window(pk, src.duration, opts.duration, opts.pre_roll, [g[0].start for g in groups], events=events)
    return {"pk": pk, "win": win, "stats": stats}


def _refine_args(win, fast: bool) -> tuple[float, float | None, str, str]:
    """(start, duration, tag_prefix, src_tag) của lần đo lại trong đoạn."""
    if fast:  # quét nhanh: đo trên giọng đã tách riêng cho đoạn (thời gian tính từ 0)
        return 0.0, None, f"w{win.start:.2f}_{win.duration:.2f}_", f"w{engine.f3(win.start)}_{engine.f3(win.duration)}"
    return win.start, win.duration, "", "vocals"


def _refine_model(ctx: Ctx, win, fast: bool) -> str:
    """GPU: CREPE full. CPU: tiny (full chậm ~7x) trừ khi kết quả 'full' của đoạn này đã có sẵn trong cache."""
    if torch_device() == "cuda":
        return "full"
    start, dur, prefix, src_tag = _refine_args(win, fast)
    return "full" if _pitch_have(ctx, "full", start, dur, prefix, src_tag) else "tiny"


def pick_window_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    video = Path(src.video_path)
    work = ctx.work
    vocals = ctx.results["vocals"]
    fast_scan = _fast_scan()
    tr = trace.current()
    with tr.stage("7_chon_doan"):
        ch = _choose(ctx)
        pk, win, stats = ch["pk"], ch["win"], ch["stats"]
        console.print(f"[green]Nốt cao nhất:[/] {pk.name} tại {pk.start:.1f}s, giữ {pk.hold:.2f}s")
        console.print(f"[green]Đoạn:[/] {win.start:.2f}s → {win.end:.2f}s")

    with tr.stage("7b_do_lai_chinh_xac"):
        # Đo lại chính xác trong đoạn đã chọn, tìm lại đỉnh trong đoạn.
        fine_model = _refine_model(ctx, win, fast_scan)
        start, dur, prefix, src_tag = _refine_args(win, fast_scan)
        if fast_scan:
            def lyr_src(win=win):
                return _window_vocals(ctx, video, work, win)

            ts, f0, hit = _pitch(ctx, lyr_src, fine_model, start, dur, prefix, src_tag)
            ts = ts + win.start
            lyr_off = 0.0
        else:
            lyr_src = lambda: vocals  # noqa: E731
            ts, f0, hit = _pitch(ctx, vocals, fine_model, start, dur, prefix, src_tag)
            lyr_off = win.start
        midi = median_smooth(hz_to_midi(f0), 5)
        events = sustained_notes(ts, midi)
        fine = voice_stats([e for e in events if e.start >= win.start + 4])
        if fine.peak is not None and abs(fine.peak.midi - pk.midi) <= 1.5:
            pk = fine.peak
        console.print(f"[green]Đỉnh (đo lại):[/] {pk.name} tại {pk.start:.1f}s, giữ {pk.hold:.2f}s")
    if hit:
        engine.mark_cached(ctx, "pick_window")
    return {"win": win, "pk": pk, "ts": ts, "midi": midi, "events": events, "stats": stats,
            "lyr_src": lyr_src, "lyr_off": lyr_off}


def _window_vocals(ctx: Ctx, video: Path, work: Path, win) -> Path:
    inputs = {"model": "htdemucs", "start": engine.f3(win.start), "duration": engine.f3(win.duration)}
    name = f"vocals_{win.start:.2f}_{win.duration:.2f}.wav"

    def build(tmp: Path) -> bool:
        leg = engine.legacy_file(ctx, name)
        if leg is not None:
            _link_into(leg, tmp)
            return False
        _link_into(separate_vocals(video, work, win.start, win.duration), tmp)
        return True

    p, _ = engine.cached_build(ctx, "vocals_win", VOCALS_VERSION, inputs, "vocals.wav", build)
    return p


def pick_window_res(ctx: Ctx) -> Res:
    """Đo lại cần GPU (CREPE full; thêm Demucs khi quét nhanh) trừ khi kết quả 'full' của đoạn đã có trong cache."""
    fast = _fast_scan()
    win = _choose(ctx)["win"]
    start, dur, prefix, src_tag = _refine_args(win, fast)
    if _pitch_have(ctx, "full", start, dur, prefix, src_tag):
        return engine.cpu(1)
    if torch_device() != "cuda":
        return engine.cpu(4)
    return Res(gpu_mb=2500 if fast else 900)


# ---------- dữ liệu panel / sự thật đo được ----------
def _window_data(ctx: Ctx) -> dict:
    pw = ctx.results["pick_window"]
    win, pk, ts, midi, events, stats = pw["win"], pw["pk"], pw["ts"], pw["midi"], pw["events"], pw["stats"]
    a, b = np.searchsorted(ts, [win.start, win.end])
    pt, pm = ts[a:b] - win.start, midi[a:b]
    ev = [NoteEvent(e.start - win.start, e.end - win.start, e.midi) for e in events
          if win.start <= e.start and e.end <= win.end]
    pk_out = NoteEvent(pk.start - win.start, pk.end - win.start, pk.midi)
    seg_stats = voice_stats(ev) if ev else stats
    lo = min(seg_stats.low or pk.midi - 12, float(np.nanpercentile(pm, 3)) if np.any(~np.isnan(pm)) else pk.midi - 12)
    y_lo, y_hi = grid_range(lo, pk.midi, pad=2.5)
    return {"pt": pt, "pm": pm, "ev": ev, "pk_out": pk_out, "seg_stats": seg_stats, "y_lo": y_lo, "y_hi": y_hi}


def _render_panel(ctx: Ctx, song: str, artist: str) -> Path:
    wd, win = _window_data(ctx), ctx.results["pick_window"]["win"]
    return render_panel(PanelData(times=wd["pt"], midi=wd["pm"], events=wd["ev"], peak=wd["pk_out"], y_lo=wd["y_lo"],
                                  y_hi=wd["y_hi"], song=song, artist=artist, duration=win.duration),
                        _out_dir(ctx) / "panel.mp4")


def panel_stage(ctx: Ctx) -> dict:
    """Dựng panel song song với lời/LLM bằng tên bài/ca sĩ suy từ tiêu đề; bước render dựng lại nếu LLM đổi tên."""
    src = ctx.results["audio_analysis"].source
    song, artist = parse_title(src.title, src.uploader)
    with trace.current().stage("10_ve_panel"):
        path = _render_panel(ctx, song, artist)
    return {"path": path, "song": song, "artist": artist}


def shots_faces_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    win = ctx.results["pick_window"]["win"]
    with trace.current().stage("8_cat_canh_tim_mat"):
        clips, dbg, hit = engine.plan_clips_cached(ctx, Path(src.video_path), win, src.content_box)
    if hit:
        engine.mark_cached(ctx, "shots_faces")
    return {"clips": clips, "debug": dbg}


# ---------- lời ----------
def _subs_fp(src) -> str:
    return engine.file_fp(src.subtitle_path)


def lyrics_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    pw = ctx.results["pick_window"]
    win = pw["win"]
    hit = True
    with trace.current().stage("9_llm"):
        words = words_from_json3(Path(src.subtitle_path), win.start, win.end) if src.subtitle_path else []
        lyric_src = "youtube" if words else "none"
        if not words:
            # Không có phụ đề: nhận lời trên giọng đã tách (sạch hơn bản trộn).
            def wav() -> Path:
                wv = ctx.work / f"voc_{win.start:.2f}_{win.end:.2f}.wav"
                if not wv.exists():
                    extract_wav(pw["lyr_src"](), wv, sr=16000, start=pw["lyr_off"], duration=win.duration)
                return wv

            console.print("[cyan]Nhận lời (faster-whisper trên giọng đã tách)…[/]")
            words, hit = engine.whisper_cached(ctx, win, wav, None, _subs_fp(src), "vocals")
            lyric_src = "whisper" if words else "none"
        lines = words_to_lines(words)
        console.print(f"[green]Lời:[/] {len(lines)} câu ({lyric_src})")
    if hit:
        engine.mark_cached(ctx, "lyrics")
    return {"lines": lines, "lyric_src": lyric_src}


def lyrics_res(ctx: Ctx) -> Res:
    src = ctx.results["audio_analysis"].source
    win = ctx.results["pick_window"]["win"]
    if src.subtitle_path and words_from_json3(Path(src.subtitle_path), win.start, win.end):
        return engine.cpu(1)
    args = (ctx, [win], None, True, None, "vocals", _subs_fp(src))
    if not engine.lyrics_todo(*args):
        return engine.cpu(1)
    base = engine.lyrics_res(*args)
    # Quét nhanh: giọng của đoạn được tách LƯỜI (Demucs) ngay trong bước này -> lease phải đủ cho Demucs nếu chưa có cache.
    if _fast_scan() and not engine.have(
            ctx, "vocals_win", VOCALS_VERSION,
            {"model": "htdemucs", "start": engine.f3(win.start), "duration": engine.f3(win.duration)},
            "vocals.wav", f"vocals_{win.start:.2f}_{win.duration:.2f}.wav"):
        if torch_device() == "cuda":
            return Res(gpu_mb=max(base.gpu_mb, 2500), net=base.net, cpu_threads=base.cpu_threads)
        return Res(net=base.net, cpu_threads=max(base.cpu_threads, engine.cpu(4).cpu_threads))
    return base


def copy_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    pw = ctx.results["pick_window"]
    pk, wd = pw["pk"], _window_data(ctx)
    pk_out, seg_stats = wd["pk_out"], wd["seg_stats"]
    lines = ctx.results["lyrics"]["lines"]
    with trace.current().stage("9_llm"):
        peak_line = next((l.text for l in lines if l.start <= pk_out.start + 0.3 <= l.end + 0.5), "")
        facts = {"peak": pk.name, "peak_hold": f"{pk.hold:.1f}", "peak_line": peak_line,
                 "low": note_name(seg_stats.low) if seg_stats.low else "?",
                 "octaves": f"{(pk.midi - (seg_stats.low or pk.midi)) / 12:.1f}"}
        copy = _copy(src.title, src.uploader, facts)
        console.print(f"[green]Hook:[/] {copy['hook']}  | callout: {copy['callout']}  [dim]({copy['source']})[/]")
    return {"copy": copy, "facts": facts}


def translate_subs_stage(ctx: Ctx) -> dict:
    return _audio_opts.run_translate(ctx, ctx.results["lyrics"]["lines"])


def voiceover_stage(ctx: Ctx) -> dict:
    copy = ctx.results["copy_llm"]["copy"]
    return _audio_opts.run_voiceover(ctx, (copy["hook"], ""), max_s=12.0, out_dir=_out_dir(ctx))


def subtitles_gfx_stage(ctx: Ctx) -> dict:
    opts: HNOptions = ctx.opts
    pw = ctx.results["pick_window"]
    pk_out = _window_data(ctx)["pk_out"]
    copy = ctx.results["copy_llm"]["copy"]
    tr_sub = ctx.results["translate_subs"]
    lines = ctx.results["lyrics"]["lines"]
    tracks = tr_sub.get("tracks") or {}
    burn_lang = tr_sub.get("burn_lang") or ""
    warns = list(tr_sub.get("warnings") or [])
    if burn_lang and burn_lang in tracks:
        use_lines = tracks[burn_lang]
    else:
        if burn_lang:
            warns.append(f"Không có track phụ đề '{burn_lang}', dùng ngôn ngữ gốc")
        use_lines = lines
    with trace.current().stage("11_render"):
        out_dir = _out_dir(ctx)
        ov = top_overlay(opts.brand, out_dir / "top.png")
        ass = build_ass(copy["hook"], pw["pk"].name, copy["callout"], pk_out.start, use_lines, out_dir / "subs.ass")
        sub_tracks: list[dict] = []
        if tracks:
            if lines:
                subtitles.write_srt(lines, out_dir / "subs.vi.srt")
            modes = tr_sub.get("modes") or {}
            for lang, tlines in tracks.items():
                srt = out_dir / f"subs.{lang}.srt"
                subtitles.write_srt(tlines, srt)
                sub_tracks.append({"lang": lang, "file": srt.name, "burned": burn_lang == lang,
                                   "mode": modes.get(lang, "batch")})
    return {"ov": ov, "ass": ass, "out_dir": out_dir, "subtitle_tracks": sub_tracks, "warnings": warns}


@dataclass
class Composition:
    """Mọi thứ để ghép một video Đo nốt cao (dùng chung cho concept và dựng lại sau chỉnh tay)."""
    video: Path
    src_w: int
    src_h: int
    content_box: tuple[int, int, int, int] | None
    clips: list
    panel: Path
    overlay: Path
    ass: Path
    win_start: float
    duration: float
    out: Path


def _is_contiguous(clips: list, win_start: float, duration: float) -> bool:
    """True khi chuỗi clip phủ liên tục cửa sổ trình diễn để decode một mạch mượt mà."""
    if not clips:
        return False
    if abs(clips[0].src_in - win_start) > 0.15:
        return False
    if abs(sum(c.duration for c in clips) - duration) > 0.25:
        return False
    return all(abs(clips[i].src_in - clips[i - 1].src_out) <= 0.15 for i in range(1, len(clips)))


def _smooth_track(clips: list, min_dt: float = 0.45, min_dx: float = 0.015) -> list[tuple[float, float]]:
    """Gom keyframe bám ca sĩ xuyên suốt các cảnh và lọc rung lắc vi mô để lia máy mượt."""
    raw: list[tuple[float, float]] = []
    t0 = clips[0].src_in
    for c in clips:
        off = max(0.0, c.src_in - t0)
        if c.crop.mode == "face" and c.crop.keys:
            for tk, cx in c.crop.keys:
                raw.append((off + float(tk), float(cx)))
        else:
            cx = float(c.crop.cx) if c.crop.mode in ("face", "multi") else 0.5
            raw.append((off, cx))
    if not raw:
        return [(0.0, 0.5)]
    out = [raw[0]]
    for t, cx in raw[1:]:
        pt, pcx = out[-1]
        if t - pt >= min_dt and abs(cx - pcx) >= min_dx:
            out.append((t, cx))
    return out


def compose(job: Composition, aspect: aspects.Aspect | None = None) -> Path:
    """Ghép: video liên tục (hoặc nối nhiều đoạn khi không liền mạch) + panel (co đều) -> lớp phủ -> chữ."""
    from ..config import run_with_encoder_fallback

    a = aspect or aspects.ASPECTS["9:16"]
    g = a.notcao
    v, p = g.video, g.panel
    clips, D = job.clips, job.duration
    bx, by, bw, bh = job.content_box or (0, 0, job.src_w, job.src_h)
    pre = f",crop={bw}:{bh}:{bx}:{by}" if (bw, bh) != (job.src_w, job.src_h) else ""
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", *_thread_args()]
    parts: list[str] = []

    if _is_contiguous(clips, job.win_start, D):
        t = _in_threads()
        cmd += ["-ss", f"{clips[0].src_in:.3f}", "-t", f"{D + 0.2:.3f}", *t, "-i", str(job.video),
                *t, "-i", str(job.panel), "-loop", "1", "-framerate", "30", "-t", f"{D:.3f}", *t, "-i", str(job.overlay),
                "-ss", f"{job.win_start:.3f}", "-t", f"{D + 0.2:.3f}", *t, "-i", str(job.video)]
        keys = _smooth_track(clips)
        cw, ch, x0, y0 = crop_box(bw, bh, keys[0][1], v.w, v.h)
        xe = x_expr(keys, bw, bh, v.w, v.h, x0, ease=0.85)
        parts.append(f"[0:v]setpts=PTS-STARTPTS,fps=30,trim=duration={D:.3f},setpts=PTS-STARTPTS{pre},"
                     f"crop={cw}:{ch}:{xe}:{y0},scale={v.w}:{v.h}:flags=lanczos,setsar=1,format=yuv420p[top]")
        p_idx, ov_idx, a_idx = 1, 2, 3
    else:
        cmd += _input_args(clips, job.video, job.panel, job.overlay, job.win_start, D)
        n = len(clips)
        for i, c in enumerate(clips):
            cx = c.crop.cx if c.crop.mode in ("face", "multi") else 0.5
            cw, ch, x, y = crop_box(bw, bh, cx, v.w, v.h)
            xe = x_expr(c.crop.keys if c.crop.mode == "face" else [], bw, bh, v.w, v.h, x, ease=0.75)
            parts.append(f"[{i}:v]setpts=PTS-STARTPTS,fps=30,trim=duration={c.duration:.3f},setpts=PTS-STARTPTS{pre},"
                         f"crop={cw}:{ch}:{xe}:{y},scale={v.w}:{v.h}:flags=lanczos,setsar=1,format=yuv420p[v{i}]")
        parts.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[top]")
        p_idx, ov_idx, a_idx = n, n + 1, n + 2

    scale = "" if (p.w, p.h) == (PW, PH) else f",scale={p.w}:{p.h}:flags=lanczos,setsar=1"
    parts.append(f"[{p_idx}:v]setpts=PTS-STARTPTS{scale},format=yuv420p[pn]")
    if (v.x, v.y, p.x, p.y) == (0, 0, 0, v.h) and v.w == p.w == a.w and v.h + p.h == a.h:  # video trên, panel dưới
        parts.append("[top][pn]vstack=inputs=2:shortest=1[st]")
    else:
        color = "0x%02x%02x%02x" % g.bg
        parts.append(f"color=c={color}:s={a.w}x{a.h}:r=30:d={D:.3f},format=yuv420p,setsar=1[bg]")
        parts.append(f"[bg][top]overlay={v.x}:{v.y}:shortest=1[bt]")
        parts.append(f"[bt][pn]overlay={p.x}:{p.y}:shortest=1[st]")
    parts.append(f"[st][{ov_idx}:v]overlay=0:0:shortest=1[so]")
    parts.append(f"[so]ass={_q(job.ass)}:fontsdir={_q(FONTS_DIR)}[vout]")
    parts.append(f"[{a_idx}:a]asetpts=PTS-STARTPTS,atrim=duration={D:.3f},afade=t=in:d=0.15,"
                 f"afade=t=out:st={D - 0.8:.3f}:d=0.8,loudnorm=I=-14:TP=-1.5:LRA=11,"
                 f"alimiter=limit=0.85:attack=3:release=50,aresample=48000[aout]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]"]

    def full_cmd(enc, tmp_out):
        return cmd + enc + ["-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "192k", "-t", f"{D:.3f}",
                            "-movflags", "+faststart", str(tmp_out)]

    run_with_encoder_fallback(full_cmd, job.out)
    return job.out


def render_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    win = ctx.results["pick_window"]["win"]
    clips = ctx.results["shots_faces"]["clips"]
    pn, copy = ctx.results["panel"], ctx.results["copy_llm"]["copy"]
    g = ctx.results["subtitles_gfx"]
    out_dir = g["out_dir"]
    tr = trace.current()
    panel = pn["path"]
    if (copy["song"], copy["artist"]) != (pn["song"], pn["artist"]):  # LLM đặt tên khác tiêu đề: vẽ lại cho đúng chữ
        with tr.stage("10_ve_panel"):
            panel = _render_panel(ctx, copy["song"], copy["artist"])
    with tr.stage("11_render"):
        out = compose(Composition(video=Path(src.video_path), src_w=src.width, src_h=src.height,
                                  content_box=src.content_box, clips=clips, panel=panel, overlay=g["ov"],
                                  ass=g["ass"], win_start=win.start, duration=win.duration,
                                  out=out_dir / "video.mp4"), aspects.ASPECTS["9:16"])
    return {"video": out, "panel": panel}


# ---------- dữ liệu chỉnh tay ----------
def _edit_artifact(ctx: Ctx) -> notcao_edit.NotcaoEdit:
    src = ctx.results["audio_analysis"].source
    pw, copy = ctx.results["pick_window"], ctx.results["copy_llm"]["copy"]
    win = pw["win"]
    scan_ts, scan_f0 = ctx.results["pitch_scan"]
    series = notcao_edit.merge_series(scan_ts, median_smooth(hz_to_midi(scan_f0), 5), pw["ts"], pw["midi"])

    def text(key: str, n: int) -> str:  # chữ từ LLM: kiểu/độ dài tuỳ ý
        return str(copy.get(key) or "").replace("\x00", "")[:n]

    def one_line(s: str, n: int) -> str:  # tên bài/ca sĩ/kênh vẽ một dòng
        return _CONTROL.sub(" ", s).strip()[:n]

    tags = copy.get("hashtags")
    tags = tags if isinstance(tags, list) else str(tags or "").split()
    lines, _ = editing._fit_cues(
        [{"text": l.text[:editing.MAX_CUE_CHARS], "start": max(0.0, l.start), "end": l.end}
         for l in ctx.results["lyrics"]["lines"]][:editing.MAX_CUES], win.duration, strict=False)
    window = notcao_edit.Span(start=win.start, end=win.end)
    return notcao_edit.NotcaoEdit(
        source=notcao_edit.Source(path=os.path.abspath(src.video_path), fp=ctx.source_fp, width=src.width,
                                  height=src.height, content_box=src.content_box, title=src.title,
                                  uploader=src.uploader),
        window=window, origin=window, series=notcao_edit.Series(**series),
        events=notcao_edit.artifact_events(pw["events"], pw["pk"], win),
        copy=notcao_edit.Copy(
            song=one_line(text("song", editing.MAX_TITLE_CHARS), editing.MAX_TITLE_CHARS),
            artist=one_line(text("artist", editing.MAX_TITLE_CHARS), editing.MAX_TITLE_CHARS),
            hook=text("hook", editing.MAX_HOOK_CHARS), callout=text("callout", notcao_edit.MAX_CALLOUT_CHARS),
            caption=text("caption", editing.MAX_CAPTION_CHARS),
            hashtags=[str(t)[:editing.MAX_HASHTAG_CHARS] for t in tags][:editing.MAX_HASHTAGS]),
        brand=one_line(ctx.opts.brand, editing.MAX_BRAND_CHARS), lines=lines)


def _write_edit_artifact(ctx: Ctx, out_dir: Path) -> None:
    """Ghi notcao_edit.json và nạp panel vừa dùng vào kho (đổi chữ sau này không phải vẽ lại). Lỗi ở đây không
    làm hỏng video đã dựng: chỉ mất khả năng chỉnh tay."""
    try:
        notcao_edit.path_of(out_dir).unlink(missing_ok=True)  # dữ liệu của lần chạy trước không còn khớp video
        data = _edit_artifact(ctx)
        notcao_edit.save(out_dir, data)
        panel = ctx.results["render"]["panel"]
        notcao_edit.cached_panel(ctx.store, ctx.source_fp, notcao_edit.to_panel_data(data),
                                 lambda tmp: shutil.copyfile(panel, tmp))  # chép (không hardlink): panel.mp4 bị ghi đè
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Không lưu được dữ liệu chỉnh tay:[/] {escape(str(e))}")


def audio_final_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    video = ctx.results["render"]["video"]
    return _audio_opts.run_audio_final(ctx, video, seed=src.fp or src.title)


def qa_stage(ctx: Ctx) -> dict:
    pw = ctx.results["pick_window"]
    win, pk = pw["win"], pw["pk"]
    pk_out = _window_data(ctx)["pk_out"]
    out_dir = ctx.results["subtitles_gfx"]["out_dir"]
    af = ctx.results["audio_final"]
    out, D = af["video"], win.duration
    copy, facts = ctx.results["copy_llm"]["copy"], ctx.results["copy_llm"]["facts"]
    tr = trace.current()
    with tr.stage("12_qa_bia"):
        extract_cover(out, min(D - 0.5, pk_out.start + 0.4), out_dir / "cover.jpg")
        report = qa.check(out, D)
    (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    cap_path = out_dir / "caption.txt"
    cap_path.write_text(f"{copy['caption']} {' '.join(copy['hashtags'])}\n", encoding="utf-8")
    if af.get("disclosure"):
        tts.append_disclosure(cap_path)
    (out_dir / "debug.json").write_text(json.dumps({
        "window": win.model_dump(), "peak": {"name": pk.name, "start": pk.start, "hold": pk.hold},
        "facts": facts, "copy": copy, "shots": ctx.results["shots_faces"]["debug"], "timings": dict(tr.timings),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_edit_artifact(ctx, out_dir)
    return {"report": report}


def build_graph(opts: HNOptions) -> Graph:
    c4 = engine.cpu(4)
    return Graph([
        *engine.index_graph(),
        Stage("vocals", vocals_stage, deps=("ingest",), res=vocals_res,
              cpu_fallback=engine.cpu_variant(vocals_stage), cpu_res=c4),
        Stage("pitch_scan", pitch_scan_stage, deps=("vocals",), res=pitch_scan_res,
              cpu_fallback=engine.cpu_variant(pitch_scan_stage), cpu_res=c4),
        Stage("pick_window", pick_window_stage, deps=("audio_analysis", "pitch_scan"), res=pick_window_res,
              cpu_fallback=engine.cpu_variant(pick_window_stage), cpu_res=c4),
        Stage("shots_faces", shots_faces_stage, deps=("pick_window",), res=c4),
        Stage("lyrics", lyrics_stage, deps=("pick_window",), res=lyrics_res,
              cpu_fallback=engine.cpu_variant(lyrics_stage), cpu_res=c4),
        Stage("translate_subs", translate_subs_stage, deps=("lyrics",), res=Res(net=1)),
        Stage("panel", panel_stage, deps=("pick_window",), res=c4),
        Stage("copy_llm", copy_stage, deps=("lyrics",), res=Res(net=1)),
        Stage("voiceover", voiceover_stage, deps=("copy_llm",), res=Res(net=1)),
        Stage("subtitles_gfx", subtitles_gfx_stage, deps=("copy_llm", "translate_subs")),
        Stage("render", render_stage, deps=("subtitles_gfx", "shots_faces", "panel"),
              res=engine.render_res()),
        Stage("audio_final", audio_final_stage, deps=("render", "voiceover"), res=engine.cpu(2)),
        Stage("qa", qa_stage, deps=("audio_final",)),
    ])


def result(ctx: Ctx, tracer) -> dict:
    g = ctx.results["subtitles_gfx"]
    res = {"video": str(ctx.results["audio_final"]["video"]), "qa": ctx.results["qa"]["report"],
           "timings": dict(tracer.timings), "peak": ctx.results["pick_window"]["pk"].name,
           "hook": ctx.results["copy_llm"]["copy"]["hook"]}
    return _audio_opts.apply_audio_result(res, ctx, subtitle_tracks=g.get("subtitle_tracks"),
                                          extra_warnings=g.get("warnings"))


def job_title(res: dict) -> str:
    return Path(res["video"]).parent.name

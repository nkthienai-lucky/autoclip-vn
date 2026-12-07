"""Concept chorus/single: ghép các đoạn điệp khúc (video 9:16 + thẻ hook + lời + khung kênh).

DAG: ingest -> audio_analysis -> pick_window -> [shots_faces ∥ lyrics] -> copy_llm -> subtitles_gfx -> render -> qa.
Tên giai đoạn của Tracer giữ nguyên như trước (5_chon_doan, 6_cat_canh_tim_mat, …) để so sánh thời gian với baseline.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re

from rich.console import Console

from .. import aspects, audiomix, engine, qa, subtrans, trace, tts
from ..analysis.lyrics import words_from_json3, words_from_sub
from ..brand_kit import brand_kit_fp, resolve_brand_kit
from ..config import llm_config
from ..graph import Ctx, Graph, Stage
from ..llm import SegmentText, VideoCopy, write_copy
from ..models import CAPTION_STYLES, Brand, EditPlan, HookCard, Segment, Window, Word
from ..overlay import frame_overlay, hook_card, stack_mask
from ..pipeline import (Options, _fmt_t, choose_layout, segment_label, slug, snap_to_lyrics)
from ..render import Graphics, extract_cover, render
from ..res import Res
from ..select import select_window, select_windows
from ..subtitles import sentence_groups, words_to_lines, write_ass
from . import _audio_opts

console = Console()


def make_opts(raw: dict) -> Options:
    return engine._opts(Options, raw)


def _effective_sub(opts: Options, src) -> tuple[Path | None, str]:
    custom_srt = (getattr(opts, "custom_srt", "") or "").strip()
    if custom_srt:
        p = Path(custom_srt)
        if p.is_file():
            return p, "custom"
    if src.subtitle_path:
        p = Path(src.subtitle_path)
        if p.is_file():
            return p, "youtube"
    return None, ""


def _out_dir(opts: Options, src, windows: list[Window]) -> Path:
    base = f"{slug(src.title)}_{int(windows[0].start)}"
    if opts.out_suffix:
        safe = re.sub(r"[^A-Za-z0-9_-]", "", opts.out_suffix)[:32]
        if safe:
            base = f"{base}_{safe}"
    return Path(opts.out_dir) / base


# ---------- các bước ----------
def pick_window_stage(ctx: Ctx) -> list[Window]:
    opts: Options = ctx.opts
    idx = ctx.results["audio_analysis"]
    src = idx.source
    with trace.current().stage("5_chon_doan"):
        if opts.start is not None and opts.forced_end is not None:
            s = max(0.0, float(opts.start))
            e = min(float(src.duration), float(opts.forced_end))
            if e <= s:
                e = min(float(src.duration), s + max(3.0, float(opts.duration)))
            windows = [Window(start=round(s, 3), end=round(e, 3), score=1.0, features={"forced": 1.0})]
            console.print(f"[green]Đoạn:[/] {windows[0].start:.2f}s → {windows[0].end:.2f}s  điểm={windows[0].score}")
            return windows
        lyric_rep = idx.lyric_repetition or None
        k = max(1, opts.segments)
        if opts.start is not None or k == 1 or src.duration < opts.duration * 2.2:
            windows = [select_window(idx.audio, src.duration, target=opts.duration, forced_start=opts.start,
                                     lyric_rep=lyric_rep)]
        else:
            windows = select_windows(idx.audio, src.duration, target_each=opts.duration / k, k=k,
                                     lyric_rep=lyric_rep)
            if not windows:
                windows = [select_window(idx.audio, src.duration, target=opts.duration, lyric_rep=lyric_rep)]
        sub_p, _ = _effective_sub(opts, src)
        if opts.lyrics and sub_p is not None and opts.start is None:
            _, sub_words = words_from_sub(sub_p, 0.0, src.duration)
            groups = sentence_groups(sub_words)
            windows = [snap_to_lyrics(w, groups, src.duration) for w in windows]
        for w in windows:
            console.print(f"[green]Đoạn:[/] {w.start:.2f}s → {w.end:.2f}s  điểm={w.score}")
    return windows


def shots_faces_stage(ctx: Ctx) -> dict:
    opts: Options = ctx.opts
    src = ctx.results["audio_analysis"].source
    windows = ctx.results["pick_window"]
    with trace.current().stage("6_cat_canh_tim_mat"):
        console.print("[cyan]Cắt cảnh + tìm mặt…[/]")
        video_path = Path(src.video_path)
        seg_clips, shot_debug, hits = [], [], []
        t = 0.0
        for j, w in enumerate(windows):
            clips, dbg, hit = engine.plan_clips_cached(ctx, video_path, w, src.content_box, offset=t,
                                                       prefix=f"s{j + 1}c")
            seg_clips.append(clips)
            shot_debug += dbg
            hits.append(hit)
            t += w.duration
        box = src.content_box or (0, 0, src.width, src.height)
        layout = choose_layout([c for cs in seg_clips for c in cs], box[2] / box[3], opts.layout)
        console.print(f"[green]Bố cục:[/] {layout}")
    if all(hits):
        engine.mark_cached(ctx, "shots_faces")
    return {"seg_clips": seg_clips, "shot_debug": shot_debug, "layout": layout}


def _subs_fp(src) -> str:
    return engine.file_fp(src.subtitle_path)


def _words_for(ctx: Ctx, src, window: Window, opts: Options) -> tuple[list[Word], str, bool]:
    """(từ, nguồn, đã có sẵn). Phụ đề custom/YouTube trước; không đủ thì nhận lời (Store theo đoạn)."""
    from ..media import extract_wav

    if not opts.lyrics:
        return [], "none", True
    sub_p, sub_src = _effective_sub(opts, src)
    if sub_p is not None:
        _, words = words_from_sub(sub_p, window.start, window.end)
        min_words = 1 if sub_src == "custom" else 4
        if len(words) >= min_words:
            return words, sub_src, True
    console.print("[cyan]Nhận lời[/] (theo Cài đặt: local hoặc API)…")

    win_wav = ctx.work / f"win_{window.start:.2f}_{window.end:.2f}.wav"
    created_wav = False

    def wav() -> Path:
        nonlocal created_wav
        if not win_wav.exists():
            extract_wav(Path(src.video_path), win_wav, sr=16000, start=window.start, duration=window.duration)
            created_wav = True
        return win_wav

    try:
        words, hit = engine.whisper_cached(ctx, window, wav, opts.whisper_model, _subs_fp(src), "mix")
    finally:
        if created_wav:
            win_wav.unlink(missing_ok=True)
    return words, ("whisper" if words else "none"), hit


def lyrics_stage(ctx: Ctx) -> dict:
    opts: Options = ctx.opts
    src = ctx.results["audio_analysis"].source
    windows = ctx.results["pick_window"]
    with trace.current().stage("7_loi_bai_hat"):
        words: list[Word] = []
        sources, seg_lyrics, hits = set(), [], []
        t = 0.0
        for w in windows:
            ws, srcname, hit = _words_for(ctx, src, w, opts)
            sources.add(srcname)
            hits.append(hit)
            seg_lyrics.append(" ".join(x.w for x in ws))
            words += [Word(w=x.w, start=round(x.start + t, 3), end=round(x.end + t, 3)) for x in ws]
            t += w.duration
        lines = words_to_lines(words)
        lyrics_source = (
            "custom" if "custom" in sources
            else ("youtube" if "youtube" in sources else ("whisper" if "whisper" in sources else "none"))
        )
        console.print(f"[green]Lời:[/] {len(lines)} câu (nguồn: {lyrics_source})")
    if all(hits):
        engine.mark_cached(ctx, "lyrics")
    return {"lines": lines, "words": words, "seg_lyrics": seg_lyrics, "lyrics_source": lyrics_source}


def lyrics_res(ctx: Ctx) -> Res:
    opts: Options = ctx.opts
    src = ctx.results["audio_analysis"].source
    sub_p, _ = _effective_sub(opts, src)
    sub_str = str(sub_p) if sub_p is not None else None
    return engine.lyrics_res(ctx, ctx.results["pick_window"], opts.whisper_model, opts.lyrics, sub_str,
                             "mix", _subs_fp(src))


def copy_stage(ctx: Ctx) -> dict:
    opts: Options = ctx.opts
    src = ctx.results["audio_analysis"].source
    windows = ctx.results["pick_window"]
    seg_lyrics = ctx.results["lyrics"]["seg_lyrics"]
    forced_range = opts.start is not None and opts.forced_end is not None
    labels = ["CLIP"] * len(windows) if forced_range else [segment_label(w, src.duration) for w in windows]
    with trace.current().stage("8_llm_viet_chu"):
        if opts.card_dark and opts.card_highlight and opts.forced_title:
            sub_txt = opts.forced_subtitle if opts.forced_subtitle is not None else (
                f"{src.uploader} - {labels[0]}" if src.uploader else labels[0]
            )
            copy = VideoCopy(
                song=opts.forced_title,
                artist=src.uploader or "",
                card_dark=opts.card_dark,
                card_highlight=opts.card_highlight,
                segments=[SegmentText(title=opts.forced_title, subtitle=sub_txt) for _ in windows],
                caption=opts.forced_caption if opts.forced_caption is not None else opts.forced_title,
                hashtags=list(opts.forced_hashtags) if opts.forced_hashtags is not None else [],
                source="preset",
            )
            return {"copy": copy, "labels": labels}
        console.print("[cyan]Viết chữ (thẻ hook, tiêu đề, caption)…[/]")
        copy = write_copy(llm_config(), src.title, src.uploader, [
            {"label": lb, "position": f"{_fmt_t(w.start)}/{_fmt_t(src.duration)}", "lyrics": ly}
            for lb, w, ly in zip(labels, windows, seg_lyrics)
        ])
        if opts.card_dark:
            copy.card_dark = opts.card_dark
        if opts.card_highlight:
            copy.card_highlight = opts.card_highlight
        if opts.forced_title:
            for seg in copy.segments:
                seg.title = opts.forced_title
        if opts.forced_subtitle is not None:
            for seg in copy.segments:
                seg.subtitle = opts.forced_subtitle
        if opts.forced_caption is not None:
            copy.caption = opts.forced_caption
        if opts.forced_hashtags is not None:
            copy.hashtags = list(opts.forced_hashtags)
    return {"copy": copy, "labels": labels}


def translate_subs_stage(ctx: Ctx) -> dict:
    return _audio_opts.run_translate(ctx, ctx.results["lyrics"]["lines"])


def voiceover_stage(ctx: Ctx) -> dict:
    opts: Options = ctx.opts
    src = ctx.results["audio_analysis"].source
    windows = ctx.results["pick_window"]
    copy: VideoCopy = ctx.results["copy_llm"]["copy"]
    out_dir = _out_dir(opts, src, windows)
    return _audio_opts.run_voiceover(ctx, (copy.card_dark, copy.card_highlight),
                                     max_s=min(opts.hook_seconds, 12.0), out_dir=out_dir)


def subtitles_gfx_stage(ctx: Ctx) -> dict:
    opts: Options = ctx.opts
    src = ctx.results["audio_analysis"].source
    windows = ctx.results["pick_window"]
    sf, ly, cp = ctx.results["shots_faces"], ctx.results["lyrics"], ctx.results["copy_llm"]
    tr_sub = ctx.results["translate_subs"]
    copy: VideoCopy = cp["copy"]
    with trace.current().stage("9_do_hoa_sub"):
        console.print(f"[green]Thẻ hook:[/] {copy.card_dark} {copy.card_highlight}  [dim]({copy.source})[/]")
        segments, t = [], 0.0
        for j, (w, clips) in enumerate(zip(windows, sf["seg_clips"])):
            st = copy.segments[j]
            segments.append(Segment(id=f"s{j + 1}", window=w, title=st.title, subtitle=st.subtitle, clips=clips,
                                    start=round(t, 3)))
            t += w.duration
        kit_id_opt = (getattr(opts, "brand_kit_id", "") or "").strip()
        kit = resolve_brand_kit(kit_id=kit_id_opt or None)
        brand_name = opts.brand
        brand_tagline = opts.tagline
        if kit is not None:
            if (not (brand_name or "").strip() or brand_name == "TÊN KÊNH") and kit.channel_name:
                brand_name = kit.channel_name
            if (not (brand_tagline or "").strip() or brand_tagline == "ÂM NHẠC • SHOWBIZ • CONCERT") and kit.tagline:
                brand_tagline = kit.tagline
        brand = Brand(name=brand_name, tagline=brand_tagline, collection=opts.collection)
        card = HookCard(dark=copy.card_dark, highlight=copy.card_highlight, end=min(opts.hook_seconds, t * 0.4))
        burn_lang = tr_sub.get("burn_lang") or ""
        tracks = tr_sub.get("tracks") or {}
        idx = ctx.results["audio_analysis"]
        dbs: list[float] = []
        off = 0.0
        for w in windows:
            dbs += [round(d - w.start + off, 3) for d in idx.audio.downbeats if w.start <= d <= w.end]
            off += w.duration
        aspect_ratio = opts.aspect if opts.aspect in aspects.ASPECTS else "9:16"
        asp = aspects.get(aspect_ratio)
        plan_layout = aspects.resolve_layout(asp, sf["layout"])
        effective_style = opts.style if opts.style in CAPTION_STYLES else "modern"
        if kit is not None and opts.style == "classic" and (kit_id_opt or kit.caption_style != "classic"):
            effective_style = kit.caption_style
        bk_fp = brand_kit_fp(kit)
        extra_plan: dict = {}
        plan_fields = getattr(EditPlan, "model_fields", {})
        if "brand_kit_id" in plan_fields:
            extra_plan["brand_kit_id"] = kit.id if kit else ""
        if "brand_kit" in plan_fields:
            extra_plan["brand_kit"] = kit
        if "multi_layout" in plan_fields:
            extra_plan["multi_layout"] = getattr(opts, "multi_layout", "stack")
        plan = EditPlan(
            source_path=src.video_path, content_box=src.content_box,
            width=asp.w, height=asp.h, layout=plan_layout,
            style=effective_style, brand_kit_fp=bk_fp,
            segments=segments, hook_card=card, brand=brand, lines=ly["lines"],
            words=ly.get("words") or [], downbeats=dbs,
            lyrics_source=ly["lyrics_source"], tracks=tracks, burn_lang=burn_lang,
            caption=copy.caption, hashtags=copy.hashtags,
            **extra_plan,
        )
        out_dir = _out_dir(opts, src, windows)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        warns = list(tr_sub.get("warnings") or [])
        ass = write_ass(plan, out_dir / "subs.ass", lang=burn_lang or None, warnings=warns, brand_kit=kit)
        sub_tracks = subtrans.write_sidecars(plan, out_dir) if tracks else []
        modes = tr_sub.get("modes") or {}
        for item in sub_tracks:
            if item["lang"] in modes:
                item["mode"] = modes[item["lang"]]
        gdir = out_dir / "gfx"
        gdir.mkdir(exist_ok=True)
        card_kw = {"style": plan.style, **({"aspect": asp} if aspect_ratio != "9:16" else {})} if hook_card is _REAL_HOOK_CARD else {}
        frame_kw = {"style": plan.style, **({"aspect": asp} if aspect_ratio != "9:16" else {})} if frame_overlay is _REAL_FRAME_OVERLAY else {}
        mask_kw = {"aspect": asp} if (aspect_ratio != "9:16" and stack_mask is _REAL_STACK_MASK) else {}
        card_png, card_h = hook_card(card, brand, gdir / "hook_card.png", **card_kw)
        gfx = Graphics(frame_png=frame_overlay(brand, gdir / "frame.png", **frame_kw),
                       card_png=card_png, card_h=card_h, mask_png=stack_mask(gdir / "mask.png", **mask_kw))
    return {"plan": plan, "ass": ass, "gfx": gfx, "out_dir": out_dir, "card": card,
            "subtitle_tracks": sub_tracks, "warnings": warns}


_REAL_RENDER = render
_REAL_FRAME_OVERLAY = frame_overlay
_REAL_HOOK_CARD = hook_card
_REAL_STACK_MASK = stack_mask


def _render_video(ctx: Ctx, plan: EditPlan, src_w: int, src_h: int, ass: Path, out: Path, gfx: Graphics,
                  gfx_dir: Path) -> Path:
    if render is not _REAL_RENDER or ctx.store is None or not ctx.source_fp:
        return render(plan, src_w, src_h, ass, out, gfx)
    from .. import render_chunks

    ratio = aspects.for_size(plan.width, plan.height).ratio
    return render_chunks.render_incremental(
        plan, src_w, src_h, out, store=ctx.store, source_fp=ctx.source_fp,
        gfx_dir=gfx_dir, ratio=ratio, tracer=trace.Tracer(),
    ).video


def render_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    g = ctx.results["subtitles_gfx"]
    plan, out_dir, card = g["plan"], g["out_dir"], g["card"]
    chunked = render is _REAL_RENDER and ctx.store is not None and bool(ctx.source_fp)
    with trace.current().stage("10_render"):
        console.print(f"[cyan]Render[/] {len(plan.clips)} shot, {plan.duration:.1f}s…")
        video = _render_video(ctx, plan, src.width, src.height, g["ass"], out_dir / "video.mp4", g["gfx"],
                              out_dir / "gfx")
        extract_cover(video, min(2.0, card.end / 2), out_dir / "cover.jpg")
    return {"video": video, "chunked": chunked}


def audio_final_stage(ctx: Ctx) -> dict:
    src = ctx.results["audio_analysis"].source
    g = ctx.results["subtitles_gfx"]
    render_res = ctx.results["render"]
    video = render_res["video"]
    target = g["plan"].loudness_lufs
    ap = _audio_opts.resolve(ctx.opts)
    vo = ctx.results.get("voiceover") or {}
    has_mix = ap.music or vo.get("wav") is not None
    if render_res.get("chunked") and not has_mix:
        # render_chunks.render_incremental đã chuẩn hoá loudness 2-pass; bỏ lượt audiomix.finalize thừa lần 3.
        with trace.current().stage("audio_final"):
            return {
                "video": video,
                "report": {"lufs": target, "true_peak": -1.5, "passes": 2, "warnings": [], "music": None, "voice": None},
                "warnings": list(vo.get("warnings") or []),
                "music": None,
                "voiceover": None,
                "disclosure": None,
                "loudness": {"lufs": target, "true_peak": -1.5, "passes": 2},
            }
    return _audio_opts.run_audio_final(ctx, video, target=target, seed=src.fp or src.title)


def qa_stage(ctx: Ctx) -> dict:
    g = ctx.results["subtitles_gfx"]
    plan, out_dir = g["plan"], g["out_dir"]
    copy: VideoCopy = ctx.results["copy_llm"]["copy"]
    af = ctx.results["audio_final"]
    tr = trace.current()
    with tr.stage("11_qa_bia"):
        if (plan.width, plan.height) != (1080, 1920):
            report = qa.check(af["video"], plan.duration, plan.loudness_lufs, size=(plan.width, plan.height))
        else:
            report = qa.check(af["video"], plan.duration, plan.loudness_lufs)
    (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    post = " ".join(filter(None, [copy.caption, " ".join(copy.hashtags)]))
    cap_path = out_dir / "caption.txt"
    cap_path.write_text(post + "\n", encoding="utf-8")
    if af.get("disclosure"):
        tts.append_disclosure(cap_path)
    (out_dir / "debug.json").write_text(json.dumps({
        "shots": ctx.results["shots_faces"]["shot_debug"], "copy": copy.model_dump(),
        "labels": ctx.results["copy_llm"]["labels"], "timings": dict(tr.timings)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return {"report": report}


def build_graph(opts: Options) -> Graph:
    c4 = engine.cpu(4)
    return Graph([
        *engine.index_graph(),
        Stage("pick_window", pick_window_stage, deps=("audio_analysis",)),
        Stage("shots_faces", shots_faces_stage, deps=("pick_window",), res=c4),
        Stage("lyrics", lyrics_stage, deps=("pick_window",), res=lyrics_res,
              cpu_fallback=engine.cpu_variant(lyrics_stage), cpu_res=c4),
        Stage("translate_subs", translate_subs_stage, deps=("lyrics",), res=Res(net=1)),
        Stage("copy_llm", copy_stage, deps=("lyrics",), res=Res(net=1)),
        Stage("voiceover", voiceover_stage, deps=("copy_llm",), res=Res(net=1)),
        Stage("subtitles_gfx", subtitles_gfx_stage, deps=("shots_faces", "lyrics", "copy_llm", "translate_subs")),
        Stage("render", render_stage, deps=("subtitles_gfx",), res=engine.render_res()),
        Stage("audio_final", audio_final_stage, deps=("render", "voiceover"), res=engine.cpu(2)),
        Stage("qa", qa_stage, deps=("audio_final",)),
    ])


def result(ctx: Ctx, tracer) -> dict:
    g = ctx.results["subtitles_gfx"]
    res = {"out_dir": str(g["out_dir"]), "video": str(ctx.results["audio_final"]["video"]),
           "qa": ctx.results["qa"]["report"], "layout": ctx.results["shots_faces"]["layout"],
           "timings": dict(tracer.timings),
           "segments": [w.model_dump() for w in ctx.results["pick_window"]],
           "lyrics_source": ctx.results["lyrics"]["lyrics_source"]}
    return _audio_opts.apply_audio_result(res, ctx, subtitle_tracks=g.get("subtitle_tracks"),
                                          extra_warnings=g.get("warnings"))


def job_title(res: dict) -> str:
    return Path(res["out_dir"]).name

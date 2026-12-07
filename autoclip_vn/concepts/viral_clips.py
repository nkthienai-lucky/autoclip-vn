"""Concept viral_clips (1->N): phân tích video dài/podcast và tạo các job con kind='single'."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import uuid

from rich.console import Console

from .. import config, engine, trace
from ..analysis.lyrics import transcribe_long_audio
from ..analysis.viral_select import ViralCandidate, select_viral_clips
from ..graph import Ctx, Graph, Stage
from ..res import Res

console = Console()


@dataclass
class Opts:
    max_clips: int = 5
    min_clip_s: float = 20.0
    max_clip_s: float = 60.0
    min_score: float = 6.5
    review_before_render: bool = False
    style: str = "modern"
    brand_kit_id: str = ""
    multi_layout: str = "auto"
    aspect: str = "9:16"
    custom_srt: str = ""
    brand: str = "TÊN KÊNH"
    tagline: str = "ÂM NHẠC • SHOWBIZ • CONCERT"
    work_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_WORK", "work"))
    out_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_OUT", "out"))


def make_opts(raw: dict) -> Opts:
    return engine._opts(Opts, raw)


def ingest_stage(ctx: Ctx):
    info, work = engine.ingest_stage(ctx)
    custom_srt = (getattr(ctx.opts, "custom_srt", "") or "").strip()
    if custom_srt and Path(custom_srt).is_file():
        info = info.model_copy(update={"subtitle_path": str(Path(custom_srt).resolve())})
    return info, work


def transcript_stage(ctx: Ctx) -> dict:
    info, work = ctx.results["ingest"]
    custom_srt = (getattr(ctx.opts, "custom_srt", "") or "").strip()
    hint = "custom" if (custom_srt and Path(custom_srt).is_file()) else None
    with trace.current().stage("2_lay_loi_thoai"):
        lines, words, src = transcribe_long_audio(
            Path(info.video_path),
            subtitle_path=info.subtitle_path,
            work_dir=work,
            lyrics_source_hint=hint,
        )
        console.print(f"[green]Lời thoại:[/] {len(lines)} câu (nguồn: {src})")
    return {"lines": lines, "words": words, "lyrics_source": src}


def _candidate_row(idx: int, cand: ViralCandidate) -> dict:
    return {
        "idx": idx,
        "start": float(cand.start),
        "end": float(cand.end),
        "score": float(cand.virality_score),
        "title": cand.title,
        "reason": cand.reason,
        "meta": {
            "hook_score": float(cand.hook_score),
            "story_score": float(cand.story_score),
            "card_dark": cand.card_dark,
            "card_highlight": cand.card_highlight,
            "caption": cand.caption,
            "hashtags": list(cand.hashtags),
            "source": cand.source,
        },
        "status": "pending",
    }


def _child_options(opts: Opts, cand: ViralCandidate, idx: int) -> dict:
    dur = round(max(10.0, min(120.0, float(cand.end) - float(cand.start))), 3)
    return {
        "start": float(cand.start),
        "forced_end": float(cand.end),
        "duration": dur,
        "card_dark": cand.card_dark,
        "card_highlight": cand.card_highlight,
        "forced_title": cand.title,
        "forced_caption": cand.caption,
        "forced_hashtags": list(cand.hashtags),
        "out_suffix": f"c{idx + 1}",
        "style": opts.style,
        "brand_kit_id": opts.brand_kit_id,
        "multi_layout": opts.multi_layout,
        "aspect": opts.aspect,
        "custom_srt": opts.custom_srt,
        "brand": opts.brand,
        "tagline": opts.tagline,
    }


def viral_stage(ctx: Ctx) -> dict:
    opts: Opts = ctx.opts
    info, work = ctx.results["ingest"]
    tr_data = ctx.results["transcript"]
    lines = tr_data["lines"]
    with trace.current().stage("3_chon_viral_clips"):
        candidates, meta = select_viral_clips(
            info,
            lines,
            {
                "max_clips": opts.max_clips,
                "min_clip_s": opts.min_clip_s,
                "max_clip_s": opts.max_clip_s,
                "min_score": opts.min_score,
            },
            work_dir=work,
        )
        console.print(f"[green]Đã chọn {len(candidates)} clip viral[/] (chế độ: {meta.get('mode', 'llm')})")
        child_job_ids: list[int] = []
        if ctx.job_id is not None:
            from ..studio import db

            saved = db.save_clip_candidates(ctx.job_id, [_candidate_row(i, c) for i, c in enumerate(candidates)])
            if not opts.review_before_render and saved:
                batch = uuid.uuid4().hex[:8] if len(saved) > 1 else ""
                for idx, (cand, row) in enumerate(zip(candidates, saved)):
                    child_opts = _child_options(opts, cand, idx)
                    child_id = db.create(
                        "single",
                        ctx.source,
                        child_opts,
                        batch=batch,
                        parent=ctx.job_id,
                        title=cand.title[:200],
                    )
                    db.mark_clip_candidate_queued(int(row["id"]), child_id)
                    child_job_ids.append(child_id)
    return {"candidates": candidates, "meta": meta, "child_job_ids": child_job_ids}


def build_graph(opts: Opts) -> Graph:
    return Graph([
        Stage("ingest", ingest_stage, res=Res(net=1)),
        Stage("transcript", transcript_stage, deps=("ingest",), res=Res(net=1)),
        Stage("viral_select", viral_stage, deps=("transcript",), res=Res(net=1)),
    ])


def result(ctx: Ctx, tracer) -> dict:
    info, _ = ctx.results["ingest"]
    tr_data = ctx.results["transcript"]
    vs = ctx.results["viral_select"]
    meta = vs["meta"] or {}
    return {
        "title": info.title or "viral_clips",
        "source_id": info.id,
        "lyrics_source": tr_data["lyrics_source"],
        "candidates": [c.model_dump() for c in vs["candidates"]],
        "candidates_count": len(vs["candidates"]),
        "child_job_ids": vs["child_job_ids"],
        "children": vs["child_job_ids"],
        "review_before_render": bool(ctx.opts.review_before_render),
        "review_required": bool(ctx.opts.review_before_render),
        "fallback_source": str(meta.get("fallback_source") or (meta.get("mode") if meta.get("fallback") else "") or ""),
        "meta": meta,
        "timings": dict(tracer.timings),
    }


def job_title(res: dict) -> str:
    return str(res.get("title") or "viral_clips")

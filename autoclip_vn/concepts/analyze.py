"""Job 'analyze': chỉ nạp nguồn và phân tích nhạc (không chọn đoạn, không render)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .. import config
from ..engine import index_graph
from ..graph import Graph


@dataclass
class Opts:
    work_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_WORK", "work"))
    out_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_OUT", "out"))


def make_opts(raw: dict) -> Opts:
    from ..engine import _opts

    return _opts(Opts, raw)


def build_graph(opts: Opts) -> Graph:
    return Graph(index_graph())


def result(ctx, tracer) -> dict:
    idx = ctx.results["audio_analysis"]
    return {"title": idx.source.title, "tempo": idx.audio.tempo, "duration": idx.source.duration}


def job_title(res: dict) -> str:
    return res["title"]

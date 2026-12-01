"""Chạy 1 job trong tiến trình riêng (giải phóng VRAM khi xong, huỷ được bằng kill): python -m autoclip_vn.studio.runner <id>"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .. import pipeline as P
from ..config import ROOT
from . import db

TOTAL = {"chorus": 11, "single": 11, "notcao": 12, "rerender": 4, "export": 1, "analyze": 4}  # số thứ tự giai đoạn lớn nhất


def _emit(tag: str, payload) -> None:
    print(f"@@{tag} {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _opts(cls, raw: dict, **extra):
    import dataclasses

    names = {f.name for f in dataclasses.fields(cls)}
    kw = {k: v for k, v in raw.items() if k in names}
    for k in ("work_dir", "out_dir"):
        if k in kw:
            kw[k] = Path(kw[k])
    return cls(**kw, **extra)


def run_export(out_dir: Path, ratio: str) -> dict:
    from ..config import run_with_encoder_fallback

    dims = {"1:1": (1080, 1080), "16:9": (1920, 1080), "4:5": (1080, 1350)}
    if ratio not in dims:
        raise ValueError(f"Tỉ lệ không hỗ trợ: {ratio}")
    w, h = dims[ratio]
    out = out_dir / f"video_{ratio.replace(':', 'x')}.mp4"
    fc = (f"[0:v]split[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
          f"boxblur=30:3,eq=brightness=-0.2:saturation=0.7[bg];[b]scale=-2:{h}:flags=lanczos[fg];"
          f"[bg][fg]overlay=(W-w)/2:0,format=yuv420p[v]")
    src = out_dir / "video.mp4"
    run_with_encoder_fallback(lambda enc, tmp: ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-filter_complex", fc,
                                                "-map", "[v]", "-map", "0:a", *enc, "-c:a", "copy",
                                                "-movflags", "+faststart", str(tmp)], out)
    return {"file": out.name, "ratio": ratio}


def main(job_id: int) -> int:
    job = db.get(job_id)
    if job is None:
        return 2
    kind, source, o = job["kind"], job["source"], dict(job["options"])
    P.ON_STAGE = lambda name, sec: _emit("STAGE", {"name": name, "sec": sec})
    work, out = o.pop("work_dir", str(ROOT / "work")), o.pop("out_dir", str(ROOT / "out"))
    try:
        if kind in ("chorus", "single"):
            if kind == "single":
                o["segments"] = 1
            res = P.make(source, _opts(P.Options, o, **{"work_dir": Path(work), "out_dir": Path(out)}))
            title = Path(res["out_dir"]).name
        elif kind == "notcao":
            from ..highnote import HNOptions, make_highnote

            res = make_highnote(source, _opts(HNOptions, o, **{"work_dir": Path(work), "out_dir": Path(out)}))
            title = Path(res["video"]).parent.name
        elif kind == "rerender":
            from .validate import clean_edits

            res = P.rerender(Path(job["out_dir"]), clean_edits(o.get("edits", {})))
            title = Path(job["out_dir"]).name
        elif kind == "export":
            res = run_export(Path(job["out_dir"]), o.get("ratio", "1:1"))
            title = Path(job["out_dir"]).name
        elif kind == "analyze":
            idx, w = P.build_index(source, Path(work))
            res = {"title": idx.source.title, "tempo": idx.audio.tempo, "duration": idx.source.duration}
            title = idx.source.title
        else:
            raise ValueError(f"Loại job không hỗ trợ: {kind}")
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        _emit("ERROR", str(e) or e.__class__.__name__)
        return 1
    if not res.get("out_dir") and res.get("video"):
        res["out_dir"] = str(Path(res["video"]).parent)
    _emit("RESULT", {"title": title, **res})
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))

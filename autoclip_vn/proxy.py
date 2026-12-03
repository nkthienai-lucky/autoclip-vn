"""Proxy 360p của nguồn để trình duyệt xem nhanh khi chỉnh (tua theo giây, tiếng mono).

Proxy là artifact theo nội dung trong `Store` (`<work>/.store/<fp>/proxy/…`): nhiều job/tiến trình cùng gọi chỉ
dựng một lần, gc dọn được, và API chỉ phục vụ file nằm trong kho.
"""

from __future__ import annotations

import math
import os
import uuid
from pathlib import Path

from . import media, notcao_edit
from .editing import EditError
from .models import EditPlan
from .store import Store, source_fingerprint

PROXY_VERSION = 1
HEIGHT = 360
FPS = 15
MAX_MINUTES = 30.0
STAGE, FILENAME = "proxy", "proxy.mp4"


def inputs() -> dict:
    return {"height": HEIGHT, "fps": FPS}


def build_proxy(source: Path, out: Path, height: int = HEIGHT, fps: int = FPS) -> Path:
    """Encode proxy (GOP = fps: khung khoá mỗi giây) ra file tạm rồi đổi tên."""
    from .threads import effective, ffmpeg_global_args, input_thread_args

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix}")
    n = effective()
    cmd = ["ffmpeg", "-y", "-v", "error", *ffmpeg_global_args(n), *input_thread_args(n), "-i", str(source),
           "-map", "0:v:0", "-map", "0:a:0?", "-vf", f"scale=-2:{height},fps={fps}",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "32", "-g", str(fps), "-pix_fmt", "yuv420p",
           *(["-threads", str(n)] if n > 0 else []),
           "-c:a", "aac", "-b:a", "48k", "-ac", "1", "-movflags", "+faststart", str(tmp)]
    try:
        media.run(cmd)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def check_source(source: Path, max_minutes: float = MAX_MINUTES) -> None:
    """Nguồn còn đó, đọc được và không quá dài; nếu không ném ValueError (EditError khi nguồn đã mất)."""
    if not Path(source).is_file():
        raise EditError("Nguồn đã bị dọn (gc); hãy tạo lại video từ nguồn")
    try:
        duration = float(media.video_info(Path(source))["duration"])
    except (media.FFmpegError, StopIteration, KeyError, ValueError) as e:
        raise ValueError("không đọc được hình/độ dài của nguồn") from e
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("không đọc được hình/độ dài của nguồn")
    if duration > max_minutes * 60:
        raise ValueError(f"nguồn dài quá {max_minutes:g} phút, không dựng proxy xem thử")


def find(source: Path, store: Store, source_fp: str) -> Path | None:
    """Proxy đã dựng của nguồn, hoặc None."""
    return store.find(source_fp, STAGE, PROXY_VERSION, inputs(), FILENAME)


def proxy_for(source: Path, store: Store, source_fp: str, *, max_minutes: float = MAX_MINUTES) -> Path:
    """Proxy của nguồn, dựng một lần (khoá của `Store`)."""
    hit = find(source, store, source_fp)
    if hit is not None:
        return hit
    check_source(source, max_minutes)
    return store.get_or_build(source_fp, STAGE, PROXY_VERSION, inputs(),
                              lambda tmp: build_proxy(source, tmp), filename=FILENAME)


def notcao_source(data: notcao_edit.NotcaoEdit) -> tuple[Path, Store, str]:
    """(nguồn, kho cạnh nguồn, vân tay) của dự án Đo nốt cao, từ notcao_edit.json."""
    src = notcao_edit.check_source(data)
    return src, Store(src.parent.parent / ".store"), source_fingerprint(src)


def proxy_for_project(out_dir: Path) -> Path:
    """Proxy cho dự án có plan.json hoặc notcao_edit.json (kho cạnh nguồn, như khi render)."""
    from . import render_chunks

    p = Path(out_dir) / "plan.json"
    if p.is_file():
        plan = EditPlan.model_validate_json(p.read_text(encoding="utf-8"))
        store, fp = render_chunks.store_for(plan)
        return proxy_for(Path(plan.source_path), store, fp)
    if notcao_edit.path_of(out_dir).is_file():
        return proxy_for(*notcao_source(notcao_edit.load(out_dir)))
    raise EditError(f"không có {p}: dự án này chưa hỗ trợ xem thử")

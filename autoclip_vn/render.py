"""Biên dịch EditPlan -> lệnh ffmpeg (filter_complex) và render ra MP4 (9:16 mặc định; tỉ lệ khác theo aspects.py).

Bố cục:
- fill : crop 9:16 theo mặt, phủ kín khung.
- stack: video (crop theo mặt) ở nửa trên, mờ dần vào bản phóng to bị làm mờ ở nửa dưới.
Sau đó chồng khung thương hiệu, thẻ hook (fade), rồi ASS (tiêu đề + lời).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import aspects
from .config import FONTS_DIR, video_encoder_args
from .media import has_encoder, run
from .models import Clip, EditPlan

# Giá trị mặc định 9:16; số liệu theo tỉ lệ ở aspects.py.
STACK_H = aspects.ASPECTS["9:16"].video_h
CARD_CENTER_Y = aspects.ASPECTS["9:16"].card_y


@dataclass
class Graphics:
    frame_png: Path | None = None
    card_png: Path | None = None
    card_h: int = 0
    mask_png: Path | None = None


def _thread_args() -> list[str]:
    from .threads import effective, ffmpeg_global_args

    return ffmpeg_global_args(effective())


def _in_threads() -> list[str]:
    from .threads import effective, input_thread_args

    return input_thread_args(effective())


def _even(x: float) -> int:
    v = int(round(x))
    return v - (v % 2)


def crop_box(src_w: int, src_h: int, cx: float, out_w: int = 1080, out_h: int = 1920) -> tuple[int, int, int, int]:
    """Khung crop (w, h, x, y) có tỉ lệ out_w:out_h, căn theo tâm ngang cx (0..1)."""
    target = out_w / out_h
    if src_w / src_h > target:
        ch = _even(src_h)
        cw = _even(src_h * target)
    else:
        cw = _even(src_w)
        ch = _even(src_w / target)
    x = int(round(cx * src_w - cw / 2))
    x = max(0, min(src_w - cw, x))
    y = max(0, (src_h - ch) // 2)
    return cw, ch, x, y


def x_expr(keys: list[tuple[float, float]], src_w: int, src_h: int, out_w: int, out_h: int,
           static_x: int, ease: float = 0.6) -> str:
    """Biểu thức x(t) cho filter crop: giữ yên giữa các keyframe, trượt mượt `ease` giây sang vị trí mới."""
    if len(keys) < 2:
        return str(static_x)
    xs = [crop_box(src_w, src_h, cx, out_w, out_h)[2] for _, cx in keys]
    expr = str(xs[-1])
    # Dựng từ cuối lên: trước keyframe k thì là giá trị k-1, trong `ease` giây đầu của k thì nội suy.
    for k in range(len(keys) - 1, 0, -1):
        t0 = keys[k][0]
        a, b = xs[k - 1], xs[k]
        ramp = f"{a}+({b - a})*(t-{t0:.3f})/{ease}"
        expr = f"if(lt(t\\,{t0:.3f})\\,{a}\\,if(lt(t\\,{t0 + ease:.3f})\\,{ramp}\\,{expr}))"
    return expr


def _clip_filter(i: int, clip: Clip, src_w: int, src_h: int, plan: EditPlan, layout: str, video_h: int) -> str:
    W, H, fps = plan.width, plan.height, plan.fps
    head = f"[{i}:v]setpts=PTS-STARTPTS,fps={fps},trim=duration={clip.duration:.3f},setpts=PTS-STARTPTS"
    if plan.content_box is not None:
        bx, by, bw, bh = plan.content_box
        if (bw, bh) != (src_w, src_h):
            head += f",crop={bw}:{bh}:{bx}:{by}"  # bỏ viền đen trước
            src_w, src_h = bw, bh
    cx = clip.crop.cx if clip.crop.mode in ("face", "multi") else 0.5
    keys = clip.crop.keys if clip.crop.mode == "face" else []
    if layout == "stack":
        cw, ch, x, y = crop_box(src_w, src_h, cx, W, video_h)
        xe = x_expr(keys, src_w, src_h, W, video_h, x)
        return (
            f"{head},split[s{i}a][s{i}b];"
            f"[s{i}a]crop={cw}:{ch}:{xe}:{y},scale={W}:{video_h}:flags=lanczos,setsar=1,format=yuv420p[f{i}];"
            f"[s{i}b]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"boxblur=32:3,eq=brightness=-0.20:saturation=0.6,setsar=1,format=yuv420p[b{i}]"
        )
    cw, ch, x, y = crop_box(src_w, src_h, cx, W, H)
    xe = x_expr(keys, src_w, src_h, W, H, x)
    return f"{head},crop={cw}:{ch}:{xe}:{y},scale={W}:{H}:flags=lanczos,setsar=1,format=yuv420p[v{i}]"


def _q(path: Path) -> str:
    """Trích dẫn đường dẫn cho tham số filter ffmpeg."""
    return "'" + str(path).replace("\\", "/").replace("'", r"'\''").replace(":", r"\:") + "'"


def build_command(plan: EditPlan, src_w: int, src_h: int, ass_path: Path | None, out: Path,
                  gfx: Graphics | None = None, encoder: str | None = None,
                  aspect: aspects.Aspect | None = None) -> list[str]:
    gfx = gfx or Graphics()
    a = aspect or aspects.for_size(plan.width, plan.height)
    layout = aspects.resolve_layout(a, plan.layout)
    src = plan.source_path
    D = plan.duration
    fps = plan.fps
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", *_thread_args()]

    clips = plan.clips
    for c in clips:
        cmd += ["-ss", f"{c.src_in:.3f}", "-t", f"{c.duration + 0.2:.3f}", *_in_threads(), "-i", src]
    n = len(clips)
    a0 = n
    for seg in plan.segments:
        cmd += ["-ss", f"{seg.window.start:.3f}", "-t", f"{seg.duration + 0.2:.3f}", *_in_threads(), "-i", src]
    nxt = a0 + len(plan.segments)

    def still(p: Path, dur: float) -> int:
        nonlocal nxt, cmd
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", *_in_threads(), "-i", str(p)]
        nxt += 1
        return nxt - 1

    i_mask = still(gfx.mask_png, D) if layout == "stack" and gfx.mask_png else None
    i_frame = still(gfx.frame_png, D) if gfx.frame_png else None
    card_end = plan.hook_card.end if plan.hook_card else 0.0
    i_card = still(gfx.card_png, card_end) if gfx.card_png and plan.hook_card else None

    parts = [_clip_filter(i, c, src_w, src_h, plan, layout, a.video_h) for i, c in enumerate(clips)]
    if layout == "stack":
        ins = "".join(f"[f{i}][b{i}]" for i in range(n))
        parts.append(f"{ins}concat=n={n}:v=2:a=0[fc][bc]")
        if i_mask is not None:
            parts.append(f"[{i_mask}:v]format=gray,scale={plan.width}:{a.video_h}[mk]")
            parts.append("[fc][mk]alphamerge[fa]")
            parts.append("[bc][fa]overlay=0:0:shortest=1,format=yuv420p[vc]")
        else:
            parts.append("[bc][fc]overlay=0:0,format=yuv420p[vc]")
    else:
        ins = "".join(f"[v{i}]" for i in range(n))
        parts.append(f"{ins}concat=n={n}:v=1:a=0[vc]")

    cur = "vc"
    if i_frame is not None:
        parts.append(f"[{cur}][{i_frame}:v]overlay=0:0:shortest=1[vf]")
        cur = "vf"
    if i_card is not None:
        fd = 0.35
        x = str(a.margin_x) if a.card_x == "left" else "(W-w)/2"
        y = max(0, min(a.card_y - gfx.card_h // 2, plan.height - gfx.card_h))
        parts.append(
            f"[{i_card}:v]format=rgba,fade=t=in:st=0:d={fd}:alpha=1,"
            f"fade=t=out:st={max(0.0, card_end - fd):.3f}:d={fd}:alpha=1[cd]"
        )
        parts.append(f"[{cur}][cd]overlay=x={x}:y={y}:eof_action=pass[vk]")
        cur = "vk"
    if ass_path is not None:
        parts.append(f"[{cur}]ass={_q(ass_path)}:fontsdir={_q(FONTS_DIR)}[vout]")
    else:
        parts.append(f"[{cur}]null[vout]")

    alabels = []
    for j, seg in enumerate(plan.segments):
        d = seg.duration
        fo = min(0.35, d / 4)
        parts.append(
            f"[{a0 + j}:a]asetpts=PTS-STARTPTS,atrim=duration={d:.3f},"
            f"afade=t=in:st=0:d=0.12,afade=t=out:st={d - fo:.3f}:d={fo:.3f}[a{j}]"
        )
        alabels.append(f"[a{j}]")
    parts.append(
        f"{''.join(alabels)}concat=n={len(alabels)}:v=0:a=1,"
        f"loudnorm=I={plan.loudness_lufs}:TP=-1.5:LRA=11,aresample=48000[aout]"
    )
    cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]"]

    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "15M", "-bufsize", "20M",
            "-profile:v", "high"] if encoder == "libx264" else video_encoder_args()
    cmd += ["-pix_fmt", "yuv420p", "-r", str(fps), "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-t", f"{D:.3f}", "-movflags", "+faststart", str(out)]
    return cmd


def render(plan: EditPlan, src_w: int, src_h: int, ass_path: Path | None, out: Path,
           gfx: Graphics | None = None, aspect: aspects.Aspect | None = None) -> Path:
    import os

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")  # ghi tạm rồi đổi tên: huỷ giữa chừng không để video cụt
    try:
        try:
            run(build_command(plan, src_w, src_h, ass_path, tmp, gfx, aspect=aspect))
        except Exception:
            # NVENC có thể lỗi lúc chạy (hết phiên, driver WSL) -> thử lại bằng libx264.
            run(build_command(plan, src_w, src_h, ass_path, tmp, gfx, encoder="libx264", aspect=aspect))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def extract_cover(video: Path, at: float, out: Path) -> Path:
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{at:.3f}", "-i", str(video), "-frames:v", "1",
         "-q:v", "2", str(out)])
    return out

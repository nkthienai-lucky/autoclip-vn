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
from .media import run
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


def _thread_args(n: int | None = None) -> list[str]:
    from .threads import effective, ffmpeg_global_args

    return ffmpeg_global_args(effective() if n is None else n)


def _in_threads(n: int | None = None) -> list[str]:
    from .threads import effective, input_thread_args

    return input_thread_args(effective() if n is None else n)


def _stack_bg_filter(w: int, h: int) -> str:
    """Làm mờ nền ở 1/4 độ phân giải rồi phóng lên (nhanh hơn ~2.9x, PSNR ~48 dB so với boxblur full-res)."""
    bw = max(16, (w // 4) & ~1)
    bh = max(16, (h // 4) & ~1)
    return (
        f"scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
        f"crop={bw}:{bh},boxblur=8:3,eq=brightness=-0.20:saturation=0.6,"
        f"scale={w}:{h}:flags=fast_bilinear,setsar=1,format=yuv420p"
    )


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


def _apply_content_box(head: str, src_w: int, src_h: int,
                       content_box: tuple[int, int, int, int] | None) -> tuple[str, int, int]:
    if content_box is not None:
        bx, by, bw, bh = content_box
        if (bw, bh) != (src_w, src_h):
            return f"{head},crop={bw}:{bh}:{bx}:{by}", bw, bh  # bỏ viền đen trước
    return head, src_w, src_h


def _split_clip_filter(head: str, i: int, clip: Clip, src_w: int, src_h: int, W: int, H: int) -> str:
    """Chia khung dọc 2 nửa trên/dưới quanh cx và cx2 rồi ghép vstack -> [v{i}]."""
    half_h = (H // 2) & ~1
    cx2 = clip.crop.cx if clip.crop.cx2 is None else clip.crop.cx2
    cw1, ch1, x1, y1 = crop_box(src_w, src_h, clip.crop.cx, W, half_h)
    cw2, ch2, x2, y2 = crop_box(src_w, src_h, cx2, W, half_h)
    pad = f",pad={W}:{H}:0:0" if 2 * half_h < H else ""
    return (
        f"{head},split[sp{i}a][sp{i}b];"
        f"[sp{i}a]crop={cw1}:{ch1}:{x1}:{y1},scale={W}:{half_h}:flags=lanczos,setsar=1,format=yuv420p[pt{i}];"
        f"[sp{i}b]crop={cw2}:{ch2}:{x2}:{y2},scale={W}:{half_h}:flags=lanczos,setsar=1,format=yuv420p[pb{i}];"
        f"[pt{i}][pb{i}]vstack=inputs=2{pad}[v{i}]"
    )


def _format_clip_filter(head: str, i: int, clip: Clip, src_w: int, src_h: int,
                        W: int, H: int, layout: str, video_h: int, trim: str = "") -> str:
    if clip.crop.mode == "split":
        if clip.crop.cx2 is not None and layout == "fill" and H / W >= 1.5:
            split_head = f"{head},{trim}" if trim else head
            return _split_clip_filter(split_head, i, clip, src_w, src_h, W, H)
        cx2 = clip.crop.cx if clip.crop.cx2 is None else clip.crop.cx2
        cx = (clip.crop.cx + cx2) / 2
    elif clip.crop.mode in ("face", "multi"):
        cx = clip.crop.cx
    else:
        cx = 0.5
    keys = clip.crop.keys if clip.crop.mode == "face" else []
    static_crop = len(keys) < 2
    tr = f",{trim}" if trim else ""
    if layout == "stack":
        cw, ch, x, y = crop_box(src_w, src_h, cx, W, video_h)
        xe = x_expr(keys, src_w, src_h, W, video_h, x)
        if trim and static_crop:
            return (
                f"{head},{trim},split[s{i}a][s{i}b];"
                f"[s{i}a]crop={cw}:{ch}:{xe}:{y},scale={W}:{video_h}:flags=lanczos,setsar=1,format=yuv420p[f{i}];"
                f"[s{i}b]{_stack_bg_filter(W, H)}[b{i}]"
            )
        bg_trim = f"{trim}," if trim else ""
        return (
            f"{head},split[s{i}a][s{i}b];"
            f"[s{i}a]crop={cw}:{ch}:{xe}:{y}{tr},scale={W}:{video_h}:flags=lanczos,setsar=1,format=yuv420p[f{i}];"
            f"[s{i}b]{bg_trim}{_stack_bg_filter(W, H)}[b{i}]"
        )
    cw, ch, x, y = crop_box(src_w, src_h, cx, W, H)
    xe = x_expr(keys, src_w, src_h, W, H, x)
    if trim and static_crop:
        return f"{head},{trim},crop={cw}:{ch}:{xe}:{y},scale={W}:{H}:flags=lanczos,setsar=1,format=yuv420p[v{i}]"
    return f"{head},crop={cw}:{ch}:{xe}:{y}{tr},scale={W}:{H}:flags=lanczos,setsar=1,format=yuv420p[v{i}]"


def _clip_filter(i: int, clip: Clip, src_w: int, src_h: int, plan: EditPlan, layout: str, video_h: int) -> str:
    W, H, fps = plan.width, plan.height, plan.fps
    head = f"[{i}:v]setpts=PTS-STARTPTS,fps={fps},trim=duration={clip.duration:.3f},setpts=PTS-STARTPTS"
    head, src_w, src_h = _apply_content_box(head, src_w, src_h, plan.content_box)
    return _format_clip_filter(head, i, clip, src_w, src_h, W, H, layout, video_h)


def _q(path: Path) -> str:
    """Trích dẫn đường dẫn cho tham số filter ffmpeg (hai lớp giải thoát: filtergraph và tuỳ chọn filter)."""
    s = str(path).replace("\\", "/")
    return "'" + s.replace(":", r"\:").replace("'", r"'\\\''") + "'"


def _audio_inputs(plan: EditPlan) -> list[str]:
    cmd: list[str] = []
    for seg in plan.segments:
        cmd += ["-ss", f"{seg.window.start:.3f}", "-t", f"{seg.duration + 0.2:.3f}", *_in_threads(),
                "-i", plan.source_path]
    return cmd


def _audio_filters(plan: EditPlan, a0: int, *, with_loudnorm: bool = True) -> list[str]:
    """Nối tiếng các đoạn (fade nhẹ ở mỗi đầu/cuối) rồi chuẩn hoá độ to một lượt -> nhãn [aout]."""
    parts, alabels = [], []
    for j, seg in enumerate(plan.segments):
        d = seg.duration
        fo = min(0.35, d / 4)
        parts.append(
            f"[{a0 + j}:a]asetpts=PTS-STARTPTS,atrim=duration={d:.3f},"
            f"afade=t=in:st=0:d=0.12,afade=t=out:st={d - fo:.3f}:d={fo:.3f}[a{j}]"
        )
        alabels.append(f"[a{j}]")
    ln = f"loudnorm=I={plan.loudness_lufs}:TP=-1.5:LRA=11," if with_loudnorm else ""
    parts.append(
        f"{''.join(alabels)}concat=n={len(alabels)}:v=0:a=1,"
        f"{ln}aresample=48000[aout]"
    )
    return parts


def build_audio_command(plan: EditPlan, out: Path, *, raw_pcm: bool = False) -> list[str]:
    """Chỉ âm thanh (dựng một lần cho cả video): cùng cách nối + loudnorm như `build_command`, ra AAC (hoặc WAV PCM thô nếu `raw_pcm=True`)."""
    cmd = ["ffmpeg", "-y", "-v", "error", *_thread_args(), *_audio_inputs(plan)]
    codec = ["-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le"] if raw_pcm else [
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000"
    ]
    cmd += ["-filter_complex", ";".join(_audio_filters(plan, 0, with_loudnorm=not raw_pcm)),
            "-map", "[aout]", "-vn", *codec, "-t", f"{plan.duration:.3f}", str(out)]
    return cmd


def build_command(plan: EditPlan, src_w: int, src_h: int, ass_path: Path | None, out: Path,
                  gfx: Graphics | None = None, encoder: str | None = None,
                  aspect: aspects.Aspect | None = None, span: tuple[float, float] | None = None,
                  with_audio: bool = True, venc: list[str] | None = None,
                  threads_cap: int | None = None) -> list[str]:
    """Lệnh ffmpeg dựng video.

    `span=(t0, t1)` (giây, là bội của 1/fps): chỉ dựng khung [t0, t1) theo cách khớp khung tuyệt đối
    (xem `_build_span`), không có tiếng; `ass_path` khi đó phải là ASS đã cắt theo span
    (`subtitles.build_ass(..., span=...)`). `venc`: tham số encoder thay cho mặc định.
    """
    if span is not None:
        if with_audio:
            raise ValueError("span chỉ dựng hình; tiếng dựng riêng bằng build_audio_command")
        return _build_span(plan, src_w, src_h, ass_path, out, gfx or Graphics(),
                           aspect or aspects.for_size(plan.width, plan.height), span,
                           venc if venc is not None else video_encoder_args(),
                           threads_cap=threads_cap)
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
    if with_audio:
        cmd += _audio_inputs(plan)
    nxt = a0 + (len(plan.segments) if with_audio else 0)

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
        eq = ",eq=contrast=1.05:saturation=1.12" if plan.style != "classic" else ""
        if i_mask is not None:
            parts.append(f"[{i_mask}:v]format=gray,scale={plan.width}:{a.video_h}[mk]")
            parts.append("[fc][mk]alphamerge[fa]")
            parts.append(f"[bc][fa]overlay=0:0:shortest=1,format=yuv420p{eq}[vc]")
        else:
            parts.append(f"[bc][fc]overlay=0:0,format=yuv420p{eq}[vc]")
    else:
        ins = "".join(f"[v{i}]" for i in range(n))
        eq = ",eq=contrast=1.05:saturation=1.12" if plan.style != "classic" else ""
        parts.append(f"{ins}concat=n={n}:v=1:a=0{eq}[vc]")

    cur = "vc"
    if i_frame is not None:
        parts.append(f"[{cur}][{i_frame}:v]overlay=0:0:shortest=1[vf]")
        cur = "vf"
    if i_card is not None:
        fd = 0.35
        x = str(a.margin_x) if (plan.style == "classic" and a.card_x == "left") else "(W-w)/2"
        y = max(36, int(a.h * 0.07)) if plan.style != "classic" else max(0, min(a.card_y - gfx.card_h // 2, plan.height - gfx.card_h))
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

    if with_audio:
        parts += _audio_filters(plan, a0)
    cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]"]
    cmd += ["-map", "[aout]"] if with_audio else ["-an"]

    if venc is not None:
        cmd += venc
    else:
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "15M", "-bufsize", "20M",
                "-profile:v", "high"] if encoder == "libx264" else video_encoder_args()
    cmd += ["-pix_fmt", "yuv420p", "-r", str(fps)]
    if with_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-t", f"{D:.3f}", "-movflags", "+faststart", str(out)]
    return cmd


def chunk_encoder_args(venc: list[str], fps: int) -> list[str]:
    """Tham số encode cho một khối: GOP đóng, khung khoá ở đầu khối, tối đa 2 B-frame (ghép -c copy an toàn)."""
    out = list(venc) + ["-g", str(2 * fps), "-bf", "2"]
    if "libx264" in venc:
        out += ["-x264-params", "open-gop=0"]
    return out


def _with_threads(venc: list[str], threads_cap: int | None) -> list[str]:
    if threads_cap is None:
        return list(venc)
    out: list[str] = []
    skip = False
    for tok in venc:
        if skip:
            skip = False
            continue
        if tok == "-threads":
            skip = True
            continue
        out.append(tok)
    out += ["-threads", str(threads_cap)]
    return out


def _build_span(plan: EditPlan, src_w: int, src_h: int, ass_path: Path | None, out: Path, gfx: Graphics,
                a: aspects.Aspect, span: tuple[float, float], venc: list[str],
                threads_cap: int | None = None) -> list[str]:
    """Dựng khung [k0, k1) của video (k = round(t*fps)) sao cho mỗi khung giống hệt bản dựng một lượt.

    Mỗi clip chiếm khung [round(start*fps), round(end*fps)). Clip bị cắt vẫn giải mã từ `src_in` GỐC
    (cùng pha lấy mẫu `fps` như bản một khối, kể cả nguồn 24/25 fps) rồi bỏ khung bằng `trim=start_frame`;
    crop bám mặt tính theo thời gian TRONG CLIP nên đặt trước trim (không phải dời keyframe).
    """
    from .render_chunks import frame_at, span_cuts

    layout = aspects.resolve_layout(a, plan.layout)
    fps = plan.fps
    k0, k1 = frame_at(span[0], fps), frame_at(span[1], fps)
    frames = k1 - k0
    D = frames / fps
    W, H = plan.width, plan.height
    eff_venc = _with_threads(venc, threads_cap)
    cmd = ["ffmpeg", "-y", "-v", "error", *_thread_args(threads_cap)]
    cuts = span_cuts(plan, k0, k1)
    for clip, skip, n in cuts:
        cmd += ["-ss", f"{clip.src_in:.3f}", "-t", f"{(skip + n) / fps + 0.3:.3f}", *_in_threads(threads_cap),
                "-i", plan.source_path]
    nxt = len(cuts)

    def still(p: Path, dur: float) -> int:
        nonlocal nxt, cmd
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", *_in_threads(threads_cap), "-i", str(p)]
        nxt += 1
        return nxt - 1

    i_mask = still(gfx.mask_png, D + 1) if layout == "stack" and gfx.mask_png else None
    i_frame = None
    if gfx.frame_png:
        cmd += [*_in_threads(threads_cap), "-i", str(gfx.frame_png)]
        i_frame = nxt
        nxt += 1
    card_end = plan.hook_card.end if plan.hook_card else 0.0
    card_frames = frame_at(card_end, fps)
    i_card = still(gfx.card_png, card_end) if gfx.card_png and plan.hook_card and k0 < card_frames else None

    parts = []
    for i, (clip, skip, n) in enumerate(cuts):
        head = f"[{i}:v]setpts=PTS-STARTPTS,fps={fps}"
        head, sw, sh = _apply_content_box(head, src_w, src_h, plan.content_box)
        trim = f"trim=start_frame={skip}:end_frame={skip + n},setpts=PTS-STARTPTS"
        parts.append(_format_clip_filter(head, i, clip, sw, sh, W, H, layout, a.video_h, trim=trim))
    n = len(cuts)
    if layout == "stack":
        ins = "".join(f"[f{i}][b{i}]" for i in range(n))
        parts.append(f"{ins}concat=n={n}:v=2:a=0[fc][bc]")
        if i_mask is not None:
            parts.append(f"[{i_mask}:v]format=gray,scale={W}:{a.video_h}[mk]")
            parts.append("[fc][mk]alphamerge[fa]")
            parts.append("[bc][fa]overlay=0:0:shortest=1,format=yuv420p[vc0]")
        else:
            parts.append("[bc][fc]overlay=0:0,format=yuv420p[vc0]")
    else:
        ins = "".join(f"[v{i}]" for i in range(n))
        parts.append(f"{ins}concat=n={n}:v=1:a=0[vc0]")
    # Nguồn hụt vài khung ở cuối (EOF) thì lặp khung cuối; -frames:v chốt đúng số khung.
    eq = ",eq=contrast=1.05:saturation=1.12" if plan.style != "classic" else ""
    parts.append(f"[vc0]tpad=stop_mode=clone:stop_duration=1{eq}[vc]")

    cur = "vc"
    if i_frame is not None:
        parts.append(f"[{cur}][{i_frame}:v]overlay=0:0:eof_action=repeat[vf]")
        cur = "vf"
    if i_card is not None:
        fd = 0.35
        x = str(a.margin_x) if (plan.style == "classic" and a.card_x == "left") else "(W-w)/2"
        y = max(36, int(a.h * 0.07)) if plan.style != "classic" else max(0, min(a.card_y - gfx.card_h // 2, H - gfx.card_h))
        parts.append(
            f"[{i_card}:v]format=rgba,fade=t=in:st=0:d={fd}:alpha=1,"
            f"fade=t=out:st={max(0.0, card_end - fd):.3f}:d={fd}:alpha=1,"
            f"trim=start_frame={k0},setpts=PTS-STARTPTS[cd]"
        )
        parts.append(f"[{cur}][cd]overlay=x={x}:y={y}:eof_action=pass[vk]")
        cur = "vk"
    if ass_path is not None:
        parts.append(f"[{cur}]ass={_q(ass_path)}:fontsdir={_q(FONTS_DIR)}[vout]")
    else:
        parts.append(f"[{cur}]null[vout]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]", "-an", *chunk_encoder_args(eff_venc, fps),
            "-pix_fmt", "yuv420p", "-r", str(fps), "-frames:v", str(frames), "-f", "mpegts", str(out)]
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

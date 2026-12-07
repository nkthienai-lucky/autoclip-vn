"""Render lũy tiến: video chia khối ≤ CHUNK_MAX_S giây, mỗi khối khoá theo NỘI DUNG qua `Store`.

- Ranh giới khối: đầu mỗi đoạn, cuối thẻ hook, rồi chia đều khoảng dài; mọi ranh giới là bội của 1/fps.
- Khoá khối chỉ chứa những gì ảnh hưởng điểm ảnh của khối đó, theo thời gian TƯƠNG ĐỐI (clip cắt + ASS đã dời
  về gốc khối, băm đồ hoạ, bố cục, encoder, vân tay nguồn); KHÔNG có caption/hashtag/vị trí tuyệt đối. Sửa
  chữ một câu chỉ encode lại khối chứa câu đó; chèn/cắt đoạn phía trước không làm mất cache các khối phía sau.
- Âm thanh dựng một lần cho cả video (loudnorm một lượt), cache riêng.
- Ghép: concat demuxer + `-c copy` (chỉ khi codec các khối khớp nhau, không thì encode lại).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import aspects, media, threads, trace
from .config import video_encoder_args, x264_args
from .editing import EditError
from .models import Clip, EditPlan
from .store import Store, source_fingerprint
from .trace import Tracer

RENDER_VERSION: int = 1
CHUNK_MAX_S: float = 10.0

GFX_FILES = ("frame.png", "hook_card.png", "mask.png")


class ChunkVerifyError(RuntimeError):
    """Khối encode xong nhưng không kiểm được đúng số khung: không cache, không đổi encoder."""


@dataclass(frozen=True)
class Chunk:
    index: int
    t0: float
    t1: float
    frames: int


@dataclass
class RenderReport:
    video: Path
    chunks: list[dict] = field(default_factory=list)  # {index, key, cached, seconds}
    audio_cached: bool = False
    encoder: str = ""


# ---------- kế hoạch khối ----------
def frame_at(t: float, fps: int) -> int:
    """Chỉ số khung của mốc t: làm tròn nửa lên (không kiểu ngân hàng) + dung sai dấu phẩy động, để mốc x.5 khung
    của cuối clip trước và đầu clip sau luôn ra CÙNG một khung."""
    return int(math.floor(t * fps + 0.5 + 1e-6))


def plan_chunks(plan: EditPlan, max_s: float = CHUNK_MAX_S) -> list[Chunk]:
    fps = plan.fps
    n = max(1, frame_at(plan.duration, fps))
    if max_s <= 0:
        return [Chunk(0, 0.0, n / fps, n)]
    hard = {0, n}
    for seg in plan.segments:
        hard.add(frame_at(seg.start, fps))
    if plan.hook_card:
        hard.add(frame_at(plan.hook_card.end, fps))
    hard_sorted = sorted(k for k in hard if 0 <= k <= n)
    cap = max(1, int(max_s * fps + 1e-9))
    bounds: list[int] = []
    for a, b in zip(hard_sorted, hard_sorted[1:]):
        if b <= a:
            continue
        k = a
        while k < b:
            bounds.append(k)
            k += cap
    bounds.append(n)
    return [Chunk(i, a / fps, b / fps, b - a) for i, (a, b) in enumerate(zip(bounds, bounds[1:]))]


def _clip_frames(plan: EditPlan) -> list[tuple[Clip, int, int]]:
    """Mỗi clip chiếm [khung đầu của nó, khung đầu clip sau): các clip phủ kín [0, N) không chồng, không hở."""
    fps = plan.fps
    clips = plan.clips
    starts = [frame_at(c.start, fps) for c in clips] + [max(1, frame_at(plan.duration, fps))]
    return [(c, starts[i], starts[i + 1]) for i, c in enumerate(clips)]


def span_cuts(plan: EditPlan, k0: int, k1: int) -> list[tuple[Clip, int, int]]:
    """(clip GỐC, số khung bỏ ở đầu clip, số khung dùng) cho các khung [k0, k1). Clip chiếm
    [khung đầu clip, khung đầu clip sau) — cùng quy ước với bản dựng một khối nên mối nối khớp từng khung."""
    out = []
    for c, ka, kb in _clip_frames(plan):
        a, b = max(k0, ka), min(k1, kb)
        if b > a:
            out.append((c, a - ka, b - a))
    return out


def shift_crop_keys(keys: list[tuple[float, float]], delta: float) -> list[tuple[float, float]]:
    """Dời keyframe crop về gốc mới `delta` giây sau đầu clip: bỏ khoá t<delta nhưng giữ khoá gần nhất trước
    đó (đặt ở t=0) để khung vẫn ở đúng vị trí."""
    if delta <= 0:
        return [(float(t), float(cx)) for t, cx in keys]
    prior = [(t, cx) for t, cx in keys if t < delta]
    after = [(round(t - delta, 3), float(cx)) for t, cx in keys if t >= delta]
    if prior and (not after or after[0][0] > 0):
        after.insert(0, (0.0, float(prior[-1][1])))
    return after


def clips_in_span(plan: EditPlan, t0: float, t1: float) -> list[Clip]:
    """Clip cắt theo [t0, t1): `start` tương đối t0, `src_in` dịch theo phần cắt đầu, keyframe crop dời theo."""
    out = []
    for c in plan.clips:
        cs, ce = c.start, c.start + c.duration
        a, b = max(cs, t0), min(ce, t1)
        if b - a <= 1e-6:
            continue
        d = a - cs
        crop = c.crop
        if d > 1e-9 and crop.keys:
            keys = shift_crop_keys(crop.keys, d)
            upd: dict = {"keys": keys}
            if len(keys) == 1:
                upd["cx"] = keys[0][1]
            crop = crop.model_copy(update=upd)
        src_in = round(c.src_in + d, 3)
        out.append(Clip(id=c.id, src_in=src_in, src_out=round(src_in + (b - a), 3), start=round(a - t0, 3),
                        crop=crop))
    return out


# ---------- khoá ----------
def _sha(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha1(data).hexdigest()[:16]


def _f(x: float, nd: int = 3) -> str:
    return f"{float(x):.{nd}f}"


def _crop_doc(crop) -> dict:
    doc = {"mode": crop.mode, "cx": _f(crop.cx, 4), "keys": [[_f(t), _f(cx, 4)] for t, cx in crop.keys]}
    if crop.cx2 is not None:
        doc["cx2"] = _f(crop.cx2, 4)
    return doc


def encoder_id(venc: list[str]) -> str:
    """Chuỗi encoder cho khoá; bỏ `-threads N` (không đổi hình, đổi số luồng không làm mất cache)."""
    out, skip = [], False
    for x in venc:
        if skip:
            skip = False
            continue
        if x == "-threads":
            skip = True
            continue
        out.append(x)
    return " ".join(out)


# ---------- môi trường dựng (font, ffmpeg, mã nguồn render) ----------
CODE_FILES = tuple(Path(__file__).with_name(n) for n in ("render.py", "subtitles.py", "render_chunks.py",
                                                          "aspects.py", "brand_kit.py", "overlay.py"))


def _fonts_sig() -> str:
    """Tên + kích thước + mtime của mọi file font: thay/cập nhật font thì khối cũ không còn khớp."""
    from . import config

    root = Path(config.FONTS_DIR)
    items = []
    if root.is_dir():
        for f in sorted(root.rglob("*")):
            if f.is_file():
                st = f.stat()
                items.append(f"{f.relative_to(root)}:{st.st_size}:{st.st_mtime_ns}")
    return _sha("\n".join(items))


@functools.lru_cache(maxsize=1)
def _ffmpeg_version() -> str:
    """Dòng đầu `ffmpeg -version` (một lần mỗi tiến trình); lỗi -> chuỗi rỗng ổn định, không sập."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10
        ).stdout
        return out.splitlines()[0].strip() if out else ""
    except Exception:  # noqa: BLE001
        return ""


def _code_sig() -> str:
    h = hashlib.sha1()
    for f in CODE_FILES:
        h.update(f.name.encode() + b"\0")
        try:
            h.update(Path(f).read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()[:16]


def env_fingerprint() -> str:
    """Môi trường ảnh hưởng điểm ảnh nhưng không nằm trong plan: font, phiên bản ffmpeg, mã dựng."""
    return _sha("|".join((_fonts_sig(), _ffmpeg_version(), _code_sig())))


def chunk_inputs(plan: EditPlan, chunk: Chunk, aspect: aspects.Aspect, ass_text: str, gfx_hash: dict[str, str],
                 source_fp: str, encoder: str, *, env_fp: str | None = None) -> dict:
    """Mọi đầu vào ảnh hưởng điểm ảnh của khối, theo thời gian tương đối (không có index/t0/caption/hashtag)."""
    fps = plan.fps
    k0 = frame_at(chunk.t0, fps)
    k1 = k0 + chunk.frames
    layout = aspects.resolve_layout(aspect, plan.layout)
    # Đúng cách dựng thật (span_cuts): giải mã từ src_in gốc, bỏ `skip` khung, crop theo thời gian trong clip gốc.
    clips = [{"src_in": _f(c.src_in), "skip": skip, "frames": n, "crop": _crop_doc(c.crop)}
             for c, skip, n in span_cuts(plan, k0, k1)]
    gfx = {}
    if gfx_hash.get("frame.png"):
        gfx["frame"] = gfx_hash["frame.png"]
    if layout == "stack" and gfx_hash.get("mask.png"):
        gfx["mask"] = gfx_hash["mask.png"]
    card = plan.hook_card
    if card and gfx_hash.get("hook_card.png") and k0 < frame_at(card.end, fps):
        # Pha của thẻ (khung đầu khối tính từ đầu thẻ) và độ dài thẻ quyết định độ mờ dần ở từng khung.
        gfx["card"] = {"png": gfx_hash["hook_card.png"], "phase": k0, "end": _f(card.end)}
    out = {
        "clips": json.dumps(clips, sort_keys=True, separators=(",", ":")),
        "frames": chunk.frames,
        "ass": _sha(ass_text),
        "gfx": gfx,
        "layout": layout,
        "ratio": aspect.ratio,
        "geom": json.dumps(asdict(aspect), sort_keys=True, separators=(",", ":")),
        "size": [plan.width, plan.height],
        "content_box": list(plan.content_box) if plan.content_box else None,
        "fps": fps,
        "encoder": encoder,
        "source_fp": source_fp,
        "render_version": RENDER_VERSION,
        "env": env_fp if env_fp is not None else env_fingerprint(),
    }
    if plan.style != "classic":
        out["style"] = plan.style
    if plan.brand_kit_fp:
        out["brand_kit_fp"] = plan.brand_kit_fp
    return out


def chunk_key(inputs: dict) -> str:
    return Store.key("vchunk", RENDER_VERSION, **inputs)


def audio_inputs(plan: EditPlan, source_fp: str) -> dict:
    return {"windows": [[_f(s.window.start), _f(s.duration)] for s in plan.segments],
            "loudness_lufs": _f(plan.loudness_lufs, 2), "source_fp": source_fp, "render_version": RENDER_VERSION}


def store_for(plan: EditPlan) -> tuple[Store, str]:
    """Kho của nguồn (`work/.store`, cùng kho với engine) và vân tay nguồn."""
    src = Path(plan.source_path)
    if not src.is_file():
        raise EditError("Nguồn đã bị dọn (gc); hãy tạo lại video từ nguồn")
    return Store(src.parent.parent / ".store"), source_fingerprint(src)


# ---------- đồ hoạ ----------
def _ensure_gfx(plan: EditPlan, a: aspects.Aspect, layout: str, gdir: Path):
    """PNG trong gdir (thiếu thì vẽ lại theo tỉ lệ) -> (Graphics, băm nội dung theo tên file)."""
    from PIL import Image

    from .cachefs import atomic_replace
    from .overlay import frame_overlay, hook_card, stack_mask
    from .render import Graphics

    gdir.mkdir(parents=True, exist_ok=True)
    frame = gdir / "frame.png"
    if not frame.is_file():
        atomic_replace(frame, lambda tmp: frame_overlay(plan.brand, tmp, aspect=a, style=plan.style))
    card_png, card_h = None, 0
    if plan.hook_card:
        card_png = gdir / "hook_card.png"
        if not card_png.is_file():
            atomic_replace(card_png, lambda tmp: hook_card(plan.hook_card, plan.brand, tmp, aspect=a, style=plan.style))
        with Image.open(card_png) as im:
            card_h = im.height
    mask = None
    if layout == "stack":
        mask = gdir / "mask.png"
        if not mask.is_file():
            atomic_replace(mask, lambda tmp: stack_mask(tmp, aspect=a))
    used = {"frame.png": frame, "hook_card.png": card_png, "mask.png": mask}
    hashes = {name: _sha(p.read_bytes()) for name, p in used.items() if p is not None}
    return Graphics(frame_png=frame, card_png=card_png, card_h=card_h, mask_png=mask), hashes


# ---------- ghép ----------
def _codec_sig(path: Path) -> tuple | None:
    try:
        data = media.probe(path)
        v = next(s for s in data["streams"] if s.get("codec_type") == "video")
        return (v.get("codec_name"), v.get("profile"), v.get("width"), v.get("height"), v.get("pix_fmt"),
                v.get("r_frame_rate"), v.get("sample_aspect_ratio"))
    except Exception:  # noqa: BLE001 — probe lỗi: coi như không khớp, encode lại (không sập)
        return None


def _packets(path: Path) -> int | None:
    try:
        out = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                         "-show_entries", "stream=nb_read_packets", "-of", "json", str(path)]).stdout
        return int(json.loads(out)["streams"][0]["nb_read_packets"])
    except Exception:  # noqa: BLE001
        return None


def _concat(parts: list[Path], audio: Path, out: Path, frames: int, fps: int, work: Path) -> bool:
    """Ghép các khối + tiếng vào out (ghi tạm rồi đổi tên). Trả True nếu ghép -c copy."""
    from .platform_compat import concat_file_line

    lst = work / "list.txt"
    lst.write_text("".join(concat_file_line(p) for p in parts), encoding="utf-8")
    sigs = [_codec_sig(p) for p in parts]
    copy = all(s is not None for s in sigs) and len(set(sigs)) == 1
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(audio),
           "-map", "0:v:0", "-map", "1:a:0"]
    if copy:
        cmd += ["-c", "copy"]
    else:  # khối lệch tham số codec: encode lại hình, giữ tiếng
        cmd += [*x264_args(), "-pix_fmt", "yuv420p", "-r", str(fps), "-c:a", "copy"]
    cmd += ["-shortest", "-frames:v", str(frames), "-t", f"{frames / fps:.3f}", "-movflags", "+faststart",
            str(tmp)]
    try:
        media.run(cmd)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return copy


# ---------- render ----------
def render_incremental(plan: EditPlan, src_w: int, src_h: int, out: Path, *, store: Store, source_fp: str,
                       gfx_dir: Path, ratio: str = "9:16", tracer: Tracer | None = None,
                       max_s: float = CHUNK_MAX_S) -> RenderReport:
    from .render import build_audio_command, build_command
    from .subtitles import build_ass

    tr = tracer or trace.current()
    out = Path(out)
    a = aspects.get(ratio)
    if (plan.width, plan.height) != (a.w, a.h):
        plan = aspects.plan_for(plan, ratio)
    layout = aspects.resolve_layout(a, plan.layout)
    gfx, gfx_hash = _ensure_gfx(plan, a, layout, Path(gfx_dir))
    chunks = plan_chunks(plan, max_s)
    lang = plan.burn_lang or None
    asses = [build_ass(plan, a, span=(c.t0, c.t1), lang=lang).to_string("ass") for c in chunks]
    total = sum(c.frames for c in chunks)
    env_fp = env_fingerprint()

    def specs(venc: list[str]) -> list[dict]:
        enc = encoder_id(venc)
        return [chunk_inputs(plan, c, a, s, gfx_hash, source_fp, enc, env_fp=env_fp) for c, s in zip(chunks, asses)]

    def _chunk_workers(venc: list[str], miss_n: int) -> tuple[int, int | None]:
        if "libx264" not in venc or miss_n < 2:
            return 1, None
        cap = threads.effective() or (os.cpu_count() or 1)
        if cap < 4:
            return 1, None
        workers = min(miss_n, 3 if cap >= 6 else 2)
        return workers, max(1, cap // workers)

    def encode_all(venc: list[str]) -> list[tuple[Path, dict]]:
        items = list(zip(chunks, asses, specs(venc)))
        miss_n = sum(1 for _, _, inputs in items if store.find(source_fp, "vchunk", RENDER_VERSION, inputs, "chunk.ts") is None)
        workers, t_cap = _chunk_workers(venc, miss_n)

        def one(item: tuple[Chunk, str, dict]) -> tuple[Path, dict]:
            c, s, inputs = item
            key = chunk_key(inputs)
            hit = [True]

            def build(tmp: Path) -> None:
                hit[0] = False
                ass_p = tmp.with_suffix(".ass")
                ass_p.write_text(s, encoding="utf-8")
                media.run(build_command(plan, src_w, src_h, ass_p, tmp, gfx, aspect=a, span=(c.t0, c.t1),
                                        with_audio=False, venc=venc, threads_cap=t_cap))
                got = _packets(tmp)
                if got != c.frames:  # không kiểm được hoặc thiếu/thừa khung: không bao giờ cache
                    raise ChunkVerifyError(f"Khối {c.index}: {got if got is not None else 'không đếm được'} "
                                           f"khung, cần {c.frames}")

            t = time.perf_counter()
            p = store.get_or_build(source_fp, "vchunk", RENDER_VERSION, inputs, build, filename="chunk.ts")
            return p, {"index": c.index, "key": key, "cached": hit[0],
                       "seconds": round(time.perf_counter() - t, 2)}

        if workers <= 1:
            return [one(it) for it in items]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(one, items))

    venc = video_encoder_args()

    def all_cached(v: list[str]) -> bool:
        return all(store.find(source_fp, "vchunk", RENDER_VERSION, i, "chunk.ts") for i in specs(v))

    def video_stage() -> list[tuple[Path, dict]]:
        nonlocal venc
        try:
            return encode_all(venc)
        except media.FFmpegError:
            if "libx264" in venc:
                raise
            # Encoder phần cứng lỗi giữa chừng: encode lại TẤT CẢ khối bằng x264 (không trộn encoder trong một
            # video). Khối NVENC đã commit để nguyên trong Store (khoá có encoder nên không lẫn; gc dọn sau).
            venc = x264_args()
            return encode_all(venc)

    if all_cached(venc):
        tr.cached("3_khoi_video")
        parts = encode_all(venc)
    else:
        with tr.stage("3_khoi_video"):
            parts = video_stage()

    ainp = audio_inputs(plan, source_fp)
    audio_hit = store.find(source_fp, "audio", RENDER_VERSION, ainp, "audio.m4a") is not None

    def abuild(tmp: Path) -> None:
        raw_wav = tmp.with_name(f".{tmp.stem}.raw.wav")
        norm_wav = tmp.with_name(f".{tmp.stem}.norm.wav")
        try:
            media.run(build_audio_command(plan, raw_wav, raw_pcm=True))
            if raw_wav.is_file() and raw_wav.stat().st_size > 100:
                from . import audiomix

                audiomix.normalize_wav(raw_wav, norm_wav, target=plan.loudness_lufs)
                media.run([
                    "ffmpeg", "-y", "-v", "error", "-i", str(norm_wav),
                    "-vn", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(tmp),
                ])
            elif raw_wav.is_file():
                shutil.move(str(raw_wav), str(tmp))
        finally:
            raw_wav.unlink(missing_ok=True)
            norm_wav.unlink(missing_ok=True)

    if audio_hit:
        tr.cached("4_am_thanh")
        audio = store.get_or_build(source_fp, "audio", RENDER_VERSION, ainp, abuild, filename="audio.m4a")
    else:
        with tr.stage("4_am_thanh"):
            audio = store.get_or_build(source_fp, "audio", RENDER_VERSION, ainp, abuild, filename="audio.m4a")

    with tr.stage("5_ghep"):
        out.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f".{out.stem}.concat.", dir=out.parent))
        try:
            _concat([p for p, _ in parts], audio, out, total, plan.fps, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return RenderReport(video=out, chunks=[info for _, info in parts], audio_cached=audio_hit,
                        encoder=encoder_id(venc))

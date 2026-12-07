"""Điều phối chorus: các hàm thuần (chọn bố cục, plan crop, snap lời…) + rerender; chạy job qua engine."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import numpy as np
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from . import config, editing, qa, trace
from .concepts._audio_opts import AudioFields, TransFields
from .analysis.faces import FaceSampler, plan_crop
from .analysis.lyrics import transcribe_words, words_from_json3
from .analysis.shots import detect_shots
from .cachefs import atomic_replace, dir_lock, plan_lock
from .media import extract_wav
from .models import Clip, EditPlan, MediaIndex, Window, Word
from .overlay import frame_overlay, hook_card, stack_mask
from .render import extract_cover
from .subtitles import write_ass

console = Console()
INDEX_VERSION = 2
_REAL_FRAME_OVERLAY = frame_overlay
_REAL_HOOK_CARD = hook_card


@dataclass
class Options(TransFields, AudioFields):
    duration: float = 50.0
    segments: int = 2
    start: float | None = None
    forced_end: float | None = None
    forced_title: str | None = None
    forced_subtitle: str | None = None
    forced_caption: str | None = None
    forced_hashtags: list[str] | None = None
    layout: str = "auto"  # auto | fill | stack
    multi_layout: str = "stack"  # auto | split | stack | follow
    aspect: str = "9:16"
    style: str = "modern"  # preset trong CAPTION_STYLES
    brand_kit_id: str = ""
    custom_srt: str = ""
    out_suffix: str = ""
    lyrics: bool = True
    whisper_model: str | None = None  # None = theo Cài đặt (stt.local_model)
    hook_seconds: float = 5.5
    card_dark: str | None = None
    card_highlight: str | None = None
    brand: str = "TÊN KÊNH"
    tagline: str = "ÂM NHẠC • SHOWBIZ • CONCERT"
    collection: int | None = None
    work_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_WORK", "work"))
    out_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_OUT", "out"))


def build_index(source: str, work_root: Path) -> tuple[MediaIndex, Path]:
    """Nạp nguồn + phân tích nhạc (đồ thị engine: kho theo nội dung, hardlink cache cũ)."""
    from . import engine

    with trace.run():
        return engine.build_index(source, work_root)


def to_content_x(samples, box, full_w: int):
    """Đổi cx từ toạ độ cả khung sang toạ độ vùng hình (sau khi bỏ viền)."""
    if box is None:
        return samples
    bx, _, bw, _ = box
    out = []
    for s in samples:
        if s is None:
            out.append(None)
            continue
        cx = (s[0] * full_w - bx) / bw
        out.append((min(1.0, max(0.0, cx)), s[1]) if 0.0 <= cx <= 1.0 else None)
    return out


SCAN_STEP = 0.1


def plan_clips(video: Path, window: Window, box=None, offset: float = 0.0,
               prefix: str = "c", single_pass: bool = False,
               multi_layout: str = "stack", aspect_ratio: str = "9:16") -> tuple[list[Clip], list[dict]]:
    from . import aspects

    if single_pass:
        from .analysis.decode import scan_window

        scan = scan_window(video, window.start, window.end, box, sample_step=SCAN_STEP)
        shots, (fw, fh) = scan.shots, scan.size
        sampler = None
    else:
        shots = detect_shots(video, window.start, window.end)
        sampler = FaceSampler(video)
        fw, fh = sampler.w, sampler.h
    bw, bh = (box[2], box[3]) if box else (fw, fh)
    aspect = bw / bh
    asp = aspects.ASPECTS.get(aspect_ratio) or aspects.ASPECTS["9:16"]
    crop_frac = min(1.0, (bh * (asp.w / asp.h)) / bw)  # bề rộng khung fill so với vùng hình
    clips, debug = [], []
    t = offset
    try:
        for i, (a, b) in enumerate(shots):
            if sampler is None:
                n = max(2, int((b - a) * 3.0))  # cùng điểm lấy mẫu như FaceSampler cũ (3/s), chọn mẫu gần nhất
                samples = []
                inside = [x for x in scan.samples if a <= x[0] < b]
                for tt in np.linspace(a + 0.05, max(a + 0.06, b - 0.05), n):
                    grid = inside or scan.samples
                    fs = min(grid, key=lambda x: abs(x[0] - tt))[1] if grid else []
                    samples.append((float(tt - a), fs))
            else:
                samples = sampler.sample_all(a, b, box)
            crop = plan_crop(samples, aspect, crop_frac, multi_layout=multi_layout)
            clips.append(Clip(id=f"{prefix}{i + 1}", src_in=round(a, 3), src_out=round(b, 3), start=round(t, 3),
                              crop=crop))
            debug.append({"shot": [round(a, 2), round(b, 2)], "samples": len(samples),
                          "with_face": sum(1 for _, fs in samples if fs), "crop": crop.model_dump()})
            t += b - a
    finally:
        if sampler is not None:
            sampler.close()
    return clips, debug


def slug(s: str) -> str:
    s = re.sub(r"[^\w\s-]", "", s, flags=re.U).strip().lower()
    return re.sub(r"[\s_-]+", "-", s)[:50] or "clip"


def _fmt_t(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def segment_label(w: Window, total: float) -> str:
    rel = w.start / total
    if rel < 0.18:
        return "INTRO"
    if rel > 0.72:
        return "OUTRO"
    return "ĐIỆP KHÚC" if w.features.get("repetition", 0) >= 0.35 else "HIGH NOTE"


def choose_layout(clips: list[Clip], src_aspect: float, forced: str = "auto") -> str:
    """Ưu tiên 'fill' (toàn màn hình dọc, bám chủ thể) ở chế độ auto; giữ 'stack' khi được yêu cầu."""
    if forced in ("fill", "stack"):
        return forced
    return "fill"


def snap_to_lyrics(w: Window, groups: list[list[Word]], total: float,
                   before: float = 3.0, after: float = 2.5) -> Window:
    """Dời đầu/cuối đoạn về ranh giới câu hát để không mở giữa câu hay cụt cuối câu."""
    if not groups:
        return w
    starts = [g[0].start for g in groups]
    ends = [g[-1].end for g in groups]
    s_cands = [s for s in starts if w.start - before <= s <= w.start + after]
    start = min(s_cands, key=lambda s: abs(s - w.start)) - 0.25 if s_cands else w.start
    start = max(0.0, start)
    target_end = start + (w.end - w.start)
    e_cands = [e for e in ends if target_end - 4.0 <= e <= target_end + after and e > start + 8]
    end = min(e_cands, key=lambda e: abs(e - target_end)) + 0.6 if e_cands else target_end
    end = min(total, end)
    if end - start < 8:
        return w
    return w.model_copy(update={"start": round(start, 3), "end": round(end, 3),
                                "features": {**w.features, "snapped": 1.0}})


def make(source: str, opts: Options) -> dict:
    """Tạo 1 video chorus; mỏng: chạy đồ thị của engine (cùng đường chạy với server/CLI)."""
    import dataclasses

    from . import engine

    return engine.run_job("chorus", source, dataclasses.asdict(opts))


def _source_store(video_path: Path):
    """(Store, vân tay) của nguồn — cùng kho `work/.store` với engine; nguồn mất thì None."""
    from .store import Store, source_fingerprint

    try:
        return Store(Path(video_path).parent.parent / ".store"), source_fingerprint(Path(video_path))
    except OSError:
        return None


def _replan_cached(store, fp: str, video_path: Path, w: Window, box, prefix: str,
                   multi_layout: str = "stack", aspect_ratio: str = "9:16") -> list[Clip]:
    """Cắt cảnh + mặt cho một cửa sổ qua Store (khoá như engine `shots_faces`, offset 0 rồi dời sau): kéo lại
    điểm vào/ra cũ thì không tính lại."""
    import inspect

    from .analysis.faces import FACE_VERSION
    from .engine import f3

    inputs = {"start": f3(w.start), "end": f3(w.end), "box": list(box) if box else None,
              "face_version": FACE_VERSION, "single_pass": False, "prefix": prefix}
    if multi_layout != "stack":
        inputs["multi_layout"] = multi_layout
    if aspect_ratio != "9:16":
        inputs["aspect"] = aspect_ratio

    def build(tmp: Path) -> None:
        kw = {}
        sig = inspect.signature(plan_clips).parameters
        if "multi_layout" in sig:
            kw["multi_layout"] = multi_layout
        if "aspect_ratio" in sig:
            kw["aspect_ratio"] = aspect_ratio
        clips, dbg = plan_clips(video_path, w, box, offset=0.0, prefix=prefix, **kw)
        tmp.write_text(json.dumps({"clips": [c.model_dump(mode="json") for c in clips], "debug": dbg},
                                  ensure_ascii=False), encoding="utf-8")

    p = store.get_or_build(fp, "shots_faces", FACE_VERSION, inputs, build, filename="shots.json")
    return [Clip.model_validate(c) for c in json.loads(p.read_text(encoding="utf-8"))["clips"]]


def _regen_words(video_path: Path, out_dir: Path, json3: list[Path], w: Window) -> list[Word]:
    ws: list[Word] = []
    if json3:
        ws = words_from_json3(json3[0], w.start, w.end)
    if len(ws) >= 4:
        return ws

    def wav() -> Path:
        p = out_dir / f"win_{w.start:.2f}_{w.end:.2f}.wav"
        if not p.exists():
            extract_wav(video_path, p, sr=16000, start=w.start, duration=w.duration)
        return p

    found = _source_store(video_path)
    if found is not None:  # nhận lời qua Store theo cửa sổ (khoá `lyrics` như engine): cửa sổ cũ không nhận lại
        from . import engine
        from .graph import Ctx

        ctx = Ctx(store=found[0], source_fp=found[1], work=Path(video_path).parent)
        words, _ = engine.whisper_cached(ctx, w, wav, None, engine.file_fp(json3[0]) if json3 else "", "mix")
        return words
    try:
        return transcribe_words(wav())
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Bỏ qua lời:[/] {e}")
        return []


LOCK_WAIT_S = 600.0  # đợi tối đa ngần này khi tiến trình khác đang render/xuất cùng thư mục


@contextmanager
def output_lock(out_dir: Path) -> Iterator[None]:
    """Một thư mục kết quả chỉ một render/xuất tại một thời điểm (CLI và job Studio không ghi chồng gfx/sub/plan/video)."""
    with dir_lock(out_dir, "render", wait=LOCK_WAIT_S,
                  busy=f"Dự án đang được render/xuất ở tiến trình khác (CLI hoặc Studio), đã đợi "
                       f"{LOCK_WAIT_S:g} giây; hãy thử lại sau"):
        yield


EXPORTS_FILE = "exports.json"  # {tỉ lệ: {file, plan_hash, built_at}}


def ratio_file(ratio: str) -> str:
    return "video.mp4" if ratio == "9:16" else f"video_{ratio.replace(':', 'x')}.mp4"


def source_signature(out_dir: Path) -> str:
    """Dấu của thứ bản xuất được dựng từ đó: băm plan.json (Đo nốt cao: notcao_edit.json); không có cả hai thì
    kích thước + mtime video.mp4."""
    out_dir = Path(out_dir)
    for name in ("plan.json", "notcao_edit.json"):
        try:
            return hashlib.sha1((out_dir / name).read_bytes()).hexdigest()[:16]
        except OSError:
            pass
    try:
        st = (out_dir / "video.mp4").stat()
    except OSError:
        return ""
    return f"video:{st.st_size}:{st.st_mtime_ns}"


def read_exports(out_dir: Path) -> dict:
    """exports.json; thiếu hoặc hỏng thì rỗng (plan cũ chưa có file này)."""
    try:
        data = json.loads((Path(out_dir) / EXPORTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def record_export(out_dir: Path, ratio: str, signature: str) -> None:
    """Gọi trong `output_lock`, sau khi file xuất đã được ghi xong."""
    data = read_exports(out_dir)
    data[ratio] = {"file": ratio_file(ratio), "plan_hash": signature, "built_at": time.time()}
    text = json.dumps(data, ensure_ascii=False, indent=2)
    atomic_replace(Path(out_dir) / EXPORTS_FILE, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def aspect_status(out_dir: Path) -> list[dict]:
    """Trạng thái 4 tỉ lệ: `stale` = bản xuất được dựng từ plan (video) khác hiện tại hoặc không rõ nguồn gốc.
    9:16 là video.mp4, luôn đi cùng plan."""
    from . import aspects

    out_dir = Path(out_dir)
    exports, current = read_exports(out_dir), source_signature(out_dir)
    rows = []
    for a in aspects.ASPECTS.values():
        name = ratio_file(a.ratio)
        exists = (out_dir / name).is_file()
        entry = exports.get(a.ratio)
        stale = a.ratio != "9:16" and (entry.get("plan_hash") != current if entry else exists)
        row = {"ratio": a.ratio, "w": a.w, "h": a.h, "exists": exists, "stale": stale, "layouts": list(a.layouts)}
        if exists:
            row["file"] = name
        rows.append(row)
    return rows


def export_aspects(out_dir: Path, ratios: list[str]) -> list[dict]:
    """Dựng thêm `video_<tỉ lệ>.mp4` từ plan.json (khối đã cache thì không encode lại)."""
    with output_lock(out_dir):
        return export_plan_locked(out_dir, ratios)


def export_plan_locked(out_dir: Path, ratios: list[str]) -> list[dict]:
    """Như `export_aspects`, cho người gọi đã giữ `output_lock`."""
    from . import aspects, render_chunks
    from .media import video_info

    out_dir = Path(out_dir)
    tr = trace.current()
    data = (out_dir / "plan.json").read_bytes()
    plan = EditPlan.model_validate_json(data)
    signature = hashlib.sha1(data).hexdigest()[:16]
    store, fp = render_chunks.store_for(plan)  # nguồn đã dọn -> EditError
    info = video_info(Path(plan.source_path))
    done = []
    for ratio in ratios:
        a = aspects.get(ratio)
        out = out_dir / ratio_file(ratio)
        # gfx theo tỉ lệ vẽ vào thư mục tạm: gfx/ của bản 9:16 không được dùng lẫn cho khung khác.
        with tempfile.TemporaryDirectory(prefix=".gfx-", dir=out_dir) as gdir:
            rep = render_chunks.render_incremental(aspects.plan_for(plan, ratio), info["width"], info["height"], out,
                                                   store=store, source_fp=fp, gfx_dir=Path(gdir), ratio=ratio,
                                                   tracer=tr)
        report = qa.check(out, plan.duration, plan.loudness_lufs, size=(a.w, a.h))
        record_export(out_dir, ratio, signature)
        encoded = sum(1 for c in rep.chunks if not c["cached"])
        done.append({"ratio": ratio, "file": out.name, "cached": encoded == 0,
                     "chunks": {"total": len(rep.chunks), "encoded": encoded}, "qa": report})
    return done


def rerender(out_dir: Path, edits: dict, on_plan: Callable[[bytes], None] | None = None) -> dict:
    """`on_plan(nội dung plan.json mới)` được gọi ngay khi thay plan.json, trong khoá plan (render từ bản nháp
    dùng nó để lịch sử không coi đây là thay đổi từ ngoài)."""
    with trace.run(), output_lock(out_dir):
        return _rerender(out_dir, edits, on_plan)


def _rerender(out_dir: Path, edits: dict, on_plan: Callable[[bytes], None] | None = None) -> dict:
    """Áp chỉnh sửa của người dùng lên plan.json rồi render lại LŨY TIẾN: chỉ encode các khối có nội dung đổi
    (`render_chunks`); cắt cảnh/mặt/lời theo cửa sổ đi qua Store.

    edits: xem `editing.apply_edits` (đã qua `clean_edits`).
    An toàn: kiểm biên theo độ dài nguồn; video/plan chỉ được thay SAU khi render thành công.
    """
    from . import aspects, render_chunks
    from .media import video_info

    tr = trace.current()
    out_dir = Path(out_dir)
    with tr.stage("1_ap_chinh_sua"):
        old = EditPlan.model_validate_json((out_dir / "plan.json").read_text(encoding="utf-8"))
        video_path = Path(old.source_path)
        store, fp = render_chunks.store_for(old)
        info = video_info(video_path)
        src_w, src_h = info["width"], info["height"]
        json3 = sorted(video_path.parent.glob("subs*.json3"))
        old_aspect = aspects.for_size(old.width, old.height).ratio
        old_multi = getattr(old, "multi_layout", "stack") or "stack"
        applied = editing.apply_edits(
            old, edits, src_dur=info["duration"],
            replan=lambda w, offset, prefix: _replan_cached(
                store, fp, video_path, w, old.content_box, prefix,
                multi_layout=old_multi, aspect_ratio=old_aspect,
            ),
            regen_words=lambda w: _regen_words(video_path, out_dir, json3, w))
        plan = applied.plan
        for msg in applied.warnings:
            console.print(f"[yellow]Cảnh báo:[/] {escape(msg)}")

    with tr.stage("2_do_hoa_sub"):
        from . import subtrans

        lang_warn: list[str] = []
        if plan.burn_lang:
            write_ass(plan, out_dir / "subs.ass", lang=plan.burn_lang, warnings=lang_warn)
        else:
            write_ass(plan, out_dir / "subs.ass")
        applied.warnings.extend(lang_warn)
        if plan.tracks:
            subtrans.write_sidecars(plan, out_dir)
        gdir = out_dir / "gfx"
        gdir.mkdir(exist_ok=True)
        card = plan.hook_card
        aspect = aspects.for_size(plan.width, plan.height)
        card_kw = {"style": plan.style} if hook_card is _REAL_HOOK_CARD else {}
        frame_kw = {"style": plan.style} if frame_overlay is _REAL_FRAME_OVERLAY else {}
        if card:
            hook_card(card, plan.brand, gdir / "hook_card.png", aspect=aspect, **card_kw)
        else:
            (gdir / "hook_card.png").unlink(missing_ok=True)
        frame_overlay(plan.brand, gdir / "frame.png", aspect=aspect, **frame_kw)
        stack_mask(gdir / "mask.png", aspect=aspect)

    rep = render_chunks.render_incremental(plan, src_w, src_h, out_dir / "video.mp4", store=store, source_fp=fp,
                                           gfx_dir=gdir, ratio=aspect.ratio, tracer=tr)  # ghi nguyên tử
    video = out_dir / "video.mp4"
    with tr.stage("6_qa"):
        # Chỉ khi render thành công mới cập nhật plan và xoá các bản xuất tỉ lệ khác (đã cũ).
        data = plan.model_dump_json(indent=2).encode("utf-8")
        with plan_lock(out_dir):
            atomic_replace(out_dir / "plan.json", lambda tmp: tmp.write_bytes(data))
            if on_plan is not None:
                on_plan(data)
        for stale in out_dir.glob("video_*.mp4"):
            stale.unlink(missing_ok=True)
        extract_cover(video, min(2.0, (card.end if card else 2.0) / 2), out_dir / "cover.jpg")
        report = qa.check(video, plan.duration, plan.loudness_lufs, size=(plan.width, plan.height))
        (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "caption.txt").write_text(" ".join(filter(None, [plan.caption, " ".join(plan.hashtags)])) + "\n",
                                             encoding="utf-8")
    return {"out_dir": str(out_dir), "video": str(video), "qa": report, "replanned": bool(applied.changed),
            "warnings": applied.warnings, "timings": dict(tr.timings),
            "chunks": {"total": len(rep.chunks), "encoded": sum(1 for c in rep.chunks if not c["cached"]),
                       "encoded_idx": [c["index"] for c in rep.chunks if not c["cached"]],
                       "audio_cached": rep.audio_cached}}

"""Điều phối chorus: các hàm thuần (chọn bố cục, plan crop, snap lời…) + rerender; chạy job qua engine."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
import numpy as np
from pathlib import Path

from rich.console import Console

from . import qa, trace
from .analysis.faces import FaceSampler, plan_crop
from .analysis.lyrics import transcribe_words, words_from_json3
from .analysis.shots import detect_shots
from .media import extract_wav
from .models import Brand, Clip, EditPlan, MediaIndex, Window, Word
from .overlay import frame_overlay, hook_card, stack_mask
from .render import Graphics, extract_cover, render
from .subtitles import words_to_lines, write_ass

console = Console()
INDEX_VERSION = 2


@dataclass
class Options:
    duration: float = 50.0
    segments: int = 2
    start: float | None = None
    layout: str = "auto"  # auto | fill | stack
    lyrics: bool = True
    whisper_model: str | None = None  # None = theo Cài đặt (stt.local_model)
    hook_seconds: float = 5.5
    card_dark: str | None = None
    card_highlight: str | None = None
    brand: str = "TÊN KÊNH"
    tagline: str = "ÂM NHẠC • SHOWBIZ • CONCERT"
    collection: int | None = None
    work_dir: Path = Path("work")
    out_dir: Path = Path("out")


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
               prefix: str = "c", single_pass: bool = False) -> tuple[list[Clip], list[dict]]:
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
    crop_frac = min(1.0, (bh * 9 / 16) / bw)  # bề rộng khung fill so với vùng hình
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
            crop = plan_crop(samples, aspect, crop_frac)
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
    """fill khi hầu hết shot có mặt rõ (crop dọc đẹp), ngược lại stack (video trên + nền mờ dưới)."""
    if forced in ("fill", "stack"):
        return forced
    if src_aspect <= 0.6:
        return "fill"
    total = sum(c.duration for c in clips) or 1.0
    face_t = sum(c.duration for c in clips if c.crop.mode in ("face", "center"))
    return "fill" if face_t / total >= 0.7 else "stack"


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


def _regen_words(video_path: Path, out_dir: Path, json3: list[Path], w: Window) -> list[Word]:
    ws: list[Word] = []
    if json3:
        ws = words_from_json3(json3[0], w.start, w.end)
    if len(ws) < 4:
        wav = out_dir / f"win_{w.start:.2f}_{w.end:.2f}.wav"
        if not wav.exists():
            extract_wav(video_path, wav, sr=16000, start=w.start, duration=w.duration)
        try:
            ws = transcribe_words(wav)
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]Bỏ qua lời:[/] {e}")
            ws = []
    return ws


def rerender(out_dir: Path, edits: dict) -> dict:
    with trace.run():
        return _rerender(out_dir, edits)


def _rerender(out_dir: Path, edits: dict) -> dict:
    """Áp chỉnh sửa của người dùng lên plan.json rồi render lại (không phân tích lại nếu không đổi đoạn).

    edits: hook{dark,highlight}, brand{name,tagline,collection}, layout, caption, hashtags,
           segments[{id,title,subtitle,start,end}], lines[{index,text}]
    An toàn: kiểm biên theo độ dài nguồn; video/plan chỉ được thay SAU khi render thành công.
    """
    import math

    from .cachefs import atomic_replace
    from .media import video_info

    tr = trace.current()
    out_dir = Path(out_dir)
    with tr.stage("1_ap_chinh_sua"):
        plan = EditPlan.model_validate_json((out_dir / "plan.json").read_text(encoding="utf-8"))
        video_path = Path(plan.source_path)
        info = video_info(video_path)
        src_w, src_h, src_dur = info["width"], info["height"], info["duration"]

        if h := edits.get("hook"):
            if plan.hook_card:
                plan.hook_card.dark = h.get("dark", plan.hook_card.dark)
                plan.hook_card.highlight = h.get("highlight", plan.hook_card.highlight)
        if b := edits.get("brand"):
            plan.brand = Brand(**{**plan.brand.model_dump(), **b})
        if edits.get("layout") in ("fill", "stack"):
            plan.layout = edits["layout"]
        if "caption" in edits:
            plan.caption = edits["caption"]
        if "hashtags" in edits:
            plan.hashtags = [h if h.startswith("#") else f"#{h}" for h in (x.strip() for x in edits["hashtags"]) if h]

        # Sửa lời theo chỉ số của bản cũ, TRƯỚC khi có thể dựng lại lời (không bị mất khi đổi đoạn khác).
        for item in edits.get("lines", []):
            i = int(item["index"])
            if 0 <= i < len(plan.lines) and item.get("text", "").strip():
                plan.lines[i].text = item["text"].strip()

        seg_edits = {s["id"]: s for s in edits.get("segments", [])}
        old = [(seg.start, seg.window.duration) for seg in plan.segments]
        changed: list[bool] = []
        t = 0.0
        for seg in plan.segments:
            e = seg_edits.get(seg.id, {})
            seg.title = e.get("title", seg.title)
            seg.subtitle = e.get("subtitle", seg.subtitle)
            ns, ne = float(e.get("start", seg.window.start)), float(e.get("end", seg.window.end))
            if not (math.isfinite(ns) and math.isfinite(ne)):
                raise ValueError(f"Đoạn {seg.id}: thời gian không hợp lệ")
            diff = abs(ns - seg.window.start) > 1e-3 or abs(ne - seg.window.end) > 1e-3
            if diff:
                if ns < 0 or ne > src_dur + 0.05:
                    raise ValueError(f"Đoạn {seg.id}: ngoài độ dài nguồn (0–{src_dur:.1f}s)")
                if not 3 <= ne - ns <= 120:
                    raise ValueError(f"Đoạn {seg.id}: độ dài phải từ 3 đến 120 giây")
                seg.window = Window(start=ns, end=min(ne, src_dur), score=seg.window.score, features=seg.window.features)
                seg.clips, _ = plan_clips(video_path, seg.window, plan.content_box, offset=t, prefix=f"{seg.id}c")
            else:  # dời clip theo vị trí mới trên timeline
                for c in seg.clips:
                    c.start = round(t + (c.start - seg.start), 3)
            changed.append(diff)
            seg.start = round(t, 3)
            t += seg.window.duration
        if t > 300:
            raise ValueError("Tổng độ dài vượt 300 giây")

        if any(changed):
            # Chỉ dựng lại lời cho đoạn đổi; đoạn giữ nguyên thì giữ lời (kể cả lời đã sửa) và dời theo timeline mới.
            json3 = sorted(video_path.parent.glob("subs*.json3"))
            keep_src = plan.lyrics_source
            new_lines, regenerated = [], False
            for seg, was_changed, (o_start, o_dur) in zip(plan.segments, changed, old):
                if not was_changed:
                    for ln in plan.lines:
                        mid = (ln.start + ln.end) / 2
                        if o_start <= mid < o_start + o_dur:
                            new_lines.append(ln.model_copy(update={"start": round(ln.start + seg.start - o_start, 3),
                                                                   "end": round(ln.end + seg.start - o_start, 3)}))
                elif keep_src != "none":
                    ws = _regen_words(video_path, out_dir, json3, seg.window)
                    regenerated = regenerated or bool(ws)
                    new_lines += words_to_lines([Word(w=x.w, start=round(x.start + seg.start, 3),
                                                      end=round(x.end + seg.start, 3)) for x in ws])
            plan.lines = new_lines
            if regenerated and keep_src == "none":
                plan.lyrics_source = "whisper"
        if plan.hook_card:
            plan.hook_card.end = round(min(5.5, plan.duration * 0.4), 3)  # tính lại, không chỉ co lại
        plan = EditPlan.model_validate(plan.model_dump())  # kiểm tra lại tính liên tục

    with tr.stage("2_do_hoa_sub"):
        ass = write_ass(plan, out_dir / "subs.ass")
        gdir = out_dir / "gfx"
        gdir.mkdir(exist_ok=True)
        card = plan.hook_card
        card_png, card_h = hook_card(card, plan.brand, gdir / "hook_card.png") if card else (None, 0)
        gfx = Graphics(frame_png=frame_overlay(plan.brand, gdir / "frame.png"), card_png=card_png, card_h=card_h,
                       mask_png=stack_mask(gdir / "mask.png"))
    with tr.stage("3_render"):
        video = render(plan, src_w, src_h, ass, out_dir / "video.mp4", gfx)  # ghi nguyên tử
        # Chỉ khi render thành công mới cập nhật plan và xoá các bản xuất tỉ lệ khác (đã cũ).
        atomic_replace(out_dir / "plan.json", lambda tmp: tmp.write_text(plan.model_dump_json(indent=2), encoding="utf-8"))
        for stale in out_dir.glob("video_*.mp4"):
            stale.unlink(missing_ok=True)
        extract_cover(video, min(2.0, (card.end if card else 2.0) / 2), out_dir / "cover.jpg")
    with tr.stage("4_qa"):
        report = qa.check(video, plan.duration, plan.loudness_lufs)
        (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "caption.txt").write_text(" ".join(filter(None, [plan.caption, " ".join(plan.hashtags)])) + "\n",
                                             encoding="utf-8")
    return {"out_dir": str(out_dir), "video": str(video), "qa": report, "replanned": any(changed),
            "timings": dict(tr.timings)}

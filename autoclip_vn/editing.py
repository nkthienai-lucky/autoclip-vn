"""Mô hình chỉnh sửa thuần: kiểm tra + áp chỉnh sửa (timeline, lời, chữ) lên EditPlan.

Không I/O: cắt cảnh/nhận mặt (`replan`) và nhận lời (`regen_words`) do người gọi tiêm vào.
Dùng chung cho API, CLI và bản nháp server-side; trạng thái đầy đủ của một dự án là `plan_to_doc`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from .models import CAPTION_STYLES, Brand, Clip, EditPlan, LyricLine, Segment, Window, Word
from .subtitles import words_to_lines

MIN_SEG_S = 3.0
MAX_SEG_S = 120.0
MAX_SEGS = 8
MAX_TOTAL_S = 300.0
MIN_CUE_S = 0.3
MAX_CUES = 500
MAX_CUE_CHARS = 300

# Giới hạn chữ (clean_edits và plan_to_doc dùng chung để tài liệu luôn nhận lại được).
MAX_HOOK_CHARS = 300
MAX_BRAND_CHARS = 120
MAX_TITLE_CHARS = 200
MAX_CAPTION_CHARS = 2200
MAX_HASHTAGS = 40
MAX_HASHTAG_CHARS = 60

NEW_ID = re.compile(r"new:\w{1,16}", re.ASCII)
SEG_ID = re.compile(r"new:\w{1,16}|\w{1,32}", re.ASCII)
# Id do trình tạo đặt (s1, s2…): đoạn đã bị xoá khỏi plan vẫn được khôi phục từ lịch sử bản nháp.
_RESTORABLE_ID = re.compile(r"s\d{1,3}", re.ASCII)

_TOL = 1e-6  # sai số dấu phẩy động khi so độ dài
_CHANGE = 1e-3  # lệch hơn mức này mới coi là đổi cửa sổ nguồn


class EditError(ValueError):
    """Chỉnh sửa không hợp lệ (thông báo tiếng Việt, hiện thẳng cho người dùng)."""


@dataclass
class Applied:
    plan: EditPlan
    changed: list[str]  # id đoạn có cửa sổ nguồn đổi hoặc mới
    warnings: list[str]


def _finite(v) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # int quá lớn để đổi sang float
        return False


def _fit_cues(cues: list, total: float, strict: bool) -> tuple[list[LyricLine], list[str]]:
    """Sắp theo start, cắt đuôi cue chồng, kẹp end về `total`. Cue hỏng: strict → EditError, ngược lại bỏ."""
    warnings: list[str] = []

    def reject(n: int, why: str) -> None:
        if strict:
            raise EditError(f"Lời #{n}: {why}")
        warnings.append(f"Bỏ lời #{n}: {why}")

    items: list[list] = []  # [start, end, text, số thứ tự]
    for n, c in enumerate(cues, 1):
        s, e, text = (c.get("start"), c.get("end"), c.get("text")) if isinstance(c, dict) else (None, None, None)
        if not (_finite(s) and _finite(e) and s >= 0 and isinstance(text, str)):
            reject(n, "thời gian không hợp lệ")
        elif e <= s:
            reject(n, "kết thúc phải sau bắt đầu")
        elif not text.strip():
            warnings.append(f"Bỏ lời #{n}: không có chữ")
        else:
            items.append([float(s), float(e), text.strip(), n])
    items.sort(key=lambda x: x[0])
    for a, b in zip(items, items[1:]):
        if a[1] > b[0]:
            if a[1] - b[0] > _CHANGE:
                warnings.append(f"Lời #{a[3]} chồng lời #{b[3]}: cắt đuôi tại {b[0]:.2f}s")
            a[1] = b[0]
    lines: list[LyricLine] = []
    for s, e, text, n in items:
        if s >= total:
            reject(n, f"bắt đầu ngoài độ dài video ({total:.1f}s)")
            continue
        if e > total:
            if e - total > _CHANGE:
                warnings.append(f"Lời #{n}: cắt về cuối video ({total:.1f}s)")
            e = total
        if e - s < MIN_CUE_S - _TOL:
            reject(n, f"ngắn hơn {MIN_CUE_S} giây")
            continue
        lines.append(LyricLine(text=text, start=s, end=e))
    return lines, warnings


def normalize_cues(cues: list[dict], total: float) -> tuple[list[LyricLine], list[str]]:
    """Lời thay toàn bộ → (dòng đã sắp xếp, không chồng nhau, trong 0..total) + cảnh báo."""
    if len(cues) > MAX_CUES:
        raise EditError(f"Tối đa {MAX_CUES} câu lời")
    return _fit_cues(cues, total, strict=True)


def plan_to_doc(plan: EditPlan, warnings: list[str] | None = None) -> dict:
    """Trạng thái chỉnh sửa đầy đủ của plan, cùng định dạng `clean_edits` nhận lại.

    Plan hợp lệ đi vòng không mất gì; dữ liệu cũ vượt giới hạn (chữ quá dài, lời chồng/ngoài video) được cắt gọn,
    mỗi chỗ cắt/bỏ ghi một cảnh báo vào `warnings` (nếu người gọi truyền vào).
    """
    notes: list[str] = []

    def cut(s: str, n: int, what: str) -> str:
        out = s.replace("\x00", "")[:n]
        if out != s:
            notes.append(f"{what}: cắt gọn (tối đa {n} ký tự, bỏ ký tự rỗng)")
        return out

    def capped(items: list, n: int, what: str) -> list:
        if len(items) > n:
            notes.append(f"{what}: chỉ giữ {n}/{len(items)} mục đầu")
        return items[:n]

    raw = [l.model_dump() | {"text": cut(l.text, MAX_CUE_CHARS, f"Lời #{i}")} for i, l in enumerate(plan.lines, 1)]
    lines, cue_notes = _fit_cues(raw, min(plan.duration, MAX_TOTAL_S), strict=False)
    notes += cue_notes
    b, card = plan.brand, plan.hook_card
    collection = b.collection if b.collection is not None and 1 <= b.collection <= 9999 else None
    if collection != b.collection:
        notes.append("brand.collection ngoài 1..9999: bỏ")
    doc = {
        "timeline": [{"id": s.id, "start": s.window.start, "end": s.window.end,
                      "title": cut(s.title, MAX_TITLE_CHARS, f"Đoạn {s.id}: tiêu đề"),
                      "subtitle": cut(s.subtitle, MAX_TITLE_CHARS, f"Đoạn {s.id}: phụ đề")} for s in plan.segments],
        "cues": [{"start": l.start, "end": l.end, "text": l.text} for l in capped(lines, MAX_CUES, "lời")],
        "hook": {"dark": cut(card.dark, MAX_HOOK_CHARS, "hook.dark"),
                 "highlight": cut(card.highlight, MAX_HOOK_CHARS, "hook.highlight")} if card else {},
        "brand": {"name": cut(b.name, MAX_BRAND_CHARS, "brand.name"),
                  "tagline": cut(b.tagline, MAX_BRAND_CHARS, "brand.tagline"), "collection": collection},
        "layout": plan.layout,
        "caption": cut(plan.caption, MAX_CAPTION_CHARS, "caption"),
        "hashtags": [cut(h, MAX_HASHTAG_CHARS, f"hashtag #{i}")
                     for i, h in enumerate(capped(plan.hashtags, MAX_HASHTAGS, "hashtags"), 1)],
    }
    if warnings is not None:
        warnings += notes
    return doc


@dataclass
class _Target:
    """Một đoạn của timeline mới: đoạn cũ (None = đoạn mới) + giá trị mong muốn."""
    id: str
    old: Segment | None
    start: float
    end: float
    title: str
    subtitle: str
    changed: bool = False


def _target(old: Segment | None, sid: str, e: dict) -> _Target:
    start = e.get("start", old.window.start if old else None)
    end = e.get("end", old.window.end if old else None)
    if not (_finite(start) and _finite(end)):
        raise EditError(f"Đoạn {sid}: thời gian không hợp lệ")
    changed = old is None or abs(start - old.window.start) > _CHANGE or abs(end - old.window.end) > _CHANGE
    return _Target(sid, old, float(start), float(end), e.get("title", old.title if old else ""),
                   e.get("subtitle", old.subtitle if old else ""), changed)


def _targets(plan: EditPlan, edits: dict, warnings: list[str]) -> list[_Target]:
    if "timeline" not in edits:  # kiểu vá cũ: giữ nguyên danh sách đoạn, id lạ bị bỏ qua
        patch = {s["id"]: s for s in edits.get("segments", [])}
        return [_target(seg, seg.id, patch.get(seg.id, {})) for seg in plan.segments]
    timeline = edits["timeline"]
    if not isinstance(timeline, list) or not 1 <= len(timeline) <= MAX_SEGS:
        raise EditError(f"Timeline cần từ 1 đến {MAX_SEGS} đoạn")
    by_id = {s.id: s for s in plan.segments}
    out: list[_Target] = []
    seen: set[str] = set()
    for item in timeline:
        sid = item.get("id") if isinstance(item, dict) else None
        if not isinstance(sid, str):
            raise EditError("Timeline: mỗi đoạn cần id")
        if sid in seen:
            raise EditError(f"Đoạn {sid}: id bị lặp")
        seen.add(sid)
        old = by_id.get(sid)
        if old is None and not NEW_ID.fullmatch(sid):
            if not _RESTORABLE_ID.fullmatch(sid):
                raise EditError(f"Đoạn {sid}: id không tồn tại (đoạn mới dùng new:<tên>)")
            warnings.append(f"Đoạn {sid} không còn trong kế hoạch hiện tại: dựng lại từ nguồn")
        out.append(_target(old, sid, item))
    return out


def _check_windows(targets: list[_Target], src_dur: float) -> None:
    """Kiểm hết mọi đoạn TRƯỚC khi cắt cảnh. Đoạn giữ nguyên cửa sổ không bị kiểm lại."""
    total = 0.0
    for t in targets:
        if t.changed:
            if t.start < 0 or t.end > src_dur + 0.05:
                raise EditError(f"Đoạn {t.id}: ngoài độ dài nguồn (0–{src_dur:.1f}s)")
            end = min(t.end, src_dur)  # kiểm độ dài SAU khi kẹp về cuối nguồn
            if not MIN_SEG_S - _TOL <= end - t.start <= MAX_SEG_S + _TOL:
                raise EditError(f"Đoạn {t.id}: độ dài phải từ {MIN_SEG_S:g} đến {MAX_SEG_S:g} giây")
            t.start, t.end = round(t.start, 3), round(end, 3)
        else:
            t.start, t.end = t.old.window.start, t.old.window.end
        total += t.end - t.start
    if total > MAX_TOTAL_S + _TOL:
        raise EditError(f"Tổng độ dài vượt {MAX_TOTAL_S:g} giây")


def _overlap_warnings(targets: list[_Target]) -> list[str]:
    out = []
    for i, a in enumerate(targets):
        for b in targets[i + 1:]:
            shared = min(a.end, b.end) - max(a.start, b.start)
            if shared > 0.05:
                out.append(f"Đoạn {a.id} và {b.id} trùng {shared:.1f}s nguồn (video sẽ lặp lại đoạn này)")
    return out


def _build_segments(targets: list[_Target], replan: Callable[[Window, float, str], list[Clip]]) -> list[Segment]:
    segments: list[Segment] = []
    t = 0.0  # theo tổng thời lượng clip, đúng như EditPlan kiểm tính liên tục
    for x in targets:
        if x.changed:
            old = x.old.window if x.old else None
            window = Window(start=x.start, end=x.end, score=old.score if old else 0.0,
                            features=dict(old.features) if old else {})
            clips = replan(window, t, f"{x.id}c")
            if not clips:
                raise EditError(f"Đoạn {x.id}: không dựng được cảnh nào")
        else:
            window, clips = x.old.window, x.old.clips
        start = round(t, 3)
        placed = []
        for c in clips:  # dời clip theo vị trí mới trên timeline
            placed.append(c.model_copy(update={"start": round(t, 3)}))
            t += c.duration
        segments.append(Segment(id=x.id, window=window, title=x.title, subtitle=x.subtitle, clips=placed,
                                start=start))
    return segments


def _carry_lines(old_lines: list[LyricLine], targets: list[_Target], segments: list[Segment], source: str,
                 regen_words: Callable[[Window], list[Word]], warnings: list[str]) -> list[LyricLine]:
    """Đoạn giữ nguyên thì giữ lời (kể cả lời đã sửa) và dời theo timeline mới; chỉ đoạn đổi mới nhận lời lại.

    Câu vắt qua ranh giới đoạn được kẹp vào đúng đoạn của nó (sau đổi thứ tự/xoá không thành âm hay đè đoạn khác).
    """
    out: list[LyricLine] = []
    for x, seg in zip(targets, segments):
        lines: list[LyricLine] = []
        if not x.changed:
            o_start, o_dur = x.old.start, x.old.window.duration
            lines = [ln.model_copy(update={"start": ln.start + seg.start - o_start, "end": ln.end + seg.start - o_start})
                     for ln in old_lines if o_start <= (ln.start + ln.end) / 2 < o_start + o_dur]
        elif source != "none":
            lines = words_to_lines([Word(w=w.w, start=round(w.start + seg.start, 3), end=round(w.end + seg.start, 3))
                                    for w in regen_words(seg.window)])
        for ln in lines:
            start, end = round(max(ln.start, seg.start), 3), round(min(ln.end, seg.end), 3)
            if end > start:
                out.append(ln.model_copy(update={"start": start, "end": end}))
            else:
                warnings.append(f"Đoạn {seg.id}: bỏ câu lời nằm ngoài đoạn ({ln.text[:40]})")
    return out


def apply_edits(plan: EditPlan, edits: dict, *, src_dur: float,
                replan: Callable[[Window, float, str], list[Clip]],
                regen_words: Callable[[Window], list[Word]]) -> Applied:
    """Áp `edits` (đã qua clean_edits) lên bản sao của plan.

    edits: hook, brand, layout, caption, hashtags; đoạn: `segments` (vá theo id) HOẶC `timeline` (thay toàn bộ,
    có thứ tự); lời: `lines` (sửa chữ theo chỉ số) HOẶC `cues` (thay toàn bộ, theo timeline mới).
    """
    for a, b in (("timeline", "segments"), ("cues", "lines")):
        if a in edits and b in edits:
            raise EditError(f"{a} và {b} không dùng cùng lúc")
    plan = plan.model_copy(deep=True)
    warnings: list[str] = []

    if h := edits.get("hook"):
        if plan.hook_card:
            plan.hook_card.dark = h.get("dark", plan.hook_card.dark)
            plan.hook_card.highlight = h.get("highlight", plan.hook_card.highlight)
    if b := edits.get("brand"):
        plan.brand = Brand(**{**plan.brand.model_dump(), **b})
    if edits.get("layout") in ("fill", "stack"):
        plan.layout = edits["layout"]
    if edits.get("style") in CAPTION_STYLES:
        plan.style = edits["style"]
    if "brand_kit_id" in edits:
        bk_id = str(edits["brand_kit_id"] or "").strip()
        if bk_id:
            from .brand_kit import brand_kit_fp, resolve_brand_kit

            kit = resolve_brand_kit(kit_id=bk_id)
            if kit is None:
                raise EditError(f"Không tìm thấy Brand Kit: {bk_id}")
            plan.brand_kit = kit
            plan.brand_kit_id = kit.id
            plan.brand_kit_fp = brand_kit_fp(kit)
            if "style" not in edits and plan.style == "classic":
                plan.style = kit.caption_style
        else:
            plan.brand_kit = None
            plan.brand_kit_id = ""
            plan.brand_kit_fp = "none"
    if "caption" in edits:
        plan.caption = edits["caption"]
    if "hashtags" in edits:
        plan.hashtags = [h if h.startswith("#") else f"#{h}" for h in (x.strip() for x in edits["hashtags"]) if h]

    # Sửa lời theo chỉ số của bản cũ, TRƯỚC khi có thể dựng lại lời (không bị mất khi đổi đoạn khác).
    for item in edits.get("lines", []):
        i = int(item["index"])
        if 0 <= i < len(plan.lines) and item.get("text", "").strip():
            plan.lines[i].text = item["text"].strip()

    targets = _targets(plan, edits, warnings)
    _check_windows(targets, src_dur)
    if "timeline" in edits or "segments" in edits:
        warnings += _overlap_warnings(targets)
    changed = [x.id for x in targets if x.changed]
    moved = bool(changed) or [x.id for x in targets] != [s.id for s in plan.segments]
    plan.segments = _build_segments(targets, replan)

    if crops := edits.get("clip_crops"):
        by_cid = (
            {item["id"]: item for item in crops if isinstance(item, dict) and isinstance(item.get("id"), str)}
            if isinstance(crops, list)
            else crops
        )
        if isinstance(by_cid, dict):
            for seg in plan.segments:
                updated_clips: list[Clip] = []
                for c in seg.clips:
                    ov = by_cid.get(c.id)
                    if isinstance(ov, dict):
                        upd: dict = {}
                        if ov.get("mode") in ("face", "center", "blur", "multi", "split"):
                            upd["mode"] = ov["mode"]
                            if ov["mode"] != "face":
                                upd["keys"] = []
                        if "cx" in ov and _finite(ov["cx"]):
                            upd["cx"] = max(0.0, min(1.0, float(ov["cx"])))
                        if "cx2" in ov:
                            if ov["cx2"] is None:
                                upd["cx2"] = None
                            elif _finite(ov["cx2"]):
                                upd["cx2"] = max(0.0, min(1.0, float(ov["cx2"])))
                        if upd:
                            c = c.model_copy(update={"crop": c.crop.model_copy(update=upd)})
                    updated_clips.append(c)
                seg.clips = updated_clips

    if "cues" in edits:
        plan.lines, cue_warnings = normalize_cues(edits["cues"], plan.duration)
        warnings += cue_warnings
    elif moved:
        lines = _carry_lines(plan.lines, targets, plan.segments, plan.lyrics_source, regen_words, warnings)
        if "timeline" in edits:  # lời cũ có thể chồng nhau/quá ngắn sau khi kẹp: dọn và báo lại
            lines, fit_warnings = _fit_cues([l.model_dump() for l in lines], plan.duration, strict=False)
            warnings += fit_warnings
        plan.lines = lines
    if plan.hook_card:
        # Giữ độ dài thẻ hook người dùng đã chọn, chỉ co lại khi video quá ngắn.
        plan.hook_card.end = round(min(plan.hook_card.end, plan.duration * 0.4), 3)
    return Applied(EditPlan.model_validate(plan.model_dump()), changed, warnings)  # kiểm lại tính liên tục

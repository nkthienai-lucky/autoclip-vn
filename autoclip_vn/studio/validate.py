"""Kiểm tra dữ liệu từ client: nguồn, tuỳ chọn job, chỉnh sửa dự án."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .. import editing
from ..concepts import registry
from ..ingest import ALLOWED_EXT



def __getattr__(name: str):  # KINDS suy ra từ registry (tương thích import cũ)
    if name == "KINDS":
        return set(registry.kinds())
    raise AttributeError(name)


def _num(v, lo: float, hi: float, name: str, integer: bool = False) -> float | int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or not math.isfinite(v):
        raise ValueError(f"{name}: phải là số trong {lo}..{hi}")
    if integer:
        if int(v) != v:
            raise ValueError(f"{name}: phải là số nguyên")
        return int(v)
    return float(v)


def _str(v, n: int, name: str) -> str:
    if not isinstance(v, str) or len(v) > n or "\x00" in v:
        raise ValueError(f"{name}: phải là chuỗi (tối đa {n} ký tự)")
    return v


def _enum(v, allowed, name: str):
    if v not in allowed:
        raise ValueError(f"{name}: phải thuộc {sorted(allowed, key=str)}")
    return v


def _bool(v, name: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{name}: phải là true/false")
    return v


def clean_options(kind: str, raw: dict, sources: list[str] | None = None) -> dict:
    """Chỉ nhận khoá trong đặc tả của concept (work_dir/out_dir do server quyết định, không nhận từ client).
    Concept cần nguồn thứ hai: `source_b` bắt buộc, kiểm tra như `source`, và phải khác mọi nguồn trong `sources`
    (đã qua check_source)."""
    if kind not in registry.kinds():
        raise ValueError(f"kind phải thuộc {sorted(registry.kinds())}")
    out = registry.validate_options(kind, raw)
    if registry.get(kind).needs_second_source:
        if "source_b" not in out:
            raise ValueError("source_b: concept này cần nguồn thứ hai")
        out["source_b"] = check_source(out["source_b"])
        if any(s == out["source_b"] for s in sources or []):
            raise ValueError("source_b: hai nguồn phải khác nhau")
    return out


_SEARCH = re.compile(r"^ytsearch([1-5]):.{1,200}$", re.S)


def check_source(s: str) -> str:
    s = s.strip()
    if _SEARCH.match(s):
        return s
    if re.match(r"^https?://\S{3,2000}$", s):
        return s
    p = Path(s)
    if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
        return str(p.resolve())
    raise ValueError(f"Nguồn không hợp lệ (cần link http(s), ytsearch1..5:từ khoá, hoặc file media có sẵn): {s[:80]}")


def _finite(v, name: str) -> float:
    return float(_num(v, -1e7, 1e7, name))


def _clean_timeline(v) -> list[dict]:
    """Danh sách đoạn có thứ tự, thay toàn bộ. Biên theo độ dài nguồn/tổng thời lượng kiểm trong editing."""
    if not isinstance(v, list) or not 1 <= len(v) <= editing.MAX_SEGS:
        raise ValueError(f"Timeline cần từ 1 đến {editing.MAX_SEGS} đoạn")
    out = []
    for s in v:
        if not isinstance(s, dict) or set(s) - {"id", "start", "end", "title", "subtitle"}:
            raise ValueError("timeline: mỗi đoạn chỉ nhận id/start/end/title/subtitle")
        sid = s.get("id")
        if not isinstance(sid, str) or not editing.SEG_ID.fullmatch(sid):
            raise ValueError("timeline.id: phải là id đoạn sẵn có hoặc new:<1-16 ký tự chữ/số>")
        item = {"id": sid}
        for k in ("start", "end"):
            item[k] = _num(s.get(k), -1e7, 86400, f"timeline.{k}")
        if item["start"] < 0:
            raise ValueError(f"Đoạn {sid}: ngoài độ dài nguồn (bắt đầu âm)")
        for k in ("title", "subtitle"):
            if k in s:
                item[k] = _str(s[k], editing.MAX_TITLE_CHARS, f"timeline.{k}")
        out.append(item)
    return out


def _clean_cues(v) -> list[dict]:
    """Lời thay toàn bộ. Cue suy biến (end<=start, còn quá ngắn sau khi cắt chồng) bị chặn ngay tại API."""
    if not isinstance(v, list) or len(v) > editing.MAX_CUES:
        raise ValueError(f"cues: phải là danh sách (tối đa {editing.MAX_CUES})")
    out = []
    for c in v:
        if not isinstance(c, dict) or set(c) != {"start", "end", "text"}:
            raise ValueError("cues: mỗi câu cần đúng start/end/text")
        out.append({"start": _num(c["start"], 0, editing.MAX_TOTAL_S, "cues.start"),
                    "end": _num(c["end"], 0, editing.MAX_TOTAL_S, "cues.end"),
                    "text": _str(c["text"], editing.MAX_CUE_CHARS, "cues.text")})
    editing.normalize_cues(out, editing.MAX_TOTAL_S)
    return out


def clean_edits(e: dict) -> dict:
    """Kiểm kiểu/giá trị chỉnh sửa dự án. Biên theo độ dài nguồn được kiểm thêm lúc render lại."""
    if not isinstance(e, dict):
        raise ValueError("Chỉnh sửa phải là đối tượng")
    allowed = {"hook", "brand", "layout", "caption", "hashtags", "segments", "lines", "timeline", "cues"}
    if set(e) - allowed:
        raise ValueError(f"Khoá không hợp lệ: {sorted(set(e) - allowed)}")
    for a, b in (("timeline", "segments"), ("cues", "lines")):
        if a in e and b in e:
            raise ValueError(f"{a} và {b} không dùng cùng lúc")
    out: dict = {}
    if "timeline" in e:
        out["timeline"] = _clean_timeline(e["timeline"])
    if "cues" in e:
        out["cues"] = _clean_cues(e["cues"])
    if "hook" in e:
        h = e["hook"]
        if not isinstance(h, dict) or set(h) - {"dark", "highlight"}:
            raise ValueError("hook: chỉ nhận dark/highlight")
        out["hook"] = {k: _str(v, editing.MAX_HOOK_CHARS, f"hook.{k}") for k, v in h.items()}
    if "brand" in e:
        b = e["brand"]
        if not isinstance(b, dict) or set(b) - {"name", "tagline", "collection"}:
            raise ValueError("brand: chỉ nhận name/tagline/collection")
        out["brand"] = {}
        for k, v in b.items():
            out["brand"][k] = (None if v in (None, "") else _num(v, 1, 9999, "brand.collection", True)) \
                if k == "collection" else _str(v, editing.MAX_BRAND_CHARS, f"brand.{k}")
    if "layout" in e:
        if e["layout"] not in ("fill", "stack"):
            raise ValueError("layout phải là fill hoặc stack")
        out["layout"] = e["layout"]
    if "caption" in e:
        out["caption"] = _str(e["caption"], editing.MAX_CAPTION_CHARS, "caption")
    if "hashtags" in e:
        if not isinstance(e["hashtags"], list) or len(e["hashtags"]) > editing.MAX_HASHTAGS:
            raise ValueError(f"hashtags: phải là danh sách (tối đa {editing.MAX_HASHTAGS})")
        out["hashtags"] = [_str(h, editing.MAX_HASHTAG_CHARS, "hashtag") for h in e["hashtags"]]
    if "segments" in e:
        if not isinstance(e["segments"], list) or len(e["segments"]) > editing.MAX_SEGS:
            raise ValueError("segments: phải là danh sách")
        segs = []
        for s in e["segments"]:
            if not isinstance(s, dict) or not isinstance(s.get("id"), str):
                raise ValueError("segments: mỗi phần tử cần id")
            item = {"id": s["id"]}
            for k in ("title", "subtitle"):
                if k in s:
                    item[k] = _str(s[k], editing.MAX_TITLE_CHARS, f"segments.{k}")
            for k in ("start", "end"):
                if k in s:
                    item[k] = _num(s[k], 0, 86400, f"segments.{k}")
            segs.append(item)
        out["segments"] = segs
    if "lines" in e:
        if not isinstance(e["lines"], list) or len(e["lines"]) > editing.MAX_CUES:
            raise ValueError("lines: phải là danh sách")
        out["lines"] = [{"index": _num(l.get("index"), 0, 100000, "lines.index", True),
                         "text": _str(l.get("text", ""), editing.MAX_CUE_CHARS, "lines.text")} for l in e["lines"] if isinstance(l, dict)]
    return out


_DOC_KEYS = ("timeline", "cues", "hook", "brand", "layout", "caption", "hashtags")


def clean_state(state) -> dict:
    """Trạng thái bản nháp: TÀI LIỆU ĐẦY ĐỦ (như `editing.plan_to_doc`) đã qua `clean_edits`, để mỗi snapshot
    tự đủ, không phụ thuộc plan.json lúc render."""
    if not isinstance(state, dict):
        raise ValueError("Trạng thái nháp phải là đối tượng")
    if missing := [k for k in _DOC_KEYS if k not in state]:
        raise ValueError(f"Trạng thái nháp thiếu khoá: {missing}")
    out = clean_edits(state)
    if set(out["brand"]) != {"name", "tagline", "collection"}:
        raise ValueError("brand: trạng thái nháp cần đủ name/tagline/collection")
    if out["hook"] and set(out["hook"]) != {"dark", "highlight"}:
        raise ValueError("hook: trạng thái nháp cần đủ dark/highlight (hoặc rỗng)")
    ids = [s["id"] for s in out["timeline"]]
    if len(set(ids)) != len(ids):
        raise ValueError("timeline: id đoạn bị lặp")
    for s in out["timeline"]:
        if s["end"] <= s["start"]:
            raise ValueError(f"Đoạn {s['id']}: kết thúc phải sau bắt đầu")
    return out


_CUE_SLACK = 0.1  # tổng cửa sổ và tổng clip lệch nhau do làm tròn khung


def check_renderable(state: dict) -> None:
    """Kiểm thêm trước khi xếp job render một trạng thái đã `clean_state` (biên theo nguồn kiểm lúc render)."""
    total = sum(s["end"] - s["start"] for s in state["timeline"])
    if total > editing.MAX_TOTAL_S + 1e-6:
        raise ValueError(f"Tổng độ dài {total:.1f}s vượt {editing.MAX_TOTAL_S:g} giây")
    for n, c in enumerate(state["cues"], 1):
        if c["start"] >= total or c["end"] > total + _CUE_SLACK:
            raise ValueError(f"Lời #{n}: nằm ngoài độ dài video ({total:.1f}s)")


EXPORT_RATIOS = ("4:5", "1:1", "16:9")  # 9:16 là video.mp4, do render dựng


def clean_ratios(v, name: str = "ratios", allow_empty: bool = False) -> list[str]:
    """Danh sách tỉ lệ cần xuất, bỏ trùng, giữ thứ tự."""
    if not isinstance(v, (list, tuple)) or len(v) > len(EXPORT_RATIOS) or not (v or allow_empty):
        raise ValueError(f"{name}: phải là danh sách tối đa {len(EXPORT_RATIOS)} tỉ lệ (4:5, 1:1, 16:9)")
    for r in v:
        if not isinstance(r, str) or r not in EXPORT_RATIOS:
            raise ValueError(f"{name}: tỉ lệ phải thuộc 4:5, 1:1 hoặc 16:9 (9:16 là video.mp4), nhận {str(r)[:20]!r}")
    return list(dict.fromkeys(v))


def clean_export(body) -> list[str]:
    """Body của yêu cầu xuất: `ratios` (danh sách) hoặc `ratio` (kiểu cũ); không có thì 1:1."""
    if not isinstance(body, dict) or set(body) - {"ratio", "ratios"}:
        raise ValueError("Yêu cầu xuất chỉ nhận ratio hoặc ratios")
    if "ratio" in body and "ratios" in body:
        raise ValueError("ratio và ratios không dùng cùng lúc")
    if "ratios" in body:
        return clean_ratios(body["ratios"])
    return clean_ratios([body.get("ratio", "1:1")], "ratio")

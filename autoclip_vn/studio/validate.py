"""Kiểm tra dữ liệu từ client: nguồn, tuỳ chọn job, chỉnh sửa dự án."""

from __future__ import annotations

import math
import re
from pathlib import Path

from ..ingest import ALLOWED_EXT
from ..settings import WHISPER

KINDS = {"chorus", "single", "notcao", "analyze"}


def _num(v, lo: float, hi: float, name: str, integer: bool = False) -> float | int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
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


OPTION_SPEC = {
    "duration": lambda v: _num(v, 10, 120, "duration"),
    "segments": lambda v: _num(v, 1, 4, "segments", True),
    "start": lambda v: _num(v, 0, 86400, "start"),
    "layout": lambda v: _enum(v, {"auto", "fill", "stack"}, "layout"),
    "lyrics": lambda v: _bool(v, "lyrics"),
    "whisper_model": lambda v: _enum(v, WHISPER, "whisper_model"),
    "brand": lambda v: _str(v, 80, "brand"),
    "tagline": lambda v: _str(v, 120, "tagline"),
    "collection": lambda v: _num(v, 1, 9999, "collection", True),
    "card_dark": lambda v: _str(v, 200, "card_dark"),
    "card_highlight": lambda v: _str(v, 200, "card_highlight"),
    "hook_seconds": lambda v: _num(v, 2, 10, "hook_seconds"),
    "pre_roll": lambda v: _num(v, 5, 60, "pre_roll"),
}
ALLOWED_BY_KIND = {
    "chorus": {"duration", "segments", "start", "layout", "lyrics", "whisper_model", "brand", "tagline", "collection",
               "card_dark", "card_highlight", "hook_seconds"},
    "single": {"duration", "start", "layout", "lyrics", "whisper_model", "brand", "tagline", "collection",
               "card_dark", "card_highlight", "hook_seconds"},
    "notcao": {"duration", "pre_roll", "brand"},
    "analyze": {"duration"},
}


def clean_options(kind: str, raw: dict) -> dict:
    """Chỉ nhận khoá trong danh sách cho phép (work_dir/out_dir do server quyết định, không nhận từ client)."""
    if kind not in KINDS:
        raise ValueError(f"kind phải thuộc {sorted(KINDS)}")
    if not isinstance(raw, dict):
        raise ValueError("options phải là đối tượng")
    out = {}
    for k, v in raw.items():
        if v in (None, ""):
            continue
        if k not in ALLOWED_BY_KIND[kind]:
            raise ValueError(f"Tuỳ chọn không hợp lệ cho '{kind}': {k}")
        out[k] = OPTION_SPEC[k](v)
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


def clean_edits(e: dict) -> dict:
    """Kiểm kiểu/giá trị chỉnh sửa dự án. Biên theo độ dài nguồn được kiểm thêm lúc render lại."""
    if not isinstance(e, dict):
        raise ValueError("Chỉnh sửa phải là đối tượng")
    allowed = {"hook", "brand", "layout", "caption", "hashtags", "segments", "lines"}
    if set(e) - allowed:
        raise ValueError(f"Khoá không hợp lệ: {sorted(set(e) - allowed)}")
    out: dict = {}
    if "hook" in e:
        h = e["hook"]
        if not isinstance(h, dict) or set(h) - {"dark", "highlight"}:
            raise ValueError("hook: chỉ nhận dark/highlight")
        out["hook"] = {k: _str(v, 300, f"hook.{k}") for k, v in h.items()}
    if "brand" in e:
        b = e["brand"]
        if not isinstance(b, dict) or set(b) - {"name", "tagline", "collection"}:
            raise ValueError("brand: chỉ nhận name/tagline/collection")
        out["brand"] = {}
        for k, v in b.items():
            out["brand"][k] = (None if v in (None, "") else _num(v, 1, 9999, "brand.collection", True)) \
                if k == "collection" else _str(v, 120, f"brand.{k}")
    if "layout" in e:
        if e["layout"] not in ("fill", "stack"):
            raise ValueError("layout phải là fill hoặc stack")
        out["layout"] = e["layout"]
    if "caption" in e:
        out["caption"] = _str(e["caption"], 2200, "caption")
    if "hashtags" in e:
        if not isinstance(e["hashtags"], list) or len(e["hashtags"]) > 40:
            raise ValueError("hashtags: phải là danh sách (tối đa 40)")
        out["hashtags"] = [_str(h, 60, "hashtag") for h in e["hashtags"]]
    if "segments" in e:
        if not isinstance(e["segments"], list) or len(e["segments"]) > 8:
            raise ValueError("segments: phải là danh sách")
        segs = []
        for s in e["segments"]:
            if not isinstance(s, dict) or not isinstance(s.get("id"), str):
                raise ValueError("segments: mỗi phần tử cần id")
            item = {"id": s["id"]}
            for k in ("title", "subtitle"):
                if k in s:
                    item[k] = _str(s[k], 200, f"segments.{k}")
            for k in ("start", "end"):
                if k in s:
                    item[k] = _num(s[k], 0, 86400, f"segments.{k}")
            segs.append(item)
        out["segments"] = segs
    if "lines" in e:
        if not isinstance(e["lines"], list) or len(e["lines"]) > 500:
            raise ValueError("lines: phải là danh sách")
        out["lines"] = [{"index": _num(l.get("index"), 0, 100000, "lines.index", True),
                         "text": _str(l.get("text", ""), 300, "lines.text")} for l in e["lines"] if isinstance(l, dict)]
    return out

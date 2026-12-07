"""Kiểm tra dữ liệu từ client: nguồn, tuỳ chọn job, chỉnh sửa dự án."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .. import editing
from .. import notcao_edit as nc
from ..concepts import registry
from ..ingest import ALLOWED_EXT
from ..models import CAPTION_STYLES
from ..subtitles import _CONTROL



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
    langs: list[str] = []
    if "translate_to" in out and out["translate_to"]:
        from .. import subtrans

        langs = subtrans.parse_langs(out["translate_to"])
        out["translate_to"] = ",".join(langs)
    if "burn_lang" in out and out["burn_lang"]:
        bl = str(out["burn_lang"]).strip().lower()
        if bl not in set(langs) | {"", "vi"}:
            raise ValueError(f"burn_lang: '{bl}' phải thuộc danh sách dịch ({', '.join(langs) or 'trống'}) hoặc 'vi'")
        out["burn_lang"] = bl
    if "music_track" in out and out["music_track"]:
        mt = str(out["music_track"])
        if "/" in mt or "\\" in mt or ".." in mt or "\x00" in mt:
            raise ValueError("music_track: chỉ nhận tên file, không kèm đường dẫn")
    if out.get("voiceover") == "text" and not str(out.get("voiceover_text") or "").strip():
        raise ValueError("voiceover_text: bắt buộc nhập văn bản khi chọn lồng tiếng từ văn bản")
    if "custom_srt" in out and out["custom_srt"]:
        from .. import settings

        raw_srt = str(out["custom_srt"]).strip()
        if "\x00" in raw_srt:
            raise ValueError("custom_srt: đường dẫn không hợp lệ")
        uploads_dir = (settings.DATA / "uploads").resolve()
        srt_path = Path(raw_srt).resolve()
        if (
            srt_path == uploads_dir
            or not srt_path.is_relative_to(uploads_dir)
            or srt_path.suffix.lower() not in (".srt", ".vtt")
            or not srt_path.is_file()
        ):
            raise ValueError("custom_srt: chỉ nhận file .srt/.vtt hợp lệ trong thư mục uploads")
        out["custom_srt"] = str(srt_path)
    if registry.get(kind).kind == "viral_clips":
        min_s = float(out.get("min_clip_s", 20.0))
        max_s = float(out.get("max_clip_s", 60.0))
        if min_s > max_s:
            raise ValueError("min_clip_s: phải nhỏ hơn hoặc bằng max_clip_s")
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


def _clean_clip_crops(v) -> dict[str, dict]:
    if isinstance(v, list):
        mapped = {}
        for item in v:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise ValueError("clip_crops: mỗi phần tử cần id hợp lệ")
            cid = _str(item["id"], 64, "clip_crops.id")
            mapped[cid] = {k: val for k, val in item.items() if k != "id"}
        v = mapped
    if not isinstance(v, dict) or len(v) > 200:
        raise ValueError("clip_crops: phải là đối tượng ánh xạ clip_id -> crop")
    out: dict[str, dict] = {}
    allowed_modes = {"face", "center", "blur", "multi", "split"}
    for cid, raw_crop in v.items():
        cid_clean = _str(cid, 64, "clip_crops.id").strip()
        if not cid_clean or not isinstance(raw_crop, dict):
            raise ValueError("clip_crops: mỗi mục cần đối tượng cấu hình crop")
        extra = set(raw_crop) - {"mode", "cx", "cx2"}
        if extra:
            raise ValueError(f"clip_crops.{cid_clean}: khoá không hợp lệ {sorted(extra)}")
        entry: dict = {}
        if "mode" in raw_crop:
            entry["mode"] = _enum(raw_crop["mode"], allowed_modes, f"clip_crops.{cid_clean}.mode")
        if "cx" in raw_crop:
            entry["cx"] = _num(raw_crop["cx"], 0.0, 1.0, f"clip_crops.{cid_clean}.cx")
        if "cx2" in raw_crop:
            entry["cx2"] = None if raw_crop["cx2"] is None else _num(raw_crop["cx2"], 0.0, 1.0, f"clip_crops.{cid_clean}.cx2")
        if entry:
            out[cid_clean] = entry
    return out


def clean_edits(e: dict) -> dict:
    """Kiểm kiểu/giá trị chỉnh sửa dự án. Biên theo độ dài nguồn được kiểm thêm lúc render lại."""
    if not isinstance(e, dict):
        raise ValueError("Chỉnh sửa phải là đối tượng")
    allowed = {
        "hook", "brand", "layout", "caption", "hashtags", "segments", "lines", "timeline", "cues",
        "style", "brand_kit_id", "clip_crops",
    }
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
    if "style" in e:
        out["style"] = _enum(e["style"], set(CAPTION_STYLES), "style")
    if "brand_kit_id" in e:
        bk = _str(e["brand_kit_id"], 64, "brand_kit_id").strip()
        if bk and not re.fullmatch(r"[a-zA-Z0-9_-]+", bk):
            raise ValueError("brand_kit_id: chỉ nhận ký tự chữ, số, '-' hoặc '_'")
        out["brand_kit_id"] = bk
    if "clip_crops" in e:
        out["clip_crops"] = _clean_clip_crops(e["clip_crops"])
    if "caption" in e:
        out["caption"] = _str(e["caption"], editing.MAX_CAPTION_CHARS, "caption")
    if "hashtags" in e:
        out["hashtags"] = _clean_hashtags(e["hashtags"])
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


def _clean_hashtags(v) -> list[str]:
    if not isinstance(v, list) or len(v) > editing.MAX_HASHTAGS:
        raise ValueError(f"hashtags: phải là danh sách (tối đa {editing.MAX_HASHTAGS})")
    return [_str(h, editing.MAX_HASHTAG_CHARS, "hashtag") for h in v]


# ---------- Đo nốt cao ----------
_NC_TEXT = {"hook": editing.MAX_HOOK_CHARS, "callout": nc.MAX_CALLOUT_CHARS, "song": editing.MAX_TITLE_CHARS,
            "artist": editing.MAX_TITLE_CHARS, "brand": editing.MAX_BRAND_CHARS, "caption": editing.MAX_CAPTION_CHARS}
_NC_DOC_KEYS = (*_NC_TEXT, "window", "events", "y_range", "lines", "hashtags")
_NC_KEYS = (*_NC_DOC_KEYS, "cues")
MAX_STORED_WINDOW_S = float(editing.MAX_TOTAL_S)  # bản nháp có thể chứa cửa sổ concept đã chọn (dài hơn 90 s)


def _clean_window(v, lo: float, hi: float) -> dict:
    if not isinstance(v, dict) or set(v) != {"start", "end"}:
        raise ValueError("window: cần đúng start/end")
    out = {k: _num(v[k], 0, 86400, f"window.{k}") for k in ("start", "end")}
    if not lo - 1e-6 <= out["end"] - out["start"] <= hi + 1e-6:
        raise ValueError(f"window: cửa sổ phải dài từ {lo:g} đến {hi:g} giây")
    return out


def _clean_notes(v) -> list[dict]:
    if not isinstance(v, list) or not 1 <= len(v) <= nc.MAX_EVENTS:
        raise ValueError(f"events: phải là danh sách 1..{nc.MAX_EVENTS} nốt")
    out = []
    for e in v:
        if not isinstance(e, dict) or set(e) != {"start", "end", "midi"}:
            raise ValueError("events: mỗi nốt cần đúng start/end/midi")
        item = {"start": _num(e["start"], 0, 86400, "events.start"), "end": _num(e["end"], 0, 86400, "events.end"),
                "midi": _num(e["midi"], nc.MIDI_LO, nc.MIDI_HI, "events.midi")}
        if item["end"] - item["start"] < nc.MIN_EVENT_S - 1e-6:
            raise ValueError(f"events: mỗi nốt phải dài ít nhất {nc.MIN_EVENT_S:g} giây")
        out.append(item)
    return out


def _clean_y_range(v) -> dict | None:
    if v is None:
        return None
    if not isinstance(v, dict) or set(v) != {"lo", "hi"}:
        raise ValueError("y_range: cần đúng lo/hi (hoặc null = tự tính)")
    out = {k: _num(v[k], 0, 127, f"y_range.{k}") for k in ("lo", "hi")}
    if not nc.MIN_Y_SPAN <= out["hi"] - out["lo"] <= nc.MAX_Y_SPAN:
        raise ValueError(f"y_range: hi - lo phải trong {nc.MIN_Y_SPAN:g}..{nc.MAX_Y_SPAN:g}")
    return out


def _clean_notcao(raw, window_lo: float, window_hi: float) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("Chỉnh sửa phải là đối tượng")
    if set(raw) - set(_NC_KEYS):
        raise ValueError(f"Khoá không hợp lệ cho Đo nốt cao: {sorted(set(raw) - set(_NC_KEYS))}")
    if "lines" in raw and "cues" in raw:
        raise ValueError("lines và cues không dùng cùng lúc")
    out: dict = {k: _str(raw[k], n, k) for k, n in _NC_TEXT.items() if k in raw}
    for k in ("song", "artist", "brand"):  # vẽ một dòng bằng Pillow: xuống dòng làm hỏng bước vẽ
        if k in out and _CONTROL.search(out[k]):
            raise ValueError(f"{k}: không được chứa xuống dòng hoặc ký tự điều khiển")
    if "window" in raw:
        out["window"] = _clean_window(raw["window"], window_lo, window_hi)
    if "events" in raw:
        out["events"] = _clean_notes(raw["events"])
    if "y_range" in raw:
        out["y_range"] = _clean_y_range(raw["y_range"])
    for key in ("lines", "cues"):
        if key in raw:
            out["lines"] = _clean_cues(raw[key])
    if "hashtags" in raw:
        out["hashtags"] = _clean_hashtags(raw["hashtags"])
    return out


def clean_notcao_edits(raw: dict) -> dict:
    """Kiểm chỉnh sửa Đo nốt cao từ client; `cues` được đổi tên thành `lines`. Biên theo chuỗi cao độ/nguồn kiểm
    trong `notcao_edit.apply_notcao_edits`."""
    return _clean_notcao(raw, nc.MIN_WINDOW_S, nc.MAX_WINDOW_S)


def clean_notcao_state(state) -> dict:
    """Bản nháp Đo nốt cao: tài liệu đầy đủ (`notcao_edit.notcao_to_doc`, có khoá `kind`). Giới hạn 90 s cho cửa sổ
    MỚI do `apply_notcao_edits` giữ."""
    if not isinstance(state, dict) or state.get("kind") != "notcao":
        raise ValueError("Trạng thái nháp của dự án Đo nốt cao cần kind = notcao")
    body = {k: v for k, v in state.items() if k != "kind"}
    if missing := [k for k in _NC_DOC_KEYS if k not in body]:
        raise ValueError(f"Trạng thái nháp thiếu khoá: {missing}")
    return {"kind": "notcao", **_clean_notcao(body, 1.0, MAX_STORED_WINDOW_S)}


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

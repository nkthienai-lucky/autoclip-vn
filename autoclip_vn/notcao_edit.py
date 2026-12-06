"""Chỉnh tay concept Đo nốt cao: artifact `out_dir/notcao_edit.json`, áp chỉnh sửa, dựng lại không đo lại.

Mọi thời gian trong artifact là thời gian NGUỒN, trừ `lines` (tương đối đầu cửa sổ). Nốt đỉnh không được lưu:
luôn suy ra từ `events`. Dựng lại: panel lấy từ `Store` (khoá theo dữ liệu panel), cắt cảnh/mặt theo cửa sổ,
ghép bằng `concepts.notcao.compose`; video và artifact chỉ bị thay sau khi mọi thứ thành công.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import aspects, editing, trace
from .analysis.notes import NoteEvent, grid_range, note_name
from .cachefs import atomic_replace, plan_lock
from .editing import EditError
from .models import LyricLine, Window
from .pitch_panel import PanelData
from .store import Store

FILENAME = "notcao_edit.json"
OLD_PROJECT = "dự án này tạo trước D3, hãy chạy lại để chỉnh tay"
OUT_OF_SERIES = "cửa sổ vượt vùng đã đo — hãy chạy lại concept"

SERIES_DT = 0.02  # 50 Hz
PREVIEW_DT = 0.2  # 5 Hz cho canvas trình duyệt
PANEL_VERSION = 1
MIN_EVENT_S = 0.2
MAX_EVENTS = 200
MIDI_LO, MIDI_HI = 36.0, 96.0
MIN_WINDOW_S, MAX_WINDOW_S = 10.0, 90.0
MIN_Y_SPAN, MAX_Y_SPAN = 12.0, 48.0
MAX_CALLOUT_CHARS = 60

_TOL = 1e-6
_SERIES_SLACK = 0.1  # chuỗi cao độ ngắn hơn cửa sổ vài khung là chuyện làm tròn
_NEAR_ST = 1.5  # dời đường đo: chỉ những mẫu gần cao độ cũ của nốt được sửa
_NOTE_NAME = re.compile(r"(?<![A-Za-z0-9#])[A-G]#?[0-9](?![A-Za-z0-9])")


# ---------- mô hình ----------
class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Source(_M):
    path: str
    fp: str
    width: int
    height: int
    content_box: tuple[int, int, int, int] | None = None
    title: str = ""
    uploader: str = ""


class Span(_M):
    start: float
    end: float


class Series(_M):
    t0: float
    dt: float = Field(gt=0)
    midi: list[float | None]


class Note(_M):
    start: float
    end: float
    midi: float
    shift: float = 0.0  # số bán cung người dùng đã dời cao độ nốt này so với số đo: đường đo dời theo


_NOTE_KEYS = {"start", "end", "midi"}  # phần của nốt mà client thấy/gửi


class Copy(_M):
    song: str = ""
    artist: str = ""
    hook: str = ""
    callout: str = ""
    caption: str = ""
    hashtags: list[str] = []


class YRange(_M):
    lo: float
    hi: float


with warnings.catch_warnings():  # trường `copy` che phương thức cũ BaseModel.copy (không dùng: có model_copy)
    warnings.simplefilter("ignore", UserWarning)

    class NotcaoEdit(_M):
        version: Literal[1] = 1
        source: Source
        window: Span
        origin: Span | None = None  # cửa sổ concept đã chọn (có thể dài hơn giới hạn chỉnh tay): luôn quay lại được
        series: Series
        events: list[Note] = Field(min_length=1)
        copy: Copy
        brand: str = ""
        lines: list[LyricLine] = []
        y_range: YRange | None = None  # None = tự tính theo nốt trong cửa sổ


# ---------- đọc/ghi ----------
def path_of(out_dir: Path) -> Path:
    return Path(out_dir) / FILENAME


def parse(raw: bytes) -> NotcaoEdit:
    try:
        return NotcaoEdit.model_validate_json(raw)
    except (ValidationError, ValueError) as e:
        raise EditError(f"{FILENAME} hỏng, hãy chạy lại concept") from e


def load(out_dir: Path) -> NotcaoEdit:
    try:
        raw = path_of(out_dir).read_bytes()
    except FileNotFoundError:
        raise EditError(OLD_PROJECT) from None
    return parse(raw)


def encode(data: NotcaoEdit) -> bytes:
    return data.model_dump_json().encode("utf-8")


def save(out_dir: Path, data: NotcaoEdit, on_saved: Callable[[bytes], None] | None = None) -> None:
    """Ghi nguyên tử trong khoá plan; `on_saved(nội dung)` chạy ngay trong khoá (bản nháp đánh dấu bản của mình)."""
    raw = encode(NotcaoEdit.model_validate(data.model_dump()))
    with plan_lock(out_dir):
        atomic_replace(path_of(out_dir), lambda tmp: tmp.write_bytes(raw))
        if on_saved is not None:
            on_saved(raw)


# ---------- dựng artifact ----------
def merge_series(scan_ts, scan_midi, ref_ts, ref_midi) -> dict:
    """Gộp cao độ quét cả bài với bản đo lại trong cửa sổ về lưới 50 Hz. Trong vùng đo lại, bản đo lại thắng
    (kể cả khi nó nói không có giọng). NaN -> None, làm tròn 0,01 bán cung."""
    scan_ts, ref_ts = np.asarray(scan_ts, float), np.asarray(ref_ts, float)
    ends = [(t[0], t[-1]) for t in (scan_ts, ref_ts) if len(t)]
    if not ends:
        return {"t0": 0.0, "dt": SERIES_DT, "midi": []}
    t0 = round(float(min(a for a, _ in ends)), 3)
    n = int(math.floor((max(b for _, b in ends) - t0) / SERIES_DT + 1e-6)) + 1
    grid = t0 + np.arange(n) * SERIES_DT

    def sample(ts: np.ndarray, midi) -> np.ndarray:
        out = np.full(n, np.nan)
        if not len(ts):
            return out
        midi = np.asarray(midi, float)
        i = np.clip(np.searchsorted(ts, grid), 1, max(1, len(ts) - 1))
        i = np.minimum(i, len(ts) - 1)
        j = np.maximum(i - 1, 0)
        near = np.where(grid - ts[j] <= ts[i] - grid, j, i)
        ok = np.abs(ts[near] - grid) <= SERIES_DT
        out[ok] = midi[near][ok]
        return out

    out = sample(scan_ts, scan_midi)
    if len(ref_ts):
        inside = (grid >= ref_ts[0] - SERIES_DT / 2) & (grid <= ref_ts[-1] + SERIES_DT / 2)
        out[inside] = sample(ref_ts, ref_midi)[inside]
    return {"t0": t0, "dt": SERIES_DT, "midi": [None if np.isnan(v) else round(float(v), 2) for v in out]}


def _rank(start: float, end: float, midi: float) -> tuple[int, float]:
    return round(midi), end - start


def peak(d: NotcaoEdit) -> Note:
    """Nốt cao nhất (theo tên nốt); đồng hạng thì nốt giữ lâu hơn."""
    return max(d.events, key=lambda e: _rank(e.start, e.end, e.midi))


def artifact_events(events: list[NoteEvent], pk: NoteEvent, window: Window) -> list[Note]:
    """Nốt trong cửa sổ cho artifact, sao cho đỉnh suy ra đúng là nốt concept đã chọn: nốt concept cố ý bỏ qua
    (nốt chớp, nốt trong đoạn dẫn) mà xếp trên đỉnh thì không đưa vào."""
    def note(e: NoteEvent) -> Note | None:
        s, t = round(max(e.start, window.start), 3), round(min(e.end, window.end), 3)
        if t - s < MIN_EVENT_S - _TOL:
            return None
        return Note(start=s, end=t, midi=round(min(MIDI_HI, max(MIDI_LO, float(e.midi))), 2))

    top = note(pk)
    inside = [note(e) for e in events if window.start <= e.start and e.end <= window.end
              and MIDI_LO <= e.midi <= MIDI_HI]
    out = [n for n in inside if n is not None]
    if top is not None:
        limit = _rank(top.start, top.end, top.midi)
        out = [n for n in out if (n.end <= top.start or n.start >= top.end) and _rank(n.start, n.end, n.midi) <= limit]
    if len(out) > MAX_EVENTS - 1:  # đoạn rất dài: giữ các nốt dài nhất
        out = sorted(out, key=lambda n: n.start - n.end)[: MAX_EVENTS - 1]
    if top is not None:
        out.append(top)
    return sorted(out, key=lambda n: n.start)


def notcao_to_doc(d: NotcaoEdit) -> dict:
    """Trạng thái chỉnh sửa đầy đủ (bản nháp/CLI), cùng định dạng `clean_notcao_state` nhận lại."""
    c = d.copy
    return {"kind": "notcao", "window": d.window.model_dump(),
            "events": [e.model_dump(include=_NOTE_KEYS) for e in d.events],
            "y_range": d.y_range.model_dump() if d.y_range else None, "hook": c.hook, "callout": c.callout,
            "song": c.song, "artist": c.artist, "brand": d.brand, "lines": [l.model_dump() for l in d.lines],
            "caption": c.caption, "hashtags": list(c.hashtags)}


def public(d: NotcaoEdit) -> dict:
    """Artifact rút gọn cho trình duyệt: chuỗi cao độ hạ xuống 5 Hz, không lộ đường dẫn nguồn."""
    step = max(1, int(round(PREVIEW_DT / d.series.dt)))
    preview = []
    for i in range(0, len(d.series.midi), step):
        got = [v for v in d.series.midi[i:i + step] if v is not None]
        preview.append(round(float(np.median(got)), 2) if got else None)
    pk = peak(d)
    out = d.model_dump(exclude={"series", "origin"})
    out["events"] = [e.model_dump(include=_NOTE_KEYS) for e in d.events]
    out["source"] = {k: v for k, v in out["source"].items() if k not in ("path", "fp")}
    out["series_preview"] = {"t0": d.series.t0, "dt": round(d.series.dt * step, 4), "midi": preview}
    out["peak"] = {**pk.model_dump(include=_NOTE_KEYS), "name": note_name(pk.midi)}
    return out


# ---------- panel ----------
def _series_arrays(d: NotcaoEdit) -> tuple[np.ndarray, np.ndarray]:
    midi = np.array([np.nan if v is None else v for v in d.series.midi], dtype=float)
    return d.series.t0 + np.arange(len(midi)) * d.series.dt, midi


def to_panel_data(d: NotcaoEdit) -> PanelData:
    """Dữ liệu vẽ panel (thời gian tương đối cửa sổ). Đường cao độ là số đo; chỉ nốt người dùng đã SỬA CAO ĐỘ
    (`shift`) mới kéo theo các mẫu gần cao độ cũ trong khoảng của nó. Đổi thời gian/thêm nốt không đụng đường đo."""
    ts, midi = _series_arrays(d)
    start, end = d.window.start, d.window.end
    a, b = np.searchsorted(ts, [start - 1e-9, end - 1e-9])
    pt, measured = ts[a:b] - start, midi[a:b]
    pm = measured.copy()
    events = [NoteEvent(e.start - start, e.end - start, e.midi) for e in d.events]
    for e, note in zip(events, d.events):
        if not note.shift:
            continue
        sel = (pt >= e.start - 1e-9) & (pt <= e.end + 1e-9) & (np.abs(measured - (e.midi - note.shift)) <= _NEAR_ST)
        pm[sel] = measured[sel] + note.shift
    top = peak(d)
    pk = NoteEvent(top.start - start, top.end - start, top.midi)
    if d.y_range:
        y_lo, y_hi = d.y_range.lo, d.y_range.hi
    else:
        low = float(np.percentile([e.midi for e in events], 5))
        if np.any(~np.isnan(pm)):
            low = min(low, float(np.nanpercentile(pm, 3)))
        y_lo, y_hi = grid_range(low, pk.midi, pad=2.5)
    return PanelData(times=pt, midi=pm, events=events, peak=pk, y_lo=y_lo, y_hi=y_hi, song=d.copy.song,
                     artist=d.copy.artist, duration=end - start)


def panel_inputs(p: PanelData) -> dict:
    """Khoá panel: mọi dữ liệu vẽ (kể cả tên bài/ca sĩ) + phiên bản, mã vẽ và font."""
    from . import pitch_panel
    from .render_chunks import _fonts_sig

    note = lambda e: [round(e.start, 3), round(e.end, 3), round(e.midi, 2)]  # noqa: E731
    doc = {"times": [round(float(t), 4) for t in p.times],
           "midi": [None if np.isnan(v) else round(float(v), 2) for v in p.midi],
           "events": [note(e) for e in p.events], "peak": note(p.peak) if p.peak else None,
           "y": [round(float(p.y_lo), 3), round(float(p.y_hi), 3)], "song": p.song, "artist": p.artist,
           "duration": round(p.duration, 3)}
    try:
        code = hashlib.sha1(Path(pitch_panel.__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        code = "frozen"
    return {"data": hashlib.sha1(json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
            "env": f"{code}:{_fonts_sig()}"}


def cached_panel(store: Store, source_fp: str, data: PanelData, build: Callable[[Path], object]) -> tuple[Path, bool]:
    """Panel trong `Store`; trả (đường dẫn, đã có sẵn)."""
    built: list[int] = []

    def b(tmp: Path) -> None:
        built.append(1)
        build(tmp)

    p = store.get_or_build(source_fp, "panel", PANEL_VERSION, panel_inputs(data), b, filename="panel.mp4")
    return p, not built


# ---------- áp chỉnh sửa ----------
def _fit_events(events: list[Note], start: float, end: float, notes: list[str]) -> list[Note]:
    """Bỏ/cắt nốt ngoài cửa sổ; nốt chồng cùng tên thì hợp nhất, khác tên thì cắt đuôi nốt trước."""
    inside: list[Note] = []
    dropped = clipped = 0
    for e in sorted(events, key=lambda e: (e.start, e.end)):
        s, t = max(e.start, start), min(e.end, end)
        if t - s < MIN_EVENT_S - _TOL:
            dropped += 1
            continue
        clipped += s != e.start or t != e.end
        inside.append(Note(start=s, end=t, midi=e.midi))
    if dropped:
        notes.append(f"Bỏ {dropped} nốt nằm ngoài cửa sổ")
    if clipped:
        notes.append(f"Cắt {clipped} nốt vắt qua mép cửa sổ (phần ngoài cửa sổ bị bỏ)")
    out: list[Note] = []
    for e in inside:
        if out and out[-1].end > e.start + _TOL:
            prev = out[-1]
            if round(prev.midi) == round(e.midi):
                longer = max(prev, e, key=lambda x: x.end - x.start)
                notes.append(f"Hợp nhất hai nốt {note_name(e.midi)} chồng nhau tại {e.start:.2f}s")
                out[-1] = Note(start=prev.start, end=max(prev.end, e.end), midi=longer.midi)
                continue
            notes.append(f"Nốt {note_name(prev.midi)} chồng nốt {note_name(e.midi)}: cắt đuôi tại {e.start:.2f}s")
            if e.start - prev.start < MIN_EVENT_S - _TOL:
                out.pop()
                notes.append(f"Bỏ nốt {note_name(prev.midi)} tại {prev.start:.2f}s: còn quá ngắn sau khi cắt")
            else:
                out[-1] = Note(start=prev.start, end=e.start, midi=prev.midi)
        out.append(e)
    return out


def _carry_shift(events: list[Note], stored: list[Note]) -> list[Note]:
    """Gắn `shift` cho nốt mới theo nốt khớp trong bản đã lưu (trùng phần lớn thời gian): đổi cao độ thì cộng dồn
    phần đổi (hoàn tác về 0), giữ cao độ (kể cả đổi thời gian) thì giữ nguyên; nốt mới thêm không dời đường đo."""
    def overlap(a: Note, b: Note) -> float:
        return min(a.end, b.end) - max(a.start, b.start)

    out = []
    for e in events:
        near = [o for o in stored if overlap(e, o) >= 0.5 * min(e.end - e.start, o.end - o.start)]
        old = max(near, key=lambda o: (overlap(e, o), -abs(o.midi - e.midi)), default=None)
        shift = round(old.shift + e.midi - old.midi, 2) if old else 0.0
        out.append(e.model_copy(update={"shift": shift or 0.0}))
    return out


def _same_lines(a: list[dict], b: list[LyricLine]) -> bool:
    return len(a) == len(b) and all(x["text"].strip() == y.text and abs(x["start"] - y.start) <= 1e-3
                                    and abs(x["end"] - y.end) <= 1e-3 for x, y in zip(a, b))


def _new_window(d: NotcaoEdit, w: dict, src_dur: float | None) -> Span:
    start, end = round(float(w["start"]), 3), round(float(w["end"]), 3)
    same = lambda o: o is not None and abs(start - o.start) <= 1e-3 and abs(end - o.end) <= 1e-3  # noqa: E731
    if same(d.window):
        return d.window
    if not same(d.origin) and not MIN_WINDOW_S - _TOL <= end - start <= MAX_WINDOW_S + _TOL:
        raise EditError(f"Cửa sổ phải dài từ {MIN_WINDOW_S:g} đến {MAX_WINDOW_S:g} giây")
    lo, hi = d.series.t0, d.series.t0 + len(d.series.midi) * d.series.dt
    if start < lo - _SERIES_SLACK or end > hi + _SERIES_SLACK or end <= start:
        raise EditError(OUT_OF_SERIES)
    if src_dur is not None and (end > src_dur + 0.05 or start >= src_dur):
        raise EditError(OUT_OF_SERIES)
    return Span(start=start, end=end)


def apply_notcao_edits(d: NotcaoEdit, edits: dict, *, src_dur: float | None = None) -> tuple[NotcaoEdit, list[str]]:
    """Áp `edits` (đã qua `clean_notcao_edits`/`clean_notcao_state`) lên bản sao; trả (bản mới, cảnh báo).

    `lines` gửi kèm là thời gian tương đối cửa sổ MỚI (đổi cửa sổ: phần ngoài bị cắt/bỏ kèm cảnh báo). Đổi cửa sổ mà
    không gửi lời, hoặc gửi y nguyên lời cũ (tài liệu đầy đủ chỉ sửa cửa sổ), thì lời cũ được dời theo.
    """
    notes: list[str] = []
    new = d.model_copy(deep=True)
    changes = {k: edits[k] for k in ("song", "artist", "hook", "callout", "caption") if k in edits}
    if "hashtags" in edits:
        changes["hashtags"] = [h if h.startswith("#") else f"#{h}" for h in (x.strip() for x in edits["hashtags"]) if h]
    new.copy = new.copy.model_copy(update=changes)
    if "brand" in edits:
        new.brand = edits["brand"]
    if "window" in edits:
        new.window = _new_window(d, edits["window"], src_dur)
    start, end = new.window.start, new.window.end
    moved = new.window != d.window

    source = [Note(**e) for e in edits["events"]] if "events" in edits else list(new.events)
    new.events = _carry_shift(_fit_events(source, start, end, notes), d.events)
    if not new.events:
        raise EditError("Không còn nốt nào trong cửa sổ; hãy thêm nốt hoặc chọn cửa sổ khác")
    if len(new.events) > MAX_EVENTS:
        raise EditError(f"Tối đa {MAX_EVENTS} nốt")

    stale = moved and "lines" in edits and _same_lines(edits["lines"], d.lines)
    if "lines" in edits and not stale:
        if moved:
            new.lines, line_notes = editing._fit_cues(edits["lines"], end - start, strict=False)
        else:
            new.lines, line_notes = editing.normalize_cues(edits["lines"], end - start)
        notes += line_notes
    elif moved:
        shift = d.window.start - start
        kept = [{"text": l.text, "start": max(0.0, l.start + shift), "end": l.end + shift} for l in d.lines
                if l.end + shift > 0 and l.start + shift < end - start]
        if dropped := len(d.lines) - len(kept):
            notes.append(f"Bỏ {dropped} câu lời nằm ngoài cửa sổ mới")
        new.lines, line_notes = editing._fit_cues(kept, end - start, strict=False)
        notes += line_notes
    if moved and (start < d.window.start - 1e-3 or end > d.window.end + 1e-3):
        notes.append("Phần cửa sổ mới mở thêm chưa có nốt/lời: hãy thêm tay nếu cần")

    if "y_range" in edits:
        new.y_range = YRange(**edits["y_range"]) if edits["y_range"] else None
    if (y := new.y_range) and not any(y.lo <= e.midi <= y.hi for e in new.events):
        raise EditError(f"y_range {y.lo:g}..{y.hi:g} không chứa nốt nào; hãy nới khoảng hoặc để null (tự tính)")

    old_name, name = note_name(peak(d).midi), note_name(peak(new).midi)
    if old_name != name:
        notes.append(f"Nốt đỉnh đổi từ {old_name} thành {name}")
    for field in ("hook", "callout", "caption"):
        stale = [n for n in dict.fromkeys(_NOTE_NAME.findall(getattr(new.copy, field))) if n != name]
        if stale:
            notes.append(f"{field} còn nhắc nốt cũ {', '.join(stale)} (đỉnh hiện tại {name})")
    return new, notes


# ---------- dựng lại ----------
def check_source(d: NotcaoEdit) -> Path:
    src = Path(d.source.path)
    if not src.is_file():
        raise EditError("Nguồn đã bị dọn (gc); hãy tạo lại video từ nguồn")
    return src


def _build(d: NotcaoEdit, ratios: list[str], tmp: Path) -> dict:
    """Dựng video (+ phụ đề, lớp phủ, bìa với 9:16) cho từng tỉ lệ vào `tmp`; không đụng thư mục kết quả."""
    from . import engine
    from .concepts import notcao
    from .highnote import build_ass
    from .pipeline import ratio_file

    tr = trace.current()
    src = check_source(d)
    with tr.stage("2_do_hoa_sub"):
        ctx = engine.mini_ctx(src, src.parent.parent)
        ctx.source_fp = d.source.fp  # cùng khoá cache với lần chạy concept
        win = Window(start=d.window.start, end=d.window.end, score=1.0)
        box = d.source.content_box
        clips, _, _ = engine.plan_clips_cached(ctx, src, win, box)
        data = to_panel_data(d)
        panel, panel_hit = cached_panel(ctx.store, ctx.source_fp, data, lambda out: notcao.render_panel(data, out))
    pk = peak(d)
    name, peak_t = note_name(pk.midi), pk.start - d.window.start
    files: dict[str, dict] = {}
    for ratio in ratios:
        a = aspects.get(ratio)
        wd = tmp / ratio.replace(":", "x")
        wd.mkdir()
        with tr.stage("2_do_hoa_sub"):
            ov = notcao.top_overlay(d.brand, wd / "top.png", aspect=a)
            ass = build_ass(d.copy.hook, name, d.copy.callout, peak_t, d.lines, wd / "subs.ass", aspect=a)
        out = wd / ratio_file(ratio)
        with tr.stage("3_khoi_video"):
            notcao.compose(notcao.Composition(video=src, src_w=d.source.width, src_h=d.source.height,
                                              content_box=box, clips=clips, panel=panel, overlay=ov, ass=ass,
                                              win_start=win.start, duration=win.duration, out=out), a)
            if out.is_file() and out.stat().st_size > 100:
                from . import audiomix

                audiomix.finalize(out, out)
        with tr.stage("6_qa"):
            report = notcao.qa.check(out, win.duration, size=(a.w, a.h))
            if ratio == "9:16":
                notcao.extract_cover(out, max(0.0, min(win.duration - 0.5, peak_t + 0.4)), wd / "cover.jpg")
        files[ratio] = {"dir": wd, "video": out, "qa": report}
    return {"files": files, "panel": panel, "panel_hit": panel_hit}


def rerender_notcao(out_dir: Path, edits: dict, *, ratios: tuple[str, ...] = ("9:16",),
                    on_saved: Callable[[bytes], None] | None = None) -> dict:
    """Áp chỉnh sửa rồi dựng lại video (9:16 luôn dựng, thêm các tỉ lệ trong `ratios`). Mọi file được dựng vào thư
    mục tạm trước; lỗi ở bất kỳ bước nào thì video và artifact cũ còn nguyên."""
    from . import media, pipeline

    out_dir = Path(out_dir)
    ratios = list(dict.fromkeys(["9:16", *ratios]))
    for r in ratios:
        aspects.get(r)
    with trace.run() as tr, pipeline.output_lock(out_dir):
        with tr.stage("1_ap_chinh_sua"):
            old = load(out_dir)
            src_dur = media.video_info(check_source(old))["duration"]
            new, notes = apply_notcao_edits(old, edits, src_dur=src_dur)
        with tempfile.TemporaryDirectory(prefix=".nc-", dir=out_dir) as t:
            tmp = Path(t)
            built = _build(new, ratios, tmp)
            main = built["files"]["9:16"]
            wd = main["dir"]
            shutil.copyfile(built["panel"], wd / "panel.mp4")
            (wd / "qa.json").write_text(json.dumps(main["qa"], ensure_ascii=False, indent=2), encoding="utf-8")
            (wd / "caption.txt").write_text(f"{new.copy.caption} {' '.join(new.copy.hashtags)}\n", encoding="utf-8")
            for stale in out_dir.glob("video_*.mp4"):
                stale.unlink(missing_ok=True)
            for n in ("video.mp4", "subs.ass", "top.png", "panel.mp4", "qa.json", "caption.txt", "cover.jpg"):
                if (wd / n).is_file():
                    os.replace(wd / n, out_dir / n)
            save(out_dir, new, on_saved)
            signature = pipeline.source_signature(out_dir)
            exports = []
            for ratio, item in built["files"].items():
                if ratio == "9:16":
                    continue
                os.replace(item["video"], out_dir / item["video"].name)
                pipeline.record_export(out_dir, ratio, signature)
                exports.append({"ratio": ratio, "file": item["video"].name, "cached": False, "qa": item["qa"]})
    pk = peak(new)
    res = {"out_dir": str(out_dir), "video": str(out_dir / "video.mp4"), "qa": main["qa"], "warnings": notes,
           "peak": note_name(pk.midi), "hook": new.copy.hook, "window": new.window.model_dump(),
           "panel_cached": built["panel_hit"], "timings": dict(tr.timings)}
    if exports:
        res["exports"] = exports
    return res


def export_locked(out_dir: Path, ratios: list[str]) -> list[dict]:
    """Xuất thêm tỉ lệ từ artifact hiện tại, bố cục Đo nốt cao riêng. Người gọi giữ `output_lock`."""
    from . import pipeline

    out_dir = Path(out_dir)
    d = load(out_dir)
    signature = pipeline.source_signature(out_dir)
    done = []
    with tempfile.TemporaryDirectory(prefix=".nc-", dir=out_dir) as t:
        built = _build(d, ratios, Path(t))
        for ratio, item in built["files"].items():
            os.replace(item["video"], out_dir / item["video"].name)
            pipeline.record_export(out_dir, ratio, signature)
            done.append({"ratio": ratio, "file": item["video"].name, "cached": False, "qa": item["qa"]})
    return done

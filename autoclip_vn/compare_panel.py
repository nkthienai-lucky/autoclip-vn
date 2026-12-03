"""Panel "SO SÁNH GIỌNG" 1080x1920: hai đường cao độ chồng trên CÙNG trục nốt, mỗi giọng một màu.

Vẽ từng khung bằng Pillow -> ffmpeg (cùng cách với pitch_panel; chia đoạn chạy song song khi đủ nhân).
Bố cục: đầu (nhãn, tên bài, nốt hiện tại của A và B) / đồ thị lớn / hai hàng số liệu / thanh tiến độ.
Vùng cuối (y > 1780) để trống cho phụ đề lời bài hát.
"""

from __future__ import annotations

import multiprocessing as mp
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .analysis.lyrics import nfc
from .analysis.notes import midi_to_hz, note_name
from .pitch_panel import (BG, F_B, F_XB, HOT, LINE, MUTED, PANEL, PLAYHEAD, TEXT, WINDOW_S, PanelData, heat, mix,
                          panel_workers, _encode, _worker_init)

W, H = 1080, 1920
GX0, GX1, GY0, GY1 = 112, 1032, 360, 1380
COLORS = ((61, 214, 255), (255, 61, 127))  # A xanh lơ, B hồng
PRE_ROLL_MARK = 0.05


def _fit(font, text: str, width: float) -> str:
    text = nfc(text)
    if font.getlength(text) <= width:
        return text
    while font.getlength(text + "…") > width and len(text) > 4:
        text = text[:-1]
    return text.rstrip(" ·-") + "…"


class ComparePanel:
    def __init__(self, a: PanelData, b: PanelData, labels: tuple[str, str]):
        self.d = (a, b)
        self.labels = labels
        self.y_lo = min(a.y_lo, b.y_lo)
        self.y_hi = max(a.y_hi, b.y_hi)
        self.duration = a.duration
        self.f_note = F_XB(88)
        self.f_val = F_XB(54)
        self.f_cap = F_B(21)
        self.f_tag = F_XB(22)
        self.bg = self._static()

    def y_of(self, m: float) -> float:
        k = (m - self.y_lo) / (self.y_hi - self.y_lo)
        return GY1 - k * (GY1 - GY0)

    def x_of(self, t: float, now: float) -> float:
        t0 = now - WINDOW_S * PLAYHEAD
        return GX0 + (t - t0) / WINDOW_S * (GX1 - GX0)

    def _static(self) -> Image.Image:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        for x in range(W):
            d.line([(x, 0), (x, 5)], fill=heat(x / W))
        f = F_XB(30)
        label = "SO SÁNH GIỌNG"
        w = f.getlength(label)
        d.rounded_rectangle([(50, 34), (50 + w + 44, 90)], radius=28, fill=COLORS[1])
        d.text((72, 40), label, font=f, fill=TEXT)
        song = _fit(F_B(26), self.d[0].song, 560)
        d.text((52, 108), song, font=F_B(26), fill=MUTED)
        for i, lbl in enumerate(self.labels):  # chú giải: A / B
            y = 168 + i * 62
            d.rounded_rectangle([(50, y), (96, y + 46)], radius=14, fill=COLORS[i])
            d.text((62, y + 3), "AB"[i], font=F_XB(30), fill=BG)
            d.text((110, y + 8), _fit(F_B(26), lbl, 420), font=F_B(26), fill=TEXT)
        d.rounded_rectangle([(GX0 - 16, GY0 - 18), (GX1 + 16, GY1 + 18)], radius=22, fill=PANEL)
        fl = F_XB(24)
        for m in range(int(np.ceil(self.y_lo)), int(np.floor(self.y_hi)) + 1):
            y = self.y_of(m)
            is_c = m % 12 == 0
            d.line([(GX0, y), (GX1, y)], fill=LINE if is_c else mix(PANEL, LINE, 0.35), width=2 if is_c else 1)
            if is_c or m == int(np.floor(self.y_hi)) - 1:
                d.text((30, y - 16), note_name(m), font=fl, fill=MUTED)
        for i in range(2):  # hai hàng thẻ số liệu
            y = 1440 + i * 150
            d.rounded_rectangle([(50, y), (W - 50, y + 126)], radius=22, fill=PANEL, outline=LINE, width=2)
            d.rounded_rectangle([(50, y), (64, y + 126)], radius=7, fill=COLORS[i])
            for j, cap in enumerate(("THẤP NHẤT", "CAO NHẤT", "GIỮ LÂU NHẤT")):
                d.text((96 + j * 310, y + 16), f"{'AB'[i]} · {cap}", font=self.f_cap, fill=MUTED)
        return img

    def _current(self, i: int, now: float) -> float | None:
        d = self.d[i]
        k = int(np.searchsorted(d.times, now))
        w = d.midi[max(0, k - 3): k + 1]
        w = w[~np.isnan(w)]
        return float(np.median(w)) if len(w) else None

    def _line(self, dr: ImageDraw.ImageDraw, i: int, now: float) -> None:
        d = self.d[i]
        col = COLORS[i]
        t0 = now - WINDOW_S * PLAYHEAD
        a, b = np.searchsorted(d.times, [t0, now])
        prev, pm = None, None
        for t, m in zip(d.times[a:b:3], d.midi[a:b:3]):
            if np.isnan(m) or (pm is not None and abs(m - pm) > 3):
                prev, pm = (None, None) if np.isnan(m) else ((self.x_of(t, now), self.y_of(m)), m)
                continue
            p = (self.x_of(t, now), self.y_of(m))
            pm = m
            if prev is not None:
                dr.line([prev, p], fill=mix(col, PANEL, 0.6), width=14)
                dr.line([prev, p], fill=col, width=6)
            prev = p

    def frame(self, now: float) -> Image.Image:
        img = self.bg.copy()
        dr = ImageDraw.Draw(img)
        for i in (0, 1):
            self._line(dr, i, now)
        # Nhãn nốt cao nhất của từng giọng (tránh đè nhau khi hai nốt gần nhau).
        last_y = None
        for i in (0, 1):
            pk = self.d[i].peak
            if pk is None or now < pk.start:
                continue
            x, y = self.x_of(pk.start, now), self.y_of(pk.midi)
            if not GX0 - 40 <= x <= GX1:
                continue
            dr.line([(max(GX0, x), y), (min(GX1, self.x_of(min(now, pk.end), now)), y)], fill=COLORS[i], width=3)
            tag = f"{'AB'[i]} · NỐT CAO NHẤT · {pk.name}"
            tw = self.f_tag.getlength(tag)
            tx = min(max(GX0, x - 10), GX1 - tw - 24)
            ty = max(GY0 - 6, y - 58)
            if last_y is not None and abs(ty - last_y) < 46:
                ty = ty + 46 if ty + 46 + 38 < GY1 else ty - 46
            last_y = ty
            dr.rounded_rectangle([(tx, ty), (tx + tw + 24, ty + 38)], radius=12, fill=COLORS[i])
            dr.text((tx + 12, ty + 4), tag, font=self.f_tag, fill=BG)
        xh = GX0 + PLAYHEAD * (GX1 - GX0)
        dr.line([(xh, GY0 - 6), (xh, GY1 + 6)], fill=mix(TEXT, PANEL, 0.75), width=2)
        for i in (0, 1):
            cur = self._current(i, now)
            col = COLORS[i]
            if cur is not None:
                y = self.y_of(cur)
                for r, k in ((22, 0.75), (14, 0.45), (8, 0.0)):
                    dr.ellipse([(xh - r, y - r), (xh + r, y + r)], fill=mix(col, PANEL, k))
                name = note_name(cur)
                dr.text((W - 50 - self.f_note.getlength(name), 6 + i * 130), name, font=self.f_note, fill=col)
                hz = f"{midi_to_hz(round(cur)):.0f} Hz"
                dr.text((W - 50 - self.f_note.getlength(name) - 18 - F_B(24).getlength(hz), 50 + i * 130 + 30), hz,
                        font=F_B(24), fill=MUTED)
        for i in (0, 1):
            d = self.d[i]
            done = [e for e in d.events if e.end <= now]
            low = min((e.midi for e in done), default=None)
            high = max(done, key=lambda e: e.midi, default=None)
            hold = max((e.hold for e in done), default=0.0)
            pk = d.peak
            vals = [(note_name(low) if low is not None else "–", TEXT),
                    (note_name(high.midi) if high else "–", HOT if (pk is not None and now >= pk.start) else TEXT),
                    (f"{hold:.1f}s" if hold else "–", TEXT)]
            for j, (v, c) in enumerate(vals):
                dr.text((96 + j * 310, 1440 + i * 150 + 50), v, font=self.f_val, fill=c)
        k = min(1.0, now / self.duration) if self.duration else 0
        dr.rounded_rectangle([(50, 1752), (W - 50, 1758)], radius=3, fill=PANEL)
        if k > 0:
            dr.rounded_rectangle([(50, 1752), (50 + (W - 100) * k, 1758)], radius=3, fill=heat(k))
        return img


def _encoder_cmd(fps: int, out: Path | str, nthreads: int) -> list[str]:
    return ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
            *(["-threads", str(nthreads)] if nthreads > 0 else []), str(out)]


def _frames(a: PanelData, b: PanelData, labels, lo: int, hi: int, fps: int):
    panel = ComparePanel(a, b, labels)
    for i in range(lo, hi):
        yield panel.frame(i / fps).tobytes()


def _encode_segment(args: tuple) -> str:
    a, b, labels, lo, hi, fps, seg, nthreads = args
    _encode(_frames(a, b, labels, lo, hi, fps), _encoder_cmd(fps, seg, nthreads))
    return seg


def render_compare(a: PanelData, b: PanelData, out: Path, labels: tuple[str, str], fps: int = 30) -> Path:
    """Video 1080x1920 không tiếng, dài a.duration giây; hai giọng cùng trục nốt (hợp hai khoảng y)."""
    from .threads import effective

    out = Path(out)
    n = int(round(a.duration * fps))
    workers = panel_workers(n)
    cap = effective()
    if workers <= 1:
        _encode(_frames(a, b, labels, 0, n, fps), _encoder_cmd(fps, out, cap))
        return out
    per = max(1, cap // workers) if cap > 0 else 2
    bounds = [n * i // workers for i in range(workers + 1)]
    with tempfile.TemporaryDirectory(prefix="cmp_", dir=out.parent) as tmp:
        jobs = [(a, b, labels, bounds[i], bounds[i + 1], fps, str(Path(tmp) / f"seg{i}.mp4"), per)
                for i in range(workers)]
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:
            segs = pool.map(_encode_segment, jobs, chunksize=1)
        lst = Path(tmp) / "list.txt"
        lst.write_text("".join("file '" + s.replace("'", "'\\''") + "'\n" for s in segs))
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-c", "copy", str(out)])
        if r.returncode != 0:
            raise RuntimeError("ffmpeg lỗi khi nối các đoạn panel so sánh")
    return out

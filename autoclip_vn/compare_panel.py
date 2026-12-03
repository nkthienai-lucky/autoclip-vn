"""Panel "SO SÁNH GIỌNG" 1080x1920: hai đường cao độ neon mượt chồng trên cùng trục nốt."""

from __future__ import annotations

import multiprocessing as mp
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .analysis.lyrics import nfc
from .analysis.notes import midi_to_hz, note_name
from .pitch_panel import (BAND_ALT, BG, F_B, F_XB, HOT, LINE, MUTED, PANEL, PLAYHEAD, TEXT, WINDOW_S,
                          PanelData, _encode, _worker_init, draw_neon_curves, heat, mix, panel_workers,
                          smooth_midi_curve)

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
    return text.rstrip(" ·-(") + "…"


class ComparePanel:
    def __init__(self, a: PanelData, b: PanelData, labels: tuple[str, str]):
        self.d = (a, b)
        self.smooth = (smooth_midi_curve(a.midi), smooth_midi_curve(b.midi))
        self.labels = labels
        self.y_lo = min(a.y_lo, b.y_lo)
        self.y_hi = max(a.y_hi, b.y_hi)
        self.duration = a.duration
        self.f_note = F_XB(88)
        self.f_val = F_XB(42)
        self.f_cap = F_B(21)
        self.f_tag = F_XB(22)
        self.bg = self._static()

    def y_of(self, m: float) -> float:
        span = max(1e-6, self.y_hi - self.y_lo)
        k = (m - self.y_lo) / span
        return GY1 - k * (GY1 - GY0)

    def x_of(self, t: float, now: float) -> float:
        t0 = now - WINDOW_S * PLAYHEAD
        return GX0 + (t - t0) / WINDOW_S * (GX1 - GX0)

    def _static(self) -> Image.Image:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        for x in range(0, W, 4):
            d.line([(x, 0), (x, 4)], fill=heat(x / W), width=4)
        f = F_XB(28)
        label = "SO SÁNH GIỌNG"
        w = f.getlength(label)
        d.rounded_rectangle([(50, 32), (50 + w + 42, 84)], radius=26, fill=COLORS[1])
        d.text((71, 38), label, font=f, fill=TEXT)
        song = _fit(F_B(25), self.d[0].song, 560)
        d.text((52, 102), song, font=F_B(25), fill=MUTED)
        for i, lbl in enumerate(self.labels):  # chú giải: A / B
            y = 160 + i * 62
            d.rounded_rectangle([(50, y), (96, y + 46)], radius=14, fill=COLORS[i])
            d.text((62, y + 3), "AB"[i], font=F_XB(30), fill=BG)
            d.text((112, y + 8), _fit(F_B(26), lbl, 420), font=F_B(26), fill=TEXT)

        d.rounded_rectangle([(GX0 - 16, GY0 - 24), (GX1 + 16, GY1 + 24)], radius=24, fill=PANEL,
                            outline=mix(LINE, TEXT, 0.08), width=1)
        fl = F_XB(22)
        notes_m = [m for m in range(int(np.ceil(self.y_lo)), int(np.floor(self.y_hi)) + 1)
                   if m % 12 in (0, 2, 4, 5, 7, 9, 11)]
        ys_grid = [self.y_of(m) for m in notes_m]
        for idx in range(len(notes_m) - 1):
            if idx % 2 == 0:
                d.rectangle([(GX0, max(GY0, int(ys_grid[idx + 1]))),
                             (GX1, min(GY1, int(ys_grid[idx])))], fill=BAND_ALT)

        for m in notes_m:
            y = self.y_of(m)
            is_c = m % 12 == 0
            d.line([(GX0, y), (GX1, y)], fill=mix(LINE, TEXT, 0.25) if is_c else LINE, width=2 if is_c else 1)
            if m % 12 in (0, 4, 7):
                nm = note_name(m)
                nw = fl.getlength(nm)
                d.rounded_rectangle([(34, y - 15), (42 + nw + 18, y + 15)], radius=9,
                                    fill=(28, 30, 56) if is_c else (21, 23, 42))
                d.text((43, y - 12), nm, font=fl, fill=TEXT if is_c else MUTED)

        for i in (0, 1):
            y0 = 1436 + i * 150
            d.rounded_rectangle([(50, y0), (W - 50, y0 + 136)], radius=20, fill=PANEL,
                                outline=mix(LINE, COLORS[i], 0.30), width=2)
            d.rounded_rectangle([(72, y0 + 16), (104, y0 + 48)], radius=10, fill=COLORS[i])
            d.text((80, y0 + 17), "AB"[i], font=F_XB(22), fill=BG)
            d.text((118, y0 + 19), _fit(F_B(24), self.labels[i], 340), font=F_B(24), fill=MUTED)
            for j, t in enumerate(("THẤP", "CAO NHẤT", "GIỮ HƠI")):
                d.text((96 + j * 310, y0 + 105), t, font=F_B(18), fill=MUTED)
        d.rounded_rectangle([(50, 1752), (W - 50, 1760)], radius=4, fill=(28, 31, 56))
        return img

    def _current(self, i: int, now: float) -> float | None:
        d = self.d[i]
        a, b = np.searchsorted(d.times, [now - 0.10, now + 0.02])
        w = self.smooth[i][a:b]
        w = w[~np.isnan(w)]
        return float(np.median(w)) if len(w) else None

    def _collect_runs(self, i: int, now: float) -> list[list[tuple[int, int, tuple[int, int, int]]]]:
        d = self.d[i]
        col = COLORS[i]
        t0 = now - WINDOW_S * PLAYHEAD
        a, b = np.searchsorted(d.times, [t0, now])
        if b - a < 2:
            return []
        ts = d.times[a:b]
        ms = self.smooth[i][a:b]
        runs: list[list[tuple[int, int, tuple[int, int, int]]]] = []
        cur: list[tuple[int, int, tuple[int, int, int]]] = []
        pm: float | None = None
        for k in range(0, len(ts), 2):
            m = float(ms[k])
            if np.isnan(m) or (pm is not None and abs(m - pm) > 3.0):
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
                if np.isnan(m):
                    pm = None
                    continue
            px = int(round(self.x_of(float(ts[k]), now)))
            py = int(round(max(GY0 - 10, min(GY1 + 10, self.y_of(m)))))
            if not cur or (px, py) != (cur[-1][0], cur[-1][1]):
                cur.append((px, py, col))
            pm = m
        if len(cur) >= 2:
            runs.append(cur)
        return runs

    def frame(self, now: float) -> Image.Image:
        img = self.bg.copy()
        arr = np.asarray(img).copy()
        for i in (0, 1):
            draw_neon_curves(arr, self._collect_runs(i, now), GX0, GY0, GX1, GY1,
                             fill_alpha=0.14, bloom_strength=0.60, width=6)
        img = Image.fromarray(arr, "RGB")
        dr = ImageDraw.Draw(img, "RGBA")

        last_y = None
        for i in (0, 1):
            pk = self.d[i].peak
            if pk is None or now < pk.start:
                continue
            x, y = self.x_of(pk.start, now), self.y_of(pk.midi)
            if not GX0 - 40 <= x <= GX1:
                continue
            dr.line([(max(GX0, x), y), (min(GX1, self.x_of(min(now, pk.end), now)), y)], fill=(*COLORS[i], 235), width=4)
            tag = f"{'AB'[i]} · NỐT CAO NHẤT · {pk.name}"
            tw = self.f_tag.getlength(tag)
            tx = min(max(GX0, x - 10), GX1 - tw - 24)
            ty = max(GY0 - 6, y - 58)
            if last_y is not None and abs(ty - last_y) < 46:
                ty = ty + 46 if ty + 46 + 38 < GY1 else ty - 46
            last_y = ty
            dr.rounded_rectangle([(tx, ty), (tx + tw + 24, ty + 38)], radius=12,
                                 fill=(14, 16, 30, 230), outline=(*COLORS[i], 235), width=2)
            dr.text((tx + 12, ty + 4), tag, font=self.f_tag, fill=COLORS[i])

        xh = GX0 + PLAYHEAD * (GX1 - GX0)
        dr.line([(xh, GY0 - 10), (xh, GY1 + 10)], fill=(255, 255, 255, 72), width=2)
        for i in (0, 1):
            cur = self._current(i, now)
            col = COLORS[i]
            if cur is not None:
                y = self.y_of(cur)
                for r, a in ((24, 52), (15, 130), (9, 240), (5, 255)):
                    fc = (255, 255, 255, 255) if r == 5 else (*col, a)
                    dr.ellipse([(xh - r, y - r), (xh + r, y + r)], fill=fc)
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
                dr.text((96 + j * 310, 1436 + i * 150 + 54), v, font=self.f_val, fill=c)

        k = min(1.0, now / self.duration) if self.duration else 0.0
        if k > 0:
            dr.rounded_rectangle([(50, 1752), (50 + (W - 100) * k, 1760)], radius=4, fill=heat(k))
        return img.convert("RGB")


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

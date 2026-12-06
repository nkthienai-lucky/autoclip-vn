"""Panel "SO SÁNH GIỌNG": bản đầy đủ 1080x1920 (fallback) và thanh đối đầu 1080x440 cho split-screen."""

from __future__ import annotations

import math
import multiprocessing as mp
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .analysis.lyrics import nfc
from .analysis.notes import midi_to_hz, note_name, vocal_register
from .pitch_panel import (BAND_BLACK, BAND_WHITE, BG, F_B, F_XB, HOT, LINE, MUTED, PANEL, PLAYHEAD, TEXT, WINDOW_S,
                          _BLACK_PC, PanelData, _encode, _worker_init, draw_neon_curves, draw_piano_keyboard, heat, mix,
                          panel_workers, segment_melody_blobs, smooth_midi_curve)

W, H = 1080, 1920
BH = 440  # chiều cao thanh battle kẹp giữa video A (trên) và B (dưới) trong bố cục split-screen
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


def _collect_dual_runs(panel_obj, d: PanelData, smooth: np.ndarray, col: tuple[int, int, int],
                       gx0: int, gy0: int, gy1: int, now: float) -> list[list[tuple[int, int, tuple[int, int, int]]]]:
    t0 = now - WINDOW_S * PLAYHEAD
    a, b = np.searchsorted(d.times, [t0, now])
    if b - a < 2:
        return []
    ts = d.times[a:b]
    ms = smooth[a:b]
    runs: list[list[tuple[int, int, tuple[int, int, int]]]] = []
    cur: list[tuple[int, int, tuple[int, int, int]]] = []
    pm: float | None = None
    for k in range(0, len(ts), 2):
        m = float(ms[k])
        if np.isnan(m) or (pm is not None and abs(m - pm) > 1.8):
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
            if np.isnan(m):
                pm = None
                continue
        px = int(round(panel_obj.x_of(float(ts[k]), now)))
        py = int(round(max(gy0 + 2, min(gy1 - 2, panel_obj.y_of(m)))))
        if not cur or (px, py) != (cur[-1][0], cur[-1][1]):
            cur.append((px, py, col))
        pm = m
    if len(cur) >= 2:
        runs.append(cur)
    return runs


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
        for i, lbl in enumerate(self.labels):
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
            d.rectangle([(GX0, max(GY0, int(ys_grid[idx + 1]))),
                         (GX1, min(GY1, int(ys_grid[idx])))], fill=BAND_WHITE if idx % 2 == 0 else BAND_BLACK)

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

    def frame(self, now: float) -> Image.Image:
        img = self.bg.copy()
        arr = np.asarray(img).copy()
        for i in (0, 1):
            runs = _collect_dual_runs(self, self.d[i], self.smooth[i], COLORS[i], GX0, GY0, GY1, now)
            draw_neon_curves(arr, runs, GX0, GY0, GX1, GY1, fill_alpha=0.14, bloom_strength=0.60, width=6)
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


class CompareBattleBar:
    """Thanh đối đầu 4 hồi 1080x440 cho split-screen (Lượt A -> VS -> Lượt B vs Mốc A -> Bảng điểm)."""

    KX0, KX1 = 28, 82
    BX0, BX1 = 84, 1048
    BY0, BY1 = 82, 318

    def __init__(self, a: PanelData, b: PanelData, labels: tuple[str, str],
                 *, round_d: float | None = None, trans_s: float = 0.6,
                 verdict_s: float = 3.6, same_song: bool = False,
                 total_d: float | None = None, turn_s: float | None = None):
        self.d = (a, b)
        self.smooth = (smooth_midi_curve(a.midi), smooth_midi_curve(b.midi))
        self.blobs = (
            segment_melody_blobs(a.times, self.smooth[0]),
            segment_melody_blobs(b.times, self.smooth[1]),
        )
        self.labels = labels
        self.same_song = same_song
        self.trans_s = max(0.2, float(trans_s))
        self.verdict_s = max(1.0, float(verdict_s))
        if round_d is None:
            # Tương thích ngược nếu caller truyền turn_s hoặc chỉ đưa PanelData có duration.
            round_d = max(1.0, float(turn_s) if turn_s is not None else float(a.duration))
        self.round_d = max(1.0, float(round_d))
        self.t_b_start = self.round_d + self.trans_s
        self.t_verdict = self.t_b_start + self.round_d
        self.duration = float(total_d) if total_d is not None else (self.t_verdict + self.verdict_s)
        self.y_lo = min(a.y_lo, b.y_lo)
        self.y_hi = max(a.y_hi, b.y_hi)

        # Chốt thông số đỉnh & giữ hơi của từng ca sĩ trên hồi của họ.
        self.pk = (a.peak, b.peak)
        self.hold = (
            max((e.hold for e in a.events), default=0.0),
            max((e.hold for e in b.events), default=0.0),
        )

        self.f_name = F_XB(21)
        self.f_live = F_XB(34)
        self.f_vs = F_XB(18)
        self.f_stat = F_XB(34)
        self.f_lbl = F_B(18)
        self.f_tag = F_XB(18)
        self.f_big = F_XB(46)
        self.f_row = F_XB(28)
        self.f_sub = F_B(18)
        self.f_key = F_XB(12)
        self.f_blob = F_XB(13)
        self.bg = self._static()

    def y_of(self, m: float) -> float:
        span = max(1e-6, self.y_hi - self.y_lo)
        return self.BY1 - ((m - self.y_lo) / span) * (self.BY1 - self.BY0)

    def x_of(self, t: float, now: float) -> float:
        t0 = now - WINDOW_S * PLAYHEAD
        return self.BX0 + (t - t0) / WINDOW_S * (self.BX1 - self.BX0)

    def _row_bounds(self, m: int) -> tuple[int, int]:
        step = (self.BY1 - self.BY0) / max(1e-6, self.y_hi - self.y_lo)
        yc = self.y_of(m)
        y0 = max(self.BY0, int(round(yc - step * 0.48)))
        y1 = min(self.BY1, int(round(yc + step * 0.48)))
        return y0, max(y0 + 2, y1)

    def _static(self) -> Image.Image:
        img = Image.new("RGB", (W, BH), BG)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([(24, self.BY0 - 6), (W - 24, self.BY1 + 6)], radius=14, fill=PANEL,
                            outline=mix(LINE, TEXT, 0.12), width=1)
        m_lo = int(np.ceil(self.y_lo))
        m_hi = int(np.floor(self.y_hi))
        for m in range(m_lo, m_hi + 1):
            y0, y1 = self._row_bounds(m)
            is_black = (m % 12) in _BLACK_PC
            d.rectangle([(self.BX0, y0), (self.BX1, y1)], fill=BAND_BLACK if is_black else BAND_WHITE)
            if m % 12 == 0:
                yc = int(round(self.y_of(m)))
                d.line([(self.BX0, yc), (self.BX1, yc)], fill=mix(LINE, TEXT, 0.25), width=1)
            elif not is_black:
                d.line([(self.BX0, y0), (self.BX1, y0)], fill=mix(LINE, PANEL, 0.40), width=1)
        draw_piano_keyboard(d, self.KX0, self.KX1, self.y_lo, self.y_hi, self.y_of,
                            gy0=self.BY0, gy1=self.BY1, font=self.f_key)
        d.rounded_rectangle([(32, 428), (W - 32, 434)], radius=3, fill=(24, 28, 50))
        return img

    def _current(self, i: int, t_local: float) -> float | None:
        d = self.d[i]
        a, b = np.searchsorted(d.times, [t_local - 0.10, t_local + 0.02])
        w = self.smooth[i][a:b]
        w = w[~np.isnan(w)]
        return float(np.median(w)) if len(w) else None

    def _draw_dashed_h(self, dr: ImageDraw.ImageDraw, y: float, col: tuple[int, int, int, int]) -> None:
        x = float(self.BX0)
        while x < self.BX1:
            dr.line([(x, y), (min(float(self.BX1), x + 14.0), y)], fill=col, width=2)
            x += 24.0

    def _draw_star(self, dr: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill: tuple[int, ...]) -> None:
        pts = []
        for k in range(10):
            ang = -math.pi / 2 + k * math.pi / 5
            rad = r if k % 2 == 0 else r * 0.44
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        dr.polygon(pts, fill=fill)

    def _draw_progress(self, dr: ImageDraw.ImageDraw, now: float, col: tuple[int, int, int]) -> None:
        dr.rounded_rectangle([(32, 428), (W - 32, 434)], radius=3, fill=(28, 31, 56))
        k = min(1.0, max(0.0, now / self.duration)) if self.duration else 0.0
        if k > 0:
            dr.rounded_rectangle([(32, 428), (32 + (W - 64) * k, 434)], radius=3, fill=col)

    def _draw_top_bar(self, dr: ImageDraw.ImageDraw, pill_txt: str,
                      pill_col: tuple[int, int, int], *,
                      active_idx: int | None = None,
                      na_txt: str = "", nb_txt: str = "") -> None:
        vw = self.f_vs.getlength(pill_txt) + 34
        px0, px1 = W // 2 - vw / 2, W // 2 + vw / 2
        dr.rounded_rectangle([(px0, 16), (px1, 56)], radius=18, fill=(*pill_col, 240))
        dr.text((W // 2 - self.f_vs.getlength(pill_txt) / 2, 24), pill_txt, font=self.f_vs, fill=BG)

        name_a = _fit(self.f_name, f"A · {self.labels[0]}", 265)
        col_a = COLORS[0] if active_idx in (0, None) else mix(COLORS[0], MUTED, 0.45)
        dr.text((32, 23), name_a, font=self.f_name, fill=col_a)
        if na_txt:
            dr.text((px0 - 16 - self.f_live.getlength(na_txt), 14), na_txt, font=self.f_live, fill=COLORS[0])

        name_b = _fit(self.f_name, f"B · {self.labels[1]}", 265)
        col_b = COLORS[1] if active_idx in (1, None) else mix(COLORS[1], MUTED, 0.45)
        dr.text((W - 32 - self.f_name.getlength(name_b), 23), name_b, font=self.f_name, fill=col_b)
        if nb_txt:
            dr.text((px1 + 16, 14), nb_txt, font=self.f_live, fill=COLORS[1])

    def _draw_card(self, dr: ImageDraw.ImageDraw, i: int, *,
                   t_local: float | None, waiting: bool = False,
                   locked: bool = False, active: bool = False) -> None:
        x0 = 32 if i == 0 else 556
        col = COLORS[i]
        outline = (*col, 225 if active else (130 if locked else 65))
        dr.rounded_rectangle([(x0, 328), (x0 + 492, 418)], radius=16, fill=PANEL,
                             outline=outline, width=2 if active else 1)
        if waiting:
            dr.text((x0 + 20, 338), "CHỜ LƯỢT 2/2", font=self.f_lbl, fill=MUTED)
            dr.text((x0 + 20, 366), _fit(self.f_name, f"ĐẾN LƯỢT {self.labels[i]}...", 452),
                    font=self.f_name, fill=mix(col, TEXT, 0.25))
            return

        d = self.d[i]
        if locked:
            high = self.pk[i]
            hold = self.hold[i]
            hit_peak = high is not None
            hdr = f"CHỐT LƯỢT 1 · {'AB'[i]}"
        else:
            t_cur = 0.0 if t_local is None else t_local
            done = [e for e in d.events if e.end <= t_cur]
            high = max(done, key=lambda e: e.midi, default=None)
            hold = max((e.hold for e in done), default=0.0)
            hit_peak = d.peak is not None and t_cur >= d.peak.start
            hdr = f"ĐỈNH {'AB'[i]}"

        dr.text((x0 + 18, 336), hdr, font=self.f_lbl, fill=MUTED)
        dr.text((x0 + 18, 362), high.name if high else "–", font=self.f_stat,
                fill=HOT if hit_peak else col)
        dr.text((x0 + 240, 336), "GIỮ HƠI", font=self.f_lbl, fill=MUTED)
        dr.text((x0 + 240, 362), f"{hold:.1f}s" if hold else "–", font=self.f_stat, fill=TEXT)

    def _frame_round(self, now: float, active_idx: int, t_local: float) -> Image.Image:
        img = self.bg.copy()
        dr = ImageDraw.Draw(img, "RGBA")
        col = COLORS[active_idx]
        cur = self._current(active_idx, t_local)

        # Phát sáng phím Piano đang hát + lane nốt.
        if cur is not None:
            m_key = int(round(cur))
            if self.y_lo <= m_key <= self.y_hi:
                ky0, ky1 = self._row_bounds(m_key)
                dr.rectangle([(self.BX0, ky0), (self.BX1, ky1)], fill=(*col, 28))
                draw_piano_keyboard(dr, self.KX0, self.KX1, self.y_lo, self.y_hi, self.y_of,
                                    gy0=self.BY0, gy1=self.BY1, active_midi=cur, active_col=col, font=self.f_key)

        # Thanh khối Melodyne note-blobs cho các nốt của ca sĩ đang hát.
        t0_win = t_local - WINDOW_S * PLAYHEAD
        row_h = (self.BY1 - self.BY0) / max(1e-6, self.y_hi - self.y_lo)
        bh = max(5, min(9, int(round(row_h * 0.36))))
        pk = self.pk[active_idx]
        for e in self.blobs[active_idx]:
            if e.end < t0_win or e.start > t_local:
                continue
            bx0 = max(self.BX0, self.x_of(e.start, t_local))
            bx1 = min(self.BX1, self.x_of(min(t_local, e.end), t_local))
            if bx1 <= bx0 + 2:
                continue
            is_pk = pk is not None and (e.end >= pk.start and e.start <= pk.end and abs(e.midi - pk.midi) <= 0.8)
            bcol = HOT if is_pk else col
            by = self.y_of(e.midi)
            dr.rounded_rectangle([(bx0, by - bh), (bx1, by + bh)], radius=min(6, bh),
                                 fill=(*bcol, 135 if is_pk else 75),
                                 outline=(*bcol, 235 if is_pk else 190), width=2 if is_pk else 1)
            if bx1 - bx0 >= 48:
                dr.text((bx0 + 6, by - 8), e.name, font=self.f_blob, fill=(255, 255, 255, 235))

        arr = np.asarray(img.convert("RGB")).copy()
        runs = _collect_dual_runs(self, self.d[active_idx], self.smooth[active_idx], col,
                                  self.BX0, self.BY0, self.BY1, t_local)
        draw_neon_curves(arr, runs, self.BX0, self.BY0, self.BX1, self.BY1,
                         fill_alpha=0.0, bloom_strength=0.22, width=3)
        img = Image.fromarray(arr, "RGB")
        dr = ImageDraw.Draw(img, "RGBA")

        # Viền sáng báo hiệu ca sĩ đang hát (trên = A, dưới = B).
        dr.rectangle([(0, 0), (W, 5)], fill=(*COLORS[0], 245 if active_idx == 0 else 60))
        dr.rectangle([(0, BH - 5), (W, BH)], fill=(*COLORS[1], 245 if active_idx == 1 else 60))

        # Ở Lượt 2 (B hát), vẽ đường mốc đỉnh của A lên trục để dễ so độ cao trực tiếp.
        pk_a = self.pk[0]
        if active_idx == 1 and pk_a is not None:
            yb = self.y_of(pk_a.midi)
            if self.BY0 + 2 <= yb <= self.BY1 - 2:
                self._draw_dashed_h(dr, yb, (*COLORS[0], 175))
                mtag = f"MỐC A · {pk_a.name}"
                mtw = self.f_tag.getlength(mtag) + 16
                mty = max(self.BY0 + 2, yb - 28)
                dr.rounded_rectangle([(self.BX1 - mtw - 6, mty), (self.BX1 - 6, mty + 24)],
                                     radius=7, fill=(14, 18, 34, 225), outline=(*COLORS[0], 190), width=1)
                dr.text((self.BX1 - mtw + 2, mty + 1), mtag, font=self.f_tag, fill=COLORS[0])

        cur_txt = note_name(cur) if cur is not None else "–"
        if active_idx == 0:
            self._draw_top_bar(dr, "▲ LƯỢT 1/2 · A HÁT", COLORS[0], active_idx=0, na_txt=cur_txt)
        else:
            locked_a = pk_a.name if pk_a is not None else "–"
            self._draw_top_bar(dr, "▼ LƯỢT 2/2 · B HÁT", COLORS[1], active_idx=1,
                               na_txt=locked_a, nb_txt=cur_txt)

        # Playhead + chấm nốt.
        xh = self.BX0 + PLAYHEAD * (self.BX1 - self.BX0)
        dr.line([(xh, self.BY0 - 6), (xh, self.BY1 + 6)], fill=(255, 255, 255, 76), width=2)
        if cur is not None:
            y = self.y_of(cur)
            for r, a in ((20, 65), (12, 160), (6, 255)):
                fc = (255, 255, 255, 255) if r == 6 else (*col, a)
                dr.ellipse([(xh - r, y - r), (xh + r, y + r)], fill=fc)

        # Tag đỉnh ngay trên đồ thị khi chạm cao trào.
        pk = self.pk[active_idx]
        if pk is not None and t_local >= pk.start:
            x, y = self.x_of(pk.start, t_local), self.y_of(pk.midi)
            if self.BX0 - 20 <= x <= self.BX1 - 40:
                beat_a = active_idx == 1 and pk_a is not None and pk.midi >= pk_a.midi - 0.25
                tag_col = HOT if beat_a else col
                tag = f"{'AB'[active_idx]} ĐỈNH {pk.name}"
                pad_star = 20 if beat_a else 0
                tw = self.f_tag.getlength(tag) + 18 + pad_star
                tx = min(max(self.BX0, x), self.BX1 - tw)
                ty = max(self.BY0 + 2, y - 34)
                dr.rounded_rectangle([(tx, ty), (tx + tw, ty + 26)], radius=8,
                                     fill=(14, 16, 30, 235), outline=(*tag_col, 240), width=2)
                if beat_a:
                    self._draw_star(dr, tx + 16, ty + 13, 7, HOT)
                dr.text((tx + 9 + pad_star, ty + 2), tag, font=self.f_tag, fill=tag_col)

        if active_idx == 0:
            self._draw_card(dr, 0, t_local=t_local, active=True)
            self._draw_card(dr, 1, t_local=None, waiting=True)
        else:
            self._draw_card(dr, 0, t_local=None, locked=True)
            self._draw_card(dr, 1, t_local=t_local, active=True)

        self._draw_progress(dr, now, col)
        return img.convert("RGB")

    def _frame_vs(self, now: float) -> Image.Image:
        img = Image.new("RGB", (W, BH), BG)
        dr = ImageDraw.Draw(img, "RGBA")
        dr.rectangle([(0, 0), (W, 5)], fill=(*COLORS[0], 180))
        dr.rectangle([(0, BH - 5), (W, BH)], fill=(*COLORS[1], 245))
        self._draw_top_bar(dr, "CHUYỂN LƯỢT ĐỐI ĐẦU", HOT, active_idx=None)

        dr.rounded_rectangle([(32, 74), (W - 32, 412)], radius=20, fill=PANEL,
                             outline=mix(LINE, TEXT, 0.16), width=2)

        pk_a = self.pk[0]
        hold_a = self.hold[0]
        # Nửa trái: Kết quả Lượt 1 của A.
        dr.rounded_rectangle([(54, 96), (456, 390)], radius=16, fill=(18, 24, 46, 220),
                             outline=(*COLORS[0], 150), width=1)
        dr.text((78, 114), "LƯỢT 1 HOÀN TẤT", font=self.f_lbl, fill=COLORS[0])
        dr.text((78, 144), _fit(self.f_name, self.labels[0], 354), font=self.f_name, fill=TEXT)
        a_note = pk_a.name if pk_a else "–"
        dr.text((78, 196), a_note, font=self.f_big, fill=COLORS[0])
        hz_txt = f"{int(round(midi_to_hz(pk_a.midi)))} Hz · Giữ {hold_a:.1f}s" if pk_a else "–"
        dr.text((78, 276), hz_txt, font=self.f_sub, fill=MUTED)
        if pk_a:
            reg_name, reg_col = vocal_register(pk_a.midi)
            dr.text((78, 316), reg_name, font=self.f_tag, fill=reg_col)

        # Huy hiệu VS trung tâm.
        cx, cy = W // 2, 243
        dr.ellipse([(cx - 56, cy - 56), (cx + 56, cy + 56)], fill=(255, 206, 72, 34))
        dr.ellipse([(cx - 42, cy - 42), (cx + 42, cy + 42)], fill=HOT, outline=(255, 255, 255, 210), width=2)
        vw = self.f_stat.getlength("VS")
        dr.text((cx - vw / 2, cy - 22), "VS", font=self.f_stat, fill=BG)

        # Nửa phải: Lượt 2 sắp lên sàn.
        dr.rounded_rectangle([(624, 96), (W - 54, 390)], radius=16, fill=(32, 16, 36, 230),
                             outline=(*COLORS[1], 220), width=2)
        dr.text((648, 114), "LƯỢT 2 SẮP LÊN SÀN", font=self.f_lbl, fill=COLORS[1])
        dr.text((648, 144), _fit(self.f_name, self.labels[1], 354), font=self.f_name, fill=TEXT)
        chal = f"PHÁ MỐC {pk_a.name}!" if pk_a else "SẴN SÀNG!"
        dr.text((648, 208), chal, font=self.f_stat, fill=HOT)
        dr.text((648, 276), "Nghe trọn cao trào lượt B...", font=self.f_sub, fill=TEXT)

        self._draw_progress(dr, now, HOT)
        return img.convert("RGB")

    def _frame_verdict(self, now: float) -> Image.Image:
        img = Image.new("RGB", (W, BH), BG)
        dr = ImageDraw.Draw(img, "RGBA")
        dr.rectangle([(0, 0), (W, 5)], fill=(*COLORS[0], 220))
        dr.rectangle([(0, BH - 5), (W, BH)], fill=(*COLORS[1], 220))

        title = "CÙNG 1 BÀI · KẾT QUẢ" if self.same_song else "ĐẤU NỐT CAO · KẾT QUẢ"
        self._draw_top_bar(dr, title, HOT, active_idx=None)

        pk_a, pk_b = self.pk
        hold_a, hold_b = self.hold

        # Chuẩn bị 3 hàng đối chiếu song song: Nốt cao nhất / Giữ hơi lâu nhất / Âm khu đỉnh.
        if pk_a and pk_b:
            diff_st = abs(pk_a.midi - pk_b.midi)
            row1_sub = "NGANG NHAU" if diff_st < 0.35 else f"CHÊNH {diff_st:.1f} NỬA CUNG"
            win_pitch = 0 if pk_a.midi > pk_b.midi + 0.25 else (1 if pk_b.midi > pk_a.midi + 0.25 else None)
            a_p = f"{pk_a.name} ({int(round(midi_to_hz(pk_a.midi)))}Hz)"
            b_p = f"{pk_b.name} ({int(round(midi_to_hz(pk_b.midi)))}Hz)"
        else:
            row1_sub = "ĐỈNH CAO ĐẠT ĐƯỢC"
            win_pitch = None
            a_p = pk_a.name if pk_a else "–"
            b_p = pk_b.name if pk_b else "–"

        win_hold = 0 if hold_a > hold_b + 0.10 else (1 if hold_b > hold_a + 0.10 else None)
        a_h = f"{hold_a:.2f}s" if hold_a > 0 else "–"
        b_h = f"{hold_b:.2f}s" if hold_b > 0 else "–"

        reg_a = vocal_register(pk_a.midi) if pk_a else ("–", MUTED)
        reg_b = vocal_register(pk_b.midi) if pk_b else ("–", MUTED)

        rows = [
            ("NỐT CAO NHẤT", row1_sub, a_p, b_p, win_pitch, COLORS[0], COLORS[1]),
            ("GIỮ HƠI LÂU NHẤT", "NỐT NGÂN DÀI", a_h, b_h, win_hold, COLORS[0], COLORS[1]),
            ("ÂM KHU ĐỈNH", "KỸ THUẬT HÁT", reg_a[0], reg_b[0], None, reg_a[1], reg_b[1]),
        ]

        y = 70
        for label, sub, val_a, val_b, win, col_va, col_vb in rows:
            dr.rounded_rectangle([(32, y), (W - 32, y + 82)], radius=14, fill=PANEL,
                                 outline=mix(LINE, TEXT, 0.10), width=1)
            # Giá trị A (trái).
            fnt = self.f_row if self.f_row.getlength(val_a) <= 290 else self.f_name
            x_a = 54
            if win == 0:
                self._draw_star(dr, x_a + 9, y + 40, 10, HOT)
                x_a += 26
            dr.text((x_a, y + 22), val_a, font=fnt, fill=HOT if win == 0 else col_va)

            # Tiêu chí ở giữa.
            lw = self.f_tag.getlength(label)
            sw = self.f_lbl.getlength(sub)
            dr.text((W // 2 - lw / 2, y + 16), label, font=self.f_tag, fill=TEXT)
            dr.text((W // 2 - sw / 2, y + 46), sub, font=self.f_lbl, fill=MUTED)

            # Giá trị B (phải, căn lề phải).
            fnt_b = self.f_row if self.f_row.getlength(val_b) <= 290 else self.f_name
            bw = fnt_b.getlength(val_b)
            x_b = W - 54 - bw
            if win == 1:
                self._draw_star(dr, W - 54 - 9, y + 40, 10, HOT)
                x_b -= 26
            dr.text((x_b, y + 22), val_b, font=fnt_b, fill=HOT if win == 1 else col_vb)
            y += 92

        # Thanh CTA kêu gọi bình chọn.
        cta = "BẠN CHẤM AI HÁT CUỐN HƠN? COMMENT A HAY B!"
        dr.rounded_rectangle([(32, 352), (W - 32, 412)], radius=16, fill=(24, 28, 52),
                             outline=(*HOT, 200), width=2)
        cw = self.f_name.getlength(cta)
        dr.text((W // 2 - cw / 2, 368), cta, font=self.f_name, fill=HOT)

        self._draw_progress(dr, now, HOT)
        return img.convert("RGB")

    def frame(self, now: float) -> Image.Image:
        if now < self.round_d:
            return self._frame_round(now, 0, now)
        if now < self.t_b_start:
            return self._frame_vs(now)
        if now < self.t_verdict:
            return self._frame_round(now, 1, now - self.t_b_start)
        return self._frame_verdict(now)


def _encoder_cmd(fps: int, out: Path | str, nthreads: int, *, w: int = W, h: int = H) -> list[str]:
    return ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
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
    """Video 1080x1920 không tiếng (fallback khi thiếu nguồn video); hai giọng cùng trục nốt."""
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
        from .platform_compat import concat_file_line

        lst = Path(tmp) / "list.txt"
        lst.write_text("".join(concat_file_line(s) for s in segs), encoding="utf-8")
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-c", "copy", str(out)])
        if r.returncode != 0:
            raise RuntimeError("ffmpeg lỗi khi nối các đoạn panel so sánh")
    return out


def _bar_frames(a: PanelData, b: PanelData, labels, round_d: float, trans_s: float,
                verdict_s: float, same_song: bool, total_d: float, lo: int, hi: int, fps: int):
    bar = CompareBattleBar(a, b, labels, round_d=round_d, trans_s=trans_s,
                           verdict_s=verdict_s, same_song=same_song, total_d=total_d)
    for i in range(lo, hi):
        yield bar.frame(i / fps).tobytes()


def _encode_bar_segment(args: tuple) -> str:
    a, b, labels, round_d, trans_s, verdict_s, same_song, total_d, lo, hi, fps, seg, nthreads = args
    _encode(_bar_frames(a, b, labels, round_d, trans_s, verdict_s, same_song, total_d, lo, hi, fps),
            _encoder_cmd(fps, seg, nthreads, w=W, h=BH))
    return seg


def render_battle_bar(a: PanelData, b: PanelData, out: Path, labels: tuple[str, str],
                      *, round_d: float | None = None, trans_s: float = 0.6,
                      verdict_s: float = 3.6, same_song: bool = False,
                      total_d: float | None = None, turn_s: float | None = None,
                      fps: int = 30) -> Path:
    """Thanh battle 4 hồi 1080x440 không tiếng đặt giữa split-screen ca sĩ A (trên) và B (dưới)."""
    from .threads import effective

    out = Path(out)
    rd = max(1.0, float(round_d if round_d is not None else (turn_s if turn_s is not None else a.duration)))
    tot = float(total_d) if total_d is not None else (rd * 2 + trans_s + verdict_s)
    n = int(round(tot * fps))
    workers = panel_workers(n)
    cap = effective()
    if workers <= 1:
        _encode(_bar_frames(a, b, labels, rd, trans_s, verdict_s, same_song, tot, 0, n, fps),
                _encoder_cmd(fps, out, cap, w=W, h=BH))
        return out
    per = max(1, cap // workers) if cap > 0 else 2
    bounds = [n * i // workers for i in range(workers + 1)]
    with tempfile.TemporaryDirectory(prefix="cmpbar_", dir=out.parent) as tmp:
        jobs = [(a, b, labels, rd, trans_s, verdict_s, same_song, tot,
                 bounds[i], bounds[i + 1], fps, str(Path(tmp) / f"seg{i}.mp4"), per)
                for i in range(workers)]
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:
            segs = pool.map(_encode_bar_segment, jobs, chunksize=1)
        from .platform_compat import concat_file_line

        lst = Path(tmp) / "list.txt"
        lst.write_text("".join(concat_file_line(s) for s in segs), encoding="utf-8")
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-c", "copy", str(out)])
        if r.returncode != 0:
            raise RuntimeError("ffmpeg lỗi khi nối thanh battle compare")
    return out

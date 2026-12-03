"""Panel "ĐO NỐT CAO" (1080x820): phím đàn Piano sáng theo nốt + block nốt Melodyne + đường cao độ neon + âm khu."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis.lyrics import nfc
from .analysis.notes import NoteEvent, midi_to_hz, note_name, vocal_register
from .config import FONTS_DIR

PW, PH = 1080, 820
BG = (11, 11, 22)
PANEL = (17, 19, 36)
BAND_WHITE = (23, 26, 48)
BAND_BLACK = (15, 17, 32)
LINE = (42, 46, 78)
TEXT = (245, 245, 250)
MUTED = (150, 155, 185)
COOL = (61, 214, 255)
PINK = (255, 61, 127)
HOT = (255, 178, 61)
_BLACK_PC = {1, 3, 6, 8, 10}

KX0, KX1 = 24, 112
GX0, GX1, GY0, GY1 = 122, 1044, 158, 566
WINDOW_S = 8.0
PLAYHEAD = 0.78


def _f(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), size)


F_XB = lambda s: _f("BeVietnamPro-ExtraBold.ttf", s)  # noqa: E731
F_B = lambda s: _f("BeVietnamPro-Bold.ttf", s)  # noqa: E731


def heat(p: float) -> tuple[int, int, int]:
    """0 -> xanh lạnh, 0.6 -> hồng, 1 -> cam nóng."""
    p = min(1.0, max(0.0, p))
    if p < 0.6:
        a, b, k = COOL, PINK, p / 0.6
    else:
        a, b, k = PINK, HOT, (p - 0.6) / 0.4
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


def mix(c, d, k: float):
    k = min(1.0, max(0.0, k))
    return tuple(int(c[i] * (1 - k) + d[i] * k) for i in range(3))


def smooth_midi_curve(midi: np.ndarray, max_gap: int = 4, sigma: float = 1.6) -> np.ndarray:
    """Làm mượt chuỗi cao độ MIDI trong từng đoạn hát liền mạch, giữ nguyên quãng nhảy lớn."""
    arr = np.asarray(midi, dtype=np.float32).copy()
    n = len(arr)
    if n < 3:
        return arr

    idx = np.flatnonzero(~np.isnan(arr))
    for k in range(len(idx) - 1):
        i0, i1 = int(idx[k]), int(idx[k + 1])
        gap = i1 - i0 - 1
        if 1 <= gap <= max_gap and abs(float(arr[i1] - arr[i0])) <= 2.5:
            arr[i0 + 1:i1] = np.linspace(arr[i0], arr[i1], gap + 2, dtype=np.float32)[1:-1]

    radius = max(1, int(round(sigma * 2.5)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    out = arr.copy()
    i = 0
    while i < n:
        if np.isnan(arr[i]):
            i += 1
            continue
        j = i + 1
        while j < n and not np.isnan(arr[j]) and abs(float(arr[j] - arr[j - 1])) <= 3.0:
            j += 1
        run = arr[i:j]
        if len(run) >= 4:
            smoothed = np.empty_like(run)
            m = len(run)
            for p in range(m):
                a0, a1 = max(0, p - radius), min(m, p + radius + 1)
                w = weights[(a0 - p + radius):(a1 - p + radius)]
                smoothed[p] = float(np.sum(run[a0:a1] * w) / np.sum(w))
            smoothed[0], smoothed[-1] = run[0], run[-1]
            out[i:j] = smoothed
        i = j
    return out


def draw_neon_curves(img_rgb: np.ndarray, runs: list[list[tuple[int, int, tuple[int, int, int]]]],
                     gx0: int, gy0: int, gx1: int, gy1: int, *,
                     fill_alpha: float = 0.16, bloom_strength: float = 0.62, width: int = 5) -> None:
    """Vẽ đường cong cao độ anti-aliased với lớp phủ gradient + hào quang neon nhẹ."""
    if not runs:
        return
    h_img, w_img = img_rgb.shape[:2]
    pad = 22
    rx0, ry0 = max(0, gx0 - pad), max(0, gy0 - pad)
    rx1, ry1 = min(w_img, gx1 + pad), min(h_img, gy1 + pad)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw <= 4 or rh <= 4:
        return

    roi = img_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
    bot_local = min(rh - 1, gy1 - ry0)

    if fill_alpha > 0:
        row_grad = np.linspace(fill_alpha, 0.015, max(1, rh), dtype=np.float32)[:, None, None]
        for run in runs:
            if len(run) < 2:
                continue
            pts_poly = [(px - rx0, py - ry0) for px, py, _ in run]
            pts_poly.append((run[-1][0] - rx0, bot_local))
            pts_poly.append((run[0][0] - rx0, bot_local))
            mask = np.zeros((rh, rw), dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(pts_poly, dtype=np.int32)], 255)
            mid_col = np.array(run[len(run) // 2][2], dtype=np.float32)
            alpha_map = (mask.astype(np.float32) * (1.0 / 255.0))[:, :, None] * row_grad
            roi = roi * (1.0 - alpha_map) + mid_col * alpha_map

    gw, gh = max(2, rw // 2), max(2, rh // 2)
    glow = np.zeros((gh, gw, 3), dtype=np.uint8)
    for run in runs:
        if len(run) < 2:
            continue
        for k in range(1, len(run)):
            x0, y0, _ = run[k - 1]
            x1, y1, col = run[k]
            p0 = ((x0 - rx0) // 2, (y0 - ry0) // 2)
            p1 = ((x1 - rx0) // 2, (y1 - ry0) // 2)
            cv2.line(glow, p0, p1, col, thickness=max(2, (width + 4) // 2), lineType=cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=4.8)
    glow_full = cv2.resize(glow, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    roi = np.clip(roi + glow_full * bloom_strength, 0.0, 255.0)
    roi_u8 = roi.astype(np.uint8)

    for run in runs:
        if len(run) < 2:
            continue
        for k in range(1, len(run)):
            x0, y0, _ = run[k - 1]
            x1, y1, col = run[k]
            p0 = (x0 - rx0, y0 - ry0)
            p1 = (x1 - rx0, y1 - ry0)
            cv2.line(roi_u8, p0, p1, col, thickness=width, lineType=cv2.LINE_AA)
            core = mix(col, (255, 255, 255), 0.52)
            cv2.line(roi_u8, p0, p1, core, thickness=max(1, width // 3), lineType=cv2.LINE_AA)

    img_rgb[ry0:ry1, rx0:rx1] = roi_u8


@dataclass
class PanelData:
    times: np.ndarray
    midi: np.ndarray
    events: list[NoteEvent]
    peak: NoteEvent | None
    y_lo: float
    y_hi: float
    song: str
    artist: str
    duration: float


class PitchPanel:
    def __init__(self, d: PanelData):
        self.d = d
        self.smooth_midi = smooth_midi_curve(d.midi)
        self.bg = self._static()
        self.f_note = F_XB(90)
        self.f_hz = F_B(24)
        self.f_val = F_XB(56)
        self.f_lbl = F_B(20)
        self.f_tag = F_XB(20)
        self.f_mini = F_XB(18)

    def y_of(self, m: float) -> float:
        span = max(1e-6, self.d.y_hi - self.d.y_lo)
        k = (m - self.d.y_lo) / span
        return GY1 - k * (GY1 - GY0)

    def x_of(self, t: float, now: float) -> float:
        t0 = now - WINDOW_S * PLAYHEAD
        return GX0 + (t - t0) / WINDOW_S * (GX1 - GX0)

    def _row_bounds(self, m: int) -> tuple[int, int]:
        step = (GY1 - GY0) / max(1e-6, self.d.y_hi - self.d.y_lo)
        yc = self.y_of(m)
        y0 = max(GY0, int(round(yc - step * 0.48)))
        y1 = min(GY1, int(round(yc + step * 0.48)))
        return y0, max(y0 + 2, y1)

    def _static(self) -> Image.Image:
        img = Image.new("RGB", (PW, PH), BG)
        d = ImageDraw.Draw(img)
        for x in range(0, PW, 4):
            d.line([(x, 0), (x, 4)], fill=heat(x / PW), width=4)

        f = F_XB(26)
        label = "ĐO NỐT CAO"
        w = f.getlength(label)
        d.rounded_rectangle([(26, 22), (26 + w + 36, 66)], radius=22, fill=PINK)
        d.text((44, 27), label, font=f, fill=TEXT)

        meta = nfc(f"{self.d.song} · {self.d.artist}")
        mf = F_B(23)
        while mf.getlength(meta) > 540 and len(meta) > 10:
            meta = meta[:-2] + "…"
        d.text((28, 78), meta, font=mf, fill=MUTED)

        # Khung nền đồ thị piano-roll + dải piano bên trái.
        d.rounded_rectangle([(KX0 - 4, GY0 - 12), (GX1 + 12, GY1 + 12)], radius=20, fill=PANEL,
                            outline=mix(LINE, TEXT, 0.10), width=1)

        m_lo = int(np.ceil(self.d.y_lo))
        m_hi = int(np.floor(self.d.y_hi))
        # Lưới & dải lane theo từng bán cung.
        for m in range(m_lo, m_hi + 1):
            y0, y1 = self._row_bounds(m)
            is_black = (m % 12) in _BLACK_PC
            d.rectangle([(GX0, y0), (GX1, y1)], fill=BAND_BLACK if is_black else BAND_WHITE)
            if m % 12 == 0:
                yc = int(round(self.y_of(m)))
                d.line([(GX0, yc), (GX1, yc)], fill=mix(LINE, TEXT, 0.25), width=1)

        # Bàn phím Piano dọc bên trái (vẽ phím trắng trước, phím đen đè nổi gọn gàng).
        fl = F_XB(17)
        for m in range(m_lo, m_hi + 1):
            if (m % 12) in _BLACK_PC:
                continue
            y0, y1 = self._row_bounds(m)
            is_c = (m % 12 == 0)
            d.rounded_rectangle([(KX0, y0 + 1), (KX1, y1 - 1)], radius=5,
                                fill=(226, 230, 242) if is_c else (188, 194, 214),
                                outline=(120, 126, 152), width=1)
            if is_c or (m % 12 == 7 and (y1 - y0) >= 16):
                nm = note_name(m)
                d.text((KX0 + 8, max(y0, (y0 + y1) // 2 - 9)), nm, font=fl, fill=(18, 22, 42))
        for m in range(m_lo, m_hi + 1):
            if (m % 12) not in _BLACK_PC:
                continue
            y0, y1 = self._row_bounds(m)
            d.rounded_rectangle([(KX0, y0 + 1), (KX0 + int((KX1 - KX0) * 0.64), y1 - 1)], radius=4,
                                fill=(22, 24, 38), outline=(58, 64, 96), width=1)

        if self.d.peak is not None:
            yp = self.y_of(self.d.peak.midi)
            for x in range(GX0, GX1, 22):
                d.line([(x, yp), (min(x + 11, GX1), yp)], fill=mix(HOT, PANEL, 0.40), width=2)
            tag = f"ĐỈNH {self.d.peak.name}"
            tw = F_XB(18).getlength(tag) + 18
            ty = max(GY0 + 4, int(yp - 28))
            d.rounded_rectangle([(GX1 - tw - 6, ty), (GX1 - 6, ty + 24)], radius=8,
                                fill=mix(HOT, BG, 0.72), outline=HOT, width=1)
            d.text((GX1 - tw + 3, ty + 2), tag, font=F_XB(18), fill=HOT)

        # Khung 3 thẻ thông số phía dưới.
        for i, t in enumerate(("THẤP NHẤT", "CAO NHẤT", "GIỮ LÂU NHẤT")):
            x = 40 + i * 340
            d.rounded_rectangle([(x, 632), (x + 320, 776)], radius=20, fill=PANEL,
                                outline=mix(LINE, TEXT, 0.08), width=1)
            d.text((x + 24, 650), t, font=F_B(20), fill=MUTED)
        d.rounded_rectangle([(40, 796), (PW - 40, 804)], radius=4, fill=(28, 31, 56))
        return img

    def _current(self, now: float) -> float | None:
        a, b = np.searchsorted(self.d.times, [now - 0.09, now + 0.02])
        w = self.smooth_midi[a:b]
        w = w[~np.isnan(w)]
        return float(np.median(w)) if len(w) else None

    def _collect_runs(self, now: float) -> list[list[tuple[int, int, tuple[int, int, int]]]]:
        d0 = self.d
        t0 = now - WINDOW_S * PLAYHEAD
        a, b = np.searchsorted(d0.times, [t0, now])
        if b - a < 2:
            return []
        ts = d0.times[a:b]
        ms = self.smooth_midi[a:b]
        span = max(1e-6, d0.y_hi - d0.y_lo)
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
            py = int(round(max(GY0 - 6, min(GY1 + 6, self.y_of(m)))))
            col = heat((m - d0.y_lo) / span)
            if not cur or (px, py) != (cur[-1][0], cur[-1][1]):
                cur.append((px, py, col))
            pm = m
        if len(cur) >= 2:
            runs.append(cur)
        return runs

    def _draw_spectrum(self, dr: ImageDraw.ImageDraw, now: float, in_peak: bool) -> None:
        d0 = self.d
        span = max(1e-6, d0.y_hi - d0.y_lo)
        n_bars = 38
        bx0, bx1 = 44, PW - 44
        step = (bx1 - bx0) / n_bars
        y_base = 616
        for i in range(n_bars):
            t_s = now - 1.8 + (i / (n_bars - 1)) * 1.8
            idx = int(np.clip(np.searchsorted(d0.times, t_s), 0, max(0, len(self.smooth_midi) - 1)))
            mv = float(self.smooth_midi[idx]) if len(self.smooth_midi) else np.nan
            if np.isnan(mv):
                amp = 0.12 + 0.04 * abs(np.sin(now * 4.0 + i * 0.4))
                col = mix(LINE, MUTED, 0.32)
            else:
                amp = np.clip((mv - d0.y_lo) / span, 0.18, 1.0)
                col = HOT if in_peak else heat(amp)
            bh = max(4, int(22 * amp))
            rx = int(bx0 + i * step)
            rw = max(6, int(step * 0.58))
            dr.rounded_rectangle([(rx, y_base - bh), (rx + rw, y_base)], radius=3, fill=col)

    def frame(self, now: float) -> Image.Image:
        d0 = self.d
        pk = d0.peak
        in_peak = pk is not None and pk.start <= now <= pk.end
        cur = self._current(now)
        arr = np.asarray(self.bg).copy()

        # Vùng sáng nốt đỉnh trên lưới thời gian.
        if pk is not None and now >= pk.start:
            px0 = max(GX0, int(round(self.x_of(pk.start, now))))
            px1 = min(GX1, int(round(self.x_of(min(now, pk.end), now))))
            if px1 > px0 + 2:
                beam = arr[GY0:GY1, px0:px1].astype(np.float32)
                ab = 0.20 if in_peak else 0.09
                arr[GY0:GY1, px0:px1] = np.clip(beam * (1.0 - ab) + np.array(HOT, np.float32) * ab, 0, 255).astype(np.uint8)

        draw_neon_curves(arr, self._collect_runs(now), GX0, GY0, GX1, GY1,
                         fill_alpha=0.16, bloom_strength=0.62, width=5)
        img = Image.fromarray(arr, "RGB")
        dr = ImageDraw.Draw(img, "RGBA")

        # 1. Phát sáng phím Piano đang hát + dải lan nhẹ trên hàng nốt tương ứng.
        if cur is not None:
            m_key = int(round(cur))
            if self.d.y_lo <= m_key <= self.d.y_hi:
                ky0, ky1 = self._row_bounds(m_key)
                _, reg_col = vocal_register(cur)
                key_col = HOT if in_peak else reg_col
                is_blk = (m_key % 12) in _BLACK_PC
                kx_end = KX0 + int((KX1 - KX0) * 0.66) if is_blk else KX1
                dr.rectangle([(GX0, ky0), (GX1, ky1)], fill=(*key_col, 32))
                dr.rounded_rectangle([(KX0, ky0 + 1), (kx_end, ky1 - 1)], radius=5,
                                     fill=(*key_col, 245), outline=(255, 255, 255, 220), width=2)
                if not is_blk and (ky1 - ky0) >= 14:
                    dr.text((KX0 + 8, max(ky0, (ky0 + ky1) // 2 - 9)), note_name(m_key),
                            font=F_XB(17), fill=BG)

        # 2. Thanh khối Melodyne note-blocks cho từng nốt đã giữ ổn định.
        t0_win = now - WINDOW_S * PLAYHEAD
        row_h = (GY1 - GY0) / max(1e-6, d0.y_hi - d0.y_lo)
        bh = max(9, min(14, int(round(row_h * 0.44))))
        for e in d0.events:
            if e.end < t0_win or e.start > now:
                continue
            bx0 = max(GX0, self.x_of(e.start, now))
            bx1 = min(GX1, self.x_of(min(now, e.end), now))
            if bx1 <= bx0 + 2:
                continue
            is_pk = pk is not None and e.start == pk.start
            _, rcol = vocal_register(e.midi)
            bcol = HOT if is_pk else rcol
            by = self.y_of(e.midi)
            dr.rounded_rectangle([(bx0, by - bh), (bx1, by + bh)], radius=min(9, bh),
                                 fill=(*bcol, 95 if not is_pk else 135), outline=(*bcol, 235), width=2)
            if bx1 - bx0 >= 48:
                dr.text((bx0 + 8, by - 10), e.name, font=F_XB(16), fill=(255, 255, 255, 240))

        # 3. Nhãn nốt cao nhất nếu đã xuất hiện trên khung.
        if pk is not None and now >= pk.start:
            x = self.x_of(pk.start, now)
            y = self.y_of(pk.midi)
            if GX0 - 40 <= x <= GX1:
                tag = f"NỐT CAO NHẤT · {pk.name}"
                tw = self.f_tag.getlength(tag)
                tx = min(max(GX0, x - 10), GX1 - tw - 24)
                ty = max(GY0 + 4, y - 48)
                dr.rounded_rectangle([(tx, ty), (tx + tw + 24, ty + 34)], radius=11, fill=(*HOT, 240))
                dr.text((tx + 12, ty + 4), tag, font=self.f_tag, fill=BG)

        # 4. Vạch playhead + con trỏ + nhãn âm khu & nốt live ở header.
        xh = GX0 + PLAYHEAD * (GX1 - GX0)
        dr.line([(xh, GY0 - 8), (xh, GY1 + 8)], fill=(255, 255, 255, 76), width=2)
        active_ev = next((e for e in d0.events if e.start <= now <= e.end), None)
        if cur is not None:
            y = self.y_of(cur)
            reg_lbl, reg_col = vocal_register(cur)
            col = HOT if in_peak else reg_col
            for r, a in ((26, 48), (16, 110), (10, 215), (5, 255)):
                fc = (255, 255, 255, 255) if r == 5 else (*col, a)
                dr.ellipse([(xh - r, y - r), (xh + r, y + r)], fill=fc)
            # Pill âm khu ngay cạnh badge ĐO NỐT CAO.
            rw = self.f_mini.getlength(reg_lbl) + 28
            dr.rounded_rectangle([(248, 25), (248 + rw, 63)], radius=18,
                                 fill=(*col, 36), outline=(*col, 220), width=2)
            dr.text((262, 31), reg_lbl, font=self.f_mini, fill=col)

            name = note_name(cur)
            nw = self.f_note.getlength(name)
            dr.text((PW - 40 - nw, 4), name, font=self.f_note, fill=col)
            hz = f"{midi_to_hz(round(cur)):.0f} Hz"
            if active_ev is not None:
                hz += f" · {max(0.0, now - active_ev.start):.1f}s"
            dr.text((PW - 40 - nw - 16 - self.f_hz.getlength(hz), 50), hz, font=self.f_hz, fill=MUTED)

            bw = self.f_mini.getlength(name) + 20
            bx = min(GX1 - bw - 4, xh + 16)
            by = max(GY0 + 4, min(GY1 - 36, y - 16))
            dr.rounded_rectangle([(bx, by), (bx + bw, by + 32)], radius=10,
                                 fill=(12, 14, 28, 226), outline=(*col, 235), width=2)
            dr.text((bx + 10, by + 4), name, font=self.f_mini, fill=TEXT)
        else:
            dr.text((PW - 130, 4), "–", font=self.f_note, fill=MUTED)

        if in_peak and pk is not None:
            held = max(0.0, now - pk.start)
            pct = min(1.0, held / max(0.2, pk.hold))
            dr.rounded_rectangle([(KX0 - 4, GY0 - 12), (GX1 + 12, GY1 + 12)], radius=20,
                                 outline=(*HOT, 230), width=4)
            msg = f"GIỮ NỐT ĐỈNH {pk.name} · {held:.1f}s"
            mw = self.f_tag.getlength(msg) + 32
            dr.rounded_rectangle([(GX0, GY0 - 44), (GX0 + mw, GY0 - 12)], radius=12, fill=HOT)
            dr.text((GX0 + 16, GY0 - 40), msg, font=self.f_tag, fill=BG)
            dr.rounded_rectangle([(GX0, GY0 - 10), (GX0 + mw * pct, GY0 - 5)], radius=3, fill=HOT)

        self._draw_spectrum(dr, now, in_peak)

        done = [e for e in d0.events if e.end <= now]
        low = min((e.midi for e in done), default=None)
        high = max(done, key=lambda e: e.midi, default=None)
        hold = max((e.hold for e in done), default=0.0)
        vals = [(note_name(low) if low is not None else "–", TEXT),
                (note_name(high.midi) if high else "–", HOT if (pk is not None and now >= pk.start) else TEXT),
                (f"{hold:.1f}s" if hold else "–", COOL if hold else TEXT)]
        for i, (v, col) in enumerate(vals):
            dr.text((40 + i * 340 + 24, 684), v, font=self.f_val, fill=col)

        k = min(1.0, now / d0.duration) if d0.duration else 0.0
        if k > 0:
            dr.rounded_rectangle([(40, 796), (40 + (PW - 80) * k, 804)], radius=4, fill=HOT if in_peak else heat(k))
        return img.convert("RGB")


PARALLEL_MIN_FRAMES = 60
PARALLEL_MIN_CORES = 4
MAX_WORKERS = 8
SEG_FFMPEG_THREADS = 2


def panel_workers(n_frames: int) -> int:
    from .threads import effective

    cores = os.cpu_count() or 1
    if cores < PARALLEL_MIN_CORES or n_frames < PARALLEL_MIN_FRAMES:
        return 1
    cap = effective()
    return max(1, min(MAX_WORKERS, cores, cap if cap > 0 else cores))


def _encoder_cmd(fps: int, out: Path | str, nthreads: int) -> list[str]:
    extra = os.environ.get("AUTOCLIP_PANEL_TEST_FFMPEG_EXTRA", "").split()
    return ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{PW}x{PH}",
            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", *extra,
            *(["-threads", str(nthreads)] if nthreads > 0 else []), str(out)]


def draw_frames(d: PanelData, lo: int, hi: int, fps: int):
    panel = PitchPanel(d)
    fail_at = int(os.environ.get("AUTOCLIP_PANEL_TEST_FAIL_AT", "-1"))
    for i in range(lo, hi):
        if i == fail_at:
            raise RuntimeError("panel test failure")
        yield panel.frame(i / fps).tobytes()


def _encode(frames, cmd: list[str]) -> None:
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    ok = False
    try:
        for blob in frames:
            proc.stdin.write(blob)
        proc.stdin.close()
        ok = True
    except BrokenPipeError as e:
        raise RuntimeError("ffmpeg lỗi khi render panel") from e
    finally:
        if not ok:
            proc.kill()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError("ffmpeg lỗi khi render panel")


def _worker_init() -> None:
    def _bye(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, _bye)


def _encode_segment(args: tuple) -> str:
    d, lo, hi, fps, seg, nthreads = args
    _encode(draw_frames(d, lo, hi, fps), _encoder_cmd(fps, seg, nthreads))
    return seg


def _render_parallel(d: PanelData, out: Path, n: int, fps: int, workers: int, nthreads: int) -> None:
    if not out.parent.is_dir():
        raise RuntimeError(f"ffmpeg lỗi khi render panel: không có thư mục {out.parent}")
    per = max(1, nthreads // workers) if nthreads > 0 else SEG_FFMPEG_THREADS
    bounds = [n * i // workers for i in range(workers + 1)]
    with tempfile.TemporaryDirectory(prefix="panel_", dir=out.parent) as tmp:
        jobs = [(d, bounds[i], bounds[i + 1], fps, str(Path(tmp) / f"seg{i}.mp4"), per) for i in range(workers)]
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:
            segs = pool.map(_encode_segment, jobs, chunksize=1)
            pool.close()
            pool.join()
        lst = Path(tmp) / "list.txt"
        lst.write_text("".join("file '" + s.replace("'", "'\\''") + "'\n" for s in segs))
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-c", "copy", str(out)])
        if r.returncode != 0:
            raise RuntimeError("ffmpeg lỗi khi nối các đoạn panel")


def render_panel(d: PanelData, out: Path, fps: int = 30) -> Path:
    from .threads import effective

    n = int(round(d.duration * fps))
    workers = panel_workers(n)
    cap = effective()
    if workers > 1:
        _render_parallel(d, out, n, fps, workers, cap)
    else:
        _encode(draw_frames(d, 0, n, fps), _encoder_cmd(fps, out, cap))
    return out

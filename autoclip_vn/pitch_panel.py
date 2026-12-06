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
BG = (10, 12, 20)
PANEL = (15, 19, 32)
BAND_WHITE = (22, 27, 46)
BAND_BLACK = (14, 17, 30)
LINE = (36, 42, 68)
TEXT = (245, 245, 250)
MUTED = (148, 156, 186)
COOL = (61, 214, 255)
PINK = (255, 61, 127)
HOT = (255, 178, 61)
_BLACK_PC = {1, 3, 6, 8, 10}

KX0, KX1 = 26, 114
GX0, GX1, GY0, GY1 = 116, 1050, 128, 624
WINDOW_S = 8.0
PLAYHEAD = 0.76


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


def smooth_midi_curve(midi: np.ndarray, max_gap: int = 4, sigma: float = 2.0) -> np.ndarray:
    """Làm mượt chuỗi cao độ MIDI trong từng đoạn hát liền mạch (median + Gaussian), giữ nguyên quãng nhảy."""
    arr = np.asarray(midi, dtype=np.float32).copy()
    n = len(arr)
    if n < 3:
        return arr

    idx = np.flatnonzero(~np.isnan(arr))
    for k in range(len(idx) - 1):
        i0, i1 = int(idx[k]), int(idx[k + 1])
        gap = i1 - i0 - 1
        if 1 <= gap <= max_gap and abs(float(arr[i1] - arr[i0])) <= 1.8:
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
        while j < n and not np.isnan(arr[j]) and abs(float(arr[j] - arr[j - 1])) <= 1.8:
            j += 1
        run = arr[i:j]
        if len(run) >= 4:
            m = len(run)
            med = np.empty_like(run)
            for p in range(m):
                med[p] = float(np.median(run[max(0, p - 2):min(m, p + 3)]))
            smoothed = np.empty_like(run)
            for p in range(m):
                a0, a1 = max(0, p - radius), min(m, p + radius + 1)
                w = weights[(a0 - p + radius):(a1 - p + radius)]
                smoothed[p] = float(np.sum(med[a0:a1] * w) / np.sum(w))
            smoothed[0], smoothed[-1] = med[0], med[-1]
            out[i:j] = smoothed
        i = j
    return out


def segment_melody_blobs(times: np.ndarray, midi: np.ndarray, min_dur: float = 0.10,
                         tol: float = 0.65, max_gap: float = 0.06) -> list[NoteEvent]:
    """Nhóm các khung hát liền mạch thành từng block nốt kiểu Melodyne để vẽ mượt mà trên piano roll."""
    events: list[NoteEvent] = []
    seg: list[int] = []

    def flush() -> None:
        if len(seg) >= 2:
            t0, t1 = float(times[seg[0]]), float(times[seg[-1]])
            if t1 - t0 >= min_dur:
                vals = midi[seg]
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    events.append(NoteEvent(start=t0, end=t1, midi=float(np.median(vals))))

    for i in range(len(times)):
        m = float(midi[i])
        if np.isnan(m):
            if seg and float(times[i] - times[seg[-1]]) > max_gap:
                flush()
                seg = []
            continue
        if seg:
            tail = midi[seg[-12:]]
            tail = tail[~np.isnan(tail)]
            if len(tail) and abs(m - float(np.median(tail))) > tol:
                flush()
                seg = []
        seg.append(i)
    flush()
    return events


def draw_piano_keyboard(dr: ImageDraw.ImageDraw, x0: int, x1: int, y_lo: float, y_hi: float, y_of_fn,
                        *, gy0: int, gy1: int, active_midi: float | None = None,
                        active_col: tuple[int, int, int] | None = None,
                        font: ImageFont.FreeTypeFont | None = None) -> None:
    """Vẽ bàn phím Piano dọc chân thực (phím trắng khít liền mạch, phím đen đè nổi 58% bên trái)."""
    m_lo = int(np.floor(y_lo))
    m_hi = int(np.ceil(y_hi))
    act_m = int(round(active_midi)) if active_midi is not None else None
    step = abs(float(y_of_fn(0)) - float(y_of_fn(1)))
    whites = [m for m in range(m_lo - 1, m_hi + 2) if (m % 12) not in _BLACK_PC]

    # 1. Phím trắng khít ranh giới nhau (mỗi phím kéo dài tới trung điểm 2 phím trắng kề cạnh).
    for k, m in enumerate(whites):
        prev_w = whites[k - 1] if k > 0 else m - 2
        next_w = whites[k + 1] if k + 1 < len(whites) else m + 2
        yt = max(float(gy0), float(y_of_fn((m + next_w) * 0.5)))
        yb = min(float(gy1), float(y_of_fn((prev_w + m) * 0.5)))
        if yb - yt < 2.0:
            continue
        is_c = (m % 12 == 0)
        is_act = act_m == m and active_col is not None
        fill = active_col if is_act else ((247, 249, 255) if is_c else (232, 236, 245))
        dr.rectangle([(x0, int(round(yt))), (x1, int(round(yb)))],
                     fill=fill, outline=(170, 180, 204), width=1)
        if font is not None and (yb - yt) >= 13 and (is_c or (m % 12 in (5, 7) and step >= 15)):
            nm = note_name(m)
            nw = font.getlength(nm)
            tx = max(x0 + int((x1 - x0) * 0.56), x1 - nw - 6)
            ty = int(round((yt + yb) * 0.5 - font.size * 0.55))
            dr.text((tx, ty), nm, font=font, fill=BG if is_act else (28, 34, 58))

    # 2. Phím đen nổi phía trên (58% bề rộng bên trái).
    bx1 = x0 + int((x1 - x0) * 0.58)
    half_b = max(3.0, step * 0.36)
    for m in range(m_lo, m_hi + 1):
        if (m % 12) not in _BLACK_PC:
            continue
        yc = float(y_of_fn(m))
        yt = max(float(gy0 + 1), yc - half_b)
        yb = min(float(gy1 - 1), yc + half_b)
        if yb - yt < 2.0:
            continue
        is_act = act_m == m and active_col is not None
        fill = active_col if is_act else (20, 24, 38)
        outline = (255, 255, 255) if is_act else (58, 68, 102)
        dr.rounded_rectangle([(x0, int(round(yt))), (bx1, int(round(yb)))], radius=3,
                             fill=fill, outline=outline, width=2 if is_act else 1)


def draw_neon_curves(img_rgb: np.ndarray, runs: list[list[tuple[int, int, tuple[int, int, int]]]],
                     gx0: int, gy0: int, gx1: int, gy1: int, *,
                     fill_alpha: float = 0.0, bloom_strength: float = 0.22, width: int = 3) -> None:
    """Vẽ dải cao độ mảnh, mượt anti-aliased với hào quang studio gọn gàng (mặc định không tô rèm đáy)."""
    if not runs:
        return
    h_img, w_img = img_rgb.shape[:2]
    pad = 18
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

    if bloom_strength > 0:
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
                cv2.line(glow, p0, p1, col, thickness=max(2, (width + 2) // 2), lineType=cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=2.8)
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
            core = mix(col, (255, 255, 255), 0.72)
            cv2.line(roi_u8, p0, p1, core, thickness=1, lineType=cv2.LINE_AA)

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
        self.blobs = segment_melody_blobs(d.times, self.smooth_midi)
        self.f_note = F_XB(84)
        self.f_hz = F_B(23)
        self.f_val = F_XB(48)
        self.f_lbl = F_B(19)
        self.f_tag = F_XB(19)
        self.f_mini = F_XB(17)
        self.f_key = F_XB(14)
        self.f_blob = F_XB(14)
        self.bg = self._static()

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

        f = F_XB(24)
        label = "ĐO NỐT CAO"
        w = f.getlength(label)
        d.rounded_rectangle([(26, 18), (26 + w + 34, 58)], radius=20, fill=PINK)
        d.text((43, 22), label, font=f, fill=TEXT)

        meta = nfc(f"{self.d.song} · {self.d.artist}") if self.d.artist else nfc(self.d.song)
        mf = F_B(22)
        while mf.getlength(meta) > 540 and len(meta) > 10:
            meta = meta[:-2] + "…"
        d.text((28, 70), meta, font=mf, fill=MUTED)

        # Khung nền đồ thị piano-roll + dải piano bên trái.
        d.rounded_rectangle([(KX0 - 4, GY0 - 8), (GX1 + 8, GY1 + 8)], radius=18, fill=PANEL,
                            outline=mix(LINE, TEXT, 0.12), width=1)

        m_lo = int(np.ceil(self.d.y_lo))
        m_hi = int(np.floor(self.d.y_hi))
        # Lưới lane bán cung kiểu Melodyne.
        for m in range(m_lo, m_hi + 1):
            y0, y1 = self._row_bounds(m)
            is_black = (m % 12) in _BLACK_PC
            d.rectangle([(GX0, y0), (GX1, y1)], fill=BAND_BLACK if is_black else BAND_WHITE)
            if m % 12 == 0:
                yc = int(round(self.y_of(m)))
                d.line([(GX0, yc), (GX1, yc)], fill=mix(LINE, TEXT, 0.28), width=1)
            elif not is_black:
                d.line([(GX0, y0), (GX1, y0)], fill=mix(LINE, PANEL, 0.40), width=1)

        # Bàn phím Piano dọc chân thực bên trái (tĩnh nền, highlight sống trên frame).
        draw_piano_keyboard(d, KX0, KX1, self.d.y_lo, self.d.y_hi, self.y_of,
                            gy0=GY0, gy1=GY1, font=self.f_key)

        if self.d.peak is not None:
            yp = self.y_of(self.d.peak.midi)
            for x in range(GX0, GX1, 20):
                d.line([(x, yp), (min(x + 10, GX1), yp)], fill=mix(HOT, PANEL, 0.35), width=2)
            tag = f"ĐỈNH {self.d.peak.name}"
            tw = F_XB(16).getlength(tag) + 16
            ty = max(GY0 + 4, int(yp - 26))
            d.rounded_rectangle([(GX1 - tw - 6, ty), (GX1 - 6, ty + 22)], radius=7,
                                fill=mix(HOT, BG, 0.72), outline=HOT, width=1)
            d.text((GX1 - tw + 2, ty + 1), tag, font=F_XB(16), fill=HOT)

        # Dải Telemetry Studio phía dưới (1 hàng 3 thẻ).
        for i, t in enumerate(("QUÃNG GIỌNG", "ĐỈNH CAO NHẤT", "GIỮ LÂU NHẤT")):
            x = 40 + i * 340
            d.rounded_rectangle([(x, 646), (x + 320, 774)], radius=18, fill=PANEL,
                                outline=mix(LINE, TEXT, 0.10), width=1)
            d.text((x + 22, 662), t, font=F_B(18), fill=MUTED)
        d.rounded_rectangle([(40, 794), (PW - 40, 802)], radius=4, fill=(24, 28, 50))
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
            if np.isnan(m) or (pm is not None and abs(m - pm) > 1.8):
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
                if np.isnan(m):
                    pm = None
                    continue
            px = int(round(self.x_of(float(ts[k]), now)))
            py = int(round(max(GY0 + 2, min(GY1 - 2, self.y_of(m)))))
            col = heat((m - d0.y_lo) / span)
            if not cur or (px, py) != (cur[-1][0], cur[-1][1]):
                cur.append((px, py, col))
            pm = m
        if len(cur) >= 2:
            runs.append(cur)
        return runs

    def frame(self, now: float) -> Image.Image:
        d0 = self.d
        pk = d0.peak
        in_peak = pk is not None and pk.start <= now <= pk.end
        cur = self._current(now)
        img = self.bg.copy()
        dr = ImageDraw.Draw(img, "RGBA")

        # Vùng sáng nốt đỉnh trên lưới thời gian.
        if pk is not None and now >= pk.start:
            px0 = max(GX0, int(round(self.x_of(pk.start, now))))
            px1 = min(GX1, int(round(self.x_of(min(now, pk.end), now))))
            if px1 > px0 + 2:
                dr.rectangle([(px0, GY0), (px1, GY1)], fill=(*HOT, 44 if in_peak else 20))

        # 1. Phát sáng phím Piano đang hát + dải lane nhẹ (bằng helper chuẩn 3D).
        if cur is not None:
            m_key = int(round(cur))
            if self.d.y_lo <= m_key <= self.d.y_hi:
                ky0, ky1 = self._row_bounds(m_key)
                _, reg_col = vocal_register(cur)
                key_col = HOT if in_peak else reg_col
                dr.rectangle([(GX0, ky0), (GX1, ky1)], fill=(*key_col, 30))
                draw_piano_keyboard(dr, KX0, KX1, self.d.y_lo, self.d.y_hi, self.y_of,
                                    gy0=GY0, gy1=GY1, active_midi=cur, active_col=key_col, font=self.f_key)

        # 2. Thanh khối Melodyne note-blobs cho mọi nốt trong giai điệu + nổi bật nốt đỉnh.
        t0_win = now - WINDOW_S * PLAYHEAD
        row_h = (GY1 - GY0) / max(1e-6, d0.y_hi - d0.y_lo)
        bh = max(7, min(12, int(round(row_h * 0.38))))
        for e in self.blobs:
            if e.end < t0_win or e.start > now:
                continue
            bx0 = max(GX0, self.x_of(e.start, now))
            bx1 = min(GX1, self.x_of(min(now, e.end), now))
            if bx1 <= bx0 + 2:
                continue
            is_pk = pk is not None and (e.end >= pk.start and e.start <= pk.end and abs(e.midi - pk.midi) <= 0.8)
            _, rcol = vocal_register(e.midi)
            bcol = HOT if is_pk else rcol
            by = self.y_of(e.midi)
            dr.rounded_rectangle([(bx0, by - bh), (bx1, by + bh)], radius=min(8, bh),
                                 fill=(*bcol, 145 if is_pk else 80),
                                 outline=(*bcol, 240 if is_pk else 195), width=2 if is_pk else 1)
            if bx1 - bx0 >= 52:
                dr.text((bx0 + 7, by - 9), e.name, font=self.f_blob, fill=(255, 255, 255, 240))

        # 3. Vẽ dải cong vibrato mảnh sắc nét đè lên Melodyne blobs.
        arr = np.asarray(img.convert("RGB")).copy()
        draw_neon_curves(arr, self._collect_runs(now), GX0, GY0, GX1, GY1,
                         fill_alpha=0.0, bloom_strength=0.22, width=3)
        img = Image.fromarray(arr, "RGB")
        dr = ImageDraw.Draw(img, "RGBA")

        # 4. Nhãn nốt cao nhất + khung highlight khi đang giữ đỉnh.
        if pk is not None and now >= pk.start:
            x = self.x_of(pk.start, now)
            y = self.y_of(pk.midi)
            if GX0 - 40 <= x <= GX1:
                tag = f"NỐT CAO NHẤT · {pk.name}"
                tw = self.f_tag.getlength(tag)
                tx = min(max(GX0 + 8, x - 10), GX1 - tw - 28)
                ty = max(GY0 + 6, y - 42)
                dr.rounded_rectangle([(tx, ty), (tx + tw + 22, ty + 30)], radius=9, fill=(*HOT, 240))
                dr.text((tx + 11, ty + 3), tag, font=self.f_tag, fill=BG)

        # 5. Vạch playhead + con trỏ + nhãn âm khu & nốt live ở header.
        xh = GX0 + PLAYHEAD * (GX1 - GX0)
        dr.line([(xh, GY0 - 6), (xh, GY1 + 6)], fill=(255, 255, 255, 86), width=2)
        active_ev = next((e for e in d0.events if e.start <= now <= e.end), None)
        if cur is not None:
            y = self.y_of(cur)
            reg_lbl, reg_col = vocal_register(cur)
            col = HOT if in_peak else reg_col
            for r, a in ((18, 55), (11, 145), (5, 255)):
                fc = (255, 255, 255, 255) if r == 5 else (*col, a)
                dr.ellipse([(xh - r, y - r), (xh + r, y + r)], fill=fc)
            # Pill âm khu cạnh badge ĐO NỐT CAO.
            rw = self.f_mini.getlength(reg_lbl) + 26
            dr.rounded_rectangle([(236, 20), (236 + rw, 56)], radius=18,
                                 fill=(*col, 34), outline=(*col, 215), width=2)
            dr.text((249, 25), reg_lbl, font=self.f_mini, fill=col)

            name = note_name(cur)
            nw = self.f_note.getlength(name)
            dr.text((PW - 38 - nw, 4), name, font=self.f_note, fill=col)
            hz = f"{midi_to_hz(round(cur)):.0f} Hz"
            if active_ev is not None:
                hz += f" · {max(0.0, now - active_ev.start):.1f}s"
            dr.text((PW - 38 - nw - 16 - self.f_hz.getlength(hz), 48), hz, font=self.f_hz, fill=MUTED)

            bw = self.f_mini.getlength(name) + 18
            bx = min(GX1 - bw - 6, xh + 14)
            by = max(GY0 + 4, min(GY1 - 34, y - 15))
            dr.rounded_rectangle([(bx, by), (bx + bw, by + 30)], radius=9,
                                 fill=(10, 12, 22, 230), outline=(*col, 235), width=2)
            dr.text((bx + 9, by + 3), name, font=self.f_mini, fill=TEXT)
        else:
            dr.text((PW - 124, 4), "–", font=self.f_note, fill=MUTED)

        if in_peak and pk is not None:
            held = max(0.0, now - pk.start)
            pct = min(1.0, held / max(0.2, pk.hold))
            dr.rounded_rectangle([(KX0 - 4, GY0 - 8), (GX1 + 8, GY1 + 8)], radius=18,
                                 outline=(*HOT, 230), width=3)
            msg = f"GIỮ NỐT ĐỈNH {pk.name} · {held:.1f}s"
            mw = self.f_tag.getlength(msg) + 28
            dr.rounded_rectangle([(GX0 + 12, GY0 + 10), (GX0 + 12 + mw, GY0 + 42)], radius=10, fill=HOT)
            dr.text((GX0 + 26, GY0 + 14), msg, font=self.f_tag, fill=BG)
            dr.rounded_rectangle([(GX0 + 12, GY0 + 45), (GX0 + 12 + mw * pct, GY0 + 49)], radius=2, fill=HOT)

        done = [e for e in d0.events if e.end <= now]
        low = min((e.midi for e in done), default=None)
        high = max(done, key=lambda e: e.midi, default=None)
        hold = max((e.hold for e in done), default=0.0)
        range_txt = f"{note_name(low)} – {high.name}" if (low is not None and high is not None) else "–"
        hi_txt = high.name if high is not None else "–"
        hi_hz = f"{midi_to_hz(high.midi):.0f} Hz" if high is not None else ""
        hold_txt = f"{hold:.1f}s" if hold else "–"

        dr.text((40 + 22, 696), range_txt, font=self.f_val, fill=TEXT)
        hi_col = HOT if (pk is not None and now >= pk.start) else COOL
        dr.text((380 + 22, 696), hi_txt, font=self.f_val, fill=hi_col)
        if hi_hz:
            hzw = self.f_lbl.getlength(hi_hz)
            dr.text((380 + 300 - hzw, 718), hi_hz, font=self.f_lbl, fill=MUTED)
        dr.text((720 + 22, 696), hold_txt, font=self.f_val, fill=COOL if hold else TEXT)

        k = min(1.0, now / d0.duration) if d0.duration else 0.0
        if k > 0:
            dr.rounded_rectangle([(40, 794), (40 + (PW - 80) * k, 802)], radius=4, fill=HOT if in_peak else heat(k))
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
        from .platform_compat import concat_file_line

        lst = Path(tmp) / "list.txt"
        lst.write_text("".join(concat_file_line(s) for s in segs), encoding="utf-8")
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

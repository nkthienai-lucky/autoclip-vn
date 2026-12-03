"""Panel "ĐO NỐT CAO" cho nửa dưới video (1080x820): đồ thị cao độ neon mượt + phổ cột + thẻ số liệu."""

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
from .analysis.notes import NoteEvent, midi_to_hz, note_name
from .config import FONTS_DIR

PW, PH = 1080, 820
BG = (11, 11, 22)
PANEL = (17, 19, 36)
BAND_ALT = (22, 24, 46)
LINE = (42, 46, 78)
TEXT = (245, 245, 250)
MUTED = (150, 155, 185)
COOL = (61, 214, 255)
PINK = (255, 61, 127)
HOT = (255, 178, 61)

GX0, GX1, GY0, GY1 = 112, 1032, 178, 560
WINDOW_S = 8.0
PLAYHEAD = 0.78  # vị trí hiện tại trên lưới (phía phải có khoảng trôi ngắn)


def _f(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / name), size)


F_XB = lambda s: _f("BeVietnamPro-ExtraBold.ttf", s)  # noqa: E731
F_B = lambda s: _f("BeVietnamPro-Bold.ttf", s)  # noqa: E731


def heat(p: float) -> tuple[int, int, int]:
    """0 -> xanh lạnh, 0.55 -> hồng, 1 -> cam nóng."""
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

    # Lấp các khoảng ngắt vi mô (<= max_gap mẫu) để đường cong không bị đứt vụn khi ngân rung.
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
                     fill_alpha: float = 0.22, bloom_strength: float = 0.70, width: int = 7) -> None:
    """Vẽ dải cao độ anti-aliased với vùng phủ gradient mờ và quầng sáng neon nhanh trên OpenCV."""
    if not runs:
        return
    h_img, w_img = img_rgb.shape[:2]
    pad = 24
    rx0, ry0 = max(0, gx0 - pad), max(0, gy0 - pad)
    rx1, ry1 = min(w_img, gx1 + pad), min(h_img, gy1 + pad)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw <= 4 or rh <= 4:
        return

    roi = img_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
    bot_local = min(rh - 1, gy1 - ry0)

    if fill_alpha > 0:
        row_grad = np.linspace(fill_alpha, 0.02, max(1, rh), dtype=np.float32)[:, None, None]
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
            cv2.line(glow, p0, p1, col, thickness=max(3, (width + 4) // 2), lineType=cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=5.2)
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
            core = mix(col, (255, 255, 255), 0.48)
            cv2.line(roi_u8, p0, p1, core, thickness=max(1, width // 3), lineType=cv2.LINE_AA)

    img_rgb[ry0:ry1, rx0:rx1] = roi_u8


@dataclass
class PanelData:
    times: np.ndarray  # timeline đầu ra
    midi: np.ndarray  # NaN = không có giọng
    events: list[NoteEvent]  # timeline đầu ra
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
        self.f_note = F_XB(96)
        self.f_hz = F_B(26)
        self.f_val = F_XB(62)
        self.f_lbl = F_B(21)
        self.f_tag = F_XB(22)
        self.f_mini = F_XB(20)

    def y_of(self, m: float) -> float:
        span = max(1e-6, self.d.y_hi - self.d.y_lo)
        k = (m - self.d.y_lo) / span
        return GY1 - k * (GY1 - GY0)

    def x_of(self, t: float, now: float) -> float:
        t0 = now - WINDOW_S * PLAYHEAD
        return GX0 + (t - t0) / WINDOW_S * (GX1 - GX0)

    def _static(self) -> Image.Image:
        img = Image.new("RGB", (PW, PH), BG)
        d = ImageDraw.Draw(img)
        for x in range(0, PW, 4):
            d.line([(x, 0), (x, 4)], fill=heat(x / PW), width=4)
        f = F_XB(28)
        label = "ĐO NỐT CAO"
        w = f.getlength(label)
        d.rounded_rectangle([(50, 26), (50 + w + 40, 74)], radius=24, fill=PINK)
        d.text((70, 31), label, font=f, fill=TEXT)
        meta = nfc(f"{self.d.song} · {self.d.artist}")
        mf = F_B(25)
        while mf.getlength(meta) > 540 and len(meta) > 10:
            meta = meta[:-2] + "…"
        d.text((52, 88), meta, font=mf, fill=MUTED)

        # Khung nền đồ thị piano-roll với dải xen kẽ tinh tế.
        d.rounded_rectangle([(GX0 - 16, GY0 - 22), (GX1 + 16, GY1 + 22)], radius=24, fill=PANEL,
                            outline=mix(LINE, TEXT, 0.08), width=1)
        fl = F_XB(21)
        notes_m = [m for m in range(int(np.ceil(self.d.y_lo)), int(np.floor(self.d.y_hi)) + 1)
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
            if m % 12 in (0, 4, 7, 9):
                nm = note_name(m)
                nw = fl.getlength(nm)
                d.rounded_rectangle([(34, y - 14), (42 + nw + 18, y + 14)], radius=9,
                                    fill=(28, 30, 56) if is_c else (21, 23, 42))
                d.text((43, y - 11), nm, font=fl, fill=TEXT if is_c else MUTED)

        if self.d.peak is not None:
            yp = self.y_of(self.d.peak.midi)
            for x in range(GX0, GX1, 22):
                d.line([(x, yp), (min(x + 11, GX1), yp)], fill=mix(HOT, PANEL, 0.42), width=2)
            tag = f"ĐỈNH {self.d.peak.name}"
            tw = F_XB(18).getlength(tag) + 18
            d.rounded_rectangle([(GX1 - tw, max(GY0 - 10, yp - 30)), (GX1, max(GY0 + 18, yp - 4))],
                                radius=8, fill=mix(HOT, BG, 0.72), outline=HOT, width=1)
            d.text((GX1 - tw + 9, max(GY0 - 7, yp - 27)), tag, font=F_XB(18), fill=HOT)

        # Khung 3 thẻ thông số phía dưới.
        titles = ("THẤP NHẤT", "CAO NHẤT", "GIỮ LÂU NHẤT")
        for i, t in enumerate(titles):
            x = 50 + i * 333
            d.rounded_rectangle([(x, 628), (x + 314, 774)], radius=20, fill=PANEL,
                                outline=mix(LINE, TEXT, 0.08), width=1)
            d.text((x + 24, 646), t, font=F_B(21), fill=MUTED)
        d.rounded_rectangle([(50, 796), (PW - 50, 804)], radius=4, fill=(28, 31, 56))
        return img

    def _current(self, now: float) -> float | None:
        a, b = np.searchsorted(self.d.times, [now - 0.10, now + 0.02])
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
            py = int(round(max(GY0 - 10, min(GY1 + 10, self.y_of(m)))))
            col = heat((m - d0.y_lo) / span)
            if not cur or (px, py) != (cur[-1][0], cur[-1][1]):
                cur.append((px, py, col))
            pm = m
        if len(cur) >= 2:
            runs.append(cur)
        return runs

    def _draw_spectrum(self, dr: ImageDraw.ImageDraw, now: float, in_peak: bool) -> None:
        """Dải cột nhịp mượt nằm gọn giữa đồ thị và 3 thẻ số liệu."""
        d0 = self.d
        span = max(1e-6, d0.y_hi - d0.y_lo)
        n_bars = 36
        bx0, bx1 = 96, PW - 96
        step = (bx1 - bx0) / n_bars
        y_base = 612
        for i in range(n_bars):
            t_s = now - 1.8 + (i / (n_bars - 1)) * 1.8
            idx = int(np.clip(np.searchsorted(d0.times, t_s), 0, max(0, len(self.smooth_midi) - 1)))
            mv = float(self.smooth_midi[idx]) if len(self.smooth_midi) else np.nan
            if np.isnan(mv):
                amp = 0.12 + 0.05 * abs(np.sin(now * 4.0 + i * 0.4))
                col = mix(LINE, MUTED, 0.35)
            else:
                amp = np.clip((mv - d0.y_lo) / span, 0.18, 1.0)
                col = HOT if in_peak else heat(amp)
            bh = max(4, int(22 * amp))
            rx = int(bx0 + i * step)
            rw = max(6, int(step * 0.56))
            dr.rounded_rectangle([(rx, y_base - bh), (rx + rw, y_base)], radius=3, fill=col)

    def frame(self, now: float) -> Image.Image:
        d0 = self.d
        pk = d0.peak
        in_peak = pk is not None and pk.start <= now <= pk.end
        arr = np.asarray(self.bg).copy()

        # Chùm sáng vàng nhẹ vùng nốt cao nhất nếu đã xuất hiện trên trục thời gian.
        if pk is not None and now >= pk.start:
            px0 = max(GX0, int(round(self.x_of(pk.start, now))))
            px1 = min(GX1, int(round(self.x_of(min(now, pk.end), now))))
            if px1 > px0 + 2:
                beam = arr[GY0:GY1, px0:px1].astype(np.float32)
                hot_vec = np.array(HOT, dtype=np.float32)
                ab = 0.22 if in_peak else 0.10
                arr[GY0:GY1, px0:px1] = np.clip(beam * (1.0 - ab) + hot_vec * ab, 0, 255).astype(np.uint8)

        draw_neon_curves(arr, self._collect_runs(now), GX0, GY0, GX1, GY1,
                         fill_alpha=0.22, bloom_strength=0.70, width=7)
        img = Image.fromarray(arr, "RGB")
        dr = ImageDraw.Draw(img, "RGBA")

        if pk is not None and now >= pk.start:
            x = self.x_of(pk.start, now)
            y = self.y_of(pk.midi)
            if x <= GX1:
                x2 = min(GX1, self.x_of(min(now, pk.end), now))
                if x2 > max(GX0, x):
                    dr.line([(max(GX0, x), y), (x2, y)], fill=(*HOT, 240), width=4)
                if x >= GX0 - 40:
                    tag = f"NỐT CAO NHẤT · {pk.name}"
                    tw = self.f_tag.getlength(tag)
                    tx = min(max(GX0, x - 10), GX1 - tw - 24)
                    ty = max(GY0 + 4, y - 54)
                    dr.rounded_rectangle([(tx, ty), (tx + tw + 24, ty + 38)], radius=12, fill=(*HOT, 240))
                    dr.text((tx + 12, ty + 4), tag, font=self.f_tag, fill=BG)

        # Vạch playhead + con trỏ phát sáng + nốt & tần số trực tiếp.
        xh = GX0 + PLAYHEAD * (GX1 - GX0)
        dr.line([(xh, GY0 - 10), (xh, GY1 + 10)], fill=(255, 255, 255, 72), width=2)
        cur = self._current(now)
        if cur is not None:
            y = self.y_of(cur)
            col = HOT if in_peak else heat((cur - d0.y_lo) / max(1e-6, d0.y_hi - d0.y_lo))
            for r, a in ((28, 48), (18, 110), (11, 215), (6, 255)):
                fc = (255, 255, 255, 255) if r == 6 else (*col, a)
                dr.ellipse([(xh - r, y - r), (xh + r, y + r)], fill=fc)
            name = note_name(cur)
            nw = self.f_note.getlength(name)
            dr.text((PW - 50 - nw, 4), name, font=self.f_note, fill=col)
            hz = f"{midi_to_hz(round(cur)):.0f} Hz"
            dr.text((PW - 50 - nw - 18 - self.f_hz.getlength(hz), 52), hz, font=self.f_hz, fill=MUTED)
            # Huy hiệu nốt nhỏ bay cạnh con trỏ.
            bw = self.f_mini.getlength(name) + 20
            bx = min(GX1 - bw - 4, xh + 16)
            by = max(GY0 + 4, min(GY1 - 36, y - 16))
            dr.rounded_rectangle([(bx, by), (bx + bw, by + 32)], radius=10,
                                 fill=(12, 14, 28, 224), outline=(*col, 230), width=2)
            dr.text((bx + 10, by + 3), name, font=self.f_mini, fill=TEXT)
        else:
            dr.text((PW - 150, 4), "–", font=self.f_note, fill=MUTED)

        if in_peak and pk is not None:
            held = max(0.0, now - pk.start)
            pct = min(1.0, held / max(0.2, pk.hold))
            dr.rounded_rectangle([(GX0 - 16, GY0 - 22), (GX1 + 16, GY1 + 22)], radius=24,
                                 outline=(*HOT, 225), width=4)
            msg = f"GIỮ NỐT ĐỈNH {pk.name} · {held:.1f}s"
            mw = self.f_tag.getlength(msg) + 34
            dr.rounded_rectangle([(GX0, GY0 - 52), (GX0 + mw, GY0 - 18)], radius=14, fill=HOT)
            dr.text((GX0 + 17, GY0 - 47), msg, font=self.f_tag, fill=BG)
            dr.rounded_rectangle([(GX0, GY0 - 16), (GX0 + mw * pct, GY0 - 11)], radius=3, fill=HOT)

        self._draw_spectrum(dr, now, in_peak)

        # Thẻ số liệu cập nhật theo các nốt đã hát qua tới `now`.
        done = [e for e in d0.events if e.end <= now]
        low = min((e.midi for e in done), default=None)
        high = max(done, key=lambda e: e.midi, default=None)
        hold = max((e.hold for e in done), default=0.0)
        vals = [(note_name(low) if low is not None else "–", TEXT),
                (note_name(high.midi) if high else "–", HOT if (pk is not None and now >= pk.start) else TEXT),
                (f"{hold:.1f}s" if hold else "–", COOL if hold else TEXT)]
        for i, (v, col) in enumerate(vals):
            dr.text((50 + i * 333 + 24, 676), v, font=self.f_val, fill=col)

        k = min(1.0, now / d0.duration) if d0.duration else 0.0
        if k > 0:
            dr.rounded_rectangle([(50, 796), (50 + (PW - 100) * k, 804)], radius=4, fill=HOT if in_peak else heat(k))
        return img.convert("RGB")


PARALLEL_MIN_FRAMES = 60
PARALLEL_MIN_CORES = 4
MAX_WORKERS = 8
SEG_FFMPEG_THREADS = 2


def panel_workers(n_frames: int) -> int:
    """Số tiến trình vẽ khung; 1 = tuần tự. Tôn trọng AUTOCLIP_CPU_THREADS / lease bước."""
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
    """Các khung lo..hi-1 dạng RGB thô; dựng PitchPanel (nền + font) một lần."""
    panel = PitchPanel(d)
    fail_at = int(os.environ.get("AUTOCLIP_PANEL_TEST_FAIL_AT", "-1"))
    for i in range(lo, hi):
        if i == fail_at:
            raise RuntimeError("panel test failure")
        yield panel.frame(i / fps).tobytes()


def _encode(frames, cmd: list[str]) -> None:
    """Đẩy khung vào một tiến trình ffmpeg; lỗi thì giết ffmpeg và ném lại, không để mồ côi."""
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
    """Pool.terminate gửi SIGTERM: đổi thành SystemExit để khối finally của _encode kịp giết ffmpeg con."""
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

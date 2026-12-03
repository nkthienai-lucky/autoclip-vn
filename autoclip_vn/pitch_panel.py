"""Panel "ĐO NỐT CAO" cho nửa dưới video (1080x820), vẽ từng khung bằng Pillow -> ffmpeg.

Nội dung:
- Header: nhãn ĐO NỐT CAO, tên bài · nghệ sĩ, nốt hiện tại cỡ lớn + Hz.
- Đồ thị cao độ chạy theo thời gian (8s gần nhất), lưới theo nốt, màu theo độ cao.
- Thẻ số liệu cập nhật trực tiếp: nốt thấp nhất / cao nhất / giữ lâu nhất.
- Khoảnh khắc nốt cao nhất: viền nóng lên, đánh dấu trên đồ thị.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis.lyrics import nfc
from .analysis.notes import NoteEvent, midi_to_hz, note_name
from .config import FONTS_DIR

PW, PH = 1080, 820
BG = (11, 11, 22)
PANEL = (20, 20, 36)
LINE = (44, 44, 70)
TEXT = (245, 245, 250)
MUTED = (150, 155, 185)
COOL = (61, 214, 255)
PINK = (255, 61, 127)
HOT = (255, 178, 61)

GX0, GX1, GY0, GY1 = 112, 1032, 178, 560
WINDOW_S = 8.0
PLAYHEAD = 0.78  # vị trí "bây giờ" trên trục ngang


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
    return tuple(int(c[i] * (1 - k) + d[i] * k) for i in range(3))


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
        self.bg = self._static()
        self.f_note = F_XB(96)
        self.f_hz = F_B(26)
        self.f_val = F_XB(62)
        self.f_lbl = F_B(21)
        self.f_tag = F_XB(22)

    # --- toạ độ ---
    def y_of(self, m: float) -> float:
        k = (m - self.d.y_lo) / (self.d.y_hi - self.d.y_lo)
        return GY1 - k * (GY1 - GY0)

    def x_of(self, t: float, now: float) -> float:
        t0 = now - WINDOW_S * PLAYHEAD
        return GX0 + (t - t0) / WINDOW_S * (GX1 - GX0)

    def _static(self) -> Image.Image:
        img = Image.new("RGB", (PW, PH), BG)
        d = ImageDraw.Draw(img)
        # Viền gradient trên cùng.
        for x in range(PW):
            d.line([(x, 0), (x, 5)], fill=heat(x / PW))
        # Nhãn ĐO NỐT CAO.
        f = F_XB(30)
        label = "ĐO NỐT CAO"
        w = f.getlength(label)
        d.rounded_rectangle([(50, 34), (50 + w + 44, 90)], radius=28, fill=PINK)
        d.text((72, 40), label, font=f, fill=TEXT)
        song = nfc(f"{self.d.song} · {self.d.artist}" if self.d.artist else self.d.song)
        fs = F_B(26)
        if fs.getlength(song) > 640:
            while fs.getlength(song + "…") > 640 and len(song) > 10:
                song = song[:-1]
            song = song.rstrip(" ·") + "…"
        d.text((52, 110), song, font=fs, fill=MUTED)
        # Khung đồ thị + lưới theo nốt.
        d.rounded_rectangle([(GX0 - 16, GY0 - 18), (GX1 + 16, GY1 + 18)], radius=22, fill=PANEL)
        fl = F_XB(24)
        for m in range(int(np.ceil(self.d.y_lo)), int(np.floor(self.d.y_hi)) + 1):
            y = self.y_of(m)
            is_c = m % 12 == 0
            d.line([(GX0, y), (GX1, y)], fill=LINE if is_c else mix(PANEL, LINE, 0.35), width=2 if is_c else 1)
            if is_c or m == int(np.floor(self.d.y_hi)) - 1:
                d.text((30, y - 16), note_name(m), font=fl, fill=MUTED)
        # Thẻ số liệu.
        for i, lbl in enumerate(("THẤP NHẤT", "CAO NHẤT", "GIỮ LÂU NHẤT")):
            x = 50 + i * 333
            d.rounded_rectangle([(x, 612), (x + 313, 780)], radius=22, fill=PANEL, outline=LINE, width=2)
            d.text((x + 24, 630), lbl, font=F_B(21), fill=MUTED)
        return img

    def _current(self, now: float) -> float | None:
        i = int(np.searchsorted(self.d.times, now))
        lo = max(0, i - 3)
        w = self.d.midi[lo: i + 1]
        w = w[~np.isnan(w)]
        return float(np.median(w)) if len(w) else None

    def frame(self, now: float) -> Image.Image:
        d0 = self.d
        img = self.bg.copy()
        dr = ImageDraw.Draw(img)
        span = d0.y_hi - d0.y_lo
        pk = d0.peak
        in_peak = pk is not None and pk.start - 0.05 <= now <= pk.end + 1.6

        if in_peak:
            for k, wdt in ((0.5, 10), (0.0, 4)):
                dr.rounded_rectangle([(GX0 - 16, GY0 - 18), (GX1 + 16, GY1 + 18)], radius=22,
                                     outline=mix(HOT, BG, k), width=wdt)

        # Bóng mờ phần sắp hát (bên phải vạch hiện tại).
        t_end = now + WINDOW_S * (1 - PLAYHEAD)
        fa, fb = np.searchsorted(d0.times, [now, t_end])
        prev, pm_ = None, None
        for t, m in zip(d0.times[fa:fb:4], d0.midi[fa:fb:4]):
            if np.isnan(m) or (pm_ is not None and abs(m - pm_) > 3):
                prev, pm_ = (None, None) if np.isnan(m) else ((self.x_of(t, now), self.y_of(m)), m)
                continue
            p = (self.x_of(t, now), self.y_of(m))
            pm_ = m
            if prev is not None:
                dr.line([prev, p], fill=mix(PANEL, MUTED, 0.28), width=4)
            prev = p

        # Đường cao độ (quá khứ -> bây giờ).
        t0 = now - WINDOW_S * PLAYHEAD
        a, b = np.searchsorted(d0.times, [t0, now])
        ts, ms = d0.times[a:b:3], d0.midi[a:b:3]
        prev, pm_ = None, None
        for t, m in zip(ts, ms):
            if np.isnan(m) or (pm_ is not None and abs(m - pm_) > 3):
                prev, pm_ = (None, None) if np.isnan(m) else ((self.x_of(t, now), self.y_of(m)), m)
                continue
            p = (self.x_of(t, now), self.y_of(m))
            pm_ = m
            if prev is not None:
                c = heat((m - d0.y_lo) / span)
                dr.line([prev, p], fill=mix(c, PANEL, 0.6), width=12)
                dr.line([prev, p], fill=c, width=5)
            prev = p

        # Đánh dấu nốt cao nhất khi đã qua.
        if pk is not None and now >= pk.start:
            x = self.x_of(pk.start, now)
            y = self.y_of(pk.midi)
            if GX0 - 40 <= x <= GX1:
                dr.line([(max(GX0, x), y), (min(GX1, self.x_of(min(now, pk.end), now)), y)], fill=HOT, width=3)
                tag = f"NỐT CAO NHẤT · {pk.name}"
                tw = self.f_tag.getlength(tag)
                tx = min(max(GX0, x - 10), GX1 - tw - 24)
                ty = max(GY0 - 6, y - 58)
                dr.rounded_rectangle([(tx, ty), (tx + tw + 24, ty + 38)], radius=12, fill=HOT)
                dr.text((tx + 12, ty + 4), tag, font=self.f_tag, fill=BG)

        # Đầu đọc hiện tại.
        cur = self._current(now)
        xh = GX0 + PLAYHEAD * (GX1 - GX0)
        dr.line([(xh, GY0 - 6), (xh, GY1 + 6)], fill=mix(TEXT, PANEL, 0.75), width=2)
        if cur is not None:
            c = heat((cur - d0.y_lo) / span)
            y = self.y_of(cur)
            for r, k in ((22, 0.75), (14, 0.45), (8, 0.0)):
                dr.ellipse([(xh - r, y - r), (xh + r, y + r)], fill=mix(c, PANEL, k))
            name = note_name(cur)
            nw = self.f_note.getlength(name)
            dr.text((PW - 50 - nw, 12), name, font=self.f_note, fill=c)
            hz = f"{midi_to_hz(round(cur)):.0f} Hz"
            dr.text((PW - 50 - self.f_hz.getlength(hz), 120), hz, font=self.f_hz, fill=MUTED)

        # Số liệu trực tiếp.
        done = [e for e in d0.events if e.end <= now]
        low = min((e.midi for e in done), default=None)
        high_e = max(done, key=lambda e: e.midi, default=None)
        hold = max((e.hold for e in done), default=0.0)
        vals = [
            (note_name(low) if low is not None else "–", TEXT),
            (note_name(high_e.midi) if high_e else "–",
             HOT if (pk is not None and now >= pk.start) else TEXT),
            (f"{hold:.1f}s" if hold else "–", TEXT),
        ]
        for i, (v, col) in enumerate(vals):
            dr.text((50 + i * 333 + 24, 676), v, font=self.f_val, fill=col)

        # Thanh tiến độ.
        k = min(1.0, now / d0.duration) if d0.duration else 0
        dr.rounded_rectangle([(50, 800), (PW - 50, 806)], radius=3, fill=PANEL)
        if k > 0:
            dr.rounded_rectangle([(50, 800), (50 + (PW - 100) * k, 806)], radius=3, fill=heat(k))
        return img


PARALLEL_MIN_FRAMES = 60
PARALLEL_MIN_CORES = 4
MAX_WORKERS = 8
SEG_FFMPEG_THREADS = 2  # mỗi đoạn mã hoá bằng ffmpeg riêng; 8 x 2 luồng ~ bão hoà bộ mã hoá


def panel_workers(n_frames: int) -> int:
    """Số tiến trình vẽ khung; 1 = tuần tự. Tôn trọng AUTOCLIP_CPU_THREADS / lease bước."""
    from .threads import effective

    cores = os.cpu_count() or 1
    if cores < PARALLEL_MIN_CORES or n_frames < PARALLEL_MIN_FRAMES:
        return 1
    cap = effective()
    return max(1, min(MAX_WORKERS, cores, cap if cap > 0 else cores))


def _encoder_cmd(fps: int, out: Path | str, nthreads: int) -> list[str]:
    extra = os.environ.get("AUTOCLIP_PANEL_TEST_FFMPEG_EXTRA", "").split()  # chỉ dùng trong test (ép ffmpeg lỗi)
    return ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{PW}x{PH}",
            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", *extra,
            *(["-threads", str(nthreads)] if nthreads > 0 else []), str(out)]


def draw_frames(d: PanelData, lo: int, hi: int, fps: int):
    """Các khung lo..hi-1 dạng RGB thô; dựng PitchPanel (nền + font) một lần."""
    panel = PitchPanel(d)
    fail_at = int(os.environ.get("AUTOCLIP_PANEL_TEST_FAIL_AT", "-1"))  # chỉ dùng trong test (lỗi muộn ở một đoạn)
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
    except BrokenPipeError as e:  # ffmpeg thoát sớm (đường ra hỏng, tham số sai)
        raise RuntimeError("ffmpeg lỗi khi render panel") from e
    finally:
        if not ok:
            proc.kill()  # mọi đường lỗi (kể cả SystemExit do SIGTERM): giết và thu dọn ffmpeg của chính mình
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
    """Chia khung thành `workers` đoạn liền kề; mỗi tiến trình vẽ + mã hoá đoạn của mình (không chuyển khung
    thô qua tiến trình chính), rồi nối bằng concat copy. Khung vẽ giống hệt bản tuần tự; chỉ ranh giới GOP khác."""
    if not out.parent.is_dir():
        raise RuntimeError(f"ffmpeg lỗi khi render panel: không có thư mục {out.parent}")
    per = max(1, nthreads // workers) if nthreads > 0 else SEG_FFMPEG_THREADS
    bounds = [n * i // workers for i in range(workers + 1)]
    with tempfile.TemporaryDirectory(prefix="panel_", dir=out.parent) as tmp:
        jobs = [(d, bounds[i], bounds[i + 1], fps, str(Path(tmp) / f"seg{i}.mp4"), per) for i in range(workers)]
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:  # spawn: engine chạy nhiều luồng, fork có thể kẹt khoá; __exit__ terminate -> không còn tiến trình con
            segs = pool.map(_encode_segment, jobs, chunksize=1)
            pool.close()  # thành công: cho worker thoát êm (terminate của __exit__ làm worker rảnh in "SystemExit: 143")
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

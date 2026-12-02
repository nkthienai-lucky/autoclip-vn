"""Nền động đập theo nhịp (1080x1920) cho lyric video: gradient hai màu + quầng sáng phồng lên mỗi beat.

Khung vẽ bằng numpy ở độ phân giải thấp (270x480), ffmpeg phóng lên 1080x1920 (nền mềm nên không mất chi tiết).
Ít beat (< MIN_BEATS trong đoạn) thì dùng nhịp đều STEADY_BPM thay vì để nền đứng yên.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

OUT_W, OUT_H = 1080, 1920
LOW_W, LOW_H = OUT_W // 4, OUT_H // 4
MIN_BEATS = 4
STEADY_BPM = 120.0

PRESETS: dict[str, tuple[str, str]] = {
    "tim": ("#1b0a3c", "#e8478b"),
    "xanh": ("#041d3a", "#19c3d6"),
    "cam": ("#2a0d0a", "#ff8a3d"),
    "luc": ("#06231b", "#4be3a0"),
}


def pick_palette(name: str, seed: str = "") -> tuple[str, str]:
    """`auto` chọn bảng màu ổn định theo `seed` (vd tên bài); tên lạ cũng rơi về auto."""
    if name in PRESETS:
        return PRESETS[name]
    keys = sorted(PRESETS)
    return PRESETS[keys[sum(ord(c) for c in seed) % len(keys)]]


def _rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def plan_beats(beats, duration: float) -> tuple[np.ndarray, bool]:
    """(beat dùng để vẽ, có phải nhịp đều thay thế không). Beat ngoài [0, duration) / không hữu hạn bị bỏ."""
    try:
        b = np.asarray(beats if beats is not None else [], dtype=float).ravel()
    except (TypeError, ValueError):
        b = np.zeros(0)
    b = np.sort(b[np.isfinite(b) & (b >= 0) & (b < duration)])
    if len(b) >= MIN_BEATS:
        return b, False
    return np.arange(0.0, max(duration, 0.0), 60.0 / STEADY_BPM), True


def pulse_envelope(beats: np.ndarray, n: int, fps: int, decay: float = 0.16) -> np.ndarray:
    """Cường độ xung 0..1 cho từng khung: 1 đúng lúc beat rồi tắt dần theo hàm mũ."""
    t = np.arange(n) / fps
    idx = np.searchsorted(beats, t + 1e-9, side="right") - 1
    dt = np.where(idx >= 0, t - beats[np.clip(idx, 0, None)], 1e9)
    return np.exp(-dt / decay)


def _frames_ref(env: np.ndarray, palette: tuple[str, str], fps: int):
    """Bản tham chiếu (chậm, mỗi khung dựng đủ mảng 2D) — giữ để test tương đương với `_frames`."""
    c1, c2 = _rgb(palette[0]), _rgb(palette[1])
    yy, xx = np.mgrid[0:LOW_H, 0:LOW_W].astype(np.float32)
    yy, xx = yy / (LOW_H - 1), xx / (LOW_W - 1)
    r = np.sqrt(((xx - 0.5) * (LOW_W / LOW_H)) ** 2 + (yy - 0.42) ** 2)
    vig = 1.0 - 0.45 * np.clip(np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 1.6, 0, 1) ** 2
    hi = np.clip(c2 * 0.7 + 0.3, 0, 1)
    for i, e in enumerate(env):
        t = i / fps
        g = np.clip(yy + 0.12 * np.sin(2 * np.pi * t / 9.0 + xx * 2.0), 0, 1)[..., None]
        base = c1 * (1 - g) + c2 * g * (0.55 + 0.25 * e)
        glow = np.exp(-(r / (0.22 + 0.12 * e)) ** 2)[..., None] * (0.25 + 0.55 * e) * hi
        img = np.clip((base + glow) * vig[..., None], 0, 1)
        yield (img * 255).astype(np.uint8).tobytes()


class _Painter:
    """Dựng khung nhanh. Ảnh = vig * (c1 + g*(c2*k - c1) + glow*hi) tách theo kênh: g, glow là mảng 2D (sóng gradient chỉ
    phụ thuộc x nên là vector 1 chiều), kênh chỉ là hệ số -> mảng (3,H,W) liền khối, xuất thẳng dạng planar gbrp."""

    PIX_FMT = "gbrp"  # thứ tự mặt phẳng G, B, R

    def __init__(self, palette: tuple[str, str], fps: int) -> None:
        c1, c2 = _rgb(palette[0]), _rgb(palette[1])
        self.fps = fps
        yy, xx = np.mgrid[0:LOW_H, 0:LOW_W].astype(np.float32)
        yy, xx = yy / (LOW_H - 1), xx / (LOW_W - 1)
        self.y = yy[:, :1].astype(np.float32)  # (H,1)
        self.x2 = (xx[:1, :] * 2.0).astype(np.float32)  # (1,W)
        self.r2 = (((xx - 0.5) * (LOW_W / LOW_H)) ** 2 + (yy - 0.42) ** 2).astype(np.float32)
        self.vig = (1.0 - 0.45 * np.clip(np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 1.6, 0, 1) ** 2).astype(np.float32)
        order = [1, 2, 0]  # G, B, R
        self.c1 = c1[order].astype(np.float32)[:, None, None]
        self.c2 = c2[order].astype(np.float32)[:, None, None]
        self.hi = np.clip(c2 * 0.7 + 0.3, 0, 1)[order].astype(np.float32)[:, None, None]
        self.c1v = self.c1 * self.vig  # (3,H,W)

    def frame(self, i: float, e: float) -> bytes:
        a = 2 * np.pi * (i / self.fps) / 9.0
        wave = (0.12 * np.sin(a + self.x2)).astype(np.float32)  # (1,W)
        gv = np.clip(self.y + wave, 0, 1) * self.vig  # (H,W): g * vig
        ev = np.exp(self.r2 * (-1.0 / (0.22 + 0.12 * e) ** 2)) * self.vig * np.float32(0.25 + 0.55 * e)
        d = self.c2 * np.float32(0.55 + 0.25 * e) - self.c1  # (3,1,1)
        img = d * gv
        img += self.c1v
        img += self.hi * ev
        np.clip(img, 0, 1, out=img)
        img *= 255
        return img.astype(np.uint8).tobytes()


def _frames(env: np.ndarray, palette: tuple[str, str], fps: int):
    p = _Painter(palette, fps)
    for i, e in enumerate(env):
        yield p.frame(i, float(e))


def _cmd(n: int, fps: int, out: Path, threads: int, lowres: bool = False) -> list[str]:
    src = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", _Painter.PIX_FMT, "-s", f"{LOW_W}x{LOW_H}",
           "-r", str(fps), "-i", "-"]
    th = ["-threads", str(threads)] if threads > 0 else []
    if lowres:  # giữ nguyên 270x480 (4:4:4, gần không mất): bước render phóng lên 1080x1920 cùng lúc với phụ đề
        return [*src, "-vf", "format=yuv444p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "10",
                "-pix_fmt", "yuv444p", "-r", str(fps), "-frames:v", str(n), *th, "-f", "mp4", str(out)]
    return [*src, "-vf", f"scale={OUT_W}:{OUT_H}:flags=bicubic,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps),
            "-frames:v", str(n), *th, "-f", "mp4", str(out)]


def render_background(beats, duration: float, palette: tuple[str, str], out: Path, fps: int = 30,
                      lowres: bool = False) -> Path:
    """Nền mp4 dài đúng `duration` giây (không âm thanh), đập theo `beats` (thời gian từ 0): 1080x1920, hoặc với
    `lowres` 270x480 yuv444p để bước render phóng lên một lần (tránh mã hoá 1080p hai lần)."""
    from .threads import effective

    if not duration or not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration phải > 0")
    out = Path(out)
    n = max(1, int(round(duration * fps)))
    b, _steady = plan_beats(beats, duration)
    env = pulse_envelope(b, n, fps)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(_cmd(n, fps, tmp, effective(), lowres), stdin=subprocess.PIPE)
    assert proc.stdin is not None
    ok = False
    try:
        for blob in _frames(env, palette, fps):
            proc.stdin.write(blob)
        proc.stdin.close()
        ok = True
    except BrokenPipeError as e:
        raise RuntimeError("ffmpeg lỗi khi render nền động") from e
    finally:
        if not ok:
            proc.kill()
        rc = proc.wait()
        if not ok or rc != 0:
            tmp.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError("ffmpeg lỗi khi render nền động")
    os.replace(tmp, out)
    return out

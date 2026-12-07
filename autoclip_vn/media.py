"""Các hàm bọc ffmpeg/ffprobe."""

from __future__ import annotations

import functools
import json
import subprocess
from pathlib import Path


class FFmpegError(RuntimeError):
    pass


def run(cmd: list[str], *, capture: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=capture, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = (proc.stderr or "")[-3000:]
        raise FFmpegError(f"Lệnh thất bại ({proc.returncode}): {' '.join(cmd[:6])} ...\n{tail}")
    return proc


def probe(path: Path) -> dict:
    out = run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    ).stdout
    return json.loads(out)


def video_info(path: Path) -> dict:
    data = probe(path)
    streams = data.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    if v is None:
        if has_audio:
            raise ValueError(f"File chỉ có âm thanh, không có luồng video: {path.name}")
        raise ValueError(f"File không có luồng video hợp lệ: {path.name}")
    rate = v.get("avg_frame_rate") or "30/1"
    if "/" in rate:
        num, den = rate.split("/", 1)
        fps = float(num) / float(den) if float(den) else 30.0
    else:
        fps = float(rate) if rate else 30.0
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": fps,
        "duration": float(data["format"]["duration"]),
        "has_audio": has_audio,
    }


def extract_wav(src: Path, dst: Path, sr: int = 22050, start: float | None = None,
                duration: float | None = None) -> Path:
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    from .cachefs import atomic_replace

    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", str(sr)]
    atomic_replace(dst, lambda tmp: run(cmd + [str(tmp)]))
    return dst


def detect_content_box(path: Path, duration: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Tìm vùng hình thật (bỏ viền đen letterbox/pillarbox) bằng cropdetect ở vài thời điểm."""
    import re
    from collections import Counter

    boxes: list[tuple[int, int, int, int]] = []
    for frac in (0.15, 0.3, 0.45, 0.6, 0.75):
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-ss", f"{duration * frac:.2f}", "-i", str(path), "-t", "2",
             "-vf", "cropdetect=limit=24:round=2:reset=0", "-an", "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        found = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", proc.stderr)
        if found:
            boxes.append(tuple(int(v) for v in found[-1]))  # type: ignore[arg-type]
    if not boxes:
        return (0, 0, width, height)
    w, h, x, y = Counter(boxes).most_common(1)[0][0]
    # Chỉ nhận khi viền đáng kể (>3%), tránh cắt nhầm cảnh tối.
    if w * h >= 0.97 * width * height or w < 0.3 * width or h < 0.3 * height:
        return (0, 0, width, height)
    return (x, y, w, h)


@functools.cache
def has_encoder(name: str) -> bool:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    ).stdout
    if f" {name} " not in out:
        return False
    # Encoder có trong build chưa chắc chạy được (thiếu driver); thử encode 1 frame.
    test = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
         "-frames:v", "1", "-c:v", name, "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return test.returncode == 0


@functools.cache
def has_filter(name: str) -> bool:
    """Kiểm tra ffmpeg có filter `name` không (cache cả phiên chạy)."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    ).stdout
    return any(len(parts := line.split()) >= 2 and parts[1] == name for line in out.splitlines())

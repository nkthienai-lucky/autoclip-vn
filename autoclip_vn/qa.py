"""Kiểm tra chất lượng tự động bằng các filter của ffmpeg."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .media import video_info


LUFS_TOL = 1.0
TRUE_PEAK_MAX = -1.0


def parse_qa_log(log: str) -> dict:
    black = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", log)]
    silences = re.findall(r"silence_start: ([\d.]+)", log)
    m_i = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
    m_peak = re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", log)
    return {
        "black_segments": black,
        "silence_starts": [float(s) for s in silences],
        "integrated_lufs": float(m_i[-1]) if m_i else None,
        "true_peak_dbfs": float(m_peak[-1]) if m_peak and m_peak[-1] != "-inf" else None,
    }


def check(video: Path, expected_duration: float, target_lufs: float = -14.0,
          lufs_tol: float = LUFS_TOL, size: tuple[int, int] = (1080, 1920)) -> dict:
    info = video_info(video)
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(video),
         "-vf", "blackdetect=d=0.5:pix_th=0.10", "-af", "silencedetect=n=-45dB:d=1.5,ebur128=peak=true",
         "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    res = parse_qa_log(proc.stderr)
    res.update({"width": info["width"], "height": info["height"], "duration": round(info["duration"], 3),
                "has_audio": info["has_audio"]})
    issues = []
    if (info["width"], info["height"]) != tuple(size):
        issues.append(f"Kích thước {info['width']}x{info['height']} khác {size[0]}x{size[1]}")
    if abs(info["duration"] - expected_duration) > 0.3:
        issues.append(f"Thời lượng {info['duration']:.2f}s lệch so với {expected_duration:.2f}s")
    if not info["has_audio"]:
        issues.append("Không có audio")
    if res["black_segments"]:
        issues.append(f"Có {len(res['black_segments'])} đoạn đen")
    if res["silence_starts"]:
        issues.append(f"Có {len(res['silence_starts'])} đoạn im lặng > 1.5s")
    if res["integrated_lufs"] is not None and abs(res["integrated_lufs"] - target_lufs) > lufs_tol:
        issues.append(f"Độ to {res['integrated_lufs']} LUFS lệch mục tiêu {target_lufs}")
    if res["true_peak_dbfs"] is not None and res["true_peak_dbfs"] > TRUE_PEAK_MAX:
        issues.append(f"Đỉnh {res['true_peak_dbfs']} dBFS có nguy cơ vỡ tiếng")
    res["issues"] = issues
    res["ok"] = not issues
    return res

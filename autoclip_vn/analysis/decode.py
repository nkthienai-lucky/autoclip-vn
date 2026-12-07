"""Quét cửa sổ 1 lượt giải mã: histogram HSV + AdaptiveShotDetector (OpenCV) + mặt YuNet
trên cùng các khung đã giải mã (kết quả cắt cảnh khớp detect_shots)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .faces import Face, faces_in_frame, make_detector
from .shots import AdaptiveShotDetector, _safe_fps, cuts_from_hists, frame_hist, shots_from_cuts


def _warn(msg: str) -> None:
    from rich.console import Console

    Console(stderr=True).print(f"[yellow]{msg}[/]")


@dataclass
class ScanResult:
    shots: list[tuple[float, float]]
    samples: list[tuple[float, list[Face]]] = field(default_factory=list)  # (thời gian THỰC của khung, mặt)
    size: tuple[float, float] = (0.0, 0.0)  # (rộng, cao) nguồn


def scan_window(video: Path, start: float, end: float, box: tuple[int, int, int, int] | None = None,
                sample_step: float = 0.5, hist_fps: float = 6.0) -> ScanResult:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return ScanResult(shots=[(start, end)])

    det_info: tuple | None = None
    w = 0.0
    h = 0.0
    times: list[float] = []
    hists: list = []
    sd = AdaptiveShotDetector()
    sd_cuts: list[float] = []
    sd_ok = True
    samples: list[tuple[float, list[Face]]] = []

    try:
        w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
        h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
        if w > 0 and h > 0:
            det_info = make_detector(w, h)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        src_fps = _safe_fps(cap)
        hstep = max(1, int(round(src_fps / hist_fps)))
        targets = []
        t = start + 0.05
        while t < end - 0.05 + 1e-9:
            targets.append(t)
            t += sample_step
        if not targets:
            targets = [start + 0.05]
        ti = 0
        idx = 0
        while True:
            if not cap.grab():
                break
            ft = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if ft > end:
                break
            want_hist = idx % hstep == 0
            want_face = ti < len(targets) and ft >= targets[ti] - 1e-6
            ok, frame = cap.retrieve()
            if ok:
                if w <= 0 or h <= 0:
                    fh, fw = frame.shape[:2]
                    w, h = float(fw), float(fh)
                if det_info is None and w > 0 and h > 0:
                    det_info = make_detector(w, h)
                small = frame
                if w > 0 and h > 0:
                    factor = max(1, int(w // 256))
                    tw, th = max(1, int(w) // factor), max(1, int(h) // factor)
                    small = (
                        cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
                        if factor > 1
                        else frame
                    )
                if sd_ok and w > 0 and h > 0:
                    try:
                        sd_cuts += sd.process_frame(ft, small)
                    except Exception as e:
                        sd_ok = False
                        _warn(f"Dò chuyển cảnh trong lượt quét lỗi, bỏ nguồn cắt cảnh này: {e!r}")
                if want_hist:
                    hists.append(frame_hist(small))
                    times.append(ft)
            if want_face:
                if ok and det_info is not None:
                    det, scale, size = det_info
                    samples.append((ft, faces_in_frame(det, frame, scale, size, w, box, h)))
                while ti < len(targets) and targets[ti] <= ft + 1e-6:  # fps nguồn thấp hơn 1/step: đi theo thời gian
                    ti += 1
            idx += 1
    finally:
        cap.release()
    if sd_ok:
        try:
            sd_cuts += sd.finalize()
        except Exception as e:
            _warn(f"Dò chuyển cảnh finalize lỗi: {e!r}")
    cuts = [c for c in cuts_from_hists(times, hists, hist_fps) if start < c < end]
    cuts = sorted(cuts + [c for c in sd_cuts if start < c < end])
    return ScanResult(shots=shots_from_cuts(cuts, start, end), samples=samples, size=(w, h))

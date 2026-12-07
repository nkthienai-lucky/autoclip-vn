"""Cắt cảnh trong cửa sổ đã chọn bằng OpenCV (AdaptiveShotDetector + histogram HSV)."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path


def _safe_fps(cap) -> float:
    import cv2

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    return fps if (math.isfinite(fps) and fps > 0.0) else 30.0


class AdaptiveShotDetector:
    """Dò chuyển cảnh thích ứng theo trượt trung bình delta HSV (không phụ thuộc PySceneDetect)."""

    def __init__(
        self,
        *,
        adaptive_threshold: float = 3.0,
        min_scene_len: int = 15,
        window_width: int = 2,
        min_content_val: float = 15.0,
    ) -> None:
        self.adaptive_threshold = float(adaptive_threshold)
        self.min_scene_len = int(min_scene_len)
        self.window_width = max(1, int(window_width))
        self.min_content_val = float(min_content_val)
        self._prev_hsv = None
        self._buf: deque[tuple[int, float, float]] = deque()
        self._frame_idx = 0
        self._last_cut_idx = -self.min_scene_len

    def process_frame(self, time_s: float, frame) -> list[float]:
        import cv2
        import numpy as np

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.int16)
        if self._prev_hsv is not None and hsv.shape == self._prev_hsv.shape:
            score = float(np.mean(np.abs(hsv - self._prev_hsv)))
        else:
            score = 0.0
        self._prev_hsv = hsv

        self._buf.append((self._frame_idx, float(time_s), score))
        self._frame_idx += 1

        need = 2 * self.window_width + 1
        if len(self._buf) < need:
            return []

        w = self.window_width
        center = self._buf[w]
        neigh = [item[2] for idx, item in enumerate(self._buf) if idx != w]
        avg = sum(neigh) / len(neigh) if neigh else 0.0
        self._buf.popleft()

        if (
            center[2] >= self.min_content_val
            and center[2] >= self.adaptive_threshold * max(avg, 1e-6)
            and (center[0] - self._last_cut_idx) >= self.min_scene_len
        ):
            self._last_cut_idx = center[0]
            return [center[1]]
        return []

    def finalize(self) -> list[float]:
        """Xử lý nốt các khung cuối còn trong cửa sổ đệm khi kết thúc luồng video."""
        cuts: list[float] = []
        w = self.window_width
        while len(self._buf) > w:
            center = self._buf[w]
            neigh = [item[2] for idx, item in enumerate(self._buf) if idx != w]
            avg = sum(neigh) / len(neigh) if neigh else 0.0
            self._buf.popleft()
            if (
                center[2] >= self.min_content_val
                and center[2] >= self.adaptive_threshold * max(avg, 1e-6)
                and (center[0] - self._last_cut_idx) >= self.min_scene_len
            ):
                self._last_cut_idx = center[0]
                cuts.append(center[1])
        return cuts


def merge_short(bounds: list[tuple[float, float]], min_len: float = 0.6) -> list[tuple[float, float]]:
    """Gộp shot quá ngắn (flash, chớp đèn sân khấu) vào shot trước."""
    out: list[list[float]] = []
    for a, b in bounds:
        if out and (b - a) < min_len:
            out[-1][1] = b
        else:
            out.append([a, b])
    if len(out) > 1 and out[0][1] - out[0][0] < min_len:
        out[1][0] = out[0][0]
        out.pop(0)
    return [(a, b) for a, b in out]


def _hist_cuts(video: Path, start: float, end: float, fps: float = 6.0,
               hard: float = 0.38, soft: float = 0.45, span: float = 1.0) -> list[float]:
    """Dò chuyển cảnh bằng histogram HSV: bắt cả cắt cứng lẫn chuyển mờ (dissolve) mà
    detector theo ngưỡng nội dung hay bỏ sót ở video live/concert."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return []
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    src_fps = _safe_fps(cap)
    step = max(1, int(round(src_fps / fps)))
    times, hists = [], []
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > end:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                hists.append(frame_hist(frame))
                times.append(t)
        idx += 1
    cap.release()
    return cuts_from_hists(times, hists, fps, hard, soft, span)


def frame_hist(frame):
    """Histogram HSV 8x8x8 của khung đã thu nhỏ (dùng chung cho quét 1 lượt)."""
    import cv2

    small = frame if (frame.shape[1] == 128 and frame.shape[0] == 72) else cv2.resize(
        frame, (128, 72), interpolation=cv2.INTER_AREA
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def cuts_from_hists(times: list[float], hists: list, fps: float = 6.0,
                    hard: float = 0.38, soft: float = 0.45, span: float = 1.0) -> list[float]:
    import cv2
    import numpy as np

    n = len(hists)
    if n < 3:
        return []
    dist = lambda a, b: cv2.compareHist(hists[a], hists[b], cv2.HISTCMP_BHATTACHARYYA)
    k = max(2, int(span * fps))
    d1 = np.array([0.0] + [dist(i - 1, i) for i in range(1, n)])
    dk = np.array([0.0] * k + [dist(i - k, i) for i in range(k, n)])
    cuts: list[float] = []
    for i in range(1, n):
        if d1[i] > hard and d1[i] == d1[max(0, i - 2): i + 3].max():
            cuts.append(times[i])
    for i in range(k, n):
        lo, hi = max(k, i - k), min(n, i + k + 1)
        if dk[i] > soft and dk[i] == dk[lo:hi].max():
            t = times[i - k // 2]  # giữa đoạn chuyển mờ
            if all(abs(t - c) > span for c in cuts):
                cuts.append(t)
    return sorted(cuts)


def merge_cuts(cuts: list[float], min_gap: float = 0.8) -> list[float]:
    out: list[float] = []
    for c in sorted(cuts):
        if not out or c - out[-1] >= min_gap:
            out.append(c)
    return out


def detect_shots(video: Path, start: float, end: float,
                 *, min_len: float = 0.6, min_gap: float = 0.8) -> list[tuple[float, float]]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return [(start, end)]
    sd = AdaptiveShotDetector()
    sd_cuts: list[float] = []
    times: list[float] = []
    hists: list = []
    hist_fps = 6.0
    sd_ok = True
    try:
        w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
        h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        src_fps = _safe_fps(cap)
        step = max(1, int(round(src_fps / hist_fps)))
        idx = 0
        while True:
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t > end:
                break
            ok, frame = cap.retrieve()
            if ok:
                if w <= 0 or h <= 0:
                    fh, fw = frame.shape[:2]
                    w, h = float(fw), float(fh)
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
                        sd_cuts.extend(sd.process_frame(t, small))
                    except Exception:
                        sd_ok = False
                if idx % step == 0:
                    hists.append(frame_hist(small))
                    times.append(t)
            idx += 1
    finally:
        cap.release()
    if sd_ok:
        try:
            sd_cuts.extend(sd.finalize())
        except Exception:
            pass
    hist_cuts = [c for c in cuts_from_hists(times, hists, hist_fps) if start < c < end]
    cuts = sorted(hist_cuts + [c for c in sd_cuts if start < c < end])
    return shots_from_cuts(cuts, start, end, min_len=min_len, min_gap=min_gap)


def shots_from_cuts(cuts: list[float], start: float, end: float,
                    *, min_len: float = 0.6, min_gap: float = 0.8) -> list[tuple[float, float]]:
    inner = [c for c in cuts if start + 0.3 < c < end - 0.3]
    merged = merge_cuts(inner, min_gap=min_gap)
    edges = [start] + merged + [end]
    return merge_short(list(zip(edges[:-1], edges[1:])), min_len=min_len)


def split_into_shots(
    video: Path,
    start: float = 0.0,
    end: float | None = None,
    *,
    min_len: float = 0.6,
    min_gap: float = 0.8,
) -> list[tuple[float, float]]:
    """Tách đoạn [start, end] của video thành danh sách các shot (t0, t1)."""
    import cv2

    if end is None:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            return []
        try:
            fps = _safe_fps(cap)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            end = frames / fps if frames > 0.0 else start
        finally:
            cap.release()
    if end <= start:
        return []
    return detect_shots(video, start, end, min_len=min_len, min_gap=min_gap)


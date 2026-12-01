"""Cắt cảnh trong cửa sổ đã chọn bằng PySceneDetect."""

from __future__ import annotations

from pathlib import Path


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
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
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

    small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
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


def detect_shots(video: Path, start: float, end: float) -> list[tuple[float, float]]:
    from scenedetect import AdaptiveDetector, detect

    cuts: list[float] = []
    try:
        scenes = detect(str(video), AdaptiveDetector(), start_time=start, end_time=end,
                        start_in_scene=True, show_progress=False)
        cuts += [s.seconds for s, _ in scenes[1:]]
    except Exception:
        pass
    try:
        cuts += _hist_cuts(video, start, end)
    except Exception:
        pass
    cuts = [c for c in merge_cuts(cuts) if start + 0.3 < c < end - 0.3]
    edges = [start] + cuts + [end]
    return merge_short(list(zip(edges[:-1], edges[1:])))


def shots_from_cuts(cuts: list[float], start: float, end: float) -> list[tuple[float, float]]:
    cuts = [c for c in merge_cuts(cuts) if start + 0.3 < c < end - 0.3]
    edges = [start] + cuts + [end]
    return merge_short(list(zip(edges[:-1], edges[1:])))


def scenedetect_cuts(video: Path, start: float, end: float) -> list[float]:
    """Nguồn thứ hai (PySceneDetect), chỉ dùng khi histogram không thấy cắt nào."""
    from scenedetect import AdaptiveDetector, detect

    try:
        scenes = detect(str(video), AdaptiveDetector(), start_time=start, end_time=end,
                        start_in_scene=True, show_progress=False)
        return [s.seconds for s, _ in scenes[1:]]
    except Exception:
        return []

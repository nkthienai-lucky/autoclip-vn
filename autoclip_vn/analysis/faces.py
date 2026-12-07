"""Tìm mặt (YuNet / OpenCV) để quyết định crop 9:16 cho từng shot."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import MODELS_DIR
from ..models import Crop

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
FACE_VERSION = 2  # tăng khi đổi thuật toán cắt cảnh/tìm mặt/crop để vô hiệu cache theo đoạn
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


def ensure_model() -> Path:
    if not YUNET_PATH.exists():
        import httpx

        YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
        r = httpx.get(YUNET_URL, follow_redirects=True, timeout=60)
        r.raise_for_status()
        YUNET_PATH.write_bytes(r.content)
    return YUNET_PATH


def decide_crop(samples: list[tuple[float, float] | None], src_aspect: float,
                min_presence: float = 0.4) -> Crop:
    """samples: (cx chuẩn hoá, diện tích tương đối) của mặt lớn nhất mỗi frame, None nếu không có.

    - Nguồn đã dọc (aspect <= 0.6): crop giữa.
    - Có mặt ở >= min_presence số frame: crop theo trung vị cx.
    - Không có mặt: layout nền mờ (giữ nguyên khung ngang).
    """
    if src_aspect <= 0.6:
        return Crop(mode="center", cx=0.5)
    found = [s for s in samples if s is not None]
    if samples and len(found) / len(samples) >= min_presence:
        xs = np.array([s[0] for s in found])
        ws = np.array([s[1] for s in found])
        order = np.argsort(xs)
        cum = np.cumsum(ws[order])
        cx = float(xs[order][np.searchsorted(cum, cum[-1] / 2)])  # trung vị có trọng số
        return Crop(mode="face", cx=round(cx, 4))
    return Crop(mode="blur", cx=0.5)


Face = tuple[float, float, float]  # (cx, diện tích tương đối, bề rộng tương đối) trong vùng hình


def _smooth_track(ts: list[float], xs: list[float | None], deadzone: float = 0.06) -> list[tuple[float, float]]:
    """Lọc trung vị + vùng chết: chỉ dời khung khi mặt lệch đủ xa, tránh rung."""
    pts = [(t, x) for t, x in zip(ts, xs) if x is not None]
    if not pts:
        return []
    vals = [x for _, x in pts]
    med = [float(np.median(vals[max(0, i - 1): i + 2])) for i in range(len(vals))]
    keys = [(pts[0][0], med[0])]
    cur = med[0]
    for (t, _), m in zip(pts[1:], med[1:]):
        if abs(m - cur) > deadzone:
            cur = m
            keys.append((t, cur))
    return keys


def _two_speaker_clusters(main: list[Face], min_sep: float = 0.22) -> tuple[float, float] | None:
    """Tách các mặt chính trong 1 frame thành 2 cụm trái/phải rõ rệt; trả None nếu >= 3 mặt dàn đều hoặc quá gần."""
    if len(main) < 2:
        return None
    xs = sorted(f[0] for f in main)
    k = max(range(len(xs) - 1), key=lambda idx: xs[idx + 1] - xs[idx])
    gap = xs[k + 1] - xs[k]
    left, right = xs[: k + 1], xs[k + 1 :]
    spread = max(left[-1] - left[0], right[-1] - right[0])
    if len(xs) >= 3 and (gap <= spread * 1.5 or spread > 0.15):
        return None
    c_left = float(np.median(left))
    c_right = float(np.median(right))
    if c_right - c_left < min_sep:
        return None
    return (c_left, c_right)


def plan_crop(samples: list[tuple[float, list[Face]]], src_aspect: float, crop_frac: float,
              min_presence: float = 0.4, multi_frac: float = 0.4, *,
              multi_layout: str = "stack") -> Crop:
    """Quyết định crop cho 1 shot từ mặt được lấy mẫu theo thời gian (t tương đối trong shot).

    crop_frac: bề rộng khung crop / bề rộng vùng hình (vd 0.32 với fill 16:9).
    multi_layout:
    - stack : mặc định, căn giữa nhóm -> Crop(mode='multi') (bố cục stack).
    - split / auto: chia 2 nửa trên/dưới (Crop(mode='split', cx, cx2)) nếu khung dọc và 2 cụm mặt tách biệt ổn định.
    - follow: bám mặt nổi bật theo _smooth_track -> Crop(mode='face').
    - blur : không thấy mặt.
    """
    if src_aspect <= 0.6:
        return Crop(mode="center", cx=0.5)
    if not samples:
        return Crop(mode="blur", cx=0.5)
    present = [(t, fs) for t, fs in samples if fs]
    if len(present) / len(samples) < min_presence:
        return Crop(mode="blur", cx=0.5)

    ts, targets, group_c, multi_mains = [], [], [], []
    for t, fs in present:
        big = max(f[1] for f in fs)
        main = [f for f in fs if f[1] >= 0.45 * big]
        lo = min(f[0] - f[2] / 2 for f in main)
        hi = max(f[0] + f[2] / 2 for f in main)
        gc = (lo + hi) / 2
        group_c.append(gc)
        ts.append(t)
        if len(main) >= 2 and hi - lo > crop_frac * 0.9:
            multi_mains.append(main)
            targets.append(max(fs, key=lambda f: f[1])[0])
        else:
            targets.append(gc if len(main) >= 2 else max(fs, key=lambda f: f[1])[0])
    if len(multi_mains) / len(present) >= multi_frac:
        if multi_layout in ("split", "auto") and crop_frac <= 0.65:
            pairs = [p for main in multi_mains if (p := _two_speaker_clusters(main)) is not None]
            if pairs and len(pairs) * 2 >= len(multi_mains):
                cx_left = float(np.median([p[0] for p in pairs]))
                cx_right = float(np.median([p[1] for p in pairs]))
                if cx_right - cx_left >= 0.22:
                    return Crop(mode="split", cx=round(cx_left, 4), cx2=round(cx_right, 4))
            return Crop(mode="multi", cx=round(float(np.median(group_c)), 4))
        if multi_layout != "follow":
            return Crop(mode="multi", cx=round(float(np.median(group_c)), 4))
    keys = _smooth_track(ts, targets)
    cx = float(np.median([x for _, x in keys])) if keys else 0.5
    if len(keys) <= 1 or max(x for _, x in keys) - min(x for _, x in keys) < 0.03:
        return Crop(mode="face", cx=round(cx, 4))
    return Crop(mode="face", cx=round(keys[0][1], 4), keys=[(round(t, 3), round(x, 4)) for t, x in keys])


def _apply_caps() -> None:
    from ..threads import apply_thread_caps, effective

    apply_thread_caps(effective())

def make_detector(w: float, h: float, det_width: int = 640):
    """(detector YuNet, hệ số thu nhỏ, kích thước đầu vào) cho khung w x h."""
    import cv2

    scale = det_width / w if w > det_width else 1.0
    size = (int(w * scale), int(h * scale))
    return cv2.FaceDetectorYN.create(str(ensure_model()), "", size, 0.7, 0.3, 50), scale, size


def faces_in_frame(det, frame, scale: float, size: tuple[int, int], full_w: float, box=None,
                   full_h: float | None = None) -> list[Face]:
    """Mọi mặt đáng kể trong 1 khung; toạ độ theo vùng hình `box` (x, y, w, h) nếu có."""
    import cv2

    bx, by, bw, bh = box if box else (0, 0, full_w, full_h)
    if scale != 1.0:
        frame = cv2.resize(frame, size)
    _, faces = det.detect(frame)
    out: list[Face] = []
    for f in (faces if faces is not None else []):
        fx, fy, fw, fh = (float(v) / scale for v in f[:4])
        cx = (fx + fw / 2 - bx) / bw
        area = (fw * fh) / (bw * bh)
        if 0.0 <= cx <= 1.0 and area > 0.002:
            out.append((cx, area, fw / bw))
    return out


class FaceSampler:
    def __init__(self, video: Path, sample_fps: float = 3.0, det_width: int = 640):
        import cv2

        self.cv2 = cv2
        _apply_caps()
        self.cap = cv2.VideoCapture(str(video))
        self.w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        self.h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.scale = det_width / self.w if self.w > det_width else 1.0
        self.size = (int(self.w * self.scale), int(self.h * self.scale))
        self.det = cv2.FaceDetectorYN.create(str(ensure_model()), "", self.size, 0.7, 0.3, 50)
        self.sample_fps = sample_fps
        self.fps: float | None = None  # đọc lười ở lần đọc khung đầu tiên
        self._idx = -1  # chỉ số khung vừa đọc (-1 = chưa biết vị trí)
        self._frame = None

    FORWARD_MAX = 150  # xa hơn ngần này khung thì seek (giải mã tiếp rẻ hơn seek ~160 ms tới khoảng này)

    def _read_at(self, t: float):
        """Khung tại thời điểm t, giống hệt `cap.set(POS_MSEC, t*1000); cap.read()` (khung round(t*fps)) nhưng đi tiếp
        bằng grab khi mốc kế tiếp nằm ngay phía trước: mỗi lần seek ~160 ms (giải mã lại từ keyframe), grab ~1 ms."""
        if self.fps is None:
            self.fps = self.cap.get(self.cv2.CAP_PROP_FPS) or 0.0
        if self.fps <= 0:
            self.cap.set(self.cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
            return self.cap.read()
        target = int(float(t) * self.fps + 0.5)
        gap = target - self._idx
        if self._idx >= 0 and gap == 0 and self._frame is not None:
            return True, self._frame
        if self._idx >= 0 and 0 < gap <= self.FORWARD_MAX:
            for _ in range(gap - 1):
                if not self.cap.grab():
                    self._idx = -1
                    return False, None
            ok, frame = self.cap.read()
        else:
            self.cap.set(self.cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
            ok, frame = self.cap.read()
        if ok:
            self._idx = int(self.cap.get(self.cv2.CAP_PROP_POS_FRAMES)) - 1
            self._frame = frame
        else:
            self._idx, self._frame = -1, None
        return ok, frame

    @property
    def aspect(self) -> float:
        return self.w / self.h if self.h else 16 / 9

    def sample(self, start: float, end: float) -> list[tuple[float, float] | None]:
        out: list[tuple[float, float] | None] = []
        n = max(2, int((end - start) * self.sample_fps))
        for t in np.linspace(start + 0.05, max(start + 0.06, end - 0.05), n):
            ok, frame = self._read_at(float(t))
            if not ok:
                out.append(None)
                continue
            if self.scale != 1.0:
                frame = self.cv2.resize(frame, self.size)
            _, faces = self.det.detect(frame)
            if faces is None or len(faces) == 0:
                out.append(None)
                continue
            areas = faces[:, 2] * faces[:, 3]
            f = faces[int(np.argmax(areas))]
            cx = (f[0] + f[2] / 2) / self.size[0]
            rel_area = float(areas.max()) / (self.size[0] * self.size[1])
            out.append((float(cx), rel_area) if rel_area > 0.002 else None)
        return out

    def sample_all(self, start: float, end: float, box=None) -> list[tuple[float, list[Face]]]:
        """Mọi mặt đáng kể ở mỗi mẫu; toạ độ theo vùng hình `box` (x, y, w, h) nếu có."""
        out: list[tuple[float, list[Face]]] = []
        n = max(2, int((end - start) * self.sample_fps))
        for t in np.linspace(start + 0.05, max(start + 0.06, end - 0.05), n):
            ok, frame = self._read_at(float(t))
            faces_out = faces_in_frame(self.det, frame, self.scale, self.size, self.w, box, self.h) if ok else []
            out.append((float(t - start), faces_out))
        return out

    def close(self) -> None:
        self.cap.release()

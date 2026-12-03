"""Từ đường cao độ (f0) của giọng hát -> các nốt được giữ, nốt cao nhất, quãng giọng.

Hàm thuần (numpy), không phụ thuộc model, để test được.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def hz_to_midi(hz: np.ndarray) -> np.ndarray:
    hz = np.asarray(hz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(hz > 0, 69 + 12 * np.log2(hz / 440.0), np.nan)


def midi_to_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def note_name(m: float) -> str:
    """60 -> 'C4' (ký hiệu khoa học, C4 = Đô giữa)."""
    k = int(round(m))
    return f"{NAMES[k % 12]}{k // 12 - 1}"


def vocal_register(m: float) -> tuple[str, tuple[int, int, int]]:
    """Phân loại âm khu giọng hát chuẩn pop/contemporary kèm màu nhấn."""
    if m < 55.0:
        return "TRẦM · CHEST", (61, 214, 255)
    if m < 66.0:
        return "CHEST / MIX", (120, 178, 255)
    if m < 73.0:
        return "HIGH MIX", (255, 86, 148)
    if m < 81.0:
        return "HEAD / FALSETTO", (255, 178, 61)
    return "WHISTLE", (255, 232, 140)


@dataclass
class NoteEvent:
    start: float
    end: float
    midi: float  # trung vị trong đoạn giữ

    @property
    def hold(self) -> float:
        return self.end - self.start

    @property
    def name(self) -> str:
        return note_name(self.midi)


@dataclass
class VoiceStats:
    peak: NoteEvent | None
    longest: NoteEvent | None
    low: float | None  # midi
    high: float | None

    @property
    def octaves(self) -> float:
        if self.low is None or self.high is None:
            return 0.0
        return (self.high - self.low) / 12


def median_smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    """Lọc trung vị bỏ qua NaN (khoảng không có giọng)."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    h = k // 2
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        w = x[max(0, i - h): i + h + 1]
        w = w[~np.isnan(w)]
        out[i] = np.median(w)
    return out


def sustained_notes(times: np.ndarray, midi: np.ndarray, min_hold: float = 0.35,
                    tol: float = 0.78, max_gap: float = 0.08) -> list[NoteEvent]:
    """Các đoạn giọng giữ ổn định quanh một cao độ (chịu được ngân rung vibrato tự nhiên) trong >= min_hold giây."""
    events: list[NoteEvent] = []
    seg: list[int] = []

    def flush() -> None:
        if len(seg) >= 2:
            t0, t1 = float(times[seg[0]]), float(times[seg[-1]])
            if t1 - t0 >= min_hold:
                events.append(NoteEvent(start=t0, end=t1, midi=float(np.median(midi[seg]))))

    for i in range(len(times)):
        m = midi[i]
        if np.isnan(m):
            if seg and times[i] - times[seg[-1]] > max_gap:
                flush()
                seg = []
            continue
        if seg:
            ref = float(np.median(midi[seg[-15:]]))
            if abs(m - ref) > tol:
                flush()
                seg = []
        seg.append(i)
    flush()
    return events


def voice_stats(events: list[NoteEvent], min_peak_hold: float = 0.45) -> VoiceStats:
    if not events:
        return VoiceStats(peak=None, longest=None, low=None, high=None)
    strong = [e for e in events if e.hold >= min_peak_hold] or events
    top = max(round(e.midi) for e in strong)
    peak = max((e for e in strong if round(e.midi) == top), key=lambda e: e.hold)
    longest = max(events, key=lambda e: e.hold)
    mids = np.array([e.midi for e in events])
    low = float(np.percentile(mids, 5))
    return VoiceStats(peak=peak, longest=longest, low=low, high=float(peak.midi))


def grid_range(low: float, high: float, pad: float = 3.0) -> tuple[float, float]:
    """Khoảng trục tung cho đồ thị (bán cung), làm tròn theo nốt."""
    return math.floor(low - pad), math.ceil(high + pad)

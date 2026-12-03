import numpy as np
import pytest

from autoclip_vn.analysis.notes import (grid_range, hz_to_midi, median_smooth, note_name, sustained_notes,
                                        voice_stats)


def test_note_names():
    assert note_name(60) == "C4" and note_name(69) == "A4" and note_name(73) == "C#5"
    assert hz_to_midi(np.array([440.0]))[0] == pytest.approx(69)
    assert np.isnan(hz_to_midi(np.array([0.0]))[0])


def _track(segments, step=0.01):
    """segments: [(giây, midi hoặc None)] -> (times, midi)."""
    times, vals, t = [], [], 0.0
    for dur, m in segments:
        for _ in range(int(dur / step)):
            times.append(t)
            vals.append(np.nan if m is None else m)
            t += step
    return np.array(times), np.array(vals)


def test_sustained_and_stats():
    t, m = _track([(1.0, 60), (0.2, None), (0.3, 72), (0.2, None), (2.0, 71), (0.2, None), (0.6, 74),
                   (0.3, None), (1.0, 55)])
    ev = sustained_notes(t, m)
    names = [e.name for e in ev]
    assert "C4" in names and "B4" in names and "D5" in names
    assert all(e.name != "C5" for e in ev)  # 0.3s < min_hold
    st = voice_stats(ev)
    assert st.peak.name == "D5" and st.longest.name == "B4"
    assert st.low < 60 and st.octaves > 1.4


def test_vibrato_still_one_note():
    t = np.arange(0, 1.5, 0.01)
    m = 69 + 0.4 * np.sin(2 * np.pi * 5.5 * t)  # rung giọng ±0.4 bán cung
    ev = sustained_notes(t, m)
    assert len(ev) == 1 and ev[0].name == "A4" and ev[0].hold > 1.4


def test_median_smooth_and_grid():
    x = np.array([60, 60, 80, 60, 60, np.nan, 62.0])
    s = median_smooth(x, 3)
    assert s[2] == 60 and np.isnan(s[5])
    assert grid_range(55.4, 74.2) == (52, 78)


def test_pick_window_leads_into_peak():
    from autoclip_vn.analysis.notes import NoteEvent
    from autoclip_vn.highnote import pick_window

    pk = NoteEvent(start=100.0, end=102.5, midi=74)
    w = pick_window(pk, 300.0, 32.0, 22.0, line_starts=[70.0, 76.5, 85.0])
    assert w.start == pytest.approx(76.25) and w.end >= pk.end + 4 and w.duration >= 32
    w2 = pick_window(NoteEvent(start=5.0, end=7.0, midi=70), 200.0, 32.0, 22.0, [])
    assert w2.start == 0 and w2.end == pytest.approx(32.0)


def test_panel_frame_renders(tmp_path):
    from autoclip_vn.analysis.notes import NoteEvent
    from autoclip_vn.pitch_panel import PH, PW, PanelData, PitchPanel

    t = np.arange(0, 10, 0.01)
    m = np.where(t < 6, 64.0, 74.0)
    m[300:340] = np.nan
    pk = NoteEvent(6.0, 9.0, 74)
    d = PanelData(times=t, midi=m, events=[NoteEvent(0.5, 2.5, 64), pk], peak=pk, y_lo=60, y_hi=78,
                  song="Bài rất dài " * 8, artist="Ca sĩ", duration=10.0)
    p = PitchPanel(d)
    for now in (0.0, 5.0, 7.0, 9.9):
        img = p.frame(now)
        assert img.size == (PW, PH)


def test_singing_gate_suppresses_instrumental_bleed_and_spikes():
    from autoclip_vn.analysis.vocals import _drop_short_islands, _gate_singing, _suppress_octave_spikes

    # Đốm ngắn (<80ms) và gai nhảy quãng 8 (>=10 bán cung trong <=8 khung) phải bị xoá.
    f0 = np.full(100, 440.0)
    f0[10:14] = 880.0  # nhảy nhầm quãng 8 (4 khung)
    assert np.all(_suppress_octave_spikes(f0)[10:14] == 0.0)
    f_isl = np.zeros(100)
    f_isl[20:25] = 330.0  # 5 khung < 80ms -> bị loại
    f_isl[40:60] = 330.0  # 20 khung -> giữ nguyên
    res_isl = _drop_short_islands(f_isl, min_frames=8)
    assert np.all(res_isl[20:25] == 0.0) and np.all(res_isl[40:60] == 330.0)

    # Giọng hát (sin chuẩn ở 0..2s, vocals ~ mix) vs đoạn nhạc lọt nhỏ (2..4s, vocals nhỏ hơn mix nhiều).
    sr, hop = 16000, 160
    t_wav = np.arange(4 * sr) / sr
    tone = 0.4 * np.sin(2 * np.pi * 440.0 * t_wav)
    y_voc = np.where(t_wav < 2.0, tone, 0.03 * tone)
    y_mix = tone.copy()
    n = len(y_voc) // hop
    f0_raw = np.full(n, 440.0)
    conf = np.ones(n)
    gated = _gate_singing(f0_raw, conf, y_voc, y_mix, sr, hop)
    assert (gated[20:180] > 0).mean() > 0.95  # nửa đầu có giọng hát thật -> giữ lại
    assert (gated[220:380] > 0).mean() == 0.0  # nửa sau chỉ là nhạc lọt (v/m ~ 0.03) -> loại sạch


def test_resolve_harmonic_consensus_fixes_overtone_locks_both_ways():
    from autoclip_vn.analysis.vocals import _resolve_harmonic_consensus

    # Khung 0..4: primary nhầm lên hài bậc 2/3 (988Hz ~ B5, 1046Hz ~ C6) trong khi ref đọc đúng (494Hz B4, 784Hz G5)
    # Khung 5: ref nhảy lên C6 (1046Hz) trong khi primary đúng C5 (523Hz) -> giữ primary
    # Khung 6: primary vượt 830Hz nhưng ref = 0 (hài âm ảo) -> về 0
    # Khung 7: cả 2 đồng thuận trên 830Hz (G#5 ~ 831Hz) -> giữ nguyên
    p = np.array([988.0, 988.0, 1046.5, 988.0, 523.25, 523.25, 1046.5, 835.0])
    r = np.array([493.88, 659.25, 783.99, 493.88, 523.25, 1046.5, 0.0, 832.0])
    out = _resolve_harmonic_consensus(p, r)
    assert out[0] == pytest.approx(493.88)
    assert out[1] == pytest.approx(659.25)
    assert out[2] == pytest.approx(783.99)
    assert out[5] == pytest.approx(523.25)
    assert out[6] == 0.0
    assert out[7] == pytest.approx(835.0)


def test_segment_melody_blobs_extracts_clean_notes():
    from autoclip_vn.pitch_panel import segment_melody_blobs

    t, m = _track([(0.4, 64.0), (0.1, np.nan), (0.6, 69.0), (0.04, np.nan), (0.5, 69.1)])
    blobs = segment_melody_blobs(t, m)
    assert len(blobs) == 2
    assert blobs[0].name == "E4"
    assert blobs[1].name == "A4" and blobs[1].hold >= 1.0


def test_pick_window_avoids_dead_empty_tail_when_events_stop():
    from autoclip_vn.analysis.notes import NoteEvent
    from autoclip_vn.highnote import pick_window

    pk = NoteEvent(start=100.0, end=102.0, midi=74)
    evs = [NoteEvent(80.0, 99.5, 67), pk]  # Ca sĩ ngừng hát lúc 102s
    # Nếu peak nằm trễ trong bản nhạc mà phần sau 102s câm tiếng (ví dụ tổng 140s, chọn pre_roll=12s -> đuôi tới 112s)
    w = pick_window(pk, total=140.0, duration=32.0, pre_roll=12.0, line_starts=[], events=evs)
    # Phải kéo ngược đoạn lại để không có 10s đồ thị trống ở cuối!
    assert w.end <= 106.5 and w.start <= 74.5 and w.duration >= 31.9

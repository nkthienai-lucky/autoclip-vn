import os
import subprocess

import numpy as np
import pytest

from autoclip_vn import pitch_panel as pp
from autoclip_vn.analysis.notes import NoteEvent


def _data(duration=3.0):
    t = np.arange(0, duration, 0.01)
    m = 60 + 8 * np.sin(t * 2)
    m[40:60] = np.nan
    ev = [NoteEvent(0.5, 1.2, 62.0), NoteEvent(1.5, 2.4, 67.0)]
    return pp.PanelData(times=t, midi=m, events=ev, peak=ev[1], y_lo=55.0, y_hi=72.0,
                        song="Chiều mưa", artist="Đặng Ngọc", duration=duration)


def _no_ffmpeg_children():
    out = subprocess.run(["pgrep", "-P", str(os.getpid())], capture_output=True, text=True).stdout.split()
    return out


def test_panel_parallel_matches_sequential(monkeypatch, tmp_path):
    """Khung vẽ theo từng đoạn ghép lại phải trùng từng byte với bản tuần tự."""
    d = _data()
    n = int(round(d.duration * 30))
    seq = b"".join(pp.draw_frames(d, 0, n, 30))
    bounds = [n * i // 4 for i in range(5)]
    par = b"".join(b"".join(pp.draw_frames(d, bounds[i], bounds[i + 1], 30)) for i in range(4))
    assert seq == par and len(seq) == n * pp.PW * pp.PH * 3


def test_parallel_video_matches_sequential(monkeypatch, tmp_path):
    d = _data()
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    monkeypatch.setattr(pp, "panel_workers", lambda n: 1)
    pp.render_panel(d, tmp_path / "seq.mp4")
    monkeypatch.setattr(pp, "panel_workers", lambda n: 3)
    pp.render_panel(d, tmp_path / "par.mp4")
    for f in ("seq", "par"):
        cnt = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                              "stream=nb_read_frames", "-of", "csv=p=0", str(tmp_path / f"{f}.mp4")],
                             capture_output=True, text=True).stdout.strip()
        assert cnt == "90"
    assert not list(tmp_path.glob("panel_*"))  # thư mục tạm đã dọn


def test_workers_fallbacks(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    assert pp.panel_workers(960) == 8
    assert pp.panel_workers(59) == 1  # job nhỏ
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "1")
    assert pp.panel_workers(960) == 1
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "3")
    assert pp.panel_workers(960) == 3
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS")
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert pp.panel_workers(960) == 1


def test_thread_cap_one_renders_sequentially(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOCLIP_CPU_THREADS", "1")
    called = []
    monkeypatch.setattr(pp, "_render_parallel", lambda *a, **k: called.append(1))
    pp.render_panel(_data(1.0), tmp_path / "o.mp4")
    assert not called and (tmp_path / "o.mp4").stat().st_size > 0


@pytest.mark.parametrize("workers", [1, 3])
def test_ffmpeg_failure_raises(monkeypatch, tmp_path, workers):
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    monkeypatch.setattr(pp, "panel_workers", lambda n: workers)
    with pytest.raises(RuntimeError):
        pp.render_panel(_data(1.0), tmp_path / "missing_dir" / "o.mp4")


def test_no_orphans_after_worker_exception(monkeypatch, tmp_path):
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    monkeypatch.setattr(pp, "panel_workers", lambda n: 3)
    d = _data(2.0)
    d.peak = "hỏng"  # frame() ném AttributeError trong mọi tiến trình con (spawn: không thừa kế monkeypatch)
    before = set(_no_ffmpeg_children())
    with pytest.raises(AttributeError):
        pp.render_panel(d, tmp_path / "o.mp4")
    import time
    for _ in range(50):
        left = set(_no_ffmpeg_children()) - before
        if not left:
            break
        time.sleep(0.1)
    assert not left
    assert not list(tmp_path.glob("panel_*"))

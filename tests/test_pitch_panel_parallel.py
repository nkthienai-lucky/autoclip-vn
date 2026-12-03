import os
import subprocess
import time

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


def _ffmpeg_using(marker: str) -> list[str]:
    """Mọi tiến trình ffmpeg (ở bất kỳ cấp nào, kể cả đã bị mồ côi) có đường dẫn `marker` trong dòng lệnh."""
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if cmd and os.path.basename(cmd[0]) == "ffmpeg" and any(marker in a for a in cmd):
            found.append(pid)
    return found


def test_panel_parallel_matches_sequential():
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
    def probe(f):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                            "stream=pix_fmt,profile,duration", "-of", "json", str(tmp_path / f"{f}.mp4")],
                           capture_output=True, text=True).stdout
        import json
        return json.loads(r)["streams"][0]

    ps, pq = probe("seq"), probe("par")
    assert abs(float(ps["duration"]) - float(pq["duration"])) <= 1 / 30
    assert ps["pix_fmt"] == pq["pix_fmt"] == "yuv420p" and ps["profile"] == pq["profile"]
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


def test_worker_ffmpeg_failure_raises_and_cleans(monkeypatch, tmp_path):
    """ffmpeg của chính một tiến trình con lỗi (tham số sai) -> RuntimeError, thư mục tạm được dọn."""
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    monkeypatch.setattr(pp, "panel_workers", lambda n: 3)
    monkeypatch.setenv("AUTOCLIP_PANEL_TEST_FFMPEG_EXTRA", "-no_such_option 1")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        pp.render_panel(_data(1.0), tmp_path / "o.mp4")
    assert not list(tmp_path.glob("panel_*")) and not (tmp_path / "o.mp4").exists()


def test_quote_in_output_path(monkeypatch, tmp_path):
    out_dir = tmp_path / "it's here"
    out_dir.mkdir()
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    monkeypatch.setattr(pp, "panel_workers", lambda n: 2)
    pp.render_panel(_data(1.0), out_dir / "o.mp4")
    assert (out_dir / "o.mp4").stat().st_size > 0


def test_no_orphan_ffmpeg_after_late_worker_failure(monkeypatch, tmp_path):
    """Một tiến trình con lỗi muộn khi các đoạn khác đang mã hoá: không ffmpeg nào còn lại (kể cả mồ côi).
    Không phụ thuộc thứ tự test: lọc theo đường dẫn tạm riêng của test, không đếm resource_tracker."""
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    monkeypatch.setattr(pp, "panel_workers", lambda n: 3)
    monkeypatch.setenv("AUTOCLIP_PANEL_TEST_FAIL_AT", "20")  # khung 20 thuộc đoạn đầu; hai đoạn kia đang chạy
    with pytest.raises(RuntimeError, match="panel test failure"):
        pp.render_panel(_data(4.0), tmp_path / "o.mp4")
    marker = str(tmp_path)
    for _ in range(50):
        left = _ffmpeg_using(marker)
        if not left:
            break
        time.sleep(0.1)
    assert not left
    assert not list(tmp_path.glob("panel_*"))


def test_parallel_success_exits_workers_quietly(monkeypatch, tmp_path, capfd):
    """Render song song thành công không được để worker bị SIGTERM in traceback SystemExit vào log job."""
    monkeypatch.delenv("AUTOCLIP_CPU_THREADS", raising=False)
    monkeypatch.setattr(pp, "panel_workers", lambda n: 3)
    for i in range(4):  # trước khi sửa lỗi chỉ hiện theo tỉ lệ (tranh chấp lúc terminate)
        pp.render_panel(_data(1.0), tmp_path / f"par{i}.mp4")
    err = capfd.readouterr().err
    assert "SystemExit" not in err and "Exception ignored" not in err

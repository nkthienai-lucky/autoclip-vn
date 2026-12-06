from __future__ import annotations

import ast
import ctypes
import errno
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from autoclip_vn import cachefs, platform_compat, settings
from autoclip_vn.analysis import decode
from autoclip_vn.analysis.shots import AdaptiveShotDetector, detect_shots, shots_from_cuts
from autoclip_vn.studio import app as studio_app


def test_file_lock_mutual_exclusion_and_preserves_content(tmp_path: Path):
    lock_file = tmp_path / "server.lock"
    lock_file.write_text("keep-me", encoding="utf-8")

    with open(lock_file, "a+", encoding="utf-8") as fd1, open(lock_file, "a+", encoding="utf-8") as fd2:
        platform_compat.acquire_file_lock(fd1, nonblocking=True, shared=False)
        try:
            with pytest.raises((BlockingIOError, OSError)):
                platform_compat.acquire_file_lock(fd2, nonblocking=True, shared=False)
        finally:
            platform_compat.release_file_lock(fd1)

        platform_compat.acquire_file_lock(fd2, nonblocking=True, shared=False)
        platform_compat.release_file_lock(fd2)

    assert "keep-me" in lock_file.read_text(encoding="utf-8")


def test_is_lock_contention_and_cachefs_does_not_spin_on_enospc(monkeypatch, tmp_path: Path):
    assert platform_compat.is_lock_contention(BlockingIOError("busy")) is True
    assert platform_compat.is_lock_contention(OSError(errno.EACCES, "locked")) is True
    assert platform_compat.is_lock_contention(OSError(errno.ENOSPC, "no space")) is False

    def _enospc(*a, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(platform_compat, "acquire_file_lock", _enospc)
    with pytest.raises(OSError) as ei:
        with cachefs.locked(tmp_path / "x.bin"):
            pass
    assert ei.value.errno == errno.ENOSPC


def test_subprocess_new_group_kwargs_posix_and_windows(monkeypatch):
    monkeypatch.setattr(os, "name", "posix")
    assert platform_compat.subprocess_new_group_kwargs() == {"start_new_session": True}

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
    assert platform_compat.subprocess_new_group_kwargs() == {"creationflags": 0x200}


def test_terminate_process_tree_posix_and_windows(monkeypatch):
    calls: list[tuple] = []

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "killpg", lambda pg, sig: calls.append(("killpg", pg, sig)), raising=False)
    platform_compat.terminate_process_tree(4321, force=False)
    platform_compat.terminate_process_tree(4321, force=True)
    assert calls[0] == ("killpg", 4321, signal.SIGTERM)
    assert calls[1] == ("killpg", 4321, signal.SIGKILL)

    # Windows soft cancel -> CTRL_BREAK_EVENT; hard cancel -> taskkill /T /F + kill()
    calls.clear()
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(signal, "CTRL_BREAK_EVENT", 1, raising=False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: calls.append(("run", cmd)) or SimpleNamespace(returncode=0),
    )

    class _FakeProc:
        pid = 9876

        def __init__(self, *, break_fails: bool = False) -> None:
            self._break_fails = break_fails

        def send_signal(self, sig):
            if self._break_fails:
                raise OSError("no console")
            calls.append(("send_signal", self.pid, sig))

        def poll(self):
            return None

        def kill(self):
            calls.append(("kill", self.pid))

    proc = _FakeProc()
    platform_compat.terminate_process_tree(proc, force=False)
    assert ("send_signal", 9876, 1) in calls
    assert not any(c[0] == "run" for c in calls)

    calls.clear()
    platform_compat.terminate_process_tree(proc, force=True)
    assert ("run", ["taskkill", "/PID", "9876", "/T", "/F"]) in calls
    assert ("kill", 9876) in calls

    # Fallback when send_signal raises OSError
    calls.clear()
    platform_compat.terminate_process_tree(_FakeProc(break_fails=True), force=False)
    assert ("run", ["taskkill", "/PID", "9876", "/T", "/F"]) in calls


def test_is_pid_alive_posix_zombie_and_windows_64bit(monkeypatch, tmp_path: Path):
    assert platform_compat.is_pid_alive(os.getpid()) is True
    assert platform_compat.is_pid_alive(-1) is False
    assert platform_compat.is_pid_alive(0) is False
    assert platform_compat.is_pid_alive(99999999) is False

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    real_read_text = Path.read_text

    def _fake_read_text(self: Path, *args, **kwargs):
        if str(self) == "/proc/424242/stat":
            return "424242 (python) Z 1 1 1 0"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _fake_read_text)
    assert platform_compat.is_pid_alive(424242) is False

    # Mock Windows 64-bit HANDLE (> 0x80000000) & ERROR_ACCESS_DENIED
    monkeypatch.setattr(os, "name", "nt")
    closed: list[int] = []
    seen_handles: list[int] = []

    class _Kernel32:
        def __init__(self, exit_code: int, handle: int = 0x00000001_80000000, err: int = 0) -> None:
            self._exit_code = exit_code
            self._handle = handle
            self._err = err

        def OpenProcess(self, access, inherit, pid):
            return self._handle

        def GetExitCodeProcess(self, handle, ref):
            seen_handles.append(handle)
            ctypes.cast(ref, ctypes.POINTER(ctypes.c_ulong))[0] = self._exit_code
            return 1

        def CloseHandle(self, handle):
            closed.append(handle)

        def GetLastError(self):
            return self._err

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(_is_test_mock=True, kernel32=_Kernel32(259, 0x00000001_80000000)),
        raising=False,
    )
    assert platform_compat.is_pid_alive(1234) is True
    assert seen_handles == [0x00000001_80000000]
    assert closed == [0x00000001_80000000]

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(_is_test_mock=True, kernel32=_Kernel32(0, 12)),
        raising=False,
    )
    assert platform_compat.is_pid_alive(1234) is False
    assert closed == [0x00000001_80000000, 12]

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(_is_test_mock=True, kernel32=_Kernel32(0, 0, err=5)),
        raising=False,
    )
    assert platform_compat.is_pid_alive(1234) is True


def test_concat_file_line_and_bundled_bin_path_symlink_quoted(monkeypatch, tmp_path: Path):
    p = tmp_path / "Thư mục'A" / "seg 01.mp4"
    line = platform_compat.concat_file_line(p)
    assert line.startswith("file '") and line.endswith("'\n")
    assert "Thư mục'\\''A/seg 01.mp4" in line
    assert "'\\''" in line

    bin_dir = tmp_path / "real_bin"
    assert platform_compat.ensure_bundled_bin_on_path(bin_dir) is False
    bin_dir.mkdir()
    link_dir = tmp_path / "link_bin"
    link_dir.symlink_to(bin_dir)

    monkeypatch.setenv("PATH", f'"{link_dir}"{os.pathsep}/usr/bin')
    assert platform_compat.ensure_bundled_bin_on_path(bin_dir) is False

    monkeypatch.setenv("PATH", "/usr/bin")
    assert platform_compat.ensure_bundled_bin_on_path(link_dir) is True
    assert platform_compat.ensure_bundled_bin_on_path(bin_dir) is False


def test_wait_and_open_browser(monkeypatch):
    opened: list[str] = []
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(platform_compat.webbrowser, "open", lambda u: opened.append(u) or True)

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    attempts = {"n": 0}

    def _flaky_open(url, timeout=1.5):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise OSError("not ready")
        return _FakeResp()

    monkeypatch.setattr(platform_compat.urllib.request, "urlopen", _flaky_open)
    monkeypatch.setattr(platform_compat.time, "sleep", lambda _: None)

    assert platform_compat.wait_and_open_browser("http://127.0.0.1:8765/api/health", "http://127.0.0.1:8765", check_only=True) == 1
    assert platform_compat.wait_and_open_browser("http://127.0.0.1:8765/api/health", "http://127.0.0.1:8765", check_only=False) == 0
    assert opened == ["http://127.0.0.1:8765"]


def test_health_endpoint_open_even_with_access_token(monkeypatch, tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(settings, "DATA", data_dir)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data_dir / "settings.json")
    settings.save({"access_token": "super-secret-token"})

    with monkeypatch.context() as mp:
        mp.setattr(studio_app.worker, "start", lambda: None)
        mp.setattr(studio_app.worker, "stop", lambda: None)
        with TestClient(studio_app.app) as tc:
            r_health = tc.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json() == {"ok": True}
            r_priv = tc.get("/api/settings")
            assert r_priv.status_code == 401


def test_shots_from_cuts_pre_start_and_finalize_tail():
    # Cut before start+0.3 must NOT suppress a real cut at start+0.6
    shots = shots_from_cuts([1.9, 2.15, 2.6, 8.0], 2.0, 10.0)
    assert any(abs(a - 2.6) < 1e-6 for a, _ in shots), shots

    det = AdaptiveShotDetector(min_scene_len=2, window_width=2, min_content_val=15.0)
    f0 = np.zeros((32, 32, 3), np.uint8)
    f1 = np.full((32, 32, 3), 240, np.uint8)
    # 3 base frames then jump on trailing frame index 3 -> only detected during finalize()
    for i, frame in enumerate((f0, f0, f0, f1)):
        det.process_frame(float(i), frame)
    tail_cuts = det.finalize()
    assert 3.0 in tail_cuts


def test_no_scenedetect_dependency_and_adaptive_detector_works(monkeypatch, tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    for rel in ("autoclip_vn/analysis/shots.py", "autoclip_vn/analysis/decode.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("scenedetect" not in a.name for a in node.names), rel
            elif isinstance(node, ast.ImportFrom):
                assert "scenedetect" not in (node.module or ""), rel

    monkeypatch.setitem(sys.modules, "scenedetect", None)

    fps = 25
    colors = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]
    clip = tmp_path / "cuts.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    for i, c in enumerate(colors):
        frame = np.full((90, 160, 3), c, np.uint8)
        cv2.rectangle(frame, (10 + i * 20, 10), (70 + i * 20, 70), (255, 255, 255), -1)
        for _ in range(fps * 2):
            vw.write(frame)
    vw.release()

    det = AdaptiveShotDetector()
    cap = cv2.VideoCapture(str(clip))
    cuts = []
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            cuts.extend(det.process_frame(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, f))
    finally:
        cap.release()
    cuts.extend(det.finalize())
    assert len(cuts) == 2
    assert abs(cuts[0] - 2.0) <= 0.2 and abs(cuts[1] - 4.0) <= 0.2

    shots = detect_shots(clip, 0.0, 6.0)
    assert len(shots) == 3

    monkeypatch.setattr(decode, "make_detector", lambda w, h: (None, 1.0, (160, 90)))
    monkeypatch.setattr(decode, "faces_in_frame", lambda *a, **kw: [])
    res = decode.scan_window(clip, 0.0, 6.0, None)
    assert len(res.shots) == len(shots) == 3

from __future__ import annotations

import ast
import ctypes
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

from autoclip_vn import platform_compat, settings
from autoclip_vn.analysis import decode
from autoclip_vn.analysis.shots import AdaptiveShotDetector, detect_shots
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

    calls.clear()
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: calls.append(("run", cmd)) or SimpleNamespace(returncode=0),
    )

    class _FakeProc:
        pid = 9876

        def poll(self):
            return None

        def terminate(self):
            calls.append(("terminate", self.pid))

        def kill(self):
            calls.append(("kill", self.pid))

    proc = _FakeProc()
    platform_compat.terminate_process_tree(proc, force=False)
    platform_compat.terminate_process_tree(proc, force=True)
    assert ("run", ["taskkill", "/PID", "9876", "/T"]) in calls
    assert ("run", ["taskkill", "/PID", "9876", "/T", "/F"]) in calls
    assert ("terminate", 9876) in calls
    assert ("kill", 9876) in calls


def test_is_pid_alive_posix_zombie_and_windows(monkeypatch, tmp_path: Path):
    assert platform_compat.is_pid_alive(os.getpid()) is True
    assert platform_compat.is_pid_alive(-1) is False
    assert platform_compat.is_pid_alive(0) is False
    assert platform_compat.is_pid_alive(99999999) is False

    # Mock zombie /proc/<pid>/stat on POSIX
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    real_read_text = Path.read_text

    def _fake_read_text(self: Path, *args, **kwargs):
        if str(self) == "/proc/424242/stat":
            return "424242 (python) Z 1 1 1 0"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _fake_read_text)
    assert platform_compat.is_pid_alive(424242) is False

    # Mock Windows OpenProcess + GetExitCodeProcess
    monkeypatch.setattr(os, "name", "nt")
    closed: list[int] = []

    class _Kernel32:
        def __init__(self, exit_code: int, handle: int = 11, err: int = 0) -> None:
            self._exit_code = exit_code
            self._handle = handle
            self._err = err

        def OpenProcess(self, access, inherit, pid):
            return self._handle

        def GetExitCodeProcess(self, handle, ref):
            ctypes.cast(ref, ctypes.POINTER(ctypes.c_ulong))[0] = self._exit_code
            return 1

        def CloseHandle(self, handle):
            closed.append(handle)

        def GetLastError(self):
            return self._err

    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=_Kernel32(259, 11)), raising=False)
    assert platform_compat.is_pid_alive(1234) is True
    assert closed == [11]

    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=_Kernel32(0, 12)), raising=False)
    assert platform_compat.is_pid_alive(1234) is False
    assert closed == [11, 12]

    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=_Kernel32(0, 0, err=5)), raising=False)
    assert platform_compat.is_pid_alive(1234) is True


def test_concat_file_line_and_bundled_bin_path(monkeypatch, tmp_path: Path):
    p = tmp_path / "Thư mục'A" / "seg 01.mp4"
    line = platform_compat.concat_file_line(p)
    assert line.startswith("file '") and line.endswith("'\n")
    assert "Thư mục'\\''A/seg 01.mp4" in line
    assert "'\\''" in line

    bin_dir = tmp_path / "bin"
    assert platform_compat.ensure_bundled_bin_on_path(bin_dir) is False
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert platform_compat.ensure_bundled_bin_on_path(bin_dir) is True
    assert os.environ["PATH"].split(os.pathsep)[0] == str(bin_dir.resolve())
    assert platform_compat.ensure_bundled_bin_on_path(bin_dir) is False


def test_health_endpoint_open_even_with_access_token(monkeypatch, tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(settings, "DATA", data_dir)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data_dir / "settings.json")
    settings.save({"access_token": "super-secret-token"})

    client = TestClient(studio_app.app, raise_server_exceptions=False)
    # Use isolated direct request (no lifespan) to verify auth middleware bypass
    with monkeypatch.context() as mp:
        mp.setattr(studio_app.worker, "start", lambda: None)
        mp.setattr(studio_app.worker, "stop", lambda: None)
        with TestClient(studio_app.app) as tc:
            r_health = tc.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json() == {"ok": True}
            r_priv = tc.get("/api/settings")
            assert r_priv.status_code == 401


def test_no_scenedetect_dependency_and_adaptive_detector_works(monkeypatch, tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    for rel in ("autoclip_vn/analysis/shots.py", "autoclip_vn/analysis/decode.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("scenedetect" not in a.name for a in node.names), rel
            elif isinstance(node, ast.ImportFrom):
                assert "scenedetect" not in (node.module or ""), rel

    # Force scenedetect unusable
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

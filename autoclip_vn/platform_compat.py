"""Các hàm tương thích đa nền tảng (Windows / macOS / Linux) dùng chung toàn dự án."""

from __future__ import annotations

import ctypes
import errno
import os
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt


_WIN_K32: Any = None


def is_lock_contention(exc: BaseException) -> bool:
    """True nếu lỗi là do tiến trình khác đang giữ khoá (không phải ENOSPC/EROFS/EBADF)."""
    if isinstance(exc, BlockingIOError):
        return True
    if not isinstance(exc, OSError):
        return False
    winerr = getattr(exc, "winerror", None)
    if winerr in (32, 33):  # ERROR_SHARING_VIOLATION / ERROR_LOCK_VIOLATION
        return True
    return exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK)


def acquire_file_lock(fd: Any, *, nonblocking: bool = True, shared: bool = False) -> None:
    """Khoá file an toàn trên cả POSIX (fcntl.flock) và Windows (msvcrt.locking)."""
    if fcntl is not None:
        mode = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (fcntl.LOCK_NB if nonblocking else 0)
        fcntl.flock(fd, mode)
        return

    fd.seek(0)
    if nonblocking:
        msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        return

    while True:
        try:
            fd.seek(0)
            msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if not is_lock_contention(exc):
                raise
            time.sleep(0.02)


def release_file_lock(fd: Any) -> None:
    """Nhả khoá file, bỏ qua lỗi khi đóng ở cả POSIX và Windows."""
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return

    try:
        fd.seek(0)
        msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def subprocess_new_group_kwargs() -> dict[str, Any]:
    """Tuỳ chọn Popen để tách nhóm tiến trình con (dùng được khi huỷ cả cây tiến trình)."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def terminate_process_tree(proc_or_pid: subprocess.Popen[Any] | int, *, force: bool = False) -> None:
    """Dừng tiến trình con và các tiến trình cháu (killpg trên POSIX, CTRL_BREAK/taskkill trên Windows)."""
    proc = None if isinstance(proc_or_pid, int) else proc_or_pid
    pid = proc_or_pid if isinstance(proc_or_pid, int) else int(getattr(proc_or_pid, "pid", 0) or 0)
    if pid <= 0:
        if proc is not None and proc.poll() is None:
            try:
                if force:
                    proc.kill()
                else:
                    proc.terminate()
            except OSError:
                pass
        return

    if os.name == "nt":
        if not force and proc is not None and hasattr(proc, "send_signal"):
            try:
                proc.send_signal(getattr(signal, "CTRL_BREAK_EVENT", 1))
                return
            except (OSError, ValueError, AttributeError):
                pass
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        return

    sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
    killed_pg = False
    try:
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = pid
        own_pgrp = os.getpgrp() if hasattr(os, "getpgrp") else None
        if pgid > 0 and pgid != own_pgrp:
            os.killpg(pgid, sig)
            killed_pg = True
    except (ProcessLookupError, PermissionError, OSError):
        pass
    if (not killed_pg or (proc is not None and proc.poll() is None)) and proc is not None and proc.poll() is None:
        try:
            if force:
                proc.kill()
            else:
                proc.terminate()
        except OSError:
            pass


def _win_kernel32() -> tuple[Any, bool]:
    """Trả về (kernel32_dll, use_ctypes_get_last_error). Dùng WinDLL 64-bit chuẩn khi chạy trên Windows."""
    global _WIN_K32
    mocked_windll = getattr(ctypes, "windll", None)
    if mocked_windll is not None and getattr(mocked_windll, "_is_test_mock", False):
        return getattr(mocked_windll, "kernel32", None), False

    if hasattr(ctypes, "WinDLL"):
        if _WIN_K32 is None:
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
            k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
            _WIN_K32 = k32
        return _WIN_K32, True

    if mocked_windll is not None:
        return getattr(mocked_windll, "kernel32", None), False
    return None, False


def is_pid_alive(pid: int) -> bool:
    """Kiểm tra PID còn chạy thật sự trên Windows, macOS và Linux (coi zombie là đã chết)."""
    if pid <= 0:
        return False

    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        k32, use_ctypes_err = _win_kernel32()
        if k32 is None:
            return False
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            err = ctypes.get_last_error() if use_ctypes_err else k32.GetLastError()
            return err == ERROR_ACCESS_DENIED
        try:
            code = ctypes.c_ulong(0)
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def process_cmdline(pid: int) -> str:
    """Đọc dòng lệnh của PID trên Linux / macOS / Windows."""
    if pid <= 0:
        return ""

    if os.name == "nt":
        try:
            import psutil  # type: ignore

            return " ".join(psutil.Process(int(pid)).cmdline())
        except Exception:
            pass
        try:
            out = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
            )
            return (out.stdout or "").strip() if out.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    proc_cmd = Path(f"/proc/{pid}/cmdline")
    if proc_cmd.exists():
        try:
            return proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    try:
        out = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2,
        )
        return (out.stdout or "").strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def system_ram_mb() -> tuple[int, int]:
    """Trả về (tổng RAM MB, RAM khả dụng MB) trên Linux / macOS / Windows; (0, 0) nếu không đọc được."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return int(vm.total) // 2**20, int(vm.available) // 2**20
    except Exception:
        pass

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                k, _, v = line.partition(":")
                parts = v.split()
                if parts:
                    vals[k] = int(parts[0]) // 1024
            if "MemTotal" in vals and "MemAvailable" in vals:
                return vals["MemTotal"], vals["MemAvailable"]
        except (OSError, ValueError):
            pass

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            k32, _ = _win_kernel32()
            if k32 is not None:
                stat = _MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                if k32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    return int(stat.ullTotalPhys // 2**20), int(stat.ullAvailPhys // 2**20)
        except Exception:
            pass

    if os.name == "posix":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2,
            )
            if out.returncode == 0 and out.stdout.strip().isdigit():
                total_mb = int(out.stdout.strip()) // 2**20
                return total_mb, total_mb
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    return 0, 0


def concat_file_line(path: Path | str) -> str:
    """Dòng `file '...'` an toàn cho ffmpeg concat demuxer (luôn dùng slash `/` trên Windows)."""
    posix_path = Path(path).resolve().as_posix().replace("'", r"'\''")
    return f"file '{posix_path}'\n"


def _norm_path_entry(p: str) -> str:
    cleaned = p.strip().strip('"')
    if not cleaned:
        return ""
    return os.path.normcase(os.path.abspath(os.path.realpath(cleaned)))


def ensure_bundled_bin_on_path(bin_dir: Path) -> bool:
    """Đưa thư mục `bin/` đóng gói sẵn vào đầu PATH (1 lần, idempotent) nếu tồn tại."""
    bin_path = Path(bin_dir)
    if not bin_path.is_dir():
        return False
    resolved = _norm_path_entry(str(bin_path))
    current = os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p.strip()]
    if any(_norm_path_entry(p) == resolved for p in parts):
        return False
    os.environ["PATH"] = str(bin_path.resolve()) + (os.pathsep + current if current else "")
    return True


def _can_open_browser() -> bool:
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def wait_and_open_browser(
    health_url: str,
    url: str,
    *,
    check_only: bool = False,
    open_browser: bool = True,
    timeout_s: float = 60.0,
) -> int:
    """Đợi endpoint `/api/health` sẵn sàng (hoặc kiểm tra tức thì nếu `check_only=True`) rồi mở trình duyệt."""
    if check_only:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5):
                pass
        except Exception:
            return 1
        if open_browser and _can_open_browser():
            try:
                webbrowser.open(url)
            except Exception:
                pass
        return 0

    deadline = time.monotonic() + max(1.0, float(timeout_s))
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5):
                if open_browser and _can_open_browser():
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass
                return 0
        except Exception:
            time.sleep(0.5)
    return 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) >= 3 and args[0] == "--open-if-running":
        no_open = "--no-open" in args[3:]
        raise SystemExit(wait_and_open_browser(args[1], args[2], check_only=True, open_browser=not no_open))
    if len(args) >= 3 and args[0] == "--wait-open":
        timeout = float(args[3]) if len(args) >= 4 else 60.0
        raise SystemExit(wait_and_open_browser(args[1], args[2], check_only=False, open_browser=True, timeout_s=timeout))
    raise SystemExit(2)

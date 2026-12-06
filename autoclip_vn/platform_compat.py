"""Các hàm tương thích đa nền tảng (Windows / macOS / Linux) dùng chung toàn dự án."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt


def acquire_file_lock(fd: Any, *, nonblocking: bool = True, shared: bool = False) -> None:
    """Khoá file an toàn trên cả POSIX (fcntl.flock) và Windows (msvcrt.locking)."""
    if fcntl is not None:
        mode = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (fcntl.LOCK_NB if nonblocking else 0)
        fcntl.flock(fd, mode)
        return

    fd.seek(0, os.SEEK_END)
    if fd.tell() == 0:
        fd.write(" " if hasattr(fd, "encoding") else b" ")
        fd.flush()
    fd.seek(0)
    mode = msvcrt.LK_NBLCK if nonblocking else msvcrt.LK_LOCK
    msvcrt.locking(fd.fileno(), mode, 1)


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
    """Dừng tiến trình con và các tiến trình cháu (killpg trên POSIX, taskkill /T trên Windows)."""
    proc = None if isinstance(proc_or_pid, int) else proc_or_pid
    pid = proc_or_pid if isinstance(proc_or_pid, int) else int(getattr(proc_or_pid, "pid", 0) or 0)
    if pid <= 0:
        return

    if os.name == "nt":
        cmd = ["taskkill", "/PID", str(pid), "/T"]
        if force:
            cmd.append("/F")
        try:
            subprocess.run(
                cmd,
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
                if force:
                    proc.kill()
                else:
                    proc.terminate()
            except OSError:
                pass
        return

    sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        if proc is not None and proc.poll() is None:
            try:
                if force:
                    proc.kill()
                else:
                    proc.terminate()
            except OSError:
                pass


def is_pid_alive(pid: int) -> bool:
    """Kiểm tra PID còn chạy thật sự trên Windows, macOS và Linux (coi zombie là đã chết)."""
    if pid <= 0:
        return False

    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is None:
            return False
        k32 = kernel32.kernel32
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return k32.GetLastError() == ERROR_ACCESS_DENIED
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
    """Đọc dòng lệnh của PID (Linux /proc, fallback `ps` trên macOS/BSD, an toàn trên Windows)."""
    if pid <= 0 or os.name == "nt":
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

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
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


def ensure_bundled_bin_on_path(bin_dir: Path) -> bool:
    """Đưa thư mục `bin/` đóng gói sẵn vào đầu PATH (1 lần, idempotent) nếu tồn tại."""
    bin_path = Path(bin_dir)
    if not bin_path.is_dir():
        return False
    resolved = os.path.normcase(os.path.abspath(str(bin_path)))
    current = os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    if any(os.path.normcase(os.path.abspath(p)) == resolved for p in parts):
        return False
    os.environ["PATH"] = str(bin_path.resolve()) + (os.pathsep + current if current else "")
    return True

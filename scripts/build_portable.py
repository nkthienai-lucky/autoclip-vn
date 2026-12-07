#!/usr/bin/env python3
"""Đóng gói AutoClip-VN bản Native/Portable (.exe, .app/.dmg, .tar.gz) không cần cài môi trường."""

from __future__ import annotations

import argparse
import io
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_FONTS = (
    "BeVietnamPro-Bold.ttf",
    "BeVietnamPro-ExtraBold.ttf",
    "DejaVuSerif.ttf",
    "DejaVuSerif-Bold.ttf",
)


def _project_version() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])

VALID_TARGETS = ("win-x64", "macos-arm64", "macos-x64", "linux-x64")
VALID_PROFILES = ("lite", "full")

FFMPEG_URLS: dict[str, str] = {
    "win-x64": "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
    "linux-x64": "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
    "macos-arm64": "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/snapshot/ffmpeg.zip",
    "macos-x64": "https://ffmpeg.martin-riedl.de/redirect/latest/macos/amd64/snapshot/ffmpeg.zip",
}
FFPROBE_MACOS_URLS: dict[str, str] = {
    "macos-arm64": "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/snapshot/ffprobe.zip",
    "macos-x64": "https://ffmpeg.martin-riedl.de/redirect/latest/macos/amd64/snapshot/ffprobe.zip",
}


def detect_host_target() -> str:
    sys_plat = sys.platform
    mach = platform.machine().lower()
    if sys_plat.startswith("win"):
        return "win-x64"
    if sys_plat == "darwin":
        return "macos-arm64" if mach in ("arm64", "aarch64") else "macos-x64"
    return "linux-x64"


def _win_launcher_text() -> str:
    return """@echo off
setlocal EnableExtensions
set "HOME_DIR=%~dp0"
if "%HOME_DIR:~-1%"=="\\" set "HOME_DIR=%HOME_DIR:~0,-1%"
cd /d "%HOME_DIR%"

set "PORT=%~1"
if "%PORT%"=="" if not "%AUTOCLIP_PORT%"=="" set "PORT=%AUTOCLIP_PORT%"
if "%PORT%"=="" set "PORT=8765"

set "AUTOCLIP_HOME=%HOME_DIR%"
if "%AUTOCLIP_DATA%"=="" set "AUTOCLIP_DATA=%HOME_DIR%\\data"
if "%AUTOCLIP_OUT%"=="" set "AUTOCLIP_OUT=%HOME_DIR%\\out"
if "%AUTOCLIP_WORK%"=="" set "AUTOCLIP_WORK=%HOME_DIR%\\work"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
if exist "%HOME_DIR%\\bin" set "PATH=%HOME_DIR%\\bin;%PATH%"

set "PY_EXE="
if exist "%HOME_DIR%\\runtime\\python.exe" (
  set "PY_EXE=%HOME_DIR%\\runtime\\python.exe"
) else if exist "%HOME_DIR%\\.venv\\Scripts\\python.exe" (
  set "PY_EXE=%HOME_DIR%\\.venv\\Scripts\\python.exe"
)

if "%PY_EXE%"=="" (
  echo Chua tim thay Python trong thu muc portable ^(runtime\\python.exe^).
  pause
  exit /b 1
)

set "URL=http://127.0.0.1:%PORT%"
set "HEALTH_URL=%URL%/api/health"

"%PY_EXE%" -m autoclip_vn.platform_compat --open-if-running "%HEALTH_URL%" "%URL%" >nul 2>&1
if %errorlevel%==0 (
  echo AutoClip Studio dang chay san tai: %URL%
  exit /b 0
)

echo AutoClip Studio dang khoi dong...
echo Trinh duyet se tu mo tai: %URL%
echo ^(Khong dong cua so nay khi dang dung Studio^)

start /b "" "%PY_EXE%" -m autoclip_vn.platform_compat --wait-open "%HEALTH_URL%" "%URL%"

"%PY_EXE%" -m autoclip_vn.cli serve --host 127.0.0.1 --port %PORT%
if errorlevel 1 (
  echo.
  echo Studio da dung voi ma loi %errorlevel%.
  pause
  exit /b %errorlevel%
)
"""


def _posix_launcher_text(*, open_by_default: bool, in_app_bundle: bool = False) -> str:
    open_expr = "1" if open_by_default else "${OPEN_BROWSER:-0}"
    if in_app_bundle:
        base_resolve = (
            'MACOS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'APP_DIR="$(cd -- "$MACOS_DIR/../.." && pwd)"\n'
            'RES_DIR="$APP_DIR/Contents/Resources"\n'
            'cd "$RES_DIR"\n'
            'if [ "$(uname -s)" = "Darwin" ] && command -v xattr >/dev/null 2>&1; then\n'
            '  xattr -dr com.apple.quarantine "$APP_DIR" 2>/dev/null || true\n'
            'fi\n'
            'USER_ROOT="${AUTOCLIP_USER_DIR:-$HOME/AutoClip-VN}"\n'
            'mkdir -p "$USER_ROOT/data" "$USER_ROOT/out" "$USER_ROOT/work"\n'
            'export AUTOCLIP_HOME="$RES_DIR"\n'
            'export AUTOCLIP_DATA="${AUTOCLIP_DATA:-$USER_ROOT/data}"\n'
            'export AUTOCLIP_OUT="${AUTOCLIP_OUT:-$USER_ROOT/out}"\n'
            'export AUTOCLIP_WORK="${AUTOCLIP_WORK:-$USER_ROOT/work}"\n'
        )
    else:
        base_resolve = (
            'RES_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'cd "$RES_DIR"\n'
            'export AUTOCLIP_HOME="$RES_DIR"\n'
            'export AUTOCLIP_DATA="${AUTOCLIP_DATA:-$RES_DIR/data}"\n'
            'export AUTOCLIP_OUT="${AUTOCLIP_OUT:-$RES_DIR/out}"\n'
            'export AUTOCLIP_WORK="${AUTOCLIP_WORK:-$RES_DIR/work}"\n'
        )

    return f"""#!/usr/bin/env bash
set -euo pipefail

{base_resolve}
PORT="${{1:-${{AUTOCLIP_PORT:-8765}}}}"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PYTHONNOUSERSITE=1
export TZ="${{TZ:-Asia/Ho_Chi_Minh}}"
if [ -d "$RES_DIR/bin" ]; then
  export PATH="$RES_DIR/bin:$PATH"
fi

PY_BIN=""
if [ -x "$RES_DIR/runtime/bin/python3" ]; then
  PY_BIN="$RES_DIR/runtime/bin/python3"
elif [ -x "$RES_DIR/runtime/bin/python" ]; then
  PY_BIN="$RES_DIR/runtime/bin/python"
elif [ -x "$RES_DIR/.venv/bin/python" ]; then
  PY_BIN="$RES_DIR/.venv/bin/python"
else
  echo "Chưa tìm thấy runtime Python portable ($RES_DIR/runtime/bin/python3)." >&2
  exit 1
fi

URL="http://127.0.0.1:${{PORT}}"
HEALTH_URL="${{URL}}/api/health"
SHOULD_OPEN="{open_expr}"

NO_OPEN_FLAG=""
[ "$SHOULD_OPEN" = "1" ] || NO_OPEN_FLAG="--no-open"

if "$PY_BIN" -m autoclip_vn.platform_compat --open-if-running "$HEALTH_URL" "$URL" $NO_OPEN_FLAG >/dev/null 2>&1; then
  echo "AutoClip Studio đang chạy sẵn tại: $URL"
  exit 0
fi

echo "AutoClip Studio đang khởi động..."
echo "Truy cập giao diện tại: $URL"

if [ "$SHOULD_OPEN" = "1" ]; then
  "$PY_BIN" -m autoclip_vn.platform_compat --wait-open "$HEALTH_URL" "$URL" </dev/null >/dev/null 2>&1 &
fi

exec "$PY_BIN" -m autoclip_vn.cli serve --host 127.0.0.1 --port "$PORT"
"""


def _info_plist_text(version: str | None = None) -> str:
    ver = version or _project_version()
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>vi</string>
  <key>CFBundleExecutable</key>
  <string>AutoClip-VN</string>
  <key>CFBundleIdentifier</key>
  <string>io.github.nkthienai-lucky.autoclip-vn</string>
  <key>CFBundleName</key>
  <string>AutoClip-VN</string>
  <key>CFBundleDisplayName</key>
  <string>AutoClip Studio</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>{ver}</string>
  <key>CFBundleVersion</key>
  <string>{ver}</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
"""


def _quickstart_text(target: str, profile: str) -> str:
    launch_file = "AutoClip-VN.exe (hoac AutoClip-VN.bat)" if target.startswith("win") else (
        "AutoClip-VN.app (keo vao Applications va mo)" if target.startswith("macos") else "start.sh"
    )
    return f"""============================================================
  AutoClip-VN Portable ({target} / {profile}) — Huong dan nhanh
============================================================

1. Giai nen hoac cai dat ung dung va mo: {launch_file}
   (Neu macOS hoi Gatekeeper lan dau: Chuot phai -> Open -> Open)
2. Doi vai giay, trinh duyet se tu mo tai http://127.0.0.1:8765
   - Vao "Ket noi nhanh & Tu dong hoa" de ket noi Google / YouTube Shorts / Telegram 1-cham.
   - Vao "Cai dat -> Nhan dien loi (STT)" bam nut "Groq Free" neu can STT mien phi khong tai model nang.
   - Vao "Cai dat -> Quan ly goi mo rong (Add-ons)" de cai them / go bot AI offline bat ky luc nao.
"""


def _copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)


def _resource_root(bundle_dir: Path, target: str) -> Path:
    if target.startswith("macos"):
        return bundle_dir / "AutoClip-VN.app" / "Contents" / "Resources"
    return bundle_dir


def _prepare_bundle_skeleton(bundle_dir: Path, target: str, profile: str) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    res_dir = _resource_root(bundle_dir, target)

    if target.startswith("macos"):
        app_dir = bundle_dir / "AutoClip-VN.app"
        contents = app_dir / "Contents"
        macos_dir = contents / "MacOS"
        macos_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)
        (contents / "Info.plist").write_text(_info_plist_text(), encoding="utf-8")
        app_exec = macos_dir / "AutoClip-VN"
        app_exec.write_text(_posix_launcher_text(open_by_default=True, in_app_bundle=True), encoding="utf-8", newline="\n")
        app_exec.chmod(0o755)
    else:
        for sub in ("data", "out", "work"):
            (bundle_dir / sub).mkdir(parents=True, exist_ok=True)

    for sub in ("bin", "assets/fonts", "assets/models"):
        (res_dir / sub).mkdir(parents=True, exist_ok=True)

    (res_dir / "assets" / "models" / ".gitkeep").write_text("", encoding="utf-8")

    src_fonts = ROOT / "assets" / "fonts"
    dst_fonts = res_dir / "assets" / "fonts"
    if src_fonts.is_dir():
        _copy_if_exists(src_fonts, dst_fonts)
    missing_fonts = [f for f in REQUIRED_FONTS if not (dst_fonts / f).is_file()]
    if missing_fonts:
        raise FileNotFoundError(f"Thiếu font bắt buộc trong {dst_fonts}: {', '.join(missing_fonts)}")

    src_notebooks = ROOT / "notebooks"
    if src_notebooks.is_dir():
        _copy_if_exists(src_notebooks, res_dir / "notebooks")

    if target.startswith("win"):
        bat_path = bundle_dir / "AutoClip-VN.bat"
        bat_path.write_text(_win_launcher_text(), encoding="utf-8", newline="\r\n")
    elif not target.startswith("macos"):
        sh_path = bundle_dir / "start.sh"
        sh_path.write_text(_posix_launcher_text(open_by_default=False, in_app_bundle=False), encoding="utf-8", newline="\n")
        sh_path.chmod(0o755)

    (bundle_dir / "README-QUICKSTART.txt").write_text(_quickstart_text(target, profile), encoding="utf-8")
    return res_dir


def _compile_windows_native_exe(bundle_dir: Path) -> Path | None:
    cs_src = ROOT / "scripts" / "native" / "AutoClipLauncher.cs"
    if not cs_src.is_file() or os.name != "nt":
        return None
    win_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    csc_candidates = [
        win_root / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe",
        win_root / "Microsoft.NET" / "Framework" / "v4.0.30319" / "csc.exe",
    ]
    csc = next((p for p in csc_candidates if p.is_file()), None)
    if csc is None:
        raise RuntimeError("Không tìm thấy trình biên dịch csc.exe (.NET Framework 4.x) để tạo AutoClip-VN.exe")
    out_exe = bundle_dir / "AutoClip-VN.exe"
    subprocess.run(
        [
            str(csc),
            "/nologo",
            "/target:winexe",
            "/optimize+",
            "/r:System.Windows.Forms.dll",
            f"/out:{out_exe}",
            str(cs_src),
        ],
        check=True,
    )
    return out_exe


def _install_standalone_python(runtime_dir: Path, python_version: str, *, profile: str) -> Path:
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("Cần cài `uv` trên máy build để tạo runtime Python portable.")

    with tempfile.TemporaryDirectory(prefix="ac-py-") as td:
        py_root = Path(td) / "py"
        env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(py_root)}
        subprocess.run(
            [uv_bin, "python", "install", python_version, "--python-preference", "only-managed", "--no-bin", "--no-registry"],
            env=env,
            check=True,
        )
        candidates = sorted(
            p for p in py_root.iterdir()
            if p.is_dir() and not p.is_symlink() and p.name.startswith("cpython-")
        )
        if not candidates:
            raise RuntimeError(f"Không tìm thấy cpython-{python_version} trong {py_root}")
        if runtime_dir.exists():
            shutil.rmtree(runtime_dir)
        shutil.copytree(candidates[0], runtime_dir, symlinks=True)

    # Gỡ marker EXTERNALLY-MANAGED để Add-ons Manager trong Studio & nút Modal SDK cài gói được ngay
    for marker in runtime_dir.rglob("EXTERNALLY-MANAGED"):
        marker.unlink(missing_ok=True)

    py_exe = runtime_dir / ("python.exe" if os.name == "nt" else "bin/python3")
    if not py_exe.exists():
        py_exe = runtime_dir / "bin/python"
    if not py_exe.exists():
        raise RuntimeError(f"Không thấy interpreter trong {runtime_dir}")

    export_cmd = [uv_bin, "export", "--frozen", "--no-dev", "--no-emit-project"]
    if profile == "full":
        export_cmd.extend(["--extra", "onnx-cpu"])

    with tempfile.TemporaryDirectory(prefix="ac-req-") as td:
        req_file = Path(td) / "requirements-locked.txt"
        subprocess.run([*export_cmd, "-o", str(req_file)], cwd=ROOT, check=True)
        subprocess.run(
            [
                uv_bin, "pip", "install", "--python", str(py_exe),
                "--break-system-packages", "--no-cache", "-r", str(req_file),
            ],
            check=True,
        )
    subprocess.run(
        [
            uv_bin, "pip", "install", "--python", str(py_exe),
            "--break-system-packages", "--no-cache", "--no-deps", str(ROOT),
        ],
        check=True,
    )
    return py_exe


def _download_bytes(url: str, *, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AutoClip-VN-Builder/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _is_zip_symlink(member: zipfile.ZipInfo) -> bool:
    return ((member.external_attr >> 16) & stat.S_IFMT(stat.S_IFLNK)) == stat.S_IFLNK


def _install_ffmpeg_binaries(bin_dir: Path, target: str, ffmpeg_dir: Path | None) -> None:
    if bin_dir.exists():
        shutil.rmtree(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)

    exe_names = ("ffmpeg.exe", "ffprobe.exe") if target.startswith("win") else ("ffmpeg", "ffprobe")
    if ffmpeg_dir is not None:
        for name in exe_names:
            src = ffmpeg_dir / name
            if not src.is_file():
                raise FileNotFoundError(f"Không tìm thấy {src} trong --ffmpeg-dir")
            dst = bin_dir / name
            shutil.copy2(src, dst)
            if not target.startswith("win"):
                dst.chmod(0o755)
    elif target.startswith("macos"):
        for bin_name, url in (("ffmpeg", FFMPEG_URLS[target]), ("ffprobe", FFPROBE_MACOS_URLS[target])):
            data = _download_bytes(url)
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for member in zf.infolist():
                    if Path(member.filename).name == bin_name and not member.is_dir() and not _is_zip_symlink(member):
                        dst = bin_dir / bin_name
                        dst.write_bytes(zf.read(member.filename))
                        dst.chmod(0o755)
                        break
    else:
        url = FFMPEG_URLS[target]
        data = _download_bytes(url)
        wanted = set(exe_names)
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for member in zf.infolist():
                    base = Path(member.filename).name
                    if base in wanted and not member.is_dir() and not _is_zip_symlink(member):
                        dst = bin_dir / base
                        dst.write_bytes(zf.read(member.filename))
                        if not target.startswith("win"):
                            dst.chmod(0o755)
        else:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as tf:
                for member in tf.getmembers():
                    base = Path(member.name).name
                    if base in wanted and member.isfile():
                        f = tf.extractfile(member)
                        if f is not None:
                            dst = bin_dir / base
                            dst.write_bytes(f.read())
                            dst.chmod(0o755)

    for name in exe_names:
        dst = bin_dir / name
        if not dst.is_file() or dst.stat().st_size < 1_000_000:
            raise RuntimeError(f"Thiếu hoặc file ffmpeg/ffprobe không hợp lệ: {dst}")
    if target == detect_host_target():
        subprocess.run([str(bin_dir / exe_names[0]), "-version"], capture_output=True, check=True)


def _prune_runtime_bloat(runtime_dir: Path) -> None:
    for pattern in ("__pycache__", "*.pyc", "*.pyo"):
        for p in list(runtime_dir.rglob(pattern)):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)


def _create_archive(bundle_dir: Path, target: str) -> Path:
    parent = bundle_dir.parent
    name = bundle_dir.name
    if target == "linux-x64":
        out = parent / f"{name}.tar.gz"
        out.unlink(missing_ok=True)
        with tarfile.open(out, "w:gz") as tf:
            tf.add(bundle_dir, arcname=name)
        return out

    if target.startswith("macos") and sys.platform == "darwin" and shutil.which("hdiutil"):
        dmg = parent / f"{name}.dmg"
        dmg.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix="ac-dmg-") as td:
            stage = Path(td) / "dmg"
            stage.mkdir()
            app_src = bundle_dir / "AutoClip-VN.app"
            if app_src.is_dir():
                shutil.copytree(app_src, stage / "AutoClip-VN.app", symlinks=True)
            (stage / "README-QUICKSTART.txt").write_text(
                (bundle_dir / "README-QUICKSTART.txt").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (stage / "Applications").symlink_to("/Applications")
            subprocess.run(
                [
                    "hdiutil", "create", "-volname", "AutoClip-VN",
                    "-srcfolder", str(stage), "-ov", "-format", "UDZO", str(dmg),
                ],
                check=True,
            )
        return dmg

    out = parent / f"{name}.zip"
    out.unlink(missing_ok=True)
    if not target.startswith("win") and shutil.which("zip"):
        subprocess.run(["zip", "-rqy", str(out), name], cwd=parent, check=True)
        return out

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(bundle_dir.rglob("*")):
            arc = p.relative_to(parent).as_posix()
            if p.is_symlink():
                info = zipfile.ZipInfo(arc)
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, os.readlink(p))
            elif p.is_dir():
                zf.write(p, arcname=arc)
            elif p.is_file():
                zf.write(p, arcname=arc)
    return out


def _dir_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total / (1024 * 1024)


def build_portable(
    *,
    target: str,
    out_dir: Path,
    profile: str = "lite",
    python_version: str = "3.12",
    ffmpeg_dir: Path | None = None,
    skip_ffmpeg: bool = False,
    skip_models: bool = False,
    archive: bool = False,
    dry_run: bool = False,
) -> dict[str, str | float]:
    if target not in VALID_TARGETS:
        raise ValueError(f"Target không hợp lệ: {target} (hỗ trợ: {', '.join(VALID_TARGETS)})")
    if profile not in VALID_PROFILES:
        raise ValueError(f"Profile không hợp lệ: {profile} (hỗ trợ: {', '.join(VALID_PROFILES)})")

    if not dry_run and target != detect_host_target():
        raise RuntimeError(
            f"Build thật cho '{target}' phải chạy trên runner/máy cùng OS ({detect_host_target()} != {target}); "
            "hãy chạy --dry-run nếu chỉ sinh khung launcher."
        )

    bundle_dir = out_dir / f"AutoClip-VN-{target}"
    res_dir = _prepare_bundle_skeleton(bundle_dir, target, profile)

    if not dry_run:
        runtime_dir = res_dir / "runtime"
        py_exe = _install_standalone_python(runtime_dir, python_version, profile=profile)
        if target.startswith("win"):
            _compile_windows_native_exe(bundle_dir)
        if not skip_ffmpeg:
            _install_ffmpeg_binaries(res_dir / "bin", target, ffmpeg_dir)
        if not skip_models:
            models_dir = res_dir / "assets" / "models"
            for old in models_dir.glob("*.onnx"):
                old.unlink(missing_ok=True)
            env = {
                **os.environ,
                "AUTOCLIP_HOME": str(res_dir),
                "AUTOCLIP_MODELS_DIR": str(models_dir),
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
            }
            if profile == "full":
                subprocess.run([str(py_exe), "-m", "autoclip_vn.cli", "models", "download"], env=env, check=True)
            else:
                # Profile lite chỉ tải sẵn YuNet (~228 KB); MDX-Net (~64 MB) tải qua Add-ons Manager nếu cần tách giọng CPU
                dl_code = (
                    "from autoclip_vn import config; from autoclip_vn.analysis import faces, onnx_ai; "
                    "p = config.MODELS_DIR / faces.YUNET_PATH.name; "
                    "onnx_ai.download_file([faces.YUNET_URL], p, min_bytes=100_000)"
                )
                subprocess.run([str(py_exe), "-c", dl_code], env=env, check=True)
        _prune_runtime_bloat(runtime_dir)

    result: dict[str, str | float] = {
        "target": target,
        "profile": profile,
        "bundle_dir": str(bundle_dir),
        "resource_dir": str(res_dir),
        "size_mb": round(_dir_size_mb(bundle_dir), 1),
    }
    if archive:
        arc = _create_archive(bundle_dir, target)
        result["archive"] = str(arc)
        result["archive_mb"] = round(arc.stat().st_size / (1024 * 1024), 1)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build AutoClip-VN Native/Portable bundle")
    parser.add_argument("--target", default=detect_host_target(), choices=VALID_TARGETS)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist" / "portable")
    parser.add_argument("--profile", default="lite", choices=VALID_PROFILES)
    parser.add_argument("--python-version", default="3.12")
    parser.add_argument("--ffmpeg-dir", type=Path, default=None)
    parser.add_argument("--skip-ffmpeg", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    res = build_portable(
        target=args.target,
        out_dir=args.out_dir.resolve(),
        profile=args.profile,
        python_version=args.python_version,
        ffmpeg_dir=args.ffmpeg_dir.resolve() if args.ffmpeg_dir else None,
        skip_ffmpeg=args.skip_ffmpeg,
        skip_models=args.skip_models,
        archive=args.archive,
        dry_run=args.dry_run,
    )
    print(f"Portable bundle OK ({res['profile']}): {res['bundle_dir']} ({res['size_mb']} MB)")
    if "archive" in res:
        print(f"Archive OK: {res['archive']} ({res['archive_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
